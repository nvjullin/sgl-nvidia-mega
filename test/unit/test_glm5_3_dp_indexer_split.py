# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DSA indexer top-k split over attention TP (glm5_3/dp/indexer_split.py), on CPU.

SGLang's DSA utilities, top-k v2 plan, attention-TP all-gather and the indexer metadata's
``select_requests`` (narrowing by the given rows and requests, pads zeroed) are faked.

- ``device_plan`` deals every request to exactly one rank, heaviest context first in
  serpentine order (ties in batch order), at most ``ceil(requests / world)`` per rank,
  and maps each row to its place in the gathered rows;
- the split top-k of every rank, with the gather emulated across the ranks, equals the
  unsplit top-k for mixed lengths and every row count it serves, and query rows past
  the metadata's are -1; the local top-k is the indexer's ``paged_topk`` on this rank's
  rows and the narrowed metadata;
- each step's plan is made at the first indexer layer (or for another step's metadata)
  and reused by the later layers;
- a call it does not serve returns None before any launch, naming the reason (logged
  once), and the build-time refusals name theirs;
- the all-gather goes to the push all-gather first and to SGLang's attention-TP group
  when the push declines; the gathered words are never zero;
- ``build`` warms every kernel at each served width and refuses capture.
"""

import dataclasses
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, List, Optional

import pytest
import torch

from sgl_nvidia_mega.glm5_3.dp import indexer_split as isp

TOPK = 8
PAGE = 4  # page-table columns per row
RPR = 4  # rows per request (verify tokens)
FIRST = 3  # the first indexer layer's id


@dataclasses.dataclass(frozen=True)
class FakeDSAMetadata:
    """The DSAMetadata fields the split reads, and one it must leave alone."""

    cache_seqlens_int32: torch.Tensor
    dsa_seqlens_expanded: torch.Tensor
    real_page_table: torch.Tensor
    page_table_1: Optional[torch.Tensor]
    dsa_extend_seq_lens_list: List[int]
    topk_v2_plan: Optional[torch.Tensor] = None


@dataclasses.dataclass(frozen=True)
class FakeIndexerMetadata:
    """DSAIndexerMetadata with SGLang's select_requests semantics."""

    attn_metadata: Any
    topk_backend: Any
    topk_transform_method: Any
    force_unfused_topk: bool = False
    dcp_size: int = 1
    paged_mqa_ctx_lens_2d: Optional[torch.Tensor] = None
    indexer_page_table: Optional[torch.Tensor] = None
    selects: list = dataclasses.field(default_factory=list, compare=False)

    def select_requests(
        self, req_idx, req_pad, row_idx, row_pad, rows_per_req, num_sms, *, out=None
    ):
        self.selects.append((req_idx, req_pad, row_idx, row_pad, rows_per_req, num_sms))
        attn = self.attn_metadata
        num_rows = attn.dsa_seqlens_expanded.shape[0]

        def pick(t, zero):
            idx, pad = (
                (row_idx, row_pad) if t.shape[0] == num_rows else (req_idx, req_pad)
            )
            got = t.index_select(0, idx)
            return (
                got.masked_fill(pad.view(-1, *[1] * (t.dim() - 1)), 0) if zero else got
            )

        local = dataclasses.replace(
            attn,
            cache_seqlens_int32=pick(attn.cache_seqlens_int32, True),
            dsa_seqlens_expanded=pick(attn.dsa_seqlens_expanded, True),
            real_page_table=pick(attn.real_page_table, False),
            dsa_extend_seq_lens_list=[rows_per_req] * req_idx.shape[0],
            page_table_1=None,
        )
        return dataclasses.replace(self, attn_metadata=local)


def _paged():
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    return TopkTransformMethod.PAGED


@pytest.fixture
def sg(monkeypatch):
    """Fake SGLang DSA utilities, top-k v2 plan and attention-TP all-gather."""
    state = SimpleNamespace(plans=[], schedules=[], gathers=[])

    utils = ModuleType("sglang.srt.layers.attention.dsa.utils")

    def schedule(ctx, block, num_sms):
        state.schedules.append((tuple(ctx.shape), block, num_sms))
        return ctx.new_zeros(2)

    utils.resolve_paged_mqa_logits_metadata_fn = lambda: schedule
    utils.resolve_num_sms = lambda: 148
    monkeypatch.setitem(sys.modules, utils.__name__, utils)

    topk = ModuleType("sglang.kernels.ops.attention.dsv4.topk")
    topk.plan_topk_v2 = lambda seq_lens, static_threshold=-1, *, out=None: (
        state.plans.append(tuple(seq_lens.shape))
    )
    monkeypatch.setitem(sys.modules, topk.__name__, topk)

    dpa = ModuleType("sglang.srt.layers.dp_attention")

    def attn_tp_all_gather_into_tensor(output, input):
        state.gathers.append(input.clone())
        state.fallback(output, input)

    dpa.attn_tp_all_gather_into_tensor = attn_tp_all_gather_into_tensor
    monkeypatch.setitem(sys.modules, dpa.__name__, dpa)
    monkeypatch.setattr(isp, "_capturing", lambda: False)
    state.fallback = lambda output, input: None
    return state


def _batch(lens, *, rpr=RPR, seed=0, **over):
    """A verify batch of ``len(lens)`` requests (cache lengths ``lens``) with ``rpr``
    rows each: (DSAIndexerMetadata, q rows, weights rows)."""
    gen = torch.Generator().manual_seed(seed)
    reqs = len(lens)
    rows = reqs * rpr
    cache = torch.tensor(lens, dtype=torch.int32)
    expanded = (
        (cache.repeat_interleave(rpr) - rpr + 1 + torch.arange(rpr).repeat(reqs))
        .clamp(min=0)
        .to(torch.int32)
    )
    page_rows = torch.randint(0, 1000, (reqs, PAGE), generator=gen, dtype=torch.int32)
    meta = FakeDSAMetadata(
        cache_seqlens_int32=cache,
        dsa_seqlens_expanded=expanded,
        real_page_table=page_rows.repeat_interleave(rpr, dim=0),
        page_table_1=torch.zeros((rows, 7), dtype=torch.int32),
        dsa_extend_seq_lens_list=[rpr] * reqs,
        topk_v2_plan=torch.zeros((rows + 1, 2), dtype=torch.int32),
    )
    args = dict(
        attn_metadata=meta,
        topk_backend=SimpleNamespace(should_use_topk_v2=lambda: True),
        topk_transform_method=_paged(),
        paged_mqa_ctx_lens_2d=cache.view(-1, 1).expand(-1, rpr).contiguous(),
    )
    args.update(over)
    imeta = FakeIndexerMetadata(**args)
    q = torch.randint(-100, 100, (rows, 2, 4), generator=gen).to(torch.int8)
    weights = torch.rand((rows, 2, 1), generator=gen)
    return imeta, q, weights


def _paged_topk(seen=None):
    """A stand-in for Indexer.paged_topk: each row's output is a function of that row's
    query, gate, length and page-table row only (as the real kernels' are), and of the
    narrowed metadata's consistency, which it checks."""

    def topk(forward_batch, layer_id, q, weights, imeta):
        meta = imeta.attn_metadata
        rows = q.shape[0]
        lens = meta.dsa_seqlens_expanded
        assert lens.shape[0] == rows == meta.real_page_table.shape[0]
        assert sum(meta.dsa_extend_seq_lens_list) == rows
        if seen is not None:
            seen.append((layer_id, imeta))
        score = q.to(torch.int64).sum(dim=(1, 2)) * 7 + (
            weights.sum(dim=(1, 2)) * 1000
        ).to(torch.int64)
        k = torch.arange(TOPK)
        out = (
            meta.real_page_table[:, k % PAGE].to(torch.int64) * 64
            + (score[:, None] + k[None, :]) % 64
        )
        out = torch.where(k[None, :] < lens[:, None].clamp(max=TOPK), out, -1)
        return out.to(torch.int32)

    return topk


VERIFY = SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: True))


def _indexer(seen=None):
    return SimpleNamespace(index_topk=TOPK, paged_topk=_paged_topk(seen))


def _split(world=4, rank=0, widths=(28, 32, 48), **kw):
    s = isp.IndexerTpSplit(
        world=world, rank=rank, rows_per_req=RPR, widths=widths, first_layer=FIRST, **kw
    )
    s.build(device="cpu", num_sms=148, warm=False)
    return s


def _call(s, imeta, q, weights, *, layer_id=FIRST, indexer=None, fb=VERIFY):
    return s(
        indexer=indexer or _indexer(),
        forward_batch=fb,
        layer_id=layer_id,
        q_fp8=q,
        weights=weights,
        metadata=imeta,
    )


def _emulate(splits, imeta, q, weights):
    """Every rank's split top-k at the first indexer layer, then at a later layer
    (which reuses the plan), the all-gather emulated across the ranks."""
    inputs = {}

    def record(rank):
        def gather(output, input):
            inputs[rank] = input.clone()
            return output

        return gather

    for s in splits:
        s.gather = record(s.rank)
        _call(s, imeta, q, weights)
    gathered = torch.cat([inputs[r] for r in range(len(splits))])

    def deliver(output, input):
        output.copy_(gathered)
        return output

    outs = []
    for s in splits:
        s.gather = deliver
        outs.append(_call(s, imeta, q, weights, layer_id=FIRST + 1))
    return outs


def test_rows_per_rank():
    assert isp.rows_per_rank(28, 4, 4) == 8  # 7 requests -> 2 per rank
    assert isp.rows_per_rank(32, 4, 4) == 8
    assert isp.rows_per_rank(48, 4, 4) == 12
    assert isp.rows_per_rank(27, 3, 4) == 9
    assert isp.rows_per_rank(5, 1, 4) == 2


@pytest.mark.parametrize("n, world, rpr", [(7, 4, 4), (12, 4, 4), (9, 2, 3), (3, 4, 2)])
def test_device_plan_deals_every_request_once_heaviest_first(n, world, rpr):
    gen = torch.Generator().manual_seed(n * world)
    lens = torch.randint(0, 50, (n,), generator=gen, dtype=torch.int32)
    lens[1] = lens[0]  # a tie
    lens[-1] = 0  # zero weighs as one
    cap = isp.rows_per_rank(n * rpr, rpr, world) // rpr
    plans = [
        isp.device_plan(lens, rows_per_req=rpr, world=world, rank=r, cap_reqs=cap)
        for r in range(world)
    ]
    # the same plan on every rank and on every call
    for _, src in plans:
        assert torch.equal(src, plans[0][1])
    taken = [int(x) for local, _ in plans for x in local if x >= 0]
    assert sorted(taken) == list(range(n))
    assert all(local.shape == (cap,) for local, _ in plans)
    # heaviest first (ties in batch order), dealt 0..W-1, W-1..0, ...
    order = sorted(range(n), key=lambda i: (-max(int(lens[i]), 1), i))
    for p, req in enumerate(order):
        rnd, lane = divmod(p, world)
        owner = lane if rnd % 2 == 0 else world - 1 - lane
        assert int(plans[owner][0][rnd]) == req
    # each row's place in the gathered [world * cap * rpr] rows
    src = plans[0][1]
    for r, (local, _) in enumerate(plans):
        for slot, req in enumerate(local.tolist()):
            if req < 0:
                continue
            for j in range(rpr):
                assert int(src[req * rpr + j]) == (r * cap + slot) * rpr + j


@pytest.mark.parametrize(
    "lens",
    [
        [5, 900, 33, 33, 0, 2048, 17],  # 28 rows: 7 requests, ties, an empty one
        [3000, 1, 2, 3, 4, 5, 6, 7],  # 32 rows
        [i * 37 % 701 for i in range(12)],  # 48 rows
    ],
)
def test_split_topk_equals_the_unsplit_topk(sg, lens):
    imeta, q, weights = _batch(lens)
    expect = _paged_topk()(None, 0, q, weights, imeta)
    splits = [_split(rank=r) for r in range(4)]
    for r, out in enumerate(_emulate(splits, imeta, q, weights)):
        assert out.dtype == torch.int32 and torch.equal(out, expect), r
    # one plan per rank: the later layer reused it
    assert len(imeta.selects) == 4
    req_idx, req_pad, row_idx, row_pad, rpr, num_sms = imeta.selects[0]
    assert (rpr, num_sms) == (RPR, 148)
    assert torch.equal(
        row_idx, (req_idx[:, None] * RPR + torch.arange(RPR)).reshape(-1)
    )
    assert torch.equal(row_pad, req_pad.repeat_interleave(RPR))


def test_query_rows_past_the_metadata_are_minus_one(sg):
    imeta, q, weights = _batch([10, 20, 30, 40, 50, 60, 70])
    pad_q = torch.cat([q, q[:3]])
    pad_w = torch.cat([weights, weights[:3]])
    expect = _paged_topk()(None, 0, q, weights, imeta)
    splits = [_split(rank=r) for r in range(4)]
    for out in _emulate(splits, imeta, pad_q, pad_w):
        assert out.shape == (31, TOPK)
        assert torch.equal(out[:28], expect) and bool((out[28:] == -1).all())


def test_the_local_topk_is_the_indexers_on_this_ranks_rows(sg):
    imeta, q, weights = _batch([4, 5, 6, 7, 8, 9, 10])
    s = _split(world=2, widths=(28,), gather=lambda o, i: o)
    calls = []
    indexer = SimpleNamespace(
        index_topk=TOPK, paged_topk=lambda *a: calls.append(a) or _paged_topk()(*a)
    )
    _call(s, imeta, q, weights, indexer=indexer)
    ((fb, layer, q_local, w_local, local_meta),) = calls
    assert (fb, layer) == (VERIFY, FIRST)
    row_idx = imeta.selects[0][2]
    assert torch.equal(q_local, q.index_select(0, row_idx))
    assert torch.equal(w_local, weights.index_select(0, row_idx))
    assert local_meta.attn_metadata.page_table_1 is None


def test_each_step_plans_at_its_first_indexer_layer(sg):
    imeta, q, weights = _batch([4, 5, 6, 7, 8, 9, 10])
    s = _split(gather=lambda o, i: o)
    _call(s, imeta, q, weights)
    _call(s, imeta, q, weights, layer_id=FIRST + 1)
    assert len(imeta.selects) == 1
    # the next step (a capture after its warm-up) plans again at the first layer
    _call(s, imeta, q, weights)
    assert len(imeta.selects) == 2
    # a later layer of another step's metadata plans too
    other, _, _ = _batch([4, 5, 6, 7, 8, 9, 10], seed=1)
    _call(s, other, q, weights, layer_id=FIRST + 2)
    assert len(other.selects) == 1


def test_the_gather_carries_nonzero_words(sg):
    imeta, q, weights = _batch([0, 0, 0, 0, 0, 0, 1])
    seen = {}

    def gather(output, input):
        seen["input"] = input
        return output

    _call(_split(gather=gather), imeta, q, weights)
    assert seen["input"].dtype == torch.bfloat16
    assert bool((seen["input"].view(torch.int32) != 0).all())


def test_the_gather_falls_back_to_sglang_when_the_push_declines(sg):
    imeta, q, weights = _batch([4, 5, 6, 7, 8, 9, 10])
    expect = _paged_topk()(None, 0, q, weights, imeta)
    calls = []

    def push(output, input):
        calls.append(input.shape)
        return None

    splits = [_split(rank=r, gather=push) for r in range(4)]
    for s in splits:
        _call(s, imeta, q, weights)
    gathered = torch.cat(sg.gathers)
    sg.fallback = lambda o, i: o.copy_(gathered)
    out = _call(splits[2], imeta, q, weights, layer_id=FIRST + 1)
    assert torch.equal(out, expect)
    assert len(calls) == 5 and len(sg.gathers) == 5


def test_a_call_before_build_raises(sg):
    s = isp.IndexerTpSplit(
        world=4, rank=0, rows_per_req=RPR, widths=(28,), first_layer=FIRST
    )
    imeta, q, weights = _batch([1] * 7)
    with pytest.raises(RuntimeError, match="before build"):
        _call(s, imeta, q, weights)


def test_declines_return_none_before_any_launch_and_log_once(sg, caplog):
    s = _split(widths=(24, 28), log=True)
    seen = []
    indexer = _indexer(seen)
    draft = SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: False)
    )
    imeta, q, weights = _batch([1] * 7)
    assert _call(s, imeta, q, weights, fb=draft) is None
    small, sq, sw = _batch([1] * 6)
    with caplog.at_level("INFO", logger=isp.logger.name):
        for _ in range(2):
            assert _call(s, small, sq, sw, indexer=indexer) is None
        unfused, uq, uw = _batch([1] * 7, force_unfused_topk=True)
        assert _call(s, unfused, uq, uw, indexer=indexer) is None
    assert caplog.text.count("unsplit top-k at 24 rows: 24 rows, below 28") == 1
    assert "does not take SGLang's top-k v2 PAGED route" in caplog.text
    assert seen == [] and sg.gathers == []
    assert small.selects == [] and unfused.selects == []


def _reasons(**over):
    imeta, _, _ = _batch([1] * 7, **over)
    return isp.step_reasons(28, RPR, imeta, TOPK)


def test_step_reasons(sg):
    assert _reasons() == []
    assert "not 32 rows" in " ".join(
        isp.step_reasons(32, RPR, _batch([1] * 7)[0], TOPK)
    )
    route = "does not take SGLang's top-k v2 PAGED route"
    assert route in _reasons(force_unfused_topk=True)[0]
    assert (
        route
        in _reasons(topk_backend=SimpleNamespace(should_use_topk_v2=lambda: False))[0]
    )
    assert route in isp.step_reasons(28, RPR, _batch([1] * 7)[0], 4096)[0]
    assert _reasons(dcp_size=2) == ["decode context parallelism"]
    assert _reasons(indexer_page_table=torch.zeros(5, 2)) == [
        "an indexer page table of 5 rows"
    ]
    assert (
        "paged-MQA context lengths of shape (28, 2)"
        in _reasons(paged_mqa_ctx_lens_2d=torch.zeros(28, 2))[0]
    )
    assert _reasons(paged_mqa_ctx_lens_2d=torch.zeros(28, 1)) == []
    imeta, _, _ = _batch([1] * 7)
    no_plan = dataclasses.replace(
        imeta, attn_metadata=dataclasses.replace(imeta.attn_metadata, topk_v2_plan=None)
    )
    assert isp.step_reasons(28, RPR, no_plan, TOPK) == [
        "the metadata has no top-k v2 plan"
    ]


def test_build_warms_every_kernel_at_every_served_width(sg, monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    s = isp.IndexerTpSplit(
        world=4, rank=0, rows_per_req=RPR, widths=(24, 28, 48), first_layer=FIRST
    )
    s.build(device="cpu")
    # the SM count from SGLang; 24 rows is not served
    assert s._num_sms == 148
    assert sg.schedules == [
        ((2, RPR), 64, 148),
        ((8, 1), 64, 148),
        ((3, RPR), 64, 148),
        ((12, 1), 64, 148),
    ]
    assert sg.plans == [(8,), (12,)]
    monkeypatch.setattr(isp, "_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="inside CUDA-graph capture"):
        s.build(device="cpu")


def test_the_split_refuses_what_it_cannot_split():
    with pytest.raises(ValueError, match="attention TP > 1"):
        isp.IndexerTpSplit(
            world=1, rank=0, rows_per_req=RPR, widths=(28,), first_layer=0
        )
    with pytest.raises(ValueError, match="outside"):
        isp.IndexerTpSplit(
            world=4, rank=4, rows_per_req=RPR, widths=(28,), first_layer=0
        )
    s = isp.IndexerTpSplit(
        world=4, rank=0, rows_per_req=RPR, widths=(26, 28), first_layer=0
    )
    assert s.reasons == {26: "26 rows, below 28"}
    s = isp.IndexerTpSplit(
        world=4, rank=0, rows_per_req=RPR, widths=(30,), first_layer=0, min_rows=8
    )
    assert s.reasons == {30: "30 rows are not whole requests of 4 rows"}


def test_build_reasons():
    assert (
        isp.build_reasons(
            attn_tp_size=4, attn_dcp_size=1, topk_v2=True, fused_topk=True
        )
        == []
    )
    why = isp.build_reasons(
        attn_tp_size=1, attn_dcp_size=2, topk_v2=False, fused_topk=True
    )
    assert why[:2] == ["attention TP 1", "decode context parallelism"]
    assert "fused top-k v2" in why[2]


@pytest.mark.parametrize(
    "widths, rpr, world, want",
    [
        ((28, 32, 48), 4, 4, {32, 48}),  # 7 requests over 4 ranks: 2 each
        ((42,), 6, 4, {48}),
        ((24,), 6, 4, set()),  # below MIN_ROWS
    ],
)
def test_the_gather_rows_pad_every_served_width_to_whole_rank_slots(
    widths, rpr, world, want
):
    s = isp.IndexerTpSplit(
        world=world, rank=0, rows_per_req=rpr, widths=widths, first_layer=0
    )
    assert s.gathered_rows() == want


def test_create_reads_the_attention_tp_group(monkeypatch, caplog):
    par = SimpleNamespace(attn_tp_size=4, attn_tp_rank=2, attn_dcp_size=1, tp_rank=0)
    mod = ModuleType("sglang.srt.runtime_context")
    mod.get_parallel = lambda: par
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    backend = SimpleNamespace(should_use_topk_v2=lambda: True)
    s = isp.create(
        widths=(28,), rows_per_req=RPR, first_layer=FIRST, topk_backend=backend
    )
    assert (s.world, s.rank, s.first_layer, s.widths) == (4, 2, FIRST, (28,))
    par.attn_tp_size = 1
    with caplog.at_level("INFO", logger=isp.logger.name):
        assert (
            isp.create(
                widths=(28,), rows_per_req=RPR, first_layer=FIRST, topk_backend=backend
            )
            is None
        )
    assert "dp.attn_tp_indexer_split not applied: attention TP 1" in caplog.text


def test_the_first_indexer_layer_skips_the_skip_topk_layers():
    def layer(i, skip):
        return SimpleNamespace(self_attn=SimpleNamespace(layer_id=i, skip_topk=skip))

    mm = SimpleNamespace(
        start_layer=0,
        end_layer=3,
        layers=[layer(0, True), layer(1, True), layer(2, False)],
    )
    assert isp.first_indexer_layer(SimpleNamespace(model=mm)) == 2
    mm.layers[2].self_attn.skip_topk = True
    assert isp.first_indexer_layer(SimpleNamespace(model=mm)) is None
