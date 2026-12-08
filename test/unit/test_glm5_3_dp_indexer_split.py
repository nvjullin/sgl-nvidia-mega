# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DSA indexer top-k split over attention TP (glm5_3/dp/indexer_split.py), on CPU.

SGLang's DSA utilities, top-k v2 plan, attention-TP all-gather and CUDA streams are
faked: apart from the CUDA-only test at the end, nothing compiles or touches a GPU.

- ``device_plan`` deals every request to exactly one rank, heaviest context first in
  serpentine order (ties in batch order), at most ``ceil(requests / world)`` per rank,
  and maps each row to its place in the gathered rows;
- the split top-k of every rank, with the gather emulated across the ranks, equals the
  unsplit top-k for mixed lengths, both context-length layouts, every row count it
  serves and query rows past the metadata's (-1); the local top-k sees only local rows,
  local lengths (pads zero) and the narrowed layouts, and the rest of the metadata as is;
- a width or step it does not serve declines before any launch, naming the reason
  (logged once), and the build-time refusals name theirs;
- ``build`` allocates each served width's buffers and event and one side stream, warms
  every kernel at each width, refuses capture and a second build; a plan rewrites the
  buffers in place, a plan of an unbuilt width or before build raises, and a plan left
  unwaited stops the next one;
- the all-gather goes to the push all-gather first and to SGLang's attention-TP group
  when the push declines;
- on a CUDA device only (skipped elsewhere): the one-kernel row moves are bit for bit
  the ``index_select`` path they replace.
"""

import dataclasses
import importlib
import logging
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, List, Optional

import pytest
import torch

MOD = "sgl_nvidia_mega.glm5_3.dp.indexer_split"
TOPK = 8
PAGE = 4  # page-table columns per row
RPR = 4  # rows per request (verify tokens)


@dataclasses.dataclass(frozen=True)
class FakeDSAMetadata:
    """The DSAMetadata fields the split reads or passes through."""

    page_size: int
    cache_seqlens_int32: torch.Tensor
    cu_seqlens_q: torch.Tensor
    page_table_1: Optional[torch.Tensor]
    real_page_table: torch.Tensor
    dsa_extend_seq_lens_list: List[int]
    dsa_seqlens_expanded: torch.Tensor
    paged_mqa_schedule_metadata: Optional[torch.Tensor] = None
    paged_mqa_ctx_lens_2d: Optional[torch.Tensor] = None
    topk_v2_plan: Optional[torch.Tensor] = None
    indexer_page_table: Optional[torch.Tensor] = None


@dataclasses.dataclass(frozen=True)
class FakeIndexerMetadata:
    """The DSAIndexerMetadata fields the split replaces."""

    attn_metadata: Any
    paged_mqa_schedule_metadata: Optional[torch.Tensor] = None
    paged_mqa_ctx_lens_2d: Optional[torch.Tensor] = None
    indexer_page_table: Optional[torch.Tensor] = None


def _schedule(ctx, block, num_sms):
    # a fake DeepGEMM schedule: a function of its input only
    return torch.stack([ctx.sum(), ctx.new_tensor(block), ctx.new_tensor(num_sms)])


@pytest.fixture
def split(monkeypatch):
    """indexer_split imported against fake SGLang DSA utilities, top-k v2 plan and
    attention-TP all-gather, with CUDA streams and events faked."""
    state = SimpleNamespace(plans=[], schedules=[], gathers=[], joins=[], forks=[])

    utils = ModuleType("sglang.srt.layers.attention.dsa.utils")

    def schedule(ctx, block, num_sms):
        state.schedules.append((tuple(ctx.shape), block, num_sms))
        return _schedule(ctx, block, num_sms)

    utils.resolve_paged_mqa_logits_metadata_fn = lambda: schedule
    utils.resolve_num_sms = lambda: 148
    monkeypatch.setitem(sys.modules, utils.__name__, utils)

    topk = ModuleType("sglang.kernels.ops.attention.dsv4.topk")

    def plan_topk_v2(seq_lens, static_threshold=-1, *, out=None):
        state.plans.append((seq_lens, out))
        if out is None:
            out = seq_lens.new_empty((seq_lens.shape[0] + 1, 2))
        out[0, 0] = seq_lens.shape[0]
        out[0, 1] = seq_lens.sum()
        out[1:, 0] = torch.arange(seq_lens.shape[0])
        out[1:, 1] = seq_lens
        return out

    topk.plan_topk_v2 = plan_topk_v2
    monkeypatch.setitem(
        sys.modules, "sglang.kernels.ops.attention.dsv4", ModuleType("x")
    )
    monkeypatch.setitem(sys.modules, topk.__name__, topk)

    dpa = ModuleType("sglang.srt.layers.dp_attention")

    def attn_tp_all_gather_into_tensor(output, input):
        state.gathers.append((output, input))
        state.fallback(output, input)

    dpa.attn_tp_all_gather_into_tensor = attn_tp_all_gather_into_tensor
    monkeypatch.setitem(sys.modules, dpa.__name__, dpa)

    monkeypatch.delitem(sys.modules, MOD, raising=False)
    mod = importlib.import_module(MOD)

    class _Event:
        def __init__(self):
            self.records = 0

        def record(self):
            self.records += 1

    class _Fork:
        def __init__(self, stream):
            state.forks.append(stream)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(mod, "_new_stream", lambda device: ("stream", str(device)))
    monkeypatch.setattr(mod, "_new_event", _Event)
    monkeypatch.setattr(mod, "_forked", _Fork)
    monkeypatch.setattr(mod, "_join", lambda event: state.joins.append(event))
    monkeypatch.setattr(mod, "_capturing", lambda: False)
    state.mod = mod
    state.fallback = lambda output, input: None
    yield state
    sys.modules.pop(MOD, None)
    package, _, attr = MOD.rpartition(".")
    if hasattr(sys.modules.get(package), attr):
        delattr(sys.modules[package], attr)


def _dsa(**over):
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend

    args = dict(
        topk_backend=DSATopKBackend.SGL_KERNEL,
        use_fused_topk=True,
        dcp_size=1,
        index_kpool=1,
        hisparse=False,
    )
    args.update(over)
    return SimpleNamespace(**args)


def _batch(lens, *, ctx="request", rpr=RPR, seed=0, plan=True):
    """A verify batch of ``len(lens)`` requests (cache lengths ``lens``) with
    ``rpr`` rows each: (DSAMetadata, DSAIndexerMetadata, q rows, weights rows)."""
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
    real_page_table = page_rows.repeat_interleave(rpr, dim=0)
    if ctx == "request":
        ctx_2d = cache.view(-1, 1).expand(-1, rpr).contiguous()
    elif ctx == "row":
        ctx_2d = expanded.contiguous().view(-1, 1)
    else:
        ctx_2d = None
    meta = FakeDSAMetadata(
        page_size=64,
        cache_seqlens_int32=cache,
        cu_seqlens_q=torch.arange(reqs + 1, dtype=torch.int32) * rpr,
        page_table_1=torch.zeros((rows, 7), dtype=torch.int32),
        real_page_table=real_page_table,
        dsa_extend_seq_lens_list=[rpr] * reqs,
        dsa_seqlens_expanded=expanded,
        paged_mqa_schedule_metadata=None
        if ctx_2d is None
        else _schedule(ctx_2d, 64, 148),
        paged_mqa_ctx_lens_2d=ctx_2d,
        topk_v2_plan=torch.zeros((rows + 1, 2), dtype=torch.int32) if plan else None,
    )
    imeta = FakeIndexerMetadata(
        attn_metadata=meta,
        paged_mqa_schedule_metadata=meta.paged_mqa_schedule_metadata,
        paged_mqa_ctx_lens_2d=meta.paged_mqa_ctx_lens_2d,
    )
    q = torch.randint(-100, 100, (rows, 2, 4), generator=gen).to(torch.int8)
    weights = torch.rand((rows, 2, 1), generator=gen)
    return meta, imeta, q, weights


def _local_topk(seen=None):
    """A stand-in for the paged top-k: each row's output is a function of that row's
    query, gate, length and page-table row only (as the real kernels' are), and of the
    narrowed metadata's consistency, which it checks."""

    def topk(forward_batch, layer_id, q, weights, imeta):
        meta = imeta.attn_metadata
        rows = q.shape[0]
        lens = meta.dsa_seqlens_expanded
        assert lens.shape[0] == rows == meta.real_page_table.shape[0]
        assert sum(meta.dsa_extend_seq_lens_list) == rows
        assert imeta.paged_mqa_ctx_lens_2d is meta.paged_mqa_ctx_lens_2d
        assert imeta.paged_mqa_schedule_metadata is meta.paged_mqa_schedule_metadata
        if seen is not None:
            seen.append(imeta)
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


def _split(state, world=4, rank=0, widths=(28, 32, 48), **kw):
    s = state.mod.IndexerTpSplit(
        world=world, rank=rank, rows_per_req=RPR, widths=widths, **kw
    )
    s.build(device="cpu", index_heads=2, index_head_dim=4, topk=TOPK, warm=False)
    return s


def _emulate(state, splits, meta, imeta, q, weights, rows, **kw):
    """Every rank's split top-k, the all-gather emulated across the ranks."""
    seen: List[Any] = []
    local = _local_topk(seen)
    inputs = {}

    def record(rank):
        def gather(output, input):
            inputs[rank] = input.clone()
            return True

        return gather

    views = []
    for s in splits:
        view = s.plan(rows, meta, _dsa())
        assert view is not None
        views.append(view)
        s._all_gather = record(s.rank)
        s.topk(view, None, None, 0, q, weights, imeta, local_topk=local, **kw)
    gathered = torch.cat([inputs[r] for r in range(len(splits))])

    def deliver(output, input):
        output.copy_(gathered)
        return True

    outs = []
    for s, view in zip(splits, views):
        s._all_gather = deliver
        view.pending = True  # the same plan, waited for again
        outs.append(s.topk(view, None, None, 0, q, weights, imeta, local_topk=local))
    return outs, seen


def test_rows_per_rank():
    from sgl_nvidia_mega.glm5_3.dp.indexer_split import rows_per_rank

    assert rows_per_rank(28, 4, 4) == 8  # 7 requests -> 2 per rank
    assert rows_per_rank(32, 4, 4) == 8
    assert rows_per_rank(48, 4, 4) == 12
    assert rows_per_rank(27, 3, 4) == 9
    assert rows_per_rank(5, 1, 4) == 2


@pytest.mark.parametrize("n, world, rpr", [(7, 4, 4), (12, 4, 4), (9, 2, 3), (3, 4, 2)])
def test_device_plan_deals_every_request_once_heaviest_first(n, world, rpr):
    from sgl_nvidia_mega.glm5_3.dp.indexer_split import device_plan, rows_per_rank

    gen = torch.Generator().manual_seed(n * world)
    lens = torch.randint(0, 50, (n,), generator=gen, dtype=torch.int32)
    lens[1] = lens[0]  # a tie
    lens[-1] = 0  # zero weighs as one
    cap = rows_per_rank(n * rpr, rpr, world) // rpr
    plans = [
        device_plan(lens, rows_per_req=rpr, world=world, rank=r, cap_reqs=cap)
        for r in range(world)
    ]
    # the same plan on every rank and on every call
    for _, src in plans:
        assert torch.equal(src, plans[0][1])
    again = device_plan(
        lens, rows_per_req=rpr, world=world, rank=1 % world, cap_reqs=cap
    )
    assert torch.equal(again[0], plans[1 % world][0])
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


@pytest.mark.parametrize("ctx", ["request", "row", None])
@pytest.mark.parametrize(
    "lens",
    [
        [5, 900, 33, 33, 0, 2048, 17],  # 28 rows: 7 requests, ties, an empty one
        [3000, 1, 2, 3, 4, 5, 6, 7],  # 32 rows
        [i * 37 % 701 for i in range(12)],  # 48 rows
    ],
)
def test_split_topk_equals_the_unsplit_topk(split, lens, ctx):
    meta, imeta, q, weights = _batch(lens, ctx=ctx)
    rows = len(lens) * RPR
    expect = _local_topk()(None, 0, q, weights, imeta)
    splits = [_split(split, rank=r) for r in range(4)]
    outs, seen = _emulate(split, splits, meta, imeta, q, weights, rows)
    for r, out in enumerate(outs):
        assert out.dtype == torch.int32 and torch.equal(out, expect), r
    # the local metadata: local rows, zero-length pads, the rest passed through
    view = splits[0].views[rows]
    local = seen[0].attn_metadata
    assert local.dsa_extend_seq_lens_list == [RPR] * view.cap_reqs
    assert local.cu_seqlens_q is meta.cu_seqlens_q
    assert local.page_table_1 is meta.page_table_1
    assert local.page_size == meta.page_size
    assert local.cache_seqlens_int32 is view.cache_seqlens
    assert local.dsa_seqlens_expanded is view.seqlens_expanded
    assert local.topk_v2_plan is view.topk_v2_plan
    assert torch.equal(
        local.real_page_table, meta.real_page_table.index_select(0, view.row_idx)
    )
    if ctx == "request":
        built = local.cache_seqlens_int32.view(-1, 1).expand(-1, RPR)
    elif ctx == "row":
        built = local.dsa_seqlens_expanded.view(-1, 1)
    if ctx is None:
        assert local.paged_mqa_ctx_lens_2d is None
        assert local.paged_mqa_schedule_metadata is None
    else:
        # the backend's layout applied to the local lengths
        assert torch.equal(local.paged_mqa_ctx_lens_2d, built)
        assert torch.equal(local.paged_mqa_schedule_metadata, _schedule(built, 64, 148))


def test_query_rows_past_the_metadata_are_minus_one(split):
    lens = [10, 20, 30, 40, 50, 60, 70]
    meta, imeta, q, weights = _batch(lens)
    pad_q = torch.cat([q, q[:3]])
    pad_w = torch.cat([weights, weights[:3]])
    expect = _local_topk()(None, 0, q, weights, imeta)
    splits = [_split(split, rank=r) for r in range(4)]
    outs, _ = _emulate(split, splits, meta, imeta, pad_q, pad_w, 28)
    for out in outs:
        assert out.shape == (31, TOPK)
        assert torch.equal(out[:28], expect) and bool((out[28:] == -1).all())


def test_the_gather_carries_nonzero_words(split):
    meta, imeta, q, weights = _batch([0, 0, 0, 0, 0, 0, 1])
    s = _split(split)
    seen = {}

    def gather(output, input):
        seen["input"] = input
        return True

    s._all_gather = gather
    view = s.plan(28, meta, _dsa())
    s.topk(view, None, None, 0, q, weights, imeta, local_topk=_local_topk())
    words = seen["input"].view(torch.int32)
    assert seen["input"].dtype == torch.bfloat16
    assert bool((words != 0).all())


def test_the_gather_falls_back_to_sglang_when_the_push_declines(split):
    meta, imeta, q, weights = _batch([4, 5, 6, 7, 8, 9, 10])
    expect = _local_topk()(None, 0, q, weights, imeta)
    calls = []

    def push(output, input):
        calls.append(input.shape)
        return False

    splits = [_split(split, rank=r, all_gather=push) for r in range(4)]
    # one rank's view of the group: every rank sends the same plan's rows
    encoded = {}
    for s in splits:
        view = s.plan(28, meta, _dsa())
        split.fallback = lambda o, i, r=s.rank: encoded.__setitem__(r, i.clone())
        s.topk(view, None, None, 0, q, weights, imeta, local_topk=_local_topk())
    gathered = torch.cat([encoded[r] for r in range(4)])
    split.fallback = lambda o, i: o.copy_(gathered)
    view = splits[2].views[28]
    view.pending = True
    out = splits[2].topk(
        view, None, None, 0, q, weights, imeta, local_topk=_local_topk()
    )
    assert torch.equal(out, expect)
    assert len(calls) == 5 and len(split.gathers) == 5


def test_the_default_local_topk_is_the_indexers(split):
    meta, imeta, q, weights = _batch([4, 5, 6, 7, 8, 9, 10])
    s = _split(split, world=2, widths=(28,), all_gather=lambda o, i: True)
    calls = []
    indexer = SimpleNamespace(
        _get_topk_paged=lambda *a: calls.append(a) or _local_topk()(*a)
    )
    view = s.plan(28, meta, _dsa())
    s.topk(view, indexer, "fb", 3, q, weights, imeta)
    ((fb, layer, q_local, w_local, local_meta),) = calls
    assert (fb, layer) == ("fb", 3)
    assert torch.equal(q_local, q.index_select(0, view.row_idx))
    assert torch.equal(w_local, weights.index_select(0, view.row_idx))
    assert local_meta.attn_metadata is view.local_attn


def test_build_allocates_every_served_width(split, caplog):
    s = split.mod.IndexerTpSplit(
        world=4, rank=1, rows_per_req=RPR, widths=(16, 24, 28, 30, 32, 48), log=True
    )
    assert s.reasons == {
        16: "16 rows, below 28",
        24: "24 rows, below 28",
        30: "30 rows are not whole requests of 4 rows",
    }
    assert [w for w in s.widths if s.serves(w)] == [28, 32, 48]
    with pytest.raises(RuntimeError, match="plan before build"):
        s.plan(28, None, None)
    with caplog.at_level(logging.INFO):
        s.build(
            device="cpu",
            index_heads=2,
            index_head_dim=4,
            topk=TOPK,
            warm=False,
            num_sms=132,
        )
    assert "widths [28, 32, 48]" in caplog.text
    assert s._stream == ("stream", "cpu") and s._num_sms == 132
    assert sorted(s.views) == [28, 32, 48]
    for rows, cap in ((28, 2), (32, 2), (48, 3)):
        view = s.views[rows]
        rmax = cap * RPR
        assert (view.num_rows, view.cap_reqs, view.rmax, view.num_reqs) == (
            rows,
            cap,
            rmax,
            rows // RPR,
        )
        for buf, shape, dtype in (
            (view.row_idx, (rmax,), torch.int64),
            (view.src_rows, (rows,), torch.int64),
            (view.cache_seqlens, (cap,), torch.int32),
            (view.seqlens_expanded, (rmax,), torch.int32),
            (view.topk_v2_plan, (rmax + 1, 2), torch.int32),
        ):
            assert buf.shape == shape and buf.dtype == dtype
    assert len({id(v.done) for v in s.views.values()}) == 3
    with pytest.raises(RuntimeError, match="built twice"):
        s.build(device="cpu", index_heads=2, index_head_dim=4, topk=TOPK, warm=False)


def test_build_refuses_capture(split, monkeypatch):
    monkeypatch.setattr(split.mod, "_capturing", lambda: True)
    s = split.mod.IndexerTpSplit(world=4, rank=0, rows_per_req=RPR, widths=(28,))
    with pytest.raises(RuntimeError, match="capture"):
        s.build(device="cpu", index_heads=2, index_head_dim=4, topk=TOPK)


def test_build_warms_every_kernel_at_every_width(split, monkeypatch):
    calls = []
    rows_mod = ModuleType("sgl_nvidia_mega.glm5_3.sm103.attention.indexer_split_rows")
    rows_mod.gather_rows_pair = lambda a, b, idx: calls.append(
        ("pair", tuple(a.shape), a.dtype, tuple(b.shape), b.dtype, idx)
    )
    rows_mod.decode_gathered_slots = lambda g, src, n, mask: calls.append(
        ("decode", tuple(g.shape), g.dtype, src, n, mask)
    )
    monkeypatch.setitem(sys.modules, rows_mod.__name__, rows_mod)
    monkeypatch.setattr(
        "sgl_nvidia_mega.glm5_3.sm103.attention.indexer_split_rows",
        rows_mod,
        raising=False,
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    s = split.mod.IndexerTpSplit(world=4, rank=0, rows_per_req=RPR, widths=(24, 28, 48))
    s.build(device="cpu", index_heads=32, index_head_dim=128, topk=2048)
    for rows in (28, 48):
        view = s.views[rows]
        assert (
            "pair",
            (rows, 32, 128),
            torch.float8_e4m3fn,
            (rows, 32, 1),
            torch.float32,
            view.row_idx,
        ) in calls
        assert (
            "decode",
            (4 * view.rmax, 2048),
            torch.int32,
            view.src_rows,
            rows,
            1 << 30,
        ) in calls
        assert ((view.cap_reqs, RPR), 64, 148) in split.schedules
        assert ((view.rmax, 1), 64, 148) in split.schedules
        assert any(out is view.topk_v2_plan for _, out in split.plans)
    assert len(calls) == 4 and len(split.schedules) == 4 and len(split.plans) == 2


def _reasons(state, meta, dsa, rows=28):
    s = _split(state, widths=(rows,))
    return state.mod.plan_reasons(s.views[rows], meta, dsa)


def test_plan_reasons(split, monkeypatch):
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend

    meta, *_ = _batch([1] * 7)
    assert _reasons(split, meta, _dsa()) == []
    route = "top-k v2 paged route"
    assert route in _reasons(split, meta, _dsa(use_fused_topk=False))[0]
    assert route in _reasons(split, meta, _dsa(hisparse=True))[0]
    assert (
        route in _reasons(split, meta, _dsa(topk_backend=DSATopKBackend.FLASHINFER))[0]
    )
    assert "index K-pools" in _reasons(split, meta, _dsa(dcp_size=2))[0]
    assert "index K-pools" in _reasons(split, meta, _dsa(index_kpool=2))[0]
    no_plan, *_ = _batch([1] * 7, plan=False)
    assert _reasons(split, no_plan, _dsa()) == ["the metadata has no top-k v2 plan"]
    # 8 requests where the step has 28 rows
    eight, *_ = _batch([1] * 8)
    assert "holds 8 requests and 32 rows" in _reasons(split, eight, _dsa())[0]
    per_req = dataclasses.replace(meta, real_page_table=meta.real_page_table[::RPR])
    assert "page table has 7 rows" in _reasons(split, per_req, _dsa())[0]
    odd = dataclasses.replace(meta, paged_mqa_ctx_lens_2d=torch.zeros((28, 2)))
    assert "context lengths of shape (28, 2)" in _reasons(split, odd, _dsa())[0]
    hs = dataclasses.replace(meta, indexer_page_table=torch.zeros((5, 3)))
    assert "indexer page table of 5 rows" in _reasons(split, hs, _dsa())[0]
    from sglang.srt.environ import envs

    with envs.SGLANG_DSA_FUSE_TOPK.override(False):
        assert route in _reasons(split, meta, _dsa())[0]


def test_declines_return_none_before_any_launch_and_log_once(split, caplog):
    meta, imeta, q, weights = _batch([1] * 7)
    s = split.mod.IndexerTpSplit(
        world=4, rank=0, rows_per_req=RPR, widths=(24, 28), log=True
    )
    s.build(device="cpu", index_heads=2, index_head_dim=4, topk=TOPK, warm=False)
    with caplog.at_level(logging.INFO):
        assert s.plan(24, meta, _dsa()) is None
        assert s.plan(24, meta, _dsa()) is None
        assert s.plan(28, meta, _dsa(use_fused_topk=False)) is None
    assert caplog.text.count("unsplit top-k at 24 rows: 24 rows, below 28") == 1
    assert "unsplit top-k at 28 rows: the indexer top-k" in caplog.text
    assert split.forks == [] and split.plans == []
    with pytest.raises(RuntimeError, match="width 36 was not built"):
        s.plan(36, meta, _dsa())


def test_plans_rewrite_the_buffers_in_place_and_must_be_waited_for(split):
    s = _split(split)
    meta, imeta, q, weights = _batch([1, 2, 3, 4, 5, 6, 7])
    view = s.plan(28, meta, _dsa())
    ptrs = [
        b.data_ptr() for b in (view.row_idx, view.src_rows, *view.buffers().values())
    ]
    assert view.pending and view.done.records == 1 and split.forks == [s._stream]
    with pytest.raises(RuntimeError, match="never waited for"):
        s.plan(28, meta, _dsa())
    s.wait(view)
    s.wait(view)
    assert split.joins == [view.done] and not view.pending
    first = view.row_idx.clone()
    meta2, *_ = _batch([70, 60, 50, 40, 30, 20, 10])
    assert s.plan(28, meta2, _dsa()) is view
    assert ptrs == [
        b.data_ptr() for b in (view.row_idx, view.src_rows, *view.buffers().values())
    ]
    assert not torch.equal(first, view.row_idx)
    # rank 0 of 4 holds the heaviest request and one pad slot (7 requests)
    local, _ = split.mod.device_plan(
        meta2.cache_seqlens_int32, rows_per_req=RPR, world=4, rank=0, cap_reqs=2
    )
    assert local.tolist() == [0, -1]
    assert view.seqlens_expanded.tolist() == [67, 68, 69, 70, 0, 0, 0, 0]
    assert view.cache_seqlens.tolist() == [70, 0]
    # the split top-k waits for the plan itself
    s.topk(view, None, None, 0, q, weights, imeta, local_topk=_local_topk())
    assert split.joins == [view.done, view.done] and not view.pending


def test_the_split_refuses_what_it_cannot_split(split):
    with pytest.raises(ValueError, match="attention TP > 1"):
        split.mod.IndexerTpSplit(world=1, rank=0, rows_per_req=RPR, widths=(28,))
    with pytest.raises(ValueError, match="outside"):
        split.mod.IndexerTpSplit(world=4, rank=4, rows_per_req=RPR, widths=(28,))
    with pytest.raises(ValueError, match="rows per request"):
        split.mod.IndexerTpSplit(world=4, rank=0, rows_per_req=0, widths=(28,))


def test_build_reasons():
    from sgl_nvidia_mega.glm5_3.dp.indexer_split import build_reasons

    ok = dict(attn_tp_size=4, attn_dcp_size=1, topk_v2=True, fused_topk=True)
    assert build_reasons(**ok) == []
    assert build_reasons(**{**ok, "attn_tp_size": 1}) == ["attention TP 1"]
    assert build_reasons(**{**ok, "attn_dcp_size": 2}) == ["decode context parallelism"]
    assert "fused top-k v2" in build_reasons(**{**ok, "topk_v2": False})[0]
    assert "fused top-k v2" in build_reasons(**{**ok, "fused_topk": False})[0]


def test_create_reads_the_attention_tp_group(split, monkeypatch):
    from sglang.srt import runtime_context
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend

    parallel = SimpleNamespace(
        tp_rank=5, attn_tp_size=4, attn_tp_rank=1, attn_dcp_size=1
    )
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        runtime_context,
        "get_exec",
        lambda: SimpleNamespace(kernel=SimpleNamespace(dsa_topk_backend="sgl-kernel")),
    )
    s = split.mod.create(widths=(28, 32), rows_per_req=RPR)
    assert (s.world, s.rank, s.rows_per_req, s.widths, s._log) == (
        4,
        1,
        RPR,
        (28, 32),
        False,
    )
    assert (
        split.mod.create(
            widths=(28,), rows_per_req=RPR, topk_backend=DSATopKBackend.FLASHINFER
        )
        is None
    )
    parallel.attn_tp_size = 1
    assert split.mod.create(widths=(28,), rows_per_req=RPR) is None


@pytest.mark.parametrize(
    "world, rpr, widths, want",
    [
        (2, 6, [24, 42], {48}),  # 24 < MIN_ROWS; 7 requests -> 4 a rank
        (2, 6, [36, 48], {36, 48}),
        (4, 6, [36, 60], {48, 72}),  # 6 -> 2 a rank; 10 -> 3 a rank
        (8, 6, [72], {96}),  # 12 requests -> 2 a rank
    ],
)
def test_the_gather_rows_pad_every_served_width_to_whole_rank_slots(
    split, world, rpr, widths, want
):
    s = split.mod.IndexerTpSplit(world=world, rank=0, rows_per_req=rpr, widths=widths)
    assert s.gathered_rows() == frozenset(want)


def test_the_push_gather_is_built_for_the_padded_rows(split):
    """The split's all-gather output (world * local slots) is a row count the
    attention-TP push collectives were built for, so its admission check passes."""
    from sgl_nvidia_mega.glm5_3.dp.attn_tp import AttnTpPush

    push = AttnTpPush.__new__(AttnTpPush)
    push._comm, push._rows = object(), frozenset({24, 42})  # the target widths
    s = split.mod.IndexerTpSplit(world=2, rank=0, rows_per_req=6, widths=[24, 42])
    with pytest.raises(RuntimeError, match="48 group rows were not built"):
        push._check_rows(48)
    push._rows = push._rows | s.gathered_rows()  # what build_attention adds
    push._check_rows(48)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (Triton kernels)")
def test_the_row_moves_equal_index_select_on_cuda():
    """sm103/attention/indexer_split_rows.py against the index_select path of
    IndexerTpSplit.topk, at a served width's shapes: 7 requests of 6 rows over attention
    TP 2 (rank 1; 24 local rows a rank, 48 gathered rows), the indexer's 32 heads of 128
    FP8 values with fp32 gates, a top-k of 2048 slots with -1s, and query rows past the
    plan's."""
    from sgl_nvidia_mega.glm5_3.dp.indexer_split import _GATHER_MASK, device_plan
    from sgl_nvidia_mega.glm5_3.sm103.attention.indexer_split_rows import (
        decode_gathered_slots,
        gather_rows_pair,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(0)
    reqs, rpr, world, rank, topk = 7, 6, 2, 1, 2048
    rows, cap = reqs * rpr, 4
    lens = torch.randint(1, 4096, (reqs,), generator=gen, device=dev, dtype=torch.int32)
    local_reqs, src_rows = device_plan(
        lens, rows_per_req=rpr, world=world, rank=rank, cap_reqs=cap
    )
    row_idx = (
        local_reqs.clamp(min=0)[:, None] * rpr + torch.arange(rpr, device=dev)
    ).reshape(-1)
    raw = torch.randint(
        0, 256, (rows, 32, 128), generator=gen, device=dev, dtype=torch.uint8
    )
    q = raw.view(torch.float8_e4m3fn)
    weights = torch.randn((rows, 32, 1), generator=gen, device=dev)

    q_local, weights_local = gather_rows_pair(q, weights, row_idx)
    assert q_local.dtype == q.dtype and q_local.shape == (cap * rpr, 32, 128)
    assert torch.equal(q_local.view(torch.uint8), raw.index_select(0, row_idx))
    assert torch.equal(weights_local, weights.index_select(0, row_idx))

    slots = torch.randint(
        -1,
        1 << 20,
        (world * cap * rpr, topk),
        generator=gen,
        device=dev,
        dtype=torch.int32,
    )
    pad = 3
    out = decode_gathered_slots(
        slots ^ _GATHER_MASK, src_rows, rows + pad, _GATHER_MASK
    )
    want = torch.cat([slots.index_select(0, src_rows), slots.new_full((pad, topk), -1)])
    assert torch.equal(out, want)
