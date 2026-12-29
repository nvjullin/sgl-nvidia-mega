# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DP-attention step's attention slots (glm5_3.dp.attention), on CPU with the
kernels faked: uk_qpack in SGLang's ``mla_query_kv_write`` slot and kmla in its
``sparse_mla_decode`` slot each take the calls their build covers and decline every
other one before any launch, naming the reason once; the builds apply each kernel where
its setup takes it; the top-k discard builds where SGLang's top-k runs v2."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

# imported here, against SGLang's own runtime context (the fixture below fakes it), for
# the top-k discard's backend check
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend

from sgl_nvidia_mega.glm5_3.dp import attention
from sgl_nvidia_mega.glm5_3.sm103.attn_tp import oproj_push


@pytest.fixture(autouse=True)
def sglang(monkeypatch):
    mod = ModuleType("sglang.srt.runtime_context")
    mod.get_parallel = lambda: SimpleNamespace(tp_rank=0, attn_dcp_size=1)
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    attention._log_once.cache_clear()
    yield
    attention._log_once.cache_clear()


class _Uk:
    """uk_qpack built at 8 rows of 16 heads (K 192, N 512)."""

    rows = (8,)
    heads, k_dim, n_dim = 16, 192, 512

    def __init__(self):
        self.calls = []

    def kernel(self, rows):
        return "tcgen05" if rows in self.rows else None

    def __call__(self, **kw):
        self.calls.append(kw)
        return "q_fp8"


def _uk_call(rows=8, *, w_kc=None, kv_rows=None, loc=None):
    return dict(
        layer="layer",
        q_nope=torch.zeros(rows, 16, 192, dtype=torch.bfloat16),
        q_pe=torch.zeros(rows, 16, 64, dtype=torch.bfloat16),
        k_nope=torch.zeros(rows, 1, 512, dtype=torch.bfloat16),
        k_pe=torch.zeros(rows, 1, 64, dtype=torch.bfloat16),
        positions=torch.zeros(rows, dtype=torch.long),
        cos_sin_cache=torch.zeros(10, 64),
        w_kc=torch.zeros(16, 192, 512, dtype=torch.bfloat16) if w_kc is None else w_kc,
        kv_rows=torch.zeros(32, 1, 576, dtype=torch.uint8)
        if kv_rows is None
        else kv_rows,
        loc=torch.zeros(rows, dtype=torch.long) if loc is None else loc,
    )


def test_uk_qpack_takes_a_call_its_build_covers():
    uk = _Uk()
    slot = attention.UkQpackSlot(uk, role="target")
    call = _uk_call()
    assert slot(**call) == "q_fp8"
    (kw,) = uk.calls
    # the key buffer as [slots, 576] FP8 rows, where the stock door writes
    assert (
        kw["kv_rows"].shape == (32, 576) and kw["kv_rows"].dtype == torch.float8_e4m3fn
    )
    assert kw["kv_rows"].data_ptr() == call["kv_rows"].data_ptr()
    assert kw["loc"] is call["loc"] and kw["w_kc"] is call["w_kc"]
    assert "layer" not in kw


@pytest.mark.parametrize(
    "call, why",
    [
        (_uk_call(rows=4), "4 rows (built: [8])"),
        (_uk_call(w_kc=torch.zeros(8, 192, 512)), "W_UK (8, 192, 512)"),
        (
            _uk_call(kv_rows=torch.zeros(32, 656, dtype=torch.uint8)),
            "a (32, 656) torch.uint8 key buffer",
        ),
        (_uk_call(kv_rows=torch.zeros(32, 576)), "torch.float32 key buffer"),
        (_uk_call(loc=torch.zeros(4, dtype=torch.long)), "(4,) write slots for 8 rows"),
    ],
)
def test_uk_qpack_declines_a_call_it_cannot_take(caplog, call, why):
    uk = _Uk()
    slot = attention.UkQpackSlot(uk, role="target")
    with caplog.at_level("INFO", logger=attention.logger.name):
        assert slot(**call) is None
        assert slot(**call) is None
    assert uk.calls == []
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 1 and why in messages[0], messages
    assert "the target attention runs the W_UK bmm" in messages[0]


class _Kmla:
    heads = 16
    rows = (8,)

    def __init__(self):
        self.calls = []

    def serves(self, rows):
        return rows in self.rows

    def forward(self, q, kv_cache, page_table, seq_lens, sm_scale):
        self.calls.append((q, kv_cache, page_table, seq_lens, sm_scale))
        return torch.zeros(q.shape[0], 16, 512, dtype=torch.bfloat16)


def _kmla_call(rows=8, *, q=None, kv_cache=None, page_table=None, top_k=2048):
    return dict(
        layer="layer",
        q=torch.zeros(rows, 16, 576, dtype=torch.float8_e4m3fn) if q is None else q,
        kv_cache=(
            torch.zeros(4, 1, 64, 576, dtype=torch.uint8)
            if kv_cache is None
            else kv_cache
        ),
        page_table=(
            torch.zeros(rows, 2048, dtype=torch.int32)
            if page_table is None
            else page_table
        ),
        seq_lens="seq_lens",
        sparse_mla_top_k=top_k,
        bmm1_scale=0.25,
        max_seq_len=100,
    )


def test_kmla_takes_a_call_its_build_covers():
    kmla = _Kmla()
    out = attention.KmlaSlot(kmla, role="target")(**_kmla_call())
    # FlashInfer's output layout
    assert out.shape == (8, 1, 16, 512)
    ((q, kv, pt, seq_lens, scale),) = kmla.calls
    assert q.shape == (8, 16, 576) and kv.shape == (4, 1, 64, 576)
    assert pt.shape == (8, 2048) and seq_lens == "seq_lens" and scale == 0.25


@pytest.mark.parametrize(
    "call, why",
    [
        (_kmla_call(rows=4), "4 rows (served: [8])"),
        (
            _kmla_call(q=torch.zeros(8, 16, 576, dtype=torch.bfloat16)),
            "torch.bfloat16 query",
        ),
        (
            _kmla_call(q=torch.zeros(8, 32, 576, dtype=torch.float8_e4m3fn)),
            "a (8, 32, 576)",
        ),
        (
            _kmla_call(kv_cache=torch.zeros(4, 1, 64, 656, dtype=torch.uint8)),
            "raw FP8 rows of 576 bytes",
        ),
        (
            _kmla_call(page_table=torch.zeros(8, 1024, dtype=torch.int32), top_k=1024),
            "at top-k 1024",
        ),
        (
            _kmla_call(page_table=torch.zeros(8, 2048, dtype=torch.int64)),
            "torch.int64 page table",
        ),
    ],
)
def test_kmla_declines_a_call_it_cannot_take(caplog, call, why):
    kmla = _Kmla()
    slot = attention.KmlaSlot(kmla, role="draft")
    with caplog.at_level("INFO", logger=attention.logger.name):
        assert slot(**call) is None
        assert slot(**call) is None
    assert kmla.calls == []
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 1 and why in messages[0], messages
    assert "the draft sparse MLA runs TRT-LLM" in messages[0]


def _model(heads=16, k_scale=None):
    attn = SimpleNamespace(
        w_kc=torch.zeros(1),
        rotary_emb=SimpleNamespace(cos_sin_cache="cs", is_neox_style=False),
        num_local_heads=heads,
        attn_mqa=SimpleNamespace(layer_id=3, k_scale_float=k_scale),
        indexer=SimpleNamespace(index_topk=2048),
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    return SimpleNamespace(
        model=SimpleNamespace(
            layers=[SimpleNamespace(self_attn=attn)], start_layer=0, end_layer=1
        )
    )


def test_the_builds_read_the_target_layers_and_the_draft_decoder():
    layer = SimpleNamespace(self_attn="attn")
    target = SimpleNamespace(
        model=SimpleNamespace(
            layers=["other", layer, "other"], start_layer=1, end_layer=2
        )
    )
    assert attention._layers(target) == [layer]
    # a NextN draft (DeepseekModelNextN) has one decoder layer and no layer range
    assert attention._layers(SimpleNamespace(model=SimpleNamespace(decoder=layer))) == [
        layer
    ]


@pytest.mark.parametrize("heads, applied", [(16, True), (32, False)])
def test_uk_qpack_runs_up_to_16_heads_per_rank(monkeypatch, caplog, heads, applied):
    from sgl_nvidia_mega.glm5_3.dp import uk_qpack

    monkeypatch.setattr(uk_qpack, "setup_reasons", lambda **kw: [])
    monkeypatch.setattr(
        uk_qpack,
        "build",
        lambda **kw: SimpleNamespace(summary=lambda: "uk", rows=tuple(kw["rows"])),
    )
    with caplog.at_level("INFO", logger=attention.logger.name):
        slot = attention.build_uk_qpack(
            _model(heads), {uk_qpack.SLOT}, [6, 12], role="target"
        )
    if applied:
        assert isinstance(slot, attention.UkQpackSlot) and slot.uk.rows == (6, 12)
    else:
        assert slot is None
        assert (
            "dp.attn_tp_uk_qpack not applied to the target: 32 attention heads per rank"
            in caplog.text
        )
    assert attention.build_uk_qpack(_model(heads), set(), [6], role="target") is None


def test_kmla_builds_where_its_setup_takes_it(monkeypatch, caplog):
    from sgl_nvidia_mega.glm5_3.dp import kmla

    built = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    monkeypatch.setattr(
        kmla,
        "build",
        lambda **kw: built.append(kw["rows"]) or SimpleNamespace(summary=lambda: "k"),
    )
    with caplog.at_level("INFO", logger=attention.logger.name):
        slot = attention.build_kmla(
            _model(), {kmla.SLOT}, [6, 12], modes=("target_verify",), role="target"
        )
        assert isinstance(slot, attention.KmlaSlot) and built == [[6, 12]]
        # a layer that scales its KV: refused, logged
        assert (
            attention.build_kmla(
                _model(k_scale=2.0),
                {kmla.SLOT},
                [6],
                modes=("target_verify",),
                role="draft",
            )
            is None
        )
    assert "dp.attn_tp_kmla not applied to the draft: layers [3] scale their KV" in (
        caplog.text
    )


@pytest.mark.parametrize(
    "backend, env, served",
    [
        ("SGL_KERNEL", None, True),
        ("FLASHINFER", None, False),
        ("TORCH", None, False),
        ("SGL_KERNEL", "SGLANG_OPT_USE_TOPK_V2", False),
        ("SGL_KERNEL", "SGLANG_DSA_FUSE_TOPK", False),
    ],
)
def test_the_discard_reasons_name_a_server_whose_top_k_never_runs_v2(
    backend, env, served
):
    from contextlib import nullcontext

    from sglang.srt.environ import envs

    with getattr(envs, env).override(False) if env else nullcontext():
        why = attention.topk_discard_reasons(getattr(DSATopKBackend, backend))
    assert (why == []) is served
    if not served:
        assert why == [
            "the DSA top-k is not SGLang's fused top-k v2 (the sgl-kernel backend "
            "with SGLANG_OPT_USE_TOPK_V2 and SGLANG_DSA_FUSE_TOPK)"
        ]


@pytest.mark.parametrize("backend, applied", [("sgl-kernel", True), ("torch", False)])
def test_the_discard_builds_where_sglangs_top_k_runs_v2(
    monkeypatch, caplog, backend, applied
):
    from sgl_nvidia_mega.glm5_3.sm103.attention import topk_v2_discard

    built = []
    monkeypatch.setattr(topk_v2_discard, "build", lambda: built.append(1))
    sys.modules["sglang.srt.runtime_context"].get_exec = lambda: SimpleNamespace(
        kernel=SimpleNamespace(dsa_topk_backend=backend)
    )
    with caplog.at_level("INFO", logger=attention.logger.name):
        kernel = attention.build_topk_discard({attention.TOPK_DISCARD_SLOT})
    if applied:
        assert kernel is topk_v2_discard.topk_transform_paged_v2_discard
        assert built == [1]
        assert "dp.attn_tp_topk_discard: the indexer top-k" in caplog.text
    else:
        assert kernel is None and built == []
        assert "dp.attn_tp_topk_discard not applied: the DSA top-k" in caplog.text
    assert attention.build_topk_discard(set()) is None


def test_the_oproj_push_takes_the_layers_post_attention_norm():
    calls = []

    class Push:
        def projection_reduce_scatter_push(self, x, weight, *, norm):
            calls.append((x, weight, norm))
            return "placeholder" if norm == "norm7" else None

    slot = attention.OprojPushSlot(Push(), {7: "norm7", 8: "norm8"})
    o_proj = SimpleNamespace(weight="w")
    assert slot(SimpleNamespace(layer_id=7, o_proj=o_proj), "x") == "placeholder"
    # a declined push leaves the o_proj to SGLang
    assert slot(SimpleNamespace(layer_id=8, o_proj=o_proj), "x") is None
    assert calls == [("x", "w", "norm7"), ("x", "w", "norm8")]
    # a layer the build did not map (a draft's): SGLang's o_proj, nothing launched
    assert slot(SimpleNamespace(layer_id=9, o_proj=o_proj), "x") is None
    assert len(calls) == 2


@pytest.mark.parametrize("served", [{}, {8: 21, 12: 23}])
def test_the_oproj_push_gemm_builds_where_sglang_runs_tgv(monkeypatch, caplog, served):
    built = []
    monkeypatch.setattr(
        oproj_push,
        "build",
        lambda weight, rows, world: (
            built.append((tuple(weight.shape), rows, world)) or served
        ),
    )
    monkeypatch.setattr(
        oproj_push, "built_tactic", lambda index, m, n, k, world: served.get(m)
    )
    attn = SimpleNamespace(o_proj=SimpleNamespace(weight=torch.zeros(6144, 4096)))
    model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[SimpleNamespace(self_attn=attn)], start_layer=0, end_layer=1
        )
    )
    with caplog.at_level("INFO", logger=attention.logger.name):
        gemm = attention.oproj_push_gemm(model, [8, 12, 16], 4)
    assert built == [((6144, 4096), [8, 12, 16], 4)]
    if not served:
        assert gemm is None
        assert "dp.attn_tp_oproj_push not applied" in caplog.text
    else:
        assert gemm.tactic(12, 6144, 4096) == 23 and gemm.tactic(16, 6144, 4096) is None
        assert gemm.launch is oproj_push.gemm_reduce_scatter_push
        assert "at group rows [8, 12] (TGV tactics [21, 23])" in caplog.text


def test_the_oproj_norms_map_each_attention_to_its_layers_norm():
    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(layer_id=i), post_attention_layernorm=f"n{i}"
        )
        for i in (3, 4)
    ]
    model = SimpleNamespace(
        model=SimpleNamespace(layers=layers, start_layer=0, end_layer=2)
    )
    assert attention.oproj_norms(model) == {3: "n3", 4: "n4"}
