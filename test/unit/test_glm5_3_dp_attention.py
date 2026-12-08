# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DP-attention step's attention group at attention TP > 1 (glm5_3.dp.attention):
the o_proj or its push after the attention steps, the hand-back to SGLang's module, and
where the uk_qpack / kmla kernels take the steps' place."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3.attention.step import AttentionStep
from sgl_nvidia_mega.glm5_3.dp import attention
from sgl_nvidia_mega.glm5_3.dp.executor import LayerContext


class _Ctx:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def __enter__(self):
        self.log.append(f"enter {self.name}")

    def __exit__(self, *a):
        self.log.append(f"exit {self.name}")


def _layer(log):
    attn = SimpleNamespace(
        maybe_use_decode_attn_tp=lambda fb: _Ctx(log, "decode_attn_tp"),
        o_proj=lambda x: (log.append(f"o_proj({x})") or f"o({x})", None),
    )
    return SimpleNamespace(self_attn=attn)


X = torch.zeros(8, 2)


def _step(rows=8):
    fb = SimpleNamespace(input_ids=torch.zeros(rows), forward_mode="verify")
    return LayerContext(
        forward_batch=fb, positions="pos", zero_allocator="za", view="view"
    )


class Steps(AttentionStep):
    def __init__(self, log):
        self.log = log

    def forward(self, layer, x, prev, step):
        self.log.append(f"steps({tuple(x.shape)}, {prev}, {step.view})")
        return "uv", "topk"


@pytest.fixture
def reasons(monkeypatch):
    from sgl_nvidia_mega.glm5_3.attention import step as step_mod

    got = {"why": []}
    monkeypatch.setattr(
        step_mod, "attention_step_reasons", lambda model, fb, view: got["why"]
    )
    mod = ModuleType("sglang.srt.runtime_context")
    mod.get_parallel = lambda: SimpleNamespace(tp_rank=0)
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    return got


def test_the_attention_steps_then_the_o_proj_or_its_push(reasons):
    log = []
    group = attention.TpAttention("model", Steps(log))
    assert not group.is_stock
    out, topk = group.forward(_layer(log), X, "prev", _step())
    assert (out, topk) == ("o(uv)", "topk")
    assert log == [
        "steps((8, 2), prev, view)",
        "enter decode_attn_tp",
        "o_proj(uv)",
        "exit decode_attn_tp",
    ]
    log.clear()
    pushed = attention.TpAttention(
        "model", Steps(log), oproj=lambda x, layer: log.append("push") or "ph"
    )
    assert pushed.forward(_layer(log), X, None, _step())[0] == "ph"
    assert "o_proj(uv)" not in log
    # a declined push runs the o_proj
    log.clear()
    declined = attention.TpAttention("model", Steps(log), oproj=lambda x, l: None)
    assert declined.forward(_layer(log), X, None, _step())[0] == "o(uv)"
    assert attention.TpAttention("model").is_stock


def test_the_o_proj_push_alone_builds_a_group_on_the_stock_steps():
    attn = SimpleNamespace(attn_mqa=SimpleNamespace(layer_id=3))
    model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[SimpleNamespace(self_attn=attn)], start_layer=0, end_layer=1
        )
    )
    calls = []
    collectives = SimpleNamespace(
        has_oproj_push=True,
        projection_reduce_scatter_push=lambda x, weight, *, norm: (
            calls.append((x, weight, norm)) or "ph"
        ),
    )
    group = attention.build_attention(
        model, set(), [24], rank0=True, collectives=collectives
    )
    assert type(group.steps) is AttentionStep and not group.is_stock
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(o_proj=SimpleNamespace(weight="w")),
        post_attention_layernorm="norm",
    )
    assert group.oproj("uv", layer) == "ph"
    assert calls == [("uv", "w", "norm")]
    # collectives without the push GEMM: SGLang's attention module
    without = SimpleNamespace(has_oproj_push=False)
    assert (
        attention.build_attention(model, set(), [24], rank0=True, collectives=without)
        is None
    )


@pytest.mark.parametrize("served", [{24: 21, 36: 23}, {}])
def test_the_o_proj_push_gemm_logs_the_rows_it_serves(monkeypatch, caplog, served):
    from sgl_nvidia_mega.glm5_3.sm103 import attn_tp as attn_tp_kernels

    fake = ModuleType("sgl_nvidia_mega.glm5_3.sm103.attn_tp.oproj_push")
    fake.build = lambda weight, rows, world_size: dict(served)
    fake.built_tactic = lambda index, m, n, k, world_size: served.get(m)
    fake.gemm_reduce_scatter_push = "launch"
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    monkeypatch.setattr(attn_tp_kernels, "oproj_push", fake, raising=False)
    attn = SimpleNamespace(o_proj=SimpleNamespace(weight=torch.zeros(6144, 4096)))
    model = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)], start_layer=0)
    )
    with caplog.at_level("INFO", logger=attention.logger.name):
        gemm = attention.oproj_push_gemm(model, [6, 24, 36, 48], 4, rank0=True)
    if served:
        assert gemm.launch == "launch"
        assert gemm.tactic(36, 6144, 4096) == 23
        assert gemm.tactic(48, 6144, 4096) is None
        assert "at group rows [24, 36] (TGV tactics [21, 23])" in caplog.text
    else:
        # nothing to push: no GEMM, so the collectives never offer the push
        assert gemm is None
        assert "dp.attn_tp_oproj_push not applied" in caplog.text


def test_a_width_sglang_leaves_runs_sglangs_attention(reasons, monkeypatch):
    from sgl_nvidia_mega.glm5_3.dp import executor

    log = []
    reasons["why"] = ["layer 3: not absorbed MLA"]
    monkeypatch.setattr(
        executor.DpAttention,
        "forward",
        lambda self, layer, x, prev, step: log.append("sglang") or ("s", None),
    )
    group = attention.TpAttention("model", Steps(log))
    assert group.forward(_layer(log), X, None, _step(8)) == ("s", None)
    reasons["why"] = []  # decided once per width
    assert group.forward(_layer(log), X, None, _step(8)) == ("s", None)
    assert group.forward(_layer(log), X, None, _step(16))[0] == "o(uv)"


def test_uk_qpack_replaces_the_absorb_and_rope_only_where_it_serves(monkeypatch):
    from sgl_nvidia_mega.glm5_3.dp import uk_qpack

    served = []

    class Uk:
        rows = (8,)

        def served(self, view, layer_ids, mode):
            served.append((view, layer_ids, mode))
            return True

        def __call__(self, **kw):
            return ("uk", kw["q_nope"], kw["kv_rows"], kw["loc"])

    monkeypatch.setattr(uk_qpack, "write_target", lambda view, i: ("kv", "loc"))
    steps = attention.KernelSteps(uk=Uk(), layer_ids=(0, 1))
    attn = SimpleNamespace(
        attn_mqa=SimpleNamespace(layer_id=1),
        rotary_emb=SimpleNamespace(cos_sin_cache="cs"),
        w_kc="wkc",
    )
    sc = SimpleNamespace(
        view="v", forward_batch=SimpleNamespace(forward_mode="m", positions="p")
    )
    q = torch.zeros(8, 2, 3)
    assert steps.q_absorb(attn, q, sc) is q  # pre-absorb: uk_qpack absorbs
    out = steps.rope_cache(attn, q, torch.zeros(8, 2, 1), None, None, sc)
    assert out == ("uk", q, "kv", "loc")
    assert served == [("v", (0, 1), "m")]  # decided once for the width
    # an unbuilt width takes the stock steps
    monkeypatch.setattr(AttentionStep, "q_absorb", lambda self, a, qn, s: "stock")
    assert steps.q_absorb(attn, torch.zeros(4, 2, 3), sc) == "stock"


def test_kmla_replaces_the_sparse_mla_where_it_serves(monkeypatch):
    calls = []

    class Kmla:
        def serves(self, rows):
            return rows == 8

        def check_view(self, dsa):
            calls.append("check")

        def forward(self, q, kv, pt, seq_lens, scale):
            calls.append((tuple(q.shape), tuple(kv.shape), tuple(pt.shape), scale))
            return torch.zeros(8, 2, 4)

    monkeypatch.setattr(AttentionStep, "sparse_mla", lambda *a: "trtllm")
    steps = attention.KernelSteps(kmla=Kmla())
    dsa = SimpleNamespace(physical_page_size=2, kv_cache_dim=6)
    view = SimpleNamespace(
        dsa=dsa,
        kv_pool=SimpleNamespace(get_key_buffer=lambda i: torch.zeros(4, 1, 6)),
        metadata=SimpleNamespace(dsa_cache_seqlens_int32=None, cache_seqlens_int32=1),
    )
    sc = SimpleNamespace(view=view)
    attn = SimpleNamespace(
        attn_mqa=SimpleNamespace(
            layer_id=0, tp_q_head_num=2, head_dim=6, scaling=0.5, k_scale_float=None
        ),
        num_local_heads=2,
        kv_lora_rank=4,
    )
    topk = torch.zeros(8, 2048, dtype=torch.int32)
    out = steps.sparse_mla(attn, torch.zeros(8, 12), topk, sc)
    assert tuple(out.shape) == (8, 2, 4)
    assert calls == ["check", ((8, 2, 6), (2, 2, 6), (8, 2048), 0.5)]
    assert steps.sparse_mla(attn, torch.zeros(4, 12), topk[:4], sc) == "trtllm"


@pytest.mark.parametrize(
    "heads, listed, applied", [(16, False, True), (32, False, False), (32, True, True)]
)
def test_uk_qpack_ships_at_16_heads_per_rank_and_above_runs_only_when_listed(
    monkeypatch, caplog, heads, listed, applied
):
    from sgl_nvidia_mega.glm5_3 import dp, runtime
    from sgl_nvidia_mega.glm5_3.dp import uk_qpack

    monkeypatch.setattr(uk_qpack, "setup_reasons", lambda **kw: [])
    monkeypatch.setattr(
        uk_qpack,
        "build",
        lambda **kw: SimpleNamespace(summary=lambda: "uk", rows=tuple(kw["rows"])),
    )
    monkeypatch.setattr(dp, "binding_lacks", lambda members: [])
    monkeypatch.setattr(runtime, "listed", lambda slot: listed)
    attn = SimpleNamespace(
        w_kc=torch.zeros(1),
        rotary_emb=SimpleNamespace(cos_sin_cache="cs", is_neox_style=False),
        num_local_heads=heads,
        attn_mqa=SimpleNamespace(layer_id=3),
    )
    model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[SimpleNamespace(self_attn=attn)], start_layer=0, end_layer=1
        )
    )
    with caplog.at_level("INFO", logger=attention.logger.name):
        group = attention.build_attention(
            model, {"dp.attn_tp_uk_qpack"}, [6, 12], rank0=True
        )
    if applied:
        assert group is not None and group.steps.uk is not None
    else:
        assert group is None
        assert (
            "dp.attn_tp_uk_qpack not applied: 32 attention heads per rank"
            in caplog.text
        )


def _indexer_step(view_split):
    md = SimpleNamespace(name="md")
    dsa = SimpleNamespace(indexer_metadata=lambda layer_id, fb: md)
    return SimpleNamespace(
        forward_batch="fb", view=SimpleNamespace(dsa=dsa), split_view=view_split
    ), md


@pytest.fixture
def capture(monkeypatch):
    mod = ModuleType("sglang.srt.state_capturer.indexer_topk")
    mod.maybe_capture_indexer_topk = lambda layer_id, t: ("captured", t)
    monkeypatch.setitem(sys.modules, mod.__name__, mod)


def test_the_split_and_the_discard_take_the_indexer_top_k(capture, monkeypatch):
    from sgl_nvidia_mega.glm5_3.sm103.attention import topk_v2_discard

    calls = []
    indexer = SimpleNamespace(
        _get_topk_paged=lambda fb, lid, q, w, md: calls.append(("local", md)) or "t"
    )
    attn = SimpleNamespace(layer_id=5, indexer=indexer)
    index_q = SimpleNamespace(q_fp8="q", weights="w")

    class Split:
        def topk(self, view, ix, fb, lid, q, w, md, *, local_topk):
            calls.append(("split", view, md))
            return local_topk(fb, lid, q, w, "local_md")

    monkeypatch.setattr(
        topk_v2_discard,
        "topk_transform",
        lambda md, logits, k: calls.append(("discard", md)) or "d",
    )
    steps = attention.KernelSteps(split=Split(), discard=True)
    step, md = _indexer_step("sv")
    assert steps.indexer(attn, index_q, None, step) == ("captured", "t")
    assert calls[0] == ("split", "sv", md)
    wrapped = calls[1][1]  # the split's local top-k got the discard metadata
    assert calls[1][0] == "local" and wrapped.topk_transform("l", 8) == "d"
    assert calls[2] == ("discard", "local_md")
    # no split view: the unsplit top-k on the discard metadata
    calls.clear()
    step, md = _indexer_step(None)
    steps.indexer(attn, index_q, None, step)
    assert calls[0][0] == "local" and calls[0][1]._inner is md
    # neither: the stock indexer; a skip-top-k layer (no index_q): stock
    monkeypatch.setattr(AttentionStep, "indexer", lambda self, *a: "stock")
    assert attention.KernelSteps().indexer(attn, index_q, None, step) == "stock"
    assert steps.indexer(attn, None, "prev", step) == "stock"


@pytest.mark.parametrize("backend, applied", [("sgl-kernel", True), ("torch", False)])
def test_the_discard_builds_where_sglangs_top_k_runs_v2(
    monkeypatch, caplog, backend, applied
):
    from sglang.srt import runtime_context

    from sgl_nvidia_mega.glm5_3.sm103.attention import topk_v2_discard

    built = []
    monkeypatch.setattr(topk_v2_discard, "build", lambda: built.append(1))
    monkeypatch.setattr(
        runtime_context,
        "get_exec",
        lambda: SimpleNamespace(kernel=SimpleNamespace(dsa_topk_backend=backend)),
    )
    attn = SimpleNamespace(attn_mqa=SimpleNamespace(layer_id=3))
    model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[SimpleNamespace(self_attn=attn)], start_layer=0, end_layer=1
        )
    )
    with caplog.at_level("INFO", logger=attention.logger.name):
        group = attention.build_attention(
            model, {"dp.attn_tp_topk_discard"}, [6, 12], rank0=True
        )
    if applied:
        assert group is not None and group.steps.discard and built == [1]
        assert "dp.attn_tp_topk_discard: the indexer top-k" in caplog.text
    else:
        assert group is None and built == []
        assert "dp.attn_tp_topk_discard not applied: the DSA top-k" in caplog.text


def test_the_split_plans_at_the_step_start_and_joins_at_its_end():
    calls = []

    class Split:
        def serves(self, rows):
            return rows == 8

        def plan(self, rows, metadata, dsa):
            calls.append(("plan", rows, metadata, dsa))
            return "sv"

        def wait(self, view):
            calls.append(("wait", view))

    group = attention.TpAttention("model", split=Split())
    assert not group.is_stock
    step = _step(8)
    step.view = SimpleNamespace(metadata="meta", dsa="dsa")
    group.begin(step)
    assert step.split_view == "sv"
    group.end(step)
    assert step.split_view is None
    assert calls == [("plan", 8, "meta", "dsa"), ("wait", "sv")]
    calls.clear()
    other = _step(6)
    group.begin(other)  # an unserved width: no plan
    group.end(other)
    assert calls == [("wait", None)]


@pytest.mark.parametrize(
    "case, want",
    [
        ("push", True),
        ("no_qkv", False),
        ("no_collectives", False),
        ("other_layer", False),
        ("sglang_width", False),
        ("declined", False),
        ("fp32", False),
        ("fp32_weight", False),
        ("strided_weight", False),
    ],
)
def test_the_qkv_a_push_is_the_steps_first_launch_where_it_applies(reasons, case, want):
    seen = []
    collectives = SimpleNamespace(
        qkv_a_push_applies=lambda m, n, k: seen.append((m, n, k)) or case != "declined"
    )
    weight = torch.zeros(5, 2, dtype=torch.bfloat16)
    if case == "fp32_weight":
        weight = weight.float()
    elif case == "strided_weight":
        weight = torch.zeros(2, 5, dtype=torch.bfloat16).t()
    qkv = SimpleNamespace(
        weights={3: weight},
        collectives=None if case == "no_collectives" else collectives,
    )
    steps = Steps([])
    if case != "no_qkv":
        steps.qkv = qkv
    if case == "sglang_width":
        reasons["why"] = ["layer 3: not absorbed MLA"]
    group = attention.TpAttention("model", steps)
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(layer_id=4 if case == "other_layer" else 3)
    )
    x = torch.zeros(4, 2, dtype=torch.float32 if case == "fp32" else torch.bfloat16)
    assert group.pushes_qkv_a(layer, x, _step(8)) is want
    if want:
        assert seen == [(4, 5, 2)]
