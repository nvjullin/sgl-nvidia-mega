# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The qkv_a projection gathered after the GEMM (glm5_3.dp.qkv_a) and the attention
steps that take it (dp.attention.KernelSteps): the weight relayout, the push / gather
routing and the split of the gathered projection."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3.attention.step import StepContext
from sgl_nvidia_mega.glm5_3.dp import attention, qkv_a

T = 2  # attention TP size


def _module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)


@pytest.fixture
def sg(monkeypatch):
    log = []
    _module(
        monkeypatch,
        "sglang.srt.layers.quantization.unquant",
        bf16_gemm_dispatch=lambda x, w, b: (
            log.append(("gemm", x.shape[0])) or x @ w.t()
        ),
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.dp_attention",
        attn_tp_all_gather_into_tensor=lambda out, y: (
            log.append("nccl_ag") or out.copy_(torch.cat([y] * T))
        ),
    )
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_parallel=lambda: SimpleNamespace(attn_tp_size=T),
    )
    return log


def _step(on_slices):
    return StepContext(
        forward_batch=None,
        positions=None,
        zero_allocator=None,
        input_on_slices=on_slices,
    )


def test_the_projection_pushes_gathers_or_projects_its_rows(sg):
    w = torch.ones(5, 3)
    attn = SimpleNamespace(layer_id=7)
    plain = qkv_a.QkvAGather({7: w}, {7: None})
    # the stack's first layer: its own rows
    out = plain.project(attn, torch.ones(4, 3), _step(False))
    assert out.shape == (4, 5) and sg == [("gemm", 4)]
    sg.clear()
    # a slice: the GEMM on the slice, then SGLang's gather
    out = plain.project(attn, torch.ones(2, 3), _step(True))
    assert out.shape == (4, 5) and sg == [("gemm", 2), "nccl_ag"]

    class Push:
        def __init__(self, pushed):
            self.pushed = pushed

        def projection_all_gather_pushed(self, x, weight, norms):
            sg.append(("push", norms))
            return self.pushed

        def all_gather(self, out, y):
            sg.append("push_ag")
            out.copy_(torch.cat([y] * T))
            return True

    sg.clear()
    got = SimpleNamespace(gathered="g", normed=("q", "k"))
    step = _step(True)
    pushed = qkv_a.QkvAGather({7: w}, {7: "norms"}, Push(got))
    assert pushed.project(attn, torch.ones(2, 3), step) == "g"
    assert step.pre_normed == ("q", "k") and sg == [("push", "norms")]
    # a declined push: the GEMM and the push all-gather
    sg.clear()
    declined = qkv_a.QkvAGather({7: w}, {7: None}, Push(None))
    out = declined.project(attn, torch.ones(2, 3), _step(True))
    assert out.shape == (4, 5) and sg == [("push", None), ("gemm", 2), "push_ag"]


def test_the_relayout_merges_the_indexed_layers_weights(monkeypatch):
    calls = []

    class Relayout:
        def __init__(self, params, row_pad=0):
            self.params = params

    _module(
        monkeypatch,
        "sglang.kernels.plugin_kernels.nvidia.spec",
        WeightRelayout=Relayout,
    )

    def layer(i, skip):
        return SimpleNamespace(
            self_attn=SimpleNamespace(
                layer_id=i,
                skip_topk=skip,
                fused_qkv_a_proj_with_mqa=SimpleNamespace(weight=f"qkv{i}"),
            )
        )

    model = SimpleNamespace(
        model=SimpleNamespace(
            start_layer=0,
            end_layer=3,
            layers=[layer(0, False), layer(1, True), layer(2, False)],
        )
    )
    binding = SimpleNamespace(
        relayout_weights=lambda specs: (
            calls.append([s.params for s in specs])
            or [f"merged{k}" for k in range(len(specs))]
        )
    )
    got = qkv_a.relayout(model, binding)
    assert got == {0: "merged0", 1: "qkv1", 2: "merged1"}
    assert calls == [
        [
            (
                "model.layers.0.self_attn.fused_qkv_a_proj_with_mqa.weight",
                "model.layers.0.self_attn.indexer.wk_weights_proj.weight",
            ),
            (
                "model.layers.2.self_attn.fused_qkv_a_proj_with_mqa.weight",
                "model.layers.2.self_attn.indexer.wk_weights_proj.weight",
            ),
        ]
    ]


def test_the_steps_split_the_gathered_projection_and_take_the_pushed_norms():
    class Qkv:
        layers = frozenset({3})

        def project(self, attn, x, step):
            step.pre_normed = ("qn", "kn")
            return torch.arange(2 * 9, dtype=torch.float32).view(2, 9)

    attn = SimpleNamespace(
        layer_id=3, q_lora_rank=2, kv_lora_rank=3, qk_rope_head_dim=1
    )
    steps = attention.KernelSteps(qkv=Qkv())
    step = _step(True)
    latent = steps.qkv_a(attn, None, step)
    assert latent.shape == (2, 6) and step.index_kw.shape == (2, 3)
    assert step.pre_normed == ("qn", "kn")
    # a layer without the merged projection cannot take a slice input
    other = SimpleNamespace(layer_id=4)
    with pytest.raises(RuntimeError, match="no gathered projection"):
        steps.qkv_a(other, None, _step(True))
    # the prologue takes the pushed norms instead of the q_a / kv_a norms
    calls = []
    attn.q_b_proj_forward = lambda q: calls.append(("q_b", q)) or "qb"
    attn._split_q_nope_pe = lambda q, latent_cache: (
        calls.append(("split", q, tuple(latent_cache.shape))) or ("qn_", "qp", "kp")
    )
    k_nope = torch.zeros(2, 3)
    step.pre_normed = ("q_normed", k_nope)
    out = steps.prologue(attn, latent, step)
    assert out.q_lora == "q_normed" and out.k_nope.shape == (2, 1, 3)
    assert calls == [("q_b", "q_normed"), ("split", "qb", (2, 4))]
