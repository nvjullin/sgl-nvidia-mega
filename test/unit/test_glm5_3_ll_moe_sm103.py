# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Which SM103 TP4 MoE engines ``ll.moe`` builds, on CPU: every check that keeps an
engine from being built gives its reason, against the engine it concerns, and the build
logs it once."""

import logging
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.moe.utils import RoutingMethodType

from sgl_nvidia_mega.glm5_3.ll import moe as ll_moe
from sgl_nvidia_mega.glm5_3.moe import EXPERTS, HIDDEN, TOP_K

INTER = 512


def _layer():
    """A layer both engines take. The large weights are on the meta device: the checks
    read only their dtype, shape and layout."""
    alphas = torch.ones(EXPERTS)
    experts = SimpleNamespace(
        w13_weight=torch.empty(
            (EXPERTS, 2 * INTER, HIDDEN // 2), dtype=torch.uint8, device="meta"
        ),
        w2_weight=torch.empty(
            (EXPERTS, HIDDEN, INTER // 2), dtype=torch.uint8, device="meta"
        ),
        w13_weight_scale=torch.empty(
            EXPERTS * 2 * INTER * HIDDEN // 16,
            dtype=torch.float8_e4m3fn,
            device="meta",
        ),
        w2_weight_scale=torch.empty(
            EXPERTS * HIDDEN * INTER // 16, dtype=torch.float8_e4m3fn, device="meta"
        ),
        g1_alphas=alphas,
        g1_alphas_up=alphas.clone(),
        g2_alphas=alphas.clone(),
        w13_input_scale_quant=torch.ones(1),
        w2_input_scale_quant=torch.ones(1),
        moe_runner_config=SimpleNamespace(
            activation="silu",
            gemm1_clamp_limit=None,
            swiglu_limit=None,
            gemm1_alpha=None,
        ),
    )

    def linear(*shape):
        weight = torch.empty(shape, dtype=torch.bfloat16, device="meta")
        return SimpleNamespace(weight=weight)

    mlp = SimpleNamespace(
        experts=experts,
        gate=SimpleNamespace(e_score_correction_bias=torch.zeros(EXPERTS)),
        shared_experts=SimpleNamespace(
            gate_up_proj=linear(2 * INTER, HIDDEN), down_proj=linear(HIDDEN, INTER)
        ),
    )
    rargs = SimpleNamespace(
        n_group=1,
        routing_method_type=int(RoutingMethodType.DeepSeekV3),
        top_k=TOP_K,
    )
    return mlp, rargs


def _reasons(mlp, rargs, small=True, packed=True):
    return ll_moe.sm103_reasons(mlp, rargs, INTER, small, packed)


def test_both_engines_take_the_served_layer():
    assert _reasons(*_layer()) == ([], [], [])


@pytest.mark.parametrize(
    "name, value, reason",
    [
        ("w13_weight", None, "w13_weight is not contiguous uint8"),
        ("w2_weight_scale", None, "w2_weight_scale is not"),
        ("g1_alphas", torch.ones(EXPERTS, 1), "g1_alphas is not float32"),
        ("g2_alphas", None, "g2_alphas is not float32"),
        ("g1_alphas_up", torch.zeros(EXPERTS), "g1_alphas and g1_alphas_up differ"),
        ("w2_input_scale_quant", torch.ones(2), "w2_input_scale_quant is not one"),
    ],
)
def test_an_expert_tensor_keeps_both_engines_out(name, value, reason):
    mlp, rargs = _layer()
    setattr(mlp.experts, name, value)
    both, small, packed = _reasons(mlp, rargs)
    assert len(both) == 1 and reason in both[0]
    assert small == packed == []


@pytest.mark.parametrize(
    "name, value",
    [
        ("activation", "gelu"),
        ("gemm1_clamp_limit", 7.0),
        ("swiglu_limit", 7.0),
        ("gemm1_alpha", 1.0),
    ],
)
def test_a_runner_setting_keeps_both_engines_out(name, value):
    mlp, rargs = _layer()
    setattr(mlp.experts.moe_runner_config, name, value)
    both, _, _ = _reasons(mlp, rargs)
    assert len(both) == 1 and f"{name} {value}" in both[0]


def test_the_correction_bias_keeps_both_engines_out():
    mlp, rargs = _layer()
    mlp.gate.e_score_correction_bias = None
    both, _, _ = _reasons(mlp, rargs)
    assert both == [f"e_score_correction_bias is not float32 ({EXPERTS},)"]


def test_every_reason_is_named():
    mlp, rargs = _layer()
    mlp.experts.g1_alphas_up = torch.zeros(EXPERTS)
    mlp.experts.moe_runner_config.activation = "gelu"
    assert len(_reasons(mlp, rargs)[0]) == 2


def test_the_shared_expert_concerns_the_small_row_engine_only():
    mlp, rargs = _layer()
    mlp.shared_experts.down_proj.weight = torch.empty(1, device="meta")
    both, small, packed = _reasons(mlp, rargs)
    assert both == packed == []
    assert len(small) == 1 and "shared down_proj is not bfloat16" in small[0]
    assert _reasons(mlp, rargs, small=False) == ([], [], [])


@pytest.mark.parametrize(
    "name, value, reason",
    [
        ("n_group", 4, "4 expert groups"),
        ("routing_method_type", -1, "routing method -1"),
        ("top_k", TOP_K + 1, f"top_k {TOP_K + 1}, not {TOP_K}"),
    ],
)
def test_the_routing_concerns_the_packed_engine_only(name, value, reason):
    mlp, rargs = _layer()
    setattr(rargs, name, value)
    assert _reasons(mlp, rargs) == ([], [], [reason])
    assert _reasons(mlp, rargs, packed=False) == ([], [], [])


def test_the_build_logs_the_reason_once(caplog):
    pytest.importorskip("cutlass")
    layers = {}
    for i in (3, 4):
        mlp, rargs = _layer()
        mlp.experts.g1_alphas_up = torch.zeros(EXPERTS)
        layers[i] = (mlp, rargs)
    family = ll_moe.LlMoeFamily(layers, {})
    family.tp, family.sm, family.widths = 4, (10, 3), (6, 12)
    with caplog.at_level(logging.WARNING, logger=ll_moe.logger.name):
        family._compile_sm103()
    assert [r.getMessage() for r in caplog.records] == [
        "GLM LL MoE SM103 TP4: neither engine built (layer 3: g1_alphas and "
        "g1_alphas_up differ)"
    ]
    assert family.sm103_engine is None and family.sm103_packed_fn == {}
