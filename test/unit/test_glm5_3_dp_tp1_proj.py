# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot dp.tp1_proj_tgv (glm5_3/dp/tp1_proj.py) on CPU with SGLang faked: where it
applies (attention TP 1 at any TP size, weight rows TGV can load, the cutedsl BF16
backend, no remote-instance weight transfer), the shapes it routes to TGV, its build
(the TGV registration and the padded o_proj storage) and the DP build's call of it."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3 import dp
from sgl_nvidia_mega.glm5_3.dp import tp1_proj


def _module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


_GLM = SimpleNamespace(
    num_attention_heads=64,
    qk_nope_head_dim=192,
    qk_rope_head_dim=64,
    v_head_dim=256,
    hidden_size=6144,
    q_lora_rank=2048,
)


def test_the_tgv_shapes_are_the_attention_tp1_projections():
    assert tp1_proj.tgv_shapes(_GLM) == {"o_proj": (6144, 16384), "q_b": (16384, 2048)}


_TRANSFER = "remote_instance_weight_loader_start_seed_via_transfer_engine"


@pytest.mark.parametrize(
    "tp, attn_tp, cutedsl, model, want",
    [
        (2, 1, True, {}, None),
        (4, 1, True, {}, None),
        (8, 1, True, {}, None),
        (16, 1, True, {}, None),
        (32, 4, True, {}, "attention TP"),
        (8, 1, False, {}, "BF16 GEMM backend"),
        # remote-instance weight transfer: the slot declines, the server still starts
        (8, 1, True, {_TRANSFER: True}, "remote-instance weight transfer"),
        (8, 1, True, {"load_format": "remote_instance"}, "remote-instance"),
    ],
)
def test_the_slot_applies_at_attention_tp1(
    monkeypatch, tp, attn_tp, cutedsl, model, want
):
    cfg = SimpleNamespace(**{"load_format": "auto", _TRANSFER: False, **model})
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_parallel=lambda: SimpleNamespace(attn_tp_size=attn_tp, tp_size=tp),
        get_model=lambda: cfg,
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.quantization.unquant",
        get_bf16_gemm_backend=lambda: SimpleNamespace(is_cutedsl=lambda: cutedsl),
    )
    why = tp1_proj.build_reason(_GLM)
    assert why is None if want is None else want in why


def test_the_slot_needs_weight_rows_tgv_can_load(monkeypatch):
    cfg = SimpleNamespace(load_format="auto", **{_TRANSFER: False})
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_parallel=lambda: SimpleNamespace(attn_tp_size=1, tp_size=4),
        get_model=lambda: cfg,
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.quantization.unquant",
        get_bf16_gemm_backend=lambda: SimpleNamespace(is_cutedsl=lambda: True),
    )
    # q_lora_rank 2044: the q_b weight's rows are not 16 B multiples
    config = SimpleNamespace(**{**vars(_GLM), "q_lora_rank": 2044})
    why = tp1_proj.build_reason(config)
    assert why == (
        "TGV loads weight rows of a multiple of 8 BF16 values (16 B), not "
        "q_b [16384, 2044]"
    )


def test_the_build_registers_tgv_and_pads_each_bf16_o_proj(monkeypatch):
    registered = {}
    _module(
        monkeypatch,
        "sglang.kernels.ops.gemm.cutedsl_bf16_gemm",
        register_tgv_m_ranges=registered.update,
    )
    _module(
        monkeypatch,
        "sglang.kernels.plugin_kernels.megakernel.spec",
        WeightRelayout=lambda params, row_pad: (params, row_pad),
    )
    dtypes = [torch.bfloat16, torch.float32, torch.bfloat16]
    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(
                o_proj=SimpleNamespace(weight=torch.zeros(2, 4, dtype=d))
            )
        )
        for d in dtypes
    ]
    model = SimpleNamespace(
        config=_GLM,
        model=SimpleNamespace(layers=[None, *layers], start_layer=1, end_layer=4),
    )
    seen = []

    def relayout(specs):
        seen.extend(specs)
        return [
            torch.zeros(6144, 16384 + 128, dtype=torch.bfloat16, device="meta")
            for _ in specs
        ]

    done = tp1_proj.build(model, SimpleNamespace(relayout_weights=relayout))
    assert registered == {
        (6144, 16384): ((32, 128, None),),
        (16384, 2048): ((32, 128, None),),
    }
    assert seen == [
        (("model.layers.1.self_attn.o_proj.weight",), 128),
        (("model.layers.3.self_attn.o_proj.weight",), 128),
    ]
    assert "in 2 layers" in done and "+3.0 MiB" in done


@pytest.mark.parametrize(
    "listed, why, binding, built",
    [
        (True, None, object(), True),
        (False, None, object(), False),
        (True, "attention TP is not 1", object(), False),
        (True, None, None, False),
    ],
)
def test_the_dp_build_runs_it_where_it_applies(
    monkeypatch, caplog, listed, why, binding, built
):
    from sgl_nvidia_mega.glm5_3 import runtime

    slots = {tp1_proj.SLOT} if listed else set()
    monkeypatch.setattr(runtime, "SLOTS", frozenset(slots))
    monkeypatch.setattr(tp1_proj, "build_reason", lambda config: why)
    calls = []
    monkeypatch.setattr(
        tp1_proj, "build", lambda model, b: calls.append((model, b)) or "built"
    )
    model = SimpleNamespace(config=_GLM)
    with caplog.at_level("INFO", logger=dp.logger.name):
        dp._tp1_proj(model, SimpleNamespace(binding=binding), True)
    assert calls == ([(model, binding)] if built else [])
    if built:
        assert "dp.tp1_proj_tgv: built" in caplog.text
    elif listed:
        assert "dp.tp1_proj_tgv not applied" in caplog.text
        if binding is None:
            assert "SGLang passed no binding" in caplog.text
