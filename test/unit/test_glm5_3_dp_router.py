# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The router masking the padded rows in its own launch (glm5_3/dp/router.py, SGLang's
moe_router_masks_padded_rows option), on CPU with SGLang's router faked:

- the warm-up runs SGLang's moe_fused_gate with a padding count once per distinct
  router config and row count, for the MoE layers on the fused-gate route only, and
  refuses capture;
- the target and draft builds set the option only with slot
  dp.router_mask_padded_rows, warming the MoE input's row counts.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3.dp import router


def _module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


class _TopK:
    def __init__(self, **cfg):
        base = dict(
            top_k=8,
            use_grouped_topk=True,
            num_expert_group=1,
            topk_group=1,
            renormalize=True,
            correction_bias=torch.zeros(256),
            routed_scaling_factor=2.5,
            apply_routed_scaling_factor_on_output=False,
            num_shared_topk_slots=0,
        )
        base.update(cfg)
        self.topk_config = SimpleNamespace(**base)


class _MoE:
    def __init__(self, **cfg):
        self.topk = _TopK(**cfg)


@pytest.fixture
def gate(monkeypatch):
    calls = []

    def moe_fused_gate(logits, bias, top_k, **kw):
        calls.append((tuple(logits.shape), logits.dtype, bias.shape[0], top_k, kw))

    _module(monkeypatch, "sglang.srt.layers.moe.topk", TopK=_TopK)
    _module(
        monkeypatch,
        "sglang.kernels.ops.moe.moe_fused_gate",
        moe_fused_gate=moe_fused_gate,
    )
    _module(monkeypatch, "sglang.srt.models.deepseek_v2", DeepseekV2MoE=_MoE)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return calls


def _model(*mlps):
    layers = [SimpleNamespace(mlp=m) for m in mlps]
    return SimpleNamespace(
        model=SimpleNamespace(layers=layers, start_layer=0, end_layer=len(layers))
    )


def test_the_warm_up_runs_each_router_config_at_each_row_count(gate):
    model = _model(
        object(),  # a dense layer
        _MoE(),
        _MoE(),  # the same config: warmed once
        _MoE(top_k=6),
        _MoE(num_expert_group=8, topk_group=4),  # the grouped route: not this one
        _MoE(num_shared_topk_slots=1),
        _MoE(correction_bias=None),
    )
    summary = router.warm(model, [6, 0, 2, 6])
    shapes = [(c[0], c[3]) for c in gate]
    assert shapes == [((2, 256), 8), ((6, 256), 8), ((2, 256), 6), ((6, 256), 6)]
    assert all(c[1] == torch.float32 for c in gate)
    kw = gate[1][4]
    assert kw["scoring_func"] == "sigmoid" and kw["renormalize"] is True
    assert kw["routed_scaling_factor"] == 2.5
    assert kw["apply_routed_scaling_factor_on_output"] is False
    # the padding count: every row but the last is real
    assert kw["num_token_non_padded"].tolist() == [5]
    assert "on 3 MoE layers; compiled for rows [2, 6]" in summary


def test_the_warm_up_reads_the_nextn_drafts_decoder(gate):
    nextn = SimpleNamespace(model=SimpleNamespace(decoder=SimpleNamespace(mlp=_MoE())))
    router.warm(nextn, [1])
    assert [c[0] for c in gate] == [(1, 256)]


def test_the_warm_up_refuses_capture(gate, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="before capture"):
        router.warm(_model(_MoE()), [4])
    assert gate == []


@pytest.mark.parametrize("listed", [False, True])
def test_the_builds_set_the_option_only_with_the_slot(gate, monkeypatch, listed):
    from sgl_nvidia_mega.glm5_3 import dp, runtime

    monkeypatch.setattr(runtime, "SLOTS", frozenset({router.SLOT} if listed else set()))
    rows = []
    monkeypatch.setattr(router, "warm", lambda model, r: rows.append(r) or "warmed")
    assert dp.router_mask("model", dp.moe_rows([6, 12], 4), rank0=False) is listed
    # a DP group's rows over attention TP 4, rounded either way
    assert rows == ([[1, 2, 3]] if listed else [])
