# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""``ll.moe`` on a checkpoint whose dense layers hold quantized linears, on CPU.

nvidia/GLM-5.3-NVFP4 quantizes the linears of its dense layers 0-2 to FP8. ``ll.moe``
builds one family for every MLP layer, so one such layer declined it on all 75 MoE
layers. The opt-in slot ``ll.moe.quantized_dense`` serves those layers instead:

- the slot is an opt-in (listed only), known to the slot check;
- without it the family declines exactly as before, naming the first quantized
  layer; with it the dense layers are served, and every other dense refusal stands;
- a quantized ``down_proj`` runs on its own quant method
  (``quant_method.apply(down_proj, x, bias=None)``, the call SGLang's
  ``RowParallelLinear.forward`` makes before its all-reduce), never on ``ll.gemm``,
  and is not built there; a BF16 one keeps ``ll.linear("dense_down")``;
- the test hook ``SGLANG_NVIDIA_MEGAKERNEL_GLM_DENSE_PARITY`` (the GPU check of the
  served dense layers against SGLang's own forward) runs at the build only when set,
  and reports every differing (layer, rows).
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3 import ll, runtime, units
from sgl_nvidia_mega.glm5_3.ll import moe
from sgl_nvidia_mega.glm5_3.registry import DeclinedFamily

UNIT = moe.QUANTIZED_DENSE_UNIT
FP8 = torch.float8_e4m3fn


class _QuantMethod:
    """A linear method that records ``apply`` calls."""

    def __init__(self, calls):
        self.calls = calls

    def apply(self, layer, x, bias=None):
        self.calls.append((layer, x, bias))
        return x + 1


def _linear(dtype, calls=None, **attrs):
    lin = SimpleNamespace(
        weight=torch.empty((4, 4), dtype=dtype),
        bias=None,
        input_is_parallel=True,
        quant_method=_QuantMethod([] if calls is None else calls),
    )
    vars(lin).update(attrs)
    return lin


class _FakeMLP:
    """Stands in for SGLang's DeepseekV2MLP (the family checks isinstance)."""

    def __init__(self, dtype, calls=None, **attrs):
        self.gate_up_proj = _linear(dtype)
        self.down_proj = _linear(dtype, calls)
        self.swiglu_limit = None
        self.is_replicated = False
        vars(self).update(attrs)


class _FakeMoE:
    pass


@pytest.fixture
def deepseek_v2(monkeypatch):
    """The two MLP classes ``LlMoeFamily.of_model`` reads from SGLang's model."""
    mod = ModuleType("sglang.srt.models.deepseek_v2")
    mod.DeepseekV2MLP, mod.DeepseekV2MoE = _FakeMLP, _FakeMoE
    monkeypatch.setitem(sys.modules, "sglang.srt.models.deepseek_v2", mod)
    return mod


def _slots(monkeypatch, *extra):
    monkeypatch.setattr(
        runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS) | frozenset(extra)
    )


def _model(mlps):
    layers = [SimpleNamespace(mlp=m) for m in mlps]
    return SimpleNamespace(
        model=SimpleNamespace(start_layer=0, end_layer=len(layers), layers=layers)
    )


_PROFILE = SimpleNamespace(target=None, sms=None)


# ------------------------------------------------------------------ the slot


def test_the_unit_is_an_opt_in_slot(monkeypatch):
    assert UNIT in runtime.OPT_IN_SLOTS and UNIT not in runtime.SHIPPED_SLOTS
    assert UNIT in units.OPTIONS and UNIT in units.KNOWN
    _slots(monkeypatch)
    assert not units.enabled(UNIT)
    _slots(monkeypatch, UNIT)
    assert units.enabled(UNIT)
    assert not [r for r in runtime.slot_reasons() if "unknown slot" in r]


# ------------------------------------------------------------------ dense_reason


def test_bf16_dense_layers_are_served_either_way():
    for quantized in (False, True):
        assert moe.dense_reason(_FakeMLP(torch.bfloat16), quantized=quantized) is None


def test_a_quantized_dense_layer_declines_without_the_unit():
    # the reason the family has always given (base behaviour)
    assert moe.dense_reason(_FakeMLP(FP8)) == "dense gate_up_proj is not a bf16 linear"
    mlp = _FakeMLP(torch.bfloat16)
    mlp.down_proj = _linear(FP8)
    assert moe.dense_reason(mlp) == "dense down_proj is not a bf16 linear"


def test_a_quantized_dense_layer_is_served_with_the_unit():
    assert moe.dense_reason(_FakeMLP(FP8), quantized=True) is None
    mixed = _FakeMLP(torch.bfloat16)
    mixed.down_proj = _linear(FP8)
    assert moe.dense_reason(mixed, quantized=True) is None


@pytest.mark.parametrize(
    "linear, attrs, why",
    [
        ("gate_up_proj", {"quant_method": None}, "no quant method"),
        ("down_proj", {"bias": torch.zeros(4)}, "a bias"),
        ("down_proj", {"input_is_parallel": False}, "not split by rank"),
    ],
)
def test_a_quantized_linear_needs_what_its_stock_call_needs(linear, attrs, why):
    mlp = _FakeMLP(FP8)
    setattr(mlp, linear, _linear(FP8, **attrs))
    reason = moe.dense_reason(mlp, quantized=True)
    assert reason is not None and reason.startswith(f"dense {linear} ({FP8})")
    assert why in reason


def test_the_other_dense_refusals_stand_with_the_unit():
    assert moe.dense_reason(_FakeMLP(FP8, swiglu_limit=7.0), quantized=True) == (
        "a clamped SwiGLU"
    )
    assert moe.dense_reason(_FakeMLP(FP8, is_replicated=True), quantized=True) == (
        "a replicated dense MLP"
    )
    assert (
        moe.dense_reason(_FakeMLP(FP8, gate_up_proj=None), quantized=True)
        == "dense gate_up_proj is not a bf16 linear"
    )


# ------------------------------------------------------------------ the family


def test_the_family_declines_without_the_unit(monkeypatch, deepseek_v2):
    _slots(monkeypatch)
    model = _model([_FakeMLP(FP8) for _ in range(3)])
    family = moe._family(model, None, _PROFILE)
    assert isinstance(family, DeclinedFamily)
    assert family.reason == "layer 0: dense gate_up_proj is not a bf16 linear"


def test_the_family_serves_quantized_dense_layers_with_the_unit(
    monkeypatch, deepseek_v2
):
    _slots(monkeypatch, UNIT)
    mlps = [_FakeMLP(FP8) for _ in range(3)]
    family = moe._family(_model(mlps), None, _PROFILE)
    assert isinstance(family, moe.LlMoeFamily)
    assert family.dense == dict(enumerate(mlps)) and not family.layers


def test_the_unit_keeps_other_layer_refusals(monkeypatch, deepseek_v2):
    _slots(monkeypatch, UNIT)
    model = _model([_FakeMLP(FP8), SimpleNamespace()])
    family = moe._family(model, None, _PROFILE)
    assert isinstance(family, DeclinedFamily)
    assert family.reason == "layer 1: MLP SimpleNamespace"


def test_compile_builds_dense_down_for_bf16_layers_only(monkeypatch, caplog):
    built = []
    monkeypatch.setattr(
        ll,
        "build_linear",
        lambda role, module, rows, **kw: built.append((role, module)),
    )
    bf16, fp8 = _FakeMLP(torch.bfloat16), _FakeMLP(FP8)
    family = moe.LlMoeFamily({}, {0: fp8, 1: bf16})
    with caplog.at_level("INFO", logger=moe.logger.name):
        family.compile([6, 12])
    assert built == [("dense_down", bf16.down_proj)]
    assert "dense layers [0]: down_proj on its own quant method" in caplog.text
    assert UNIT in caplog.text


# ------------------------------------------------------------------ the forward


def _gate_up_and_act(mlp, calls):
    mlp.gate_up_proj = lambda x: (calls.append(("gate_up", x)) or x * 2, None)
    mlp.act_fn = lambda h: calls.append(("act", h)) or h * 3


def test_a_quantized_down_proj_runs_its_own_quant_method(monkeypatch):
    def no_gemm(*a, **kw):
        raise AssertionError("ll.linear on a quantized down_proj")

    monkeypatch.setattr(ll, "linear", no_gemm)
    applied, calls = [], []
    mlp = _FakeMLP(FP8, applied)
    _gate_up_and_act(mlp, calls)
    x = torch.ones(2, 4)
    out = moe.dense_forward(mlp, x)
    assert [c[0] for c in calls] == ["gate_up", "act"]
    ((layer, h, bias),) = applied
    assert layer is mlp.down_proj and bias is None
    assert torch.equal(h, x * 6) and torch.equal(out, x * 6 + 1)


def test_a_bf16_down_proj_keeps_ll_linear(monkeypatch):
    seen = []
    monkeypatch.setattr(
        ll,
        "linear",
        lambda role, module, x, **kw: seen.append((role, module)) or x,
    )
    mlp = _FakeMLP(torch.bfloat16)
    _gate_up_and_act(mlp, [])
    moe.dense_forward(mlp, torch.ones(2, 4))
    assert seen == [("dense_down", mlp.down_proj)]


# ------------------------------------------------------------------ the parity test hook


class _GateUp:
    """A gate_up_proj of hidden width 4 (``input_size``, as SGLang's linears)."""

    input_size = 4

    def __call__(self, x):
        return x * 2, None


class _CallableMLP(_FakeMLP):
    """A quantized dense MLP whose own forward is the plain path ``dense_forward``
    copies, plus ``skew`` (0: equal; else the module's output moves by it)."""

    def __init__(self, skew=0.0):
        super().__init__(FP8)
        self.gate_up_proj = _GateUp()
        self.act_fn = lambda h: h * 3
        self.skew = skew

    def __call__(self, x):
        h = self.act_fn(self.gate_up_proj(x)[0])
        return (
            self.down_proj.quant_method.apply(self.down_proj, h, bias=None) + self.skew
        )


def _parity_mlp(skew=0.0):
    return _CallableMLP(skew)


def test_the_parity_hook_finds_the_copy_equal(caplog):
    dense = {0: _parity_mlp(), 2: _parity_mlp()}
    with caplog.at_level("INFO", logger=moe.logger.name):
        assert moe.dense_parity(dense, (6, 12)) == []
    assert "rank=0: 4 of 4 (layer, rows) bitwise equal" in caplog.text
    assert "layers [0, 2], rows [6, 12]; differ: none" in caplog.text


def test_the_parity_hook_names_each_difference(caplog):
    dense = {0: _parity_mlp(), 1: _parity_mlp(skew=0.5)}
    with caplog.at_level("INFO", logger=moe.logger.name):
        differ = moe.dense_parity(dense, (6,))
    assert [(i, rows) for i, rows, _ in differ] == [(1, 6)]
    assert differ[0][2] > 0
    assert "rank=0: 1 of 2 (layer, rows) bitwise equal" in caplog.text


def test_the_build_runs_the_parity_hook_only_when_set(monkeypatch):
    monkeypatch.setattr(ll, "build_linear", lambda *a, **kw: None)
    runs = []
    monkeypatch.setattr(
        moe, "dense_parity", lambda dense, widths: runs.append((sorted(dense), widths))
    )
    family = moe.LlMoeFamily({}, {0: _FakeMLP(FP8), 1: _FakeMLP(torch.bfloat16)})
    monkeypatch.delenv(moe.DENSE_PARITY_ENV, raising=False)
    family.compile([6])
    assert runs == []
    monkeypatch.setenv(moe.DENSE_PARITY_ENV, "1")
    family.compile([6, 12])
    assert runs == [([0], (6, 12))]
