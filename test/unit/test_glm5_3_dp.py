# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The GLM-5.3 spec's DP-attention branch (glm5_3/dp), on CPU.

- the spec selects the branch whenever DP attention is on, before the TP-size
  branches (DP attention at TP16 is not the Rubin TP16 path);
- the branch admits attention TP 1 at TP 8 / 16 and attention TP 4 at TP 16 / 32,
  with EP = TP, the one-sided NVLink all-to-all and the CuTe DSL MoE runner, on GB300,
  in the decode role of a PD deployment or without PD, and names every refusal;
- the TP branches refuse expert parallelism, which the spec now lists as a feature;
- the built object serves no step (plan returns None), and the NextN draft covers no
  step under DP attention.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from sgl_nvidia_mega.glm5_3 import dp, draft, spec


def _cfg(tp, dp_size, ep=None, **over):
    args = {k: next(iter(sorted(v, key=str))) for k, v in dp.SERVER_ARGS.items()}
    args.update(
        moe_a2a_backend="flashinfer_nvlink_one_sided",
        moe_runner_backend="flashinfer_cutedsl",
        speculative_moe_runner_backend="flashinfer_trtllm",
        speculative_algorithm="EAGLE",
        kv_cache_dtype="fp8_e4m3",
        attention_backend="dsa",
        dsa_decode_backend="trtllm",
        disaggregation_mode="decode",
    )
    args.update(tp_size=tp, attn_dp_size=dp_size, ep_size=tp if ep is None else ep)
    args.update(over)
    return SimpleNamespace(**args)


@pytest.fixture
def isa(monkeypatch):
    """SGLang's device_isa, set per test (GB300 by default)."""
    mod = ModuleType("sglang.srt.kernel_plugins.nvidia.binding")
    mod.device_isa = lambda: isa.value
    isa.value = "sm_103"
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    return isa


@pytest.mark.parametrize(
    "tp, dp_size",
    [(8, 8), (16, 16), (16, 4), (32, 8)],
    ids=["dep8", "dep16", "mid", "ep32"],
)
def test_the_served_layouts_are_admitted(isa, tp, dp_size):
    assert dp.config_reasons(_cfg(tp, dp_size), None) == []
    assert dp.config_reasons(_cfg(tp, dp_size, disaggregation_mode="null"), None) == []


@pytest.mark.parametrize(
    "cfg, why",
    [
        (_cfg(8, 4), "attention TP 2"),
        (_cfg(32, 32), "attention TP 1"),
        (_cfg(4, 2), "TP4 with DP attention"),
        (_cfg(32, 8, ep=8), "EP size 8"),
        (_cfg(8, 8, moe_runner_backend="flashinfer_trtllm"), "moe_runner_backend"),
        (_cfg(8, 8, moe_a2a_backend="deepep"), "moe_a2a_backend"),
        (_cfg(8, 8, enable_dp_lm_head=True), "enable_dp_lm_head"),
        (_cfg(8, 8, disaggregation_mode="prefill"), "prefill role"),
    ],
)
def test_each_refusal_is_named(isa, cfg, why):
    reasons = dp.config_reasons(cfg, None)
    assert any(why in r for r in reasons), reasons
    assert all(r.startswith("glm5_3/dp: ") for r in reasons)


def test_only_gb300_is_served(isa):
    isa.value = "sm_107"
    assert any("sm_103" in r for r in dp.config_reasons(_cfg(8, 8), None))


def test_the_spec_selects_the_branch_before_the_tp_branches(monkeypatch):
    seen = []
    monkeypatch.setattr(dp, "config_reasons", lambda cfg, hf: seen.append(cfg) or ["x"])
    # DP attention at TP16 (the Rubin TP16 size) goes to glm5_3/dp
    cfg = _cfg(16, 4)
    assert spec._config_disable_reasons(cfg, None) == ["x"]
    assert seen == [cfg]


def test_the_tp_branches_refuse_expert_parallelism():
    assert spec.ep_reasons(SimpleNamespace(ep_size=8)) == [
        "expert parallelism (EP 8) is served with DP attention only"
    ]
    assert spec.ep_reasons(SimpleNamespace(ep_size=1)) == []
    assert spec.ep_reasons(SimpleNamespace()) == []


def test_the_spec_lists_the_features_and_sizes():
    from sgl_nvidia_mega.glm5_3.spec import Feature

    assert {Feature.DP_ATTENTION, Feature.EXPERT_PARALLEL} <= spec.SPEC.features
    assert dp.TP_SIZES <= spec.SPEC.requires.tp_sizes
    assert {Feature.DP_ATTENTION, Feature.EXPERT_PARALLEL} <= draft.SPEC.features


def _parallel(monkeypatch, *, attn_dp_enabled, tp_rank=0):
    mod = ModuleType("sglang.srt.runtime_context")
    par = SimpleNamespace(attn_dp_enabled=attn_dp_enabled, tp_rank=tp_rank)
    mod.get_parallel = lambda: par
    monkeypatch.setitem(sys.modules, mod.__name__, mod)


def test_the_built_object_serves_no_step(monkeypatch, caplog):
    _parallel(monkeypatch, attn_dp_enabled=True)
    with caplog.at_level("INFO", logger=dp.logger.name):
        built = spec._build(None, None, SimpleNamespace(widths=(7, 14)))
    assert isinstance(built, dp.HandBack) and built.widths == (7, 14)
    assert built.plan(None, None) is None
    assert built.speculative_runtime_hooks is None and built.draft_loop is None
    assert "no step served" in built.summary() and "no step served" in caplog.text
    with pytest.raises(AssertionError):
        built.forward(None, None)


def test_the_draft_covers_no_step_under_dp_attention(monkeypatch):
    _parallel(monkeypatch, attn_dp_enabled=True)
    built = draft._build(None, None, SimpleNamespace(widths=(7,)))
    assert isinstance(built, draft.NoDraftStep)
    assert built.plan(None, None) is None
    assert "DP attention" in built.summary()
