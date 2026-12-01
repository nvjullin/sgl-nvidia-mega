# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DP-attention MoE top-k with the padded rows masked in the router launch
(glm5_3/dp/router.py), on CPU with SGLang faked.

- a GLM-5.3 target layer (STANDARD top-k) and NextN draft layer (BYPASSED top-k on the
  FlashInfer dispatcher) are admitted; every other route is refused, naming why, each
  reason with its layers;
- the padding count the forward context resolves reaches moe_fused_gate, and the
  separate padded-row mask is not launched; SGLang's call order and arguments are kept
  (symmetric memory, capture, recorder, waterfill);
- a BYPASSED top-k is materialized as to_standard does; a call SGLang would not run on
  forward_cuda goes back to the layer's own top-k, logged once;
- the build runs the router once per config and row count, not under capture.
"""

import enum
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3.dp import router

E, K = 256, 8


def _module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


class Fmt(enum.IntEnum):
    STANDARD = 1
    BYPASSED = 2
    PACKED = 3


class Std(tuple):
    def __new__(cls, weights, ids, logits):
        return super().__new__(cls, (weights, ids, logits))


class TopK:
    """SGLang's TopK as the router reads it."""

    def __init__(self, log, cfg, *, layer_id=5, is_draft=False):
        self.log, self.topk_config, self.layer_id, self.is_draft = (
            log,
            cfg,
            layer_id,
            is_draft,
        )
        self._forward_method = None
        self.count = torch.tensor([3], dtype=torch.int32)

    def forward_cuda(self, *args, **kwargs):
        raise AssertionError("route copies forward_cuda; it never calls it")

    def __call__(self, hidden_states, router_logits, **kwargs):
        self.log.append(f"topk({sorted(kwargs)})")
        return "stock"

    def _resolve_routing_inputs(self, num_token_non_padded, info):
        self.log.append("resolve")
        if num_token_non_padded is None:
            num_token_non_padded = self.count
        return num_token_non_padded, info

    def _apply_waterfill(self, out, n):
        self.log.append(f"waterfill({n})")
        return out


class MoE:
    pass


class FusedMoE:
    pass


class FlashinferDispatcher:
    pass


def _cfg(**kw):
    cfg = dict(
        top_k=K,
        use_grouped_topk=True,
        num_expert_group=1,
        topk_group=1,
        renormalize=True,
        correction_bias=torch.zeros(E),
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=True,
        num_shared_topk_slots=0,
        output_format=Fmt.STANDARD,
        torch_native=True,
        layer_id=5,
    )
    cfg.update(kw)
    return SimpleNamespace(**cfg)


@pytest.fixture
def log(monkeypatch):
    """The SGLang modules the router reads, faked; each call appends to the log."""
    calls = []
    state = SimpleNamespace(
        remap=None,
        simulate=False,
        forced=None,
        piecewise=False,
        load_buffer=None,
        is_cuda=True,
        aiter=False,
        fused_topk_deepseek=object(),
        tp_rank=0,
    )

    def moe_fused_gate(scores, bias, topk, **kw):
        kw_s = ", ".join(
            f"{k}={'count' if k == 'num_token_non_padded' and v is not None else v}"
            for k, v in sorted(kw.items())
        )
        calls.append(
            f"moe_fused_gate({tuple(scores.shape)}, {bias.dtype}, {topk}, {kw_s})"
        )
        m = scores.shape[0]
        return torch.zeros(m, topk), torch.zeros(m, topk, dtype=torch.int32)

    class Recorder:
        def get_current_pass_count_buffer(self):
            return state.load_buffer

        def on_select_experts(self, topk_ids):
            calls.append("on_select_experts")

    @contextmanager
    def symm(group, disabled):
        calls.append(f"symm({group}, disabled={disabled})")
        yield
        calls.append("symm_exit")

    def init_new(layer_id):
        calls.append(f"init_new({layer_id})")
        return state.remap

    topk_mod = _module(
        monkeypatch,
        "sglang.srt.layers.moe.topk",
        TopK=TopK,
        TopKOutputFormat=Fmt,
        StandardTopKOutput=Std,
        capture_routed_experts_if_allowed=lambda cfg, layer_id, ids: calls.append(
            f"capture({layer_id})"
        ),
        routing_simulation_enabled=lambda: state.simulate,
        _mask_topk_ids_padded_region=lambda ids, count: calls.append("mask_topk_ids"),
    )
    _module(
        monkeypatch,
        "sglang.kernels.ops.moe.moe_fused_gate",
        moe_fused_gate=moe_fused_gate,
    )
    _module(
        monkeypatch,
        "sglang.kernels.ops.moe.moe_route_warp",
        covered=lambda dtype, n, k, scoring: n % 32 == 0 and 128 <= n <= 512,
        bias_layout_ok=lambda bias: bias.is_contiguous(),
    )
    _module(
        monkeypatch,
        "sglang.kernels.fused_op",
        get_fused_op_backend=lambda: state.forced,
    )
    _module(
        monkeypatch,
        "sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph",
        is_in_tc_piecewise_cuda_graph=lambda: state.piecewise,
    )
    _module(
        monkeypatch,
        "sglang.srt.eplb.expert_distribution",
        get_global_expert_distribution_recorder=Recorder,
    )
    _module(
        monkeypatch,
        "sglang.srt.eplb.expert_location_dispatch",
        ExpertLocationDispatchInfo=SimpleNamespace(init_new=init_new),
        topk_ids_logical_to_physical_and_record=lambda ids, info, buf, count: (
            calls.append(f"map_and_record(info={info}, count={count is not None})")
            or ids + 1
        ),
    )
    _module(
        monkeypatch,
        "sglang.srt.distributed.device_communicators.pynccl_allocator",
        use_symmetric_memory=symm,
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.dp_attention",
        is_allocation_symmetric=lambda: True,
    )
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_parallel=lambda: SimpleNamespace(tp_group="tp", tp_rank=state.tp_rank),
    )
    _module(monkeypatch, "sglang.srt.models.deepseek_v2", DeepseekV2MoE=MoE)
    _module(
        monkeypatch, "sglang.srt.layers.moe.fused_moe_triton.layer", FusedMoE=FusedMoE
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.moe.token_dispatcher.flashinfer",
        FlashinferDispatcher=FlashinferDispatcher,
    )

    def sync_globals():
        # the topk module globals the router reads at call time
        topk_mod._is_cuda = state.is_cuda
        topk_mod._use_aiter = state.aiter
        topk_mod._is_sail = False
        topk_mod.fused_topk_deepseek = state.fused_topk_deepseek

    out = SimpleNamespace(calls=calls, state=state, sync=sync_globals)
    sync_globals()
    monkeypatch.setattr(router, "_handed_back", set())
    return out


def _layer(log, *, layer_id=5, is_draft=False, cfg=None, experts=None, mlp_cls=MoE):
    experts = experts if experts is not None else FusedMoE()
    if isinstance(experts, FusedMoE) and not hasattr(experts, "dispatcher"):
        experts.dispatcher = FlashinferDispatcher()
    mlp = mlp_cls()
    mlp.topk = TopK(log.calls, cfg or _cfg(), layer_id=layer_id, is_draft=is_draft)
    mlp.experts = experts
    return SimpleNamespace(mlp=mlp, layer_id=layer_id)


def _target(layers):
    inner = SimpleNamespace(layers=layers, start_layer=0, end_layer=len(layers))
    return SimpleNamespace(model=inner)


def _draft(layer):
    return SimpleNamespace(model=SimpleNamespace(decoder=layer))


# --- admission --------------------------------------------------------------------


def test_the_glm_target_and_draft_layers_are_admitted(log):
    target = _target(
        [
            SimpleNamespace(mlp=SimpleNamespace(), layer_id=0),  # dense
            _layer(log, layer_id=3),
            _layer(log, layer_id=4),
        ]
    )
    assert router.refusals(target) == []
    # the remap table is looked up per target layer
    assert log.calls == ["init_new(3)", "init_new(4)"]
    log.calls.clear()
    draft = _draft(
        _layer(log, layer_id=78, is_draft=True, cfg=_cfg(output_format=Fmt.BYPASSED))
    )
    assert router.refusals(draft) == []
    # a draft layer never remaps (resolve_routing_inputs)
    assert log.calls == []


class DeepEPMoE(FusedMoE):
    pass


class OtherDispatcher:
    pass


def _other_dispatcher():
    experts = FusedMoE()
    experts.dispatcher = OtherDispatcher()
    return experts


@pytest.mark.parametrize(
    "cfg, state, experts, want",
    [
        (dict(use_grouped_topk=False), {}, None, "no grouped (noaux_tc) top-k"),
        (dict(correction_bias=None), {}, None, "no correction bias"),
        (
            dict(correction_bias=torch.zeros(4, E)),
            {},
            None,
            "a per-token correction bias",
        ),
        (dict(num_shared_topk_slots=1), {}, None, "1 fused shared-expert slots"),
        (
            dict(num_expert_group=8, topk_group=4),
            {},
            None,
            "grouped routing (8 expert groups, 4 kept)",
        ),
        ({}, dict(is_cuda=False), None, "not the CUDA router"),
        ({}, dict(aiter=True), None, "not the CUDA router"),
        (
            dict(top_k=1),
            {},
            None,
            "top-1 of 256 experts runs FlashInfer's fused_topk_deepseek",
        ),
        (
            dict(correction_bias=torch.zeros(384)),
            {},
            None,
            "top-8 of 384 experts runs the radix / staged router",
        ),
        (
            dict(top_k=16, correction_bias=torch.zeros(896)),
            {},
            None,
            "top-16 of 896 experts runs the radix / staged router",
        ),
        (
            dict(top_k=9),
            {},
            None,
            "top-9 of 256 experts runs the radix / staged router",
        ),
        (
            dict(correction_bias=torch.zeros(2048)),
            {},
            None,
            "top-8 of 2048 experts runs the torch router",
        ),
        (dict(output_format=Fmt.PACKED), {}, None, "the top-k output format is PACKED"),
        (dict(output_format=None), {}, None, "the top-k output format is None"),
        (
            dict(output_format=Fmt.BYPASSED),
            {},
            DeepEPMoE(),
            "a BYPASSED top-k feeds DeepEPMoE, not FusedMoE",
        ),
        (
            dict(output_format=Fmt.BYPASSED),
            {},
            "other_dispatcher",
            "a BYPASSED top-k feeds the OtherDispatcher, not the FlashInfer all-to-all "
            "dispatcher",
        ),
        (
            {},
            dict(simulate=True),
            None,
            "routing simulation (SGLANG_SIMULATE_*) rewrites the expert ids",
        ),
        (
            {},
            dict(remap=SimpleNamespace(ep_dispatch_algorithm="static")),
            None,
            "the expert-location table (static) remaps the ids after the router, so "
            "SGLang keeps the separate mask",
        ),
    ],
)
def test_every_other_route_is_refused_naming_why(log, cfg, state, experts, want):
    for k, v in state.items():
        setattr(log.state, k, v)
    log.sync()
    if experts == "other_dispatcher":
        experts = _other_dispatcher()
    layer = _layer(log, layer_id=7, cfg=_cfg(**cfg), experts=experts)
    assert router.refusal(layer.mlp) == want
    assert router.refusals(_target([layer])) == [f"MoE layers [7]: {want}"]


def test_top1_without_flashinfer_takes_the_ungrouped_router(log):
    log.state.fused_topk_deepseek = None
    log.sync()
    assert router.refusal(_layer(log, cfg=_cfg(top_k=1)).mlp) is None
    # a non-power-of-two expert count misses FlashInfer's branch too
    log.state.fused_topk_deepseek = object()
    log.sync()
    assert (
        router.refusal(
            _layer(log, cfg=_cfg(top_k=1, correction_bias=torch.zeros(320))).mlp
        )
        is None
    )


def test_a_top_k_other_than_sglangs_is_refused(log):
    layer = _layer(log)
    layer.mlp.topk = SimpleNamespace()
    assert router.refusal(layer.mlp) == "the top-k is SimpleNamespace, not TopK"


def test_refusals_group_the_layers_of_one_reason(log):
    shared = _cfg(num_shared_topk_slots=1)
    layers = [
        _layer(log, layer_id=3, cfg=shared),
        _layer(log, layer_id=4),
        _layer(log, layer_id=5, cfg=shared),
    ]
    assert router.refusals(_target(layers)) == [
        "MoE layers [3, 5]: 1 fused shared-expert slots"
    ]


def test_the_remap_check_skips_the_draft(log):
    log.state.remap = SimpleNamespace(ep_dispatch_algorithm="static")
    layer = _layer(
        log, layer_id=78, is_draft=True, cfg=_cfg(output_format=Fmt.BYPASSED)
    )
    assert router.refusal(layer.mlp) is None


# --- route ------------------------------------------------------------------------


GATE = (
    "moe_fused_gate((4, 256), torch.float32, 8, apply_routed_scaling_factor_on_output=True, "
    "num_token_non_padded=count, renormalize=True, routed_scaling_factor=2.5, "
    "scoring_func=sigmoid)"
)


def test_the_count_reaches_the_router_and_the_separate_mask_is_skipped(log):
    topk = TopK(log.calls, _cfg(correction_bias=torch.zeros(E, dtype=torch.bfloat16)))
    logits = torch.zeros(4, E)
    out = router.route(topk, torch.zeros(4, 16), logits)
    assert log.calls == [
        "resolve",
        "symm(tp, disabled=False)",
        GATE,
        "capture(5)",
        "on_select_experts",
        "symm_exit",
        "waterfill(4)",
    ]
    assert "mask_topk_ids" not in log.calls
    weights, ids, got_logits = out
    assert weights.shape == (4, K) and ids.dtype == torch.int32 and got_logits is logits
    # forward_cuda's STANDARD branch routes off the torch-native flag
    assert topk.topk_config.torch_native is False


def test_the_count_the_forward_context_resolves_is_the_one_the_router_reads(
    log, monkeypatch
):
    seen = {}
    gate = sys.modules["sglang.kernels.ops.moe.moe_fused_gate"]
    real = gate.moe_fused_gate

    def spy(scores, bias, topk, **kw):
        seen["count"] = kw["num_token_non_padded"]
        return real(scores, bias, topk, **kw)

    monkeypatch.setattr(gate, "moe_fused_gate", spy)
    topk = TopK(log.calls, _cfg())
    router.route(topk, torch.zeros(4, 16), torch.zeros(4, E))
    assert seen["count"] is topk.count
    # an explicit count wins, as in forward_cuda
    mine = torch.tensor([1], dtype=torch.int32)
    router.route(topk, torch.zeros(4, 16), torch.zeros(4, E), num_token_non_padded=mine)
    assert seen["count"] is mine


def test_without_a_count_nothing_is_masked(log):
    topk = TopK(log.calls, _cfg(routed_scaling_factor=None))
    topk.count = None
    router.route(topk, torch.zeros(4, 16), torch.zeros(4, E))
    gate = [c for c in log.calls if c.startswith("moe_fused_gate")]
    assert gate == [
        "moe_fused_gate((4, 256), torch.float32, 8, apply_routed_scaling_factor_on_output=True, "
        "num_token_non_padded=None, renormalize=True, routed_scaling_factor=1.0, "
        "scoring_func=sigmoid)"
    ]
    assert "mask_topk_ids" not in log.calls


def test_a_bypassed_top_k_is_materialized_as_to_standard_does(log):
    cfg = _cfg(output_format=Fmt.BYPASSED, layer_id=78)
    topk = TopK(log.calls, cfg, layer_id=78, is_draft=True)
    out = router.route(topk, torch.zeros(4, 16), torch.zeros(4, E))
    # no symmetric-memory scope, no waterfill, the config's layer id
    assert log.calls == ["resolve", GATE, "capture(78)", "on_select_experts"]
    assert isinstance(out, Std)
    # to_standard leaves the torch-native flag as it is
    assert cfg.torch_native is True


def test_a_recording_pass_maps_records_and_masks_as_sglang(log):
    log.state.load_buffer = torch.zeros(E)
    topk = TopK(log.calls, _cfg())
    _, ids, _ = router.route(topk, torch.zeros(4, 16), torch.zeros(4, E))
    assert log.calls == [
        "resolve",
        "symm(tp, disabled=False)",
        GATE,
        "capture(5)",
        "map_and_record(info=None, count=True)",
        "mask_topk_ids",
        "symm_exit",
        "waterfill(4)",
    ]
    assert int(ids[0, 0]) == 1


@pytest.mark.parametrize(
    "state, fmt, why",
    [
        (dict(forced="torch"), Fmt.STANDARD, "a fused-op backend is forced"),
        (
            dict(forward="native"),
            Fmt.STANDARD,
            "the top-k runs another forward than forward_cuda (torch.compile)",
        ),
        (
            dict(piecewise=True),
            Fmt.BYPASSED,
            "a BYPASSED top-k inside a piecewise CUDA graph",
        ),
    ],
)
def test_a_call_sglang_would_not_run_on_forward_cuda_is_handed_back(
    log, caplog, state, fmt, why
):
    topk = TopK(log.calls, _cfg(output_format=fmt))
    for k, v in state.items():
        if k == "forward":
            topk._forward_method = lambda *a, **kw: None
        else:
            setattr(log.state, k, v)
    with caplog.at_level("INFO", logger=router.__name__):
        for _ in range(2):
            assert router.route(topk, torch.zeros(4, 16), torch.zeros(4, E)) == "stock"
    assert (
        log.calls
        == ["topk(['expert_location_dispatch_info', 'num_token_non_padded'])"] * 2
    )
    # logged once, on TP rank 0
    assert [r.getMessage() for r in caplog.records] == [
        f"NVIDIA megakernel: GLM-5.3 {router.SLOT}: the MoE top-k runs SGLang's route: {why}"
    ]


def test_a_standard_top_k_in_a_piecewise_graph_and_a_resolved_forward_cuda_are_served(
    log,
):
    log.state.piecewise = True
    topk = TopK(log.calls, _cfg())
    topk._forward_method = topk.forward_cuda
    router.route(topk, torch.zeros(4, 16), torch.zeros(4, E))
    assert GATE in log.calls


def test_a_remap_table_or_no_format_at_runtime_raises(log):
    topk = TopK(log.calls, _cfg())
    with pytest.raises(RuntimeError, match="remap table"):
        router.route(
            topk,
            torch.zeros(4, 16),
            torch.zeros(4, E),
            expert_location_dispatch_info=SimpleNamespace(),
        )
    topk = TopK(log.calls, _cfg(output_format=None))
    with pytest.raises(RuntimeError, match="output format"):
        router.route(topk, torch.zeros(4, 16), torch.zeros(4, E))


# --- build ------------------------------------------------------------------------


def test_the_build_runs_the_router_once_per_config_and_row_count(log, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    counts = []
    gate = sys.modules["sglang.kernels.ops.moe.moe_fused_gate"]
    real = gate.moe_fused_gate

    def spy(scores, bias, topk, **kw):
        counts.append(
            (
                scores.shape[0],
                int(kw["num_token_non_padded"]),
                kw["num_token_non_padded"].dtype,
            )
        )
        return real(scores, bias, topk, **kw)

    monkeypatch.setattr(gate, "moe_fused_gate", spy)
    target = _target([_layer(log, layer_id=3), _layer(log, layer_id=4)])
    summary = router.build(target, [8, 1, 8, 0, 33])
    # two layers of one config: one router call per row count, the count one short
    assert counts == [(1, 0, torch.int32), (8, 7, torch.int32), (33, 32, torch.int32)]
    assert summary == (
        f"{router.SLOT}: padded rows masked in the router launch (moe_route_warp) on 2 "
        "MoE layers, compiled for rows [1, 8, 33]"
    )


def test_the_build_names_the_triton_router_and_refuses_capture(log, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    misaligned = torch.zeros(2 * E)[1::2]  # not contiguous: the Triton router
    target = _target([_layer(log, cfg=_cfg(correction_bias=misaligned))])
    assert "(the Triton router)" in router.build(target, [4])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="before capture"):
        router.build(target, [4])
