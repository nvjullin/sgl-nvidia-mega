# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DP-attention MoE step group (glm5_3/dp/moe.py), on CPU with SGLang faked.

- the router runs the tiny GEMM up to the slot's cutoff (the layer's own without the
  slot), cuBLAS above it, and an fp32 router weight in fp32;
- the experts take the push dispatch and combine when the transport takes the rows
  per source, in FusedMoE.forward_impl's order, and SGLang's FusedMoE otherwise;
- the dispatch quantizes as SGLang's dispatcher does and hands the push transport int32
  expert ids and fp32 weights;
- dense layers keep the stock body; the layer refusals are named;
- the build makes one transport (built before the KV cache is sized) and the MoE group
  on every width only for the requested slots.
"""

import logging
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3.dp import moe


def _module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


@pytest.fixture
def log(monkeypatch):
    """The SGLang modules the MoE group calls, faked; each call appends to the log."""

    class Log(list):
        moe_cls = None

    calls = Log()

    class MoE:
        pass

    class Std(tuple):
        def __new__(cls, weights, ids, logits):
            return super().__new__(cls, (weights, ids, logits))

    @contextmanager
    def symm(group, disabled):
        calls.append(f"symm(disabled={disabled})")
        yield

    def fp4_quantize(x, scale, is_sf_swizzled_layout):
        calls.append(
            f"fp4_quantize({tuple(x.shape)}, swizzled={is_sf_swizzled_layout})"
        )
        n, h = x.shape
        return torch.zeros(n, h // 2, dtype=torch.uint8), torch.zeros(
            n, h // 16, dtype=torch.uint8
        )

    _module(
        monkeypatch,
        "sglang.kernels.ops.gemm.tiny_gemm",
        tiny_gemm_bf16=lambda x, w, out_dtype: (
            calls.append(f"tiny({x.shape[0]})") or "tiny"
        ),
    )
    _module(
        monkeypatch,
        "sglang.kernels.ops.gemm.bf16_fp32",
        linear_bf16_fp32=lambda x, w: calls.append(f"cublas({x.shape[0]})") or "cublas",
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.dp_attention",
        get_dp_global_num_tokens=lambda: monkeypatch.dp_tokens,
        is_allocation_symmetric=lambda: True,
    )
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_parallel=lambda: SimpleNamespace(
            attn_tp_size=monkeypatch.attn_tp,
            tp_group="tp",
            tp_rank=0,
            moe_dense_tp_size=1,
        ),
        # decode graphs of batch sizes 1-16
        get_exec=lambda: SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_config=SimpleNamespace(
                    decode=SimpleNamespace(bs=None, max_bs=16)
                )
            )
        ),
    )
    _module(
        monkeypatch,
        "sglang.srt.distributed.device_communicators.pynccl_allocator",
        use_symmetric_memory=symm,
    )
    _module(
        monkeypatch,
        "sglang.srt.distributed.communication_op",
        tensor_model_parallel_all_reduce=lambda x: calls.append("all_reduce") or x,
    )
    _module(
        monkeypatch,
        "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context",
        is_in_breakable_cuda_graph=lambda: False,
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.moe.token_dispatcher.flashinfer",
        FlashinferDispatchOutput=lambda *a: ("dispatch_output", *a),
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.moe.topk",
        StandardTopKOutput=Std,
        TopKOutputChecker=SimpleNamespace(format_is_bypassed=lambda t: False),
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.quantization.fp4_utils",
        fp4_quantize=fp4_quantize,
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.moe.moe_runner.base",
        moe_output_buffer_ctx=lambda buf: calls.append("moe_output_buffer"),
    )
    _module(
        monkeypatch,
        "sglang.srt.models.deepseek_v2",
        DeepseekV2MoE=MoE,
        _scale_routed_and_add_shared=lambda routed, shared, routed_scaling_factor, fused_in_topk: (
            calls.append(f"scale_add({routed}, {shared}, {routed_scaling_factor})")
            or "out"
        ),
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.moe.utils",
        FlashinferA2ADispatchType=SimpleNamespace(NVFP4="nvfp4", BF16="bf16"),
    )
    monkeypatch.dp_tokens, monkeypatch.attn_tp = [12, 30, 7], 1
    calls.moe_cls = MoE
    return calls


def _gate(dtype=torch.bfloat16, own=16):
    return SimpleNamespace(
        weight=torch.zeros(4, 8, dtype=dtype), tiny_router_gemm_max_tokens=own
    )


@pytest.mark.parametrize(
    "router_rows, rows, want",
    [
        (160, 160, "tiny(160)"),
        (160, 161, "cublas(161)"),
        (None, 16, "tiny(16)"),
        (None, 17, "cublas(17)"),
    ],
)
def test_the_router_runs_the_tiny_gemm_up_to_the_cutoff(log, router_rows, rows, want):
    out = moe.PushMoe(router_rows=router_rows)._gate(_gate(), torch.zeros(rows, 8))
    assert log == [want] and out in ("tiny", "cublas")


def test_an_fp32_router_weight_runs_in_fp32(log):
    out = moe.PushMoe(router_rows=160)._gate(_gate(torch.float32), torch.zeros(3, 8))
    assert log == [] and out.dtype == torch.float32 and out.shape == (3, 4)


def test_rows_per_source_is_the_largest_group_over_attention_tp(log, monkeypatch):
    assert moe.rows_per_source() == 30
    monkeypatch.attn_tp = 4
    assert moe.rows_per_source() == 8  # ceil(30 / 4)


class _Transport:
    def __init__(self, log, cap):
        self.log, self.cap = log, cap

    def takes(self, rows):
        return 1 <= rows <= self.cap

    def dispatch(self, x, x_sf, ids, weights, rows):
        self.log.append(
            f"push.dispatch({tuple(x.shape)}, {tuple(x_sf.shape)}, {ids.dtype}, {weights.dtype}, {rows})"
        )
        return "x_recv", "sf_recv", "ids_recv", "w_recv"

    def dispatch_quant(self, x, scale, ids, weights, rows, *, early):
        self.log.append(
            f"push.dispatch_quant({tuple(x.shape)}, {x.dtype}, {tuple(scale.shape)}, {ids.dtype}, "
            f"{weights.dtype}, {rows}, early={early})"
        )
        return "x_recv", "sf_recv", "ids_recv", "w_recv"

    def combine(self, hidden, ids_recv, topk_ids, rows):
        self.log.append(f"push.combine({ids_recv}, {topk_ids.dtype}, {rows})")
        return torch.ones(hidden.shape[0], 8)


def _experts(log, reduce_results=False):
    def run_moe_core(dispatch_output):
        log.append(f"run_moe_core({dispatch_output[0]}, {dispatch_output[3]})")
        return SimpleNamespace(hidden_states=torch.zeros(5, 8, dtype=torch.bfloat16))

    return SimpleNamespace(
        dispatcher=SimpleNamespace(quant_config={"input_global_scale": torch.ones(1)}),
        run_moe_core=run_moe_core,
        reduce_results=reduce_results,
        moe_tp_size=1,
        moe_ep_size=8,
        __call__=None,
    )


def _topk(rows):
    return SimpleNamespace(
        topk_ids=torch.zeros(rows, 8, dtype=torch.int64),
        topk_weights=torch.zeros(rows, 8, dtype=torch.bfloat16),
        router_logits="logits",
    )


def test_the_push_serves_the_experts_in_forward_impl_order(log):
    group = moe.PushMoe(_Transport(log, cap=128))
    out = group._experts(
        _experts(log), torch.zeros(5, 32, dtype=torch.bfloat16), _topk(5)
    )
    assert log == [
        "fp4_quantize((5, 32), swizzled=False)",
        "push.dispatch((5, 16), (5, 2), torch.int32, torch.float32, 30)",
        "run_moe_core(dispatch_output, ('w_recv', 'ids_recv', 'logits'))",
        "symm(disabled=False)",
        "push.combine(ids_recv, torch.int32, 30)",
    ]
    assert out.shape == (5, 8)


def test_the_fused_quant_dispatch_quantizes_the_bf16_rows_itself(log, caplog):
    group = moe.PushMoe(_Transport(log, cap=128), fused_quant=True)
    with caplog.at_level("INFO", logger=moe.logger.name):
        out = group._experts(
            _experts(log), torch.zeros(5, 32, dtype=torch.bfloat16), _topk(5)
        )
    assert log == [
        "push.dispatch_quant((5, 32), torch.bfloat16, (1,), torch.int32, torch.float32, 30, early=False)",
        "run_moe_core(dispatch_output, ('w_recv', 'ids_recv', 'logits'))",
        "symm(disabled=False)",
        "push.combine(ids_recv, torch.int32, 30)",
    ]
    assert out.shape == (5, 8)
    # an fp32 input keeps the separate quantize; rank 0 logs each outcome once
    log.clear()
    with caplog.at_level("INFO", logger=moe.logger.name):
        group._experts(_experts(log), torch.zeros(5, 32), _topk(5))
        group._experts(
            _experts(log), torch.zeros(5, 32, dtype=torch.bfloat16), _topk(5)
        )
    assert log[0].startswith("fp4_quantize")
    assert [r.getMessage() for r in caplog.records] == [
        "NVIDIA megakernel: GLM-5.3 dp.push_fused_quant engaged: the push dispatch quantizes the MoE input",
        "NVIDIA megakernel: GLM-5.3 dp.push_fused_quant not applied: the MoE input is torch.float32, not BF16",
    ]
    # without the transport the flag is off
    assert not moe.PushMoe(None, fused_quant=True).fused_quant


def test_more_rows_than_the_inbox_holds_run_sglangs_experts(log):
    class Experts:
        def __call__(self, hidden_states, topk_output):
            log.append("FusedMoE.forward")
            return "stock"

    assert (
        moe.PushMoe(_Transport(log, cap=29))._experts(
            Experts(), torch.zeros(5, 32), _topk(5)
        )
        == "stock"
    )
    assert (
        moe.PushMoe(None)._experts(Experts(), torch.zeros(5, 32), _topk(5)) == "stock"
    )
    assert log == ["FusedMoE.forward", "FusedMoE.forward"]


def test_a_combine_of_non_bf16_output_is_refused(log):
    with pytest.raises(TypeError, match="BF16"):
        moe.PushMoe(_Transport(log, 128))._combine(
            SimpleNamespace(hidden_states=torch.zeros(2, 8)),
            ("ids", torch.zeros(1), 4, None),
        )


def test_the_moe_layer_runs_forward_deepeps_order(log):
    class TopK:
        def __call__(self, hidden, logits):
            log.append(f"topk({logits})")
            return "topk_out"

    layer = SimpleNamespace(
        gate=_gate(),
        alt_stream=None,
        _forward_shared_experts=lambda h: log.append("shared") or "shared_out",
        topk=TopK(),
        experts="experts",
        routed_scaling_factor=2.5,
        routed_scaling_factor_fused_in_topk=False,
    )
    group = moe.PushMoe(router_rows=160)
    group._experts = lambda experts, hidden, topk, fold: (
        log.append(f"experts({topk})") or "routed"
    )
    assert group._moe(layer, torch.zeros(4, 8)) == "out"
    assert log == [
        "tiny(4)",
        "shared",
        "topk(tiny)",
        "experts(topk_out)",
        "scale_add(routed, shared_out, 2.5)",
    ]


def test_dense_layers_keep_the_stock_body(log, monkeypatch):
    group = moe.PushMoe(router_rows=160)
    monkeypatch.setattr(group._dense, "forward", lambda *a: "dense")
    layer = SimpleNamespace(mlp=object())
    assert group.forward(layer, None, None, None) == "dense"


def _moe_layer(log, layer_id, **over):
    m = log.moe_cls()
    m.num_fused_shared_experts = 0
    m._fuse_shared_experts_inside_sbo = False
    m.is_hash = False
    m.experts = SimpleNamespace(
        dispatcher=SimpleNamespace(
            dispatch_type="nvfp4", quant_config={"input_global_scale": torch.ones(1)}
        )
    )
    for k, v in over.items():
        if k == "dispatch_type":
            m.experts.dispatcher.dispatch_type = v
        elif k == "quant_config":
            m.experts.dispatcher.quant_config = v
        else:
            setattr(m, k, v)
    return SimpleNamespace(mlp=m, layer_id=layer_id)


def test_each_layer_refusal_is_named(log):
    layers = [
        SimpleNamespace(mlp=object(), layer_id=0),
        _moe_layer(log, 1),
        _moe_layer(log, 2, num_fused_shared_experts=1, is_hash=True),
        _moe_layer(log, 3, dispatch_type="bf16"),
        _moe_layer(log, 4, quant_config={}),
    ]
    model = SimpleNamespace(
        model=SimpleNamespace(layers=layers, start_layer=0, end_layer=5)
    )
    assert moe.layer_reasons(model) == [
        "MoE layer 2: fused shared experts, hash routing",
        "MoE layer 3: the dispatch payload is not NVFP4",
        "MoE layer 4: no NVFP4 input global scale",
    ]


@pytest.mark.parametrize(
    "slots, push, router",
    [
        ({"dp.push_a2a", "dp.router_tiny_gemm"}, True, 160),
        ({"dp.push_a2a", "dp.push_fused_quant"}, True, None),
        ({"dp.router_tiny_gemm"}, False, 160),
        ({"dp.push_a2a"}, True, None),
        (set(), False, None),
    ],
)
def test_the_build_makes_the_moe_group_of_the_requested_slots(
    log, monkeypatch, caplog, slots, push, router
):
    from sgl_nvidia_mega.glm5_3 import dp, runtime
    from sgl_nvidia_mega.glm5_3.dp import executor

    made = []

    class Transport:
        def __init__(self, group, **kw):
            made.append((group, kw))

        def build(self):
            made.append("build")

    _module(
        monkeypatch,
        "sgl_nvidia_mega.glm5_3.dp.transport",
        PushA2ATransport=Transport,
    )
    monkeypatch.setattr(runtime, "SLOTS", frozenset(slots))
    config = SimpleNamespace(
        hidden_size=6144, n_routed_experts=256, num_experts_per_tok=8
    )
    ctx = SimpleNamespace(widths=(4, 8), binding=None, tokens_per_request=4)
    with caplog.at_level("INFO", logger=dp.logger.name):
        built = dp.build_target(SimpleNamespace(config=config), None, ctx)
    assert (moe.router_tiny_gemm_summary() in caplog.text) == (router is not None)
    groups = {w: p.mlp for w, p in built.providers.items()}
    if push or router:
        assert all(isinstance(g, moe.PushMoe) for g in groups.values())
        assert len({id(g) for g in groups.values()}) == 1
        assert groups[4].router_rows == router
        assert (groups[4].transport is not None) == push
        assert groups[4].fused_quant == ("dp.push_fused_quant" in slots)
    else:
        assert all(type(g) is executor.DpMlp for g in groups.values())
    if push:
        assert made == [
            (
                "tp",
                dict(
                    hidden_size=6144,
                    num_experts=256,
                    top_k=8,
                    max_tokens=moe.PUSH_MAX_ROWS,
                ),
            ),
            "build",
        ]
    else:
        assert made == []


@pytest.mark.parametrize("attn_tp, rows", [(1, [6, 12, 18]), (4, [1, 2, 3, 4, 5])])
def test_the_router_mask_builds_at_the_moe_input_rows_and_routes_the_moe(
    log, monkeypatch, attn_tp, rows
):
    from sgl_nvidia_mega.glm5_3 import dp, runtime
    from sgl_nvidia_mega.glm5_3.dp import router

    built = []
    monkeypatch.attn_tp = attn_tp
    monkeypatch.setattr(router, "build", lambda model, r: built.append(r) or "b")
    monkeypatch.setattr(runtime, "SLOTS", frozenset({router.SLOT}))
    out = dp.build_target(
        SimpleNamespace(config=None),
        None,
        SimpleNamespace(widths=(6, 12, 18), binding=None, tokens_per_request=6),
    )
    assert built == [rows]
    group = out.providers[6].mlp
    assert isinstance(group, moe.PushMoe) and group.mask_padded_rows
    assert group.transport is None and group.router_rows is None
    assert router.SLOT in runtime.DP_SLOTS
    assert not moe.PushMoe().mask_padded_rows


# ---------------------------------------------------------------- dp.tp1_proj_tgv

_GLM = SimpleNamespace(
    num_attention_heads=64,
    qk_nope_head_dim=192,
    qk_rope_head_dim=64,
    v_head_dim=256,
    hidden_size=6144,
    q_lora_rank=2048,
)


def test_the_tgv_shapes_are_the_attention_tp1_projections():
    from sgl_nvidia_mega.glm5_3.dp import tp1_proj

    assert tp1_proj.tgv_shapes(_GLM) == {"o_proj": (6144, 16384), "q_b": (16384, 2048)}


_TRANSFER = "remote_instance_weight_loader_start_seed_via_transfer_engine"


@pytest.mark.parametrize(
    "attn_tp, cutedsl, model, want",
    [
        (1, True, {}, None),
        (4, True, {}, "attention TP"),
        (1, False, {}, "BF16 GEMM backend"),
        # remote-instance weight transfer: the slot declines, the server still starts
        (1, True, {_TRANSFER: True}, "remote-instance weight transfer"),
        (1, True, {"load_format": "remote_instance"}, "remote-instance"),
    ],
)
def test_the_slot_applies_at_attention_tp1_on_the_cutedsl_backend(
    monkeypatch, attn_tp, cutedsl, model, want
):
    from sgl_nvidia_mega.glm5_3.dp import tp1_proj

    cfg = SimpleNamespace(**{"load_format": "auto", _TRANSFER: False, **model})
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_parallel=lambda: SimpleNamespace(attn_tp_size=attn_tp),
        get_model=lambda: cfg,
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.quantization.unquant",
        get_bf16_gemm_backend=lambda: SimpleNamespace(is_cutedsl=lambda: cutedsl),
    )
    why = tp1_proj.build_reason()
    assert why is None if want is None else want in why


def test_the_build_registers_tgv_and_pads_each_bf16_o_proj(monkeypatch):
    from sgl_nvidia_mega.glm5_3.dp import tp1_proj

    registered = {}
    _module(
        monkeypatch,
        "sglang.kernels.ops.gemm.cutedsl_bf16_gemm",
        register_tgv_m_ranges=registered.update,
    )
    _module(
        monkeypatch,
        "sglang.kernels.plugin_kernels.nvidia.spec",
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


# ---------------------------------------------------------------- dp.push_fused_tail


def _fake_tail(monkeypatch, log, *, out):
    """moe.push_dispatch / moe.fused_push_tail faked: the tail yields ``out`` (None:
    the expert body kept FlashInfer's finalize) and records the PushTail it got."""
    from contextlib import contextmanager

    seen = []

    def dispatch(transport, x, x_sf, ids, w, rows, *, quant_scale, early, route):
        log.append(
            f"push_dispatch(rows={rows}, quant={quant_scale is not None}, route={route})"
        )
        return "x_recv", "sf_recv", "ids_recv", "w_recv", "routing"

    @contextmanager
    def tail(t):
        seen.append(t)
        log.append("enter tail")
        result = SimpleNamespace(out=out)
        yield result
        if out is not None and t.shared is not None:
            t.shared.done = True
        log.append("exit tail")

    monkeypatch.setattr(moe, "push_dispatch", dispatch)
    monkeypatch.setattr(moe, "fused_push_tail", tail)
    return seen


@pytest.mark.parametrize("recv", [False, True])
def test_the_fused_tail_replaces_the_push_combine(log, monkeypatch, recv):
    combined = torch.ones(5, 8)
    seen = _fake_tail(monkeypatch, log, out=combined)
    group = moe.PushMoe(_Transport(log, cap=128), fused_tail=True, fused_recv=recv)
    fold = moe.SharedFold(addend=torch.zeros(5, 8))
    out = group._experts(
        _experts(log), torch.zeros(5, 32, dtype=torch.bfloat16), _topk(5), fold
    )
    assert log == [
        "fp4_quantize((5, 32), swizzled=False)",
        f"push_dispatch(rows=30, quant=False, route={recv})",
        "enter tail",
        "run_moe_core(dispatch_output, ('w_recv', 'ids_recv', 'logits'))",
        "exit tail",
        "symm(disabled=False)",
    ]
    (t,) = seen
    assert (t.ids_recv, t.rows_per_src, t.route, t.learn_route) == (
        "ids_recv",
        30,
        "routing",
        recv,
    )
    assert t.shared is fold and t.topk_ids.dtype == torch.int32
    assert torch.equal(out, combined)


def test_a_call_the_tail_did_not_finalize_runs_the_push_combine(log, monkeypatch):
    _fake_tail(monkeypatch, log, out=None)
    group = moe.PushMoe(_Transport(log, cap=128), fused_tail=True)
    group._experts(_experts(log), torch.zeros(5, 32, dtype=torch.bfloat16), _topk(5))
    assert log[-2:] == [
        "symm(disabled=False)",
        "push.combine(ids_recv, torch.int32, 30)",
    ]


def test_the_tail_flags_need_the_push_and_the_tail():
    t = object()
    assert not moe.PushMoe(None, fused_tail=True).fused_tail
    group = moe.PushMoe(t, shared_add=True, fused_recv=True)
    assert not (group.fused_tail or group.shared_add or group.fused_recv)
    group = moe.PushMoe(t, fused_tail=True, shared_add=True, fused_recv=True)
    assert group.fused_tail and group.shared_add and group.fused_recv


def _fold_layer(log, fused_in_topk=True):
    class TopK:
        def __call__(self, hidden, logits):
            return "topk_out"

    return SimpleNamespace(
        gate=_gate(),
        alt_stream=None,
        _forward_shared_experts=lambda h: log.append("shared") or "shared_out",
        topk=TopK(),
        experts="experts",
        routed_scaling_factor=2.5,
        routed_scaling_factor_fused_in_topk=fused_in_topk,
    )


@pytest.mark.parametrize("done", [False, True])
def test_a_folded_shared_output_is_the_layer_output(log, done):
    group = moe.PushMoe(object(), router_rows=160, fused_tail=True, shared_add=True)
    folds = []

    def experts(experts, hidden, topk, fold):
        folds.append(fold)
        fold.done = done
        return "folded" if done else "routed"

    group._experts = experts
    out = group._moe(_fold_layer(log), torch.zeros(4, 8))
    (fold,) = folds
    assert fold.addend == "shared_out" and fold.ready is None
    if done:
        assert out == "folded" and not any(e.startswith("scale_add") for e in log)
    else:
        assert out == "out" and log[-1] == "scale_add(routed, shared_out, 2.5)"


def test_only_the_scale_in_topk_form_folds(log):
    group = moe.PushMoe(object(), router_rows=160, fused_tail=True, shared_add=True)
    folds = []
    group._experts = lambda experts, hidden, topk, fold: folds.append(fold) or "routed"
    group._moe(_fold_layer(log, fused_in_topk=False), torch.zeros(4, 8))
    assert folds == [None] and log[-1] == "scale_add(routed, shared_out, 2.5)"


_TAIL_SLOTS = {
    "dp.push_a2a",
    "dp.push_fused_tail",
    "dp.push_fused_shared_add",
    "dp.push_fused_recv",
}


@pytest.mark.parametrize(
    "slots, reasons, checks, flags, declined",
    [
        (_TAIL_SLOTS, {}, ["hookable", "route_hookable"], (True, True, True), None),
        (
            {"dp.push_a2a", "dp.push_fused_tail"},
            {},
            ["hookable"],
            (True, False, False),
            None,
        ),
        (
            {"dp.push_fused_tail", "dp.push_fused_recv"},
            {},
            [],
            (False, False, False),
            None,
        ),
        # a FlashInfer without the hook points: the slots decline, logged
        (
            _TAIL_SLOTS,
            {"hookable": "no finalize hook"},
            ["hookable"],
            (False, False, False),
            "dp.push_fused_tail not applied: no finalize hook",
        ),
        (
            _TAIL_SLOTS,
            {"route_hookable": "no moe_sort hook"},
            ["hookable", "route_hookable"],
            (True, True, False),
            "dp.push_fused_recv not applied: no moe_sort hook",
        ),
    ],
)
def test_the_build_checks_the_tail_hooks(
    log, monkeypatch, caplog, slots, reasons, checks, flags, declined
):
    from sgl_nvidia_mega.glm5_3 import dp, runtime
    from sgl_nvidia_mega.glm5_3.dp import push_tail

    class Transport:
        def __init__(self, group, **kw):
            pass

        def build(self):
            pass

    _module(
        monkeypatch, "sgl_nvidia_mega.glm5_3.dp.transport", PushA2ATransport=Transport
    )
    ran = []

    def check(name):
        return lambda: ran.append(name) or reasons.get(name)

    monkeypatch.setattr(push_tail, "hook_reason", check("hookable"))
    monkeypatch.setattr(push_tail, "route_hook_reason", check("route_hookable"))
    monkeypatch.setattr(runtime, "SLOTS", frozenset(slots))
    config = SimpleNamespace(
        hidden_size=6144, n_routed_experts=256, num_experts_per_tok=8
    )
    with caplog.at_level(logging.WARNING, logger=dp.__name__):
        built = dp.build_target(
            SimpleNamespace(config=config),
            None,
            SimpleNamespace(widths=(6,), binding=None, tokens_per_request=6),
        )
    group = built.providers[6].mlp
    assert ran == checks
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == (
        [] if declined is None else [f"NVIDIA megakernel: GLM-5.3 {declined}"]
    )
    got = (
        (group.fused_tail, group.shared_add, group.fused_recv)
        if isinstance(group, moe.PushMoe)
        else (False,) * 3
    )
    assert got == flags


# ---------------------------------------------------------------- dp.shared_gate_up_silu


def test_the_shared_expert_runs_on_the_fused_gate_up_when_built(log):
    calls = []
    fused = SimpleNamespace(shared_experts=lambda moe, h: calls.append("fused") or "f")
    stock = SimpleNamespace(
        _forward_shared_experts=lambda h: calls.append("stock") or "s"
    )
    assert moe.PushMoe(shared_mlp=fused)._shared_experts(stock, None) == "f"
    assert moe.PushMoe()._shared_experts(stock, None) == "s"
    assert calls == ["fused", "stock"]


@pytest.mark.parametrize("attn_tp, rows", [(1, [6, 12, 18]), (4, [1, 2, 3, 4, 5])])
def test_the_build_compiles_the_shared_gate_up_at_the_moe_input_rows(
    log, monkeypatch, attn_tp, rows
):
    from sgl_nvidia_mega.glm5_3 import dp, runtime
    from sgl_nvidia_mega.glm5_3.dp import shared_mlp

    built = []
    monkeypatch.attn_tp = attn_tp
    monkeypatch.setattr(shared_mlp, "declined", lambda: None)
    monkeypatch.setattr(
        shared_mlp,
        "build",
        lambda model, r: built.append(r) or SimpleNamespace(summary=lambda: "s"),
    )
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"dp.shared_gate_up_silu"}))
    out = dp.build_target(
        SimpleNamespace(config=None),
        None,
        SimpleNamespace(widths=(6, 12, 18), binding=None, tokens_per_request=6),
    )
    assert built == [rows]
    group = out.providers[6].mlp
    assert isinstance(group, moe.PushMoe) and group.shared_mlp is not None
    assert group.transport is None and group.router_rows is None


@pytest.mark.parametrize("declined", [None, "FlashInfer 9.9: not validated"])
def test_a_declined_shared_gate_up_refuses_no_layer_at_load(monkeypatch, declined):
    from sgl_nvidia_mega.glm5_3 import dp, runtime
    from sgl_nvidia_mega.glm5_3.dp import shared_mlp

    class DeepseekV2Model:
        llama_4_scaling_config = None

    monkeypatch.setattr(runtime, "SLOTS", frozenset({"dp.shared_gate_up_silu"}))
    monkeypatch.setattr(moe, "layer_reasons", lambda model: [])
    monkeypatch.setattr(shared_mlp, "declined", lambda: declined)
    monkeypatch.setattr(
        shared_mlp,
        "refusals",
        lambda model: ["MoE layers [3]: gate_up_proj has a bias"],
    )
    reasons = dp.model_reasons(SimpleNamespace(model=DeepseekV2Model()))
    if declined is None:
        assert reasons == [
            "glm5_3/dp: slot dp.shared_gate_up_silu: MoE layers [3]: gate_up_proj has a bias"
        ]
    else:
        assert reasons == []


def test_an_unvalidated_flashinfer_declines_the_shared_gate_up_and_says_why(
    log, monkeypatch, caplog
):
    from sgl_nvidia_mega.glm5_3 import dp, runtime
    from sgl_nvidia_mega.glm5_3.dp import shared_mlp

    built = []
    monkeypatch.attn_tp = 1
    monkeypatch.setattr(shared_mlp, "declined", lambda: "FlashInfer 9.9: not validated")
    monkeypatch.setattr(shared_mlp, "build", lambda model, r: built.append(r))
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"dp.shared_gate_up_silu"}))
    with caplog.at_level("WARNING", logger=dp.logger.name):
        out = dp.build_target(
            SimpleNamespace(config=None),
            None,
            SimpleNamespace(widths=(6,), binding=None, tokens_per_request=6),
        )
    # the megakernel still builds; only the shared expert keeps SGLang's path
    assert built == [] and not out.providers[6].serves()
    assert "dp.shared_gate_up_silu declined" in caplog.text
    assert "FlashInfer 9.9: not validated" in caplog.text
