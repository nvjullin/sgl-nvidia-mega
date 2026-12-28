# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import sglang
import torch

if not (
    Path(sglang.__file__).resolve().parent
    / "srt/kernel_plugins/nvidia/ernie55_low_latency_binding.py"
).is_file():
    pytest.skip(
        "this SGLang has no ERNIE 5.5 low-latency binding", allow_module_level=True
    )

from sglang.srt.kernel_plugins.nvidia import ernie55_low_latency_binding as binding

from sgl_nvidia_mega.ernie55 import low_latency_gemm as gemm
from sgl_nvidia_mega.ernie55 import low_latency_moe as moe_module


@pytest.mark.parametrize(
    "order",
    [
        ("experts", "shared_up", "shared_dn", "fc1", "fc2"),
        ("fc2", "shared_dn", "fc1", "shared_up", "experts"),
    ],
)
def test_weight_callbacks_preserve_loading_order(order):
    events = []
    owners = {}
    for key in order:
        owner = SimpleNamespace(weight=torch.ones(8, 512, dtype=torch.float8_e4m3fn))

        def original(layer, *, marker, _key=key):
            assert marker == _key
            events.append(_key)
            setattr(
                layer,
                gemm.Ernie5_5LowLatencyGemm.PLAN_ATTR,
                gemm.Ernie5_5LowLatencyGemm(
                    layer.weight, torch.ones(8, 16, dtype=torch.uint8)
                ),
            )

        owner.quant_method = SimpleNamespace(process_weights_after_loading=original)
        owners[key] = owner
    experts = owners["experts"]
    experts.w13_weight = torch.ones(1, 8, 256, dtype=torch.uint8)
    experts.w2_weight = torch.ones(1, 8, 256, dtype=torch.uint8)
    experts.w13_weight_scale_inv = torch.ones(1, 8, 16)
    experts.w2_weight_scale_inv = torch.ones(1, 8, 16)
    model = SimpleNamespace(
        _shared_sharded=True,
        experts=experts,
        shared_experts=SimpleNamespace(
            gate_up_proj=owners["shared_up"], down_proj=owners["shared_dn"]
        ),
        fc1_latent_proj=owners["fc1"],
        fc2_latent_proj=owners["fc2"],
    )
    cls = moe_module.Ernie5_5LowLatencyMoE
    group = SimpleNamespace(
        cpu_group=SimpleNamespace(group_name="tp"), rank_in_group=0, world_size=4
    )
    with (
        patch.dict(
            "sys.modules",
            halops=SimpleNamespace(get_workspace_for_moe=Mock(return_value=object())),
        ),
        patch.object(
            moe_module, "get_parallel", return_value=SimpleNamespace(tp_group=group)
        ),
        patch.object(cls, "_workspaces", {}),
        patch.object(cls, "_interleave_up_weights") as interleave,
        patch.object(moe_module, "swizzle_scale_to_sfatom", side_effect=lambda x: x),
        patch.object(gemm.Ernie5_5LowLatencyGemm, "register_hooks"),
    ):
        runtime = binding.bind_low_latency_moe(model)
        assert experts.quant_method.apply == runtime._apply_experts
        assert owners["shared_up"].quant_method.apply == runtime._apply_shared_up
        for i, key in enumerate(order):
            owner = owners[key]
            owner.quant_method.process_weights_after_loading(owner, marker=key)
            assert runtime.prepared == (i == len(order) - 1)
            assert interleave.call_count == int(runtime.prepared)
        assert events == [key for key in order if key != "experts"]
        assert not hasattr(owners["shared_up"], gemm.Ernie5_5LowLatencyGemm.PLAN_ATTR)
        assert all(value is not None for value in runtime._q.values())


def test_shared_fallback_restores_original_output_order():
    cls = moe_module.Ernie5_5LowLatencyMoE
    runtime = cls.__new__(cls)
    w13 = torch.arange(24).reshape(1, 6, 4).float()
    up = torch.arange(24).reshape(6, 4).float()
    original_up = up.clone()
    scale = torch.arange(6, dtype=torch.uint8).view(6, 1)
    runtime._q = {"experts": (w13, scale, w13.clone(), scale), "shared_up": (up, scale)}
    runtime._unpair = {}
    runtime._shared_up_scale_fallback = None
    runtime.moe = SimpleNamespace(experts=SimpleNamespace(w13_weight_scale_inv=scale))
    permutation = torch.tensor([0, 2, 4, 1, 3, 5])

    def transform(routed, routed_sf, shared, shared_sf, **kwargs):
        return (
            routed.index_select(-2, permutation),
            routed_sf,
            shared.index_select(-2, permutation),
            shared_sf,
        )

    halops = SimpleNamespace(transform_weights_for_moe=transform)
    with patch.dict("sys.modules", halops=halops):
        runtime._interleave_up_weights()
    torch.testing.assert_close(
        up.index_select(0, runtime._unpair["shared_up"]), original_up
    )
    assert runtime._shared_up_scale_fallback.tolist() == [[0], [2], [4], [1], [3], [5]]
    x = torch.arange(8).reshape(2, 4).float()
    captured_fallback = {}

    def fake_linear(inp, weight, sf, *, bias=None, weight_scale_fallback=None):
        captured_fallback["scale"] = weight_scale_fallback
        return inp @ weight.T

    with patch.object(
        moe_module,
        "halops_w8a8_mxfp8_linear_with_fallback",
        side_effect=fake_linear,
    ):
        actual = runtime._apply_shared_up(SimpleNamespace(weight=up), x)
    assert captured_fallback["scale"] is runtime._shared_up_scale_fallback
    torch.testing.assert_close(actual, x @ original_up.T)


def test_linear_hook_registration_is_idempotent():
    cls = gemm.Ernie5_5LowLatencyGemm
    with (
        patch.object(cls, "_hooks_registered", False),
        patch.object(gemm.HookRegistry, "register") as register,
        patch.object(gemm.HookRegistry, "apply_hooks") as apply,
    ):
        binding.register_linear_hooks()
        binding.register_linear_hooks()
        assert register.call_count == 2
        apply.assert_called_once()


def test_gemm_plan_is_built_after_original_processing():
    layer = SimpleNamespace()
    method = SimpleNamespace(weight_block_size=[4, 128])
    marker = object()

    def original(qm, target):
        target.weight = torch.zeros(8, 512, dtype=torch.float8_e4m3fn)
        target.weight_scale_inv = torch.tensor(
            [[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]]
        )
        return marker

    cls = gemm.Ernie5_5LowLatencyGemm
    assert cls._process_weights(original, method, layer) is marker
    plan = getattr(layer, cls.PLAN_ATTR)
    assert plan.max_tokens == 16
    assert plan.sfb.shape == (8, 16)
    assert plan.sfb[0].tolist() == [127] * 16
    assert plan.sfb[4].tolist() == [128] * 16
    first, second = cls.split_rows(layer, 4)
    assert first.weight.data_ptr() == layer.weight.data_ptr()
    assert second.sfb[0].tolist() == [128] * 16


def test_gemm_process_weights_skips_unsafe_shapes_and_backends():
    cls = gemm.Ernie5_5LowLatencyGemm

    def make_orig(n, k, *, dtype=torch.float8_e4m3fn, scale_val=1.0):
        def orig(qm, target):
            target.weight = torch.zeros(n, k, dtype=dtype)
            target.weight_scale_inv = torch.full(
                (max(1, n // 128), max(1, k // 128)), scale_val
            )

        return orig

    # Unaligned K, unaligned N, non-power-of-two scale, marlin, flashinfer_trtllm, oversized K
    for label, method, orig in (
        (
            "k_unaligned",
            SimpleNamespace(weight_block_size=[128, 128]),
            make_orig(128, 256),
        ),
        (
            "n_unaligned",
            SimpleNamespace(weight_block_size=[128, 128]),
            make_orig(4, 512),
        ),
        (
            "non_pow2_scale",
            SimpleNamespace(weight_block_size=[128, 128]),
            make_orig(128, 512, scale_val=1.5),
        ),
        (
            "marlin",
            SimpleNamespace(weight_block_size=[128, 128], use_marlin=True),
            make_orig(128, 512),
        ),
        (
            "trtllm",
            SimpleNamespace(
                weight_block_size=[128, 128],
                mxfp8_dense_backend=SimpleNamespace(is_flashinfer_trtllm=lambda: True),
            ),
            make_orig(128, 512),
        ),
        (
            "k_too_large",
            SimpleNamespace(weight_block_size=[128, 128]),
            make_orig(128, 24576),
        ),
    ):
        layer = SimpleNamespace()
        cls._process_weights(orig, method, layer)
        assert not hasattr(layer, cls.PLAN_ATTR), label

    # K=16384 attaches a narrow plan (max_tokens=8), preventing SMEM OOM at M=9..16.
    layer = SimpleNamespace()
    cls._process_weights(
        make_orig(128, 16384), SimpleNamespace(weight_block_size=[128, 128]), layer
    )
    assert getattr(layer, cls.PLAN_ATTR).max_tokens == 8


@pytest.mark.parametrize(
    "rows,capture,kind,bias,fast",
    [
        (0, True, "tensor", None, False),
        (1, True, "tensor", None, True),
        (16, True, "tensor", None, True),
        (17, True, "tensor", None, False),
        (1, False, "tensor", None, False),
        (1, True, "tensor", torch.ones(8), False),
        (1, False, "prequant", None, True),
        (1, False, "prequant", torch.ones(8), False),
        (1, True, "foreign_tuple", None, False),
        (32, False, "foreign_tuple", None, False),
    ],
)
def test_gemm_dispatch_preserves_fallback(rows, capture, kind, bias, fast):
    cls = gemm.Ernie5_5LowLatencyGemm
    x = torch.ones(rows, 512)
    if kind == "prequant":
        value = gemm.LowLatencyPrequant(x, torch.ones(rows, 16, dtype=torch.uint8))
    elif kind == "foreign_tuple":
        value = (x, torch.ones(rows, 16, dtype=torch.int32))
    else:
        value = x
    plan = Mock(max_tokens=16, run=Mock(return_value=torch.ones(rows, 8)))
    layer = SimpleNamespace(**{cls.PLAN_ATTR: plan})
    original = Mock(return_value=object())
    halops = SimpleNamespace(
        group_wise_quant=Mock(return_value=(x, torch.ones(rows, 16, dtype=torch.uint8)))
    )
    with (
        patch.object(gemm, "get_is_capture_mode", return_value=capture),
        patch.dict("sys.modules", halops=halops),
    ):
        result = cls._apply(original, None, layer, value, bias)
    assert plan.run.called == fast
    assert original.called != fast
    if not fast:
        assert result is original.return_value


def test_mhc_chain_skips_fusion_on_eager_extend_and_handles_plain_attn_output():
    from sglang.srt.model_executor.forward_mode import ForwardMode

    from sgl_nvidia_mega.ernie55 import low_latency_mhc as mhc_mod

    chain = mhc_mod.Ernie5_5LowLatencyMhcChain.__new__(
        mhc_mod.Ernie5_5LowLatencyMhcChain
    )
    chain.max_tokens = 16
    chain.draft = False
    attn_calls = []

    def fake_attn(x, positions, forward_batch, **kwargs):
        attn_calls.append(kwargs)
        return torch.ones_like(x)

    layer = SimpleNamespace(
        hc_attn_fn=None,
        hc_attn_scale=None,
        hc_attn_base=None,
        input_layernorm=None,
        hc_ffn_fn=None,
        hc_ffn_scale=None,
        hc_ffn_base=None,
        post_attention_layernorm=None,
        self_attn=fake_attn,
        mlp=SimpleNamespace(),
        _hc_pre=lambda res, *_: (res[:, 0], torch.ones(2, 4), torch.ones(2, 4, 4)),
        _hc_post=lambda x, res, *_: res,
        _forward_ffn=lambda x, fb: x,
    )
    chain.layers = [layer]
    residual = torch.zeros(2, 4, 8)

    with (
        patch.object(mhc_mod, "get_is_capture_mode", return_value=False),
        patch.object(chain, "_fused_mhc", side_effect=AssertionError("must not fuse")),
    ):
        chain._layer(
            0,
            None,
            None,
            residual,
            None,
            None,
            SimpleNamespace(forward_mode=ForwardMode.EXTEND),
            None,
        )
    assert attn_calls[-1] == {"defer_all_reduce": False}

    # During captured decode, if self_attn returns a plain Tensor (declining deferral),
    # _layer falls back cleanly to _hc_post/_hc_pre instead of crashing on .partial.
    with (
        patch.object(mhc_mod, "get_is_capture_mode", return_value=True),
        patch.object(
            chain,
            "_fused_mhc",
            side_effect=AssertionError("must not fuse plain tensor"),
        ),
    ):
        chain._layer(
            0,
            None,
            None,
            residual,
            None,
            None,
            SimpleNamespace(forward_mode=ForwardMode.DECODE),
            None,
        )
    assert attn_calls[-1] == {"defer_all_reduce": True}
