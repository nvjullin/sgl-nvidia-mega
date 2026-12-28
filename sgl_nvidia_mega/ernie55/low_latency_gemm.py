# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.

from __future__ import annotations

from typing import NamedTuple

import torch
from sglang.srt.layers.quantization.halops_mxfp8 import HALOPS_MODE
from sglang.srt.layers.quantization.mxfp8_block_convert import MXFP8_BLOCK_SIZE
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.plugins.hook_registry import HookRegistry, HookType


class LowLatencyPrequant(NamedTuple):
    q: torch.Tensor
    sf: torch.Tensor


class Ernie5_5LowLatencyGemm:
    MAX_TOKENS = 16
    NARROW_MAX_TOKENS = 8
    MAX_K_WIDE = 12288
    MAX_K_NARROW = 20480
    K_ALIGN = 512
    N_ALIGN = 8
    PLAN_ATTR = "_low_latency_gemm_plan"
    _hooks_registered = False

    def __init__(
        self, weight: torch.Tensor, sfb: torch.Tensor, max_tokens: int = MAX_TOKENS
    ):
        self.weight = weight
        self.sfb = sfb
        self.max_tokens = max_tokens

    @classmethod
    def _max_tokens_for_k(cls, k: int) -> int:
        if k <= cls.MAX_K_WIDE:
            return cls.MAX_TOKENS
        if k <= cls.MAX_K_NARROW:
            return cls.NARROW_MAX_TOKENS
        return 0

    @classmethod
    def register_hooks(cls) -> None:
        if cls._hooks_registered:
            return
        fp8 = "sglang.srt.layers.quantization.fp8.Fp8LinearMethod."
        HookRegistry.register(
            fp8 + "process_weights_after_loading_block_quant",
            cls._process_weights,
            HookType.AROUND,
        )
        HookRegistry.register(fp8 + "apply", cls._apply, HookType.AROUND)
        HookRegistry.apply_hooks()
        cls._hooks_registered = True

    @staticmethod
    def block_scale_group32(
        scale: torch.Tensor, n: int, k: int, block_size: list
    ) -> torch.Tensor:
        """UE8M0 exponents of an FP8 weight scale, one per output row and 32 columns.

        ``scale`` is either fp32 with one power-of-two value per ``block_size``
        tile, or per-row UE8M0 bytes (int32-packed or uint8) per ``block_k``
        columns. Leading group dimensions are kept.
        """
        block_n, block_k = block_size
        if scale.dtype == torch.float32:
            bits = scale.contiguous().view(torch.int32)
            if bool((bits & 0x807FFFFF).any()):
                raise ValueError("fp32 FP8 block scales must be powers of two")
            rows = ((bits >> 23) & 0xFF).to(torch.uint8)
            rows = rows.repeat_interleave(block_n, dim=-2)
        else:
            packed = scale.contiguous()
            rows = packed.reshape(-1).view(torch.uint8).view(*packed.shape[:-1], -1)
        rows = rows[..., :n, : -(-k // block_k)]
        rows = rows.repeat_interleave(block_k // MXFP8_BLOCK_SIZE, dim=-1)
        return rows[..., : k // MXFP8_BLOCK_SIZE].contiguous()

    @classmethod
    def split_rows(cls, layer: torch.nn.Module, rows: int) -> tuple:
        plan = getattr(layer, cls.PLAN_ATTR)
        return tuple(
            cls(plan.weight[s], plan.sfb[s], plan.max_tokens)
            for s in (slice(rows), slice(rows, None))
        )

    def run(self, x: tuple, sm_count: int = -1) -> torch.Tensor:
        from halops import low_latency_mma_gemm

        m = x[0].numel() // x[0].shape[-1]
        q, sfa = x[0].reshape(m, -1), x[1].reshape(m, -1)
        out = q.new_empty(m, self.weight.shape[0], dtype=torch.bfloat16)
        low_latency_mma_gemm(q, self.weight, sfa, self.sfb, out, sm_count=sm_count)
        return out

    @classmethod
    def _process_weights(cls, original_fn, method, layer):
        out = original_fn(method, layer)
        if getattr(method, "use_marlin", False):
            return out
        backend = getattr(method, "mxfp8_dense_backend", None)
        if backend is not None and backend.is_flashinfer_trtllm():
            return out
        weight = getattr(layer, "weight", None)
        scale_param = getattr(layer, "weight_scale_inv", None)
        if weight is None or scale_param is None:
            return out
        weight_data, scale = weight.data, scale_param.data
        if weight_data.dtype != torch.float8_e4m3fn or scale.dim() != 2:
            return out
        n, k = weight_data.shape
        max_tokens = cls._max_tokens_for_k(k)
        if n % cls.N_ALIGN != 0 or k % cls.K_ALIGN != 0 or max_tokens == 0:
            return out
        block_size = getattr(method, "weight_block_size", None)
        if block_size is None and getattr(method, "use_mxfp8", False):
            block_size = [1, MXFP8_BLOCK_SIZE]
        if not block_size or block_size[1] % MXFP8_BLOCK_SIZE != 0:
            return out
        try:
            sfb = cls.block_scale_group32(scale, n, k, block_size)
        except ValueError:
            return out
        setattr(layer, cls.PLAN_ATTR, cls(weight_data, sfb, max_tokens))
        return out

    @classmethod
    def _apply(cls, original_fn, method, layer, x, bias=None):
        plan = getattr(layer, cls.PLAN_ATTR, None)
        if plan is None or bias is not None:
            return original_fn(method, layer, x, bias)
        if isinstance(x, LowLatencyPrequant):
            a = x.q
            m = a.numel() // a.shape[-1]
            if not (1 <= m <= plan.max_tokens):
                raise ValueError(
                    f"low-latency prequant rows {m} exceed plan max_tokens {plan.max_tokens}"
                )
            return plan.run(x).view(*a.shape[:-1], -1)
        if not isinstance(x, torch.Tensor):
            return original_fn(method, layer, x, bias)
        m = x.numel() // x.shape[-1]
        if not (get_is_capture_mode() and 1 <= m <= plan.max_tokens):
            return original_fn(method, layer, x, bias)
        from halops import group_wise_quant

        prequant = group_wise_quant(
            x.reshape(m, -1).contiguous(), mode=HALOPS_MODE, use_swizzle=False
        )
        return plan.run(prequant).view(*x.shape[:-1], -1)


SGLANG_READS = {
    "srt/layers/quantization/fp8.py": (
        "Fp8LinearMethod",
        "process_weights_after_loading_block_quant",
        "apply",
        "weight_block_size",
        "use_marlin",
        "use_mxfp8",
        "mxfp8_dense_backend",
    ),
    "srt/layers/quantization/halops_mxfp8.py": ("HALOPS_MODE",),
    "srt/layers/quantization/mxfp8_block_convert.py": ("MXFP8_BLOCK_SIZE",),
    "srt/model_executor/runner_utils/capture_mode.py": ("get_is_capture_mode",),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
}
