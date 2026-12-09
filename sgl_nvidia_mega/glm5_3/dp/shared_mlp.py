# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Portions Copyright 2023-2024 SGLang Team (Apache-2.0)
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/srt/models/deepseek_v2.py (DeepseekV2MoE._forward_shared_experts, DeepseekV2MLP.forward),
# python/sglang/srt/layers/quantization/unquant.py (_bf16_low_m_autotune).
"""The shared expert of a DP-attention MoE layer with its gate_up GEMM and SiLU-mul in
one launch.

``SharedGateUpSilu.shared_experts(moe, x)`` returns what
``moe._forward_shared_experts(x)`` does. When SGLang's BF16 GEMM would run the gate_up
projection on FlashInfer's warp split-K kernel with tactic T (its autotuned low-M
``mm_bf16``: bias-free, at most ``_BF16_LOW_M_AUTOTUNE_MAX_M`` rows, under graph
capture), the call runs that kernel at T with a 32-feature output tile and a SiLU-mul
epilogue (``sm103/ep/warp_splitk.py``): each tile loads 16 gate rows and the 16
matching up rows of the ``[gate; up]`` weight as stored. The K order of every output
depends on T's K tile only, and the epilogue rounds and activates as the GEMM and
``silu_and_mul`` do, so the output is bit-identical to the GEMM and activation it
replaces (declared numerics: unchanged). Every other call runs SGLang's GEMM and
activation.

T is FlashInfer's autotuner pick, known only once SGLang's FlashInfer autotune has run,
after the KV cache is sized. ``build`` therefore compiles the fused kernel for every
tactic FlashInfer's warp split-K runner can return at each built row count, and a call
whose tactic it did not compile runs the GEMM and activation (the same values), logged.
The pick is this rank's own; the shared expert holds no collective, so ranks may
differ.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/models/deepseek_v2.py": (
        "DeepseekV2MoE",
        "model",
        "layers",
        "start_layer",
        "end_layer",
        "layer_id",
        "mlp",
        "shared_experts",
        "num_fused_shared_experts",
        "is_replicated",
        "gate_up_proj",
        "down_proj",
        "act_fn",
        "swiglu_limit",
        "use_fused_clamp_act_mul",
        "weight",
    ),
    "srt/layers/linear.py": ("MergedColumnParallelLinear", "quant_method", "bias"),
    "srt/layers/quantization/unquant.py": (
        "UnquantizedLinearMethod",
        "_mm_bf16",
        "_flashinfer_autotuner",
        "_BF16_LOW_M_AUTOTUNE_MAX_M",
        "_CUTE_DSL_BF16_CTA_K",
    ),
    "srt/layers/activation.py": ("SiluAndMul", "forward_cuda"),
    "kernels/fused_op.py": ("_forward_method",),
    "srt/model_executor/runner_utils/capture_mode.py": ("get_is_capture_mode",),
    "srt/model_executor/runner_utils/prefill_graph.py": ("is_in_prefill_graph_scope",),
    "srt/runtime_context.py": ("get_parallel", "tp_rank"),
}

# The SGLang function bodies this module copies or reproduces, by the digest of their
# code (test/unit/test_contract.py pins them)
SGLANG_MIRRORS = {
    "srt/models/deepseek_v2.py:DeepseekV2MoE._forward_shared_experts": (
        "40898dc45a54d40e"
    ),
    "srt/models/deepseek_v2.py:DeepseekV2MLP.forward": "f78fae9bf615f5cc",
    # the gate_up call: forward runs apply, which on CUDA runs the BF16 dispatch, whose
    # first branch is the low-M autotuned mm_bf16 (the tactic lookup copies its take)
    "srt/layers/linear.py:ColumnParallelLinear.forward": "7538aefbf1cabf51",
    "srt/layers/quantization/unquant.py:UnquantizedLinearMethod.apply": (
        "84e3646775f24579"
    ),
    "srt/layers/quantization/unquant.py:_bf16_gemm_dispatch_impl": "7f678770cd557687",
    "srt/layers/quantization/unquant.py:_bf16_low_m_autotune": "a9ac9d38b2056c34",
    # the activation the SiLU-mul epilogue reproduces
    "srt/layers/activation.py:SiluAndMul.forward_cuda": "6e7a35a12d39720a",
}

# FlashInfer version -> how its bf16_gemm_sm100 looks up a pdl=True pick, which
# low_m_warp_splitk_tactic replays: the tuning op (from 0.7.5 a pdl=True call tunes
# under "bf16_gemm_pdl" unless "bf16_gemm" is a skipped op), and the arguments
# _cute_dsl_bf16_runners passes the functools.cache'd warp split-K runner factory (the
# replay must pass the same ones to get the same runner)
PICK_LOOKUP = {
    "0.7.4": ("bf16_gemm", (False,)),
    "0.7.5.post1": ("bf16_gemm_pdl", ()),
    "0.7.6": ("bf16_gemm_pdl", ()),
    # 0.7.6.post1 changes only the SM90 AOT MoE module over 0.7.6
    "0.7.6.post1": ("bf16_gemm_pdl", ()),
}
# FlashInfer versions whose picks the replay reproduces and whose warp split-K GEMM the
# fused kernel reproduces; on another one the slot declines
VALIDATED_FLASHINFER = tuple(PICK_LOOKUP)
# PDL as SGLang's low-M mm_bf16 call launches the GEMM (pdl=True)
PDL = True


def _flashinfer_version() -> str:
    try:
        import flashinfer
    except Exception as e:  # noqa: BLE001
        return f"<not importable: {type(e).__name__}>"
    return str(getattr(flashinfer, "__version__", "")).split("+")[0]


def declined() -> Optional[str]:
    """Why the slot runs SGLang's shared expert on this install (the same on every
    rank), or None."""
    from sglang.srt.layers.quantization.unquant import _mm_bf16

    if _mm_bf16 is None:
        return (
            "SGLang's BF16 GEMM runs no autotuned low-M mm_bf16 here (the BF16 GEMM "
            "backend is not cutedsl, the GPU is SM107, or FlashInfer autotune is off)"
        )
    version = _flashinfer_version()
    if version not in PICK_LOOKUP:
        return (
            f"FlashInfer {version or '<unknown>'}: the warp split-K pick and kernel "
            f"are validated on {', '.join(VALIDATED_FLASHINFER)}"
        )
    return None


def refusal(moe) -> Optional[str]:
    """Why this MoE layer's shared expert cannot run the fused gate_up, or None."""
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers.linear import MergedColumnParallelLinear
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    mlp = moe.shared_experts
    if mlp is None or moe.num_fused_shared_experts:
        return "no separate shared expert"
    if not mlp.is_replicated:
        return "the shared expert is tensor-parallel"
    proj = mlp.gate_up_proj
    if type(proj) is not MergedColumnParallelLinear:
        return f"gate_up_proj is a {type(proj).__name__} (a LoRA or other wrapper)"
    if not isinstance(proj.quant_method, UnquantizedLinearMethod) or (
        proj.weight.dtype != torch.bfloat16
    ):
        return "gate_up_proj is not an unquantized BF16 linear"
    if proj.bias is not None:
        return "gate_up_proj has a bias"
    rows = proj.weight.shape[0]
    if rows % 32:
        return f"gate_up rows ({rows}) are not a multiple of 32"
    if mlp.swiglu_limit is not None:
        return "the clamped SwiGLU (swiglu_limit) is another activation"
    if mlp.use_fused_clamp_act_mul:
        return "the activation takes the ROCm fused clamp path"
    act = mlp.act_fn
    if type(act) is not SiluAndMul or act._forward_method not in (
        None,
        act.forward_cuda,
    ):
        return "the activation is not SiluAndMul's CUDA kernel"
    return None


def refusals(model) -> list[str]:
    """Every reason the MoE layers' shared experts cannot run the fused gate_up, each
    with the layers it applies to."""
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    inner = model.model
    layers: dict[str, list[int]] = {}
    for layer in inner.layers[inner.start_layer : inner.end_layer]:
        if isinstance(layer.mlp, DeepseekV2MoE):
            why = refusal(layer.mlp)
            if why is not None:
                layers.setdefault(why, []).append(layer.layer_id)
    return [f"MoE layers {ids}: {why}" for why, ids in layers.items()]


@functools.cache
def widen(production: tuple, m: int, n: int, k: int):
    """FlashInfer's warp split-K tactic ``production`` with output_tile 32 (16 gate and 16
    up features per tile), or None. The K order of each output depends on k_tile only, so
    a wider output tile keeps every value; with too little shared memory for its stages,
    take the deepest legal ring."""
    from sgl_nvidia_mega.glm5_3.sm103.ep.warp_splitk import (
        WarpSplitKTactic,
        validate_tactic,
    )

    output_tile, token_tile, k_tile, stages, b_loader_warps = production
    for depth in range(stages, 0, -1):
        tactic = WarpSplitKTactic(32, token_tile, k_tile, depth, b_loader_warps)
        try:
            validate_tactic(tactic, m, n, k)
        except ValueError:
            continue
        return tactic
    return None


def candidate_tactics(m: int, n: int, k: int, device) -> list:
    """The fused tactics an m-row call can take: each tactic FlashInfer's warp split-K
    runner can return for it, widened. Without a cached pick the runner runs its default
    tactic for m rows; a cached pick is one it profiled at the call's tuning bucket, m
    or m rounded up to a power of two (FlashInfer's hybrid buckets below 256 rows)."""
    from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import (
        autotune_tactics,
        default_tactic,
    )

    picks = []
    with torch.cuda.device(device):
        try:
            picks.append(default_tactic(m, n, k))
        except ValueError:
            pass
        for bucket in sorted({m, 1 << (m - 1).bit_length()}):
            picks += autotune_tactics(bucket, n, k)
    fused = []
    for pick in picks:
        tactic = widen(dataclasses.astuple(pick), m, n, k)
        if tactic is not None and tactic not in fused:
            fused.append(tactic)
    return fused


def low_m_warp_splitk_tactic(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> Optional[tuple]:
    """The warp split-K tactic SGLang's BF16 GEMM runs for the bias-free ``x @ weight.T``,
    as (output_tile, token_tile, k_tile, stages, b_loader_warps); None when it runs
    another kernel. On CUDA, ``UnquantizedLinearMethod.apply`` hands the call to
    ``_bf16_gemm_dispatch_impl``, which first tries ``_bf16_low_m_autotune``: outside
    FlashInfer autotuning it takes the calls below and runs FlashInfer's
    ``mm_bf16(..., pdl=True, backend="cute-dsl")``, whose ``bf16_gemm_sm100`` picks the
    runner and tactic as below. ``out``: an [m, n] BF16 operand of the pick, unwritten."""
    from sglang.srt.layers.quantization.unquant import (
        _BF16_LOW_M_AUTOTUNE_MAX_M,
        _CUTE_DSL_BF16_CTA_K,
        _flashinfer_autotuner,
        _mm_bf16,
    )
    from sglang.srt.model_executor.runner_utils.capture_mode import (
        get_is_capture_mode,
    )
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        is_in_prefill_graph_scope,
    )

    if _mm_bf16 is None or _flashinfer_autotuner.is_tuning_mode:
        return None
    m = x.numel() // x.shape[-1]
    taken = 0 < m <= _BF16_LOW_M_AUTOTUNE_MAX_M and (
        torch.compiler.is_compiling()
        or get_is_capture_mode()
        or is_in_prefill_graph_scope()
        or (x.is_cuda and torch.cuda.is_current_stream_capturing())
    )
    if not (
        taken
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and weight.shape[1] % _CUTE_DSL_BF16_CTA_K == 0
        and not weight.requires_grad
    ):
        return None
    from flashinfer.gemm import gemm_base
    from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import default_tactic

    a = x.view(-1, x.shape[-1])
    b = weight.T
    workspace = gemm_base._get_stream_cache_buf(
        "mm_bf16_workspace", gemm_base.DEFAULT_WORKSPACE_SIZE, a.device
    )
    op, runner_args = PICK_LOOKUP[_flashinfer_version()]
    if "bf16_gemm" in _flashinfer_autotuner._effective_skip_ops:
        op = "bf16_gemm"
    inputs = [a, b, None, True, out, workspace]
    runners = gemm_base._cute_dsl_bf16_runners(inputs)
    runner, tactic = _flashinfer_autotuner.choose_one(
        op, runners, gemm_base._BF16_GEMM_SM100_TUNING_CONFIG, inputs
    )
    if isinstance(runner, gemm_base._CuteDSLBf16Runner) and not (
        runner.supports_inputs(inputs) and runner.is_tactic_compatible(inputs, tactic)
    ):
        runner, tactic = runners[0], -1
    major, minor = torch.cuda.get_device_capability(a.device)
    warp = gemm_base._cute_dsl_warp_splitk_bf16_gemm_runner(
        major * 10 + minor, *runner_args
    )
    if runner is not warp:
        return None
    if tactic == -1:
        t = default_tactic(m, weight.shape[0], weight.shape[1])
        return (t.output_tile, t.token_tile, t.k_tile, t.stages, t.b_loader_warps)
    return tuple(tactic)


def _rank0() -> bool:
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().tp_rank == 0


@functools.cache
def _log_fused(m: int, production: tuple, tactic) -> None:
    if _rank0():
        logger.info(
            "NVIDIA megakernel: GLM-5.3 shared gate_up at %d rows runs SiLU-mul in the "
            "warp split-K epilogue at %s (FlashInfer's pick %s)",
            m,
            tactic,
            production,
        )


@functools.cache
def _log_stock(m: int, production: tuple, why: str) -> None:
    logger.warning(
        "NVIDIA megakernel: GLM-5.3 shared gate_up at %d rows runs GEMM + SiLU-mul "
        "(FlashInfer's warp split-K pick %s): %s",
        m,
        production,
        why,
    )


class SharedGateUpSilu:
    """The MoE layers' shared experts with the fused gate_up (``build``)."""

    def __init__(self, probes: dict, shapes: tuple, rows: tuple, kernels: int) -> None:
        # (device, N) -> a [_BF16_LOW_M_AUTOTUNE_MAX_M, N] BF16 operand of the tactic
        # lookup, never written
        self.probes = probes
        # the gate_up weights' (N, K)
        self.shapes = shapes
        self.rows = rows
        self.kernels = kernels

    def summary(self) -> str:
        shapes = ", ".join(f"[{n}, {k}]" for n, k in self.shapes)
        return (
            f"shared gate_up {shapes} with SiLU-mul in the warp split-K epilogue at "
            f"{list(self.rows)} rows ({self.kernels} kernels compiled)"
        )

    def shared_experts(self, moe, hidden_states: torch.Tensor):
        """``moe._forward_shared_experts(hidden_states)`` (no pre-quantized input):
        ``DeepseekV2MLP.forward`` of a replicated, unquantized BF16 shared expert on
        CUDA (``refusal``), with the gate_up GEMM and activation fused where SGLang's GEMM
        runs warp split-K."""
        if (hidden_states.shape[0] > 0) and (moe.num_fused_shared_experts == 0):
            mlp = moe.shared_experts
            x = self._gate_up_silu(mlp, hidden_states)
            x, _ = mlp.down_proj(x)
            return x
        else:
            return None

    def _gate_up_silu(self, mlp, x: torch.Tensor) -> torch.Tensor:
        """``act_fn(gate_up_proj(x))``."""
        from sgl_nvidia_mega.glm5_3.sm103.ep.warp_splitk import (
            run_warp_splitk_silu_mul,
        )

        weight = mlp.gate_up_proj.weight
        tactic = self._fused_tactic(x, weight)
        if tactic is None:
            gate_up, _ = mlp.gate_up_proj(x)
            return mlp.act_fn(gate_up)
        out = x.new_empty((x.shape[0], weight.shape[0] // 2))
        return run_warp_splitk_silu_mul(x, weight.T, out, PDL, tactic)

    def _fused_tactic(self, x: torch.Tensor, weight: torch.Tensor):
        """The fused launch's tactic, or None for SGLang's GEMM and activation."""
        from sgl_nvidia_mega.glm5_3.sm103.ep.warp_splitk import silu_mul_compiled

        # Under torch.compile tracing the stock path runs (the pick is host code).
        if x.dim() != 2 or torch.compiler.is_compiling():
            return None
        m, (n, k) = x.shape[0], weight.shape
        probe = self.probes.get((x.device, n))
        if probe is None or m > probe.shape[0]:
            return None
        production = low_m_warp_splitk_tactic(x, weight, probe[:m])
        if production is None:
            return None
        tactic = widen(production, m, n, k)
        if tactic is None:
            _log_stock(m, production, "no legal 32-feature variant")
            return None
        if not silu_mul_compiled(x.device.index, m, n, k, tactic, PDL):
            _log_stock(m, production, f"{tactic} was not compiled at build")
            return None
        _log_fused(m, production, tactic)
        return tactic


def build(model, rows) -> SharedGateUpSilu:
    """The fused shared gate_up of ``model``'s MoE layers at ``rows`` (the shared
    expert's input row counts in the captured steps): compiles the kernel for every
    MoE layer's gate_up shape at each row count SGLang's low-M path takes, at every
    tactic ``candidate_tactics`` names. Runs in the megakernel build, before the KV cache
    is sized; raises ValueError naming the refused layers (``refusals``)."""
    from sglang.srt.layers.quantization.unquant import _BF16_LOW_M_AUTOTUNE_MAX_M
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    from sgl_nvidia_mega.glm5_3.sm103.ep.warp_splitk import compile_silu_mul

    reasons = refusals(model)
    if reasons:
        raise ValueError("; ".join(reasons))
    inner = model.model
    shapes = {
        (w.device, *w.shape)
        for w in (
            layer.mlp.shared_experts.gate_up_proj.weight
            for layer in inner.layers[inner.start_layer : inner.end_layer]
            if isinstance(layer.mlp, DeepseekV2MoE)
        )
    }
    built = tuple(sorted({m for m in rows if 1 <= m <= _BF16_LOW_M_AUTOTUNE_MAX_M}))
    probes, kernels = {}, 0
    for device, n, k in sorted(shapes, key=str):
        probes[(device, n)] = torch.empty(
            (_BF16_LOW_M_AUTOTUNE_MAX_M, n), dtype=torch.bfloat16, device=device
        )
        for m in built:
            for tactic in candidate_tactics(m, n, k, device):
                compile_silu_mul(device.index, m, n, k, tactic, PDL)
                kernels += 1
    return SharedGateUpSilu(
        probes, tuple(sorted({(n, k) for _, n, k in shapes})), built, kernels
    )
