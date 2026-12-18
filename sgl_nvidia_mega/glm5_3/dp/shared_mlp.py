# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The shared expert of a DP-attention MoE layer with its gate_up GEMM and SiLU-mul in
one launch (slot ``dp.shared_gate_up_silu``, SGLang's ``mlp_gate_up_act`` slot).

SGLang offers the slot where ``DeepseekV2MLP.forward`` runs its plain unquantized gate_up
GEMM and SiLU-mul. ``SharedGateUpSilu.__call__(mlp, x)`` serves the MoE layers' shared
experts it was built for: where SGLang's BF16 GEMM runs the gate_up projection on
FlashInfer's warp split-K kernel with tactic T, the call runs that kernel at T with a
32-feature output tile and a SiLU-mul epilogue (``sm103/ep/warp_splitk.py``): each tile
loads 16 gate rows and the 16 matching up rows of the ``[gate; up]`` weight as stored.
The K order of every output depends on T's K tile only, and the epilogue rounds and
activates as the GEMM and ``silu_and_mul`` do, so the output is bit-identical to the
GEMM and activation it replaces (declared numerics: unchanged). Every other call
declines (None), and SGLang runs its GEMM and activation.

SGLang's ``bf16_gemm_route`` names the kernel its dispatch runs: ``WARP_SPLITK`` with
its tuned table's tactic, or ``LOW_M_AUTOTUNE`` (FlashInfer's ``mm_bf16`` with the
CuTe DSL runners, where FlashInfer's autotuner picks the runner and tactic). For the
latter, ``low_m_warp_splitk_tactic`` asks FlashInfer's autotuner for its pick, as
``bf16_gemm_sm100`` does. That pick is known only once SGLang's FlashInfer autotune has
run, after the KV cache is sized: ``build`` compiles the fused kernel for every tactic
FlashInfer's warp split-K runner can return at each low-M row count (and the table's at
the others), and a call whose tactic it did not compile declines, logged. The pick is
this rank's own; the shared expert holds no collective, so ranks may differ.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

SLOT = "dp.shared_gate_up_silu"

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
        "weight",
    ),
    "srt/layers/linear.py": ("MergedColumnParallelLinear", "bias"),
    "srt/layers/quantization/unquant.py": (
        "bf16_gemm_route",
        "Bf16GemmKind",
        "LOW_M_AUTOTUNE",
        "WARP_SPLITK",
        "kind",
        "warp_splitk_tactic",
    ),
    "srt/runtime_context.py": ("get_parallel", "tp_rank"),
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
    # 0.7.8 (taken at main 78157a9d): the warp split-K kernel class is 0.7.6.post1's, now
    # disk-cached and precompiled; bf16_gemm_sm100 still tunes pdl=True under
    # "bf16_gemm_pdl" and builds the warp runner from the compute capability alone
    "0.7.8": ("bf16_gemm_pdl", ()),
}
# FlashInfer versions whose picks the replay reproduces and whose warp split-K GEMM the
# fused kernel reproduces; on another one the slot declines
VALIDATED_FLASHINFER = tuple(PICK_LOOKUP)
# PDL as SGLang's BF16 GEMM launches the warp split-K kernel (pdl=True)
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
    version = _flashinfer_version()
    if version not in PICK_LOOKUP:
        return (
            f"FlashInfer {version or '<unknown>'}: the warp split-K pick and kernel "
            f"are validated on {', '.join(VALIDATED_FLASHINFER)}"
        )
    return None


def refusal(moe) -> Optional[str]:
    """Why this MoE layer's shared expert cannot run the fused gate_up, or None. SGLang
    offers the slot only on its plain unquantized gate_up + SiLU-mul path."""
    from sglang.srt.layers.linear import MergedColumnParallelLinear

    mlp = moe.shared_experts
    if mlp is None or moe.num_fused_shared_experts:
        return "no separate shared expert"
    if not mlp.is_replicated:
        return "the shared expert is tensor-parallel"
    proj = mlp.gate_up_proj
    if type(proj) is not MergedColumnParallelLinear:
        return f"gate_up_proj is a {type(proj).__name__} (a LoRA or other wrapper)"
    if proj.weight.dtype != torch.bfloat16:
        return "gate_up_proj is not BF16"
    if proj.bias is not None:
        return "gate_up_proj has a bias"
    rows = proj.weight.shape[0]
    if rows % 32:
        return f"gate_up rows ({rows}) are not a multiple of 32"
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
    """The fused tactics a low-M call of m rows can take: each tactic FlashInfer's warp
    split-K runner can return for it, widened. Without a cached pick the runner runs its
    default tactic for m rows; a cached pick is one it profiled at the call's tuning
    bucket, m or m rounded up to a power of two (FlashInfer's hybrid buckets below 256
    rows)."""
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
    """The warp split-K tactic FlashInfer's ``mm_bf16(x, weight.T, pdl=True,
    backend="cute-dsl")`` runs (SGLang's low-M route), as (output_tile, token_tile,
    k_tile, stages, b_loader_warps); None when its ``bf16_gemm_sm100`` picks another
    runner, or while FlashInfer autotunes. ``out``: an [m, n] BF16 operand of the pick,
    unwritten."""
    from flashinfer.autotuner import AutoTuner
    from flashinfer.gemm import gemm_base
    from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import default_tactic

    tuner = AutoTuner.get()
    if tuner.is_tuning_mode:
        return None
    m = x.shape[0]
    a = x.view(-1, x.shape[-1])
    b = weight.T
    workspace = gemm_base._get_stream_cache_buf(
        "mm_bf16_workspace", gemm_base.DEFAULT_WORKSPACE_SIZE, a.device
    )
    op, runner_args = PICK_LOOKUP[_flashinfer_version()]
    if "bf16_gemm" in tuner._effective_skip_ops:
        op = "bf16_gemm"
    inputs = [a, b, None, True, out, workspace]
    runners = gemm_base._cute_dsl_bf16_runners(inputs)
    runner, tactic = tuner.choose_one(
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
            "warp split-K epilogue at %s (SGLang's warp split-K tactic %s)",
            m,
            tactic,
            production,
        )


@functools.cache
def _log_stock(m: int, production: tuple, why: str) -> None:
    logger.warning(
        "NVIDIA megakernel: GLM-5.3 shared gate_up at %d rows runs GEMM + SiLU-mul "
        "(SGLang's warp split-K tactic %s): %s",
        m,
        production,
        why,
    )


def _operands(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """The operands bf16_gemm_route describes: contiguous BF16 CUDA rows and weight."""
    return (
        x.dim() == 2
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
    )


class SharedGateUpSilu:
    """``MegakernelSlots.mlp_gate_up_act`` for the MoE layers' shared experts
    (``build``)."""

    def __init__(
        self,
        mlps: frozenset,
        probes: dict,
        shapes: tuple,
        rows: tuple,
        kernels: int,
        cached: int = 0,
    ) -> None:
        # id() of the shared experts' DeepseekV2MLP modules the build serves
        self.mlps = mlps
        # (device, N) -> a [rows, N] BF16 operand of the FlashInfer pick at up to the
        # built low-M rows, never written
        self.probes = probes
        # the gate_up weights' (N, K)
        self.shapes = shapes
        self.rows = rows
        self.kernels = kernels
        # of ``kernels``, those SGLang's persistent CuTe cache served (not compiled)
        self.cached = cached

    def summary(self) -> str:
        shapes = ", ".join(f"[{n}, {k}]" for n, k in self.shapes)
        return (
            f"{SLOT}: shared gate_up {shapes} with SiLU-mul in the warp split-K "
            f"epilogue at {list(self.rows)} rows ({self.kernels} kernels: "
            f"{self.kernels - self.cached} compiled, {self.cached} from the CuTe cache)"
        )

    def __call__(self, mlp, x: torch.Tensor) -> Optional[torch.Tensor]:
        """``act_fn(gate_up_proj(x))`` of a served shared expert in one launch, or None
        (SGLang's GEMM and activation)."""
        from sgl_nvidia_mega.glm5_3.sm103.ep.warp_splitk import (
            run_warp_splitk_silu_mul,
        )

        if id(mlp) not in self.mlps:
            return None
        weight = mlp.gate_up_proj.weight
        tactic = self._fused_tactic(x, weight)
        if tactic is None:
            return None
        out = x.new_empty((x.shape[0], weight.shape[0] // 2))
        return run_warp_splitk_silu_mul(x, weight.T, out, PDL, tactic)

    def _fused_tactic(self, x: torch.Tensor, weight: torch.Tensor):
        """The fused launch's tactic, or None for SGLang's GEMM and activation."""
        from sglang.srt.layers.quantization.unquant import (
            Bf16GemmKind,
            bf16_gemm_route,
        )

        from sgl_nvidia_mega.glm5_3.sm103.ep.warp_splitk import silu_mul_compiled

        # Under torch.compile tracing SGLang's path runs (the pick is host code).
        if torch.compiler.is_compiling() or not _operands(x, weight):
            return None
        m, (n, k) = x.shape[0], weight.shape
        route = bf16_gemm_route(m, n, k)
        if route.kind is Bf16GemmKind.WARP_SPLITK:
            production = tuple(route.warp_splitk_tactic)
        elif route.kind is Bf16GemmKind.LOW_M_AUTOTUNE:
            probe = self.probes.get((x.device, n))
            if probe is None or m > probe.shape[0]:
                return None
            production = low_m_warp_splitk_tactic(x, weight, probe[:m])
        else:
            return None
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
    expert's input row counts in the captured steps): for every MoE layer's gate_up
    shape and row count, compiles the kernel at each tactic SGLang's route can run there
    (the tuned table's warp split-K tactic, or every candidate of FlashInfer's low-M
    pick). Runs in the megakernel build, before the KV cache is sized; raises ValueError
    naming the refused layers (``refusals``)."""
    from sglang.srt.layers.quantization.unquant import Bf16GemmKind, bf16_gemm_route
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    from sgl_nvidia_mega.glm5_3.runtime.compile import compile_stats
    from sgl_nvidia_mega.glm5_3.sm103.ep.warp_splitk import compile_silu_mul

    reasons = refusals(model)
    if reasons:
        raise ValueError("; ".join(reasons))
    inner = model.model
    mlps = [
        layer.mlp.shared_experts
        for layer in inner.layers[inner.start_layer : inner.end_layer]
        if isinstance(layer.mlp, DeepseekV2MoE)
    ]
    shapes = {
        (m.gate_up_proj.weight.device, *m.gate_up_proj.weight.shape) for m in mlps
    }
    probes, kernels, built = {}, 0, set()
    cached_before = compile_stats["cached"]
    for device, n, k in sorted(shapes, key=str):
        low_m = []
        for m in sorted({int(r) for r in rows if int(r) > 0}):
            route = bf16_gemm_route(m, n, k)
            if route.kind is Bf16GemmKind.WARP_SPLITK:
                tactic = widen(tuple(route.warp_splitk_tactic), m, n, k)
                tactics = [] if tactic is None else [tactic]
            elif route.kind is Bf16GemmKind.LOW_M_AUTOTUNE:
                tactics = candidate_tactics(m, n, k, device)
                low_m.append(m)
            else:
                tactics = []
            for tactic in tactics:
                compile_silu_mul(device.index, m, n, k, tactic, PDL)
                kernels += 1
            if tactics:
                built.add(m)
        if low_m:
            probes[(device, n)] = torch.empty(
                (max(low_m), n), dtype=torch.bfloat16, device=device
            )
    return SharedGateUpSilu(
        frozenset(id(m) for m in mlps),
        probes,
        tuple(sorted({(n, k) for _, n, k in shapes})),
        tuple(sorted(built)),
        kernels,
        compile_stats["cached"] - cached_before,
    )
