# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The attention o_proj GEMM whose epilogue pushes each output row into its owner rank's
attention-TP reduce-scatter slot: SGLang's TGV BF16 GEMM with its row-push epilogue
(``tgv_push_build`` / ``tgv_push_gemm``).

``x @ weight.T`` for the attention-TP group's rows ``x`` [M, K] (this rank's partial
sums; ``weight`` [N, K]): row r goes to owner rank ``r // shard_rows``, into slot
(phase, this rank) of the owner's push workspace, at
``owner_bases[owner] + phase * phase_stride + (r % shard_rows) * N * 2``; SGLang's kernel
reads the phase after its PDL wait, sends each all-zero 32-bit word as 0x00008000 (the
push plane's empty marker) and never commits. The attention-TP fused reduce-scatter +
residual add + RMSNorm then only receives.

Numerics: bitwise identical to the stock path it replaces, SGLang's BF16 GEMM on TGV at
the TGV GEMM's own tactic followed by the reduce-scatter
(``test_glm5_3_oproj_push_bitwise.py`` checks the pushed rows against SGLang's TGV GEMM
on an SM100-family GPU). It serves only rows where SGLang's dispatch runs TGV
(``stock_tgv_tactic``: SGLang's ``bf16_gemm_route``) at a tactic the push variant takes
(``tgv_push_tactic``), so the receive sums the values the stock GEMM would have produced.

``build`` compiles SGLang's push kernel for the row counts it serves (``serves``);
``gemm_reduce_scatter_push`` launches it and raises for rows that were not built.
"""

from __future__ import annotations

from typing import Iterable, Optional

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/ops/gemm/cutedsl_bf16_gemm.py": (
        "tgv_push_tactic",
        "tgv_push_build",
        "tgv_push_build(use_pdl)",
        "tgv_push_gemm",
        "tgv_push_gemm(tactic)",
        "tgv_push_gemm(owner_bases)",
        "tgv_push_gemm(epoch_ptr)",
        "tgv_push_gemm(phase_stride)",
        "tgv_push_gemm(shard_rows)",
        "tgv_push_gemm(use_pdl)",
    ),
    "srt/layers/quantization/unquant.py": (
        "bf16_gemm_route",
        "Bf16GemmKind",
        "TGV",
        "kind",
        "tgv_tactic",
    ),
}


def push_tactic(tactic: int) -> Optional[int]:
    """``tactic`` (a tactic id of SGLang's TGV GEMM) when SGLang's push variant can run
    it, else None."""
    from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import tgv_push_tactic

    return tgv_push_tactic(tactic)


def stock_tgv_tactic(m: int, n: int, k: int) -> Optional[int]:
    """The TGV tactic SGLang's BF16 GEMM runs a bias-free, contiguous BF16 [m, k] x
    [n, k]^T on inside CUDA graphs (its ``bf16_gemm_route``), or None when it runs
    another kernel."""
    from sglang.srt.layers.quantization.unquant import Bf16GemmKind, bf16_gemm_route

    route = bf16_gemm_route(m, n, k)
    return route.tgv_tactic if route.kind is Bf16GemmKind.TGV else None


def serves(m: int, n: int, k: int, world_size: int) -> Optional[int]:
    """The TGV tactic the push runs for the group's m rows of an [n, k] weight over
    ``world_size`` attention-TP ranks, or None: m splits evenly over the ranks, SGLang's
    GEMM runs TGV there (``stock_tgv_tactic``) and the push variant can run its tactic
    (``push_tactic``). Depends on host facts every rank shares."""
    if world_size < 1 or m <= 0 or m % world_size or n % 8 or k % 8:
        return None
    tactic = stock_tgv_tactic(m, n, k)
    return None if tactic is None else push_tactic(tactic)


# (device index, M, N, K, world size, PDL) -> the tactic ``build`` compiled for M rows
_BUILT: dict = {}


def build(
    weight: torch.Tensor,
    rows: Iterable[int],
    world_size: int,
    *,
    use_pdl: bool = True,
) -> dict[int, int]:
    """Compile SGLang's push GEMM of ``weight`` [N, K] (BF16, row-major) for each row
    count in ``rows`` (the attention-TP group's rows per call) that ``serves`` names a
    tactic for, over ``world_size`` ranks (``tgv_push_build``; one kernel per tactic).
    Returns {rows: tactic} for the built row counts. Runs in the megakernel build, after
    SGLang fixed its BF16 GEMM configuration and before the KV cache is sized; SGLang
    raises during CUDA graph capture."""
    from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import tgv_push_build

    n, k = weight.shape
    served = {}
    for m in sorted(set(rows)):
        tactic = serves(m, n, k, world_size)
        if tactic is None:
            continue
        tgv_push_build(weight, m, tactic, world_size, use_pdl=use_pdl)
        _BUILT[(weight.device.index, m, n, k, world_size, use_pdl)] = tactic
        served[m] = tactic
    return served


def built_tactic(
    device_index: Optional[int],
    m: int,
    n: int,
    k: int,
    world_size: int,
    *,
    use_pdl: bool = True,
) -> Optional[int]:
    """The tactic ``build`` compiled for m rows of an [n, k] weight over ``world_size``
    ranks, or None."""
    return _BUILT.get((device_index, m, n, k, world_size, use_pdl))


def gemm_reduce_scatter_push(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    *,
    tactic: int,
    owner_bases: torch.Tensor,
    phase_stride: int,
    epoch_ptr: int,
    shard_rows: int,
    use_pdl: bool = True,
) -> None:
    """Push ``x @ weight.T`` (x [M, K], weight [N, K], BF16) row by row: row r into owner
    ``r // shard_rows`` at ``owner_bases[owner] + phase * phase_stride +
    (r % shard_rows) * N * 2``, phase read from ``epoch_ptr`` after the PDL wait.
    ``owner_bases``: int64 [world] device addresses of this rank's phase-0 slot in each
    owner's workspace; ``phase_stride``: world * slot bytes. ``out`` [M, N] only fixes
    the layout and is never written. ``tactic``: the one ``build`` compiled for M rows
    (``built_tactic``); raises when M rows were not built. Never commits."""
    from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import tgv_push_gemm

    m, k = x.shape
    n = weight.shape[0]
    world = owner_bases.numel()
    built = _BUILT.get((x.device.index, m, n, k, world, use_pdl))
    if built is None:
        raise RuntimeError(
            f"the o_proj push GEMM was not built for {m} rows of [{n}, {k}] over "
            f"{world} ranks (build)"
        )
    if tactic != built:
        raise ValueError(
            f"the o_proj push GEMM was built at tactic {built} for {m} rows, not {tactic}"
        )
    tgv_push_gemm(
        x,
        weight,
        out,
        tactic=tactic,
        owner_bases=owner_bases,
        epoch_ptr=epoch_ptr,
        phase_stride=phase_stride,
        shard_rows=shard_rows,
        use_pdl=use_pdl,
    )


__all__ = [
    "build",
    "built_tactic",
    "gemm_reduce_scatter_push",
    "push_tactic",
    "serves",
    "stock_tgv_tactic",
]
