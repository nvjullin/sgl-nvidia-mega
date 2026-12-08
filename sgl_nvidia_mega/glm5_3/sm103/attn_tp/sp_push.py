# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Portions Copyright 2023-2024 SGLang Team (Apache-2.0)
# Adapted from SGLang (Apache-2.0, SGLang Team): python/sglang/kernels/ops/communication/sp_collective.py
# (Tuning, _jit_module, reduce_scatter_res, all_gather, all_gather_push).
"""Launchers of the attention-TP push collectives (``sp_push.cuh`` next to this file): one JIT module per
attention-TP world size, on SGLang's ``load_jit`` and its ``sgl_kernel/*`` headers.

Every launcher takes the world size, the group's ``Communicator`` (SGLang's ``sgl.distributed.Communicator``
over the attention-TP group's shared symmetric workspace, from its ``WorkspaceLease.get_communicator``) and
BF16 tensors, and runs one kernel on the current stream. The caller decides whether a call fits (the glue in
``glm5_3/dp/attn_tp.py``); the kernels check shapes and raise on a misfit.

``build(world_size)`` compiles the module (every kernel below, all specializations: they depend on the world
size and PDL only; row counts and widths are runtime arguments). A launch for a world size that was not built
raises, so no step compiles; ``build`` raises during CUDA-graph capture.

Numerics, per launcher (the stock path in SGLang is NCCL's reduce-scatter / all-gather and its fused add +
RMSNorm, so every reduction here changes the arithmetic on purpose):

- ``reduce_scatter``: each output element is bf16 of the fp32 sum of the world partials in rank order;
  bitwise identical to SGLang's ``sp_collective.reduce_scatter_res`` without a residual.
- ``all_gather`` / ``all_gather_push`` / ``all_gather_pushed``: a copy, except that a 32-bit word of two +0.0
  BF16 values comes back as (-0.0, +0.0) (the protocol's empty marker is the all-zero word): equal values,
  bitwise identical to SGLang's ``sp_collective.all_gather`` / ``all_gather_push``.
- ``reduce_scatter_add_rmsnorm``: with rs the ``reduce_scatter`` value and x = fp32(rs) + fp32(residual), writes
  bf16(x) to the residual (bitwise the reduce-scatter followed by an fp32 add rounded once) and
  bf16(x * rsqrt(mean(x^2) + eps) * gamma) to the output; the norm's sum of squares runs in another order than
  a separate fused add + RMSNorm (the output may differ in the last bits). ``cluster_size`` 3 changes only that order.
- ``reduce_scatter_add_rmsnorm_pushed``: the cluster kernel's receive, bitwise identical to
  ``reduce_scatter_add_rmsnorm`` (cluster 3) when the producer pushed what that kernel's push phase stores.
- ``all_gather_pushed_seg_rmsnorm``: the gathered rows as ``all_gather_pushed``; each segment
  bf16(x * rsqrt(mean(x^2) + eps) * gamma) of the gathered fp32 values, the sum of squares in another order than
  a separate RMSNorm (the output may differ in the last bits). ``early_trigger`` moves only the PDL trigger.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Dict, NamedTuple

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": (
        "is_arch_support_pdl",
        "load_jit",
        "make_cpp_args",
    ),
    "kernels/jit/utils/compile/loader.py": (
        "load_jit(cuda_files)",
        "load_jit(cuda_wrappers)",
        "load_jit(extra_cuda_cflags)",
    ),
}
# SGLang's C++ headers sp_push.cuh includes and the names it uses from them; the files are under
# python/sglang/kernels/jit/include (test/unit/test_glm5_3_dp_attn_tp.py checks them). The Communicator object
# crosses into the kernels as host::distributed::CommunicatorRef, whose layout comes from the installed SGLang's
# communicator.cuh at compile time, as for SGLang's own modules.
SGLANG_HEADERS = {
    "sgl_kernel/tensor.h": ("TensorMatcher", "SymbolicSize", "SymbolicDevice"),
    "sgl_kernel/utils.h": ("CHECK_HOST",),
    "sgl_kernel/utils.cuh": (
        "LaunchKernel",
        "enable_pdl",
        "PDLWaitPrimary",
        "PDLTriggerSecondary",
    ),
    "sgl_kernel/vec.cuh": ("AlignedVector", "reduce_vec"),
    "sgl_kernel/type.cuh": ("cast",),
    "sgl_kernel/distributed/communicator.cuh": (
        "kMaxWorldSize",
        "EpochCounter",
        "LamportTrait",
        "clear_pos_zero",
        "has_pos_zero",
        "fill_pos_zero",
        "commit",
        "load",
        "PushPlaneObj",
        "workspaces",
        "mc_workspace",
        "counter",
        "slot_bytes",
        "CommunicatorObj",
        "CommunicatorRef",
        "get_push_obj",
        "get_rank",
        "get_world_size",
    ),
    "sgl_kernel/distributed/ptx.cuh": (
        "ld_global_16B",
        "st_global_16B",
        "ld_relaxed_16B",
        "st_relaxed_16B",
        "st_multimem_16B",
    ),
}
# The SGLang function bodies this module copies, by the digest of their code (test/unit/test_contract.py pins
# them); the kernels they launch are copied into sp_push.cuh
SGLANG_MIRRORS = {
    "kernels/ops/communication/sp_collective.py:reduce_scatter_res": "6ac8afa950ec2542",
    "kernels/ops/communication/sp_collective.py:all_gather": "f5b548a4ab68d08b",
    "kernels/ops/communication/sp_collective.py:all_gather_push": "9f993fb9be15f991",
}

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# The JIT module family of this package (SGLang's cache directory key) and this module's name in it
FAMILY = "sgl_nvidia_mega_glm5_3"
NAME = "attn_tp_push"
# kMaxWorldSize of sgl_kernel/distributed/communicator.cuh: the push plane's largest world
MAX_WORLD = 16
# Every exported launcher of sp_push.cuh's Glm53AttnTpPushKernel
WRAPPERS = (
    "reduce_scatter",
    "reduce_scatter_add_rmsnorm",
    "reduce_scatter_add_rmsnorm_pushed",
    "all_gather",
    "all_gather_push",
    "all_gather_pushed",
    "all_gather_pushed_seg_rmsnorm",
)
# The cluster shape the cluster kernels are compiled for: 6144-wide rows over 3 CTAs of 256 threads
CLUSTER_ROW_WIDTH = 6144
CLUSTER_SIZE = 3


class Tuning(NamedTuple):
    num_blocks: int
    block_size: int


_MODULES: Dict[int, Module] = {}


def built(world_size: int) -> bool:
    return world_size in _MODULES


def build(world_size: int) -> None:
    """Compile (or load from SGLang's JIT cache) every launcher for ``world_size`` ranks; a no-op when built.
    Runs in the megakernel build; raises during CUDA-graph capture."""
    if not 1 < world_size <= MAX_WORLD:
        raise ValueError(
            f"the attention-TP push collectives serve 2-{MAX_WORLD} ranks, not {world_size}"
        )
    if world_size in _MODULES:
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "the attention-TP push collectives compile at the megakernel build, not during CUDA-graph capture"
        )
    from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args

    args = make_cpp_args(world_size, is_arch_support_pdl())
    cls = f"Glm53AttnTpPushKernel<{args}>"
    _MODULES[world_size] = load_jit(
        FAMILY,
        NAME,
        *args,
        cuda_files=[str(Path(__file__).with_suffix(".cuh"))],
        cuda_wrappers=[(name, f"{cls}::{name}") for name in WRAPPERS],
        extra_cuda_cflags=["-O3"],
    )


def _module(world_size: int) -> Module:
    module = _MODULES.get(world_size)
    if module is None:
        raise RuntimeError(
            f"the attention-TP push collectives were not built for {world_size} ranks; build() runs at the "
            "megakernel build"
        )
    return module


def reduce_scatter(
    world_size: int, comm, input: torch.Tensor, output: torch.Tensor, *, tuning: Tuning
) -> torch.Tensor:
    """Sum ``input`` (the group's [world * rows, ...] partial sums) over the group into this rank's ``output``
    [rows, ...] (the ``rank``-th row shard)."""
    _module(world_size).reduce_scatter(
        comm, input.view(-1), output.view(-1), tuning.num_blocks, tuning.block_size
    )
    return output


def reduce_scatter_add_rmsnorm(
    world_size: int,
    comm,
    input: torch.Tensor,
    output: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    tuning: Tuning,
    cluster_size: int,
) -> torch.Tensor:
    """Reduce-scatter ``input`` (the group's [world * rows, width] partial sums) onto this rank's rows, add them
    to ``residual`` ([rows, width], updated in place) and write the RMSNorm (``weight``, ``eps``) of the sum into
    ``output``. ``cluster_size`` 1: one CTA per row, at least ``rows`` blocks. 3 (width 6144 only): each row over
    a 3-CTA cluster, ``tuning`` = (a multiple of 3 CTAs, 256 threads)."""
    _module(world_size).reduce_scatter_add_rmsnorm(
        comm,
        input.view(-1),
        output.view(-1),
        residual.view(-1),
        weight.view(-1),
        eps,
        tuning.num_blocks,
        tuning.block_size,
        cluster_size,
    )
    return output


def reduce_scatter_add_rmsnorm_pushed(
    world_size: int,
    comm,
    output: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    tuning: Tuning,
) -> torch.Tensor:
    """``reduce_scatter_add_rmsnorm`` (cluster 3, width 6144) for partial rows a fused producer already pushed
    into every owner's slot of the current phase: ``output`` and ``residual`` are this rank's [rows, 6144] shard;
    ``tuning`` = (a multiple of 3 CTAs, 256 threads)."""
    _module(world_size).reduce_scatter_add_rmsnorm_pushed(
        comm,
        output.view(-1),
        residual.view(-1),
        weight.view(-1),
        eps,
        tuning.num_blocks,
        tuning.block_size,
    )
    return output


def all_gather(
    world_size: int, comm, input: torch.Tensor, output: torch.Tensor, *, tuning: Tuning
) -> torch.Tensor:
    """Every rank's ``input`` shard into ``output`` in rank order, by multicast stores (needs multicast)."""
    _module(world_size).all_gather(
        comm, input.view(-1), output.view(-1), tuning.num_blocks, tuning.block_size
    )
    return output


def all_gather_push(
    world_size: int, comm, input: torch.Tensor, output: torch.Tensor, *, tuning: Tuning
) -> torch.Tensor:
    """``all_gather`` through unicast pushes, for push planes without multicast."""
    _module(world_size).all_gather_push(
        comm, input.view(-1), output.view(-1), tuning.num_blocks, tuning.block_size
    )
    return output


def all_gather_pushed(
    world_size: int, comm, output: torch.Tensor, *, tuning: Tuning
) -> torch.Tensor:
    """The receive half of ``all_gather`` into ``output`` (every rank's shard in rank order), for shards a fused
    producer already stored into slot (phase, rank) of every rank through the multicast alias."""
    flat = output.view(-1)
    _module(world_size).all_gather_pushed(
        comm,
        flat[: flat.numel() // world_size],
        flat,
        tuning.num_blocks,
        tuning.block_size,
    )
    return output


def all_gather_pushed_seg_rmsnorm(
    world_size: int,
    comm,
    output: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    q_gamma: torch.Tensor,
    k_gamma: torch.Tensor,
    *,
    q_eps: float,
    k_eps: float,
    q_col0: int,
    k_col0: int,
    early_trigger: bool,
    tuning: Tuning,
) -> torch.Tensor:
    """``all_gather_pushed`` into ``output`` [rows, width] that also writes RMSNorm(output[:, q_col0 : q_col0 +
    q_cols]) * q_gamma into ``q_out`` and the same for the k segment into ``k_out``; one CTA per gathered row
    (``tuning.num_blocks`` CTAs stride over the rows). ``early_trigger``: the next kernel (PDL) may launch before
    the receive instead of after it."""
    flat = output.view(-1)
    _module(world_size).all_gather_pushed_seg_rmsnorm(
        comm,
        flat[: flat.numel() // world_size],
        flat,
        q_out,
        k_out,
        q_gamma,
        k_gamma,
        q_eps,
        k_eps,
        output.shape[-1],
        q_col0,
        k_col0,
        early_trigger,
        tuning.num_blocks,
        tuning.block_size,
    )
    return output
