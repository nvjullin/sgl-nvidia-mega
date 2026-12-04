# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Expert-parallel MoE dispatch/combine by one-way Lamport pushes over symmetric memory.

Decode-sized batches only: every rank sends a header for each of ``rows_per_src`` rows (the per-call row
capacity, equal on every rank) to every rank, and the routed rows to the ranks holding their experts.
Coverage: GB300 (SM103), EP world 2-32, top-8, BF16 combine, NVFP4 (E2M1 + linear E4M3 scales) dispatch,
hidden a multiple of 256. Protocol and invariants: ``push_a2a.cuh`` next to this file.

The caller owns the inboxes: one symmetric allocation per rank holding the dispatch inbox
(``dispatch_inbox_bytes``) followed by the combine inbox (``combine_inbox_bytes``), zero-filled, plus a
rank-local int64 phase word. ``peers`` tensors hold every rank's inbox address (CPU int64).
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import torch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": (
        "cache_once",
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

if TYPE_CHECKING:
    from tvm_ffi.module import Module

TOP_K = 8


def record_bytes(hidden_size: int) -> int:
    """Bytes of one dispatch record: 64 B header (ids, fp32 weights, round tags), then an NVFP4 row and its
    E4M3 scales."""
    return 64 + hidden_size // 2 + hidden_size // 16


def dispatch_inbox_bytes(world_size: int, m_cap: int, hidden_size: int) -> int:
    return 2 * world_size * m_cap * record_bytes(hidden_size)


def combine_inbox_bytes(world_size: int, m_cap: int, hidden_size: int) -> int:
    return 2 * world_size * m_cap * hidden_size * 2


@cache_once
def _jit_module(world_size: int, hidden_size: int) -> Module:
    args = make_cpp_args(world_size, hidden_size, TOP_K, is_arch_support_pdl())
    cls = f"MoeA2APushKernel<{args}>"
    return load_jit(
        "sgl_nvidia_mega_glm5_3",
        "moe_a2a_push",
        *args,
        cuda_files=[str(Path(__file__).with_suffix(".cuh"))],
        cuda_wrappers=[
            ("dispatch", f"{cls}::dispatch"),
            ("dispatch_quant", f"{cls}::dispatch_quant"),
            ("dispatch_route", f"{cls}::dispatch_route"),
            ("dispatch_quant_route", f"{cls}::dispatch_quant_route"),
            ("combine", f"{cls}::combine"),
            ("finalize_combine", f"{cls}::finalize_combine"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def load(world_size: int, hidden_size: int) -> None:
    """Compile (or load from SGLang's JIT cache) every launcher below for ``world_size`` ranks and
    ``hidden_size``; each launcher then finds its module cached."""
    _jit_module(world_size, hidden_size)


@functools.cache
def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def moe_a2a_push_dispatch(
    x: torch.Tensor,
    x_sf: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    peers: torch.Tensor,
    counter: torch.Tensor,
    world_size: int,
    rank: int,
    rows_per_src: int,
    m_cap: int,
    experts_per_rank: int,
    num_blocks: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Send this rank's ``n <= rows_per_src`` rows (``x`` [n, H/2] u8 NVFP4 with ``x_sf`` [n, H/16] u8 linear
    scales; ``ids`` [n, 8] i32, ``weights`` [n, 8] f32) to the ranks holding their experts. Returns the runner
    inputs for ``world_size * rows_per_src`` rows (row ``src * rows_per_src + t``): x, x_sf, ids (-1 for a row
    not routed here; its other fields are undefined), weights. Must be followed by ``moe_a2a_push_combine``."""
    rows = world_size * rows_per_src
    x_out = x.new_empty((rows, x.shape[1]))
    ids_out = ids.new_empty((rows, TOP_K))
    weights_out = weights.new_empty((rows, TOP_K))
    x_sf_out = x_sf.new_empty((rows, x_sf.shape[1]))
    _jit_module(world_size, x.shape[1] * 2).dispatch(
        x,
        x_sf,
        ids,
        weights,
        x_out,
        x_sf_out,
        ids_out,
        weights_out,
        peers,
        counter,
        rank,
        rows_per_src,
        m_cap,
        experts_per_rank,
        num_blocks,
    )
    return x_out, x_sf_out, ids_out, weights_out


def moe_a2a_push_dispatch_quant(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    peers: torch.Tensor,
    counter: torch.Tensor,
    world_size: int,
    rank: int,
    rows_per_src: int,
    m_cap: int,
    experts_per_rank: int,
    num_blocks: int = 64,
    early: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``moe_a2a_push_dispatch`` of ``fp4_quantize(x, global_scale)`` (linear scales) with the quantization done in
    the dispatch: ``x`` [n, H] bf16, ``global_scale`` [1] f32. Bit-identical to quantizing first. ``early`` quantizes
    each CTA's first row before the PDL wait; the caller guarantees ``x`` and ``global_scale`` were complete before
    the preceding kernel passed its own PDL wait (it must not trigger dependents before that wait)."""
    rows = world_size * rows_per_src
    hidden = x.shape[1]
    x_out = x.new_empty((rows, hidden // 2), dtype=torch.uint8)
    x_sf_out = x.new_empty((rows, hidden // 16), dtype=torch.uint8)
    ids_out = ids.new_empty((rows, TOP_K))
    weights_out = weights.new_empty((rows, TOP_K))
    _jit_module(world_size, x.shape[1]).dispatch_quant(
        x,
        global_scale,
        ids,
        weights,
        x_out,
        x_sf_out,
        ids_out,
        weights_out,
        peers,
        counter,
        rank,
        rows_per_src,
        m_cap,
        experts_per_rank,
        num_blocks,
        early,
    )
    return x_out, x_sf_out, ids_out, weights_out


def max_route_tiles(num_entries: int, num_local_experts: int, tile_size: int) -> int:
    """FlashInfer CuTe DSL ``get_max_num_tiles``: the tiles any routing of ``num_entries`` (row, k) entries over
    ``num_local_experts`` experts can need at ``tile_size``."""
    if num_entries <= num_local_experts:
        return num_entries
    return (num_entries + (tile_size - 1) * num_local_experts) // tile_size


def _route_outputs(
    rows: int, experts_per_rank: int, tile_size: int, device: torch.device
) -> tuple[torch.Tensor, ...]:
    """Uninitialized moe_sort outputs for ``rows`` receive rows, sized as moe_sort sizes them."""
    if tile_size <= 0 or tile_size & (tile_size - 1):
        raise ValueError(f"routing tile must be a power of two, got {tile_size}")
    tiles = max_route_tiles(rows * TOP_K, experts_per_rank, tile_size)
    int32 = dict(dtype=torch.int32, device=device)
    return (
        torch.empty((tiles,), **int32),
        torch.empty((tiles,), **int32),
        torch.empty((rows, TOP_K), **int32),
        torch.empty((tiles * tile_size,), **int32),
        torch.empty((1,), **int32),
        torch.empty((1,), **int32),
    )


def moe_a2a_push_dispatch_route(
    x: torch.Tensor,
    x_sf: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    tile_size: int,
    peers: torch.Tensor,
    counter: torch.Tensor,
    world_size: int,
    rank: int,
    rows_per_src: int,
    m_cap: int,
    experts_per_rank: int,
    num_blocks: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple]:
    """``moe_a2a_push_dispatch`` whose extra CTA also returns FlashInfer CuTe DSL ``moe_sort``'s six outputs
    for the receive rows at ``tile_size`` over this rank's ``experts_per_rank`` experts from
    ``rank * experts_per_rank``: (tile_idx_to_expert_idx, tile_idx_to_mn_limit, expanded_idx_to_permuted_idx,
    permuted_idx_to_expanded_idx, total_num_padded_tokens, num_non_exiting_tiles), sized as moe_sort sizes them.
    Rows within an expert may be ordered differently from moe_sort's. The receive keeps the inbox headers, so the
    paired combine must get this rank's dispatch inbox address as ``rearm_inbox``."""
    rows = world_size * rows_per_src
    x_out = x.new_empty((rows, x.shape[1]))
    x_sf_out = x_sf.new_empty((rows, x_sf.shape[1]))
    ids_out = ids.new_empty((rows, TOP_K))
    weights_out = weights.new_empty((rows, TOP_K))
    sort = _route_outputs(rows, experts_per_rank, tile_size, x.device)
    _jit_module(world_size, x.shape[1] * 2).dispatch_route(
        x,
        x_sf,
        ids,
        weights,
        x_out,
        x_sf_out,
        ids_out,
        weights_out,
        *sort,
        peers,
        counter,
        rank,
        rows_per_src,
        m_cap,
        experts_per_rank,
        num_blocks,
        tile_size.bit_length() - 1,
    )
    return x_out, x_sf_out, ids_out, weights_out, sort


def moe_a2a_push_dispatch_quant_route(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    tile_size: int,
    peers: torch.Tensor,
    counter: torch.Tensor,
    world_size: int,
    rank: int,
    rows_per_src: int,
    m_cap: int,
    experts_per_rank: int,
    num_blocks: int = 64,
    early: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple]:
    """``moe_a2a_push_dispatch_quant`` with the routing outputs of ``moe_a2a_push_dispatch_route``."""
    rows = world_size * rows_per_src
    hidden = x.shape[1]
    x_out = x.new_empty((rows, hidden // 2), dtype=torch.uint8)
    x_sf_out = x.new_empty((rows, hidden // 16), dtype=torch.uint8)
    ids_out = ids.new_empty((rows, TOP_K))
    weights_out = weights.new_empty((rows, TOP_K))
    sort = _route_outputs(rows, experts_per_rank, tile_size, x.device)
    _jit_module(world_size, x.shape[1]).dispatch_quant_route(
        x,
        global_scale,
        ids,
        weights,
        x_out,
        x_sf_out,
        ids_out,
        weights_out,
        *sort,
        peers,
        counter,
        rank,
        rows_per_src,
        m_cap,
        experts_per_rank,
        num_blocks,
        early,
        tile_size.bit_length() - 1,
    )
    return x_out, x_sf_out, ids_out, weights_out, sort


def moe_a2a_push_combine(
    moe_out: torch.Tensor,
    ids_recv: torch.Tensor,
    ids: torch.Tensor,
    *,
    peers: torch.Tensor,
    counter: torch.Tensor,
    world_size: int,
    rank: int,
    rows_per_src: int,
    m_cap: int,
    experts_per_rank: int,
    num_blocks: int = 64,
    rearm_inbox: int = 0,
) -> torch.Tensor:
    """Return [n, H] BF16: for each of this rank's tokens, the fp32 sum (in rank order) of the expert
    output rows (``moe_out`` [world * rows_per_src, H], already weighted and summed per rank) of the ranks
    its ``ids`` [n, 8] name. ``ids_recv`` is the paired dispatch's ids output. After a routed dispatch,
    ``rearm_inbox`` is this rank's dispatch inbox address, whose kept headers the kernel zeroes; else 0."""
    out = moe_out.new_empty((ids.shape[0], moe_out.shape[1]))
    _jit_module(world_size, moe_out.shape[1]).combine(
        moe_out,
        ids_recv,
        ids,
        out,
        peers,
        counter,
        rank,
        rows_per_src,
        m_cap,
        experts_per_rank,
        num_blocks,
        rearm_inbox,
    )
    return out


def moe_a2a_push_finalize_combine(
    expert_rows: torch.Tensor,
    row_map: torch.Tensor,
    scales: torch.Tensor,
    ids_recv: torch.Tensor,
    ids: torch.Tensor,
    *,
    expanded: bool,
    peers: torch.Tensor,
    counter: torch.Tensor,
    world_size: int,
    rank: int,
    rows_per_src: int,
    m_cap: int,
    experts_per_rank: int,
    num_blocks: Optional[int] = None,
    addend: Optional[torch.Tensor] = None,
    routing_ready: bool = False,
    rearm_inbox: int = 0,
) -> torch.Tensor:
    """``moe_a2a_push_combine`` of the [world * rows_per_src, H] expert output that FlashInfer's CuTe DSL
    ``moe_unpermute`` would write from ``expert_rows`` (GEMM2's BF16 rows: permuted, or indexed by expanded
    index ``row * 8 + k`` when ``expanded``), ``row_map`` [world * rows_per_src, 8] i32 (expanded -> permuted
    row, -1 for an expert not here) and ``scales`` [world * rows_per_src, 8] f32, bit for bit; only the rows
    routed here are finalized. With ``addend`` [n, H] bf16 (e.g. the shared experts' output), returns
    ``addend.add_(combine)`` from the same kernel, bit for bit. Pass ``routing_ready`` only when ``row_map``,
    ``scales`` and ``ids_recv`` are complete before the kernel launched just before this one signals its
    dependents (as after the CuTe DSL MoE's GEMM2, which signals after its own wait): the routing is then read
    before the PDL wait. It must not directly follow the push dispatch, which signals before it receives.
    ``rearm_inbox`` as in ``moe_a2a_push_combine``."""
    out = (
        addend
        if addend is not None
        else expert_rows.new_empty((ids.shape[0], expert_rows.shape[1]))
    )
    if num_blocks is None:
        # One CTA per SM: the finalize is spread over every receive row chunk, and the grid stays co-resident.
        num_blocks = _num_sms(expert_rows.device)
    _jit_module(world_size, expert_rows.shape[1]).finalize_combine(
        expert_rows,
        row_map,
        scales,
        ids_recv,
        ids,
        out,
        peers,
        counter,
        rank,
        rows_per_src,
        m_cap,
        experts_per_rank,
        num_blocks,
        expanded,
        addend is not None,
        routing_ready,
        rearm_inbox,
    )
    return out
