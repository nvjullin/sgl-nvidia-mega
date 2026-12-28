# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The token-parallel MoE of a MiniMax-M3.1 decode layer on TP4: eight (or, with the
expert-grouped routed path, sixteen) rows, the FP32
router, the MXFP8 shared expert, the NVFP4 routed experts (top-4 of 128) and the TP4
all-reduce in one cooperative launch per rank (``kernel/src/moe_token_parallel.cu``).

The ranks exchange partial sums through a 16 MiB arena per rank, zeroed once; every
call advances the arena's generation, so no per-call clearing is needed. Calls sharing
an arena (every layer's) run in stream order."""

from __future__ import annotations

import ctypes
from functools import cache
from pathlib import Path

import torch

from sgl_nvidia_mega.minimax_m31.sm107 import host, nvcc

KERNEL_ROOT = Path(__file__).resolve().parent / "kernel"

T, H, I, E, K = 8, 6144, 768, 128, 4
R = T * K
GRID, THREADS, SMEM_BYTES = 144, 384, 232448
ARENA_BYTES = 16 << 20
UPGATE_K, SHARED_CTAS = 512, 16
ROWS = (8, 16)


class Layout:
    """The launch geometry and arena offsets of the build for ``rows`` rows
    (kernel/include/sm100/common/layout.hpp)."""

    def __init__(self, rows: int):
        if rows not in ROWS:
            raise ValueError(f"rows must be one of {ROWS}")
        t = self.rows = rows
        self.grid = 208 if t == 16 else 144
        self.shared_gu_pages_per_slot = 2 if t == 16 else 3
        self.shared_input = 12 << 20
        self.shared_input_scale = self.shared_input + t * H
        self.routed_input = self.shared_input_scale + t * (H // 32)
        self.routed_input_scale = self.routed_input + t * (H // 2)
        self.shared_mid = self.routed_input_scale + t * (H // 16)
        self.shared_mid_scale = self.shared_mid + t * I
        self.routed_mid = self.shared_mid_scale + t * (I // 32)
        self.routed_mid_scale = self.routed_mid + t * K * (I // 2)


# The eight-row build's (kept for callers of the module constants)
_EIGHT = Layout(8)
SHARED_INPUT = _EIGHT.shared_input
SHARED_INPUT_SCALE = _EIGHT.shared_input_scale
ROUTED_INPUT = _EIGHT.routed_input
ROUTED_INPUT_SCALE = _EIGHT.routed_input_scale
SHARED_MID = _EIGHT.shared_mid
SHARED_MID_SCALE = _EIGHT.shared_mid_scale
ROUTED_MID = _EIGHT.routed_mid
ROUTED_MID_SCALE = _EIGHT.routed_mid_scale
SHARED_GU_PAGES_PER_SLOT = _EIGHT.shared_gu_pages_per_slot

# The kernel's exact-IEEE contract (no fast math, no flush to zero), and the half and
# bfloat16 operator macros it was validated with.
OPTIONS = (
    "-O3",
    "-std=c++20",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
    "-D__CUDA_NO_HALF_OPERATORS__",
    "-D__CUDA_NO_HALF_CONVERSIONS__",
    "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-D__CUDA_NO_HALF2_OPERATORS__",
    "--expt-relaxed-constexpr",
)
# The kernel source, then the launch and arena constants the host checks against its own
SOURCE = """#include "src/moe_token_parallel.cu"
#include <cstddef>
namespace mega_moe::token_parallel {
extern "C" __device__ long long minimax_m31_moe_constants[] = {
    kGrid, kThreads, kSmemBytes, (long long)kArenaBytes, (long long)kSharedInput,
    (long long)kSharedInputScale, (long long)kRoutedInput, (long long)kRoutedInputScale,
    (long long)kSharedMid, (long long)kSharedMidScale, (long long)kRoutedMid,
    (long long)kRoutedMidScale, kUpgateK, kSharedGuPagesPerSlot, kShared,
    (long long)sizeof(Args), (long long)offsetof(KernelArgs, maps), (long long)sizeof(KernelArgs)};
}
"""
SYMBOL = "_ZN8mega_moe14token_parallel10moe_kernelENS0_10KernelArgsE"

# (name, dtype, shape) of a layer's tensors, in the order of Args' pointers; then its output
# (the eight-row build's: ``tensor_shapes`` gives another build's)
TENSORS = (
    ("hidden", torch.bfloat16, (T, H)),
    ("residual", torch.bfloat16, (T, H)),
    ("router_weight", torch.float32, (E, H)),
    ("router_correction_bias", torch.float32, (E,)),
    ("shared_fc1_weight", torch.float8_e4m3fn, (2 * I, H)),
    ("shared_fc1_weight_sf", torch.uint8, (2 * I, H // 32)),
    ("shared_fc2_weight", torch.float8_e4m3fn, (H, I)),
    ("shared_fc2_weight_sf", torch.uint8, (H, I // 32)),
    ("routed_fc1_weight", torch.uint8, (E, 2 * I, H // 2)),
    ("routed_fc1_weight_sf", torch.float8_e4m3fn, (E, 2 * I, H // 16)),
    ("routed_fc2_weight", torch.uint8, (E, H, I // 2)),
    ("routed_fc2_weight_sf", torch.float8_e4m3fn, (E, H, I // 16)),
    ("routed_fc1_alpha", torch.float32, (E,)),
    # FC2's dequant scale with the routing multiplier folded in
    ("routed_fc2_alpha", torch.float32, (E,)),
)
OUTPUT = ("output", torch.bfloat16, (T, H))
# the tensors with a row per token
ROW_TENSORS = frozenset({"hidden", "residual", "output"})


def tensor_shapes(rows: int) -> dict[str, tuple[int, ...]]:
    """Each of TENSORS' and OUTPUT's shapes for the build of ``rows`` rows."""
    return {
        name: (rows, *shape[1:]) if name in ROW_TENSORS else shape
        for name, _, shape in (*TENSORS, OUTPUT)
    }


class Args(ctypes.Structure):
    """``mega_moe::Args`` (kernel/include/sm100/common/params.hpp)."""

    _fields_ = [
        (name, ctypes.c_void_p)
        for name in (
            "post_attention_norm",
            "attention_residual",
            "router_weight",
            "router_bias",
            "shared_fc1",
            "shared_fc1_sf",
            "shared_fc2",
            "shared_fc2_sf",
            "routed_fc1",
            "routed_fc1_sf",
            "routed_fc2",
            "routed_fc2_sf",
            "fc1_alpha",
            "fc2_alpha",
            "shared_input",
            "shared_input_sf",
            "routed_input",
            "routed_input_sf",
            "shared_mid",
            "shared_mid_sf",
            "routed_mid",
            "routed_mid_sf",
            "out",
        )
    ] + [("ready", ctypes.c_void_p * host.TP), ("rank", ctypes.c_int32)]


# Maps.map[MapId] then Maps.routed_fc2_full (kernel/include/sm100/common/layout.hpp)
(
    ROUTED_FC1_VALUE,
    ROUTED_FC1_SCALE,
    SHARED_FC1_VALUE,
    SHARED_FC2_VALUE,
    SHARED_INPUT_VALUE,
    SHARED_MID_VALUE,
    ROUTED_FC2_FULL,
) = range(7)
MAPS_OFFSET = (ctypes.sizeof(Args) + 63) // 64 * 64
KERNEL_ARGS_BYTES = MAPS_OFFSET + 128 * 7


def constants(layout: Layout) -> tuple:
    """minimax_m31_moe_constants in SOURCE, as the host uses them."""
    return (
        layout.grid,
        THREADS,
        SMEM_BYTES,
        ARENA_BYTES,
        layout.shared_input,
        layout.shared_input_scale,
        layout.routed_input,
        layout.routed_input_scale,
        layout.shared_mid,
        layout.shared_mid_scale,
        layout.routed_mid,
        layout.routed_mid_scale,
        UPGATE_K,
        layout.shared_gu_pages_per_slot,
        SHARED_CTAS,
        ctypes.sizeof(Args),
        MAPS_OFFSET,
        KERNEL_ARGS_BYTES,
    )


CONSTANTS = constants(_EIGHT)


@cache
def load_module(
    device_index: int,
    wait_timeout_ns: int,
    grouped: bool = False,
    rows: int = 8,
) -> host.Module:
    """Compile (or read from the cache) and load the kernel for this device; a poll on
    another rank's records traps after ``wait_timeout_ns`` (0: never). ``grouped``: the
    expert-grouped routed path (bitwise identical results); ``rows``: 8, or 16 (grouped
    only)."""
    if rows == 16 and not grouped:
        raise ValueError("sixteen rows need the expert-grouped routed path")
    layout = Layout(rows)
    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        torch.zeros(1, device=device)  # make the primary context current
        options = (*OPTIONS, f"-DMEGA_MOE_WAIT_TIMEOUT_NS={int(wait_timeout_ns)}ull")
        if grouped:
            options = (*options, "-DMEGA_MOE_GROUPED=1")
        if rows != 8:
            options = (*options, f"-DMEGA_MOE_T={rows}")
        cubin = nvcc.compile_cubin(
            "minimax_m31_moe", SOURCE, (KERNEL_ROOT,), nvcc.device_arch(device), options
        )
        module = host.Module(cubin, SYMBOL)
        expected = constants(layout)
        found = module.array("minimax_m31_moe_constants", len(expected))
        if found != expected or module.parameter_size(0) != KERNEL_ARGS_BYTES:
            raise RuntimeError(
                f"the kernel's launch and arena constants {found} are not the host's "
                f"{expected}"
            )
        module.set_shared_memory(SMEM_BYTES)
        if module.resident_ctas(device, THREADS, SMEM_BYTES) < layout.grid:
            raise RuntimeError(f"the device cannot co-schedule {layout.grid} MoE CTAs")
        return module


def encode_maps(args: Args, layout: Layout = _EIGHT) -> list:
    """The layer's tensor maps in Maps order (``encode_maps`` in the kernel source)."""
    t, pages = layout.rows, layout.shared_gu_pages_per_slot
    maps = [None] * 7
    maps[ROUTED_FC1_VALUE] = host.encode(
        "UINT8",
        args.routed_fc1,
        (128, 8, H // 256, I // 8, 2 * E),
        (H // 2, 128, 8 * (H // 2), I * (H // 2)),
        (128, 8, UPGATE_K // 256, 8, 2),
        "128B",
        "L2_256B",
    )
    maps[ROUTED_FC1_SCALE] = host.encode(
        "UINT8",
        args.routed_fc1_sf,
        (32, I, 2 * E, H // 512),
        (H // 16, I * (H // 16), 32),
        (32, 64, 2, UPGATE_K // 512),
        "32B",
        "NONE",
    )
    maps[ROUTED_FC2_FULL] = host.encode(
        "UINT8",
        args.routed_fc2,
        (128, E * H, 3),
        (I // 2, 128),
        (128, 128, 3),
        "128B",
        "NONE",
    )
    maps[SHARED_FC1_VALUE] = host.encode(
        "UINT8",
        args.shared_fc1,
        (128, 48, 2, SHARED_CTAS, H // 128),
        (H, H * I, 48 * H, 128),
        (128, 64, 2, 1, pages),
        "128B",
        "L2_256B",
    )
    maps[SHARED_INPUT_VALUE] = host.encode(
        "UINT8",
        args.shared_input,
        (128, t, H // 128),
        (H, 128),
        (128, t, pages),
        "128B",
        "L2_256B",
    )
    maps[SHARED_FC2_VALUE] = host.encode(
        "UINT8",
        args.shared_fc2,
        (128, H, 6),
        (I, 128),
        (128, 128, 6),
        "128B",
        "L2_256B",
    )
    maps[SHARED_MID_VALUE] = host.encode(
        "UINT8", args.shared_mid, (128, t, 6), (I, 128), (128, t, 6), "128B", "L2_256B"
    )
    return maps


def create_arena(group, device: torch.device) -> host.Arena:
    """The MoE's arena, shared by every layer; collective."""
    return host.Arena(group, device, ARENA_BYTES)


class TokenParallelMoe:
    """One MoE layer bound to its weights, its input rows (the attention's normalized
    output and its residual) and its output, fixed at construction."""

    def __init__(
        self,
        arena: host.Arena,
        *,
        wait_timeout_ns: int = 0,
        grouped: bool = False,
        rows: int = 8,
        **tensors: torch.Tensor,
    ):
        """``wait_timeout_ns``: a poll on another rank traps this long after its first slow
        poll (0: never). ``grouped``: build the expert-grouped routed path; ``rows``: 8,
        or 16 (grouped only). An arena serves calls of one row count only (its
        completion counter counts T x 4 arrivals per call)."""
        device = arena.device
        layout = self.layout = Layout(rows)
        shapes = tensor_shapes(rows)
        for name, dtype, _ in (*TENSORS, OUTPUT):
            host.check_tensor(tensors[name], name, dtype, shapes[name], device)
        output = tensors["output"]
        for name, _, _ in TENSORS:
            if host.overlaps(output, tensors[name]):
                raise ValueError(f"output must be disjoint from {name}")
        if host.overlaps(tensors["hidden"], tensors["residual"]):
            raise ValueError("hidden and residual must be disjoint")
        self.module = load_module(device.index, wait_timeout_ns, grouped, rows)
        self.tensors = tensors  # the maps and pointers hold their addresses
        self.arena = arena
        args = Args()
        pointers = [tensors[name].data_ptr() for name, _, _ in TENSORS]
        for (field, _), pointer in zip(Args._fields_, pointers):
            setattr(args, field, pointer)
        base = arena.base
        args.shared_input = base + layout.shared_input
        args.shared_input_sf = base + layout.shared_input_scale
        args.routed_input = base + layout.routed_input
        args.routed_input_sf = base + layout.routed_input_scale
        args.shared_mid = base + layout.shared_mid
        args.shared_mid_sf = base + layout.shared_mid_scale
        args.routed_mid = base + layout.routed_mid
        args.routed_mid_sf = base + layout.routed_mid_scale
        args.out = output.data_ptr()
        for rank, peer in enumerate(arena.peers):
            args.ready[rank] = peer
        args.rank = arena.rank
        blob = (ctypes.c_uint8 * KERNEL_ARGS_BYTES)()
        ctypes.memmove(blob, ctypes.addressof(args), ctypes.sizeof(args))
        for index, tensor_map in enumerate(encode_maps(args, layout)):
            host.place_map(blob, MAPS_OFFSET + 128 * index, tensor_map)
        self.blob = blob

    def run(self) -> torch.Tensor:
        """Enqueue the layer on the current stream; graph-capturable."""
        host.launch(
            self.module.function,
            (self.layout.grid, 1, 1),
            (THREADS, 1, 1),
            SMEM_BYTES,
            [self.blob],
            torch.cuda.current_stream(self.arena.device).cuda_stream,
            cooperative=True,
        )
        return self.tensors["output"]
