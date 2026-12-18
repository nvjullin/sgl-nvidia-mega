# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# The split-K tactic and shared-memory helpers, the tensor conversions and the kernel's DMA, MMA
# and direct-epilogue warps are adapted from flashinfer-ai/flashinfer v0.7.4 (commit
# 77039051b0be), flashinfer/gemm/kernels/dense_bf16_gemm_sm100_splitk.py (Apache-2.0).
"""Absorbed-q W_UK bmm on tcgen05, fused with the MLA q / k RoPE + FP8 pack and the KV-cache row write.

The same contract as ``uk_qpack`` (Triton) on SM100-family GPUs:

* ``q_out[t, h, :N] = fp8(bf16(q_nope[t, h] @ w_kc[h]))``: FP32 accumulation in K order, the
  bf16 rounding of the bf16 bmm, then the bf16 -> fp8 cast at scale 1;
* ``q_out[t, h, N:] = fp8(rope(q_pe[t, h]))``;
* KV row ``loc[t]`` = ``[fp8(k_nope[t]) | fp8(rope(k_pe[t]))]``; rows at ``skip_loc`` are not written.

RoPE is the interleaved form over a ``[max_pos, R]`` fp32 ``[cos | sin]`` cache, as
``fma(a, c, -(b * s))`` / ``fma(b, c, a * s)``.

A swap-AB batched GEMM (kernel-M = N, kernel-N = tokens, kernel-L = heads) whose weight tiles load
before the programmatic-dependent-launch wait; warp 3 of every CTA does the q_pe RoPE and the KV
rows. Coverage: 16-ish heads, K a multiple of 64 (192 for GLM-5.3), N 512, R 64, 1-128 tokens.

Numerics: bitwise identical to the three-kernel path it replaces (the bf16 ``torch.bmm`` W_UK
absorb, ``mla_quantize_and_rope_for_fp8`` at scale 1, then ``set_mla_kv_buffer``'s row scatter):
the MMAs accumulate in K order and the RoPE's FMAs are spelled out in PTX. Measured on GB300 at
16 and 32 heads, K 192, N 512, R 64, 6-128 tokens.

``compile_uk_qpack_tcgen05`` compiles the kernel for a tactic and its arguments' layouts (at
build; it also allocates the unit q scale); ``uk_qpack_tcgen05`` launches a compiled kernel and
raises when there is none, so a step never compiles.
"""

from __future__ import annotations

import dataclasses

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Uint8, Uint16, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

# ---- split-K helpers (FlashInfer's low-M split-K GEMM) ----
#: Per-CTA SMEM capacity reported by CuTeDSL on SM100/SM103.
_SMEM_CAPACITY_BYTES = utils.get_smem_capacity_in_bytes("sm_100")

#: K extent of one CTA tile.
_CTA_K = 128

#: Kernel-M tiles; 64 increases CTA count for low-M decode shapes.
_SUPPORTED_MMA_M = (64, 128)

#: Kernel-N carries the token count.
_SUPPORTED_MMA_N = (8, 16, 32, 48, 64)

#: Physical cluster-K sizes; split 1 compiles out the DSMEM path.
_SUPPORTED_SPLIT_K = (1, 2, 3, 4, 5, 6, 7, 8)

#: Largest public M this low-M policy serves.
_MAX_M = 64

#: Bytes per FP32 partial exchanged through DSMEM.
_FP32_BYTES = 4

#: DSMEM mailbox base alignment, in bytes.
_MAILBOX_ALIGN_BYTES = 128

#: Size and alignment of one mbarrier, in bytes.
_MBARRIER_BYTES = 8

#: Size and alignment of the TMEM base pointer slot.
_TMEM_POINTER_BYTES = 4

#: Bytes per BF16/FP16 element.
_AB_ELEMENT_BYTES = 2

#: Alignment of the A/B shared-memory buffers.
_AB_BUFFER_ALIGN_BYTES = 1024

#: A/B pipeline stage bounds. One stage is useful only for a single K tile.
_MIN_AB_STAGES = 1
_DEFAULT_MIN_AB_STAGES = 2
_MAX_AB_STAGES = 18


@dataclasses.dataclass(frozen=True)
class SplitKTactic:
    """One specialization; mma_m carries public N and mma_n carries public M.
    cta_k is the K extent of one pipeline stage (64 serves K=192)."""

    mma_m: int
    mma_n: int
    split_k: int
    ab_stages: int
    cta_k: int = 128


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _smem_bytes(
    tactic: SplitKTactic,
    ab_stages: int,
) -> int:
    """Mirror the device allocator's shared-memory layout."""
    cursor = (
        _align_up(
            tactic.mma_m * tactic.cta_k * _AB_ELEMENT_BYTES * ab_stages,
            _AB_BUFFER_ALIGN_BYTES,
        )
        + tactic.mma_n * tactic.cta_k * _AB_ELEMENT_BYTES * ab_stages
    )

    cursor = _align_up(cursor, _MBARRIER_BYTES)
    cursor += 2 * ab_stages * _MBARRIER_BYTES
    cursor += 3 * _MBARRIER_BYTES
    cursor = _align_up(cursor, _TMEM_POINTER_BYTES)
    cursor += _TMEM_POINTER_BYTES

    if tactic.split_k == 1:
        return cursor

    return (
        _align_up(
            _align_up(cursor, _MAILBOX_ALIGN_BYTES)
            + (tactic.split_k - 1) * tactic.mma_m * tactic.mma_n * _FP32_BYTES,
            _MBARRIER_BYTES,
        )
        + _MBARRIER_BYTES
    )


def _max_ab_stages_for(
    tactic: SplitKTactic,
    smem_capacity: int,
) -> int:
    return next(
        (
            stages
            for stages in range(_MAX_AB_STAGES, -1, -1)
            if _smem_bytes(tactic, stages) <= smem_capacity
        ),
        0,
    )


def validate_tactic(
    tactic: SplitKTactic,
    m: int,
    n: int,
    k: int,
    *,
    smem_capacity: int = _SMEM_CAPACITY_BYTES,
) -> None:
    """Reject a tactic that cannot serve ``(m, n, k)``."""
    if tactic.mma_m not in _SUPPORTED_MMA_M:
        raise ValueError(f"unsupported mma_m={tactic.mma_m}")
    if tactic.mma_n not in _SUPPORTED_MMA_N:
        raise ValueError(f"unsupported mma_n={tactic.mma_n}")
    if tactic.split_k not in _SUPPORTED_SPLIT_K:
        raise ValueError(f"unsupported split_k={tactic.split_k}")
    if not _MIN_AB_STAGES <= tactic.ab_stages <= _MAX_AB_STAGES:
        raise ValueError(
            f"ab_stages must be in [{_MIN_AB_STAGES}, {_MAX_AB_STAGES}], "
            f"got {tactic.ab_stages}"
        )
    if not 1 <= m <= _MAX_M:
        raise ValueError(f"this low-M policy requires 1 <= M <= {_MAX_M}, got {m}")
    if n <= 0:
        raise ValueError(f"N must be positive, got {n}")
    if tactic.cta_k not in (64, 128):
        raise ValueError(f"unsupported cta_k={tactic.cta_k}")
    if k <= 0 or k % tactic.cta_k or (k // tactic.cta_k) < tactic.split_k:
        raise ValueError(
            f"K={k} with CTA_K={tactic.cta_k} gives fewer K tiles than "
            f"split_k={tactic.split_k}"
        )
    smem_bytes = _smem_bytes(tactic, tactic.ab_stages)
    if smem_bytes > smem_capacity:
        raise ValueError(
            f"tactic {tactic} needs {smem_bytes} B of shared memory but only "
            f"{smem_capacity} B are available; max ab_stages is "
            f"{_max_ab_stages_for(tactic, smem_capacity)}"
        )


@dsl_user_op
def _tcgen05_fence(*, before: bool, loc=None, ip=None) -> None:
    """``tcgen05.fence::{before,after}_thread_sync`` around an mbarrier hand-off of
    tcgen05 work (PTX ISA canonical tcgen05 synchronization patterns)."""
    llvm.inline_asm(
        None,
        [],
        f"tcgen05.fence::{'before' if before else 'after'}_thread_sync;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _from_dlpack_dynamic(tensor, leading_dim: int, assumed_align: int = 32):
    return from_dlpack(
        tensor.detach(), assumed_align=assumed_align
    ).mark_layout_dynamic(leading_dim=leading_dim)


def _detect_leading_dim(tensor: torch.Tensor) -> int:
    # Ignore synthetic batch stride, including 1x1.
    for dim, stride in enumerate(tensor.stride()[1:], start=1):
        if stride == 1:
            return dim
    raise ValueError("tensor has no stride-1 dimension")


# ---- kernel ----

_ROPE_DIM = 64
_NOPE_DIM = 512
#: Token-tile width of the one-tile path: one 128-token tile covers every row (17-128 tokens).
WIDE_MMA_N = 128


# The stock RoPE `a * c - b * s` / `a * c + b * s` compiles to fma(a, c, -(b * s)) / fma(a, c, b * s)
# (the first product fused). Spell that out in PTX so the result does not depend on this kernel's
# own contraction choices.
@dsl_user_op
def _fma_rn(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                a.ir_value(loc=loc, ip=ip),
                b.ir_value(loc=loc, ip=ip),
                c.ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
        )
    )


@dsl_user_op
def _mul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
        )
    )


@dsl_user_op
def _neg(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [a.ir_value(loc=loc, ip=ip)],
            "neg.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
        )
    )


def _asm_void(args, text, cons):
    llvm.inline_asm(
        None,
        args,
        text,
        cons,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _bar_sync(bar_id: int, count: int, *, loc=None, ip=None):
    _asm_void([], f"bar.sync {bar_id}, {count};", "")


@dsl_user_op
def _copy_pack(saddr, gaddr, *, loc=None, ip=None):
    # one 16-byte pack, shared -> global
    _asm_void(
        [saddr.ir_value(loc=loc, ip=ip), gaddr.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 a, b, c, d; ld.shared.v4.b32 {a, b, c, d}, [$0];"
        " st.global.v4.b32 [$1], {a, b, c, d}; }",
        "r,l",
    )


@dsl_user_op
def _fp32x2_to_fp8x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint16:
    """Two fp32 -> e4m3 (round to nearest even, saturate to finite); ``lo`` in the low byte."""
    return Uint16(
        llvm.inline_asm(
            T.i16(),
            [hi.ir_value(loc=loc, ip=ip), lo.ir_value(loc=loc, ip=ip)],
            "cvt.rn.satfinite.e4m3x2.f32 $0, $1, $2;",
            "=h,f,f",
            has_side_effects=False,
            is_align_stack=False,
        )
    )


class UkQpackKernel:
    """Swap-AB batched GEMM: kernel-M = L (W_UK_T columns, 512), kernel-N = tokens, kernel-L =
    heads; A = W_UK_T^T [L, P] (weights, loaded before the PDL wait), B = q_nope [M, P]."""

    def __init__(
        self,
        *,
        tactic: SplitKTactic,
        num_heads: int,
    ) -> None:
        assert tactic.split_k == 1
        self.acc_dtype = cutlass.Float32
        self.cta_m = tactic.mma_m
        self.cta_n = tactic.mma_n
        self.cta_k = tactic.cta_k
        self.num_ab_stage = tactic.ab_stages
        self.threads_per_cta = 256
        self.epilog_threads = 128
        self.num_tmem_cols = max(32, 1 << (tactic.mma_n - 1).bit_length())
        # Epilogue store. "direct" (<= 64-token tiles): the TMEM-load fragment straight to global (byte
        # stores). "staged" (the 128-token tile): FP8 tile -> shared [token][64 features], then 16-byte
        # packs per token row (4 per token).
        self.epi_mode = "staged" if tactic.mma_n > 64 else "direct"
        self.staging_bytes = (
            tactic.mma_m * tactic.mma_n if self.epi_mode == "staged" else 0
        )
        self.smem_bytes = _smem_bytes(tactic, tactic.ab_stages) + (
            self.staging_bytes + 256 if self.staging_bytes else 0
        )
        self.mma_tiler_mn = (tactic.mma_m, tactic.mma_n)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        self.num_heads = num_heads
        # The A (weight) DMA warp launches the dependents once its loads are issued.
        # q_pe RoPE + FP8 work placement. "w3" (<= 64-token tiles): warp 3 of every CTA. "split" (the
        # 128-token tile): the B DMA warp (warp 1) also serves q_pe right after issuing its loads, so
        # 2 warps per CTA share it (two virtual warps per CTA); 65-128 tokens on 128 CTAs would
        # otherwise leave one warp per token serving all 16 heads.
        self.qpe_mode = "split" if tactic.mma_n > 64 else "w3"
        # warps per token >= 2 (tokens <= 64 on >= 128 GEMM CTAs, or <= 128 tokens with "split"):
        # <= heads / 2 heads per warp.
        self.max_heads_per_warp = (num_heads + 1) // 2

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        positions: cute.Tensor,
        q_pe: cute.Tensor,
        rope: cute.Tensor,
        q_scale: cute.Tensor,
        mqa: cute.Tensor,
        k_nope: cute.Tensor,
        k_pe: cute.Tensor,
        loc: cute.Tensor,
        kv_rows: cute.Tensor,
        skip_loc: Int32,
        stream: _cuda.CUstream,
    ):
        self.kernel(
            a,
            b,
            c,
            positions,
            q_pe,
            rope,
            q_scale,
            mqa,
            k_nope,
            k_pe,
            loc,
            kv_rows,
            skip_loc,
        ).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n),
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            smem=cute.Int64(self.smem_bytes + 1024),
            stream=stream,
            use_pdl=True,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        positions: cute.Tensor,
        q_pe: cute.Tensor,
        rope: cute.Tensor,
        q_scale: cute.Tensor,
        mqa: cute.Tensor,
        k_nope: cute.Tensor,
        k_pe: cute.Tensor,
        loc: cute.Tensor,
        kv_rows: cute.Tensor,
        skip_loc: Int32,
    ):
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
            utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        grid_dim = cute.arch.grid_dim()
        bidx = block_idx[0]
        n_idx = block_idx[1]
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=1024,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=1024,
        )
        acc_layout = cute_ext.make_tmem_layout_acc(
            tiled_mma, self.mma_tiler_mn, acc_stage=1
        )
        c_tiler_mn = (self.cta_m, self.cta_n)
        bar_full = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=8
        ).iterator
        bar_empty = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=8
        ).iterator
        bar_mma_epilog = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
        ).iterator
        bar_tmem_alloc = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
        ).iterator
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4
        ).iterator
        if const_expr(self.epi_mode == "staged"):
            # the 128-token tile: FP8 output tile [token][feature] for the 16-byte pack stores
            staging = cute_ext.allocate(
                Uint8,
                cute.AddressSpace.smem,
                cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
                alignment=128,
            )

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k
        cta_linear = bidx + grid_dim[0] * (n_idx + grid_dim[1] * l_idx)
        num_ctas = grid_dim[0] * grid_dim[1] * grid_dim[2]

        if warp_idx == 0:
            self.dma_warp(
                bar_full,
                bar_empty,
                cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)),
                sA,
                cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                k_tile_count,
                True,
            )
        elif warp_idx == 1:
            if const_expr(self.qpe_mode == "split"):
                self.dma_b_qpe_warp(
                    bar_full,
                    bar_empty,
                    cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                    sB,
                    cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                    k_tile_count,
                    positions,
                    q_pe,
                    rope,
                    q_scale,
                    mqa,
                    2 * cta_linear + 1,
                    2 * num_ctas,
                )
            else:
                self.dma_warp(
                    bar_full,
                    bar_empty,
                    cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                    sB,
                    cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                    k_tile_count,
                    False,
                )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full,
                bar_empty,
                bar_mma_epilog,
                bar_tmem_alloc,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
            )
        elif warp_idx == 3:
            if const_expr(self.qpe_mode == "split"):
                self.qpe_warp(
                    positions, q_pe, rope, q_scale, mqa, 2 * cta_linear, 2 * num_ctas
                )
            elif const_expr(self.qpe_mode == "w3"):
                self.qpe_warp(positions, q_pe, rope, q_scale, mqa, cta_linear, num_ctas)
            self.kv_warp(
                positions,
                k_nope,
                k_pe,
                rope,
                loc,
                kv_rows,
                skip_loc,
                cta_linear,
                num_ctas,
            )
        elif warp_idx >= 4:
            if const_expr(self.epi_mode == "staged"):
                self.epilog_warp_staged(
                    bar_mma_epilog,
                    bar_tmem_alloc,
                    tmem_base_ptr,
                    acc_layout,
                    cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                    cute.arch.thread_idx()[0] - 128,
                    utils.LayoutEnum.from_tensor(mC),
                    q_scale,
                    staging,
                    mqa,
                    bidx,
                    n_idx,
                    l_idx,
                )
            else:
                self.epilog_warp(
                    bar_mma_epilog,
                    bar_tmem_alloc,
                    tmem_base_ptr,
                    acc_layout,
                    cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                    cute.arch.thread_idx()[0] - 128,
                    utils.LayoutEnum.from_tensor(mC),
                    q_scale,
                )

    @cute.experimental.jit
    def dma_warp(
        self,
        bar_full,
        bar_empty,
        g_tile: cute.Tensor,
        s_tile: cute.Tensor,
        cta_v_map: cute.Layout,
        k_tile_count: cutlass.Int32,
        is_a: cutlass.Constexpr,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(not is_a):
            cute.arch.griddepcontrol_wait()
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(
                        s_tile.element_type,
                        cute.slice_(s_tile.layout, (None, None, None, 0)),
                    ),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_tile],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        if cutlass.const_expr(is_a):
            cute.arch.griddepcontrol_launch_dependents()
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def dma_b_qpe_warp(
        self,
        bar_full,
        bar_empty,
        g_tile: cute.Tensor,
        s_tile: cute.Tensor,
        cta_v_map: cute.Layout,
        k_tile_count: cutlass.Int32,
        positions: cute.Tensor,
        q_pe: cute.Tensor,
        rope: cute.Tensor,
        q_scale: cute.Tensor,
        mqa: cute.Tensor,
        vwarp: Int32,
        num_vwarps: Int32,
    ):
        """The "split" placement: the B (q_nope) DMA warp issues its loads (after the PDL wait, as dma_warp), then
        serves its share of the q_pe work (virtual warp 2 * cta + 1 of 2 * CTAs) before its tail waits."""
        stages = self.num_ab_stage
        cute.arch.griddepcontrol_wait()
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(
                        s_tile.element_type,
                        cute.slice_(s_tile.layout, (None, None, None, 0)),
                    ),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_tile],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        self.qpe_warp(positions, q_pe, rope, q_scale, mqa, vwarp, num_vwarps)
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self,
        bar_full,
        bar_empty,
        bar_mma_epilog,
        bar_tmem_alloc,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        mma_inst_tile_k: cutlass.Constexpr,
        k_tile_count: cutlass.Int32,
    ):
        num_tmem_cols = self.num_tmem_cols
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            cute.arch.mbarrier_wait(bar_full + stage, full_phase)
            _tcgen05_fence(before=False)
            for k_block in range(mma_inst_tile_k):
                if k_block == 0:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                else:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, True)
                cute_ext.dot(
                    mma_atom,
                    cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                    cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                    accumulator,
                )
            with cute.arch.elect_one():
                tcgen05.commit(bar_empty + stage, None, self.cta_group)
            if stage == self.num_ab_stage - 1:
                full_phase = full_phase ^ 1
        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        _tcgen05_fence(before=False)
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        d_layout: cutlass.Constexpr,
        q_scale: cute.Tensor,
    ):
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _tcgen05_fence(before=False)
        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr), acc_layout
        )[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.cta_n)
        # Same TMEM load pattern as the split-K GEMM's BF16 epilogue.
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                BFloat16,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(
            self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32
        )
        rD = cute_ext.allocate(
            Float8E4M3FN, cute.AddressSpace.rmem, rmem_layout, alignment=32
        )
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
        inv_scale = 1.0 / q_scale[0]
        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        _tcgen05_fence(before=False)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        # stock: bf16 = round(acc) (the bmm output), then the quantize: e4m3(f32(bf16) * (1 / q_scale))
        rD.store((rAcc.load().to(BFloat16).to(Float32) * inv_scale).to(Float8E4M3FN))
        cute_ext.partition_and_copy(
            thr_t2r, cute.recast_tensor(rD, Uint8), gD_epi[None, None, 0, 0]
        )

    @cute.experimental.jit
    def epilog_warp_staged(
        self,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        d_layout: cutlass.Constexpr,
        q_scale: cute.Tensor,
        staging: cute.Tensor,
        mqa: cute.Tensor,
        bidx: Int32,
        n_idx: Int32,
        l_idx: Int32,
    ):
        """The 128-token tile: as epilog_warp (same values), but the FP8 tile goes to shared memory first and leaves as
        16-byte packs, one 64-byte row (4 packs) per token: mqa[t, h, 64 * bidx : 64 * bidx + 64]."""
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _tcgen05_fence(before=False)
        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr), acc_layout
        )[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                BFloat16,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(
            self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32
        )
        rD = cute_ext.allocate(
            Float8E4M3FN, cute.AddressSpace.rmem, rmem_layout, alignment=32
        )
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
        inv_scale = 1.0 / q_scale[0]
        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        _tcgen05_fence(before=False)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        rD.store((rAcc.load().to(BFloat16).to(Float32) * inv_scale).to(Float8E4M3FN))
        cute_ext.partition_and_copy(thr_t2r, cute.recast_tensor(rD, Uint8), staging)
        _bar_sync(1, 128)
        num_tokens = mqa.shape[0]
        tok0 = n_idx * self.cta_n
        row_packs = self.cta_m // 16
        tok_stride = self.num_heads * (_NOPE_DIM + _ROPE_DIM)
        sbase = staging.iterator.toint()
        gbase = (
            mqa.iterator.toint()
            + cutlass.Int64(l_idx) * cutlass.Int64(_NOPE_DIM + _ROPE_DIM)
            + cutlass.Int64(bidx) * cutlass.Int64(self.cta_m)
        )
        for it in cutlass.range_constexpr((self.cta_n * row_packs + 127) // 128):
            pack = it * 128 + epi_tid
            tok = pack // row_packs
            c = pack - tok * row_packs
            if tok0 + tok < num_tokens:
                _copy_pack(
                    sbase + tok * self.cta_m + c * 16,
                    gbase
                    + cutlass.Int64(tok0 + tok) * cutlass.Int64(tok_stride)
                    + cutlass.Int64(c * 16),
                )

    @cute.jit
    def qpe_warp(
        self,
        positions: cute.Tensor,
        q_pe: cute.Tensor,
        q_pe_rope_cache: cute.Tensor,
        q_scale: cute.Tensor,
        mqa_output: cute.Tensor,
        cta_linear: Int32,
        num_ctas: Int32,
    ):
        """The query's MLA RoPE + FP8 part (nope_dim 512), the stock arithmetic; scalar loads/stores (the strided
        views' alignment is not known at compile time). Token-major: warp w serves token w // wpt and
        heads (w % wpt) + k * wpt, so the position and cos/sin loads happen once per warp."""
        lane_id = cute.arch.lane_idx()
        cute.arch.griddepcontrol_wait()
        num_tokens = positions.shape[0]
        wpt = (
            num_ctas // num_tokens
        )  # >= 2 at <= 64 tokens; the 128-token tile: >= 1 at <= 128 tokens
        inv_scale = 1.0 / q_scale[0]
        for token_id in cutlass.range(
            cta_linear // wpt, num_tokens, num_ctas // wpt, unroll=1
        ):
            pos = positions[token_id]
            h0 = cta_linear % wpt
            # issue every q_pe load of this warp first (independent), then the rope cache loads
            q0s = cute.make_rmem_tensor(self.max_heads_per_warp, Float32)
            q1s = cute.make_rmem_tensor(self.max_heads_per_warp, Float32)
            for k in cutlass.range_constexpr(self.max_heads_per_warp):
                head_id = h0 + k * wpt
                if head_id < self.num_heads:
                    q0s[k] = q_pe[token_id, head_id, 2 * lane_id].to(Float32)
                    q1s[k] = q_pe[token_id, head_id, 2 * lane_id + 1].to(Float32)
            rCos = q_pe_rope_cache[pos, 0 + lane_id].to(Float32)
            rSin = q_pe_rope_cache[pos, 32 + lane_id].to(Float32)
            for k in cutlass.range_constexpr(self.max_heads_per_warp):
                head_id = h0 + k * wpt
                if head_id < self.num_heads:
                    q0 = q0s[k]
                    q1 = q1s[k]
                    r0 = _mul_rn(_fma_rn(q0, rCos, _neg(_mul_rn(q1, rSin))), inv_scale)
                    r1 = _mul_rn(_fma_rn(q1, rCos, _mul_rn(q0, rSin)), inv_scale)
                    pair = _fp32x2_to_fp8x2(r0, r1)  # low byte = r0
                    mqa_output[token_id, head_id, 512 + 2 * lane_id] = Uint8(
                        pair & Uint16(0xFF)
                    )
                    mqa_output[token_id, head_id, 513 + 2 * lane_id] = Uint8(
                        pair >> Uint16(8)
                    )

    @cute.jit
    def kv_warp(
        self,
        positions: cute.Tensor,
        k_nope: cute.Tensor,
        k_pe: cute.Tensor,
        rope: cute.Tensor,
        loc: cute.Tensor,
        kv_rows: cute.Tensor,
        skip_loc: Int32,
        cta_linear: Int32,
        num_ctas: Int32,
    ):
        """The KV row of each token at slot loc[t] (none at skip_loc): fp8(k_nope) and fp8(rope(k_pe)) at
        scale 1, the q_pe arithmetic; one warp per token, 16 nope values and one rope pair per lane."""
        lane_id = cute.arch.lane_idx()
        cute.arch.griddepcontrol_wait()
        num_tokens = positions.shape[0]
        for token_id in cutlass.range(cta_linear, num_tokens, num_ctas, unroll=1):
            slot = loc[token_id]
            if slot != skip_loc:
                for i in cutlass.range_constexpr(8):
                    col = 16 * lane_id + 2 * i
                    pair = _fp32x2_to_fp8x2(
                        k_nope[token_id, col].to(Float32),
                        k_nope[token_id, col + 1].to(Float32),
                    )
                    kv_rows[slot, col] = Uint8(pair & Uint16(0xFF))
                    kv_rows[slot, col + 1] = Uint8(pair >> Uint16(8))
                pos = positions[token_id]
                rCos = rope[pos, lane_id].to(Float32)
                rSin = rope[pos, 32 + lane_id].to(Float32)
                k0 = k_pe[token_id, 2 * lane_id].to(Float32)
                k1 = k_pe[token_id, 2 * lane_id + 1].to(Float32)
                r0 = _fma_rn(k0, rCos, _neg(_mul_rn(k1, rSin)))
                r1 = _fma_rn(k1, rCos, _mul_rn(k0, rSin))
                pair = _fp32x2_to_fp8x2(r0, r1)
                kv_rows[slot, _NOPE_DIM + 2 * lane_id] = Uint8(pair & Uint16(0xFF))
                kv_rows[slot, _NOPE_DIM + 1 + 2 * lane_id] = Uint8(pair >> Uint16(8))


@cute.experimental.jit
def _uk_call(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    positions: cute.Tensor,
    q_pe: cute.Tensor,
    rope: cute.Tensor,
    q_scale: cute.Tensor,
    mqa: cute.Tensor,
    k_nope: cute.Tensor,
    k_pe: cute.Tensor,
    loc: cute.Tensor,
    kv_rows: cute.Tensor,
    skip_loc: Int32,
    stream: _cuda.CUstream,
):
    sel = lambda t, m: cute.make_tensor(t.iterator, cute.select(t.layout, mode=m))  # noqa: E731
    gemm_op(
        sel(a, [1, 2, 0]),
        sel(b, [2, 1, 0]),
        sel(c, [1, 2, 0]),
        positions,
        q_pe,
        rope,
        q_scale,
        mqa,
        k_nope,
        k_pe,
        loc,
        kv_rows,
        skip_loc,
        stream,
    )


def _dyn(t: torch.Tensor, align: int = 16):
    return _from_dlpack_dynamic(t, _detect_leading_dim_any(t), assumed_align=align)


def _detect_leading_dim_any(t: torch.Tensor) -> int:
    for dim in range(t.dim() - 1, -1, -1):
        if t.stride(dim) == 1:
            return dim
    raise ValueError("tensor has no stride-1 dimension")


# (device index, compile key) -> the kernel compile_uk_qpack_tcgen05 compiled
_COMPILED: dict = {}
# device index -> the q scale the kernel reads (fp32 [1] = 1.0), allocated by the compile
_UNIT_SCALE: dict = {}


# Measured on GB300 at 16 heads, K 192, N 512 (CUDA graph, per call): one 128-token tile at
# mma_m 64, 3 stages: 3.31 / 3.36 / 3.40 us at 28 / 56 / 84 tokens vs the Triton kernel's
# 3.47 / 3.92 / 4.62; at <= 16 tokens the Triton kernel is faster (2.71 vs 3.33 us at 14).
def default_tactic(num_tokens: int) -> SplitKTactic:
    if num_tokens <= 16:
        mma_n = 8 if num_tokens <= 8 else 16
        return SplitKTactic(mma_m=64, mma_n=mma_n, split_k=1, ab_stages=3, cta_k=64)
    return SplitKTactic(mma_m=64, mma_n=WIDE_MMA_N, split_k=1, ab_stages=3, cta_k=64)


def qpe_covers(
    tactic: SplitKTactic, num_tokens: int, num_heads: int, n_dim: int
) -> bool:
    """Whether the kernel's q RoPE writes every head of ``num_tokens`` tokens: it runs on one
    warp of each of its (N / mma_m) x token tiles x heads CTAs (two at the 128-token tile),
    warp ``w`` serving token ``w // wpt`` at heads ``w % wpt + k * wpt`` for
    ``k < UkQpackKernel.max_heads_per_warp``, with ``wpt`` the warps per token."""
    ctas = (n_dim // tactic.mma_m) * -(-num_tokens // tactic.mma_n) * num_heads
    wpt = ctas * (2 if tactic.mma_n > 64 else 1) // num_tokens
    return wpt >= 1 and wpt * ((num_heads + 1) // 2) >= num_heads


def _aligned(t: torch.Tensor, align: int) -> torch.Tensor:
    # the compiled kernel assumes this alignment of the tensor's first element
    if t.data_ptr() % align:
        raise ValueError(
            f"uk_qpack_tcgen05: a {tuple(t.shape)} {t.dtype} operand is not {align}-byte aligned"
        )
    return t


def _prepare(
    *,
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_out: torch.Tensor,
    kv_rows: torch.Tensor,
    loc: torch.Tensor,
    q_scale: torch.Tensor,
    tactic: SplitKTactic | None,
):
    """(tactic, compile key, CuTe arguments) of a launch of at least one row."""
    num_tokens, num_heads, k_dim = q_nope.shape
    n_dim = w_kc.shape[-1]
    if (
        n_dim != _NOPE_DIM
        or q_pe.shape[-1] != _ROPE_DIM
        or q_out.shape[-1] != _NOPE_DIM + _ROPE_DIM
    ):
        raise ValueError("uk_qpack_tcgen05 serves N 512, R 64")
    if num_tokens > WIDE_MMA_N:
        raise ValueError(
            f"uk_qpack_tcgen05 serves at most {WIDE_MMA_N} tokens, got {num_tokens}"
        )
    # the warps serve positions.shape[0] tokens and read loc at the same indices
    if positions.shape != (num_tokens,) or loc.dim() != 1 or loc.shape[0] < num_tokens:
        raise ValueError(
            f"uk_qpack_tcgen05: positions must be [{num_tokens}] and loc [>= {num_tokens}]"
        )
    tactic = tactic or default_tactic(num_tokens)
    if tactic.mma_n == WIDE_MMA_N:
        if not q_out.is_contiguous():
            raise ValueError(
                "uk_qpack_tcgen05: the 128-token tile needs a contiguous q_out"
            )
        validate_tactic(dataclasses.replace(tactic, mma_n=64), 64, n_dim, k_dim)
    else:
        validate_tactic(tactic, num_tokens, n_dim, k_dim)
    if not qpe_covers(tactic, num_tokens, num_heads, n_dim):
        raise ValueError(
            f"uk_qpack_tcgen05: {tactic} leaves heads of {num_tokens} tokens x {num_heads} "
            "heads without the q RoPE (qpe_covers)"
        )
    q_out_u8 = q_out.view(torch.uint8)
    out = q_out_u8[:, :, :n_dim].transpose(0, 1)  # [H, T, N], N contiguous
    q_nope_t = q_nope.transpose(0, 1)  # [H, T, K], K contiguous
    tensors = (
        w_kc.transpose(-2, -1),
        q_nope_t.transpose(-2, -1),
        out.transpose(-2, -1),
    )
    leading = tuple(_detect_leading_dim(t) for t in tensors)
    aux = (
        positions,
        q_pe,
        cos_sin_cache,
        q_scale,
        q_out_u8,
        k_nope,
        k_pe,
        loc,
        kv_rows.view(torch.uint8),
    )
    args = tuple(
        _from_dlpack_dynamic(_aligned(t, 32), ld) for t, ld in zip(tensors, leading)
    ) + tuple(
        _dyn(_aligned(t, align), align)
        for t in aux
        for align in (
            4
            if t.dtype in (torch.float32, torch.int64, torch.int32) and t.dim() <= 2
            else 16,
        )
    )
    key = (
        tactic,
        leading,
        num_heads,
        tuple(str(t.dtype) for t in aux),
        tuple(_detect_leading_dim_any(t) for t in aux),
        tuple(t.dim() for t in aux),
    )
    return tactic, key, args


def compile_uk_qpack_tcgen05(
    *,
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_out: torch.Tensor,
    kv_rows: torch.Tensor,
    loc: torch.Tensor,
    tactic: SplitKTactic | None = None,
) -> None:
    """Compile the kernel for ``tactic`` (``default_tactic`` of the row count) and these
    arguments' dtypes, ranks and leading dimensions (``uk_qpack_tcgen05``'s arguments; their
    sizes and strides stay dynamic), once per key, and allocate the device's unit q scale.
    Raises inside CUDA-graph capture."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("uk_qpack_tcgen05: compiling inside CUDA-graph capture")
    if q_nope.shape[0] == 0:
        return
    dev = q_nope.get_device()
    if dev not in _UNIT_SCALE:
        _UNIT_SCALE[dev] = torch.ones(1, dtype=torch.float32, device=f"cuda:{dev}")
    tactic, key, args = _prepare(
        q_nope=q_nope,
        w_kc=w_kc,
        q_pe=q_pe,
        k_nope=k_nope,
        k_pe=k_pe,
        cos_sin_cache=cos_sin_cache,
        positions=positions,
        q_out=q_out,
        kv_rows=kv_rows,
        loc=loc,
        q_scale=_UNIT_SCALE[dev],
        tactic=tactic,
    )
    if (dev, key) in _COMPILED:
        return
    from sgl_nvidia_mega.glm5_3.runtime.compile import compile_cached

    gemm = UkQpackKernel(tactic=tactic, num_heads=q_nope.shape[1])
    tactic_, leading, num_heads, aux_dtypes, aux_leading, aux_dims = key
    # Through SGLang's persistent CuTe cache, keyed by the kernel class and the whole
    # compile key (sizes and strides stay dynamic); the device only keys this table.
    constexprs = {
        "entry": _uk_call.__name__,
        "tactic": dataclasses.astuple(tactic_),
        "leading": leading,
        "num_heads": num_heads,
        "aux_dtypes": aux_dtypes,
        "aux_leading": aux_leading,
        "aux_dims": aux_dims,
    }
    with torch.cuda.device(dev):
        _COMPILED[(dev, key)] = compile_cached(
            gemm,
            constexprs,
            lambda: cute_ext.compile(
                _uk_call,
                gemm,
                *args,
                Int32(0),
                _cuda.CUstream(torch.cuda.current_stream().cuda_stream),
            ),
        )


def uk_qpack_tcgen05(
    *,
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_out: torch.Tensor,
    kv_rows: torch.Tensor,
    loc: torch.Tensor,
    skip_loc: int = 0,
    tactic: SplitKTactic | None = None,
) -> None:
    """``uk_qpack``'s contract (see the module docstring) on tcgen05: q_nope [T, H, K] bf16 (K unit stride),
    w_kc [H, K, N] bf16, q_pe [T, H, R] bf16, k_nope [T, N] / k_pe [T, R] bf16, cos_sin_cache [max_pos, R]
    fp32, positions [T], loc [>= T], q_out [T, H, N + R] and kv_rows [slots, >= N + R] float8_e4m3fn.

    Launches the kernel ``compile_uk_qpack_tcgen05`` compiled for these arguments and raises
    RuntimeError, before any launch, when there is none."""
    if q_nope.shape[0] == 0:
        return
    dev = q_nope.get_device()
    q_scale = _UNIT_SCALE.get(dev)
    compiled = None
    if q_scale is not None:
        _, key, args = _prepare(
            q_nope=q_nope,
            w_kc=w_kc,
            q_pe=q_pe,
            k_nope=k_nope,
            k_pe=k_pe,
            cos_sin_cache=cos_sin_cache,
            positions=positions,
            q_out=q_out,
            kv_rows=kv_rows,
            loc=loc,
            q_scale=q_scale,
            tactic=tactic,
        )
        compiled = _COMPILED.get((dev, key))
    if compiled is None:
        raise RuntimeError(
            f"uk_qpack_tcgen05: not compiled for {q_nope.shape[0]} rows of {q_nope.shape[1]} "
            "heads with these layouts (compile_uk_qpack_tcgen05 at build)"
        )
    with torch.cuda.device(dev):
        compiled(
            *args,
            Int32(skip_loc),
            _cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
        )


__all__ = [
    "SplitKTactic",
    "WIDE_MMA_N",
    "compile_uk_qpack_tcgen05",
    "default_tactic",
    "qpe_covers",
    "uk_qpack_tcgen05",
    "validate_tactic",
]
