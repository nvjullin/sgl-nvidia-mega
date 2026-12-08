# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Portions Copyright (c) 2026 by FlashInfer team; Copyright 2026 SGLang Team (Apache-2.0)
# Derived from Xin Li's GLM-5.3 o_proj reduce-scatter push kernel.
# Adapted from SGLang (Apache-2.0, SGLang Team): python/sglang/kernels/ops/gemm/cutedsl_bf16_gemm.py
# (TgvGemmCuteExtKernel.__call__, .kernel, .dma_b_warp, .epilog_warp; _bmm_no_bias).
"""TGV BF16 GEMM whose epilogue pushes each output row into its owner rank's
attention-TP reduce-scatter slot.

``x @ weight.T`` for the attention-TP group's rows ``x`` [M, K] (this rank's partial
sums; ``weight`` [N, K]): row r goes to owner rank ``r // shard_rows``, into slot
(phase, this rank) of the owner's push workspace, at
``owner_bases[owner] + phase * phase_stride + (r % shard_rows) * N * 2``. The phase is
bit 0 of the high 32-bit half of the int64 epoch word at ``epoch_ptr``, read after the
PDL wait. The attention-TP fused reduce-scatter + residual add + RMSNorm then only
receives: it sums the owner's shard over the ranks' slots. Each 16 B vector is stored
with ``st.relaxed.sys`` and every 32-bit word equal to 0 (the protocol's empty marker)
rewritten to 0x00008000, which reduces to the same value. The kernel never commits the
phase and never clears a slot (the receive does). It replaces "GEMM, then fused
reduce-scatter + add + RMSNorm" for the GLM-5.3 attention-TP decode o_proj.

The GEMM is SGLang's TGV kernel (``TgvGemmCuteExtKernel``), subclassed: the same tiles,
CTAs, pipeline, PDL wait and trigger points, FP32 accumulation and BF16 rounding.
Changes:

- the B-DMA warp reads the phase after its PDL wait and hands it to the epilogue
  through shared memory and named barrier 2;
- the epilogue stages the BF16 tile in shared memory and stores it pack by pack to the
  owner ranks; there is no local output store.

Numerics: bitwise identical to the stock path it replaces, SGLang's BF16 GEMM on TGV
at ``_pick_tactic``'s tactic followed by the reduce-scatter. It serves only rows where
SGLang's dispatch runs TGV (``stock_runs_tgv``), so the receive sums the values the
stock GEMM would have produced.

``build`` compiles the kernel for the row counts it serves (``serves``);
``gemm_reduce_scatter_push`` launches a built one and raises for rows that were not
built. Coverage: SM100-family GPUs, BF16, N % 8 == 0, M a multiple of the attention-TP
size, the TGV tactics whose BF16 staging tile fits in shared memory beside the stages.
"""

from __future__ import annotations

from typing import Iterable, Optional

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch as _torch
from cutlass.cute import experimental as cute_ext
from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.cutlass_dsl import dsl_user_op
from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import (
    _TGV_CUTE_EXT_CTA_K,
    TgvGemmCuteExtKernel,
    _make_compile_repr_tensors,
    _pick_tactic,
    _resolve_tactic,
    _tcgen05_fence,
    _to_cute_swap,
)

from sgl_nvidia_mega.glm5_3.sm103.attn_tp.qa_push import (
    _asm,
    _bar_arrive,
    _bar_sync,
    _ld_phase,
)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/ops/gemm/cutedsl_bf16_gemm.py": (
        "TgvGemmCuteExtKernel",
        "_TGV_CUTE_EXT_CTA_K",
        "_tcgen05_fence",
        "_tcgen05_fence(before)",
        "_make_compile_repr_tensors",
        "_to_cute_swap",
        "_resolve_tactic",
        "_pick_tactic",
        "__init__(acc_dtype)",
        "__init__(cta_m)",
        "__init__(cta_n)",
        "__init__(cta_k)",
        "__init__(num_ab_stage)",
        "__init__(use_2cta)",
        "__init__(use_pdl)",
        "__init__(has_bias)",
        "__init__(out_dtype)",
        "acc_dtype",
        "cta_m",
        "cta_n",
        "cta_k",
        "num_ab_stage",
        "use_2cta",
        "use_pdl",
        "pdl_launch",
        "cluster_shape",
        "threads_per_cta",
        "mma_tiler_mn",
        "cta_group",
        "tma_op",
        "dma_a_warp",
        "mma_warp",
    ),
    "srt/layers/quantization/unquant.py": (
        "_BF16_LOW_M_AUTOTUNE_MAX_M",
        "_enable_bf16_splitk_gemm",
        "_mm_bf16",
        "_use_cutedsl_bf16_gemm",
        "_use_hopper_bf16_gemv",
        "_use_hopper_bf16_tiny_gemv",
        "use_bf16_splitk_gemm",
    ),
}

# The SGLang function bodies this module copies or reproduces, by the digest of their
# code (test/unit/test_contract.py pins them)
SGLANG_MIRRORS = {
    # The TGV GEMM the push reproduces bit for bit: the launch, kernel body, B-DMA and
    # epilogue warps it copies, the A-DMA and MMA warps it inherits, and the stock call
    # chain (no bias, PDL on, _pick_tactic's tactic, the compile-time stand-ins).
    "kernels/ops/gemm/cutedsl_bf16_gemm.py:TgvGemmCuteExtKernel.__init__": (
        "019e3af106e918ca"
    ),
    "kernels/ops/gemm/cutedsl_bf16_gemm.py:TgvGemmCuteExtKernel.__call__": (
        "860fd69d16e7e988"
    ),
    "kernels/ops/gemm/cutedsl_bf16_gemm.py:TgvGemmCuteExtKernel.kernel": (
        "7f34ee81e7324ef5"
    ),
    "kernels/ops/gemm/cutedsl_bf16_gemm.py:TgvGemmCuteExtKernel.dma_a_warp": (
        "1b81ca489a92b341"
    ),
    "kernels/ops/gemm/cutedsl_bf16_gemm.py:TgvGemmCuteExtKernel.dma_b_warp": (
        "152d86177dc07a05"
    ),
    "kernels/ops/gemm/cutedsl_bf16_gemm.py:TgvGemmCuteExtKernel.mma_warp": (
        "01400beb854f2b4c"
    ),
    "kernels/ops/gemm/cutedsl_bf16_gemm.py:TgvGemmCuteExtKernel.epilog_warp": (
        "ada202e7b4836ffc"
    ),
    "kernels/ops/gemm/cutedsl_bf16_gemm.py:_bmm_no_bias": "715d82f994cd20fc",
    "kernels/ops/gemm/cutedsl_bf16_gemm.py:_get_compiled_cute_ext_kernel": (
        "d90d331601bb81b2"
    ),
    "kernels/ops/gemm/cutedsl_bf16_gemm.py:_run_tgv": "8ed66371ac35430d",
    "kernels/ops/gemm/cutedsl_bf16_gemm.py:_tgv_bf16_gemm_run": "1eda27eed13bad76",
    "kernels/ops/gemm/cutedsl_bf16_gemm.py:cutedsl_bf16_gemm": "2f9b73c90c735899",
    # The dispatch stock_runs_tgv reproduces: on CUDA with the cutedsl backend, apply
    # runs _bf16_gemm_dispatch_impl, whose branches stock_runs_tgv follows in order
    # (the first one, the low-M autotuner, takes bias-free calls up to
    # _BF16_LOW_M_AUTOTUNE_MAX_M rows under capture).
    "srt/layers/quantization/unquant.py:UnquantizedLinearMethod.apply": (
        "84e3646775f24579"
    ),
    "srt/layers/quantization/unquant.py:_bf16_gemm_dispatch_impl": "7f678770cd557687",
    "srt/layers/quantization/unquant.py:_bf16_low_m_autotune": "a9ac9d38b2056c34",
}

_EPILOG_THREADS = 128
# Named barrier 2: the B-DMA warp's phase hand-off to the epilogue; 3: the epilogue's
# staging tile.
_PHASE_BAR_COUNT = 32 + _EPILOG_THREADS
# Shared memory beside the A / B stages and the staging tile: mbarriers, the TMEM and
# phase slots, and the 1024 B alignment of each stage buffer. An upper bound.
_SMEM_SLACK_BYTES = 3072


@dsl_user_op
def _push_pack(saddr, gaddr, *, loc=None, ip=None):
    # One 16 B pack from shared memory to an owner rank's slot; a 32-bit word of 0 (the
    # empty marker) is sent as 0x00008000, which reduces to the same value.
    _asm(
        None,
        [saddr.ir_value(loc=loc, ip=ip), gaddr.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 a, b, c, d; .reg .pred p;"
        " ld.shared.v4.b32 {a, b, c, d}, [$0];"
        " setp.eq.b32 p, a, 0; selp.b32 a, 0x00008000, a, p;"
        " setp.eq.b32 p, b, 0; selp.b32 b, 0x00008000, b, p;"
        " setp.eq.b32 p, c, 0; selp.b32 c, 0x00008000, c, p;"
        " setp.eq.b32 p, d, 0; selp.b32 d, 0x00008000, d, p;"
        " st.relaxed.sys.global.v4.b32 [$1], {a, b, c, d}; }",
        "r,l",
    )


class _ReduceScatterPushTgvKernel(TgvGemmCuteExtKernel):
    def __init__(
        self,
        *,
        cta_m: int,
        cta_n: int,
        num_ab_stage: int,
        use_2cta: bool,
        use_pdl: bool,
    ) -> None:
        super().__init__(
            acc_dtype=cutlass.Float32,
            cta_m=cta_m,
            cta_n=cta_n,
            cta_k=_TGV_CUTE_EXT_CTA_K,
            num_ab_stage=num_ab_stage,
            use_2cta=use_2cta,
            use_pdl=use_pdl,
            has_bias=False,
            out_dtype=cutlass.BFloat16,
        )

    def __repr__(self) -> str:
        return (
            f"ReduceScatterPushTgvKernel_cta{self.cta_m}x{self.cta_n}x{self.cta_k}"
            f"_2cta{int(self.use_2cta)}_pdl{int(self.use_pdl)}"
        )

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        owner_bases: cute.Tensor,
        epoch_addr: cutlass.Int64,
        phase_stride: cutlass.Int64,
        shard_rows: cutlass.Int32,
        stream: _cuda.CUstream,
    ):
        grid = cute.round_up(
            (
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n),
                c.layout.shape[2],
            ),
            self.cluster_shape,
        )
        self.kernel(a, b, c, owner_bases, epoch_addr, phase_stride, shard_rows).launch(
            grid=grid,
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(cutlass_utils.get_smem_capacity_in_bytes("sm_100")),
            stream=stream,
            use_pdl=self.pdl_launch,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        owner_bases: cute.Tensor,
        epoch_addr: cutlass.Int64,
        phase_stride: cutlass.Int64,
        shard_rows: cutlass.Int32,
    ):
        # TgvGemmCuteExtKernel.kernel without the bias, plus the [push] parts.
        DMA_Stage = self.num_ab_stage
        a_major = cutlass_utils.LayoutEnum.from_tensor(mA).mma_major_mode()
        b_major = cutlass_utils.LayoutEnum.from_tensor(mB).mma_major_mode()
        ab_dtype = mA.element_type
        c_dtype = mC.element_type
        d_layout = cutlass_utils.LayoutEnum.from_tensor(mC)
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            a_major,
            b_major,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )
        num_mma_ctas = cute.size(tiled_mma.thr_id.shape)
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = self.cta_k // mma_inst_shape_k
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        a_tiler_mk = (self.cta_m, self.cta_k)
        b_tiler_nk = (self.cta_n // num_mma_ctas, self.cta_k)
        c_tiler_mn = (self.cta_m, self.cta_n)
        bidx, bidy, bidz = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()

        leader_rank = cutlass.Int32(0)
        if cutlass.const_expr(self.use_2cta):
            cta_rank_in_cluster = cute.arch.make_warp_uniform(
                cute.arch.block_idx_in_cluster()
            )
            is_leader = cta_rank_in_cluster == 0
        else:
            cta_rank_in_cluster = leader_rank
            is_leader = cutlass.Boolean(True)

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, DMA_Stage),
            alignment=1024,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, DMA_Stage),
            alignment=1024,
        )
        acc_layout = cute_ext.make_tmem_layout_acc(
            tiled_mma, self.mma_tiler_mn, acc_stage=1
        )

        def _bars(n):
            return cute_ext.allocate(
                cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(n), alignment=8
            ).iterator

        bar_full = _bars(DMA_Stage)
        bar_empty = _bars(DMA_Stage)
        bar_tma_epilog = _bars(1)
        bar_mma_epilog = _bars(1)
        bar_tmem_alloc = _bars(1)
        bar_tmem_dealloc = None
        if cutlass.const_expr(self.use_2cta):
            bar_tmem_dealloc = _bars(1)
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4
        ).iterator
        # [push] the phase slot and the BF16 staging tile [token][feature].
        phase_slot = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(4), alignment=16
        )
        staging = cute_ext.allocate(
            c_dtype,
            cute.AddressSpace.smem,
            cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
            alignment=128,
        )

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(DMA_Stage):
                    cute.arch.mbarrier_init(bar_full + i, 2 * num_mma_ctas)
                for i in range(DMA_Stage):
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 32 + _EPILOG_THREADS)
                if cutlass.const_expr(self.use_2cta):
                    cute.arch.mbarrier_init(bar_tmem_dealloc, 32)
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.use_2cta):
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()

        k_tile_count = cute.ceil_div(cute.size(mA, mode=[1]), self.cta_k)
        a_cta_v_map = cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A")
        b_cta_v_map = cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B")
        gA_tile = cute.local_tile(mA, a_tiler_mk, (bidx, None, bidz))
        if cutlass.const_expr(self.use_2cta):
            gB_n_idx = bidy * num_mma_ctas + cta_rank_in_cluster
        else:
            gB_n_idx = bidy
        gB_tile = cute.local_tile(mB, b_tiler_nk, (gB_n_idx, None, bidz))
        gD_tile = cute.local_tile(mC, c_tiler_mn, (bidx, bidy, bidz))

        if cutlass.const_expr(self.use_2cta):
            cute.arch.cluster_wait()

        if warp_idx == 0:
            self.dma_a_warp(
                bar_full, bar_empty, leader_rank, gA_tile, sA, a_cta_v_map, k_tile_count
            )
        elif warp_idx == 1:
            self._push_dma_b_warp(
                bar_full,
                bar_empty,
                leader_rank,
                gB_tile,
                sB,
                b_cta_v_map,
                k_tile_count,
                epoch_addr,
                phase_slot,
            )
        elif warp_idx == 2:
            self.mma_warp(
                is_leader,
                bar_full,
                bar_empty,
                bar_mma_epilog,
                bar_tmem_alloc,
                bar_tmem_dealloc,
                cta_rank_in_cluster,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                mma_inst_tile_k,
                k_tile_count,
            )
        elif warp_idx >= 4:
            self._push_epilog_warp(
                bar_mma_epilog,
                bar_tmem_alloc,
                tmem_base_ptr,
                acc_layout,
                gD_tile,
                tidx - _EPILOG_THREADS,
                c_dtype,
                d_layout,
                staging,
                phase_slot,
                owner_bases,
                phase_stride,
                shard_rows,
                cute.size(mC, mode=[1]),
                cute.size(mC, mode=[0]) // 8,
                bidx,
                bidy,
            )

        if cutlass.const_expr(self.use_2cta):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

    @cute.experimental.jit
    def _push_dma_b_warp(
        self,
        bar_full,
        bar_empty,
        leader_rank: cutlass.Int32,
        gB_tile: cute.Tensor,
        sB: cute.Tensor,
        b_cta_v_map: cute.Layout,
        k_tile_count: cutlass.Int32,
        epoch_addr: cutlass.Int64,
        phase_slot,
    ):
        # TgvGemmCuteExtKernel.dma_b_warp without the bias signal, plus the [push] phase
        # read.
        DMA_Stage = self.num_ab_stage
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        # [push] the phase after the PDL wait: the consumer commits it only after this
        # grid completes.
        phase = _ld_phase(epoch_addr)
        if cute.arch.lane_idx() == 0:
            phase_slot[0] = phase
        _bar_arrive(2, _PHASE_BAR_COUNT)
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % DMA_Stage
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(
                        sB.element_type, cute.slice_(sB.layout, (None, None, None, 0))
                    ),
                    peer_cta_rank_in_cluster=leader_rank if self.use_2cta else None,
                )
            cute_ext.tma_load(
                gB_tile[None, None, k_tile],
                sB[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=b_cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if stage == (DMA_Stage - 1):
                empty_phase = empty_phase ^ 1
        for k_tile in cutlass.range(DMA_Stage, unroll=1):
            stage = (k_tile + k_tile_count) % DMA_Stage
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == (DMA_Stage - 1):
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def _push_epilog_warp(
        self,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        staging: cute.Tensor,
        phase_slot,
        owner_bases: cute.Tensor,
        phase_stride: cutlass.Int64,
        shard_rows: cutlass.Int32,
        m_rows: cutlass.Int32,
        row_packs: cutlass.Int32,
        bidx: cutlass.Int32,
        bidy: cutlass.Int32,
    ):
        # TgvGemmCuteExtKernel.epilog_warp without the bias, up to the BF16 cast; then
        # the [push] parts.
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        acc_view = cute.make_tensor(tmem_ptr, acc_layout)[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.cta_n)
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            (self.cta_m, self.cta_n, self.cta_k),
            d_layout,
            c_dtype,
            self.acc_dtype,
            epi_tile,
            self.use_2cta,
        )
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(copy_atom_t2r, acc_view)
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(
            self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32
        )
        rD = cute_ext.allocate(
            c_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32
        )
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        rD.store(rAcc.load().to(c_dtype))

        # [push] the tile to shared memory [token][feature], then 16 B packs to the
        # owner ranks' slots.
        cute_ext.partition_and_copy(thr_t2r, rD, staging)
        _bar_sync(3, _EPILOG_THREADS)
        _bar_sync(2, _PHASE_BAR_COUNT)
        phase_base = cutlass.Int64(phase_slot[0]) * phase_stride
        tile_packs = self.cta_m // 8
        n_packs = self.cta_n * tile_packs
        sbase = staging.iterator.toint()
        row_bytes = cutlass.Int64(row_packs) * cutlass.Int64(16)
        for it in cutlass.range_constexpr(
            (n_packs + _EPILOG_THREADS - 1) // _EPILOG_THREADS
        ):
            pack = it * _EPILOG_THREADS + epi_tid
            tok = pack // tile_packs
            fp = pack % tile_packs
            row = bidy * self.cta_n + tok
            col_pack = bidx * tile_packs + fp
            if pack < n_packs:
                if row < m_rows:
                    if col_pack < row_packs:
                        owner = row // shard_rows
                        dst = (
                            owner_bases[owner]
                            + phase_base
                            + cutlass.Int64(row - owner * shard_rows) * row_bytes
                            + cutlass.Int64(col_pack) * cutlass.Int64(16)
                        )
                        _push_pack(sbase + (tok * self.cta_m + fp * 8) * 2, dst)


def _fits_smem(cta_m: int, cta_n: int, stages: int, use_2cta: bool) -> bool:
    b_rows = cta_n // (2 if use_2cta else 1)
    need = (
        stages * (cta_m + b_rows) * _TGV_CUTE_EXT_CTA_K * 2
        + cta_m * cta_n * 2
        + _SMEM_SLACK_BYTES
    )
    return need <= cutlass_utils.get_smem_capacity_in_bytes("sm_100")


def push_tactic(m: int, n: int, k: int) -> Optional[int]:
    """The TGV tactic SGLang's TGV GEMM picks for (m, n, k) (``_pick_tactic``) when
    this kernel can run it, else None."""
    if m <= 0 or n % 8 or k % 8:
        return None
    tactic = _pick_tactic(m, n, k)
    cta_m, cta_n, stages, use_2cta = _resolve_tactic(tactic)
    return (
        tactic
        if cta_m % 8 == 0 and _fits_smem(cta_m, cta_n, stages, use_2cta)
        else None
    )


def stock_runs_tgv(m: int, n: int, k: int) -> bool:
    """Whether SGLang's BF16 GEMM runs a bias-free, contiguous BF16 [m, k] x [n, k]^T on
    TGV inside CUDA graphs: ``_bf16_gemm_dispatch_impl``'s branches in order, read from
    the dispatch configuration ``initialize_bf16_gemm_config`` fixed before the model
    loaded, never from an autotune pick. With the low-M autotuned ``mm_bf16`` on, it
    takes every such call of at most ``_BF16_LOW_M_AUTOTUNE_MAX_M`` rows under capture,
    so those rows answer False whatever it picks."""
    from sglang.srt.layers.quantization.unquant import (
        _BF16_LOW_M_AUTOTUNE_MAX_M,
        _enable_bf16_splitk_gemm,
        _mm_bf16,
        _use_cutedsl_bf16_gemm,
        _use_hopper_bf16_gemv,
        _use_hopper_bf16_tiny_gemv,
        use_bf16_splitk_gemm,
    )

    return (
        (_mm_bf16 is None or m > _BF16_LOW_M_AUTOTUNE_MAX_M)
        and not (_enable_bf16_splitk_gemm and use_bf16_splitk_gemm(m, n, k))
        and _use_hopper_bf16_tiny_gemv is None
        and _use_hopper_bf16_gemv is None
        and _use_cutedsl_bf16_gemm is not None
        and _use_cutedsl_bf16_gemm(m, n, k)
    )


def serves(m: int, n: int, k: int, world_size: int) -> Optional[int]:
    """The TGV tactic the push runs for the group's m rows of an [n, k] weight over
    ``world_size`` attention-TP ranks, or None: m splits evenly over the ranks, SGLang's
    GEMM runs TGV there (``stock_runs_tgv``) and this kernel can run its tactic
    (``push_tactic``). Depends on host facts every rank shares."""
    if world_size < 1 or m <= 0 or m % world_size:
        return None
    if not stock_runs_tgv(m, n, k):
        return None
    return push_tactic(m, n, k)


@cute.experimental.jit
def _rs_push_call(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    owner_bases: cute.Tensor,
    epoch_addr: cutlass.Int64,
    phase_stride: cutlass.Int64,
    shard_rows: cutlass.Int32,
    stream: _cuda.CUstream,
):
    # The (L, M, K) / (L, K, N) / (L, M, N) views of SGLang's _bmm_no_bias.
    a = cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0]))
    b = cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0]))
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(a, b, c, owner_bases, epoch_addr, phase_stride, shard_rows, stream)


# (device index, tactic, PDL, operand leading dims, world size) -> the compiled kernel
_COMPILED: dict = {}
# (device index, M, N, K, world size, PDL) -> (tactic, operand leading dims) ``build``
# compiled for M rows
_BUILT: dict = {}


def _compile(
    device_index: int, tactic: int, use_pdl: bool, leading: tuple, world_size: int
):
    cta_m, cta_n, stages, use_2cta = _resolve_tactic(tactic)
    with _torch.cuda.device(device_index):
        gemm = _ReduceScatterPushTgvKernel(
            cta_m=cta_m,
            cta_n=cta_n,
            num_ab_stage=stages,
            use_2cta=use_2cta,
            use_pdl=use_pdl,
        )
        a_, b_, c_, _ = _make_compile_repr_tensors(
            _torch.bfloat16, _torch.bfloat16, False, *leading
        )
        bases = from_dlpack(
            _torch.zeros(world_size, dtype=_torch.int64, device="cuda"),
            assumed_align=16,
        )
        return cute_ext.compile(
            _rs_push_call,
            gemm,
            a_,
            b_,
            c_,
            bases,
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int32(1),
            make_fake_stream(),
        )


def build(
    weight: _torch.Tensor,
    rows: Iterable[int],
    world_size: int,
    *,
    use_pdl: bool = True,
) -> dict[int, int]:
    """Compile the push GEMM of ``weight`` [N, K] (BF16, row-major) for each row count
    in ``rows`` (the attention-TP group's rows per call) that ``serves`` names a tactic
    for, over ``world_size`` ranks: one kernel per tactic. Returns {rows: tactic} for
    the built row counts. Runs in the megakernel build, after SGLang fixed its BF16 GEMM
    configuration and before the KV cache is sized; raises during CUDA graph capture."""
    if _torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "the o_proj push GEMM compiles at build, not during CUDA graph capture"
        )
    n, k = weight.shape
    if weight.dtype != _torch.bfloat16 or weight.stride() != (k, 1):
        raise ValueError(
            f"the o_proj push GEMM takes a row-major BF16 weight, got {weight.dtype} "
            f"with stride {weight.stride()}"
        )
    device_index = weight.device.index
    served = {}
    for m in sorted(set(rows)):
        tactic = serves(m, n, k, world_size)
        if tactic is None:
            continue
        # The operand layout of a contiguous call, as the launch detects it.
        *_, leading = _to_cute_swap(
            weight.new_empty((m, k)), weight.t(), weight.new_empty((m, n)), None
        )
        key = (device_index, tactic, use_pdl, leading, world_size)
        if key not in _COMPILED:
            _COMPILED[key] = _compile(*key)
        _BUILT[(device_index, m, n, k, world_size, use_pdl)] = (tactic, leading)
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
    built = _BUILT.get((device_index, m, n, k, world_size, use_pdl))
    return None if built is None else built[0]


def gemm_reduce_scatter_push(
    x: _torch.Tensor,
    weight: _torch.Tensor,
    out: _torch.Tensor,
    *,
    tactic: int,
    owner_bases: _torch.Tensor,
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
    m, k = x.shape
    n = weight.shape[0]
    assert x.dtype == weight.dtype == out.dtype == _torch.bfloat16
    assert x.stride() == (k, 1) and weight.stride() == (k, 1) and out.is_contiguous()
    assert out.shape == (m, n) and n % 8 == 0
    assert owner_bases.dtype == _torch.int64 and owner_bases.dim() == 1
    assert owner_bases.device == x.device
    world = owner_bases.numel()
    assert shard_rows > 0 and m == shard_rows * world
    assert phase_stride % world == 0 and shard_rows * n * 2 <= phase_stride // world
    built = _BUILT.get((x.device.index, m, n, k, world, use_pdl))
    if built is None:
        raise RuntimeError(
            f"the o_proj push GEMM was not built for {m} rows of [{n}, {k}] over "
            f"{world} ranks (build)"
        )
    if tactic != built[0]:
        raise ValueError(
            f"the o_proj push GEMM was built at tactic {built[0]} for {m} rows, "
            f"not {tactic}"
        )
    a_, b_, c_, _, leading = _to_cute_swap(x, weight.t(), out, None)
    compiled = _COMPILED.get((x.device.index, tactic, use_pdl, leading, world))
    if compiled is None:
        raise RuntimeError(
            f"the o_proj push GEMM was not built for operand layout {leading} "
            f"(built: {built[1]})"
        )
    with _torch.cuda.device(x.device):
        compiled(
            a_,
            b_,
            c_,
            from_dlpack(owner_bases, assumed_align=16),
            cutlass.Int64(epoch_ptr),
            cutlass.Int64(phase_stride),
            cutlass.Int32(shard_rows),
            _cuda.CUstream(_torch.cuda.current_stream(x.device).cuda_stream),
        )


__all__ = [
    "build",
    "built_tactic",
    "gemm_reduce_scatter_push",
    "push_tactic",
    "serves",
    "stock_runs_tgv",
]
