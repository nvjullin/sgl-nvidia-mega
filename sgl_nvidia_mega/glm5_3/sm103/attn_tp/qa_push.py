# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from flashinfer-ai/flashinfer v0.7.4 (commit 77039051b0be),
# flashinfer/gemm/kernels/dense_bf16_gemm_warp_splitk.py (Apache-2.0); the stage
# release, loader exit and PDL store ordering as in v0.7.6 (commit 8c21ca5e42d2).
"""BF16 warp split-K GEMM whose epilogue multicast-stores its rows into the
attention-TP all-gather push slots.

``x @ weight.T`` for this rank's rows ``x`` [M <= 32, K] (``weight`` [N, K]) lands in
slot (phase, rank) of every attention-TP rank's push workspace, at
``mc_base + (phase * world_size + rank) * slot_bytes`` through the slots' multicast
address, as [M, N] BF16 rows from the slot's start. The phase is bit 0 of the high
32-bit half of the int64 epoch word at ``epoch_ptr``, read after the PDL wait. Each
16 B vector is stored with every 32-bit word equal to 0 (the protocol's empty marker)
rewritten to 0x00008000, which reads back as the same values (-0.0 in the low BF16).
The kernel never commits the phase and never clears a slot; the all-gather receive
does. It replaces "GEMM, then all-gather" for the GLM-5.3 attention-TP decode
projection ``[fused_qkv_a | indexer wk + weights_proj]``.

The GEMM is FlashInfer's cp.async warp split-K kernel: the same grid, CTAs, shared
memory, PDL wait and trigger points and FP32 reduction order. Its helpers are shared
with ``sm103/ep/warp_splitk.py`` (that copy's weight loader pairs gate and up rows, so
the plain loader is here). Changes:

- the B-loader warps read the phase after the PDL wait and before the PDL trigger and
  hand it to the epilogue warp through shared memory and named barrier 2;
- the epilogue warp stages the BF16 tile in shared memory (over the consumed partials)
  and multicast-stores it pack by pack; there is no local output store.

Numerics: changes the arithmetic on purpose against the stock path (SGLang's BF16 GEMM
dispatch, then the all-gather). The pushed values are bit for bit those of the warp
split-K GEMM of FlashInfer 0.7.4 and 0.7.6 (``run_warp_splitk_dense``) at the tactic
``push_tactic`` names, a tactic SGLang's dispatch need not pick at these rows.

``build`` compiles the kernel (M dynamic, one per (N, K, tactic)) for the row counts it
serves; ``gemm_all_gather_push`` launches a built one and raises for rows that were not
built. Coverage: SM100-family GPUs, BF16, 1-32 rows per rank, the (N, K) of
``_TACTICS``.
"""

from __future__ import annotations

from typing import Iterable, Optional

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import torch as _torch
from cutlass import const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import warp
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

from sgl_nvidia_mega.glm5_3.sm103.ep.warp_splitk import (
    _A_LOADER_THREADS,
    _A_LOADER_WARPS,
    _COMPUTE_WARPS,
    _MAILBOX_GROUP_VALUES,
    _MAILBOX_PADDED_GROUP_VALUES,
    _MAX_M,
    _MMA_SHAPE,
    WarpSplitKTactic,
    _a_fragment_offset,
    _b_pair_offset,
    _cp_async_16_with_policy,
    _cp_async_wait_all,
    _l2_policy_evict_first,
    _ldmatrix_x4,
    _make_smem_layout,
    _partial_offset,
    _smem_bytes,
    validate_tactic,
)

# FlashInfer warp split-K's row limit (token tile 32); _TACTICS picks the rows that push.
MAX_M = _MAX_M
# (n, k) -> ((m_hi, WarpSplitKTactic fields), ...) for the GLM-5.3 attention-TP4
# projection [fused_qkv_a | indexer wk + weights_proj] (n 2784; n 2624 is fused_qkv_a
# alone), measured on GB300: up to 16 rows from a decode GEMM tactic table, 17-32 rows
# as push + receive under CUDA graphs.
_TACTICS = {
    (2784, 6144): (
        (8, (32, 8, 256, 11, 2)),
        (16, (32, 16, 256, 9, 2)),
        (32, (32, 32, 256, 5, 2)),
    ),
    (2624, 6144): (
        (8, (32, 8, 256, 10, 2)),
        (16, (32, 16, 256, 9, 2)),
        (32, (32, 32, 256, 5, 2)),
    ),
}
# Shared memory beside FlashInfer's: the 16 B phase slot and its alignment.
_PHASE_SMEM_BYTES = 64


def push_tactic(m: int, n: int, k: int) -> Optional[tuple]:
    """The warp split-K tactic (output_tile, token_tile, k_tile, stages,
    b_loader_warps) this kernel runs for m rows of an [n, k] weight, or None (no
    push)."""
    for m_hi, tactic in _TACTICS.get((n, k), ()):
        if 0 < m <= m_hi:
            try:
                validate_tactic(WarpSplitKTactic(*tactic), m, n, k)
            except (TypeError, ValueError):
                return None
            return tactic
    return None


def _asm(ret, args, text, cons):
    return llvm.inline_asm(
        ret,
        args,
        text,
        cons,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _ld_phase(addr, *, loc=None, ip=None):
    # The push phase: bit 0 of the high 32-bit half of the int64 epoch word.
    return cutlass.Int32(
        _asm(
            cutlass.Int32.mlir_type,
            [addr.ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 e; ld.volatile.global.u32 e, [$1+4]; and.b32 $0, e, 1; }",
            "=r,l",
        )
    )


@dsl_user_op
def _st_shared_bf16(saddr, value, *, loc=None, ip=None):
    # cvt.rn.bf16.f32 = the stock epilogue's FP32 -> BF16 conversion (round to nearest even).
    _asm(
        None,
        [saddr.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.shared.b16 [$0], h; }",
        "r,f",
    )


@dsl_user_op
def _push_pack(saddr, maddr, *, loc=None, ip=None):
    # One 16 B pack from shared memory to every rank (multicast); a 32-bit word of 0
    # (the empty marker) is sent as 0x00008000, which reads back as the same values.
    _asm(
        None,
        [saddr.ir_value(loc=loc, ip=ip), maddr.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 a, b, c, d; .reg .pred p;"
        " ld.shared.v4.b32 {a, b, c, d}, [$0];"
        " setp.eq.b32 p, a, 0; selp.b32 a, 0x00008000, a, p;"
        " setp.eq.b32 p, b, 0; selp.b32 b, 0x00008000, b, p;"
        " setp.eq.b32 p, c, 0; selp.b32 c, 0x00008000, c, p;"
        " setp.eq.b32 p, d, 0; selp.b32 d, 0x00008000, d, p;"
        " multimem.st.weak.global.v4.f32 [$1], {a, b, c, d}; }",
        "r,l",
    )


@dsl_user_op
def _bar_arrive(bar_id: int, count: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.arrive {bar_id}, {count};", "")


@dsl_user_op
def _bar_sync(bar_id: int, count: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.sync {bar_id}, {count};", "")


@dsl_user_op
def _sync_warp(*, loc=None, ip=None):
    _asm(None, [], "bar.warp.sync 0xffffffff;", "")


@dsl_user_op
def _issue_weight_tile(
    smem,
    weight,
    tidx,
    output_tile_idx,
    k_tile,
    stage,
    policy,
    output_tile,
    k_tile_size,
    with_policy,
    *,
    loc=None,
    ip=None,
):
    """Issue one A-loader thread's cp.async copies for weight K tile ``k_tile``.

    Plain Python control flow only: this helper is not preprocessed by the DSL.
    ``with_policy`` selects the ``.L2::cache_hint`` form; the pre-barrier
    prologue tile must use the plain form because ptxas 13.0 mis-encodes the
    hinted copy in that position (``LDGSTS ... [R+UR], desc[UR<odd>]``).
    """
    copy_count = output_tile * k_tile_size // (8 * _A_LOADER_THREADS)
    for copy_idx in range(copy_count):
        linear = tidx * 8 + copy_idx * _A_LOADER_THREADS * 8
        row = linear // k_tile_size
        col = linear % k_tile_size
        dst_offset = (
            stage * output_tile * k_tile_size
            + row * k_tile_size
            + (col ^ ((row % 8) * 8))
        )
        src_offset = weight.layout(
            (
                output_tile_idx * output_tile + row,
                k_tile * k_tile_size + col,
            )
        )
        if with_policy:
            # CuTe pointers: ``toint()`` yields the 32-bit shared address for
            # SMEM and the 64-bit global address for GMEM, as the PTX expects.
            _cp_async_16_with_policy(
                smem.iterator + dst_offset,
                weight.iterator + src_offset,
                policy,
                loc=loc,
                ip=ip,
            )
        else:
            prims.cp_async_shared_global(
                smem.iterator.raw_ptr() + dst_offset,
                weight.iterator.raw_ptr() + src_offset,
                16,
                "cg",
                loc=loc,
                ip=ip,
            )


class _AllGatherPushWarpSplitKKernel:
    def __init__(self, tactic: WarpSplitKTactic, use_pdl: bool) -> None:
        # FlashInfer's CpAsyncWarpSplitKKernel.__init__ without a bias, plus the phase
        # slot: still one CTA per SM, as the stock kernel.
        self.output_tile = tactic.output_tile
        self.token_tile = tactic.token_tile
        self.k_tile = tactic.k_tile
        self.stages = tactic.stages
        self.b_loader_warps = tactic.b_loader_warps
        self.compute_warp_base = _A_LOADER_WARPS + self.b_loader_warps
        self.threads = (self.compute_warp_base + _COMPUTE_WARPS) * 32
        self.load_threads = self.compute_warp_base * 32
        self.use_pdl = use_pdl
        self.smem_bytes = _smem_bytes(tactic) + _PHASE_SMEM_BYTES

    @cute.experimental.jit
    def __call__(
        self,
        weight,
        activation,
        mc_base: cutlass.Int64,
        epoch_addr: cutlass.Int64,
        slot_pack0: cutlass.Int64,
        phase_packs: cutlass.Int64,
        stream: _cuda.CUstream,
    ):
        sA_layout = _make_smem_layout(
            weight.element_type, self.output_tile, self.k_tile, self.stages
        )
        sB_layout = _make_smem_layout(
            activation.element_type, self.token_tile, self.k_tile, self.stages
        )
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(weight.element_type, cutlass.Float32, _MMA_SHAPE),
            cute.make_layout((1, 1, _COMPUTE_WARPS)),
            permutation_mnk=(self.output_tile, self.token_tile, self.k_tile),
        )
        self.kernel(
            weight,
            activation,
            mc_base,
            epoch_addr,
            slot_pack0,
            phase_packs,
            sA_layout,
            sB_layout,
            tiled_mma,
        ).launch(
            grid=(
                cute.ceil_div(weight.shape[0], self.output_tile),
                cute.ceil_div(activation.shape[0], self.token_tile),
                1,
            ),
            block=(self.threads, 1, 1),
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        weight: cute.Tensor,
        activation: cute.Tensor,
        mc_base: cutlass.Int64,
        epoch_addr: cutlass.Int64,
        slot_pack0: cutlass.Int64,
        phase_packs: cutlass.Int64,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
    ):
        # FlashInfer's CpAsyncWarpSplitKKernel.kernel without the bias, verbatim
        # except the [push] parts.
        tidx, _, _ = cute.arch.thread_idx()
        output_tile_idx, token_tile_idx, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx % cute.arch.WARP_SIZE
        reuse_stages = cute.size(weight, mode=[1]) > self.stages * self.k_tile

        sA = cute_ext.allocate(
            weight.element_type, cute.AddressSpace.smem, sA_layout, alignment=1024
        )
        sB = cute_ext.allocate(
            activation.element_type, cute.AddressSpace.smem, sB_layout, alignment=1024
        )
        values_per_lane = self.output_tile * self.token_tile // cute.arch.WARP_SIZE
        partial_stride = (
            self.output_tile * self.token_tile // _MAILBOX_GROUP_VALUES
        ) * _MAILBOX_PADDED_GROUP_VALUES
        partials = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.smem,
            cute.make_layout(_COMPUTE_WARPS * partial_stride),
            alignment=16,
        )
        bar_full_arr = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(self.stages),
            alignment=8,
        )
        bar_empty_arr = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(self.stages),
            alignment=8,
        )
        bar_full = bar_full_arr.iterator
        bar_empty = bar_empty_arr.iterator
        # [push] the phase, read by the B loaders after the PDL wait and before the PDL
        # trigger, handed to the epilogue warp through shared memory + named barrier 2.
        phase_slot = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(4), alignment=16
        )
        phase_bar_count = self.b_loader_warps * 32 + 32

        k_tile_count = cute.size(weight, mode=[1]) // self.k_tile

        if warp_idx < _A_LOADER_WARPS:
            _issue_weight_tile(
                sA,
                weight,
                tidx,
                output_tile_idx,
                0,
                0,
                cutlass.Int64(0),
                self.output_tile,
                self.k_tile,
                False,
            )
        if warp_idx == self.compute_warp_base:
            if lane_idx < self.stages:
                cute.arch.mbarrier_init(bar_full + lane_idx, self.load_threads)
                if const_expr(reuse_stages):
                    # every compute lane releases the stage it read (the K loop)
                    cute.arch.mbarrier_init(
                        bar_empty + lane_idx, _COMPUTE_WARPS * cute.arch.WARP_SIZE
                    )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if warp_idx < _A_LOADER_WARPS:
            weight_policy = _l2_policy_evict_first()
            empty_phase = cutlass.Int32(1)
            prims.cp_async_mbarrier_arrive(bar_full.llvm_ptr, noinc=True)
            for k_tile in cutlass.range(1, k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                _issue_weight_tile(
                    sA,
                    weight,
                    tidx,
                    output_tile_idx,
                    k_tile,
                    stage,
                    weight_policy,
                    self.output_tile,
                    self.k_tile,
                    True,
                )
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
            _cp_async_wait_all()
        elif warp_idx < self.compute_warp_base:
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            b_loader_threads = self.b_loader_warps * 32
            local_tid = tidx - _A_LOADER_WARPS * 32
            # [push] the phase before any trigger: the consumer commits only after
            # reading this push.
            phase = _ld_phase(epoch_addr)
            if local_tid == 0:
                phase_slot[0] = phase
            _bar_arrive(2, phase_bar_count)
            copy_count = self.token_tile * self.k_tile // (8 * b_loader_threads)
            empty_phase = cutlass.Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                for copy_idx in cutlass.range_constexpr(copy_count):
                    linear = local_tid * 8 + copy_idx * b_loader_threads * 8
                    row = linear // self.k_tile
                    col = linear % self.k_tile
                    global_row = token_tile_idx * self.token_tile + row
                    if global_row < cute.size(activation, mode=[0]):
                        dst = (
                            sB.iterator.raw_ptr()
                            + stage * self.token_tile * self.k_tile
                            + row * self.k_tile
                            + (col ^ ((row % 8) * 8))
                        )
                        src = activation.iterator.raw_ptr() + activation.layout(
                            (global_row, k_tile * self.k_tile + col)
                        )
                        prims.cp_async_shared_global(dst, src, 16, "cg")
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            # after the trigger, so the dependent launch is not held behind the copies
            _cp_async_wait_all()
        else:
            mma_tid = tidx - self.compute_warp_base * cute.arch.WARP_SIZE
            compute_warp = warp_idx - self.compute_warp_base
            thr_mma = tiled_mma.get_slice(mma_tid)
            acc = cute.make_rmem_tensor(
                thr_mma.partition_shape_C((self.output_tile, self.token_tile)),
                cutlass.Float32,
            )
            acc.fill(0.0)
            k_phases = self.k_tile // (_COMPUTE_WARPS * _MMA_SHAPE[2])
            m_iters = self.output_tile // _MMA_SHAPE[0]
            n_iters = self.token_tile // _MMA_SHAPE[1]
            a_offsets = tuple(
                tuple(
                    _a_fragment_offset(
                        lane_idx, compute_warp, m_iter, phase, self.k_tile
                    )
                    for phase in range(k_phases)
                )
                for m_iter in range(m_iters)
            )
            b_offsets = tuple(
                tuple(
                    _b_pair_offset(
                        lane_idx,
                        compute_warp,
                        n_iter,
                        pair,
                        self.token_tile,
                        self.k_tile,
                    )
                    for pair in range(k_phases // 2)
                )
                for n_iter in range(n_iters)
            )
            a_stage_elems = self.output_tile * self.k_tile
            b_stage_elems = self.token_tile * self.k_tile
            full_phase = cutlass.Int32(0)
            for k_tile in cutlass.range(k_tile_count, unroll_full=True):
                stage = k_tile % self.stages
                cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                a_base = stage * a_stage_elems
                b_base = stage * b_stage_elems
                a_registers = tuple(
                    tuple(
                        _ldmatrix_x4(sA, a_base + a_offsets[m_iter][phase])
                        for phase in range(k_phases)
                    )
                    for m_iter in range(m_iters)
                )
                b_registers = tuple(
                    tuple(
                        _ldmatrix_x4(sB, b_base + b_offsets[n_iter][pair])
                        for pair in range(k_phases // 2)
                    )
                    for n_iter in range(n_iters)
                )
                for phase in cutlass.range_constexpr(k_phases):
                    for n_iter in cutlass.range_constexpr(n_iters):
                        packed_b = b_registers[n_iter][phase // 2]
                        b_offset = (phase % 2) * 2
                        for m_iter in cutlass.range_constexpr(m_iters):
                            acc_base = (m_iter * n_iters + n_iter) * 4
                            result = prims.mma_sync(
                                llvm.StructType.get_literal(
                                    [cutlass.Float32.mlir_type] * 4
                                ),
                                shape=_MMA_SHAPE,
                                layout_a=prims.MMALayout.ROW,
                                layout_b=prims.MMALayout.COL,
                                operand_a=[
                                    a_registers[m_iter][phase][i].ir_value()
                                    for i in range(4)
                                ],
                                operand_b=[
                                    packed_b[b_offset + i].ir_value() for i in range(2)
                                ],
                                operand_c=[
                                    acc[acc_base + i].ir_value() for i in range(4)
                                ],
                                multiplicand_a_ptx_type=prims.MMAType.BF16,
                                multiplicand_b_ptx_type=prims.MMAType.BF16,
                            )
                            for i in cutlass.range_constexpr(4):
                                acc[acc_base + i] = cutlass.Float32(
                                    llvm.extractvalue(
                                        cutlass.Float32.mlir_type, result, [i]
                                    )
                                )
                if const_expr(reuse_stages):
                    # Every lane arrives (count 4 x 32): an mbarrier orders only the
                    # arriving thread's own accesses, so each lane's ldmatrix reads of
                    # this stage must precede its own release for the loaders' next
                    # cp.async into the stage to follow all of them.
                    cute.arch.mbarrier_arrive(bar_empty + stage)
                if stage == self.stages - 1:
                    full_phase = full_phase ^ 1
            for value in cutlass.range_constexpr(values_per_lane):
                atom = value % 4
                fragment = value // 4
                m_iter = fragment // n_iters
                n_iter = fragment % n_iters
                feature = lane_idx // 4 + 8 * (atom // 2) + m_iter * _MMA_SHAPE[0]
                token = 8 * n_iter + 2 * (lane_idx % 4) + atom % 2
                partials[
                    compute_warp * partial_stride
                    + _partial_offset(feature, token, self.token_tile)
                ] = acc[value]
            prims.barrier_cta_sync(1, thread_count=_COMPUTE_WARPS * 32)

        if warp_idx == self.compute_warp_base:
            final_acc = cute.make_rmem_tensor(
                cute.make_layout(values_per_lane), cutlass.Float32
            )
            for value in cutlass.range_constexpr(values_per_lane):
                linear = value * cute.arch.WARP_SIZE + lane_idx
                feature = linear % self.output_tile
                token = linear // self.output_tile
                total = cutlass.Float32(0)
                for peer in cutlass.range_constexpr(_COMPUTE_WARPS):
                    total = (
                        total
                        + partials[
                            peer * partial_stride
                            + _partial_offset(feature, token, self.token_tile)
                        ]
                    )
                final_acc[value] = total

            # [push] multicast the BF16 tile into slot (phase, rank) of every rank.
            token_base = token_tile_idx * self.token_tile
            m_rows = cute.size(activation, mode=[0])
            row_packs = cute.size(weight, mode=[0]) // 8
            tile_packs = self.output_tile // 8
            n_packs = self.token_tile * tile_packs
            _bar_sync(2, phase_bar_count)
            if const_expr(self.use_pdl):
                # Orders this warp's pushes after the prerequisite grids directly, as
                # the plain warp split-K GEMM's stores; named barrier 2 already follows
                # the B loaders' wait, so this returns at once.
                cute.arch.griddepcontrol_wait()
            phase = phase_slot[0]
            staging = partials.iterator.toint()
            # every lane's partials reads are done before the staging overwrites them
            _sync_warp()
            for value in cutlass.range_constexpr(values_per_lane):
                linear = value * cute.arch.WARP_SIZE + lane_idx
                feature = linear % self.output_tile
                token = linear // self.output_tile
                _st_shared_bf16(
                    staging + (token * self.output_tile + feature) * 2, final_acc[value]
                )
            _sync_warp()
            slot_base = cutlass.Int64(phase) * phase_packs + slot_pack0
            for it in cutlass.range_constexpr(
                (n_packs + cute.arch.WARP_SIZE - 1) // cute.arch.WARP_SIZE
            ):
                pack = it * cute.arch.WARP_SIZE + lane_idx
                tok = pack // tile_packs
                fp = pack % tile_packs
                if pack < n_packs:
                    if token_base + tok < m_rows:
                        dst = (
                            slot_base
                            + cutlass.Int64(token_base + tok) * cutlass.Int64(row_packs)
                            + cutlass.Int64(output_tile_idx * tile_packs + fp)
                        )
                        _push_pack(
                            staging + (tok * self.output_tile + fp * 8) * 2,
                            mc_base + dst * cutlass.Int64(16),
                        )


def _from_dlpack(tensor: _torch.Tensor, *, dynamic_m: bool = False):
    tensor = from_dlpack(tensor.detach(), assumed_align=32)
    if dynamic_m:
        # Only M varies; the row stride and the N / K extents stay static.
        tensor = tensor.mark_compact_shape_dynamic(
            mode=0, stride_order=(0, 1), divisibility=1
        )
    return tensor


# (device index, N, K, tactic, PDL) -> the compiled kernel (any M up to MAX_M)
_COMPILED: dict = {}
# (device index, M, N, K, PDL) -> the tactic ``build`` compiled for M rows
_BUILT: dict = {}


def _compile(weight: _torch.Tensor, tactic: tuple, use_pdl: bool):
    # The weight fixes the static [N, K] row-major operand, as a fresh tensor of its
    # shape would; the activation is a [MAX_M, K] stand-in with M dynamic. Through
    # SGLang's persistent CuTe cache, keyed by the kernel class, the shape, the tactic
    # and PDL; the device only keys the in-process table.
    from sgl_nvidia_mega.glm5_3.runtime.compile import compile_cached

    kernel = _AllGatherPushWarpSplitKKernel(WarpSplitKTactic(*tactic), use_pdl)
    n, k = weight.shape

    def compile_on_device():
        with _torch.cuda.device(weight.device):
            return cute_ext.compile(
                kernel,
                _from_dlpack(weight),
                _from_dlpack(
                    weight.new_empty((MAX_M, weight.shape[1])), dynamic_m=True
                ),
                cutlass.Int64(0),
                cutlass.Int64(0),
                cutlass.Int64(0),
                cutlass.Int64(0),
                _cuda.CUstream(_torch.cuda.current_stream(weight.device).cuda_stream),
            )

    return compile_cached(
        kernel,
        {"n": n, "k": k, "max_m": MAX_M, "tactic": tuple(tactic), "pdl": use_pdl},
        compile_on_device,
    )


def build(
    weight: _torch.Tensor, rows: Iterable[int], *, use_pdl: bool = True
) -> dict[int, tuple]:
    """Compile the push GEMM of ``weight`` [N, K] (BF16, row-major) for each row count
    in ``rows`` (this rank's rows per call) that ``push_tactic`` serves: one kernel per
    tactic. Returns {rows: tactic} for the built row counts. Runs in the megakernel
    build, before the KV cache is sized; raises during CUDA graph capture."""
    if _torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "the qkv_a push GEMM compiles at build, not during CUDA graph capture"
        )
    n, k = weight.shape
    if weight.dtype != _torch.bfloat16 or weight.stride() != (k, 1):
        raise ValueError(
            f"the qkv_a push GEMM takes a row-major BF16 weight, got {weight.dtype} "
            f"with stride {weight.stride()}"
        )
    device_index = weight.device.index
    served = {}
    for m in sorted(set(rows)):
        tactic = push_tactic(m, n, k)
        if tactic is None:
            continue
        key = (device_index, n, k, tactic, use_pdl)
        if key not in _COMPILED:
            _COMPILED[key] = _compile(weight, tactic, use_pdl)
        _BUILT[(device_index, m, n, k, use_pdl)] = tactic
        served[m] = tactic
    return served


def built_tactic(
    device_index: Optional[int], m: int, n: int, k: int, *, use_pdl: bool = True
) -> Optional[tuple]:
    """The tactic ``build`` compiled for m rows of an [n, k] weight, or None."""
    return _BUILT.get((device_index, m, n, k, use_pdl))


def gemm_all_gather_push(
    x: _torch.Tensor,
    weight: _torch.Tensor,
    *,
    tactic: tuple,
    mc_base: int,
    epoch_ptr: int,
    rank: int,
    world_size: int,
    slot_bytes: int,
    use_pdl: bool = True,
) -> None:
    """Push ``x @ weight.T`` ([M, N] BF16; x [M <= 32, K], weight [N, K]) into slot
    (phase, rank) of every rank: ``mc_base + (phase * world_size + rank) * slot_bytes``
    (the multicast address of the push slots), phase read from ``epoch_ptr`` after the
    PDL wait. ``tactic``: the one ``build`` compiled for M rows (``built_tactic``);
    raises when M rows were not built. Never commits."""
    m, k = x.shape
    n = weight.shape[0]
    assert x.dtype == weight.dtype == _torch.bfloat16
    assert x.stride() == (k, 1) and weight.stride() == (k, 1)
    assert x.data_ptr() % 32 == 0 and weight.data_ptr() % 32 == 0
    assert 0 < m <= MAX_M and n % 8 == 0
    assert m * n * 2 <= slot_bytes and slot_bytes % 16 == 0
    assert 0 <= rank < world_size
    tactic = tuple(tactic)
    built = _BUILT.get((x.device.index, m, n, k, use_pdl))
    if built is None:
        raise RuntimeError(
            f"the qkv_a push GEMM was not built for {m} rows of [{n}, {k}] (build)"
        )
    if tactic != built:
        raise ValueError(
            f"the qkv_a push GEMM was built at {built} for {m} rows, not {tactic}"
        )
    tactic_obj = WarpSplitKTactic(*tactic)
    validate_tactic(tactic_obj, m, n, k)
    assert tactic_obj.output_tile % 8 == 0
    slot_packs = slot_bytes // 16
    compiled = _COMPILED[(x.device.index, n, k, tactic, use_pdl)]
    with _torch.cuda.device(x.device):
        compiled(
            _from_dlpack(weight),
            _from_dlpack(x, dynamic_m=True),
            cutlass.Int64(mc_base),
            cutlass.Int64(epoch_ptr),
            cutlass.Int64(rank * slot_packs),
            cutlass.Int64(world_size * slot_packs),
            _cuda.CUstream(_torch.cuda.current_stream(x.device).cuda_stream),
        )


__all__ = [
    "MAX_M",
    "build",
    "built_tactic",
    "gemm_all_gather_push",
    "push_tactic",
]
