# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""kmla: sparse MLA decode over a DSA top-2048 key list on SM100-family GPUs (sm_100a /
sm_103a), CuTe DSL with inline PTX and tcgen05 MMA.

Per query row ``r`` and head ``h``:

    x_t = scale * q[r, h] . kv[t]                 (576-wide E4M3 products, FP32 accumulate)
    out[r, h] = out_scale * sum_t softmax(x)_t * kv[t][:512]                     (BF16)

over the cache rows ``t`` listed in ``indices[r]`` (2048 entries, -1 = no key). The
inputs are the TRT-LLM sparse MLA decode call's: ``q`` [rows, heads, 576] E4M3 (512
latent + 64 RoPE), the raw FP8 MLA cache as flat 576-byte E4M3 rows (no scales), the
top-k page-table rows as int32 slots. A row without a valid key is written as zeros.

Grid (S, rows), cluster (S, 1, 1): one CTA per (query row, KV split); a row's S CTAs
take 2048 / S keys each as tiles of 128, interleaved (tile ``t`` of CTA ``c`` is
tile ``t * S + c`` of the row's list), so every CTA starts with one of the S
highest-ranked tiles of a score-ordered top-k list. Warp roles in a CTA:

- producers (3 warps): the CTA's slice of the index list is bulk-copied to SMEM once;
  each tile is gathered with cp.async, the latent part one key per warp instruction
  (lane l copies 16-B chunk l of the key's 512 B), the RoPE part 8 keys per warp
  instruction; a -1 entry zero-fills. While the MMA works on a pair of tiles, the next
  pair is prefetched into L2 (prefetch.global.L2).
- MMA issuer (1 warp): QK(2i), QK(2i+1), PV(2i), PV(2i+1), E4M3 x E4M3 into FP32 TMEM.
- softmax (4 warps; 8 at 64 heads): a lazy running max. P = 2^(x - m + 8) with the
  current max ``m`` (log2 units), stored as E4M3: biased by 2^8 as trtllm-gen holds P.
  The max is updated (a transposed warp reduction over the tile) only on the first
  tile or when some P exceeds 448 (x > m + log2(448) - 8); then P and the row sum are
  rescaled by 2^(m_old - m_new), and so are the TMEM output columns of each 8-head
  chunk holding a head whose max moved. Split 0 sends its first tile's max minus
  ``SEED_D`` to the other splits of the row (DSMEM) as their starting max. The row sum
  adds the E4M3 values of P that the PV product reads, so the output weights sum to 1.
- epilogue: each CTA owns 512 / S output dims. It sends its (max, row sum) per head
  to every CTA of the cluster (DSMEM) and its output columns of the other CTAs' dims
  to an FP32 workspace in global memory; after a cluster barrier, each owner merges
  the S partials of its dims in split order, weighted by 2^(m_s - max_s m_s) and
  normalized by the weighted row sums, and stores BF16.

The tile loops of the producer, the MMA issuer and the softmax are runtime loops (one
copy of each body), which keeps the code small enough to stay in the instruction cache
between calls.

Numerics: changes the arithmetic of the TRT-LLM sparse MLA (trtllm-gen) it replaces,
on purpose: a different softmax (the lazy max above, per-split maxima) and a different
reduction (the 2048 keys in S splits, merged in split order). Both hold P in E4M3
biased by 2^8, so the two agree at FP8-P rounding level, not bitwise. Deterministic:
no atomics, a fixed merge order, and each row is independent of the other rows.

``compile_decode`` compiles one (heads, splits) variant at build; ``sparse_mla_decode``
launches a compiled variant and never compiles.
"""

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass.experimental.cuda.tensor_map import (
    TensorMap,
    TensorMapSwizzle,
    create_tensor_map_tiled_from_view,
)

D_NOPE = 512
D_ROPE = 64
D_QK = 576
TILE = 128
SLAB = TILE * 128
ROPE_SLAB = TILE * 64
KV_STAGE = 4 * SLAB + ROPE_SLAB  # 73728
NUM_STAGES = 2
M_INIT = -1.0e30
LOG2_448 = math.log2(448.0)
# P = 2^(x - m + BIAS) in E4M3 (trtllm-gen's bias); the max moves when P would exceed 448
BIAS = 8.0

MB_Q = 0
MB_KV_FULL = 1
MB_KV_EMPTY = 3
MB_S_FULL = 5
MB_S_EMPTY = 7
MB_P_FULL = 9
MB_P_EMPTY = 11
MB_O_FULL = 13
MB_RECV = 14
MB_IDX = 15
MB_SEED = 16  # split 0's tile-0 max published to the cluster peers
NUM_MB = 17
# the other splits start from split 0's tile-0 max - SEED_D (log2): fewer max updates, at
# trtllm-gen's precision (measured in an emulation of the kernel's softmax)
SEED_D = 3.0


def _align(x, a):
    return (x + a - 1) // a * a


class Layout:
    """Warp roles, SMEM offsets, TMEM columns and register budgets of one (heads, splits)
    variant."""

    def __init__(self, heads, splits):
        assert heads in (16, 32, 64), heads
        assert 16 % splits == 0, splits
        self.N = n = heads
        self.S = splits
        self.T = 16 // splits
        assert self.T % 2 == 0, "pairs of tiles"
        self.SMW = 2 if n == 64 else 1  # softmax column groups
        self.HPT = n // self.SMW  # heads per softmax thread
        self.NSM = 4 * self.SMW  # softmax warps
        self.NPROD = 3
        self.W_PROD = self.NSM
        self.W_MMA = self.NSM + self.NPROD
        self.NW = self.NSM + self.NPROD + 1
        assert self.NW % 4 == 0, self.NW
        self.THREADS = 32 * self.NW
        self.SM_THREADS = 32 * self.NSM
        self.DPC = 512 // splits
        self.q_slab = n * 128
        self.off_q = 0
        self.q_bytes = n * D_QK
        self.off_kv = _align(self.q_bytes, 1024)
        self.off_p = _align(self.off_kv + NUM_STAGES * KV_STAGE, 1024)
        self.p_bytes = TILE * n
        self.off_idx = _align(self.off_p + 2 * self.p_bytes, 1024)
        self.idx_bytes = self.T * TILE * 4
        self.off_red = _align(
            self.off_idx + self.idx_bytes, 1024
        )  # [2 groups][4 warps][64] f32
        self.off_m = self.off_red + 8 * 64 * 4
        self.off_nm = self.off_m + 64 * 4
        self.off_alpha = self.off_nm + 64 * 4
        self.off_flag = self.off_alpha + 64 * 4
        self.off_fac = self.off_flag + 16  # [S][64] f32
        self.off_stats = _align(
            self.off_fac + max(splits, 1) * 64 * 4, 16
        )  # [S][64] x (m, l)
        self.off_seed = _align(
            self.off_stats + max(splits, 1) * 64 * 8, 16
        )  # [64] f32 seed m from split 0
        self.off_mb = _align(self.off_seed + 64 * 4, 64)
        self.off_tslot = self.off_mb + NUM_MB * 8
        self.smem_bytes = _align(self.off_tslot + 16, 128) + 1024
        self.slot_bytes = (
            self.DPC * n * 4
        )  # [N][DPC] f32 (one peer partial in the L2 workspace)
        self.off_ostage = self.off_kv
        self.tm_s = 0
        self.tm_o = 2 * n
        cols = 6 * n
        self.tmem_cols = 32
        while self.tmem_cols < cols:
            self.tmem_cols *= 2
        self.p_swz = {64: 4, 32: 6, 16: 0}[n]
        assert self.smem_bytes <= 232448, self.smem_bytes
        base = min(255, (65536 // self.THREADS) // 8 * 8)
        self.REG_LOW = 96
        freed = (self.NPROD + 1) * 32 * (base - self.REG_LOW)
        self.REG_HIGH = min(248, (base + freed // self.SM_THREADS) // 8 * 8)
        # producer group assignment: groups of 8 keys, interleaved over the producer warps
        self.NG = TILE // 8
        self.GPW = (self.NG + self.NPROD - 1) // self.NPROD


# ------------------------------------------------------------------------------------------------------------------
# PTX helpers (32-bit shared addresses)
# ------------------------------------------------------------------------------------------------------------------


def ptx(code, ro=None, wo=None, rw=None):
    return cute.arch.inline_ptx(
        code,
        read_only_args=ro or [],
        write_only_types=wo or [],
        read_write_args=rw or [],
    )


def mbar_init(addr, count):
    ptx("mbarrier.init.shared::cta.b64 [{$r0}], {$r1};", [addr, Int32(count)])


def mbar_arrive(addr):
    ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}];", [addr])


def mbar_arrive_tx(addr, nbytes):
    ptx(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [{$r0}], {$r1};",
        [addr, Int32(nbytes)],
    )


def mbar_wait(addr, phase):
    cute.arch.mbarrier_wait(
        cute.make_ptr(Int64, addr, cute.AddressSpace.smem, assumed_align=8),
        Int32(phase),
    )


def fence_mbar_init():
    ptx("fence.mbarrier_init.release.cluster;")


def fence_async_smem():
    ptx("fence.proxy.async.shared::cta;")


def tc_fence_before():
    ptx("tcgen05.fence::before_thread_sync;")


def tc_fence_after():
    ptx("tcgen05.fence::after_thread_sync;")


def named_bar(bar_id, nthreads):
    ptx("bar.sync {$r0}, {$r1};", [Int32(bar_id), Int32(nthreads)])


def bar_red_or(bar_id, nthreads, pred):
    """Barrier over nthreads with an OR reduction of pred (Int32 0/1) -> Int32 0/1 (same for every thread)."""
    return ptx(
        "{ .reg .pred p, q; setp.ne.b32 p, {$r2}, 0; bar.red.or.pred q, {$r0}, {$r1}, p; "
        "selp.b32 {$w0}, 1, 0, q; }",
        [Int32(bar_id), Int32(nthreads), Int32(pred)],
        [Int32],
    )


def cluster_arrive():
    ptx("barrier.cluster.arrive.release.aligned;")


def cluster_wait():
    ptx("barrier.cluster.wait.acquire.aligned;")


def ld_shared_f32(addr):
    return ptx("ld.shared.f32 {$w0}, [{$r0}];", [addr], [Float32])


def ld_shared_v4f32(addr):
    return ptx(
        "ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];", [addr], [Float32] * 4
    )


def ld_shared_v4s32(addr):
    return ptx(
        "ld.shared.v4.s32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];", [addr], [Int32] * 4
    )


def ld_shared_u32(addr):
    return ptx("ld.shared.b32 {$w0}, [{$r0}];", [addr], [Int32])


def st_shared_f32(addr, v):
    ptx("st.shared.f32 [{$r0}], {$r1};", [addr, Float32(v)])


def st_shared_v4u32(addr, a, b, c, d):
    ptx("st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", [addr, a, b, c, d])


def mapa(addr, rank):
    return ptx(
        "mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};", [addr, Int32(rank)], [Int32]
    )


def mbar_arrive_remote_if(raddr, pred):
    ptx(
        "{ .reg .pred p; setp.ne.b32 p, {$r1}, 0; @p mbarrier.arrive.release.cluster.shared::cluster.b64 _, [{$r0}]; }",
        [raddr, Int32(pred)],
    )


_WAIT_LABEL = [0]


def mbar_wait_cluster(addr, phase):
    """try_wait.parity with acquire.cluster (pairs with remote release.cluster arrivals)."""
    _WAIT_LABEL[0] += 1
    lab = "KMLA_SEED_WAIT_%d" % _WAIT_LABEL[0]
    ptx(
        "{ .reg .pred p; %s: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [{$r0}], {$r1}; "
        "@!p bra %s; }" % (lab, lab),
        [addr, Int32(phase)],
    )


def st_cluster_f32_if(raddr, v, pred):
    ptx(
        "{ .reg .pred p; setp.ne.b32 p, {$r2}, 0; @p st.shared::cluster.f32 [{$r0}], {$r1}; }",
        [raddr, Float32(v), Int32(pred)],
    )


def st_cluster_f32(raddr, v):
    ptx("st.shared::cluster.f32 [{$r0}], {$r1};", [raddr, Float32(v)])


def fmax(a, b):
    return ptx("max.f32 {$w0}, {$r0}, {$r1};", [Float32(a), Float32(b)], [Float32])


def ex2(x):
    return ptx("ex2.approx.ftz.f32 {$w0}, {$r0};", [Float32(x)], [Float32])


def rcp(x):
    return ptx("rcp.approx.ftz.f32 {$w0}, {$r0};", [Float32(x)], [Float32])


def p_of(s, c, nm, vf):
    """vf ? exp2(s * c + nm) : 0 (one FFMA, one MUFU, one SEL)."""
    return ptx(
        "{ .reg .f32 t; .reg .pred v; fma.rn.ftz.f32 t, {$r0}, {$r1}, {$r2}; ex2.approx.ftz.f32 t, t; "
        "setp.ne.b32 v, {$r3}, 0; selp.f32 {$w0}, t, 0f00000000, v; }",
        [Float32(s), Float32(c), Float32(nm), Int32(vf)],
        [Float32],
    )


def cvt_e4m3x4(a, b, c, d):
    """Four f32 -> four E4M3 bytes packed little-endian (a lowest byte)."""
    return ptx(
        "{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0}; "
        "cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2}; mov.b32 {$w0}, {lo, hi}; }",
        [Float32(a), Float32(b), Float32(c), Float32(d)],
        [Int32],
    )


def e4m3x4_to_f32x4(w):
    """The four f32 values of four E4M3 bytes packed as cvt_e4m3x4 writes them (a lowest byte)."""
    return list(
        ptx(
            "{ .reg .b16 lo, hi, a0, a1, a2, a3; .reg .b32 h0, h1; mov.b32 {lo, hi}, {$r0}; "
            "cvt.rn.f16x2.e4m3x2 h0, lo; cvt.rn.f16x2.e4m3x2 h1, hi; mov.b32 {a0, a1}, h0; "
            "mov.b32 {a2, a3}, h1; cvt.f32.f16 {$w0}, a0; cvt.f32.f16 {$w1}, a1; "
            "cvt.f32.f16 {$w2}, a2; cvt.f32.f16 {$w3}, a3; }",
            [Int32(w)],
            [Float32] * 4,
        )
    )


def cvt_bf16x2(a, b):
    """Two f32 -> packed bf16x2 (a in the low half)."""
    return ptx(
        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};", [Float32(a), Float32(b)], [Int32]
    )


def shfl_bfly(v, off):
    return ptx(
        "shfl.sync.bfly.b32 {$w0}, {$r0}, %d, 0x1f, 0xffffffff;" % off,
        [Float32(v)],
        [Float32],
    )


def ballot(pred):
    return ptx(
        "{ .reg .pred p; setp.ne.b32 p, {$r0}, 0; vote.sync.ballot.b32 {$w0}, p, 0xffffffff; }",
        [Int32(pred)],
        [Int32],
    )


def st_shared_f32_if(addr, v, pred):
    ptx(
        "{ .reg .pred p; setp.ne.b32 p, {$r2}, 0; @p st.shared.f32 [{$r0}], {$r1}; }",
        [addr, Float32(v), Int32(pred)],
    )


def st_shared_u32_if(addr, v, pred):
    ptx(
        "{ .reg .pred p; setp.ne.b32 p, {$r2}, 0; @p st.shared.b32 [{$r0}], {$r1}; }",
        [addr, Int32(v), Int32(pred)],
    )


# tcgen05 -----------------------------------------------------------------------------------------------------------


def tmem_alloc(slot_addr, ncols):
    ptx(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [{$r0}], %d;" % ncols,
        [slot_addr],
    )
    ptx("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;")


def tmem_dealloc(taddr, ncols):
    ptx("tcgen05.dealloc.cta_group::1.sync.aligned.b32 {$r0}, %d;" % ncols, [taddr])


def umma_f8(d_tmem, a_desc, b_desc, idesc, acc):
    ptx(
        "{ .reg .pred p; setp.ne.b32 p, {$r4}, 0; "
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [{$r0}], {$r1}, {$r2}, {$r3}, p; }",
        [d_tmem, a_desc, b_desc, Int32(idesc), Int32(acc)],
    )


def umma_commit(mbar_addr):
    ptx(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [{$r0}];",
        [mbar_addr],
    )


def tmem_ld(taddr, n):
    regs = ", ".join("{$w%d}" % i for i in range(n))
    out = ptx(
        "tcgen05.ld.sync.aligned.32x32b.x%d.b32 {%s}, [{$r0}];" % (n, regs),
        [taddr],
        [Float32] * n,
    )
    return list(out) if n > 1 else [out]


def tmem_ld_wait():
    ptx("tcgen05.wait::ld.sync.aligned;")


def tmem_st(taddr, vals):
    n = len(vals)
    regs = ", ".join("{$r%d}" % (i + 1) for i in range(n))
    ptx(
        "tcgen05.st.sync.aligned.32x32b.x%d.b32 [{$r0}], {%s};" % (n, regs),
        [taddr] + [Float32(v) for v in vals],
    )


def tmem_st_wait():
    ptx("tcgen05.wait::st.sync.aligned;")


def smem_desc(addr, lbo, sbo, swz):
    """tcgen05 SMEM matrix descriptor: start >> 4 [0:14), LBO >> 4 [16:30), SBO >> 4 [32:46), version 1 [46:48),
    base offset 0, swizzle [61:64) (0 none, 2 = 128B, 4 = 64B, 6 = 32B)."""
    lo = ((addr & Int32(0x3FFFF)) >> 4) | Int32((lbo >> 4) << 16)
    hi = (sbo >> 4) | (1 << 14) | (swz << 29)
    return (Int64(hi) << 32) | (Int64(lo) & Int64(0xFFFFFFFF))


def idesc_f8(m, n, a_mn, b_mn):
    """kind::f8f6f4 instruction descriptor: F32 accumulate, E4M3 x E4M3."""
    d = 1 << 4  # c_format F32
    d |= (a_mn & 1) << 15
    d |= (b_mn & 1) << 16
    d |= ((n >> 3) & 0x3F) << 17
    d |= ((m >> 4) & 0x1F) << 24
    return d


# TMA / async copies ------------------------------------------------------------------------------------------------


def tma_load_2d(dst, tmap_addr, c0, c1, mbar):
    ptx(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[{$r0}], [{$r1}, {{$r2}, {$r3}}], [{$r4}];",
        [dst, tmap_addr, Int32(c0), Int32(c1), mbar],
    )


def bulk_g2s(dst, src, nbytes, mbar):
    ptx(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",
        [dst, src, Int32(nbytes), mbar],
    )


def prefetch_tmap(tmap_addr):
    ptx("prefetch.tensormap [{$r0}];", [tmap_addr])


def cp_async16(dst, src, nbytes):
    ptx(
        "cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};",
        [dst, src, Int32(nbytes)],
    )


def cp_async_arrive_noinc(mbar):
    ptx("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{$r0}];", [mbar])


def ld_global_cg_v4f32(gaddr):
    return ptx(
        "ld.global.cg.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        [gaddr],
        [Float32] * 4,
    )


def st_global_bf16x2_split(ga, gb, packed):
    ptx(
        "{ .reg .b16 a, b; mov.b32 {a, b}, {$r2}; st.global.b16 [{$r0}], a; st.global.b16 [{$r1}], b; }",
        [ga, gb, packed],
    )


def st_global_v4f32(gaddr, a, b, c, d):
    ptx(
        "st.global.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        [gaddr, Float32(a), Float32(b), Float32(c), Float32(d)],
    )


def prefetch_line_l2(gaddr):
    ptx("prefetch.global.L2 [{$r0}];", [gaddr])


# ------------------------------------------------------------------------------------------------------------------


def warp_transpose_reduce(vals, lane, op):
    v = list(vals)
    c = len(v)
    off = 16
    while c > 1 and off >= 1:
        half = c // 2
        upper = (lane & off) != 0
        nv = []
        for i in range(half):
            send = cutlass.select_(upper, v[i], v[i + half])
            keep = cutlass.select_(upper, v[i + half], v[i])
            nv.append(op(keep, shfl_bfly(send, off)))
        v = nv
        c = half
        off //= 2
    while off >= 1:
        v = [op(v[0], shfl_bfly(v[0], off))]
        off //= 2
    return v


def store_reduced(red_base, qd, lane, v, n):
    """Lane-owned reduced values -> red[qd][h] (64 f32 per warp row)."""
    if n >= 32:
        for i in range(n // 32):
            st_shared_f32(red_base + (qd * 64 + lane * (n // 32) + i) * 4, v[i])
    else:
        pred = (lane % (32 // n)) == 0
        addr = red_base + (qd * 64 + lane // (32 // n)) * 4
        ptx(
            "{ .reg .pred p; setp.ne.b32 p, {$r2}, 0; @p st.shared.f32 [{$r0}], {$r1}; }",
            [addr, Float32(v[0]), Int32(pred)],
        )


def load_f32_list(addr0, n):
    out = []
    for c4 in range(n // 4):
        out += list(ld_shared_v4f32(addr0 + c4 * 16))
    return out


def tree_max(vals):
    v = list(vals)
    while len(v) > 1:
        nv = [fmax(v[2 * i], v[2 * i + 1]) for i in range(len(v) // 2)]
        if len(v) % 2:
            nv.append(v[-1])
        v = nv
    return v[0]


class KmlaDecode:
    """The kernel for ``heads`` query heads and ``splits`` KV splits a row."""

    def __init__(self, heads, splits):
        self.L = Layout(heads, splits)

    @cute.jit
    def __call__(
        self,
        kv: cute.Tensor,
        q: cute.Tensor,
        idx: cute.Tensor,
        out: cute.Tensor,
        ws: cute.Tensor,
        scale_log2: Float32,
        out_scale: Float32,
        stream: cuda.CUstream,
    ):
        L = self.L
        nrows = kv.shape[0]
        qrows = q.shape[0]
        R = idx.shape[0]
        kv_nope = cute.make_tensor(
            kv.iterator, cute.make_layout((D_NOPE, nrows), stride=(1, D_QK))
        )
        q_nope = cute.make_tensor(
            q.iterator, cute.make_layout((D_NOPE, qrows), stride=(1, D_QK))
        )
        q_rope = cute.make_tensor(
            q.iterator + D_NOPE, cute.make_layout((D_ROPE, qrows), stride=(1, D_QK))
        )
        o2d = cute.make_tensor(
            out.iterator, cute.make_layout((512, qrows), stride=(1, 512))
        )
        t_q = create_tensor_map_tiled_from_view(
            q_nope, box_dims=(128, L.N), swizzle=TensorMapSwizzle.s128b
        )
        t_qr = create_tensor_map_tiled_from_view(
            q_rope, box_dims=(64, L.N), swizzle=TensorMapSwizzle.s64b
        )
        t_o = create_tensor_map_tiled_from_view(
            o2d, box_dims=(min(L.DPC, 256), L.N), swizzle=TensorMapSwizzle.none
        )
        # Launched without PDL: the kernel's griddepcontrol instructions are no-ops.
        self.kernel(
            kv_nope, t_q, t_qr, t_o, out, idx, ws, scale_log2, out_scale
        ).launch(
            grid=[L.S, R, 1],
            block=[L.THREADS, 1, 1],
            cluster=[L.S, 1, 1],
            smem=L.smem_bytes,
            stream=stream,
            use_pdl=False,
        )

    @cute.kernel
    def kernel(
        self,
        kv: cute.Tensor,
        t_q: cutlass.GridConstant[TensorMap],
        t_qr: cutlass.GridConstant[TensorMap],
        t_o: cutlass.GridConstant[TensorMap],
        t_o_out: cute.Tensor,
        idx: cute.Tensor,
        ws: cute.Tensor,
        scale_log2: Float32,
        out_scale: Float32,
    ):
        L = self.L
        N = L.N
        S = L.S
        T = L.T
        HPT = L.HPT
        DPC = L.DPC
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        split = cute.arch.block_idx()[0]
        row = cute.arch.block_idx()[1]

        base_ptr = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        sbase = (base_ptr.toint() + Int32(1023)) & Int32(-1024)
        s_q = sbase + L.off_q
        s_kv = sbase + L.off_kv
        s_p = sbase + L.off_p
        s_idx = sbase + L.off_idx
        s_red = sbase + L.off_red
        s_m = sbase + L.off_m
        s_nm = sbase + L.off_nm
        s_alpha = sbase + L.off_alpha
        s_fac = sbase + L.off_fac
        s_stats = sbase + L.off_stats
        s_mb = sbase + L.off_mb
        s_tslot = sbase + L.off_tslot

        kv_base = kv.iterator.toint()
        idx_base = idx.iterator.toint()
        a_q = t_q.get_ptr().toint()
        a_qr = t_qr.get_ptr().toint()
        a_o = t_o.get_ptr().toint()

        # ---------------- setup (before the PDL wait) ----------------
        if warp == L.W_MMA:
            if lane == 0:
                mbar_init(s_mb + MB_Q * 8, 1)
                mbar_init(s_mb + MB_IDX * 8, 1)
                for st in cutlass.range_constexpr(NUM_STAGES):
                    mbar_init(s_mb + (MB_KV_FULL + st) * 8, 32 * L.NPROD)
                    mbar_init(s_mb + (MB_KV_EMPTY + st) * 8, 1)
                    mbar_init(s_mb + (MB_S_FULL + st) * 8, 1)
                    mbar_init(s_mb + (MB_S_EMPTY + st) * 8, L.SM_THREADS)
                    mbar_init(s_mb + (MB_P_FULL + st) * 8, L.SM_THREADS)
                    mbar_init(s_mb + (MB_P_EMPTY + st) * 8, 1)
                mbar_init(s_mb + MB_O_FULL * 8, 1)
                mbar_init(s_mb + MB_RECV * 8, 1)
                mbar_init(s_mb + MB_SEED * 8, N)
                fence_mbar_init()
                prefetch_tmap(a_q)
                prefetch_tmap(a_qr)
                prefetch_tmap(a_o)
            tmem_alloc(s_tslot, L.tmem_cols)
        if warp < L.NSM:
            # running max state per head: m = M_INIT (finite: the first valid P overflows to inf -> exceed path)
            if warp < 2:
                st_shared_f32(s_m + (warp * 32 + lane) * 4, Float32(M_INIT))
                st_shared_f32(
                    s_nm + (warp * 32 + lane) * 4,
                    Float32(BIAS - M_INIT),
                )
        if cutlass.const_expr(L.S > 1):
            cluster_arrive()  # phase 0
        tc_fence_before()
        named_bar(15, L.THREADS)
        tc_fence_after()
        tbase = ld_shared_u32(s_tslot)
        cute.arch.griddepcontrol_wait()
        row_idx = idx_base + Int64(row) * Int64(idx.layout.stride[0]) * 4

        if warp >= L.W_PROD and warp < L.W_MMA:
            # ---------------- producers: LSU gather, one key per nope warp-instruction ----------------
            cute.arch.setmaxregister_decrease(L.REG_LOW)
            pw = warp - L.W_PROD
            if pw == 0:
                if lane == 0:
                    mbar_arrive_tx(s_mb + MB_IDX * 8, L.idx_bytes)
                    # interleaved splits: tile t of this CTA = global tile t * S + split (every CTA starts with
                    # one of the S highest-ranked tiles of the score-ordered top-k list: fewer lazy-max events)
                    for t in cutlass.range_constexpr(T):
                        bulk_g2s(
                            s_idx + t * (TILE * 4),
                            row_idx + Int64((t * S + split) * TILE) * 4,
                            TILE * 4,
                            s_mb + MB_IDX * 8,
                        )
                    mbar_arrive_tx(s_mb + MB_Q * 8, N * D_QK)
                    for sl in cutlass.range_constexpr(4):
                        tma_load_2d(
                            s_q + sl * L.q_slab, a_q, sl * 128, row * N, s_mb + MB_Q * 8
                        )
                    tma_load_2d(s_q + 4 * L.q_slab, a_qr, 0, row * N, s_mb + MB_Q * 8)
            # per-lane constants
            kvl = kv_base + Int64(lane * 16)
            kvr = kv_base + Int64(D_NOPE + (lane & 3) * 16)
            ED = []
            for r in cutlass.range_constexpr(8):
                ED.append(Int32(r * 128) + (lane >> 3) * SLAB + (((lane & 7) ^ r) << 4))
            kr = lane >> 2
            DR = Int32(4 * SLAB) + kr * 64 + (((lane & 3) ^ ((kr >> 1) & 3)) << 4)
            # prefetch lanes: key (lane & 7) of a group, lines (lane >> 3) [and 4 for lanes 0..7]
            pf_off = Int64((lane >> 3) * 128)
            mbar_wait(s_mb + MB_IDX * 8, 0)
            for j in cutlass.range(0, T, 1, unroll=1):
                st = j & 1
                if j >= NUM_STAGES:
                    mbar_wait(s_mb + (MB_KV_EMPTY + st) * 8, ((j >> 1) - 1) & 1)
                stage = s_kv + st * KV_STAGE
                for gi in cutlass.range_constexpr(L.GPW):
                    g = pw + Int32(gi * L.NPROD)
                    if g < L.NG:
                        ia = ld_shared_v4s32(s_idx + (j * TILE + g * 8) * 4)
                        ib = ld_shared_v4s32(s_idx + (j * TILE + g * 8 + 4) * 4)
                        ir = ld_shared_u32(s_idx + (j * TILE + g * 8 + kr) * 4)
                        gb = stage + g * 1024
                        for r in cutlass.range_constexpr(8):
                            ix = ia[r] if r < 4 else ib[r - 4]
                            ok = ix >= 0
                            src = kvl + Int64(
                                cutlass.select_(ok, ix, Int32(0))
                            ) * Int64(D_QK)
                            cp_async16(
                                gb + ED[r],
                                src,
                                cutlass.select_(ok, Int32(16), Int32(0)),
                            )
                        okr = ir >= 0
                        srcr = kvr + Int64(cutlass.select_(okr, ir, Int32(0))) * Int64(
                            D_QK
                        )
                        cp_async16(
                            stage + g * 512 + DR,
                            srcr,
                            cutlass.select_(okr, Int32(16), Int32(0)),
                        )
                cp_async_arrive_noinc(s_mb + (MB_KV_FULL + st) * 8)
                # idle window (waiting for PV(j-1)): prefetch the next pair into L2
                if (j & 1) == 1:
                    for dj in cutlass.range_constexpr(2):
                        jn = j + 1 + dj
                        if jn < T:
                            for gi in cutlass.range_constexpr(L.GPW):
                                g = pw + Int32(gi * L.NPROD)
                                if g < L.NG:
                                    ip = ld_shared_u32(
                                        s_idx + (jn * TILE + g * 8 + (lane & 7)) * 4
                                    )
                                    if ip >= 0:
                                        pa = kv_base + Int64(ip) * Int64(D_QK)
                                        prefetch_line_l2(pa + pf_off)
                                        if lane < 8:
                                            prefetch_line_l2(pa + Int64(512))
            if cutlass.const_expr(S > 1):
                cluster_wait()
                cluster_arrive()
                cluster_wait()
        elif warp == L.W_MMA:
            # ---------------- MMA issuer: QK(2i), QK(2i+1), PV(2i), PV(2i+1) ----------------
            cute.arch.setmaxregister_decrease(L.REG_LOW)
            id_qk = idesc_f8(128, N, 0, 0)
            id_pv = idesc_f8(128, N, 1, 1)
            dq = smem_desc(s_q, 16, 1024, 2)
            dqr = smem_desc(s_q + 4 * L.q_slab, 16, 512, 4)
            mbar_wait(s_mb + MB_Q * 8, 0)
            for i in cutlass.range(0, T // 2, 1, unroll=1):
                for u in cutlass.range_constexpr(2):
                    j = 2 * i + u
                    st = u
                    mbar_wait(s_mb + (MB_KV_FULL + st) * 8, i & 1)
                    if i >= 1:
                        mbar_wait(s_mb + (MB_S_EMPTY + st) * 8, (i - 1) & 1)
                    fence_async_smem()
                    tc_fence_after()
                    if lane == 0:
                        dk = smem_desc(s_kv + st * KV_STAGE, 16, 1024, 2)
                        dkr = smem_desc(s_kv + st * KV_STAGE + 4 * SLAB, 16, 512, 4)
                        d_s = tbase + Int32(L.tm_s + st * N)
                        for sl in cutlass.range_constexpr(4):
                            for k in cutlass.range_constexpr(4):
                                umma_f8(
                                    d_s,
                                    dk + Int64((sl * SLAB + k * 32) >> 4),
                                    dq + Int64((sl * L.q_slab + k * 32) >> 4),
                                    id_qk,
                                    1 if (sl + k) > 0 else 0,
                                )
                        for k in cutlass.range_constexpr(2):
                            umma_f8(
                                d_s,
                                dkr + Int64((k * 32) >> 4),
                                dqr + Int64((k * 32) >> 4),
                                id_qk,
                                1,
                            )
                        umma_commit(s_mb + (MB_S_FULL + st) * 8)
                for u in cutlass.range_constexpr(2):
                    jp = 2 * i + u
                    stp = u
                    mbar_wait(s_mb + (MB_P_FULL + stp) * 8, i & 1)
                    tc_fence_after()
                    if lane == 0:
                        dv = smem_desc(s_kv + stp * KV_STAGE, SLAB, 1024, 2)
                        if cutlass.const_expr(N == 16):
                            dp = smem_desc(s_p + stp * L.p_bytes, 128, 128, 0)
                        else:
                            dp = smem_desc(s_p + stp * L.p_bytes, 8192, 8 * N, L.p_swz)
                        for blk in cutlass.range_constexpr(4):
                            d_o = tbase + Int32(L.tm_o + blk * N)
                            for k in cutlass.range_constexpr(4):
                                pstep = (k * 512) if N == 16 else (k * 32 * N)
                                acc = Int32(1) if (u + k) > 0 else Int32(i > 0)
                                umma_f8(
                                    d_o,
                                    dv + Int64((blk * SLAB + k * 4096) >> 4),
                                    dp + Int64(pstep >> 4),
                                    id_pv,
                                    acc,
                                )
                        umma_commit(s_mb + (MB_KV_EMPTY + stp) * 8)
                        umma_commit(s_mb + (MB_P_EMPTY + stp) * 8)
                        if cutlass.const_expr(u == 1):
                            if i == T // 2 - 1:
                                umma_commit(s_mb + MB_O_FULL * 8)
            cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(S > 1):
                cluster_wait()
                cluster_arrive()
                cluster_wait()
        else:
            # ---------------- softmax / merge ----------------
            cute.arch.setmaxregister_increase(L.REG_HIGH)
            qd = warp % 4
            cg = warp // 4  # column group
            h0 = cg * HPT
            gt = qd * 32 + lane  # group-local thread = key within tile
            key = gt
            bar_g = 1 + cg
            red = s_red + cg * (4 * 64 * 4)
            lane_off = Int32(qd * 32) << 16
            mbar_wait(s_mb + MB_IDX * 8, 0)
            lsum = [Float32(0.0)] * HPT
            # the other splits start from split 0's tile-0 max - SEED_D
            SEED = L.S > 1
            s_seed = sbase + L.off_seed
            s_flg = (
                sbase + L.off_flag + cg * 8
            )  # [moved-head mask, huge-jump mask] of this group
            TAU_X = LOG2_448 - BIAS  # m update threshold (log2)
            P_THR = 448.0  # event when P exceeds it
            for j in cutlass.range(0, T, 1, unroll=1):
                st = j & 1
                mbar_wait(s_mb + (MB_S_FULL + st) * 8, (j >> 1) & 1)
                tc_fence_after()
                s_raw = tmem_ld(tbase + lane_off + Int32(L.tm_s) + st * N + h0, HPT)
                tmem_ld_wait()
                tc_fence_before()
                mbar_arrive(s_mb + (MB_S_EMPTY + st) * 8)
                vf = Int32(ld_shared_u32(s_idx + (j * TILE + key) * 4) >= 0)
                nm = load_f32_list(s_nm + h0 * 4, HPT)
                p = [p_of(s_raw[i], scale_log2, nm[i], vf) for i in range(HPT)]
                pm = tree_max(p)
                exc = bar_red_or(bar_g, 128, Int32(pm > Float32(P_THR)) | Int32(j == 0))
                if exc != 0:
                    # max update: true tile max per head (masked), m' = tmax where it exceeds m + TAU_X
                    xm = [
                        cutlass.select_(vf != 0, x * scale_log2, Float32(-math.inf))
                        for x in s_raw
                    ]
                    v = warp_transpose_reduce(xm, lane, fmax)
                    store_reduced(red, qd, lane, v, HPT)
                    named_bar(bar_g, 128)
                    if cutlass.const_expr(SEED):
                        if (j == 0) & (split == 0):
                            cluster_wait()  # phase 0 (moved here from the epilogue): peers' mbarriers are initialized
                    # one lane per head: the new max, alpha, and the group's masks of moved heads and huge jumps
                    if qd == 0:
                        act = Int32(lane < HPT)
                        hl = cutlass.select_(lane < HPT, lane, Int32(0))
                        h = h0 + hl
                        tmax = fmax(
                            fmax(
                                ld_shared_f32(red + hl * 4),
                                ld_shared_f32(red + (64 + hl) * 4),
                            ),
                            fmax(
                                ld_shared_f32(red + (128 + hl) * 4),
                                ld_shared_f32(red + (192 + hl) * 4),
                            ),
                        )
                        mo = ld_shared_f32(s_m + h * 4)
                        if cutlass.const_expr(SEED):
                            if j == 0:
                                if split == 0:
                                    # publish (tile-0 max - D) of the global top tile to every peer split
                                    for c2 in cutlass.range_constexpr(1, S):
                                        st_cluster_f32_if(
                                            mapa(s_seed + h * 4, c2),
                                            tmax - Float32(SEED_D),
                                            act,
                                        )
                                        mbar_arrive_remote_if(
                                            mapa(s_mb + MB_SEED * 8, c2), act
                                        )
                                else:
                                    if lane < HPT:
                                        mbar_wait_cluster(s_mb + MB_SEED * 8, 0)
                                        mo = fmax(mo, ld_shared_f32(s_seed + h * 4))
                        upd = act * Int32(tmax > mo + Float32(TAU_X))
                        # P_old = 2^(x - mo + BIAS) overflows FP32 when mo is still -1e30 or the jump is huge
                        big = upd * Int32((tmax - mo) > Float32(100.0))
                        mn = cutlass.select_(upd != 0, tmax, mo)
                        st_shared_f32_if(s_m + h * 4, mn, act)
                        st_shared_f32_if(s_nm + h * 4, Float32(BIAS) - mn, act)
                        st_shared_f32_if(
                            s_alpha + h * 4,
                            cutlass.select_(upd != 0, ex2(mo - mn), Float32(1.0)),
                            act,
                        )
                        mkm = ballot(upd)
                        bgm = ballot(big)
                        st_shared_u32_if(s_flg, mkm, Int32(lane == 0))
                        st_shared_u32_if(s_flg + 4, bgm, Int32(lane == 0))
                    named_bar(bar_g, 128)
                    mask = ld_shared_u32(s_flg)
                    if (ld_shared_u32(s_flg + 4) == 0) & (j > 0):
                        # P' = P * alpha (alpha = 1 for the heads that did not move)
                        pn = []
                        for c4 in cutlass.range_constexpr(HPT // 4):
                            a4 = ld_shared_v4f32(s_alpha + h0 * 4 + c4 * 16)
                            for i in cutlass.range_constexpr(4):
                                pn.append(p[4 * c4 + i] * a4[i])
                        p = pn
                    else:
                        pn = []
                        for c4 in cutlass.range_constexpr(HPT // 4):
                            n4 = ld_shared_v4f32(s_nm + h0 * 4 + c4 * 16)
                            for i in cutlass.range_constexpr(4):
                                pn.append(
                                    p_of(s_raw[4 * c4 + i], scale_log2, n4[i], vf)
                                )
                        p = pn
                    ln = []
                    for c4 in cutlass.range_constexpr(HPT // 4):
                        a4 = ld_shared_v4f32(s_alpha + h0 * 4 + c4 * 16)
                        for i in cutlass.range_constexpr(4):
                            ln.append(lsum[4 * c4 + i] * a4[i])
                    lsum = ln
                    # O rescale of the 8-head column chunks holding a moved head only (4 blocks per round trip)
                    if (j > 0) & (mask != 0):
                        mbar_wait(
                            s_mb + (MB_P_EMPTY + ((j - 1) & 1)) * 8,
                            ((j - 1) >> 1) & 1,
                        )
                        tc_fence_after()
                        for sc in cutlass.range_constexpr(HPT // 8):
                            if (mask >> Int32(8 * sc)) & Int32(0xFF) != 0:
                                o = []
                                for blk in cutlass.range_constexpr(4):
                                    o += tmem_ld(
                                        tbase
                                        + lane_off
                                        + Int32(L.tm_o + blk * N)
                                        + h0
                                        + 8 * sc,
                                        8,
                                    )
                                tmem_ld_wait()
                                a8 = load_f32_list(s_alpha + (h0 + 8 * sc) * 4, 8)
                                for blk in cutlass.range_constexpr(4):
                                    tmem_st(
                                        tbase
                                        + lane_off
                                        + Int32(L.tm_o + blk * N)
                                        + h0
                                        + 8 * sc,
                                        [o[8 * blk + i] * a8[i] for i in range(8)],
                                    )
                        tmem_st_wait()
                words = [
                    cvt_e4m3x4(p[4 * c], p[4 * c + 1], p[4 * c + 2], p[4 * c + 3])
                    for c in range(HPT // 4)
                ]
                # Row sum of the E4M3 P the PV product reads, so the output weights sum to 1.
                pq = [v for c in range(HPT // 4) for v in e4m3x4_to_f32x4(words[c])]
                lsum = [lsum[i] + pq[i] for i in range(HPT)]
                if j >= 2:
                    mbar_wait(s_mb + (MB_P_EMPTY + st) * 8, ((j >> 1) - 1) & 1)
                pb = s_p + st * L.p_bytes
                if cutlass.const_expr(N == 16):
                    st_shared_v4u32(
                        pb + (key // 8) * 128 + (key % 8) * 16,
                        words[0],
                        words[1],
                        words[2],
                        words[3],
                    )
                else:
                    rr = key % 8
                    for c4 in cutlass.range_constexpr(HPT // 16):
                        cc = cg * (HPT // 16) + c4
                        if cutlass.const_expr(N == 64):
                            chunk = Int32(cc) ^ ((rr >> 1) & 3)
                        else:
                            chunk = Int32(cc) ^ ((rr >> 2) & 1)
                        st_shared_v4u32(
                            pb + (key // 8) * (8 * N) + rr * N + chunk * 16,
                            words[4 * c4],
                            words[4 * c4 + 1],
                            words[4 * c4 + 2],
                            words[4 * c4 + 3],
                        )
                fence_async_smem()
                tc_fence_before()
                mbar_arrive(s_mb + (MB_P_FULL + st) * 8)
            # ---- epilogue: row sums, stats via DSMEM, peer partials via an L2 workspace, final output ----
            v = warp_transpose_reduce(lsum, lane, lambda a, b: a + b)
            store_reduced(red, qd, lane, v, HPT)
            named_bar(bar_g, 128)
            if cutlass.const_expr(S > 1):
                # phase 0: every peer started (its stats region is ours to write); split 0 waited
                # at tile 0, before it seeded the peers
                if split != 0:
                    cluster_wait()
            if gt < HPT:
                h = h0 + gt
                lh = (
                    ld_shared_f32(red + gt * 4) + ld_shared_f32(red + (64 + gt) * 4)
                ) + (
                    ld_shared_f32(red + (128 + gt) * 4)
                    + ld_shared_f32(red + (192 + gt) * 4)
                )
                mh = ld_shared_f32(s_m + h * 4)
                if cutlass.const_expr(S > 1):
                    for c2 in cutlass.range_constexpr(S):
                        ra = mapa(s_stats + (split * 64 + h) * 8, c2)
                        st_cluster_f32(ra, mh)
                        st_cluster_f32(ra + 4, lh)
                else:
                    st_shared_f32(s_stats + h * 8, mh)
                    st_shared_f32(s_stats + h * 8 + 4, lh)
            mbar_wait(s_mb + MB_O_FULL * 8, 0)
            tc_fence_after()
            ws_base = ws.iterator.toint()
            if cutlass.const_expr(S > 1):
                for blk in cutlass.range_constexpr(4):
                    dim = Int32(blk * 128) + key
                    owner = dim // DPC
                    if owner != split:
                        o = tmem_ld(
                            tbase + lane_off + Int32(L.tm_o + blk * N) + h0, HPT
                        )
                        tmem_ld_wait()
                        slot = cutlass.select_(split < owner, split, split - 1)
                        wa = (
                            ws_base
                            + (
                                Int64(((row * S + owner) * (S - 1) + slot) * N + h0)
                                * Int64(DPC)
                                + Int64(dim - owner * DPC) * 4
                            )
                            * 4
                        )
                        for c in cutlass.range_constexpr(HPT // 4):
                            st_global_v4f32(
                                wa + c * (DPC * 16),
                                o[4 * c],
                                o[4 * c + 1],
                                o[4 * c + 2],
                                o[4 * c + 3],
                            )
                cluster_arrive()
                cluster_wait()  # phase 1: peers' stats (DSMEM) and partials (global) visible
            else:
                named_bar(bar_g, 128)
            if gt < HPT:
                h = h0 + gt
                mm = Float32(-math.inf)
                for c2 in cutlass.range_constexpr(S):
                    mm = fmax(mm, ld_shared_f32(s_stats + (c2 * 64 + h) * 8))
                tot = Float32(0.0)
                for c2 in cutlass.range_constexpr(S):
                    w = ex2(ld_shared_f32(s_stats + (c2 * 64 + h) * 8) - mm)
                    tot = tot + w * ld_shared_f32(s_stats + (c2 * 64 + h) * 8 + 4)
                inv = cutlass.select_(
                    tot > Float32(0.0), rcp(tot) * out_scale, Float32(0.0)
                )
                for c2 in cutlass.range_constexpr(S):
                    w = ex2(ld_shared_f32(s_stats + (c2 * 64 + h) * 8) - mm)
                    st_shared_f32(s_fac + (c2 * 64 + h) * 4, w * inv)
            named_bar(bar_g, 128)
            out_base = t_o_out.iterator.toint()
            fo = load_f32_list(s_fac + (split * 64 + h0) * 4, HPT)
            for blk in cutlass.range_constexpr(4):
                dim = Int32(blk * 128) + key
                owner = dim // DPC
                if owner == split:
                    dl = dim - split * DPC
                    pv = []
                    for sl in cutlass.range_constexpr(S - 1):
                        wa = (
                            ws_base
                            + (
                                Int64(((row * S + split) * (S - 1) + sl) * N + h0)
                                * Int64(DPC)
                                + Int64(dl) * 4
                            )
                            * 4
                        )
                        for c in cutlass.range_constexpr(HPT // 4):
                            pv += list(ld_global_cg_v4f32(wa + c * (DPC * 16)))
                    o = tmem_ld(tbase + lane_off + Int32(L.tm_o + blk * N) + h0, HPT)
                    tmem_ld_wait()
                    acc = [o[i] * fo[i] for i in range(HPT)]
                    for sl in cutlass.range_constexpr(S - 1):
                        c2 = Int32(sl) + Int32(Int32(sl) >= split)
                        fp = load_f32_list(s_fac + (c2 * 64 + h0) * 4, HPT)
                        acc = [acc[i] + pv[sl * HPT + i] * fp[i] for i in range(HPT)]
                    ob = out_base + (Int64(row * N + h0) * Int64(512) + Int64(dim)) * 2
                    for i2 in cutlass.range_constexpr(HPT // 2):
                        pk = cvt_bf16x2(acc[2 * i2], acc[2 * i2 + 1])
                        st_global_bf16x2_split(
                            ob + (2 * i2) * 1024, ob + (2 * i2 + 1) * 1024, pk
                        )
        tc_fence_before()
        named_bar(15, L.THREADS)
        if warp == L.W_MMA:
            tc_fence_after()
            tmem_dealloc(tbase, L.tmem_cols)


# ---------------------------------------------------------------------------------------------------------------
# Build and launch
# ---------------------------------------------------------------------------------------------------------------

#: Query heads per row the kernel layout supports (``Layout``).
SUPPORTED_HEADS = (16, 32, 64)
#: Keys per row: the top-k width.
TOPK = 2048
#: KV splits per row the kernel layout supports: 16 tiles of 128 keys, an even count per split.
SPLITS = (1, 2, 4, 8)

# (device index, heads, splits) -> the compiled kernel
_COMPILED: dict = {}


def workspace_numel(rows: int, heads: int, splits: int) -> int:
    """FP32 elements of the split-merge workspace for up to ``rows`` rows: per row and
    owner split, the S - 1 other splits' partials of the owner's 512 / S dims."""
    return max(1, rows * splits * max(splits - 1, 1) * (D_NOPE // splits) * heads)


def _check(q, kv_rows, indices, out, workspace, splits) -> None:
    """Raise ValueError unless the operands have the layouts the kernel addresses."""
    rows = q.shape[0]
    heads = q.shape[1] if q.dim() == 3 else -1
    why = []
    if q.dtype != torch.float8_e4m3fn or q.dim() != 3 or q.shape[2] != D_QK:
        why.append(f"q {tuple(q.shape)} {q.dtype} (needs [rows, heads, {D_QK}] E4M3)")
    elif heads not in SUPPORTED_HEADS or not q.is_contiguous():
        why.append(f"q heads {heads}, contiguous {q.is_contiguous()}")
    if (
        kv_rows.dim() != 2
        or kv_rows.shape[1] != D_QK
        or kv_rows.stride() != (D_QK, 1)
        or kv_rows.element_size() != 1
    ):
        why.append(
            f"kv rows {tuple(kv_rows.shape)} stride {kv_rows.stride()} (needs "
            f"contiguous [slots, {D_QK}] bytes)"
        )
    if (
        indices.dtype != torch.int32
        or tuple(indices.shape) != (rows, TOPK)
        or indices.stride(1) != 1
        or indices.stride(0) % 4
    ):
        why.append(
            f"indices {tuple(indices.shape)} {indices.dtype} stride {indices.stride()} "
            f"(needs [{rows}, {TOPK}] int32, unit column stride, row stride a multiple "
            "of 4)"
        )
    if (
        out.dtype != torch.bfloat16
        or tuple(out.shape) != (rows, heads, D_NOPE)
        or not out.is_contiguous()
    ):
        why.append(
            f"out {tuple(out.shape)} {out.dtype} (needs contiguous [{rows}, {heads}, "
            f"{D_NOPE}] BF16)"
        )
    if splits not in SPLITS:
        why.append(f"{splits} splits (supported: {SPLITS})")
    elif (
        workspace.dtype != torch.float32
        or not workspace.is_contiguous()
        or workspace.numel() < workspace_numel(rows, max(heads, 0), splits)
    ):
        why.append(
            f"workspace {workspace.numel()} {workspace.dtype} (needs "
            f"{workspace_numel(rows, max(heads, 0), splits)} contiguous FP32)"
        )
    unaligned = [
        name
        for name, t in (
            ("q", q),
            ("kv rows", kv_rows),
            ("indices", indices),
            ("out", out),
            ("workspace", workspace),
        )
        if t.data_ptr() % 16
    ]
    if unaligned:
        why.append(f"not 16-byte aligned: {unaligned}")
    if why:
        raise ValueError("kmla sparse MLA decode: " + "; ".join(why))


def _arguments(q, kv_rows, indices, out, workspace, sm_scale_log2, out_scale):
    from cutlass.cute.runtime import from_dlpack

    rows, heads = q.shape[0], q.shape[1]
    q_u8 = q.view(torch.uint8).reshape(rows * heads, D_QK)
    kv_u8 = kv_rows.view(torch.uint8)
    return (
        from_dlpack(kv_u8, assumed_align=16).mark_layout_dynamic(leading_dim=1),
        from_dlpack(q_u8, assumed_align=16).mark_layout_dynamic(leading_dim=1),
        from_dlpack(indices, assumed_align=16).mark_layout_dynamic(leading_dim=1),
        from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=2),
        # dynamic: one compiled kernel serves every workspace size (the kernel reads its
        # base address only)
        from_dlpack(workspace, assumed_align=16).mark_layout_dynamic(leading_dim=0),
        Float32(sm_scale_log2),
        Float32(out_scale),
        cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream),
    )


def is_compiled(device_index: int, heads: int, splits: int) -> bool:
    """Whether ``compile_decode`` compiled this variant."""
    return (device_index, heads, splits) in _COMPILED


def compile_decode(device_index: int, heads: int, splits: int) -> None:
    """Compile the kernel for ``heads`` query heads and ``splits`` KV splits a row (once
    per variant), and launch it once on a row without keys, so that no step compiles or
    loads a module. Runs at build; raises under CUDA graph capture."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "kmla sparse MLA decode: compiling under CUDA graph capture (compile at build)"
        )
    if heads not in SUPPORTED_HEADS or splits not in SPLITS:
        raise ValueError(
            f"kmla sparse MLA decode: {heads} heads, {splits} splits (supported: heads "
            f"{SUPPORTED_HEADS}, splits {SPLITS})"
        )
    key = (device_index, heads, splits)
    if key in _COMPILED:
        return
    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        q = torch.zeros((1, heads, D_QK), dtype=torch.float8_e4m3fn, device=device)
        kv = torch.zeros((64, D_QK), dtype=torch.float8_e4m3fn, device=device)
        idx = torch.full((1, TOPK), -1, dtype=torch.int32, device=device)
        out = torch.empty((1, heads, D_NOPE), dtype=torch.bfloat16, device=device)
        ws = torch.zeros(
            workspace_numel(1, heads, splits), dtype=torch.float32, device=device
        )
        _check(q, kv, idx, out, ws, splits)
        args = _arguments(q, kv, idx, out, ws, 1.0, 1.0)
        # Through SGLang's persistent CuTe cache, keyed by the kernel class and its
        # constants; the device only keys the in-process table.
        from sgl_nvidia_mega.glm5_3.runtime.compile import compile_cached

        kernel = KmlaDecode(heads, splits)
        compiled = compile_cached(
            kernel,
            {"heads": heads, "splits": splits},
            lambda: cute.compile(kernel, *args),
        )
        compiled(*args)
        torch.cuda.synchronize(device)
    _COMPILED[key] = compiled


def sparse_mla_decode(
    q: torch.Tensor,
    kv_rows: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    *,
    sm_scale_log2: float,
    out_scale: float,
    splits: int,
) -> None:
    """Sparse MLA decode of ``q``'s rows on the current stream; launches the variant
    ``compile_decode`` compiled and never compiles (raises without one).

    q: [rows, heads, 576] E4M3, contiguous (512 latent + 64 RoPE), heads in
    ``SUPPORTED_HEADS``. kv_rows: [slots, 576] E4M3 (or uint8) rows of the raw FP8 MLA
    cache, unscaled, contiguous. indices: [rows, 2048] int32, row stride a multiple of
    4; a KV slot per entry, -1 = no key. out: [rows, heads, 512] BF16, contiguous,
    written; a row without a valid key is written as zeros. workspace: FP32, at least
    ``workspace_numel(rows, heads, splits)`` elements, rewritten by every call.
    sm_scale_log2: softmax scale x log2(e); out_scale: output scale.
    """
    _check(q, kv_rows, indices, out, workspace, splits)
    compiled = _COMPILED.get((q.device.index, q.shape[1], splits))
    if compiled is None:
        raise RuntimeError(
            f"kmla sparse MLA decode is not compiled for {q.shape[1]} heads, {splits} "
            "splits (compile_decode)"
        )
    if q.shape[0] == 0:
        return
    compiled(*_arguments(q, kv_rows, indices, out, workspace, sm_scale_log2, out_scale))


__all__ = [
    "SPLITS",
    "SUPPORTED_HEADS",
    "TOPK",
    "compile_decode",
    "is_compiled",
    "sparse_mla_decode",
    "workspace_numel",
]
