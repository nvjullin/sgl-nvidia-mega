// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Expert-parallel MoE all-to-all for decode-sized batches by one-way pushes over symmetric memory.
//
// dispatch: every source rank stores, for each of its rows t < M (M = rows per source in this call, equal on
//   every rank), a record into slot [phase][src][t] of every EP rank's dispatch inbox: the header (routed-here
//   flag, expert ids, router weights) to every rank, the payload (an NVFP4 row and its block scales, or a BF16
//   row) only to the ranks holding one of the row's experts. Each rank polls its W x M slots and writes the
//   routed rows into [W * M] runner inputs (rows not routed here get expert ids -1), then clears the slots.
// combine: every rank stores the BF16 output row of each routed slot [src][t] into slot [phase][me][t] of
//   src's combine inbox; each source rank polls, for each of its rows, exactly the ranks its own routing
//   named, sums them in fp32 in rank order and writes [n, hidden] BF16.
//
// No barrier and no fence. Every 4 B word of a pushed vector is non-zero by construction, so a consumer knows
// a vector has arrived when none of its words is zero, and it restores zeros after reading (Lamport).
// Value-preserving remaps make every payload word non-zero: an all-zero NVFP4 word becomes one -0 nibble, an
// all-zero E4M3 scale word one 2^-9 scale (a zero scale only ever covers an all-zero block), an fp32 +0
// weight -0, an all-zero BF16 pair one -0. Header vectors also carry the round (word 0), and a consumer
// takes a header only from its own round. Rows a rank sends to itself are written locally.
//
// Round: the private EpochCounter's high half counts completed combines. Dispatch only reads it, the paired
// combine commits, so a dispatch and its combine use the same inbox half and the next pair the other half. A
// rank is at most one pair ahead of any other: every dispatch waits for a header from every rank.
//
// Routed dispatch (NVFP4): one extra CTA reads the expert ids of every header in the inbox while the other CTAs
// receive, and writes the CuTe DSL MoE's routing (moe_sort's outputs). With two readers the receive leaves the
// header vectors in place; the paired combine zeroes them after its PDL wait (the dispatch is complete by then),
// so the inbox half is all zero again before any rank's next dispatch into it.

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/ptx.cuh>

#include <tvm/ffi/extra/stl.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace moe_a2a_push {

using device::distributed::EpochCounter;
using vec_t = device::AlignedVector<uint32_t, 4>;  // 16 B

inline constexpr uint32_t kThreads = 256;
// Routing masks are uint32_t, one bit per rank.
inline constexpr uint32_t kMaxWorld = 32;

/// Dispatch record of one row; kFp4: NVFP4 row + linear E4M3 scales, else a BF16 row.
template <uint32_t kHidden, uint32_t kTopK, bool kFp4>
struct Layout {
  static_assert(kTopK == 8, "the header packs eight int16 expert ids and eight fp32 weights");
  static_assert(kHidden % 256 == 0, "NVFP4 row and its scale row must be whole 16 B vectors");
  // Header: word 0 of every vector is the round tag (vector 0 also carries the routed bit); vector 0 holds
  // expert ids 0-5, vector 1 ids 6-7 and weights 0-1, vectors 2 and 3 weights 2-4 and 5-7.
  static constexpr uint32_t kHeaderVecs = 4;
  static constexpr uint32_t kXBytes = kFp4 ? kHidden / 2 : kHidden * 2;  // per row
  static constexpr uint32_t kSfBytes = kFp4 ? kHidden / 16 : 0;          // one E4M3 scale per 16 elements
  static constexpr uint32_t kXVecs = kXBytes / 16;
  static constexpr uint32_t kFirstXVec = kHeaderVecs;
  static constexpr uint32_t kSfVecs = kSfBytes / 16;
  static constexpr uint32_t kFirstSfVec = kFirstXVec + kXVecs;
  static constexpr uint32_t kRecordVecs = kFirstSfVec + kSfVecs;
  static constexpr uint32_t kRecordBytes = kRecordVecs * 16;
  static constexpr uint32_t kXMarker = kFp4 ? 0x00000008u : 0x00008000u;  // E2M1 -0 nibble, BF16 -0
};

/// BF16 combine row.
template <uint32_t kHidden>
struct RowLayout {
  static constexpr uint32_t kRowVecs = kHidden * 2 / 16;
  static constexpr uint32_t kRowBytes = kRowVecs * 16;
};

/// Non-zero tag of a round; bit 0 is left for the routed flag of header vector 0.
SGL_DEVICE uint32_t round_tag(uint32_t round) {
  return 0x80000000u | ((round & 0x3FFFFFFFu) << 1);
}

SGL_DEVICE bool arrived(const vec_t& v) {
  return v[0] != 0 && v[1] != 0 && v[2] != 0 && v[3] != 0;
}

/// Bounded cross-GPU wait (fail-stop): a spin reads %globaltimer once every kWaitCheckSpins polls and executes
/// trap once kWaitTimeoutNs have passed since its first reading, so a peer that never publishes faults this rank
/// instead of hanging it; nothing past the wait runs, so no partial output is returned. kWaitTimeoutNs is the
/// Python constant dp.WAIT_TIMEOUT_NS (the spec checks it against SGLang's wait deadline; a unit test pins the two).
inline constexpr uint64_t kWaitTimeoutNs = 20000000000ull;
inline constexpr uint32_t kWaitCheckSpins = 1024;

struct WaitClock {
  uint64_t start = 0;
  uint32_t spins = 0;
  SGL_DEVICE void tick() {
    if ((++spins & (kWaitCheckSpins - 1)) != 0) return;
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (start == 0) {
      start = now;
    } else if (now - start > kWaitTimeoutNs) {
      __trap();
    }
  }
};

/// Spin until vector `vec_offset` at `base` has arrived and, when `tag` is non-zero, carries `tag` in word 0
/// (bit 0 ignored); bounded by WaitClock.
SGL_DEVICE void poll(vec_t& v, const void* base, int64_t vec_offset, uint32_t tag) {
  WaitClock clock;
  while (true) {
    device::ptx::ld_relaxed_16B(v, base, vec_offset);
    if (arrived(v) && (tag == 0 || (v[0] & ~1u) == tag)) return;
    clock.tick();
  }
}

/// `v` holds a first load of vector `vec_offset`; return at once if it has arrived, else spin (see `poll`).
/// Issuing a batch of first loads before settling each overlaps their latencies.
SGL_DEVICE void settle(vec_t& v, const void* base, int64_t vec_offset, uint32_t tag) {
  if (arrived(v) && (tag == 0 || (v[0] & ~1u) == tag)) return;
  poll(v, base, vec_offset, tag);
}

SGL_DEVICE vec_t zero_vec() {
  vec_t v;
  v.fill(0u);
  return v;
}

/// An all-zero word becomes `marker`, a bit pattern that decodes to the same value.
SGL_DEVICE void remap(vec_t& v, uint32_t marker) {
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    if (v[i] == 0) v[i] = marker;
  }
}

inline constexpr uint32_t kE4m3MinScale = 0x00000001u;  // first scale 2^-9; its block is all zero
inline constexpr uint32_t kF32NegZero = 0x80000000u;
inline constexpr uint32_t kBf16NegZero = 0x00008000u;

// NVFP4 quantization of BF16 rows, bit-identical to FlashInfer 0.7.4's fp4_quantize with linear scales (cute-dsl
// backend, fast math; flashinfer/cute_dsl/fp4_common.py and quantization/quantization_cute_dsl_utils.py,
// Apache-2.0): the same PTX for every rounding step. Per 16 elements: amax by max.bf16x2, scale
// e4m3(gs * (amax * rcp(6))), values e2m1(x * rcp(f32(scale) * rcp(gs))).

SGL_DEVICE float rcp_approx_ftz(float a) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

SGL_DEVICE uint32_t bf16x2_max(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

/// max.f32 of the two BF16 halves of `x`.
SGL_DEVICE float bf16x2_hmax_f32(uint32_t x) {
  float r;
  asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(__uint_as_float(x << 16)), "f"(__uint_as_float(x & 0xFFFF0000u)));
  return r;
}

SGL_DEVICE uint32_t f32_to_e4m3(float a) {
  uint32_t r;
  asm("{\n\t.reg .b16 fp8_pair;\n\t.reg .f32 zero;\n\tmov.f32 zero, 0f00000000;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 fp8_pair, zero, %1;\n\tcvt.u32.u16 %0, fp8_pair;\n\t}"
      : "=r"(r)
      : "f"(a));
  return r;
}

/// rcp(f32(e4m3 scale) * rcp(gs)), 0 for a zero scale.
SGL_DEVICE float nvfp4_output_scale(uint32_t fp8, float gs) {
  float r;
  asm("{\n\t.reg .pred p_zero;\n\t.reg .b16 fp8_pair;\n\t.reg .b32 h2_32;\n\t.reg .b16 h_lo, h_hi;\n\t"
      ".reg .f32 scale_f32, rcp_gs, product, result;\n\t"
      "cvt.u16.u32 fp8_pair, %1;\n\tcvt.rn.f16x2.e4m3x2 h2_32, fp8_pair;\n\tmov.b32 {h_lo, h_hi}, h2_32;\n\t"
      "cvt.f32.f16 scale_f32, h_lo;\n\trcp.approx.ftz.f32 rcp_gs, %2;\n\tmul.f32 product, scale_f32, rcp_gs;\n\t"
      "rcp.approx.ftz.f32 result, product;\n\tsetp.eq.f32 p_zero, scale_f32, 0f00000000;\n\t"
      "selp.f32 %0, 0f00000000, result, p_zero;\n\t}"
      : "=f"(r)
      : "r"(fp8), "f"(gs));
  return r;
}

/// Eight floats to eight E2M1 nibbles, element 0 in the low nibble. cvt .e2m1x2 needs a Blackwell target; the
/// quantizing dispatch refuses other targets on the host.
SGL_DEVICE uint32_t e2m1x8(const float* s) {
#if SGL_ARCH_BLACKWELL_OR_GREATER
  uint32_t r;
  asm("{\n\t.reg .b8 byte0, byte1, byte2, byte3;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n\tcvt.rn.satfinite.e2m1x2.f32 byte1, %4, %3;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 byte2, %6, %5;\n\tcvt.rn.satfinite.e2m1x2.f32 byte3, %8, %7;\n\t"
      "mov.b32 %0, {byte0, byte1, byte2, byte3};\n\t}"
      : "=r"(r)
      : "f"(s[0]), "f"(s[1]), "f"(s[2]), "f"(s[3]), "f"(s[4]), "f"(s[5]), "f"(s[6]), "f"(s[7]));
  return r;
#else
  __trap();
  return 0;
#endif
}

/// One 16-element block (BF16 pairs `h`, element 2i in the low half of h[i]): its E4M3 scale byte and the 16
/// E2M1 values as two words.
SGL_DEVICE uint32_t quant_nvfp4_block(const uint32_t* h, float gs, uint32_t& lo, uint32_t& hi) {
  const uint32_t m01 = bf16x2_max(h[0] & 0x7FFF7FFFu, h[1] & 0x7FFF7FFFu);
  const uint32_t m23 = bf16x2_max(h[2] & 0x7FFF7FFFu, h[3] & 0x7FFF7FFFu);
  const uint32_t m45 = bf16x2_max(h[4] & 0x7FFF7FFFu, h[5] & 0x7FFF7FFFu);
  const uint32_t m67 = bf16x2_max(h[6] & 0x7FFF7FFFu, h[7] & 0x7FFF7FFFu);
  const float amax = bf16x2_hmax_f32(bf16x2_max(bf16x2_max(m01, m23), bf16x2_max(m45, m67)));
  const uint32_t fp8 = f32_to_e4m3(__fmul_rn(gs, __fmul_rn(amax, rcp_approx_ftz(6.0f))));
  const float out_scale = nvfp4_output_scale(fp8, gs);
  float s[16];
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    s[2 * i] = __fmul_rn(__uint_as_float(h[i] << 16), out_scale);
    s[2 * i + 1] = __fmul_rn(__uint_as_float(h[i] & 0xFFFF0000u), out_scale);
  }
  lo = e2m1x8(s);
  hi = e2m1x8(s + 8);
  return fp8 & 0xFFu;
}

struct DispatchParams {
  const uint8_t* x;           // [n, hidden / 2] NVFP4, or [n, hidden] BF16 (also the input of the quantizing dispatch)
  const uint8_t* x_sf;        // [n, hidden / 16] E4M3, linear layout; null for BF16 and the quantizing dispatch
  const float* global_scale;  // [1] NVFP4 global scale of the quantizing dispatch; null otherwise
  const int32_t* ids;         // [n, top_k]
  const float* weights;       // [n, top_k]
  uint8_t* x_out;             // [world * M, ...] as x
  uint8_t* x_sf_out;          // [world * M, hidden / 16]; null for BF16
  int32_t* ids_out;           // [world * M, top_k], -1 where the row is not routed here
  float* weights_out;         // [world * M, top_k]
  uint8_t* inbox[kMaxWorld];  // each rank's dispatch inbox: [2][world][m_cap][record]
  EpochCounter* counter;
  int64_t phase_bytes;
  int64_t src_bytes;
  uint32_t num_tokens;
  uint32_t rows_per_src;  // M
  uint32_t rank;
  uint32_t experts_per_rank;
  // Routed dispatch only: FlashInfer CuTe DSL moe_sort's outputs over the receive rows (see `route_receive`).
  int32_t* tile_to_expert;  // [tiles] local expert of each GEMM tile
  int32_t* tile_mn_limit;   // [tiles] end row of each tile's valid rows
  int32_t* e2p;             // [world * M, top_k] expanded -> permuted row, -1 where the expert is not here
  int32_t* p2e;             // [permuted rows] permuted -> expanded; tile padding rows unwritten, as by moe_sort
  int32_t* total_padded;    // [1] tiles << tile_log2
  int32_t* num_tiles;       // [1]
  uint32_t tile_log2;
};

/// Header vectors of this rank's NVFP4 dispatch inbox that a combine zeroes after a routed dispatch.
struct HeaderRearm {
  uint8_t* inbox;  // this rank's dispatch inbox; null when the paired dispatch was not routed
  int64_t phase_bytes;
  int64_t src_bytes;
};

struct CombineParams {
  const bf16_t* moe_out;      // [world * M, hidden]
  const int32_t* ids_recv;    // [world * M, top_k], dispatch's ids_out
  const int32_t* ids;         // [n, top_k], this rank's routing
  bf16_t* out;                // [n, hidden]
  uint8_t* inbox[kMaxWorld];  // each rank's combine inbox: [2][world][m_cap][row]
  EpochCounter* counter;
  int64_t phase_bytes;
  int64_t src_bytes;
  uint32_t num_tokens;
  uint32_t rows_per_src;
  uint32_t rank;
  uint32_t experts_per_rank;
  HeaderRearm rearm;
};

/// combine with the expert-output finalize folded in: `moe_out` row `slot` is computed on the fly from the GEMM2
/// rows instead of being read, so only routed rows are ever finalized.
struct FinalizeCombineParams {
  const bf16_t* expert_rows;  // GEMM2 output: [permuted rows, hidden], or [world * M * top_k, hidden] if expanded
  const int32_t* row_map;     // [world * M, top_k] expanded -> permuted row, -1 where the expert is not here
  const float* scales;        // [world * M, top_k] router weights (dispatch's weights_out)
  const int32_t* ids_recv;    // [world * M, top_k], dispatch's ids_out
  const int32_t* ids;         // [n, top_k], this rank's routing
  bf16_t* out;                // [n, hidden]; with add_out it holds the addend on entry
  uint8_t* inbox[kMaxWorld];  // each rank's combine inbox: [2][world][m_cap][row]
  EpochCounter* counter;
  int64_t phase_bytes;
  int64_t src_bytes;
  uint32_t num_tokens;
  uint32_t rows_per_src;
  uint32_t rank;
  uint32_t experts_per_rank;
  bool add_out;  // out = bf16(float(out) + float(bf16 combine)), as addend.add_(combine)
  HeaderRearm rearm;
};

/// Bitmask of the ranks holding one of token `t`'s experts (warp 0 computes it, every thread returns it).
/// Expert ids outside [0, world x experts_per_rank) (e.g. -1 on masked rows) route nowhere.
template <uint32_t kWorld, uint32_t kTopK>
SGL_DEVICE uint32_t target_mask(const int32_t* ids, uint32_t t, bool real, uint32_t experts_per_rank, uint32_t* smem) {
  if (threadIdx.x < 32) {
    uint32_t bit = 0;
    if (real && threadIdx.x < kTopK) {
      const uint32_t rank = static_cast<uint32_t>(ids[t * kTopK + threadIdx.x]) / experts_per_rank;
      if (ids[t * kTopK + threadIdx.x] >= 0 && rank < kWorld) bit = 1u << rank;
    }
#pragma unroll
    for (uint32_t o = 16; o > 0; o >>= 1)
      bit |= __shfl_xor_sync(0xffffffffu, bit, o);
    if (threadIdx.x == 0) *smem = bit;
  }
  __syncthreads();
  const uint32_t mask = *smem;
  __syncthreads();
  return mask;
}

SGL_DEVICE uint32_t pack_ids(const int32_t* ids, uint32_t j) {
  return static_cast<uint16_t>(ids[j]) | (static_cast<uint32_t>(static_cast<uint16_t>(ids[j + 1])) << 16);
}

SGL_DEVICE uint32_t weight_word(const float* w, uint32_t j) {
  const uint32_t bits = __float_as_uint(w[j]);
  return bits == 0 ? kF32NegZero : bits;
}

/// Payload vector `i` (>= kHeaderVecs) of row `t`'s record as stored in x / x_sf, before its wire remap.
template <uint32_t kHidden, uint32_t kTopK, bool kFp4>
SGL_DEVICE void load_payload_vec(const DispatchParams& p, uint32_t t, uint32_t i, vec_t& v) {
  using L = Layout<kHidden, kTopK, kFp4>;
  if (i < L::kFirstSfVec) {
    v.load(p.x + static_cast<int64_t>(t) * L::kXBytes, i - L::kFirstXVec);
  } else {
    v.load(p.x_sf + static_cast<int64_t>(t) * L::kSfBytes, i - L::kFirstSfVec);
  }
}

/// The quantizing dispatch's payload of row `t` (BF16 in p.x): every thread with an NVFP4 vector quantizes its 32
/// elements (two scale blocks) and leaves their scales in `s_sf`, then each scale vector is read back from it. The
/// whole CTA calls this (it synchronizes).
template <uint32_t kHidden, uint32_t kTopK, uint32_t kIters>
SGL_DEVICE void quant_payload(const DispatchParams& p, uint32_t t, vec_t (&v)[kIters], uint8_t* s_sf) {
  using L = Layout<kHidden, kTopK, true>;
  const uint8_t* row = p.x + static_cast<int64_t>(t) * kHidden * 2;
  const float gs = *p.global_scale;
#pragma unroll
  for (uint32_t k = 0; k < kIters; ++k) {
    const uint32_t i = threadIdx.x + k * kThreads;
    if (i < L::kFirstXVec || i >= L::kFirstSfVec) continue;
    const uint32_t j = i - L::kFirstXVec;  // elements [32 j, 32 j + 32)
    vec_t w[4];
#pragma unroll
    for (uint32_t q = 0; q < 4; ++q)
      w[q].load(row, 4 * j + q);
    const uint32_t h0[8] = {w[0][0], w[0][1], w[0][2], w[0][3], w[1][0], w[1][1], w[1][2], w[1][3]};
    const uint32_t h1[8] = {w[2][0], w[2][1], w[2][2], w[2][3], w[3][0], w[3][1], w[3][2], w[3][3]};
    s_sf[2 * j] = static_cast<uint8_t>(quant_nvfp4_block(h0, gs, v[k][0], v[k][1]));
    s_sf[2 * j + 1] = static_cast<uint8_t>(quant_nvfp4_block(h1, gs, v[k][2], v[k][3]));
  }
  __syncthreads();
#pragma unroll
  for (uint32_t k = 0; k < kIters; ++k) {
    const uint32_t i = threadIdx.x + k * kThreads;
    if (i >= L::kFirstSfVec && i < L::kRecordVecs) v[k].load(s_sf, i - L::kFirstSfVec);
  }
}

/// The wire remap of payload vector `i`: no word may equal the arrival sentinel.
template <uint32_t kHidden, uint32_t kTopK, bool kFp4>
SGL_DEVICE void remap_payload_vec(vec_t& v, uint32_t i) {
  using L = Layout<kHidden, kTopK, kFp4>;
  remap(v, i < L::kFirstSfVec ? L::kXMarker : kE4m3MinScale);
}

/// Vector `i` of row `t`'s record, every word non-zero; header vectors carry `tag` (routed bit clear).
template <uint32_t kHidden, uint32_t kTopK, bool kFp4>
SGL_DEVICE vec_t record_vec(const DispatchParams& p, uint32_t t, bool real, uint32_t tag, uint32_t i) {
  using L = Layout<kHidden, kTopK, kFp4>;
  const int32_t* ids = p.ids + t * kTopK;
  const float* w = p.weights + t * kTopK;
  vec_t v;
  if (i == 0) {
    v[0] = tag;
    v[1] = real ? pack_ids(ids, 0) : 0xFFFFFFFFu;
    v[2] = real ? pack_ids(ids, 2) : 0xFFFFFFFFu;
    v[3] = real ? pack_ids(ids, 4) : 0xFFFFFFFFu;
  } else if (i < L::kHeaderVecs && !real) {
    v[0] = tag, v[1] = 0xFFFFFFFFu, v[2] = 0xFFFFFFFFu, v[3] = 0xFFFFFFFFu;
  } else if (i == 1) {
    v[0] = tag, v[1] = pack_ids(ids, 6), v[2] = weight_word(w, 0), v[3] = weight_word(w, 1);
  } else if (i == 2) {
    v[0] = tag, v[1] = weight_word(w, 2), v[2] = weight_word(w, 3), v[3] = weight_word(w, 4);
  } else if (i == 3) {
    v[0] = tag, v[1] = weight_word(w, 5), v[2] = weight_word(w, 6), v[3] = weight_word(w, 7);
  } else {
    load_payload_vec<kHidden, kTopK, kFp4>(p, t, i, v);
    remap_payload_vec<kHidden, kTopK, kFp4>(v, i);
  }
  return v;
}

/// Store payload vector `i` (row or scales) of a record into row `row` of the runner inputs.
template <uint32_t kHidden, uint32_t kTopK, bool kFp4>
SGL_DEVICE void write_payload_vec(const DispatchParams& p, int64_t row, uint32_t i, const vec_t& v) {
  using L = Layout<kHidden, kTopK, kFp4>;
  if (i < L::kFirstSfVec) {
    v.store(p.x_out + row * L::kXBytes, i - L::kFirstXVec);
  } else {
    v.store(p.x_sf_out + row * L::kSfBytes, i - L::kFirstSfVec);
  }
}

/// The high half of the phase word (completed combines); its bit 0 picks the inbox half.
SGL_DEVICE uint32_t load_round(const EpochCounter* counter) {
  return reinterpret_cast<const uint32_t*>(counter)[1];
}

// Local experts a rank can hold at EP >= 2 with up to 256 experts; the routed dispatch packs one into 7 bits.
inline constexpr uint32_t kMaxRouteLocal = 128;
// Receive rows whose headers one routing-CTA thread loads before settling the first.
inline constexpr uint32_t kRouteBatch = 4;

/// Expert id `k` of a header: ids 0-5 are int16 pairs in vector 0 words 1-3, ids 6-7 in vector 1 word 1.
template <uint32_t k>
SGL_DEVICE int32_t header_id(const vec_t& h0, const vec_t& h1) {
  const uint32_t word = k < 6 ? h0[1 + k / 2] : h1[1];
  return static_cast<int16_t>((k % 2) ? (word >> 16) : (word & 0xFFFFu));
}

/// The routed dispatch's routing CTA. It writes what FlashInfer's moe_sort (TRT-LLM routingDeepSeek over
/// precomputed ids) writes for the receive rows' ids, from the header ids in the inbox and this rank's own ids,
/// while the other CTAs receive the payloads. Per local expert e with c_e entries: ceil(c_e / tile) tiles from the
/// exclusive scan offset o_e, tile maps (e, min((tile + 1) * size, o_e * size + c_e)), permuted row
/// o_e * size + rank. The rank within an expert comes from a shared-memory atomic, so rows within an expert may be
/// ordered differently from moe_sort's; GEMM rows are independent and the finalize reads entries by the map, so
/// the MoE output is unchanged. `own` is this round's half of this rank's inbox.
template <uint32_t kWorld, uint32_t kHidden, uint32_t kTopK>
SGL_DEVICE void route_receive(const DispatchParams& p, const uint8_t* own, uint32_t tag) {
  using L = Layout<kHidden, kTopK, true>;
  __shared__ int32_t s_count[kMaxRouteLocal];
  __shared__ int32_t s_offset[kMaxRouteLocal + 1];
  const uint32_t num_local = p.experts_per_rank;
  const int32_t local_offset = static_cast<int32_t>(p.rank * num_local);
  const uint32_t M = p.rows_per_src;
  const uint32_t rows = kWorld * M;
  const uint32_t log2 = p.tile_log2;
  for (uint32_t e = threadIdx.x; e < num_local; e += kThreads)
    s_count[e] = 0;
  __syncthreads();

  // Each local entry takes its rank within its expert; e2p holds (expert << 24) | rank, or -1.
  for (uint32_t base = threadIdx.x; base < rows; base += kThreads * kRouteBatch) {
    vec_t h[kRouteBatch][2];
#pragma unroll
    for (uint32_t b = 0; b < kRouteBatch; ++b) {
      const uint32_t slot = base + b * kThreads;
      const uint32_t src = slot / M;
      if (slot >= rows || src == p.rank) continue;
      const uint8_t* rec = own + src * p.src_bytes + static_cast<int64_t>(slot - src * M) * L::kRecordBytes;
      device::ptx::ld_relaxed_16B(h[b][0], rec, 0);
      device::ptx::ld_relaxed_16B(h[b][1], rec, 1);
    }
#pragma unroll
    for (uint32_t b = 0; b < kRouteBatch; ++b) {
      const uint32_t slot = base + b * kThreads;
      if (slot >= rows) continue;
      const uint32_t src = slot / M;
      const uint32_t t = slot - src * M;
      int32_t id[kTopK];
      if (src == p.rank) {
#pragma unroll
        for (uint32_t k = 0; k < kTopK; ++k)
          id[k] = t < p.num_tokens ? p.ids[t * kTopK + k] : -1;
      } else {
        const uint8_t* rec = own + src * p.src_bytes + static_cast<int64_t>(t) * L::kRecordBytes;
        settle(h[b][0], rec, 0, tag);
        settle(h[b][1], rec, 1, tag);
        id[0] = header_id<0>(h[b][0], h[b][1]), id[1] = header_id<1>(h[b][0], h[b][1]);
        id[2] = header_id<2>(h[b][0], h[b][1]), id[3] = header_id<3>(h[b][0], h[b][1]);
        id[4] = header_id<4>(h[b][0], h[b][1]), id[5] = header_id<5>(h[b][0], h[b][1]);
        id[6] = header_id<6>(h[b][0], h[b][1]), id[7] = header_id<7>(h[b][0], h[b][1]);
      }
#pragma unroll
      for (uint32_t k = 0; k < kTopK; ++k) {
        const int32_t e = id[k] - local_offset;
        const bool here = e >= 0 && e < static_cast<int32_t>(num_local);
        p.e2p[static_cast<int64_t>(slot) * kTopK + k] = here ? (e << 24) | atomicAdd(&s_count[e], 1) : -1;
      }
    }
  }
  __syncthreads();

  // Tile offsets: warp 0, each lane over kMaxRouteLocal / 32 consecutive experts.
  if (threadIdx.x < 32) {
    constexpr uint32_t kPerLane = kMaxRouteLocal / 32;
    const uint32_t lane = threadIdx.x;
    int32_t tiles[kPerLane];
    int32_t sum = 0;
#pragma unroll
    for (uint32_t j = 0; j < kPerLane; ++j) {
      const uint32_t e = lane * kPerLane + j;
      tiles[j] = e < num_local ? (s_count[e] + (1 << log2) - 1) >> log2 : 0;
      sum += tiles[j];
    }
    int32_t inclusive = sum;
#pragma unroll
    for (uint32_t o = 1; o < 32; o <<= 1) {
      const int32_t below = __shfl_up_sync(0xffffffffu, inclusive, o);
      if (lane >= o) inclusive += below;
    }
    int32_t offset = inclusive - sum;
#pragma unroll
    for (uint32_t j = 0; j < kPerLane; ++j) {
      const uint32_t e = lane * kPerLane + j;
      if (e < num_local) s_offset[e] = offset;
      offset += tiles[j];
    }
    if (lane == 31) {
      s_offset[num_local] = inclusive;
      *p.num_tiles = inclusive;
      *p.total_padded = inclusive << log2;
    }
  }
  __syncthreads();

  const int32_t tiles = s_offset[num_local];
  for (int32_t c = threadIdx.x; c < tiles; c += kThreads) {
    // The tile's expert is the last one whose offset is <= c (an expert without tiles shares the next offset).
    uint32_t lo = 0, hi = num_local;
    while (hi - lo > 1) {
      const uint32_t mid = (lo + hi) / 2;
      if (s_offset[mid] <= c) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    p.tile_to_expert[c] = static_cast<int32_t>(lo);
    p.tile_mn_limit[c] = min((c + 1) << log2, (s_offset[lo] << log2) + s_count[lo]);
  }
  // Each thread rewrites the entries it ranked above (same slots, so its own writes are visible to it).
  for (uint32_t slot = threadIdx.x; slot < rows; slot += kThreads) {
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k) {
      const int64_t i = static_cast<int64_t>(slot) * kTopK + k;
      const int32_t packed = p.e2p[i];
      if (packed < 0) continue;
      const int32_t permuted = (s_offset[packed >> 24] << log2) + (packed & 0xFFFFFF);
      p.e2p[i] = permuted;
      p.p2e[permuted] = static_cast<int32_t>(i);
    }
  }
}

/// After a routed dispatch, zero the header vectors of this round's remote records in this rank's dispatch inbox
/// (the routing CTA and the receive warps both read them, so the receive left them). Every CTA of the paired
/// combine calls this after its PDL wait, when the dispatch is complete.
template <uint32_t kWorld, uint32_t kHidden, uint32_t kTopK>
SGL_DEVICE void rearm_headers(const HeaderRearm& r, uint32_t round, uint32_t rank, uint32_t M) {
  using L = Layout<kHidden, kTopK, true>;
  if (r.inbox == nullptr) return;
  uint8_t* const half = r.inbox + static_cast<int64_t>(round & 1u) * r.phase_bytes;
  const auto zero = zero_vec();
  const uint32_t vecs = kWorld * M * L::kHeaderVecs;
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < vecs; i += gridDim.x * kThreads) {
    const uint32_t slot = i / L::kHeaderVecs;
    const uint32_t src = slot / M;
    if (src == rank) continue;
    uint8_t* const rec = half + src * r.src_bytes + static_cast<int64_t>(slot - src * M) * L::kRecordBytes;
    device::ptx::st_global_16B(zero, rec, i % L::kHeaderVecs);
  }
}

/// kQuantIn: p.x holds BF16 rows and the dispatch quantizes them to the NVFP4 record (kFp4). kEarlyPayload (needs
/// kQuantIn): the CTA's first row is loaded and quantized before the PDL wait. The caller guarantees that p.x and
/// p.global_scale were complete before the primary grid passed its own wait (e.g. the router GEMM consumed p.x and
/// the top-k primary triggers only after its wait). kRoute (NVFP4): the grid's last CTA is the routing CTA
/// (`route_receive`), the others send and receive.
template <
    uint32_t kWorld,
    uint32_t kHidden,
    uint32_t kTopK,
    bool kFp4,
    bool kQuantIn,
    bool kEarlyPayload,
    bool kRoute,
    bool kUsePDL>
__global__ __launch_bounds__(kThreads) void dispatch_kernel(const __grid_constant__ DispatchParams p) {
  static_assert(!kQuantIn || kFp4, "the quantizing dispatch sends NVFP4 records");
  static_assert(!kEarlyPayload || kQuantIn, "only the quantizing dispatch reads its input before the PDL wait");
  static_assert(!kRoute || kFp4, "the routed dispatch feeds the NVFP4 CuTe DSL MoE");
  using L = Layout<kHidden, kTopK, kFp4>;
  constexpr uint32_t kIters = (L::kRecordVecs + kThreads - 1) / kThreads;
  __shared__ uint32_t s_mask;
  __shared__ alignas(16) uint8_t s_sf[kQuantIn ? L::kSfBytes : 16];
  const bool routing_cta = kRoute && blockIdx.x == gridDim.x - 1;
  const uint32_t data_ctas = kRoute ? gridDim.x - 1 : gridDim.x;

  vec_t v[kIters];
  // This CTA's first row when its payload was quantized before the wait; all ones names no row.
  uint32_t early_row = 0xFFFFFFFFu;
  if constexpr (kEarlyPayload) {
    if (!routing_cta && blockIdx.x < p.rows_per_src && blockIdx.x < p.num_tokens) {
      quant_payload<kHidden, kTopK, kIters>(p, blockIdx.x, v, s_sf);
      early_row = blockIdx.x;
    }
  }

  device::PDLWaitPrimary<kUsePDL>();
  const uint32_t round = load_round(p.counter);
  const uint32_t tag = round_tag(round);
  const int64_t phase_offset = static_cast<int64_t>(round & 1u) * p.phase_bytes;
  const int64_t my_slot = phase_offset + p.rank * p.src_bytes;
  const uint32_t M = p.rows_per_src;

  if constexpr (kRoute) {
    if (routing_cta) {
      device::PDLTriggerSecondary<kUsePDL>();
      route_receive<kWorld, kHidden, kTopK>(p, p.inbox[p.rank] + phase_offset, tag);
      return;
    }
  }

  // Send: one CTA per row; vector i of the record goes to every rank that needs it.
  for (uint32_t t = blockIdx.x; t < M; t += data_ctas) {
    const bool real = t < p.num_tokens;
    // A real row's payload loads do not need its targets: they are in flight while warp 0 computes the mask (a row
    // routed nowhere, e.g. past num_token_non_padded, just never stores them).
    if constexpr (kQuantIn) {
      if (t != early_row && real) quant_payload<kHidden, kTopK, kIters>(p, t, v, s_sf);
    } else {
#pragma unroll
      for (uint32_t k = 0; k < kIters; ++k) {
        const uint32_t i = threadIdx.x + k * kThreads;
        if (real && i >= L::kHeaderVecs && i < L::kRecordVecs) load_payload_vec<kHidden, kTopK, kFp4>(p, t, i, v[k]);
      }
    }
    const uint32_t mask = target_mask<kWorld, kTopK>(p.ids, t, real, p.experts_per_rank, &s_mask);
    const bool self_routed = (mask >> p.rank) & 1u;
    const int64_t self_row = static_cast<int64_t>(p.rank) * M + t;
    // the header goes to every rank (a padding row's reads no input); the payload only where routed
    const uint32_t num_vecs = mask != 0 ? L::kRecordVecs : L::kHeaderVecs;
#pragma unroll
    for (uint32_t k = 0; k < kIters; ++k) {
      const uint32_t i = threadIdx.x + k * kThreads;
      if (i < L::kHeaderVecs) {
        v[k] = record_vec<kHidden, kTopK, kFp4>(p, t, real, tag, i);
      } else if (i < num_vecs) {
        remap_payload_vec<kHidden, kTopK, kFp4>(v[k], i);
      }
    }
#pragma unroll
    for (uint32_t k = 0; k < kIters; ++k) {
      const uint32_t i = threadIdx.x + k * kThreads;
      if (i >= num_vecs) continue;
      const bool header = i < L::kHeaderVecs;
#pragma unroll 1
      for (uint32_t d = 0; d < kWorld; ++d) {
        const bool routed = (mask >> d) & 1u;
        if (d == p.rank || !(header || routed)) continue;
        if (i == 0) v[k][0] = tag | static_cast<uint32_t>(routed);
        device::ptx::st_relaxed_16B(v[k], p.inbox[d] + my_slot + static_cast<int64_t>(t) * L::kRecordBytes, i);
      }
      if (self_routed && !header) write_payload_vec<kHidden, kTopK, kFp4>(p, self_row, i, v[k]);
    }
    if (threadIdx.x < kTopK) {
      const uint32_t k = threadIdx.x;
      p.ids_out[self_row * kTopK + k] = self_routed ? p.ids[t * kTopK + k] : -1;
      if (self_routed) p.weights_out[self_row * kTopK + k] = p.weights[t * kTopK + k];
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();

  // Receive: one warp per (src, t) slot; header vector 0 first, then the rest of a routed record.
  const auto zero = zero_vec();
  uint8_t* const own = p.inbox[p.rank] + phase_offset;
  const uint32_t lane = threadIdx.x % 32;
  constexpr uint32_t kWarps = kThreads / 32;
  constexpr uint32_t kFull = 0xffffffffu;
  for (uint32_t slot = blockIdx.x * kWarps + threadIdx.x / 32; slot < kWorld * M; slot += data_ctas * kWarps) {
    const uint32_t src = slot / M;
    if (src == p.rank) continue;
    uint8_t* const rec = own + src * p.src_bytes + static_cast<int64_t>(slot - src * M) * L::kRecordBytes;
    vec_t h = zero;
    if (lane < L::kHeaderVecs) {
      poll(h, rec, lane, tag);
      // The routing CTA also reads the header; the paired combine zeroes it.
      if constexpr (!kRoute) device::ptx::st_global_16B(zero, rec, lane);
    }
    const bool routed = __shfl_sync(kFull, h[0], 0) & 1u;
    uint32_t hw[L::kHeaderVecs][4];  // word k of header vector j, polled by lane j
#pragma unroll
    for (uint32_t j = 0; j < L::kHeaderVecs; ++j) {
#pragma unroll
      for (uint32_t k = 0; k < 4; ++k)
        hw[j][k] = __shfl_sync(kFull, h[k], j);
    }
    if (lane < kTopK) {
      // ids 0-5: vector 0 words 1-3; ids 6-7: vector 1 word 1; weights 0-1: vector 1 words 2-3, 2-4: vector 2
      // words 1-3, 5-7: vector 3 words 1-3
      const uint32_t id_word = lane < 6 ? hw[0][1 + lane / 2] : hw[1][1];
      const int32_t id = static_cast<int16_t>((lane % 2) ? (id_word >> 16) : (id_word & 0xFFFFu));
      const uint32_t w_word = lane < 2 ? hw[1][2 + lane] : (lane < 5 ? hw[2][lane - 1] : hw[3][lane - 4]);
      p.ids_out[static_cast<int64_t>(slot) * kTopK + lane] = routed ? id : -1;
      if (routed) p.weights_out[static_cast<int64_t>(slot) * kTopK + lane] = __uint_as_float(w_word);
    }
    if (!routed) continue;
    // Payload vector lane + 32 * k for k < kPerLane, in batches of first loads.
    constexpr uint32_t kPerLane = (L::kRecordVecs - L::kFirstXVec + 31) / 32;
    constexpr uint32_t kBatch = kPerLane < 8 ? kPerLane : 8;
#pragma unroll 1
    for (uint32_t k0 = 0; k0 < kPerLane; k0 += kBatch) {
      vec_t v[kBatch];
#pragma unroll
      for (uint32_t k = 0; k < kBatch; ++k) {
        const uint32_t j = L::kFirstXVec + lane + 32 * (k0 + k);
        if (k0 + k < kPerLane && j < L::kRecordVecs) device::ptx::ld_relaxed_16B(v[k], rec, j);
      }
#pragma unroll
      for (uint32_t k = 0; k < kBatch; ++k) {
        const uint32_t j = L::kFirstXVec + lane + 32 * (k0 + k);
        if (k0 + k < kPerLane && j < L::kRecordVecs) {
          settle(v[k], rec, j, 0);
          write_payload_vec<kHidden, kTopK, kFp4>(p, slot, j, v[k]);
          device::ptx::st_global_16B(zero, rec, j);
        }
      }
    }
  }
}

template <uint32_t kWorld, uint32_t kHidden, uint32_t kTopK, bool kUsePDL>
__global__ __launch_bounds__(kThreads) void combine_kernel(const __grid_constant__ CombineParams p) {
  using L = RowLayout<kHidden>;
  __shared__ uint32_t s_mask;

  device::PDLWaitPrimary<kUsePDL>();
  const uint32_t round = load_round(p.counter);
  const int64_t phase_offset = static_cast<int64_t>(round & 1u) * p.phase_bytes;
  const int64_t my_slot = phase_offset + p.rank * p.src_bytes;
  const uint32_t M = p.rows_per_src;

  // Send: each routed row goes back to its source rank's slot for this rank.
  for (uint32_t slot = blockIdx.x; slot < kWorld * M; slot += gridDim.x) {
    const uint32_t src = slot / M;
    if (src == p.rank || p.ids_recv[static_cast<int64_t>(slot) * kTopK] < 0) continue;
    const bf16_t* row = p.moe_out + static_cast<int64_t>(slot) * kHidden;
    uint8_t* const dst = p.inbox[src] + my_slot + static_cast<int64_t>(slot - src * M) * L::kRowBytes;
    constexpr uint32_t kIters = (L::kRowVecs + kThreads - 1) / kThreads;
    vec_t x[kIters];
#pragma unroll
    for (uint32_t k = 0; k < kIters; ++k) {
      const uint32_t v = threadIdx.x + k * kThreads;
      if (v < L::kRowVecs) x[k].load(row, v);
    }
#pragma unroll
    for (uint32_t k = 0; k < kIters; ++k) {
      const uint32_t v = threadIdx.x + k * kThreads;
      if (v >= L::kRowVecs) continue;
      remap(x[k], kBf16NegZero);
      device::ptx::st_relaxed_16B(x[k], dst, v);
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
  rearm_headers<kWorld, kHidden, kTopK>(p.rearm, round, p.rank, M);

  // Receive: sum the rows of the ranks this token was routed to, in rank order. One work item is a token and a
  // chunk of kThreads row vectors; each thread first loads its vector from every routed rank, then settles them.
  // A token names at most kTopK ranks, so the routed ranks are listed ascending into kTopK slots.
  const auto zero = zero_vec();
  uint8_t* const own = p.inbox[p.rank] + phase_offset;
  constexpr uint32_t kChunks = (L::kRowVecs + kThreads - 1) / kThreads;
  for (uint32_t item = blockIdx.x; item < p.num_tokens * kChunks; item += gridDim.x) {
    const uint32_t t = item / kChunks;
    const uint32_t v = (item % kChunks) * kThreads + threadIdx.x;
    const uint32_t mask = target_mask<kWorld, kTopK>(p.ids, t, true, p.experts_per_rank, &s_mask);
    if (v >= L::kRowVecs) continue;
    uint32_t ranks[kTopK];
    uint32_t num_ranks = 0;
    uint32_t rest = mask;
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k) {
      ranks[k] = rest != 0 ? static_cast<uint32_t>(__ffs(rest) - 1) : 0u;
      num_ranks += rest != 0 ? 1u : 0u;
      rest &= rest - 1u;
    }
    vec_t x[kTopK];
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k) {
      if (k >= num_ranks) break;
      const uint32_t d = ranks[k];
      if (d == p.rank) {
        x[k].load(p.moe_out + (static_cast<int64_t>(p.rank) * M + t) * kHidden, v);
      } else {
        device::ptx::ld_relaxed_16B(x[k], own + d * p.src_bytes + static_cast<int64_t>(t) * L::kRowBytes, v);
      }
    }
    float acc[8] = {};
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k) {
      if (k >= num_ranks) break;
      const uint32_t d = ranks[k];
      if (d != p.rank) {
        uint8_t* const src = own + d * p.src_bytes + static_cast<int64_t>(t) * L::kRowBytes;
        settle(x[k], src, v, 0);
        device::ptx::st_global_16B(zero, src, v);
      }
      const auto* h = reinterpret_cast<const bf16x2_t*>(x[k].data());
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(h[j]);
        acc[2 * j] += f.x;
        acc[2 * j + 1] += f.y;
      }
    }
    vec_t o;
    auto* oh = reinterpret_cast<bf16x2_t*>(o.data());
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j)
      oh[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
    o.store(p.out + static_cast<int64_t>(t) * kHidden, v);
  }

  __syncthreads();
  if (threadIdx.x == 0) p.counter->commit();
}

// FlashInfer CuTe DSL moe_unpermute's rounding contract (fused_moe/cute_dsl/blackwell/moe_finalize.py): slot 0
// by index multiplies, later slots FMA onto an accumulator that starts at +0, all fp32 round-to-nearest with
// subnormals kept; inline PTX so that no flag turns on flush-to-zero or contraction.
SGL_DEVICE float mul_rn(float a, float b) {
  float d;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

SGL_DEVICE float fma_rn(float a, float b, float c) {
  float d;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}

SGL_DEVICE uint32_t bf16x2_rn(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

// Send items per CTA whose routing the fused tail reads before its PDL wait; arbitrary, sized for EP16 x 21 rows
// over one CTA per SM (7 items).
inline constexpr uint32_t kTailPrefetchItems = 32;

/// Vector `v` (8 BF16) of the finalized expert output of receive row `slot`: the router-weighted sum of its
/// local experts' GEMM2 rows in ascending top-k order, rounded once to BF16, as moe_unpermute writes it.
/// `row_map` / `scales` point at the slot's top_k entries (global, or a shared-memory copy).
template <uint32_t kHidden, uint32_t kTopK, bool kExpanded>
SGL_DEVICE vec_t
finalize_vec(const FinalizeCombineParams& p, uint32_t slot, uint32_t v, const int32_t* row_map, const float* scales) {
  // Every expert row's load is issued before the first FMA.
  vec_t x[kTopK];
  bool here[kTopK];
#pragma unroll
  for (uint32_t k = 0; k < kTopK; ++k) {
    const int64_t route = static_cast<int64_t>(slot) * kTopK + k;
    const int32_t permuted = row_map[k];
    here[k] = permuted >= 0;
    if (here[k]) x[k].load(p.expert_rows + (kExpanded ? route : static_cast<int64_t>(permuted)) * kHidden, v);
  }
  float acc[8] = {};
#pragma unroll
  for (uint32_t k = 0; k < kTopK; ++k) {
    if (!here[k]) continue;
    const float w = scales[k];
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const float lo = __uint_as_float(x[k][j] << 16);
      const float hi = __uint_as_float(x[k][j] & 0xFFFF0000u);
      if (k == 0) {
        acc[2 * j] = mul_rn(lo, w);
        acc[2 * j + 1] = mul_rn(hi, w);
      } else {
        acc[2 * j] = fma_rn(lo, w, acc[2 * j]);
        acc[2 * j + 1] = fma_rn(hi, w, acc[2 * j + 1]);
      }
    }
  }
  vec_t o;
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j)
    o[j] = bf16x2_rn(acc[2 * j], acc[2 * j + 1]);
  return o;
}

/// `combine_kernel` over finalized rows: a routed receive row is finalized from the GEMM2 rows and pushed to its
/// source; this rank's own rows are finalized where the receive needs them. Bit-identical to moe_unpermute
/// followed by `combine_kernel`.
template <uint32_t kWorld, uint32_t kHidden, uint32_t kTopK, bool kExpanded, bool kRoutingReady, bool kUsePDL>
__global__ __launch_bounds__(kThreads) void finalize_combine_kernel(const __grid_constant__ FinalizeCombineParams p) {
  using L = RowLayout<kHidden>;
  __shared__ uint32_t s_mask;
  __shared__ int32_t s_map[kTailPrefetchItems][kTopK];
  __shared__ float s_scale[kTailPrefetchItems][kTopK];
  const uint32_t M = p.rows_per_src;
  // One work item is a receive row and a chunk of kThreads of its vectors.
  constexpr uint32_t kRowChunks = (L::kRowVecs + kThreads - 1) / kThreads;
  const uint32_t num_items = kWorld * M * kRowChunks;

  // kRoutingReady: the caller guarantees the routing (row map, scales) is complete before the PDL primary signals
  // this grid, as FlashInfer's moe_unpermute requires (GEMM2 signals only after its own wait), so it is read before
  // the wait; only the expert rows depend on the still-running primary.
  if constexpr (kRoutingReady) {
    for (uint32_t e = threadIdx.x; e < kTailPrefetchItems * kTopK; e += kThreads) {
      const uint32_t item = blockIdx.x + (e / kTopK) * gridDim.x;
      if (item >= num_items) continue;
      const int64_t route = static_cast<int64_t>(item / kRowChunks) * kTopK + e % kTopK;
      s_map[e / kTopK][e % kTopK] = p.row_map[route];
      s_scale[e / kTopK][e % kTopK] = p.scales[route];
    }
    __syncthreads();
  }

  device::PDLWaitPrimary<kUsePDL>();
  // Dependents get the send and the receive as head start; they still wait for this grid's completion.
  device::PDLTriggerSecondary<kUsePDL>();
  const uint32_t round = load_round(p.counter);
  const int64_t phase_offset = static_cast<int64_t>(round & 1u) * p.phase_bytes;
  const int64_t my_slot = phase_offset + p.rank * p.src_bytes;

  uint32_t j = 0;
  for (uint32_t item = blockIdx.x; item < num_items; item += gridDim.x, ++j) {
    const uint32_t slot = item / kRowChunks;
    const uint32_t v = (item % kRowChunks) * kThreads + threadIdx.x;
    const uint32_t src = slot / M;
    if (src == p.rank || v >= L::kRowVecs) continue;
    const bool prefetched = kRoutingReady && j < kTailPrefetchItems;
    const int32_t* const row_map = prefetched ? s_map[j] : p.row_map + static_cast<int64_t>(slot) * kTopK;
    const float* const scales = prefetched ? s_scale[j] : p.scales + static_cast<int64_t>(slot) * kTopK;
    // A row routed here has a local entry; one that is not maps every entry to -1.
    bool routed = false;
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k)
      routed |= row_map[k] >= 0;
    if (!routed) continue;
    uint8_t* const dst = p.inbox[src] + my_slot + static_cast<int64_t>(slot - src * M) * L::kRowBytes;
    vec_t x = finalize_vec<kHidden, kTopK, kExpanded>(p, slot, v, row_map, scales);
    remap(x, kBf16NegZero);
    device::ptx::st_relaxed_16B(x, dst, v);
  }
  rearm_headers<kWorld, kHidden, kTopK>(p.rearm, round, p.rank, M);

  // As combine_kernel's receive.
  const auto zero = zero_vec();
  uint8_t* const own = p.inbox[p.rank] + phase_offset;
  constexpr uint32_t kChunks = (L::kRowVecs + kThreads - 1) / kThreads;
  for (uint32_t item = blockIdx.x; item < p.num_tokens * kChunks; item += gridDim.x) {
    const uint32_t t = item / kChunks;
    const uint32_t v = (item % kChunks) * kThreads + threadIdx.x;
    const uint32_t mask = target_mask<kWorld, kTopK>(p.ids, t, true, p.experts_per_rank, &s_mask);
    if (v >= L::kRowVecs) continue;
    vec_t addend;
    if (p.add_out) addend.load(p.out + static_cast<int64_t>(t) * kHidden, v);
    uint32_t ranks[kTopK];
    uint32_t num_ranks = 0;
    uint32_t rest = mask;
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k) {
      ranks[k] = rest != 0 ? static_cast<uint32_t>(__ffs(rest) - 1) : 0u;
      num_ranks += rest != 0 ? 1u : 0u;
      rest &= rest - 1u;
    }
    vec_t x[kTopK];
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k) {
      if (k >= num_ranks) break;
      const uint32_t d = ranks[k];
      if (d != p.rank) {
        device::ptx::ld_relaxed_16B(x[k], own + d * p.src_bytes + static_cast<int64_t>(t) * L::kRowBytes, v);
      }
    }
    float acc[8] = {};
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k) {
      if (k >= num_ranks) break;
      const uint32_t d = ranks[k];
      if (d == p.rank) {
        const int64_t own_route = (static_cast<int64_t>(p.rank) * M + t) * kTopK;
        x[k] =
            finalize_vec<kHidden, kTopK, kExpanded>(p, p.rank * M + t, v, p.row_map + own_route, p.scales + own_route);
      } else {
        uint8_t* const src = own + d * p.src_bytes + static_cast<int64_t>(t) * L::kRowBytes;
        settle(x[k], src, v, 0);
        device::ptx::st_global_16B(zero, src, v);
      }
      const auto* h = reinterpret_cast<const bf16x2_t*>(x[k].data());
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(h[j]);
        acc[2 * j] += f.x;
        acc[2 * j + 1] += f.y;
      }
    }
    vec_t o;
    auto* oh = reinterpret_cast<bf16x2_t*>(o.data());
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j)
      oh[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
    if (p.add_out) {
      // The combine's BF16 result is added once in FP32 and rounded again: what addend.add_(combine) computes.
      const auto* ah = reinterpret_cast<const bf16x2_t*>(addend.data());
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const float2 a = __bfloat1622float2(ah[j]);
        const float2 r = __bfloat1622float2(oh[j]);
        oh[j] = __floats2bfloat162_rn(__fadd_rn(a.x, r.x), __fadd_rn(a.y, r.y));
      }
    }
    o.store(p.out + static_cast<int64_t>(t) * kHidden, v);
  }

  __syncthreads();
  if (threadIdx.x == 0) p.counter->commit();
}

}  // namespace moe_a2a_push

template <uint32_t kWorld, uint32_t kHidden, uint32_t kTopK, bool kUsePDL>
struct MoeA2APushKernel {
  using TensorView = tvm::ffi::TensorView;
  using Row = moe_a2a_push::RowLayout<kHidden>;
  static_assert(kWorld >= 2 && kWorld <= moe_a2a_push::kMaxWorld);

  /// Every rank's inbox base, from a CPU int64 tensor of `kWorld` device addresses.
  static void read_peers(TensorView peers, uint8_t** out) {
    using namespace host;
    TensorMatcher({kWorld}).with_dtype<int64_t>().with_device<kDLCPU>().verify(peers);
    const auto* addr = static_cast<const int64_t*>(peers.data_ptr());
    for (uint32_t r = 0; r < kWorld; ++r)
      out[r] = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(addr[r]));
  }

  static uint32_t grid(int64_t num_blocks, int64_t work) {
    return static_cast<uint32_t>(std::max<int64_t>(1, std::min<int64_t>(num_blocks, work)));
  }

  /// NVFP4: x [n, H/2] u8, x_sf [n, H/16] u8, ids [n, K] i32, weights [n, K] f32 -> x_out [W*M, H/2], x_sf_out
  /// [W*M, H/16], ids_out [W*M, K] (-1 = not routed here), weights_out [W*M, K]. M <= m_cap.
  static void dispatch(
      TensorView x,
      TensorView x_sf,
      TensorView ids,
      TensorView weights,
      TensorView x_out,
      TensorView x_sf_out,
      TensorView ids_out,
      TensorView weights_out,
      TensorView peers,
      TensorView counter,
      int64_t rank,
      int64_t rows_per_src,
      int64_t m_cap,
      int64_t experts_per_rank,
      int64_t num_blocks) {
    using namespace host;
    auto n = SymbolicSize{"num_tokens"};
    auto rows = SymbolicSize{"world_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({n, kHidden / 2}).with_dtype<uint8_t>().with_device(device).verify(x);
    TensorMatcher({n, kHidden / 16}).with_dtype<uint8_t>().with_device(device).verify(x_sf);
    TensorMatcher({rows, kHidden / 2}).with_dtype<uint8_t>().with_device(device).verify(x_out);
    TensorMatcher({rows, kHidden / 16}).with_dtype<uint8_t>().with_device(device).verify(x_sf_out);
    launch_dispatch<true>(
        n,
        rows,
        device,
        x,
        x_sf.data_ptr(),
        ids,
        weights,
        x_out,
        x_sf_out.data_ptr(),
        ids_out,
        weights_out,
        peers,
        counter,
        rank,
        rows_per_src,
        m_cap,
        experts_per_rank,
        num_blocks);
  }

  /// Quantizing NVFP4 dispatch: x [n, H] bf16 and global_scale [1] f32 (fp4_quantize's) -> the outputs of `dispatch`,
  /// bit-identical to fp4_quantize(x, global_scale) followed by `dispatch`. `early`: quantize each CTA's first row
  /// before the PDL wait (see dispatch_kernel's kEarlyPayload for the caller's guarantee).
  static void dispatch_quant(
      TensorView x,
      TensorView global_scale,
      TensorView ids,
      TensorView weights,
      TensorView x_out,
      TensorView x_sf_out,
      TensorView ids_out,
      TensorView weights_out,
      TensorView peers,
      TensorView counter,
      int64_t rank,
      int64_t rows_per_src,
      int64_t m_cap,
      int64_t experts_per_rank,
      int64_t num_blocks,
      bool early) {
    using namespace host;
#if !SGL_ARCH_BLACKWELL_OR_GREATER
    CHECK_HOST(false) << "the quantizing push dispatch needs an SM100+ target (cvt .e2m1x2)";
#endif
    auto n = SymbolicSize{"num_tokens"};
    auto rows = SymbolicSize{"world_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({n, kHidden}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({1}).with_dtype<float>().with_device(device).verify(global_scale);
    TensorMatcher({rows, kHidden / 2}).with_dtype<uint8_t>().with_device(device).verify(x_out);
    TensorMatcher({rows, kHidden / 16}).with_dtype<uint8_t>().with_device(device).verify(x_sf_out);
    const auto* gs = static_cast<const float*>(global_scale.data_ptr());
    if (early) {
      launch_dispatch<true, true, true>(
          n, rows, device, x, nullptr, ids, weights, x_out, x_sf_out.data_ptr(), ids_out, weights_out, peers,
          counter, rank, rows_per_src, m_cap, experts_per_rank, num_blocks, gs);
    } else {
      launch_dispatch<true, true, false>(
          n, rows, device, x, nullptr, ids, weights, x_out, x_sf_out.data_ptr(), ids_out, weights_out, peers,
          counter, rank, rows_per_src, m_cap, experts_per_rank, num_blocks, gs);
    }
  }

  /// `dispatch` that also writes FlashInfer CuTe DSL moe_sort's outputs for the receive rows at routing tile
  /// 2^tile_log2 over this rank's experts [rank * experts_per_rank, +experts_per_rank): tile_to_expert and
  /// tile_mn_limit [tiles] i32, e2p [W*M, K] i32, p2e [tiles << tile_log2] i32, total_padded and num_tiles [1] i32,
  /// sized as moe_sort sizes them. The paired combine must zero the kept headers (its `rearm_inbox`).
  static void dispatch_route(
      TensorView x,
      TensorView x_sf,
      TensorView ids,
      TensorView weights,
      TensorView x_out,
      TensorView x_sf_out,
      TensorView ids_out,
      TensorView weights_out,
      TensorView tile_to_expert,
      TensorView tile_mn_limit,
      TensorView e2p,
      TensorView p2e,
      TensorView total_padded,
      TensorView num_tiles,
      TensorView peers,
      TensorView counter,
      int64_t rank,
      int64_t rows_per_src,
      int64_t m_cap,
      int64_t experts_per_rank,
      int64_t num_blocks,
      int64_t tile_log2) {
    using namespace host;
    auto n = SymbolicSize{"num_tokens"};
    auto rows = SymbolicSize{"world_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({n, kHidden / 2}).with_dtype<uint8_t>().with_device(device).verify(x);
    TensorMatcher({n, kHidden / 16}).with_dtype<uint8_t>().with_device(device).verify(x_sf);
    TensorMatcher({rows, kHidden / 2}).with_dtype<uint8_t>().with_device(device).verify(x_out);
    TensorMatcher({rows, kHidden / 16}).with_dtype<uint8_t>().with_device(device).verify(x_sf_out);
    const auto route = route_params(
        device,
        kWorld * rows_per_src,
        tile_to_expert,
        tile_mn_limit,
        e2p,
        p2e,
        total_padded,
        num_tiles,
        experts_per_rank,
        tile_log2);
    launch_dispatch<true, false, false, true>(
        n,
        rows,
        device,
        x,
        x_sf.data_ptr(),
        ids,
        weights,
        x_out,
        x_sf_out.data_ptr(),
        ids_out,
        weights_out,
        peers,
        counter,
        rank,
        rows_per_src,
        m_cap,
        experts_per_rank,
        num_blocks,
        nullptr,
        route);
  }

  /// `dispatch_quant` with the routing outputs of `dispatch_route`.
  static void dispatch_quant_route(
      TensorView x,
      TensorView global_scale,
      TensorView ids,
      TensorView weights,
      TensorView x_out,
      TensorView x_sf_out,
      TensorView ids_out,
      TensorView weights_out,
      TensorView tile_to_expert,
      TensorView tile_mn_limit,
      TensorView e2p,
      TensorView p2e,
      TensorView total_padded,
      TensorView num_tiles,
      TensorView peers,
      TensorView counter,
      int64_t rank,
      int64_t rows_per_src,
      int64_t m_cap,
      int64_t experts_per_rank,
      int64_t num_blocks,
      bool early,
      int64_t tile_log2) {
    using namespace host;
#if !SGL_ARCH_BLACKWELL_OR_GREATER
    CHECK_HOST(false) << "the quantizing push dispatch needs an SM100+ target (cvt .e2m1x2)";
#endif
    auto n = SymbolicSize{"num_tokens"};
    auto rows = SymbolicSize{"world_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({n, kHidden}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({1}).with_dtype<float>().with_device(device).verify(global_scale);
    TensorMatcher({rows, kHidden / 2}).with_dtype<uint8_t>().with_device(device).verify(x_out);
    TensorMatcher({rows, kHidden / 16}).with_dtype<uint8_t>().with_device(device).verify(x_sf_out);
    const auto* gs = static_cast<const float*>(global_scale.data_ptr());
    const auto route = route_params(
        device,
        kWorld * rows_per_src,
        tile_to_expert,
        tile_mn_limit,
        e2p,
        p2e,
        total_padded,
        num_tiles,
        experts_per_rank,
        tile_log2);
    if (early) {
      launch_dispatch<true, true, true, true>(
          n, rows, device, x, nullptr, ids, weights, x_out, x_sf_out.data_ptr(), ids_out, weights_out, peers,
          counter, rank, rows_per_src, m_cap, experts_per_rank, num_blocks, gs, route);
    } else {
      launch_dispatch<true, true, false, true>(
          n, rows, device, x, nullptr, ids, weights, x_out, x_sf_out.data_ptr(), ids_out, weights_out, peers,
          counter, rank, rows_per_src, m_cap, experts_per_rank, num_blocks, gs, route);
    }
  }

  /// The routing outputs of a routed dispatch over `world_rows` receive rows, checked against moe_sort's sizes
  /// (FlashInfer's get_max_num_tiles bound for W*M*K entries over `experts_per_rank` experts).
  static moe_a2a_push::DispatchParams route_params(
      host::SymbolicDevice& device,
      int64_t world_rows,
      TensorView tile_to_expert,
      TensorView tile_mn_limit,
      TensorView e2p,
      TensorView p2e,
      TensorView total_padded,
      TensorView num_tiles,
      int64_t experts_per_rank,
      int64_t tile_log2) {
    using namespace host;
    auto tiles = SymbolicSize{"tiles"};
    auto permuted = SymbolicSize{"permuted_rows"};
    TensorMatcher({tiles}).with_dtype<int32_t>().with_device(device).verify(tile_to_expert);
    TensorMatcher({tiles}).with_dtype<int32_t>().with_device(device).verify(tile_mn_limit);
    TensorMatcher({world_rows, kTopK}).with_dtype<int32_t>().with_device(device).verify(e2p);
    TensorMatcher({permuted}).with_dtype<int32_t>().with_device(device).verify(p2e);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(total_padded);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(num_tiles);
    CHECK_HOST(experts_per_rank >= 1 && experts_per_rank <= moe_a2a_push::kMaxRouteLocal)
        << "the routed dispatch holds at most " << moe_a2a_push::kMaxRouteLocal << " local experts";
    CHECK_HOST(tile_log2 >= 0 && tile_log2 <= 10) << "routing tile 2^" << tile_log2;
    const int64_t entries = world_rows * kTopK;
    CHECK_HOST(entries < (int64_t{1} << 24)) << "a rank within an expert must fit 24 bits";
    const int64_t need_tiles = entries <= experts_per_rank
                                   ? entries
                                   : (entries + ((int64_t{1} << tile_log2) - 1) * experts_per_rank) >> tile_log2;
    CHECK_HOST(tiles.unwrap() >= need_tiles && permuted.unwrap() >= (need_tiles << tile_log2))
        << "routing outputs too small for " << world_rows << " receive rows";
    moe_a2a_push::DispatchParams p{};
    p.tile_to_expert = static_cast<int32_t*>(tile_to_expert.data_ptr());
    p.tile_mn_limit = static_cast<int32_t*>(tile_mn_limit.data_ptr());
    p.e2p = static_cast<int32_t*>(e2p.data_ptr());
    p.p2e = static_cast<int32_t*>(p2e.data_ptr());
    p.total_padded = static_cast<int32_t*>(total_padded.data_ptr());
    p.num_tiles = static_cast<int32_t*>(num_tiles.data_ptr());
    p.tile_log2 = static_cast<uint32_t>(tile_log2);
    return p;
  }

  /// BF16: x [n, H] bf16 -> x_out [W*M, H] bf16; the rest as `dispatch`.
  static void dispatch_bf16(
      TensorView x,
      TensorView ids,
      TensorView weights,
      TensorView x_out,
      TensorView ids_out,
      TensorView weights_out,
      TensorView peers,
      TensorView counter,
      int64_t rank,
      int64_t rows_per_src,
      int64_t m_cap,
      int64_t experts_per_rank,
      int64_t num_blocks) {
    using namespace host;
    auto n = SymbolicSize{"num_tokens"};
    auto rows = SymbolicSize{"world_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({n, kHidden}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({rows, kHidden}).with_dtype<bf16_t>().with_device(device).verify(x_out);
    launch_dispatch<false>(
        n,
        rows,
        device,
        x,
        nullptr,
        ids,
        weights,
        x_out,
        nullptr,
        ids_out,
        weights_out,
        peers,
        counter,
        rank,
        rows_per_src,
        m_cap,
        experts_per_rank,
        num_blocks);
  }

  template <bool kFp4, bool kQuantIn = false, bool kEarlyPayload = false, bool kRoute = false>
  static void launch_dispatch(
      host::SymbolicSize& n,
      host::SymbolicSize& rows,
      host::SymbolicDevice& device,
      TensorView x,
      void* x_sf,
      TensorView ids,
      TensorView weights,
      TensorView x_out,
      void* x_sf_out,
      TensorView ids_out,
      TensorView weights_out,
      TensorView peers,
      TensorView counter,
      int64_t rank,
      int64_t rows_per_src,
      int64_t m_cap,
      int64_t experts_per_rank,
      int64_t num_blocks,
      const float* global_scale = nullptr,
      const moe_a2a_push::DispatchParams& route = {}) {
    using namespace host;
    using L = moe_a2a_push::Layout<kHidden, kTopK, kFp4>;
    TensorMatcher({n, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({n, kTopK}).with_dtype<float>().with_device(device).verify(weights);
    TensorMatcher({rows, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids_out);
    TensorMatcher({rows, kTopK}).with_dtype<float>().with_device(device).verify(weights_out);
    TensorMatcher({1}).with_dtype<int64_t>().with_device(device).verify(counter);
    CHECK_HOST(rank >= 0 && rank < kWorld);
    CHECK_HOST(rows_per_src >= 1 && rows_per_src <= m_cap) << "rows per source exceed the inbox capacity";
    CHECK_HOST(n.unwrap() <= rows_per_src);
    CHECK_HOST(rows.unwrap() == kWorld * rows_per_src);
    CHECK_HOST(experts_per_rank > 0);

    moe_a2a_push::DispatchParams p = route;
    p.x = static_cast<const uint8_t*>(x.data_ptr());
    p.x_sf = static_cast<const uint8_t*>(x_sf);
    p.global_scale = global_scale;
    p.ids = static_cast<const int32_t*>(ids.data_ptr());
    p.weights = static_cast<const float*>(weights.data_ptr());
    p.x_out = static_cast<uint8_t*>(x_out.data_ptr());
    p.x_sf_out = static_cast<uint8_t*>(x_sf_out);
    p.ids_out = static_cast<int32_t*>(ids_out.data_ptr());
    p.weights_out = static_cast<float*>(weights_out.data_ptr());
    read_peers(peers, p.inbox);
    p.counter = static_cast<moe_a2a_push::EpochCounter*>(counter.data_ptr());
    p.src_bytes = m_cap * L::kRecordBytes;
    p.phase_bytes = kWorld * p.src_bytes;
    p.num_tokens = static_cast<uint32_t>(n.unwrap());
    p.rows_per_src = static_cast<uint32_t>(rows_per_src);
    p.rank = static_cast<uint32_t>(rank);
    p.experts_per_rank = static_cast<uint32_t>(experts_per_rank);
    const auto kernel =
        moe_a2a_push::dispatch_kernel<kWorld, kHidden, kTopK, kFp4, kQuantIn, kEarlyPayload, kRoute, kUsePDL>;
    // A routed dispatch adds its routing CTA after the data CTAs.
    const uint32_t blocks = grid(num_blocks, kWorld * rows_per_src) + (kRoute ? 1 : 0);
    LaunchKernel(blocks, moe_a2a_push::kThreads, x.device()).enable_pdl(kUsePDL)(kernel, p);
  }

  /// The kept headers a combine zeroes: those of this rank's NVFP4 dispatch inbox at device address `inbox` after
  /// a routed dispatch, none when `inbox` is 0.
  static moe_a2a_push::HeaderRearm header_rearm(int64_t inbox, int64_t m_cap) {
    using L = moe_a2a_push::Layout<kHidden, kTopK, true>;
    moe_a2a_push::HeaderRearm r{};
    r.inbox = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(inbox));
    r.src_bytes = m_cap * L::kRecordBytes;
    r.phase_bytes = kWorld * r.src_bytes;
    return r;
  }

  /// moe_out [W*M, H] bf16, ids_recv [W*M, K] (dispatch's ids_out), ids [n, K] -> out [n, H] bf16.
  /// `rearm_inbox`: see `header_rearm`.
  static void combine(
      TensorView moe_out,
      TensorView ids_recv,
      TensorView ids,
      TensorView out,
      TensorView peers,
      TensorView counter,
      int64_t rank,
      int64_t rows_per_src,
      int64_t m_cap,
      int64_t experts_per_rank,
      int64_t num_blocks,
      int64_t rearm_inbox) {
    using namespace host;
    auto n = SymbolicSize{"num_tokens"};
    auto rows = SymbolicSize{"world_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({rows, kHidden}).with_dtype<bf16_t>().with_device(device).verify(moe_out);
    TensorMatcher({rows, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids_recv);
    TensorMatcher({n, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({n, kHidden}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({1}).with_dtype<int64_t>().with_device(device).verify(counter);
    CHECK_HOST(rank >= 0 && rank < kWorld);
    CHECK_HOST(rows_per_src >= 1 && rows_per_src <= m_cap) << "rows per source exceed the inbox capacity";
    CHECK_HOST(n.unwrap() <= rows_per_src);
    CHECK_HOST(rows.unwrap() == kWorld * rows_per_src);
    CHECK_HOST(experts_per_rank > 0);

    moe_a2a_push::CombineParams p{};
    p.moe_out = static_cast<const bf16_t*>(moe_out.data_ptr());
    p.ids_recv = static_cast<const int32_t*>(ids_recv.data_ptr());
    p.ids = static_cast<const int32_t*>(ids.data_ptr());
    p.out = static_cast<bf16_t*>(out.data_ptr());
    read_peers(peers, p.inbox);
    p.counter = static_cast<moe_a2a_push::EpochCounter*>(counter.data_ptr());
    p.src_bytes = m_cap * Row::kRowBytes;
    p.phase_bytes = kWorld * p.src_bytes;
    p.num_tokens = static_cast<uint32_t>(n.unwrap());
    p.rows_per_src = static_cast<uint32_t>(rows_per_src);
    p.rank = static_cast<uint32_t>(rank);
    p.experts_per_rank = static_cast<uint32_t>(experts_per_rank);
    p.rearm = header_rearm(rearm_inbox, m_cap);
    const auto kernel = moe_a2a_push::combine_kernel<kWorld, kHidden, kTopK, kUsePDL>;
    constexpr int64_t kChunks = (Row::kRowVecs + moe_a2a_push::kThreads - 1) / moe_a2a_push::kThreads;
    const int64_t work = std::max<int64_t>(kWorld * rows_per_src, n.unwrap() * kChunks);
    LaunchKernel(grid(num_blocks, work), moe_a2a_push::kThreads, moe_out.device()).enable_pdl(kUsePDL)(kernel, p);
  }

  /// `combine` of the rows FlashInfer's CuTe DSL moe_unpermute would write: expert_rows [P, H] bf16 (GEMM2's
  /// permuted rows, or [W*M*K, H] rows indexed by expanded index when `expanded`), row_map [W*M, K] i32
  /// (expanded -> permuted, -1 = expert not here), scales [W*M, K] f32, ids_recv [W*M, K], ids [n, K] ->
  /// out [n, H] bf16; with `add_out`, out holds an addend on entry and gets addend + combine (a BF16 add_).
  /// `routing_ready`: the caller guarantees row_map / scales / ids_recv are complete before the PDL predecessor
  /// signals this grid (true after the CuTe DSL MoE's GEMM2), so they are read before the PDL wait.
  /// `rearm_inbox`: see `header_rearm`.
  static void finalize_combine(
      TensorView expert_rows,
      TensorView row_map,
      TensorView scales,
      TensorView ids_recv,
      TensorView ids,
      TensorView out,
      TensorView peers,
      TensorView counter,
      int64_t rank,
      int64_t rows_per_src,
      int64_t m_cap,
      int64_t experts_per_rank,
      int64_t num_blocks,
      bool expanded,
      bool add_out,
      bool routing_ready,
      int64_t rearm_inbox) {
    using namespace host;
    auto n = SymbolicSize{"num_tokens"};
    auto rows = SymbolicSize{"world_rows"};
    auto permuted = SymbolicSize{"expert_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({permuted, kHidden}).with_dtype<bf16_t>().with_device(device).verify(expert_rows);
    TensorMatcher({rows, kTopK}).with_dtype<int32_t>().with_device(device).verify(row_map);
    TensorMatcher({rows, kTopK}).with_dtype<float>().with_device(device).verify(scales);
    TensorMatcher({rows, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids_recv);
    TensorMatcher({n, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({n, kHidden}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({1}).with_dtype<int64_t>().with_device(device).verify(counter);
    CHECK_HOST(rank >= 0 && rank < kWorld);
    CHECK_HOST(rows_per_src >= 1 && rows_per_src <= m_cap) << "rows per source exceed the inbox capacity";
    CHECK_HOST(n.unwrap() <= rows_per_src);
    CHECK_HOST(rows.unwrap() == kWorld * rows_per_src);
    CHECK_HOST(!expanded || permuted.unwrap() >= rows.unwrap() * kTopK) << "expanded rows must cover W*M*K";
    CHECK_HOST(experts_per_rank > 0);

    moe_a2a_push::FinalizeCombineParams p{};
    p.expert_rows = static_cast<const bf16_t*>(expert_rows.data_ptr());
    p.row_map = static_cast<const int32_t*>(row_map.data_ptr());
    p.scales = static_cast<const float*>(scales.data_ptr());
    p.ids_recv = static_cast<const int32_t*>(ids_recv.data_ptr());
    p.ids = static_cast<const int32_t*>(ids.data_ptr());
    p.out = static_cast<bf16_t*>(out.data_ptr());
    read_peers(peers, p.inbox);
    p.counter = static_cast<moe_a2a_push::EpochCounter*>(counter.data_ptr());
    p.src_bytes = m_cap * Row::kRowBytes;
    p.phase_bytes = kWorld * p.src_bytes;
    p.num_tokens = static_cast<uint32_t>(n.unwrap());
    p.rows_per_src = static_cast<uint32_t>(rows_per_src);
    p.rank = static_cast<uint32_t>(rank);
    p.experts_per_rank = static_cast<uint32_t>(experts_per_rank);
    p.add_out = add_out;
    p.rearm = header_rearm(rearm_inbox, m_cap);
    const auto kernel = [&] {
      using namespace moe_a2a_push;
      if (expanded) {
        return routing_ready ? finalize_combine_kernel<kWorld, kHidden, kTopK, true, true, kUsePDL>
                             : finalize_combine_kernel<kWorld, kHidden, kTopK, true, false, kUsePDL>;
      }
      return routing_ready ? finalize_combine_kernel<kWorld, kHidden, kTopK, false, true, kUsePDL>
                           : finalize_combine_kernel<kWorld, kHidden, kTopK, false, false, kUsePDL>;
    }();
    constexpr int64_t kChunks = (Row::kRowVecs + moe_a2a_push::kThreads - 1) / moe_a2a_push::kThreads;
    const int64_t work = std::max<int64_t>(kWorld * rows_per_src, n.unwrap()) * kChunks;
    LaunchKernel(grid(num_blocks, work), moe_a2a_push::kThreads, out.device()).enable_pdl(kUsePDL)(kernel, p);
  }
};

}  // namespace sglang
