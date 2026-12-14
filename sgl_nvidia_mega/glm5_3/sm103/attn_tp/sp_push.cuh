// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Portions Copyright 2023-2024 SGLang Team (Apache-2.0)
// Adapted from SGLang (Apache-2.0, SGLang Team): python/sglang/kernels/jit/csrc/kimi_k3/comm/sp_collective.cuh
// (reduce_scatter_res_kernel, SPCollectiveKernel).
//
// Attention-TP collectives of the GLM-5.3 DP-attention step (BF16) that extend SGLang's SP collectives, one kernel
// and one round each, over the attention-TP group's Lamport push plane: SGLang's shared symmetric workspace, whose
// every rank holds [phase][src][slot_bytes] slots, plus a rank-local EpochCounter phase word
// (sgl_kernel/distributed/communicator.cuh). The plain reduce-scatter and all-gathers are SGLang's own
// (sp_collective.cuh) on the same plane.
//
//   reduce_scatter_add_rmsnorm(_pushed): [world * rows, width] partial sums -> this rank's [rows, width] as SGLang's
//     reduce_scatter_res computes it (every input vector written once, to the rank that owns its row shard; the
//     owner sums the world producer slots in fp32 in rank order), then the residual add and RMSNorm of each row in
//     the same launch: one CTA per row, or a 3-CTA cluster per 6144-wide row. _pushed: a fused GEMM epilogue already
//     stored the partial rows in their owners' slots; only the receive runs.
//
// Every kernel reads the phase after its PDL wait, commits it once per grid on its way out and restores the empty
// marker in every slot it read, so it stays protocol-compatible with every other kernel on the plane (SGLang's
// custom all-reduce shares it).

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/ptx.cuh>

#include <cooperative_groups.h>

#include <cstdint>
#include <optional>

namespace sglang {

namespace glm53_attn_tp {

using device::distributed::EpochCounter;

struct Params {
  const uint8_t* input;
  uint8_t* output;
  uint8_t* push_workspaces[device::distributed::kMaxWorldSize];
  EpochCounter* counter;
  int64_t stride_bytes;
  uint32_t rank;
  uint32_t local_vecs;
};

/// The 16 B staging vector, viewed as the 4 u32 words the Lamport marker protocol tests. See LamportTrait in
/// distributed/communicator.cuh.
using Lamport = device::distributed::LamportTrait<bf16_t, 8, /*kAtom=*/4>;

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

template <typename Vec>
SGL_DEVICE Vec empty_vec() {
  Vec vec;
  Lamport::fill_pos_zero(vec.data());
  return vec;
}

/// RMSNorm operands of the reduce_scatter_add_rmsnorm kernels: `residual` holds this rank's shard rows (read, then
/// overwritten with the new residual); `gamma` holds one row of `row_vecs` 16 B vectors.
struct NormParams {
  const uint8_t* gamma;
  uint8_t* residual;
  float eps;
  uint32_t row_vecs;
};

/// SGLang's reduce_scatter_res_kernel without a residual (rs = bf16 of the fp32 sum over ranks in rank order),
/// then the residual add and RMSNorm of each `row_vecs`-vector row in the same launch. One CTA
/// per row (rows strided over the grid); a row's vectors are spread over the CTA's threads, at most kMaxVecsPerThread
/// each. With rs the plain reduce-scatter's bf16 value and x = rs + residual in fp32, it writes bf16(x) to the
/// residual and bf16(x * rsqrt(mean(x^2) + eps) * gamma) to the output, as an RS followed by a fused add + RMSNorm
/// would.
template <uint32_t kWorldSize, bool kUsePDL, uint32_t kMaxVecsPerThread>
__global__ void
reduce_scatter_add_rmsnorm_kernel(const __grid_constant__ Params params, const __grid_constant__ NormParams norm) {
  using vec_t = device::AlignedVector<bf16x2_t, 4>;  // 16 B

  device::PDLWaitPrimary<kUsePDL>();

  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t num_threads = gridDim.x * blockDim.x;
  const uint32_t phase = params.counter->load();
  const auto phase_offset = phase * kWorldSize * params.stride_bytes;
  const auto producer_offset = phase_offset + params.rank * params.stride_bytes;

  // Each vector goes only to the rank that owns its row shard.
  for (uint32_t vid = tid; vid < kWorldSize * params.local_vecs; vid += num_threads) {
    const uint32_t dst_rank = vid / params.local_vecs;
    const uint32_t local_vid = vid - dst_rank * params.local_vecs;
    vec_t vec;
    device::ptx::ld_global_16B(vec, params.input, vid);
    Lamport::clear_pos_zero(vec.data());
    device::ptx::st_relaxed_16B(vec, params.push_workspaces[dst_rank] + producer_offset, local_vid);
  }

  device::PDLTriggerSecondary<kUsePDL>();

  const auto poll_base = params.push_workspaces[params.rank] + phase_offset;
  const auto zero = empty_vec<vec_t>();
  const uint32_t rows = params.local_vecs / norm.row_vecs;
  const float inv_width = 1.0f / static_cast<float>(norm.row_vecs * 8);
  __shared__ float warp_sums[32];
  for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
    fp32x2_t x[kMaxVecsPerThread][4];
    float sumsq = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < kMaxVecsPerThread; ++i) {
      const uint32_t col = threadIdx.x + i * blockDim.x;
      if (col < norm.row_vecs) {
        const uint32_t vid = row * norm.row_vecs + col;
        vec_t vec[kWorldSize];
        WaitClock clock;
        do {
          bool empty = false;
#pragma unroll
          for (uint32_t rank = 0; rank < kWorldSize; ++rank) {
            device::ptx::ld_relaxed_16B(vec[rank], poll_base + rank * params.stride_bytes, vid);
            empty |= Lamport::has_pos_zero(vec[rank].data());
          }
          if (!empty) break;
          clock.tick();
        } while (true);
        const vec_t rs = device::reduce_vec(vec);
        vec_t res;
        device::ptx::ld_global_16B(res, norm.residual, vid);
        vec_t new_res;
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const auto a = device::cast<fp32x2_t>(rs[j]);
          const auto b = device::cast<fp32x2_t>(res[j]);
          x[i][j] = fp32x2_t{a.x + b.x, a.y + b.y};
          new_res[j] = device::cast<bf16x2_t>(x[i][j]);
          sumsq += x[i][j].x * x[i][j].x + x[i][j].y * x[i][j].y;
        }
        device::ptx::st_global_16B(new_res, norm.residual, vid);
#pragma unroll
        for (uint32_t rank = 0; rank < kWorldSize; ++rank) {
          device::ptx::st_global_16B(zero, poll_base + rank * params.stride_bytes, vid);
        }
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sumsq += __shfl_xor_sync(0xffffffffu, sumsq, offset);
    }
    if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = sumsq;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t w = 0; w < (blockDim.x + 31) / 32; ++w)
      total += warp_sums[w];
    // warp_sums is rewritten for the next row only after every thread has read it
    __syncthreads();
    const float scale = rsqrtf(total * inv_width + norm.eps);
#pragma unroll
    for (uint32_t i = 0; i < kMaxVecsPerThread; ++i) {
      const uint32_t col = threadIdx.x + i * blockDim.x;
      if (col < norm.row_vecs) {
        vec_t gamma;
        device::ptx::ld_global_16B(gamma, norm.gamma, col);
        vec_t out;
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const auto w = device::cast<fp32x2_t>(gamma[j]);
          out[j] = device::cast<bf16x2_t>(fp32x2_t{x[i][j].x * scale * w.x, x[i][j].y * scale * w.y});
        }
        device::ptx::st_global_16B(out, params.output, row * norm.row_vecs + col);
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) params.counter->commit();
}

/// reduce_scatter_add_rmsnorm_kernel with each kRowVecs-vector row spread over a kClusterSize-CTA cluster, one
/// vector per thread; the row's sum of squares is combined over distributed shared memory. Same per-element math,
/// only the sum-of-squares order differs. Grid: a multiple of kClusterSize CTAs, rows strided over the clusters.
/// kPushed: a fused GEMM epilogue already stored every rank's rows into their owners' slots of the current phase
/// (zero words rewritten as clear_pos_zero does) and read the phase after its own PDL wait; only the poll, add,
/// norm, clear and commit remain. The PDL wait stays: the producer's grid completes before the first poll.
template <uint32_t kWorldSize, bool kUsePDL, uint32_t kRowVecs, uint32_t kClusterSize, bool kPushed>
__global__ __launch_bounds__(kRowVecs / kClusterSize)
    __cluster_dims__(kClusterSize, 1, 1) void reduce_scatter_add_rmsnorm_cluster_kernel(
        const __grid_constant__ Params params, const __grid_constant__ NormParams norm) {
  namespace cg = cooperative_groups;
  using vec_t = device::AlignedVector<bf16x2_t, 4>;  // 16 B
  constexpr uint32_t kBlockSize = kRowVecs / kClusterSize;
  constexpr uint32_t kNumWarps = kBlockSize / 32;
  static_assert(kRowVecs % kClusterSize == 0 && kBlockSize % 32 == 0);

  device::PDLWaitPrimary<kUsePDL>();

  const uint32_t tid = blockIdx.x * kBlockSize + threadIdx.x;
  const uint32_t num_threads = gridDim.x * kBlockSize;
  const uint32_t phase = params.counter->load();
  const auto phase_offset = phase * kWorldSize * params.stride_bytes;
  const auto producer_offset = phase_offset + params.rank * params.stride_bytes;

  // The cluster leader commits for its cluster, so every CTA must have read the phase first; the same barrier
  // phase also guarantees all peer CTAs are running before the first distributed shared memory store.
  asm volatile("" ::"r"(phase));
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  for (uint32_t vid = tid; !kPushed && vid < kWorldSize * params.local_vecs; vid += num_threads) {
    const uint32_t dst_rank = vid / params.local_vecs;
    const uint32_t local_vid = vid - dst_rank * params.local_vecs;
    vec_t vec;
    device::ptx::ld_global_16B(vec, params.input, vid);
    Lamport::clear_pos_zero(vec.data());
    device::ptx::st_relaxed_16B(vec, params.push_workspaces[dst_rank] + producer_offset, local_vid);
  }

  device::PDLTriggerSecondary<kUsePDL>();

  const auto cluster = cg::this_cluster();
  const uint32_t cluster_rank = blockIdx.x % kClusterSize;
  const uint32_t col = cluster_rank * kBlockSize + threadIdx.x;
  const uint32_t rows = params.local_vecs / kRowVecs;
  const uint32_t num_clusters = gridDim.x / kClusterSize;
  const auto poll_base = params.push_workspaces[params.rank] + phase_offset;
  const auto zero = empty_vec<vec_t>();
  constexpr float kInvWidth = 1.0f / static_cast<float>(kRowVecs * 8);
  vec_t gamma;
  device::ptx::ld_global_16B(gamma, norm.gamma, col);
  // [parity][source CTA][warp]: every CTA receives all partials, so no CTA reads remote memory; the parity
  // double buffer lets a CTA write row r + 1's partials while a peer may still be reading row r's.
  __shared__ alignas(16) float partials[2][kClusterSize][kNumWarps];
  uint32_t parity = 0;
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");

  for (uint32_t row = blockIdx.x / kClusterSize; row < rows; row += num_clusters) {
    const uint32_t vid = row * kRowVecs + col;
    vec_t vec[kWorldSize];
    WaitClock clock;
    do {
      bool empty = false;
#pragma unroll
      for (uint32_t rank = 0; rank < kWorldSize; ++rank) {
        device::ptx::ld_relaxed_16B(vec[rank], poll_base + rank * params.stride_bytes, vid);
        empty |= Lamport::has_pos_zero(vec[rank].data());
      }
      if (!empty) break;
      clock.tick();
    } while (true);
    const vec_t rs = device::reduce_vec(vec);
    vec_t res;
    device::ptx::ld_global_16B(res, norm.residual, vid);
    fp32x2_t x[4];
    vec_t new_res;
    float sumsq = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto a = device::cast<fp32x2_t>(rs[j]);
      const auto b = device::cast<fp32x2_t>(res[j]);
      x[j] = fp32x2_t{a.x + b.x, a.y + b.y};
      new_res[j] = device::cast<bf16x2_t>(x[j]);
      sumsq += x[j].x * x[j].x + x[j].y * x[j].y;
    }
    device::ptx::st_global_16B(new_res, norm.residual, vid);
#pragma unroll
    for (uint32_t rank = 0; rank < kWorldSize; ++rank) {
      device::ptx::st_global_16B(zero, poll_base + rank * params.stride_bytes, vid);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sumsq += __shfl_xor_sync(0xffffffffu, sumsq, offset);
    }
    auto& slots = partials[parity];
    parity ^= 1;
    const uint32_t lane = threadIdx.x & 31;
    if (lane < kClusterSize) {
      *cluster.map_shared_rank(&slots[cluster_rank][threadIdx.x >> 5], lane) = sumsq;
    }
    cluster.sync();
    float total = 0.0f;
#pragma unroll
    for (uint32_t src = 0; src < kClusterSize; ++src) {
#pragma unroll
      for (uint32_t w = 0; w < kNumWarps; ++w)
        total += slots[src][w];
    }
    const float scale = rsqrtf(total * kInvWidth + norm.eps);
    vec_t out;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto w = device::cast<fp32x2_t>(gamma[j]);
      out[j] = device::cast<bf16x2_t>(fp32x2_t{x[j].x * scale * w.x, x[j].y * scale * w.y});
    }
    device::ptx::st_global_16B(out, params.output, vid);
  }

  if (cluster_rank == 0 && threadIdx.x == 0) params.counter->commit(blockIdx.x / kClusterSize, num_clusters);
}

}  // namespace glm53_attn_tp

/// Host launchers of the kernels above for kWorldSize ranks (one JIT module per world size). Every launcher takes
/// the group's Communicator (SGLang's `sgl.distributed.Communicator` object over the shared workspace) and flat
/// (1-D) BF16 tensors; the slot stride and phase word come from its push plane.
template <uint32_t kWorldSize, bool kUsePDL>
struct Glm53AttnTpPushKernel {
  using TensorView = tvm::ffi::TensorView;
  using CommunicatorRef = host::distributed::CommunicatorRef;
  static_assert(1 < kWorldSize && kWorldSize <= device::distributed::kMaxWorldSize);

  /// Shape checks shared by every launcher: `full` holds kWorldSize shards of `local`'s size (and `local_residual`,
  /// when given, one shard); the shard is whole 16 B vectors.
  static glm53_attn_tp::Params make_params(
      const host::distributed::CommunicatorObj& comm,
      TensorView full,
      TensorView local,
      std::optional<TensorView> local_residual = std::nullopt) {
    using namespace host;
    auto full_elems = SymbolicSize{"full_elems"};
    auto local_elems = SymbolicSize{"local_elems"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({full_elems}).with_dtype<bf16_t>().with_device(device).verify(full);
    TensorMatcher({local_elems}).with_dtype<bf16_t>().with_device(device).verify(local);
    if (local_residual.has_value()) {
      TensorMatcher({local_elems}).with_dtype<bf16_t>().with_device(device).verify(local_residual.value());
    }
    CHECK_HOST(comm.get_world_size() == kWorldSize);
    CHECK_HOST(local_elems.unwrap() > 0);
    CHECK_HOST(full_elems.unwrap() == local_elems.unwrap() * kWorldSize);
    CHECK_HOST(local_elems.unwrap() % 8 == 0) << "local shard bytes must be 16B aligned";
    glm53_attn_tp::Params params{};
    params.rank = comm.get_rank();
    params.local_vecs = static_cast<uint32_t>(local_elems.unwrap() * sizeof(bf16_t) / 16);
    return params;
  }

  static void bind_push(glm53_attn_tp::Params& params, const host::distributed::PushPlaneObj& push) {
    CHECK_HOST(int64_t(params.local_vecs) * 16 <= push.slot_bytes) << "local shard exceeds a push slot";
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      params.push_workspaces[i] = push.workspaces[i];
    }
    params.counter = push.counter;
    params.stride_bytes = push.slot_bytes;
  }

  static void check_push_launch(int64_t num_blocks, int64_t block_size) {
    CHECK_HOST(num_blocks > 0);
    // The RS reduction keeps one 16B vector per producer in registers.
    // 1024-thread CTAs exceed the GB300 launch resource limit.
    CHECK_HOST(block_size >= 32 && block_size <= 512 && block_size % 32 == 0);
  }

  /// Rows of up to kMaxNormVecsPerThread * block_size 16 B vectors (8192 bf16 at 256 threads).
  /// cluster_size 1: one CTA per row. 3: each 6144-wide row over a 3-CTA cluster of 256 threads.
  static constexpr uint32_t kMaxNormVecsPerThread = 4;
  // The one cluster shape: 6144 bf16 = 768 vectors = 3 CTAs x 256 threads.
  static constexpr uint32_t kClusterRowVecs = 768;
  static constexpr uint32_t kClusterSize = 3;

  static void reduce_scatter_add_rmsnorm(
      CommunicatorRef ref,
      TensorView input,
      TensorView output,
      TensorView residual,
      TensorView gamma,
      double eps,
      int64_t num_blocks,
      int64_t block_size,
      int64_t cluster_size) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();
    check_push_launch(num_blocks, block_size);
    auto params = make_params(*ref.get(), input, output, residual);
    bind_push(params, push);
    params.input = static_cast<const uint8_t*>(input.data_ptr());
    params.output = static_cast<uint8_t*>(output.data_ptr());
    auto width = SymbolicSize{"width"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({width}).with_dtype<bf16_t>().with_device(device).verify(gamma);
    CHECK_HOST(width.unwrap() % 8 == 0) << "row width must be a multiple of 8 bf16";
    const auto row_vecs = static_cast<uint32_t>(width.unwrap() / 8);
    CHECK_HOST(params.local_vecs % row_vecs == 0) << "the shard is not whole rows";
    CHECK_HOST(row_vecs <= kMaxNormVecsPerThread * block_size) << "row too wide for the CTA";
    const glm53_attn_tp::NormParams norm{
        .gamma = static_cast<const uint8_t*>(gamma.data_ptr()),
        .residual = static_cast<uint8_t*>(residual.data_ptr()),
        .eps = static_cast<float>(eps),
        .row_vecs = row_vecs,
    };
    if (cluster_size == 1) {
      const auto kernel = glm53_attn_tp::reduce_scatter_add_rmsnorm_kernel<kWorldSize, kUsePDL, kMaxNormVecsPerThread>;
      host::LaunchKernel(num_blocks, block_size, input.device()).enable_pdl(kUsePDL)(kernel, params, norm);
      return;
    }
    CHECK_HOST(cluster_size == kClusterSize && row_vecs == kClusterRowVecs)
        << "no cluster variant for " << cluster_size << " CTAs x " << row_vecs << " vectors per row";
    CHECK_HOST(block_size == row_vecs / cluster_size && num_blocks % cluster_size == 0)
        << "a cluster launch needs " << row_vecs / cluster_size << " threads and a multiple of " << cluster_size
        << " CTAs";
    const auto kernel = glm53_attn_tp::
        reduce_scatter_add_rmsnorm_cluster_kernel<kWorldSize, kUsePDL, kClusterRowVecs, kClusterSize, false>;
    host::LaunchKernel(num_blocks, block_size, input.device()).enable_pdl(kUsePDL)(kernel, params, norm);
  }

  /// reduce_scatter_add_rmsnorm for rows a fused producer pushed itself (the cluster kernel's kPushed): `output`
  /// and `residual` = this rank's shard, every rank's slot of the current phase holding its partial rows.
  static void reduce_scatter_add_rmsnorm_pushed(
      CommunicatorRef ref,
      TensorView output,
      TensorView residual,
      TensorView gamma,
      double eps,
      int64_t num_blocks,
      int64_t block_size) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();
    check_push_launch(num_blocks, block_size);
    auto elems = SymbolicSize{"local_elems"};
    auto width = SymbolicSize{"width"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({elems}).with_dtype<bf16_t>().with_device(device).verify(output);
    TensorMatcher({elems}).with_dtype<bf16_t>().with_device(device).verify(residual);
    TensorMatcher({width}).with_dtype<bf16_t>().with_device(device).verify(gamma);
    CHECK_HOST(ref.get()->get_world_size() == kWorldSize);
    CHECK_HOST(elems.unwrap() > 0 && elems.unwrap() % 8 == 0) << "local shard bytes must be 16B aligned";
    CHECK_HOST(width.unwrap() == kClusterRowVecs * 8) << "no pushed variant for row width " << width.unwrap();
    CHECK_HOST(elems.unwrap() % width.unwrap() == 0) << "the shard is not whole rows";
    CHECK_HOST(block_size == kClusterRowVecs / kClusterSize && num_blocks % kClusterSize == 0)
        << "a cluster launch needs 256 threads and 3k CTAs";
    glm53_attn_tp::Params params{};
    params.output = static_cast<uint8_t*>(output.data_ptr());
    params.rank = ref.get()->get_rank();
    params.local_vecs = static_cast<uint32_t>(elems.unwrap() * sizeof(bf16_t) / 16);
    bind_push(params, push);
    const glm53_attn_tp::NormParams norm{
        .gamma = static_cast<const uint8_t*>(gamma.data_ptr()),
        .residual = static_cast<uint8_t*>(residual.data_ptr()),
        .eps = static_cast<float>(eps),
        .row_vecs = kClusterRowVecs,
    };
    const auto kernel = glm53_attn_tp::
        reduce_scatter_add_rmsnorm_cluster_kernel<kWorldSize, kUsePDL, kClusterRowVecs, kClusterSize, true>;
    host::LaunchKernel(num_blocks, block_size, output.device()).enable_pdl(kUsePDL)(kernel, params, norm);
  }
};

}  // namespace sglang
