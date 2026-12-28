// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#pragma once
#include "include/sm100/collective/op_combine_allreduce.cuh"
#include "include/sm100/collective/op_routed_down.cuh"
#include "include/sm100/collective/op_routed_upgate.cuh"
#include "include/sm100/collective/op_router_pack.cuh"

// The expert-grouped routed path (MEGA_MOE_GROUPED=1).
//
// Groups are the D distinct experts of all T x K routes, in ascending order;
// a group's members are the tokens that picked its expert. Its work is
// 12 FC1 tiles (64 gate + 64 up channels each, M128) and 48 FC2 tiles (128 of
// the H output rows each). Routed CTA c takes the contiguous FC1 tiles
// [12Dc/kRouted, 12D(c+1)/kRouted) of the (group, tile) order and a
// contiguous range of FC2 tiles sized so that every CTA's cost (one FC1 tile
// ~ eight FC2 tiles of weight bytes) is about equal: no second pass, and at
// most two groups per range.
//
// The MMA column n is token n: FC1's B operand is all T tokens' packed inputs,
// staged once, and FC2's B operand is the group's members' FC1 outputs (other
// columns zero). Every column's products and every reduction order equal the
// token-parallel build's, so the outputs are bitwise identical.
namespace mega_moe::token_parallel {
// The FC2 barriers in the token-parallel input-scale area; the plan and six
// group tables (FC1 first/last group, FC2 range A first/last, range B
// first/last) at the top of shared memory, above every grouped operand.
constexpr int kAccRing = 12, kFc2Buffers = 4;
constexpr int kAccFull = 256, kAccEmpty = kAccFull + kAccRing * 8, kBReady = kAccEmpty + kAccRing * 8;
constexpr int kFc1Drained = kBReady + kFc2Buffers * 8;
static_assert(kFc1Drained + 8 <= kUpgateFull);
constexpr int kPlan = kSmemBytes - 512, kTables = kPlan + 32, kTableBytes = 32;
static_assert(kTables + 6 * kTableBytes <= kSmemBytes);
// FC2 input-scale words [buffer][token][K64 group], beyond the FC2 B tiles.
constexpr int kGroupedFc2Scales = kGroupedFc2B + kFc2Buffers * kGroupedFc2BBytes;
static_assert(!kGrouped || (kGroupedFc2Scales + kFc2Buffers * T * 12 * 4 <= kPlan &&
                            kGroupedFc1B + kGroupedFc1BBytes <= kPlan));


// FC1 tiles [f0, f1); FC2 tiles: range A [a0, a1), then range B [b0, b1).
struct Plan {
  int f0, f1, a0, a1, b0, b1, groups;
};
__device__ __forceinline__ Plan plan() {
  return *reinterpret_cast<Plan const *>(dynamic_smem() + kPlan);
}
// Table i: [0] group, [1] expert, [2] members, [3] member-token mask, then
// bytes 16..16+T: the route (token x K + pick) of each member token.
__device__ __forceinline__ int const *group_entry(int i) {
  return reinterpret_cast<int const *>(dynamic_smem() + kTables + i * kTableBytes);
}
__device__ __forceinline__ int token_route(int i, int t) {
  return dynamic_smem()[kTables + i * kTableBytes + 16 + t];
}
// The FC1 tiles (twelve per group, in (group, tile) order) go to the CTAs in
// contiguous runs of n1 - 1, the last `big` CTAs taking n1 = ceil(12D/kRouted):
// the groups those stragglers touch finish FC1 one tile later ("late").
// FC2 tiles (48 per group): with kFc2Lead > 0 each other CTA first takes a run
// of at most that many tiles of early groups (range A); the rest goes evenly to
// every CTA (range B). A lead of 8..12 measured no gain: the FC2 phase is bound
// by the aggregate weight stream.
constexpr int kFc2Lead = 0;
__device__ __forceinline__ void plan_ranges(int groups, int c, Plan &p) {
  p = Plan{0, 0, 0, 0, 0, 0, groups};
  if (groups == 0)
    return;
  int const tiles1 = 12 * groups, tiles2 = 48 * groups;
  int const n1 = (tiles1 + kRouted - 1) / kRouted, lo = n1 - 1;
  int const big = tiles1 - kRouted * lo, first_big = kRouted - big;
  auto f = [&](int x) { return x <= first_big ? x * lo : first_big * lo + (x - first_big) * n1; };
  p.f0 = f(c);
  p.f1 = f(c + 1);
  int lead = 0;
  if (big < kRouted && first_big > 0)
    lead = min(kFc2Lead, (f(first_big) / 12) * 48 / first_big);
  int const head = first_big * lead, rest = tiles2 - head;
  if (c < first_big) {
    p.a0 = c * lead;
    p.a1 = (c + 1) * lead;
  }
  p.b0 = head + rest * c / kRouted;
  p.b1 = head + rest * (c + 1) / kRouted;
}
__device__ __forceinline__ int fc2_count(Plan const &p) { return (p.a1 - p.a0) + (p.b1 - p.b0); }
// FC2 list entry kk: its tile (of the 48D) and its group table (2..5).
__device__ __forceinline__ int fc2_tile(Plan const &p, int kk) {
  return kk < p.a1 - p.a0 ? p.a0 + kk : p.b0 + kk - (p.a1 - p.a0);
}
__device__ __forceinline__ int fc2_table(Plan const &p, int kk) {
  int const u = fc2_tile(p, kk);
  if (kk < p.a1 - p.a0)
    return u / 48 == group_entry(2)[0] ? 2 : 3;
  return u / 48 == group_entry(4)[0] ? 4 : 5;
}

// Producer warp 0 adopts all route records (lane l holds routes l, l + 32),
// ranks the experts and writes this CTA's plan and group tables.
__device__ inline void build_plan(Context const &c, Args const &a, int role) {
  static_assert(R == 32 || R == 64);
  constexpr int per_lane = R / 32;
  int const lane = c.producer.ptid & 31;
  int id[per_lane];
#pragma unroll
  for (int h = 0; h < per_lane; ++h) {
    uint64_t lo, hi;
    RemoteWait wait;
    for (int spins = 0;; ++spins) {
      routed_record_load(route_record(a, lane + 32 * h), lo, hi);
      if (uint32_t(hi >> 32) == c.local_epoch)
        break;
      if (spins > 2) {
        __nanosleep(32);
        wait.poll();
      }
    }
    id[h] = int(uint32_t(lo)) & (E - 1);
  }
  uint32_t used[E / 32];
#pragma unroll
  for (int w = 0; w < E / 32; ++w) {
    uint32_t bits = 0;
#pragma unroll
    for (int h = 0; h < per_lane; ++h)
      bits |= (id[h] >> 5) == w ? 1u << (id[h] & 31) : 0u;
    used[w] = __reduce_or_sync(0xffffffffu, bits);
  }
  int total = 0, rank[per_lane] = {};
#pragma unroll
  for (int w = 0; w < E / 32; ++w) {
#pragma unroll
    for (int h = 0; h < per_lane; ++h) {
      int const word = id[h] >> 5;
      rank[h] += word > w ? __popc(used[w])
                 : word == w ? __popc(used[w] & ((1u << (id[h] & 31)) - 1u))
                             : 0;
    }
    total += __popc(used[w]);
  }
  Plan p;
  plan_ranges(total, role, p);
  int const groups[6] = {p.f0 / 12, (max(p.f1, p.f0 + 1) - 1) / 12,
                         p.a0 / 48, (max(p.a1, p.a0 + 1) - 1) / 48,
                         p.b0 / 48, (max(p.b1, p.b0 + 1) - 1) / 48};
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    uint8_t *const table = c.smem + kTables + i * kTableBytes;
    int count = 0, expert = 0;
    uint32_t tokens = 0;
#pragma unroll
    for (int h = 0; h < per_lane; ++h) {
      int const route = lane + 32 * h;
      bool const member = rank[h] == groups[i];
      uint32_t const members = __ballot_sync(0xffffffffu, member);
      if (members && !count)
        expert = __shfl_sync(0xffffffffu, id[h], __ffs(members) - 1);
      tokens |= __reduce_or_sync(0xffffffffu, member ? 1u << (route / K) : 0u);
      if (member)
        table[16 + route / K] = uint8_t(route);
      count += __popc(members);
    }
    if (lane == 0) {
      auto words = reinterpret_cast<int *>(table);
      words[0] = groups[i];
      words[1] = expert;
      words[2] = count;
      words[3] = int(tokens);
    }
  }
  if (lane == 0)
    *reinterpret_cast<Plan *>(c.smem + kPlan) = p;
  // Lane t acquires token t's input pack (done long before the plan), for the
  // producer lane's FC1 input bulk copy right after this warp barrier.
  if (lane < T)
    wait_local(a, kInputReady, lane, c.local_epoch);
  __syncwarp();
  if (lane == 0)
    arrive_bar(smem_address(c.smem + kGroupBar));
}

// ---------------------------------------------------------------- FC1
// Producer lane 0: this CTA's FC1 tiles, twelve K512 items each (the consumer
// threads stage the member tokens' inputs: stage_grouped_inputs).
__device__ inline void produce_grouped_fc1(Context &c, KernelArgs const &k, int role) {
  constexpr int pages = H / kUpgateK, slots = kUpgateMegaSlots;
  Plan const p = plan();
  uint32_t const full = smem_address(c.smem + kUpgateFull),
                 empty = smem_address(c.smem + kUpgateEmpty);
  uint32_t item = 0;
  for (int i = 0; i < p.f1 - p.f0; ++i) {
    int const tile = p.f0 + i, j = tile % 12;
    int const expert = group_entry(tile / 12 == group_entry(0)[0] ? 0 : 1)[1];
    for (int page = 0; page < pages; ++page, ++item) {
      uint32_t const slot = item % slots, phase = (item / slots) & 1;
      if (item >= uint32_t(kUpgateInFlight)) {
        uint32_t const prior = item - uint32_t(kUpgateInFlight);
        wait_bar(full + (prior % slots) * 8, (prior / slots) & 1);
      }
      wait_bar(empty + slot * 8, phase ^ 1);
      stage_routed_upgate(upgate_slot(c.smem, item, slots), k, expert, j * 64, page * kUpgateK,
                          full + slot * 8, smem_address(c.smem + kUpgateScaleReady) + slot * 8);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      arrive_bar(full + slot * 8, 4);
    }
  }
}

// Producer lane 0, after FC1: this CTA's FC2 tiles into the retiring FC1
// slots (three buffers), with the token-parallel overlap and request bounds.
__device__ inline void produce_grouped_fc2(Context &c, KernelArgs const &k) {
  Plan const p = plan();
  int const tiles1 = p.f1 - p.f0, fc1_items = 12 * tiles1;
  uint32_t const full = smem_address(c.smem + kOvFull), empty = smem_address(c.smem + kOvEmpty);
  uint32_t const done = smem_address(c.smem + kOvDone);
  uint32_t const fc1_empty = smem_address(c.smem + kUpgateEmpty);
  uint32_t const fc1_full = smem_address(c.smem + kUpgateFull);
  int fc1_retired = 0;
  for (int kk = 0; kk < fc2_count(p); ++kk) {
    int const u = fc2_tile(p, kk), row = (u % 48) * 128, slot = kk % kDownSlots;
    int const expert = group_entry(fc2_table(p, kk))[1];
    if (kk < kDownSlots) {
      if (tiles1 > 0) {
        int const last =
            min(((kk + 1) * kDownFullStride - 1) / kUpgateSlotBytes, kUpgateMegaSlots - 1);
        for (; fc1_retired <= last; ++fc1_retired)
          wait_bar(fc1_empty + fc1_retired * 8, (fc1_items / kUpgateMegaSlots - 1) & 1);
      }
    } else
      wait_bar(empty + slot * 8, ((kk / kDownSlots) - 1) & 1);
    if (kk < kDownInFlight && fc1_items >= 4) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int const item = fc1_items - 4 + 2 * kk + j;
        if (item < fc1_items)
          wait_bar(fc1_full + (item % kUpgateMegaSlots) * 8, (item / kUpgateMegaSlots) & 1);
      }
    }
    if (kk >= kDownInFlight) {
      int const prior = kk - kDownInFlight;
      wait_bar(full + (prior % kDownSlots) * 8, (prior / kDownSlots) & 1);
    }
    uint8_t *page = c.smem + kRingOffset + slot * kDownFullStride;
    expect_bytes(done + slot * 8, 6144);
    bulk_load_ef(page + kDownScales, k.a.routed_fc2_sf + (size_t(expert) * H + row) * (I / 16),
                 6144, done + slot * 8);
    expect_bytes(full + slot * 8, 49152);
    tensor_load3_values(page, &k.maps.routed_fc2_full, expert * H + row, full + slot * 8);
  }
}

// Producer warp 1's elected lane issues every MMA of the CTA: FC1, then FC2
// once the FC1 epilogue has drained its accumulators.
__device__ inline void issue_grouped(Context &c, Args const &a) {
  constexpr int pages = H / kUpgateK, slots = kUpgateMegaSlots;
  Plan const p = plan();
  if (!down_elect_one())
    return;
  if (p.f1 > p.f0) {
    wait_bar(smem_address(c.smem + kUpgateScalesBar), 0);
    uint32_t const full = smem_address(c.smem + kUpgateFull);
    uint32_t const empty = smem_address(c.smem + kUpgateEmpty);
    uint32_t const ready = smem_address(c.smem + kUpgateTileReady);
    uint32_t item = 0;
    for (int i = 0; i < p.f1 - p.f0; ++i)
      for (int page = 0; page < pages; ++page, ++item) {
        int const slot = item % slots;
        wait_bar(full + slot * 8, (item / slots) & 1);
        upgate_issue(upgate_slot(c.smem, item, slots), c.tmem, page, c.smem + kGroupedFc1B, slot,
                     i);
        shared_tc::commit(empty + slot * 8);
        if (page == pages - 1)
          shared_tc::commit(ready + i * 8);
      }
  }
  if (fc2_count(p) > 0) {
    uint32_t const sfb_base = uint32_t(kFc2SfaBase) + uint32_t(kDownSlots) * 48u;
    uint32_t const full = smem_address(c.smem + kOvFull), empty = smem_address(c.smem + kOvEmpty);
    uint32_t const loaded = smem_address(c.smem + kOvLoaded);
    uint32_t const acc_full = smem_address(c.smem + kAccFull);
    uint32_t const acc_empty = smem_address(c.smem + kAccEmpty);
    uint32_t const b_ready = smem_address(c.smem + kBReady);
    uint8_t *const payload = c.smem + kRingOffset;
    wait_bar(smem_address(c.smem + kFc1Drained), 0);
    for (int kk = 0; kk < fc2_count(p); ++kk) {
      int const slot = kk % kDownSlots, use = kk / kDownSlots, acc = kk % kAccRing;
      int const b = fc2_table(p, kk) - 2;
      wait_bar(loaded + slot * 8, use & 1);
      wait_bar(full + slot * 8, use & 1);
      wait_bar(b_ready + b * 8, 0);
      if (kk >= kAccRing)
        wait_bar(acc_empty + acc * 8, ((kk / kAccRing) - 1) & 1);
      routed_tc::issue_down_tile<true>(payload + slot * kDownFullStride,
                                       c.smem + kGroupedFc2B + b * kGroupedFc2BBytes, c.tmem, acc,
                                       slot, sfb_base + b * 24);
      shared_tc::commit(empty + slot * 8);
      shared_tc::commit(acc_full + acc * 8);
    }
  }
}

// Consumer threads 0..127: stage the packed inputs, which the input pack wrote
// in the FC1 B tile layout [K32 chunk][token][16 B] (column = token), and the
// scale words in TMEM lane = token. Only the member tokens of this CTA's FC1
// groups, with 16-byte copies (faster than one bulk copy of every token from 33
// experts up); other columns keep stale bytes, independent products that are
// never read.
__device__ inline void stage_grouped_inputs(Context const &c, Args const &a, int role,
                                            uint32_t tokens) {
  int const lane = c.tid & 31;
  if (c.tid < T && ((tokens >> c.tid) & 1u))
    wait_local(a, kInputReady, c.tid, c.local_epoch);
  asm volatile("bar.sync 3,128;" ::: "memory");
  uint8_t const *const source = a.routed_input;
  uint8_t *const tile_b = c.smem + kGroupedFc1B;
  for (int index = c.tid; index < __popc(tokens) * (H / 32); index += 128) {
    uint32_t rest = tokens; // the (index / chunks)-th member token
    for (int r = 0; r < index / (H / 32); ++r)
      rest &= rest - 1u;
    int const t = __ffs(rest) - 1, chunk = index % (H / 32);
    size_t const at = size_t(chunk) * (T * 16) + t * 16;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_address(tile_b + at)),
                 "l"(source + at)
                 : "memory");
  }
  // This lane's token's 96 scale words, all requested before any is used.
  bool const member = lane < T && ((tokens >> lane) & 1u);
  uint4 words[H / 64 / 4];
  uint4 const *scales =
      reinterpret_cast<uint4 const *>(a.routed_input_sf + size_t(member ? lane : 0) * (H / 16));
#pragma unroll
  for (int q = 0; q < H / 64 / 4; ++q)
    words[q] = member ? __ldcg(scales + q) : make_uint4(0u, 0u, 0u, 0u);
  uint32_t const lane_group = uint32_t(c.tid / 32) << 21;
#pragma unroll
  for (int g = 0; g < H / 64; g += 16) {
    uint32_t sf[16];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint4 const v = words[g / 4 + q];
      sf[4 * q] = v.x;
      sf[4 * q + 1] = v.y;
      sf[4 * q + 2] = v.z;
      sf[4 * q + 3] = v.w;
    }
    asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
                 "{%1,%17,%2,%17,%3,%17,%4,%17,%5,%17,%6,%17,%7,%17,%8,%17,"
                 "%9,%17,%10,%17,%11,%17,%12,%17,%13,%17,%14,%17,%15,%17,%16,%17};" ::"r"(
                     c.tmem + kFc1SfbBase + g * 2 + lane_group),
                 "r"(sf[0]), "r"(sf[1]), "r"(sf[2]), "r"(sf[3]), "r"(sf[4]), "r"(sf[5]),
                 "r"(sf[6]), "r"(sf[7]), "r"(sf[8]), "r"(sf[9]), "r"(sf[10]), "r"(sf[11]),
                 "r"(sf[12]), "r"(sf[13]), "r"(sf[14]), "r"(sf[15]), "r"(0)
                 : "memory");
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("cp.async.wait_all;" ::: "memory");
  // generic-proxy copies the MMAs read through the async proxy
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  asm volatile("bar.sync 3,128;" ::: "memory");
  if (c.tid == 0) {
    arrive_bar(smem_address(c.smem + kUpgateScalesBar));
  }
}

// One FC1 tile's epilogue. Members alternate between the gate threads
// (0..63, even member ranks) and the up threads (64..127, odd ranks); each
// side first hands the other its rows of the other's members.
__device__ inline void grouped_fc1_tile(Context const &c, Args const &a, int i, int tile) {
  int const j = tile % 12, table = tile / 12 == group_entry(0)[0] ? 0 : 1;
  uint32_t const tokens = uint32_t(group_entry(table)[3]);
  float const alpha = a.fc1_alpha[group_entry(table)[1]];
  int const ch = c.tid & 63;
  bool const up = c.tid >= 64;
  float *const exchange = reinterpret_cast<float *>(c.smem + kGroupedExchange);
  uint8_t *const stage = c.smem + kGroupedMidStage;
  wait_bar(smem_address(c.smem + kUpgateTileReady) + i * 8, 0);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  float v[T];
  shared_tc::load_acc<T>(c.tmem + i * T + (uint32_t(c.tid / 32) << 21), v);
#pragma unroll
  for (int t = 0; t < T; ++t)
    if ((tokens >> t) & 1u) {
      int const rank = __popc(tokens & ((1u << t) - 1u));
      if ((rank & 1) != int(up))
        exchange[rank * 64 + ch] = v[t];
    }
  asm volatile("bar.sync 3,128;" ::: "memory");
#pragma unroll
  for (int t = 0; t < T; ++t)
    if ((tokens >> t) & 1u) {
      int const rank = __popc(tokens & ((1u << t) - 1u));
      if ((rank & 1) == int(up)) {
        float const other = exchange[rank * 64 + ch];
        float const gate = up ? other : v[t], upv = up ? v[t] : other;
        int const r = token_route(table, t);
        quant_routed_staged(gated(gate * alpha, upv * alpha), a.routed_mid + size_t(r) * (I / 2),
                            a.routed_mid_sf + size_t(r) * (I / 16), j * 64 + ch, stage + t * 36,
                            ch);
      }
    }
  asm volatile("bar.sync 3,128;" ::: "memory");
  if (c.tid < 3 * T) {
    int const t = c.tid / 3, part = c.tid % 3;
    if ((tokens >> t) & 1u) {
      uint32_t const *w = reinterpret_cast<uint32_t const *>(stage + t * 36 + part * 12);
      record_store_words(routed_mid_record(a, token_route(table, t), j / 3, j % 3, part), w[0],
                         w[1], w[2], c.local_epoch);
    }
  }
}

__device__ inline void consume_grouped_fc1(Context &c, Args const &a, int role) {
  Plan const p = plan();
  int const tiles = p.f1 - p.f0;
  if (c.tid < 128) {
    if (tiles > 0) {
      // the member tokens of this CTA's FC1 groups
      uint32_t tokens = uint32_t(group_entry(0)[3]);
      if ((p.f1 - 1) / 12 != p.f0 / 12)
        tokens |= uint32_t(group_entry(1)[3]);
      stage_grouped_inputs(c, a, role, tokens);
    }
    for (int i = 0; i < tiles; ++i)
      grouped_fc1_tile(c, a, i, p.f0 + i);
    // Every accumulator read has completed: FC2 may reuse the TMEM columns.
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile("bar.sync 3,128;" ::: "memory");
    if (c.tid == 0) {
      arrive_bar(smem_address(c.smem + kFc1Drained));
    }
  } else if (c.tid < 128 + kUpgateFormatters * 32 && tiles > 0) {
    constexpr int slots = kUpgateMegaSlots;
    Context formatter = c;
    formatter.tid = kUpgateFormatBase + c.tid - 128;
    for (uint32_t item = 0; item < uint32_t(12 * tiles); ++item) {
      wait_bar(smem_address(c.smem + kUpgateScaleReady) + (item % slots) * 8, (item / slots) & 1);
      upgate_layout(formatter, upgate_slot(c.smem, item, slots), item % slots);
    }
  }
  // FC2's formatters overlay FC1's TMEM banks and shared scratch.
  consumer_sync();
}

// ---------------------------------------------------------------- FC2
// Consumer threads 0..127: one FC2 group's B tile [K32 chunk][token][16 B] from
// its members' FC1 output records (other columns zero), and its input-scale
// words in TMEM lane = token. Every record is requested before any is checked.
__device__ inline void prepare_grouped_fc2(Context const &c, Args const &a, int table, int buffer,
                                           uint32_t sfb) {
  uint32_t const tokens = uint32_t(group_entry(table)[3]);
  int const count = group_entry(table)[2], lane = c.tid & 31;
  uint8_t *const tile_b = c.smem + kGroupedFc2B + buffer * kGroupedFc2BBytes;
  uint32_t *const scales = reinterpret_cast<uint32_t *>(c.smem + kGroupedFc2Scales) + buffer * T * 12;
  for (int i = c.tid; i < (I / 32) * T * 4; i += 128)
    if (!((tokens >> ((i >> 2) % T)) & 1u))
      reinterpret_cast<uint32_t *>(tile_b)[i] = 0u;
  // Items (member rank, FC1 tile j, part): up to 576, at most five a thread.
  constexpr int kMax = (36 * T + 127) / 128;
  int t_of[kMax], j_of[kMax], p_of[kMax];
  uint4 const *rec[kMax];
  unsigned pending = 0;
#pragma unroll
  for (int q = 0; q < kMax; ++q) {
    int const item = c.tid + 128 * q;
    t_of[q] = j_of[q] = p_of[q] = 0;
    rec[q] = nullptr;
    if (item < 36 * count) {
      uint32_t rest = tokens; // the (item / 36)-th member token: drop the lower ones
      for (int r = 0; r < item / 36; ++r)
        rest &= rest - 1u;
      int const t = __ffs(rest) - 1, j = (item % 36) / 3, part = item % 3;
      t_of[q] = t;
      j_of[q] = j;
      p_of[q] = part;
      rec[q] = routed_mid_record(a, token_route(table, t), j / 3, j % 3, part);
      pending |= 1u << q;
    }
  }
  RemoteWait wait;
  for (int spins = 0; pending; ++spins) {
    uint64_t lo[kMax], hi[kMax];
#pragma unroll
    for (int q = 0; q < kMax; ++q)
      if ((pending >> q) & 1u)
        routed_record_load(rec[q], lo[q], hi[q]);
#pragma unroll
    for (int q = 0; q < kMax; ++q)
      if (((pending >> q) & 1u) && uint32_t(hi[q] >> 32) == c.local_epoch) {
        uint32_t const words[3] = {uint32_t(lo[q]), uint32_t(lo[q] >> 32), uint32_t(hi[q])};
#pragma unroll
        for (int w = 0; w < 3; ++w) {
          int const word = 3 * p_of[q] + w; // of the 36-byte block: 8 values, 1 scale
          if (word < 8)
            *reinterpret_cast<uint32_t *>(tile_b + (2 * j_of[q] + word / 4) * (T * 16) +
                                          t_of[q] * 16 + (word % 4) * 4) = words[w];
          else
            scales[t_of[q] * 12 + j_of[q]] = words[w];
        }
        pending &= ~(1u << q);
      }
    if (pending && spins > 4) {
      __nanosleep(32);
      wait.poll();
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 3,128;" ::: "memory");
  uint32_t sf[12];
  bool const member = lane < T && ((tokens >> lane) & 1u);
#pragma unroll
  for (int g = 0; g < 12; ++g)
    sf[g] = member ? scales[lane * 12 + g] : 0u;
  uint32_t const target = c.tmem + sfb + (uint32_t(c.tid / 32) << 21);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0],"
               "{%1,%9,%2,%9,%3,%9,%4,%9,%5,%9,%6,%9,%7,%9,%8,%9};" ::"r"(target),
               "r"(sf[0]), "r"(sf[1]), "r"(sf[2]), "r"(sf[3]), "r"(sf[4]), "r"(sf[5]), "r"(sf[6]),
               "r"(sf[7]), "r"(0)
               : "memory");
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0],"
               "{%1,%5,%2,%5,%3,%5,%4,%5};" ::"r"(target + 16),
               "r"(sf[8]), "r"(sf[9]), "r"(sf[10]), "r"(sf[11]), "r"(0)
               : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  asm volatile("bar.sync 3,128;" ::: "memory");
  if (c.tid == 0)
    arrive_bar(smem_address(c.smem + kBReady) + buffer * 8);
}

// FC2 consumers: B tiles and the per-tile epilogue (threads 0..127), scale
// formatters (128..223), and a combine owner's shared-down acquire (224..).
__device__ inline void consume_grouped_fc2(Context &c, Args const &a, int role) {
  Plan const p = plan();
  int const tiles = fc2_count(p);
  uint32_t const sfb_base = uint32_t(kFc2SfaBase) + uint32_t(kDownSlots) * 48u;
  if (c.tid < 128) {
    if (tiles == 0)
      return;
    // B tile (and TMEM scale bank) i - 2 for each group table i in use.
    if (p.a1 > p.a0) {
      prepare_grouped_fc2(c, a, 2, 0, sfb_base);
      if ((p.a1 - 1) / 48 != p.a0 / 48)
        prepare_grouped_fc2(c, a, 3, 1, sfb_base + 24);
    }
    if (p.b1 > p.b0) {
      prepare_grouped_fc2(c, a, 4, 2, sfb_base + 48);
      if ((p.b1 - 1) / 48 != p.b0 / 48)
        prepare_grouped_fc2(c, a, 5, 3, sfb_base + 72);
    }
    uint32_t const acc_full = smem_address(c.smem + kAccFull);
    uint32_t const acc_empty = smem_address(c.smem + kAccEmpty);
    int const lane = c.tid & 31;
    for (int kk = 0; kk < tiles; ++kk) {
      int const u = fc2_tile(p, kk), acc = kk % kAccRing, table = fc2_table(p, kk);
      uint32_t const tokens = uint32_t(group_entry(table)[3]);
      wait_bar(acc_full + acc * 8, (kk / kAccRing) & 1);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      float v[T];
      shared_tc::load_acc<T>(c.tmem + acc * T + (uint32_t(c.tid / 32) << 21), v);
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      __syncwarp();
      if (lane == 0)
        arrive_bar(acc_empty + acc * 8);
      // Row c.tid of the tile; even lanes store rows (2i, 2i + 1).
#pragma unroll
      for (int t = 0; t < T; ++t)
        if ((tokens >> t) & 1u) {
          float const next = __shfl_down_sync(0xffffffffu, v[t], 1);
          if (!(c.tid & 1))
            routed_record_store(pair_record(a, token_route(table, t), u % 48, c.tid / 2), v[t],
                                next, 0.f, c.local_epoch);
        }
    }
  } else if (c.tid < 224) {
    uint8_t *const payload = c.smem + kRingOffset;
    uint32_t const done = smem_address(c.smem + kOvDone);
    uint32_t const loaded = smem_address(c.smem + kOvLoaded);
    for (int kk = 0; kk < tiles; ++kk) {
      int const slot = kk % kDownSlots, use = kk / kDownSlots;
      wait_bar(done + slot * 8, use & 1);
      copy_down_scale_panel(c, payload + slot * kDownFullStride + kDownScales, slot,
                            loaded + slot * 8, kk, kk == tiles - 1);
    }
  } else if (combine_owner(role))
    acquire_shared_down(c, a, role);
}

// ---------------------------------------------------------------- combine
// The token-parallel combine with the grouped records: thread j of segment
// (t, part) owns rows 2i, 2i + 1 (i = j % 64) of the part's FC2 tiles
// j/64 + 4m, m = 0..2, the three pair records of each route.
__device__ inline void op_combine_grouped(Context const &c, Args const &a, int t, int part) {
  static_assert(WORLD == 4 && kCombineCols == 6);
  int const segment = t * 4 + part, tid = c.tid, pair = tid & 63, cls = tid >> 6;
  uint32_t const parity = c.comm_epoch & 1u;
  float alpha[K], weight[K];
  wait_routes();
#pragma unroll
  for (int s = 0; s < K; ++s) {
    alpha[s] = a.fc2_alpha[route_expert(s)];
    weight[s] = bf16_round_rn(route_weight(s));
  }
  // value k = 2m + b is row 1536 part + 128 (cls + 4m) + 2 pair + b
  int row[kCombineCols];
#pragma unroll
  for (int k = 0; k < kCombineCols; ++k)
    row[k] = part * (H / 4) + 128 * (cls + 4 * (k / 2)) + 2 * pair + (k & 1);
  float xf[kCombineCols];
#pragma unroll
  for (int k = 0; k < kCombineCols; ++k)
    xf[k] = m3::bf16(a.attention_residual[t * H + row[k]]);
  wait_bar(smem_address(c.smem + kSharedSeenBar), 0);
  float shared[kCombineCols];
#pragma unroll
  for (int k = 0; k < kCombineCols; ++k)
    shared[k] = bf16_round_rn(c.shared_down[t * H + row[k]]);
  float down[K][kCombineCols];
  consumer_sync();
  unsigned pending = (1u << (3 * K)) - 1u;
  int spins = 0;
  RemoteWait wait;
  while (true) {
    uint64_t lo[3 * K], hi[3 * K];
#pragma unroll
    for (int i = 0; i < 3 * K; ++i)
      if (pending & (1u << i))
        routed_record_load(pair_record(a, t * K + i / 3, part * 12 + cls + 4 * (i % 3), pair),
                           lo[i], hi[i]);
#pragma unroll
    for (int i = 0; i < 3 * K; ++i)
      if ((pending & (1u << i)) && uint32_t(hi[i] >> 32) == c.local_epoch) {
        int const s = i / 3, k0 = 2 * (i % 3);
        down[s][k0] = bf16_round_rn(__uint_as_float(uint32_t(lo[i])) * alpha[s]);
        down[s][k0 + 1] = bf16_round_rn(__uint_as_float(uint32_t(lo[i] >> 32)) * alpha[s]);
        pending &= ~(1u << i);
      }
    if (!pending)
      break;
    if (++spins > 64) {
      __nanosleep(32);
      wait.poll();
    }
  }
  float sum[kCombineCols];
#pragma unroll
  for (int k = 0; k < kCombineCols; ++k) {
    float routed = 0.f;
#pragma unroll
    for (int s = 0; s < K; ++s)
      routed = fmaf(down[s][k], weight[s], routed);
    sum[k] = shared[k] + routed;
  }
  uint32_t const w0 = bf16x2_rn(sum[1], sum[0]), w1 = bf16x2_rn(sum[3], sum[2]),
                 w2 = bf16x2_rn(sum[5], sum[4]);
#pragma unroll
  for (int q = 0; q < WORLD; ++q)
    if (q != a.rank)
      combine_st_rec(combine_record(a, q, parity, segment, a.rank, tid), w0, w1, w2, c.comm_epoch);
  uint32_t arrival = 0u;
  if (tid == 0)
    asm volatile("atom.relaxed.gpu.global.add.u32 %0,[%1],%2;"
                 : "=r"(arrival)
                 : "l"(arena(a, a.rank) + kCombineArrive), "r"(1u)
                 : "memory");
  uint3 payload0 = make_uint3(w0, w1, w2), payload1 = payload0;
  uint3 payload2 = payload0, payload3 = payload0;
  {
    unsigned pending_ranks = 0;
#pragma unroll
    for (int q = 0; q < WORLD; ++q)
      if (q != a.rank)
        pending_ranks |= 1u << q;
    int rank_spins = 0;
    RemoteWait rank_wait;
    while (pending_ranks) {
      combine_poll_batch(c, a, segment, parity, pending_ranks, payload0, payload1, payload2,
                         payload3);
      if (pending_ranks && ++rank_spins > 256) {
        __nanosleep(32);
        rank_wait.poll();
      }
    }
  }
#pragma unroll
  for (int k = 0; k < kCombineCols; k += 2) {
    uint32_t b0 = k < 2 ? payload0.x : k < 4 ? payload0.y : payload0.z;
    uint32_t b1 = k < 2 ? payload1.x : k < 4 ? payload1.y : payload1.z;
    uint32_t b2 = k < 2 ? payload2.x : k < 4 ? payload2.y : payload2.z;
    uint32_t b3 = k < 2 ? payload3.x : k < 4 ? payload3.y : payload3.z;
    uint64_t total = 0;
    uint64_t const r0 = combine_expand_pair(b0), r1 = combine_expand_pair(b1);
    uint64_t const r2 = combine_expand_pair(b2), r3 = combine_expand_pair(b3);
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(total) : "l"(r0));
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(total) : "l"(r1));
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(total) : "l"(r2));
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(total) : "l"(r3));
    uint32_t const reduced =
        bf16x2_rn(__uint_as_float(uint32_t(total >> 32)), __uint_as_float(uint32_t(total)));
    uint64_t output = combine_expand_pair(reduced);
    uint64_t const residual = combine_pair(xf[k], xf[k + 1]);
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(output) : "l"(residual));
    uint32_t const result =
        bf16x2_rn(__uint_as_float(uint32_t(output >> 32)), __uint_as_float(uint32_t(output)));
    // rows row[k], row[k] + 1 are adjacent (row[k] even)
    *reinterpret_cast<uint32_t *>(a.out + t * H + row[k]) = result;
  }
  if (tid == 0 && arrival + 1u == c.comm_epoch * uint32_t(T * 4))
    asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" ::"l"(a.ready[a.rank]), "r"(c.comm_epoch)
                 : "memory");
}
} // namespace mega_moe::token_parallel
