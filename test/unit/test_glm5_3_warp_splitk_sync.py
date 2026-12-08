# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Synchronization of the two copies of FlashInfer's cp.async warp split-K GEMM:
sm103/ep/warp_splitk.py (the fused shared gate_up + SiLU-mul) and sm103/attn_tp/qa_push.py
(the qkv_a GEMM that pushes into the all-gather slots), checked in their generated PTX.

These are memory-model orderings: the kernels return the same results with or without
them, so a replay test cannot tell them apart. The test compiles each kernel on the host
for sm_103a (no GPU needed) and reads the PTX. It skips without nvidia-cutlass-dsl.
"""

import re

import pytest

_K = 6144  # 24 K tiles of 256 over a ring of 9 or 11 stages: stages are reused
_COMPUTE_THREADS = 4 * 32


def _cute():
    try:
        import cutlass
        from cutlass import cute
        from cutlass.cute import experimental as cute_ext
        from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    except ImportError as e:
        pytest.skip(
            f"nvidia-cutlass-dsl with cutlass.experimental is not available: {e}"
        )
    return cutlass, cute, cute_ext, make_fake_stream, make_fake_tensor


def _compile_ptx(kernel, args, tmp_path_factory, name):
    _, _, cute_ext, make_fake_stream, _ = _cute()
    dump_dir = tmp_path_factory.mktemp(name)
    compiled = cute_ext.compile(
        kernel,
        *args,
        make_fake_stream(),
        options=f"--gpu-arch sm_103a --keep-ptx --dump-dir {dump_dir}",
    )
    assert compiled.__ptx__ is not None
    return compiled.__ptx__


@pytest.fixture(scope="module")
def gate_up_ptx(tmp_path_factory):
    """The fused gate_up kernel as compile_silu_mul builds it (static M, PDL)."""
    cutlass, _, _, _, make_fake_tensor = _cute()
    from sgl_nvidia_mega.glm5_3.sm103.ep.warp_splitk import (
        CpAsyncWarpSplitKKernel,
        WarpSplitKTactic,
    )

    m, n = 12, 4096
    tactic = WarpSplitKTactic(32, 16, 256, 9, 2)
    bf16 = cutlass.BFloat16
    args = (
        make_fake_tensor(bf16, (n, _K), (_K, 1), assumed_align=32),
        make_fake_tensor(bf16, (m, _K), (_K, 1), assumed_align=32),
        make_fake_tensor(bf16, (m, n // 2), (n // 2, 1), assumed_align=32),
    )
    kernel = CpAsyncWarpSplitKKernel(tactic, True)
    ptx = _compile_ptx(kernel, args, tmp_path_factory, "gate_up")
    return ptx, kernel.load_threads, "st.global"


@pytest.fixture(scope="module")
def qa_push_ptx(tmp_path_factory):
    """The qkv_a push kernel as qa_push builds it (dynamic M, PDL)."""
    cutlass, cute, _, _, make_fake_tensor = _cute()
    from sgl_nvidia_mega.glm5_3.sm103.attn_tp.qa_push import (
        WarpSplitKTactic,
        _AllGatherPushWarpSplitKKernel,
    )

    n = 2784
    tactic = WarpSplitKTactic(32, 8, 256, 11, 2)
    bf16 = cutlass.BFloat16
    args = (
        make_fake_tensor(bf16, (n, _K), (_K, 1), assumed_align=32),
        make_fake_tensor(bf16, (cute.sym_int32(), _K), (_K, 1), assumed_align=32),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
    )
    kernel = _AllGatherPushWarpSplitKKernel(tactic, True)
    ptx = _compile_ptx(kernel, args, tmp_path_factory, "qa_push")
    return ptx, kernel.load_threads, "multimem.st"


@pytest.fixture(params=["gate_up", "qa_push"])
def built(request):
    return request.getfixturevalue(f"{request.param}_ptx")


def test_the_storing_warp_waits_for_the_prerequisite_grids(built):
    # Under PDL only the activation loaders wait on the grid dependency; the warp that
    # stores the output waits too, after its last CTA barrier and before its first
    # store, so its stores follow the prerequisite grids directly.
    ptx, _, store = built
    first_store = ptx.index(store)
    barriers = [m.end() for m in re.finditer(r"\bbar(?:rier)?\.sync\b", ptx)]
    last_barrier = max(i for i in barriers if i < first_store)
    assert "griddepcontrol.wait" in ptx[last_barrier:first_store]


def test_every_compute_lane_releases_the_stage(built):
    # An mbarrier orders only the arriving thread's own accesses, so every compute
    # lane arrives on a stage's empty barrier (count 4 x 32), not one elected lane
    # per warp (count 4).
    ptx, load_threads, _ = built
    counts, movs = [], {}
    for line in ptx.splitlines():
        mov = re.search(r"mov\.[bsu]32\s+(%r\d+),\s*(\d+);", line)
        if mov:
            movs[mov.group(1)] = int(mov.group(2))
        init = re.search(r"mbarrier\.init\.shared\.b64\s+\[.+\],\s*(%r\d+|\d+);", line)
        if init:
            count = init.group(1)
            counts.append(int(count) if count.isdigit() else movs[count])
    # the full barrier (every loader thread), then the empty barrier (every compute lane)
    assert counts == [load_threads, _COMPUTE_THREADS]
    assert "elect.sync" not in ptx


def test_the_loaders_drain_their_copies_before_exit(built):
    # The weight and activation loader threads exit after their last
    # cp.async.mbarrier.arrive; each path drains its copies first (the PTX ISA does not
    # define a thread exiting with cp.async copies in flight).
    ptx, _, _ = built
    assert ptx.count("cp.async.wait_all") >= 2
