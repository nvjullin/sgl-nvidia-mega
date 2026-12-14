# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DSA top-k v2 that discards dead scores from L2 (glm5_3/sm103/attention/
topk_v2_discard.py).

On CPU, SGLang's JIT loader and its top-k v2 build flags are faked: nothing compiles or
touches a GPU.

- ``build`` compiles SGLang's own ``deepseek_v4/topk_v2.cuh`` under this package's
  module name with the flags ``topk_v2_jit_flags(discard_scores=True)`` gives (the stock
  paged kernel's, not deterministic, fp32 scores, plus the discard), exporting only the
  paged transform; it compiles once, refuses capture, and a launch before it raises;
- ``setup_reasons`` names a server whose top-k never takes SGLang's v2 paged route
  (where SGLang calls the ``topk_v2_paged_kernel`` slot).

On a CUDA GPU (skipped elsewhere), the built kernel selects the slots SGLang's top-k v2
selects on each dispatch path, and changes no byte of the scores outside each row's
whole lines in ``[0, seq_len)``.
"""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

MOD = "sgl_nvidia_mega.glm5_3.sm103.attention.topk_v2_discard"


@pytest.fixture
def discard(monkeypatch):
    """topk_v2_discard imported against a fake JIT loader and SGLang's top-k v2 flags."""
    state = SimpleNamespace(loads=[], launches=[], flag_calls=[])

    class _Module:
        def topk_transform_paged(self, *args):
            state.launches.append(args)

    utils = ModuleType("sglang.kernels.jit.utils")

    def load_jit(*args, **kwargs):
        state.loads.append((args, kwargs))
        return _Module()

    utils.load_jit = load_jit
    monkeypatch.setitem(sys.modules, utils.__name__, utils)

    class _CppArgs(list):
        def __str__(self):
            return ", ".join(self)

    topk = ModuleType("sglang.kernels.ops.attention.dsv4.topk")

    def topk_v2_jit_flags(
        deterministic=False, bf16_scores=False, *, discard_scores=False
    ):
        state.flag_calls.append((deterministic, bf16_scores, discard_scores))
        flags = ["-DSGL_TOPK_MODE=1", "-Xptxas=--split-compile=0"]
        if discard_scores:
            flags.append("-DSGL_TOPK_V2_DISCARD_SCORES=1")
        return 1, flags, _CppArgs(["true"])

    topk.topk_v2_jit_flags = topk_v2_jit_flags
    monkeypatch.setitem(sys.modules, topk.__name__, topk)

    monkeypatch.delitem(sys.modules, MOD, raising=False)
    state.mod = importlib.import_module(MOD)
    yield state
    sys.modules.pop(MOD, None)
    package, _, attr = MOD.rpartition(".")
    if hasattr(sys.modules.get(package), attr):
        delattr(sys.modules[package], attr)


def test_build_compiles_one_module_with_sglangs_flags_and_the_discard(discard):
    mod = discard.mod
    assert not mod.is_built()
    mod.build()
    mod.build()
    assert mod.is_built() and len(discard.loads) == 1
    # the stock paged call's build (not deterministic, fp32 scores) with the discard
    assert discard.flag_calls == [(False, False, True)]
    ((args, kwargs),) = discard.loads
    assert list(args) == ["sgl_nvidia_mega_glm5_3", "topk_v2_discard", "true", "mode1"]
    # SGLang's flags, the discard included
    assert kwargs["extra_cuda_cflags"] == [
        "-DSGL_TOPK_MODE=1",
        "-Xptxas=--split-compile=0",
        "-DSGL_TOPK_V2_DISCARD_SCORES=1",
    ]
    # SGLang's own source, which its loader resolves under its csrc directory
    assert kwargs["cuda_files"] == ["deepseek_v4/topk_v2.cuh"]
    assert kwargs["cuda_wrappers"] == [
        ("topk_transform_paged", "TopKKernel<true>::transform_paged")
    ]
    mod.topk_transform_paged_v2_discard("s", "l", "pt", "out", 64, "plan")
    assert discard.launches == [("s", "l", "pt", "out", 64, "plan", None)]


def test_build_refuses_capture_and_launch_needs_build(discard, monkeypatch):
    mod = discard.mod
    with pytest.raises(RuntimeError, match="before build"):
        mod.topk_transform_paged_v2_discard(*([None] * 6))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="capture"):
        mod.build()
    assert discard.loads == []


@pytest.mark.parametrize(
    "backend, env, served",
    [
        ("SGL_KERNEL", None, True),
        ("FLASHINFER", None, False),
        ("TORCH", None, False),
        ("SGL_KERNEL", "SGLANG_OPT_USE_TOPK_V2", False),
        ("SGL_KERNEL", "SGLANG_DSA_FUSE_TOPK", False),
    ],
)
def test_setup_reasons_name_a_server_whose_top_k_never_runs_v2(
    discard, backend, env, served
):
    from contextlib import ExitStack

    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend

    with ExitStack() as stack:
        if env is not None:
            stack.enter_context(getattr(envs, env).override(False))
        why = discard.mod.setup_reasons(getattr(DSATopKBackend, backend))
    assert (why == []) is served
    if not served:
        assert why == [
            "the DSA top-k is not SGLang's fused top-k v2 (the sgl-kernel backend "
            "with SGLANG_OPT_USE_TOPK_V2 and SGLANG_DSA_FUSE_TOPK)"
        ]


# (rows, longest row) per dispatch path of the paged transform, which the score stride
# picks: register (levels 0 and 1), streaming (level 2: up to the cluster floor, 24576 on
# Blackwell at <= 15 rows), and where the device has clusters the fused small-batch
# cluster kernel and the persistent cluster pool + main kernel. Rows' lengths vary below
# the longest, odd ones included, so some rows are trivial and lines are shared.
GPU_SHAPES = [(8, 4096), (8, 16000), (8, 24000), (4, 131072), (64, 196608)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("rows, longest", GPU_SHAPES)
@torch.inference_mode()
def test_on_gpu_the_discard_selects_sglangs_slots_and_drops_only_its_rows_lines(
    rows, longest
):
    from sglang.kernels.ops.attention.dsv4.topk import (
        plan_topk_v2,
        topk_transform_paged_v2,
    )

    from sgl_nvidia_mega.glm5_3.sm103.attention import topk_v2_discard

    topk_v2_discard.build()
    k, page_size, line = 2048, 64, 128 // 4
    gen = torch.Generator().manual_seed(rows * 1000003 + longest)
    lengths = torch.randint(0, longest + 1, (rows,), generator=gen)
    lengths[0], lengths[-1] = longest, k + 1  # the longest row; one just over top-k
    width = (longest + 3) // 4 * 4 + 8  # a stride past the longest row
    # distinct scores per row (a permutation), exact in fp32
    scores = torch.stack(
        [torch.randperm(width, generator=gen).float() for _ in range(rows)]
    ).cuda()
    seq_lens = lengths.to(torch.int32).cuda()
    pages = (width + page_size - 1) // page_size
    page_table = torch.stack(
        [torch.randperm(pages, generator=gen) for _ in range(rows)]
    ).to(device="cuda", dtype=torch.int32)
    plan = plan_topk_v2(seq_lens)
    torch.cuda.synchronize()
    before = scores.cpu()
    stock = torch.full((rows, k), -1, dtype=torch.int32, device="cuda")
    topk_transform_paged_v2(scores, seq_lens, page_table, stock, page_size, plan)
    out = torch.full_like(stock, -1)
    topk_v2_discard.topk_transform_paged_v2_discard(
        scores, seq_lens, page_table, out, page_size, plan
    )
    torch.cuda.synchronize()
    after = scores.cpu()
    for row, (got, want) in enumerate(zip(out.cpu().tolist(), stock.cpu().tolist())):
        assert sorted(got) == sorted(want), f"row {row} of length {int(lengths[row])}"
    # Only whole 128-B lines inside a row's [0, seq_len) may change; the cluster paths
    # (stock too) fill the row's last partial 16-B vector past seq_len with NaN.
    base = scores.data_ptr() // 4
    for row in range(rows):
        n = int(lengths[row])
        start = base + row * width
        first = -(-start // line) * line - start
        last = (start + n) // line * line - start
        keep = torch.ones(width, dtype=torch.bool)
        if last > first:
            keep[first:last] = False
        keep[n : (n + 3) // 4 * 4] = False
        assert torch.equal(
            after[row][keep].view(torch.int32), before[row][keep].view(torch.int32)
        ), f"row {row} of length {n}: bytes outside its whole score lines changed"
