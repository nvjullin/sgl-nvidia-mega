# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DSA top-k v2 that discards dead scores from L2 (glm5_3/sm103/attention/
topk_v2_discard.py), on CPU.

SGLang's JIT loader, occupancy probe and device arch are faked: nothing compiles or
touches a GPU.

- ``topk_v2_discard.cuh`` is the installed SGLang's ``topk_v2.cuh`` plus the discard
  (the difference is pinned), keeps the source's attribution, and includes exactly the
  SGLang headers ``SGLANG_HEADERS`` lists, which define the names listed;
- ``build`` compiles one module with SGLang's top-k v2 flags for the process (top-k mode,
  PDL, cluster occupancy) plus the discard define, exporting only the paged transform;
  it compiles once, refuses capture, and a launch before it raises;
- ``topk_transform`` takes the discard build exactly where SGLang's
  ``DSATopKBackend.topk_transform`` routes to the top-k v2 paged kernel (checked against
  SGLang's own routing), passing the same arguments, and is SGLang's own call elsewhere.
"""

import difflib
import hashlib
import importlib
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import sglang
import torch

MOD = "sgl_nvidia_mega.glm5_3.sm103.attention.topk_v2_discard"
CUH = (
    Path(__file__).resolve().parents[2]
    / "sgl_nvidia_mega/glm5_3/sm103/attention/topk_v2_discard.cuh"
)
SGLANG = Path(sglang.__file__).resolve().parent
STOCK_CUH = SGLANG / "kernels/jit/csrc/deepseek_v4/topk_v2.cuh"
INCLUDE = SGLANG / "kernels/jit/include"
# sha256[:16] of the -/+ lines (no hunk headers) of the unified diff from SGLang's
# topk_v2.cuh to topk_v2_discard.cuh's body: the discard alone. When it changes, read
# SGLang's change to topk_v2.cuh, port it to the copy, then pin the new digest.
DISCARD_DIFF = "e43fd4f3298c4346"


def _discard_diff() -> list:
    stock = STOCK_CUH.read_text().splitlines()
    mk = CUH.read_text().splitlines()
    body = mk[mk.index("/**") :]
    return [
        line
        for line in difflib.unified_diff(stock, body, lineterm="", n=0)
        if not line.startswith(("@@", "---", "+++"))
    ]


@pytest.mark.skipif(not STOCK_CUH.is_file(), reason=f"no {STOCK_CUH}")
def test_the_kernel_is_sglangs_plus_the_discard():
    lines = _discard_diff()
    # only additions and the two rewritten tails (paged transform, cluster branch)
    removed = [line for line in lines if line.startswith("-")]
    assert len(removed) == 2, removed
    assert "discard.global.L2" in "\n".join(lines)
    got = hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]
    assert got == DISCARD_DIFF, (
        f"SGLang's topk_v2.cuh no longer differs from topk_v2_discard.cuh by the discard "
        f"alone: port SGLang's change to the copy, then pin {got!r} as DISCARD_DIFF"
    )


def test_the_kernel_keeps_its_attribution():
    text = CUH.read_text()
    head = text.splitlines()[:5]
    assert head[0] == "// SPDX-License-Identifier: Apache-2.0"
    assert "NVIDIA CORPORATION" in head[1]
    assert head[2] == "// Portions Copyright 2023-2024 SGLang Team (Apache-2.0)"
    assert "deepseek_v4/topk_v2.cuh" in head[3]
    for source in (
        "github.com/vllm-project/vllm",
        "github.com/flashinfer-ai/flashinfer",
    ):
        assert source in text


def test_the_declared_sglang_headers_define_the_names():
    from sgl_nvidia_mega.glm5_3.sm103.attention import topk_v2_discard

    included = set(re.findall(r"#include <(sgl_kernel/[^>]+)>", CUH.read_text()))
    assert included == set(topk_v2_discard.SGLANG_HEADERS)
    if not INCLUDE.is_dir():
        pytest.skip(f"no {INCLUDE}")
    for header, names in topk_v2_discard.SGLANG_HEADERS.items():
        text = (INCLUDE / header).read_text()
        for name in names:
            assert re.search(rf"\b{name}\b", text), f"{header} lacks {name}"


@pytest.fixture
def discard(monkeypatch):
    """topk_v2_discard imported against a fake JIT loader, occupancy probe and arch."""
    state = SimpleNamespace(loads=[], launches=[], clusters={(8, 2): 33, (16, 1): None})

    class _Module:
        def topk_transform_paged(self, *args):
            state.launches.append(args)

    utils = ModuleType("sglang.kernels.jit.utils")

    def load_jit(*args, **kwargs):
        state.loads.append((args, kwargs))
        return _Module()

    class _CppArgs(list):
        def __str__(self):
            return ", ".join(self)

    utils.load_jit = load_jit
    utils.make_cpp_args = lambda *a: _CppArgs(
        ("true" if v else "false") if isinstance(v, bool) else str(v) for v in a
    )
    monkeypatch.setitem(sys.modules, utils.__name__, utils)

    occupancy = ModuleType("sglang.kernels.jit.utils.occupancy")

    class NoSchedulableClustersError(ValueError):
        pass

    def get_max_active_clusters(cluster_size, occupancy):
        n = state.clusters[(cluster_size, occupancy)]
        if n is None:
            raise NoSchedulableClustersError("none")
        return n

    occupancy.NoSchedulableClustersError = NoSchedulableClustersError
    occupancy.get_max_active_clusters = get_max_active_clusters
    monkeypatch.setitem(sys.modules, occupancy.__name__, occupancy)

    arch = ModuleType("sglang.kernels.arch")
    state.arch = SimpleNamespace(
        cuda=SimpleNamespace(supports_cluster=True), supports_pdl=True
    )
    arch.current_arch = lambda: state.arch
    monkeypatch.setitem(sys.modules, arch.__name__, arch)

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
    ((args, kwargs),) = discard.loads
    assert list(args) == ["sgl_nvidia_mega_glm5_3", "topk_v2_discard", "true", "mode1"]
    # SGLang's _jit_topk_v2_module() flags, in its order, with the discard define
    assert kwargs["extra_cuda_cflags"] == [
        "-DSGL_TOPK_MODE=1",
        "-DSGL_TOPK_V2_DISCARD_SCORES=1",
        "-Xptxas=--split-compile=0",
        "-DSGL_TOPK_V2_MAX_C8_OCC2=33",
        "-DSGL_TOPK_V2_MAX_C16_OCC1=0",
    ]
    assert kwargs["cuda_files"] == [str(CUH)]
    assert kwargs["cuda_wrappers"] == [
        ("topk_transform_paged", "TopKKernel<true>::transform_paged")
    ]
    assert re.search(r"static void transform_paged\(", CUH.read_text())


def test_build_follows_the_topk_mode_and_the_device(discard):
    from sglang.srt.environ import envs

    discard.arch = SimpleNamespace(
        cuda=SimpleNamespace(supports_cluster=False), supports_pdl=False
    )
    with envs.SGLANG_TOPK_V2_MODE.override(2):
        discard.mod.build()
    ((args, kwargs),) = discard.loads
    assert list(args)[2:] == ["false", "mode2"]
    assert kwargs["extra_cuda_cflags"] == [
        "-DSGL_TOPK_MODE=2",
        "-DSGL_TOPK_V2_DISCARD_SCORES=1",
        "-Xptxas=--split-compile=0",
    ]
    assert kwargs["cuda_wrappers"][0][1] == "TopKKernel<false>::transform_paged"


def test_build_refuses_capture_and_launch_needs_build(discard, monkeypatch):
    mod = discard.mod
    with pytest.raises(RuntimeError, match="before build"):
        mod.topk_transform_paged_v2_discard(*([None] * 6))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="capture"):
        mod.build()
    assert discard.loads == []


def _routes(monkeypatch):
    """SGLang's DSATopKBackend.topk_transform with each route recorded."""
    from sglang.srt.layers.attention.dsa import dsa_topk_backend

    taken = []
    monkeypatch.setattr(
        dsa_topk_backend,
        "_topk_transform_v2_paged",
        lambda logits, lengths, topk, attn: taken.append("v2_paged") or "v2",
    )
    monkeypatch.setattr(
        dsa_topk_backend,
        "_build_flashinfer_paged_args",
        lambda **kw: (None, None),
    )
    sgl_kernel = ModuleType("sgl_kernel")
    sgl_kernel.fast_topk_v2 = lambda *a, **k: taken.append("unfused") or "unfused"
    sgl_kernel.fast_topk_transform_fused = lambda **k: (
        taken.append("legacy") or "legacy"
    )
    sgl_kernel.fast_topk_transform_ragged_fused = lambda **k: (
        taken.append("legacy") or "legacy"
    )
    monkeypatch.setitem(sys.modules, "sgl_kernel", sgl_kernel)
    flashinfer = ModuleType("flashinfer")
    flashinfer.top_k = lambda *a, **k: taken.append("unfused")
    flashinfer.top_k_page_table_transform = lambda *a, **k: (
        taken.append("legacy") or "legacy"
    )
    flashinfer.top_k_ragged_transform = lambda *a, **k: (
        taken.append("legacy") or "legacy"
    )
    monkeypatch.setitem(sys.modules, "flashinfer", flashinfer)
    return taken


class _IndexerMetadata(SimpleNamespace):
    """DSAIndexerMetadata's fields, and its topk_transform (no ks / cu_seqlens_q /
    ke_offset / batch_idx_list) on SGLang's DSATopKBackend.topk_transform."""

    def get_seqlens_expanded(self):
        return self.attn_metadata.dsa_seqlens_expanded

    def topk_transform(self, logits, topk):
        attn = self.attn_metadata
        return self.topk_backend.topk_transform(
            logits=logits,
            lengths=self.get_seqlens_expanded(),
            topk=topk,
            topk_transform_method=self.topk_transform_method,
            attn_metadata=attn,
            cu_seqlens_q_topk=attn.cu_seqlens_q,
            topk_indices_offset=attn.topk_indices_offset,
            row_starts=None,
            batch_idx_list=None,
            force_unfused_topk=self.force_unfused_topk,
            packed_extend_topk=False,
        )


def _metadata(rows=6, page_rows=None, **over):
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
        DSATopKBackend,
        TopkTransformMethod,
    )

    attn = SimpleNamespace(
        page_size=64,
        dsa_seqlens_expanded=torch.arange(rows, dtype=torch.int32) * 100,
        real_page_table=torch.zeros(
            (rows if page_rows is None else page_rows, 3), dtype=torch.int32
        ),
        topk_v2_plan=torch.zeros((rows + 1, 2), dtype=torch.int32),
        page_table_1=torch.zeros((rows, 8), dtype=torch.int32),
        cu_seqlens_q=torch.arange(rows + 1, dtype=torch.int32),
        topk_indices_offset=None,
        token_to_batch_idx=None,
        prefill_cp_sharded=False,
    )
    args = dict(
        attn_metadata=attn,
        topk_backend=DSATopKBackend.SGL_KERNEL,
        topk_transform_method=TopkTransformMethod.PAGED,
        force_unfused_topk=False,
    )
    args.update(over)
    return _IndexerMetadata(**args)


def _cases():
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
        DSATopKBackend,
        TopkTransformMethod,
    )

    yield "v2 paged", {}, {}, 2048, True
    yield "topk 1", {}, {}, 1, True
    yield "topk 0", {}, {}, 0, False
    yield "topk 4096", {}, {}, 4096, False
    yield "unfused", dict(force_unfused_topk=True), {}, 2048, False
    yield "flashinfer", dict(topk_backend=DSATopKBackend.FLASHINFER), {}, 2048, False
    yield "torch", dict(topk_backend=DSATopKBackend.TORCH), {}, 16, False
    yield (
        "ragged",
        dict(topk_transform_method=TopkTransformMethod.RAGGED),
        {},
        2048,
        False,
    )
    yield "page rows", {}, dict(page_rows=3), 2048, False
    yield "fuse off", {}, {}, 2048, "SGLANG_DSA_FUSE_TOPK"
    yield "v2 off", {}, {}, 2048, "SGLANG_OPT_USE_TOPK_V2"


@pytest.mark.parametrize("case", list(_cases()), ids=lambda c: c[0])
def test_the_discard_takes_exactly_sglangs_v2_paged_route(discard, monkeypatch, case):
    from contextlib import ExitStack

    from sglang.srt.environ import envs

    _, over, shape, topk, expect = case
    taken = _routes(monkeypatch)
    mod = discard.mod
    mod.build()
    meta = _metadata(**shape, **over)
    logits = torch.zeros((6, 4096), dtype=torch.float32)
    with ExitStack() as stack:
        if isinstance(expect, str):
            stack.enter_context(getattr(envs, expect).override(False))
            expect = False
        assert mod.takes_discard(meta, logits, topk) is expect
        try:
            meta.topk_transform(logits, topk)
        except RuntimeError:
            # a route SGLang refuses (torch with the fused transform, RAGGED without
            # offsets) never takes the discard either
            taken.append("refused")
        assert len(taken) == 1 and (taken[0] == "v2_paged") is expect, taken
        taken.clear()
        # elsewhere the call is SGLang's own
        meta.topk_transform = lambda logits, topk: ("sglang", logits, topk)
        out = mod.topk_transform(meta, logits, topk)
    if not expect:
        assert out == ("sglang", logits, topk) and discard.launches == []
    else:
        assert taken == [] and len(discard.launches) == 1
        ((scores, lengths, page_table, dest, page_size, plan, raw),) = discard.launches
        attn = meta.attn_metadata
        assert scores is logits and lengths is attn.dsa_seqlens_expanded
        assert page_table is attn.real_page_table and plan is attn.topk_v2_plan
        assert page_size == 64 and raw is None
        assert dest is out and out.shape == (6, topk) and out.dtype == torch.int32
