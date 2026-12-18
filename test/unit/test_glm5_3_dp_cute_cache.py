# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DP attention path's CuTe kernels (qkv_a push GEMM, kmla sparse MLA decode, uk_qpack) compile through SGLang's
persistent CuTe cache (``runtime.compile.compile_cached``):

- the cache key names the kernel class and every compile-time constant, never the device;
- a stored kernel is served without compiling;
- on a GPU, a second process's cache loads what the first stored.
"""

import importlib.util

import pytest
import torch

needs_sglang = pytest.mark.skipif(importlib.util.find_spec("sglang") is None, reason="needs SGLang's CuTe cache")
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="compiles from CUDA operands")

TACTIC = (32, 8, 256, 4, 2)


def _fresh_cache(monkeypatch, rc, cache):
    monkeypatch.setattr(rc, "_jit_cache", cache)
    monkeypatch.setattr(rc, "compile_stats", {"compiled": 0, "cached": 0, "not_stored": 0})


def test_the_push_gemm_is_keyed_by_every_constant(monkeypatch):
    qa_push = pytest.importorskip("sgl_nvidia_mega.glm5_3.sm103.attn_tp.qa_push")
    from sgl_nvidia_mega.glm5_3.runtime import compile as rc

    seen = []
    monkeypatch.setattr(rc, "compile_cached", lambda kernel, constexprs, fn: seen.append((kernel, constexprs)) or "k")
    weight = torch.empty((2112, 6144), dtype=torch.bfloat16)
    assert qa_push._compile(weight, TACTIC, True) == "k"
    ((kernel, constexprs),) = seen
    assert type(kernel).__name__ == "_AllGatherPushWarpSplitKKernel"
    assert constexprs == {"n": 2112, "k": 6144, "max_m": qa_push.MAX_M, "tactic": TACTIC, "pdl": True}


@needs_sglang
def test_a_stored_push_gemm_is_served_without_compiling(monkeypatch):
    qa_push = pytest.importorskip("sgl_nvidia_mega.glm5_3.sm103.attn_tp.qa_push")
    from sglang.kernels.jit.cute_aot_cache import JITCache

    from sgl_nvidia_mega.glm5_3.runtime import compile as rc

    stored = object()
    kernel = qa_push._AllGatherPushWarpSplitKKernel(qa_push.WarpSplitKTactic(*TACTIC), True)
    constexprs = {"n": 2112, "k": 6144, "max_m": qa_push.MAX_M, "tactic": TACTIC, "pdl": True}
    cache = JITCache()
    cache[rc.compile_key(kernel, constexprs)] = stored
    _fresh_cache(monkeypatch, rc, cache)
    monkeypatch.setattr(qa_push.cute_ext, "compile", lambda *a, **k: pytest.fail("compiled"))
    assert qa_push._compile(torch.empty((2112, 6144), dtype=torch.bfloat16), TACTIC, True) is stored
    assert rc.compile_stats == {"compiled": 0, "cached": 1, "not_stored": 0}


def _isolated_cache(tmp_path, monkeypatch, rc):
    monkeypatch.setenv("SGLANG_CUTE_AOT_CACHE_DIR", str(tmp_path / "cute"))
    from sglang.kernels.jit import cute_aot_cache

    monkeypatch.setattr(cute_aot_cache, "packaged_roots", lambda: (), raising=False)
    _fresh_cache(monkeypatch, rc, None)


@needs_sglang
@needs_gpu
def test_a_stored_kmla_kernel_is_loaded_by_a_new_cache(tmp_path, monkeypatch):
    kmla = pytest.importorskip("sgl_nvidia_mega.glm5_3.sm103.attention.kmla_sparse_mla_decode")
    from sgl_nvidia_mega.glm5_3.runtime import compile as rc

    _isolated_cache(tmp_path, monkeypatch, rc)
    monkeypatch.setattr(kmla, "_COMPILED", {})
    kmla.compile_decode(0, 16, 2)
    assert rc.compile_stats == {"compiled": 1, "cached": 0, "not_stored": 0}
    _fresh_cache(monkeypatch, rc, None)  # a new process's cache
    monkeypatch.setattr(kmla, "_COMPILED", {})
    monkeypatch.setattr(kmla.cute, "compile", lambda *a, **k: pytest.fail("compiled again"))
    kmla.compile_decode(0, 16, 2)
    assert rc.compile_stats["cached"] == 1


@needs_sglang
@needs_gpu
def test_a_stored_uk_qpack_kernel_is_loaded_by_a_new_cache(tmp_path, monkeypatch):
    uk = pytest.importorskip("sgl_nvidia_mega.glm5_3.dp.uk_qpack")
    tc = pytest.importorskip("sgl_nvidia_mega.glm5_3.sm103.attention.uk_qpack_tcgen05")
    from sgl_nvidia_mega.glm5_3.runtime import compile as rc

    _isolated_cache(tmp_path, monkeypatch, rc)
    heads, k, n, rope = 16, 192, 512, 64
    w_kc = torch.zeros((heads, n, k), dtype=torch.bfloat16, device="cuda").transpose(1, 2)
    cos_sin = torch.zeros((1024, rope), dtype=torch.float32, device="cuda")
    monkeypatch.setattr(tc, "_COMPILED", {})
    uk.build(w_kc=w_kc, cos_sin_cache=cos_sin, is_neox=False, rows=[32])
    first = dict(rc.compile_stats)
    assert first["compiled"] >= 1 and first["not_stored"] == 0
    _fresh_cache(monkeypatch, rc, None)
    monkeypatch.setattr(tc, "_COMPILED", {})
    monkeypatch.setattr(tc.cute_ext, "compile", lambda *a, **k: pytest.fail("compiled again"))
    uk.build(w_kc=w_kc, cos_sin_cache=cos_sin, is_neox=False, rows=[32])
    assert rc.compile_stats["cached"] == first["compiled"]
