# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The fused shared gate_up kernel (glm5_3/sm103/ep/warp_splitk.py) compiles through SGLang's persistent CuTe
cache:

- the cache key names the kernel class and every compile-time constant (rows, shape, tactic, PDL), never the device;
- a stored kernel is served without compiling and without touching a device;
- on a GPU, a second process's cache loads what the first stored.
"""

import dataclasses
import importlib.util

import pytest

ws = pytest.importorskip("sgl_nvidia_mega.glm5_3.sm103.ep.warp_splitk")

GLM_N, GLM_K = 4096, 6144
TACTIC = ws.WarpSplitKTactic(32, 8, 256, 11, 2)
needs_sglang = pytest.mark.skipif(importlib.util.find_spec("sglang") is None, reason="needs SGLang's CuTe cache")


def _fresh_cache(monkeypatch, rc, cache):
    monkeypatch.setattr(rc, "_jit_cache", cache)
    monkeypatch.setattr(rc, "compile_stats", {"compiled": 0, "cached": 0, "not_stored": 0})


def test_the_compile_is_keyed_by_every_constant(monkeypatch):
    from sgl_nvidia_mega.glm5_3.runtime import compile as rc

    seen = []
    monkeypatch.setattr(
        rc, "compile_cached", lambda kernel, constexprs, fn: seen.append((kernel, constexprs, fn)) or "compiled"
    )
    assert ws._compile(3, 7, GLM_N, GLM_K, TACTIC, True) == "compiled"
    ((kernel, constexprs, _fn),) = seen
    assert isinstance(kernel, ws.CpAsyncWarpSplitKKernel)
    assert constexprs == {
        "m": 7,
        "n": GLM_N,
        "k": GLM_K,
        "tactic": dataclasses.astuple(TACTIC),
        "pdl": True,
    }
    # The device index keys only the in-process table, never the stored object.
    ws._compile(5, 7, GLM_N, GLM_K, TACTIC, True)
    assert seen[1][1] == seen[0][1]


@needs_sglang
def test_a_stored_kernel_is_served_without_a_device(monkeypatch):
    from sglang.kernels.jit.cute_aot_cache import JITCache

    from sgl_nvidia_mega.glm5_3.runtime import compile as rc

    stored = object()
    constexprs = {"m": 7, "n": GLM_N, "k": GLM_K, "tactic": dataclasses.astuple(TACTIC), "pdl": True}
    cache = JITCache()
    cache[rc.compile_key(ws.CpAsyncWarpSplitKKernel(TACTIC, True), constexprs)] = stored
    _fresh_cache(monkeypatch, rc, cache)
    monkeypatch.setattr(ws.cute_ext, "compile", lambda *a, **k: pytest.fail("compiled"))
    monkeypatch.setattr(ws._torch, "empty", lambda *a, **k: pytest.fail("allocated on a device"))
    assert ws._compile(0, 7, GLM_N, GLM_K, TACTIC, True) is stored
    assert rc.compile_stats == {"compiled": 0, "cached": 1, "not_stored": 0}


@needs_sglang
@pytest.mark.skipif(not ws._torch.cuda.is_available(), reason="compiles from CUDA operands")
def test_a_stored_kernel_is_loaded_by_a_new_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_CUTE_AOT_CACHE_DIR", str(tmp_path / "cute"))
    from sglang.kernels.jit import cute_aot_cache

    from sgl_nvidia_mega.glm5_3.runtime import compile as rc

    # Only this test's cache directory: no prebuilt objects an installed package ships.
    monkeypatch.setattr(cute_aot_cache, "packaged_roots", lambda: (), raising=False)
    _fresh_cache(monkeypatch, rc, None)
    ws._compile(0, 7, GLM_N, GLM_K, TACTIC, True)
    assert rc.compile_stats == {"compiled": 1, "cached": 0, "not_stored": 0}
    assert list((tmp_path / "cute").rglob("*.o"))

    _fresh_cache(monkeypatch, rc, None)  # a new process's cache: nothing in memory
    monkeypatch.setattr(ws.cute_ext, "compile", lambda *a, **k: pytest.fail("compiled again"))
    ws._compile(0, 7, GLM_N, GLM_K, TACTIC, True)
    assert rc.compile_stats["cached"] == 1
