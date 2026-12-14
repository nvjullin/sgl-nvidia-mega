# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The attention-TP o_proj push GEMM (glm5_3/sm103/attn_tp/oproj_push.py) on CPU, with
CuTe DSL, the CUDA driver bindings and SGLang's TGV GEMM and BF16 dispatch faked.

- o_proj push: it runs SGLang's TGV pick only where its staging tile fits, and serves
  only rows that split over the ranks and that SGLang's dispatch runs on TGV, the
  dispatch read in its branch order (no autotune pick); on the GB300 production setup
  (o_proj [6144, 4096], attention TP 4) that is 20-44 and 52-60 group rows;
- the build compiles once per tactic for the served rows, raises during CUDA graph
  capture, and a launch raises for rows that were not built or for another tactic;
- a launch hands the kernel the slot layout it was given.
"""

import contextlib
import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

BF16 = torch.bfloat16
# cutlass.utils.get_smem_capacity_in_bytes("sm_100")
SMEM_CAPACITY = 232448
_MK = "sgl_nvidia_mega.glm5_3.sm103"
_OPROJ = f"{_MK}.attn_tp.oproj_push"
_RELOADED = (_OPROJ,)
_TGV = "sglang.kernels.ops.gemm.cutedsl_bf16_gemm"
_UNQUANT = "sglang.srt.layers.quantization.unquant"


class _Stub:
    """Any CuTe DSL or CUDA name the modules touch at import or launch: attributes and
    calls give stubs; as a decorator it returns the decorated function."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Stub()

    def __call__(self, *args, **kwargs):
        if (
            len(args) == 1
            and not kwargs
            and callable(args[0])
            and not isinstance(args[0], _Stub)
        ):
            return args[0]
        return _Stub()


class _FakeModule(ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Stub()


class _Compiled:
    def __init__(self, state, what):
        self.state, self.what = state, what

    def __call__(self, *args):
        self.state.launches.append((self.what, args))


class _CuteExperimental(_Stub):
    """``cutlass.cute.experimental``: ``compile`` records the kernel object."""

    def __init__(self, state):
        self._state = state

    def compile(self, kernel, *args):
        self._state.compiles.append(kernel)
        return _Compiled(self._state, kernel)


def _smem_capacity(arch):
    assert arch == "sm_100"
    return SMEM_CAPACITY


def _install(monkeypatch, name, module):
    monkeypatch.setitem(sys.modules, name, module)
    parent, _, child = name.rpartition(".")
    if parent in sys.modules and isinstance(sys.modules[parent], _FakeModule):
        setattr(sys.modules[parent], child, module)


# SGLang's TGV tactic table entries the fake TGV module resolves: (cta_m, cta_n,
# stages, use_2cta), as in cutedsl_bf16_gemm._TGV_CUTE_EXT_TACTIC_CONFIGS; 99 is no
# TGV tactic, an M tile that is not a multiple of 8.
_CONFIGS = {
    9: (64, 64, 7, False),
    12: (128, 16, 6, False),
    21: (64, 32, 11, True),
    23: (64, 64, 9, True),
    24: (64, 128, 7, True),
    28: (128, 128, 4, True),
    99: (60, 8, 6, False),
}


def _leading(t: torch.Tensor) -> int:
    return next((i for i, s in enumerate(t.stride()) if s == 1), t.dim() - 1)


@pytest.fixture
def fake(monkeypatch):
    """The module imported under fake CuTe DSL, CUDA driver, SGLang TGV GEMM and
    SGLang BF16 dispatch; torch.cuda's device, stream and capture queries faked."""
    state = SimpleNamespace(
        compiles=[],
        launches=[],
        picks={},
        capturing=False,
    )
    for name in ("cuda", "cuda.bindings", "cuda.bindings.driver"):
        _install(monkeypatch, name, _FakeModule(name))
    for name in (
        "cutlass",
        "cutlass.cute",
        "cutlass.cute.nvgpu",
        "cutlass.cute.runtime",
        "cutlass._mlir",
        "cutlass._mlir.dialects",
        "cutlass.cutlass_dsl",
        "cutlass.experimental",
        "cutlass.utils",
        "cutlass.utils.blackwell_helpers",
    ):
        _install(monkeypatch, name, _FakeModule(name))
    cutlass = sys.modules["cutlass"]
    cutlass.Int64 = lambda value: ("i64", int(value))
    cutlass.Int32 = lambda value: ("i32", int(value))
    sys.modules["cutlass.utils"].get_smem_capacity_in_bytes = _smem_capacity
    sys.modules["cutlass.cute"].experimental = _CuteExperimental(state)

    class TgvGemmCuteExtKernel:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    def _to_cute_swap(a, b, out, bias):
        assert bias is None
        a_swap = b.unsqueeze(0).transpose(-2, -1)
        b_swap = a.unsqueeze(0).transpose(-2, -1)
        c_swap = out.unsqueeze(0).transpose(-2, -1)
        return "a", "b", "c", None, tuple(map(_leading, (a_swap, b_swap, c_swap)))

    tgv = _FakeModule(_TGV)
    tgv.TgvGemmCuteExtKernel = TgvGemmCuteExtKernel
    tgv._TGV_CUTE_EXT_CTA_K = 128
    tgv._pick_tactic = lambda m, n, k: state.picks[(m, n, k)]
    tgv._resolve_tactic = lambda tactic: _CONFIGS[tactic]
    tgv._to_cute_swap = _to_cute_swap
    monkeypatch.setitem(sys.modules, _TGV, tgv)

    # SGLang's BF16 GEMM route view: the low-M autotuned mm_bf16 up to 16 rows, TGV at
    # _pick_tactic's tactic above; a test changes the kind per row count.
    class Kind:
        LOW_M_AUTOTUNE, TGV, CUBLAS = "low_m_autotune", "tgv", "cublas"

    state.kinds = {}

    def bf16_gemm_route(m, n, k, *, has_bias=False):
        kind = state.kinds.get(m, Kind.LOW_M_AUTOTUNE if m <= 16 else Kind.TGV)
        tactic = state.picks.get((m, n, k)) if kind is Kind.TGV else None
        return SimpleNamespace(kind=kind, tgv_tactic=tactic)

    state.unquant = SimpleNamespace(Bf16GemmKind=Kind, bf16_gemm_route=bf16_gemm_route)
    state.kind = Kind

    class _Unquant(ModuleType):
        def __getattr__(self, name):
            return getattr(state.unquant, name)

    monkeypatch.setitem(sys.modules, _UNQUANT, _Unquant(_UNQUANT))

    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda device=None: SimpleNamespace(cuda_stream=7),
    )
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: state.capturing
    )

    # Import the modules afresh under the fakes, then put back what was there: the
    # sys.modules entries and the package attributes the import rebinds.
    saved = {name: sys.modules.pop(name) for name in _RELOADED if name in sys.modules}
    try:
        state.oproj = importlib.import_module(_OPROJ)
        yield state
    finally:
        for name in _RELOADED:
            module = sys.modules.pop(name, None)
            parent, _, child = name.rpartition(".")
            package = sys.modules.get(parent)
            if package is None or module is None:
                continue
            if package.__dict__.get(child) is module:
                if name in saved:
                    setattr(package, child, saved[name])
                else:
                    delattr(package, child)
        sys.modules.update(saved)


# ---------------------------------------------------------------- o_proj push


@pytest.mark.parametrize(
    "pick, served",
    [
        (21, 21),  # the staging tile fits exactly: 11 * 80 * 256 + 4096 + 3072
        (23, 23),  # the same: 9 * 96 * 256 + 8192 + 3072
        (28, 28),  # the same: 4 * 192 * 256 + 32768 + 3072
        (12, 12),
        (24, None),  # 7 * 128 * 256 + 16384 + 3072 > capacity
        (9, None),  # 7 * 128 * 256 + 8192 + 3072 > capacity
        (99, None),  # M tile not a multiple of 8
    ],
)
def test_oproj_push_tactic_is_the_tgv_pick_when_its_staging_fits(fake, pick, served):
    assert fake.oproj.push_tactic(pick) == served


@pytest.mark.parametrize(
    "m, n, k, world",
    [(0, 6144, 4096, 4), (24, 6140, 4096, 4), (24, 6144, 4092, 4), (20, 6144, 4096, 0)],
)
def test_oproj_serves_refuses_shapes_before_the_route(fake, m, n, k, world):
    fake.picks[(24, 6144, 4096)] = 21
    assert fake.oproj.serves(m, n, k, world) is None


def test_oproj_stock_tgv_tactic_follows_sglangs_route(fake):
    fake.picks.update({(20, 6144, 4096): 21, (16, 6144, 4096): 21})
    assert fake.oproj.stock_tgv_tactic(20, 6144, 4096) == 21
    # the low-M autotuned mm_bf16 takes up to 16 rows: no TGV there
    assert fake.oproj.stock_tgv_tactic(16, 6144, 4096) is None
    fake.kinds[20] = fake.kind.CUBLAS
    assert fake.oproj.stock_tgv_tactic(20, 6144, 4096) is None


def test_oproj_serves_even_rows_on_stock_tgv_with_a_tactic(fake):
    fake.picks.update({(m, 6144, 4096): 21 for m in range(1, 65)})
    fake.picks[(32, 6144, 4096)] = 24
    fake.kinds[28] = fake.kind.CUBLAS
    served = {m: fake.oproj.serves(m, 6144, 4096, 4) for m in range(0, 41)}
    assert {m: t for m, t in served.items() if t is not None} == {
        20: 21,
        24: 21,
        36: 21,
        40: 21,
    }


def test_oproj_build_compiles_once_per_tactic_for_served_rows(fake, monkeypatch):
    compiles = []
    monkeypatch.setattr(
        fake.oproj,
        "_compile",
        lambda *key: compiles.append(key) or _Compiled(fake, key),
    )
    fake.picks.update({(m, 6144, 4096): 21 if m <= 32 else 23 for m in range(1, 129)})
    weight = torch.zeros(6144, 4096, dtype=BF16)
    served = fake.oproj.build(weight, range(4, 65, 4), 4)
    assert served == {m: 21 if m <= 32 else 23 for m in range(20, 65, 4)}
    assert sorted(compiles) == [
        (None, 21, True, (2, 1, 1), 4),
        (None, 23, True, (2, 1, 1), 4),
    ]
    assert fake.oproj.built_tactic(None, 36, 6144, 4096, 4) == 23
    assert fake.oproj.built_tactic(None, 16, 6144, 4096, 4) is None
    assert fake.oproj.built_tactic(None, 36, 6144, 4096, 2) is None


def test_oproj_build_refuses_under_capture(fake, monkeypatch):
    monkeypatch.setattr(fake.oproj, "_compile", lambda *key: pytest.fail("compiled"))
    fake.capturing = True
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        fake.oproj.build(torch.zeros(6144, 4096, dtype=BF16), [24], 4)
    assert not fake.oproj._BUILT


def _oproj_launch(fake, m, *, tactic=21, world=4, phase_stride=None, x=None):
    weight = torch.zeros(6144, 4096, dtype=BF16)
    fake.oproj.gemm_reduce_scatter_push(
        torch.zeros(m, 4096, dtype=BF16) if x is None else x,
        weight,
        torch.empty(m, 6144, dtype=BF16),
        tactic=tactic,
        owner_bases=torch.arange(world, dtype=torch.int64) << 30,
        phase_stride=world << 20 if phase_stride is None else phase_stride,
        epoch_ptr=4096,
        shard_rows=m // world,
    )


def test_oproj_launch_needs_the_built_rows_and_tactic(fake, monkeypatch):
    monkeypatch.setattr(fake.oproj, "_compile", lambda *key: _Compiled(fake, key))
    fake.picks.update({(24, 6144, 4096): 21, (28, 6144, 4096): 21})
    fake.oproj.build(torch.zeros(6144, 4096, dtype=BF16), [24], 4)
    with pytest.raises(RuntimeError, match="not built for 28 rows"):
        _oproj_launch(fake, 28)
    with pytest.raises(ValueError, match="built at tactic 21"):
        _oproj_launch(fake, 24, tactic=23)
    # a shard larger than its slot
    with pytest.raises(AssertionError):
        _oproj_launch(fake, 24, phase_stride=4 * 6 * 6144 * 2 - 4)
    assert not fake.launches


def test_oproj_launch_passes_the_slot_layout(fake, monkeypatch):
    monkeypatch.setattr(fake.oproj, "_compile", lambda *key: _Compiled(fake, key))
    fake.picks[(24, 6144, 4096)] = 21
    fake.oproj.build(torch.zeros(6144, 4096, dtype=BF16), [24], 4)
    _oproj_launch(fake, 24)
    ((key, args),) = fake.launches
    assert key == (None, 21, True, (2, 1, 1), 4)
    assert args[:3] == ("a", "b", "c")
    assert args[4:7] == (("i64", 4096), ("i64", 4 << 20), ("i32", 6))
