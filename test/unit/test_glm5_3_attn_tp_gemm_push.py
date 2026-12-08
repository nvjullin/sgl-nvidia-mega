# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The attention-TP push GEMMs (glm5_3/sm103/attn_tp/qa_push.py, oproj_push.py) on CPU,
with CuTe DSL, the CUDA driver bindings and SGLang's TGV GEMM and BF16 dispatch faked.

- qkv_a push: the tactic table picks per row count, every listed tactic is legal and
  fits shared memory with the phase slot, an illegal entry pushes nothing;
- o_proj push: it runs SGLang's TGV pick only where its staging tile fits, and serves
  only rows that split over the ranks and that SGLang's dispatch runs on TGV, the
  dispatch read in its branch order (no autotune pick); on the GB300 production setup
  (o_proj [6144, 4096], attention TP 4) that is 20-44 and 52-60 group rows;
- both builds compile once per tactic for the served rows, raise during CUDA graph
  capture, and a launch raises for rows that were not built or for another tactic;
- a launch hands the kernel the slot layout it was given.
"""

import __future__

import ast
import contextlib
import hashlib
import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

BF16 = torch.bfloat16
# cutlass.utils.get_smem_capacity_in_bytes("sm_100")
SMEM_CAPACITY = 232448
_MK = "sgl_nvidia_mega.glm5_3.sm103"
_QA = f"{_MK}.attn_tp.qa_push"
_OPROJ = f"{_MK}.attn_tp.oproj_push"
_RELOADED = (f"{_MK}.ep.warp_splitk", _QA, _OPROJ)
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
    """The two modules imported under fake CuTe DSL, CUDA driver, SGLang TGV GEMM and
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
    # SGLang's BF16 dispatch as initialize_bf16_gemm_config leaves it for the cutedsl
    # backend on SM103 with FlashInfer autotune on; a test changes what it checks.
    state.unquant = SimpleNamespace(
        _BF16_LOW_M_AUTOTUNE_MAX_M=16,
        _enable_bf16_splitk_gemm=True,
        _mm_bf16=object(),
        _use_cutedsl_bf16_gemm=lambda m, n, k: True,
        _use_hopper_bf16_gemv=None,
        _use_hopper_bf16_tiny_gemv=None,
        use_bf16_splitk_gemm=lambda m, n, k: False,
    )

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
        state.qa = importlib.import_module(_QA)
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


# ---------------------------------------------------------------- qkv_a push


@pytest.mark.parametrize(
    "m, n, tactic",
    [
        (1, 2784, (32, 8, 256, 11, 2)),
        (8, 2784, (32, 8, 256, 11, 2)),
        (9, 2784, (32, 16, 256, 9, 2)),
        (16, 2784, (32, 16, 256, 9, 2)),
        (17, 2784, (32, 32, 256, 5, 2)),
        (32, 2784, (32, 32, 256, 5, 2)),
        (8, 2624, (32, 8, 256, 10, 2)),
        (9, 2624, (32, 16, 256, 9, 2)),
        (21, 2624, (32, 32, 256, 5, 2)),
        (0, 2784, None),
        (33, 2784, None),
        (8, 2048, None),
    ],
)
def test_qkv_a_push_tactic_per_row_count(fake, m, n, tactic):
    assert fake.qa.push_tactic(m, n, 6144) == tactic


def test_qkv_a_tactics_are_legal_and_fit_with_the_phase_slot(fake):
    from sgl_nvidia_mega.glm5_3.sm103.ep import warp_splitk

    m_lo = 1
    for (n, k), entries in fake.qa._TACTICS.items():
        m_lo = 1
        for m_hi, fields in entries:
            tactic = warp_splitk.WarpSplitKTactic(*fields)
            for m in range(m_lo, m_hi + 1):
                warp_splitk.validate_tactic(tactic, m, n, k)
                assert fake.qa.push_tactic(m, n, k) == fields
            assert (
                warp_splitk._smem_bytes(tactic) + fake.qa._PHASE_SMEM_BYTES
                <= SMEM_CAPACITY
            )
            # the epilogue stages the BF16 tile over the FP32 partials
            partials = (
                warp_splitk._COMPUTE_WARPS
                * (tactic.output_tile * tactic.token_tile // 32)
                * 34
                * 4
            )
            assert tactic.output_tile * tactic.token_tile * 2 <= partials
            assert tactic.output_tile % 8 == 0
            m_lo = m_hi + 1
        assert m_lo == fake.qa.MAX_M + 1


# The warp split-K helpers qa_push takes from sm103/ep/warp_splitk.py, whose code (ast.unparse
# digest under Python 3.12) equals FlashInfer 0.7.4's (77039051b0be) dense_bf16_gemm_warp_splitk.py:
# the push GEMM is FlashInfer's kernel only while they stay so.
_SHARED_HELPERS = (
    "_MMA_SHAPE",
    "_COMPUTE_WARPS",
    "_A_LOADER_WARPS",
    "_A_LOADER_THREADS",
    "_MAX_M",
    "_MAILBOX_GROUP_VALUES",
    "_MAILBOX_PADDED_GROUP_VALUES",
    "_partial_offset",
    "_a_fragment_offset",
    "_b_pair_offset",
    "_ldmatrix_x4",
    "_l2_policy_evict_first",
    "_cp_async_16_with_policy",
    "WarpSplitKTactic",
    "_align_up",
    "_smem_bytes",
    "_make_smem_layout",
)
_FLASHINFER_0_7_4_HELPERS = "5d983cd4b2fe39e8"


def test_qkv_a_push_shares_flashinfer_0_7_4_helpers():
    import sgl_nvidia_mega

    path = Path(sgl_nvidia_mega.__file__).parent / "glm5_3/sm103/ep/warp_splitk.py"
    nodes = {_top_level_name(n): n for n in ast.parse(path.read_text()).body}
    digest = hashlib.sha256(
        "".join(ast.unparse(nodes[name]) for name in _SHARED_HELPERS).encode()
    ).hexdigest()[:16]
    assert digest == _FLASHINFER_0_7_4_HELPERS, (
        "sm103/ep/warp_splitk.py changed a helper the qkv_a push kernel shares: check it "
        "against FlashInfer 0.7.4's warp split-K kernel before re-pinning"
    )


def test_qkv_a_push_refuses_an_illegal_table_entry(fake, monkeypatch):
    # stages beyond the ring cap
    monkeypatch.setitem(fake.qa._TACTICS, (2784, 6144), ((8, (32, 8, 256, 17, 2)),))
    assert fake.qa.push_tactic(4, 2784, 6144) is None


def test_qkv_a_build_compiles_once_per_tactic_for_served_rows(fake):
    weight = torch.zeros(2784, 6144, dtype=BF16)
    served = fake.qa.build(weight, [1, 4, 8, 9, 16, 21, 32, 33, 40, 0, 4])
    assert served == {
        1: (32, 8, 256, 11, 2),
        4: (32, 8, 256, 11, 2),
        8: (32, 8, 256, 11, 2),
        9: (32, 16, 256, 9, 2),
        16: (32, 16, 256, 9, 2),
        21: (32, 32, 256, 5, 2),
        32: (32, 32, 256, 5, 2),
    }
    compiled = sorted(
        (k.output_tile, k.token_tile, k.k_tile, k.stages, k.b_loader_warps, k.use_pdl)
        for k in fake.compiles
    )
    assert compiled == [
        (32, 8, 256, 11, 2, True),
        (32, 16, 256, 9, 2, True),
        (32, 32, 256, 5, 2, True),
    ]
    assert fake.compiles[0].smem_bytes > 0
    assert fake.qa.built_tactic(None, 21, 2784, 6144) == (32, 32, 256, 5, 2)
    assert fake.qa.built_tactic(None, 33, 2784, 6144) is None
    # a second build of the same rows compiles nothing
    fake.qa.build(weight, [2, 30])
    assert len(fake.compiles) == 3


def test_qkv_a_build_refuses_under_capture(fake):
    fake.capturing = True
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        fake.qa.build(torch.zeros(2784, 6144, dtype=BF16), [8])
    assert not fake.compiles and not fake.qa._BUILT


def test_qkv_a_build_refuses_a_strided_weight(fake):
    weight = torch.zeros(2784, 6144 * 2, dtype=BF16)[:, :6144]
    with pytest.raises(ValueError, match="row-major BF16"):
        fake.qa.build(weight, [8])


def test_qkv_a_launch_needs_the_built_rows_and_tactic(fake):
    weight = torch.zeros(2784, 6144, dtype=BF16)
    fake.qa.build(weight, [8])
    kwargs = dict(
        mc_base=1 << 40,
        epoch_ptr=4096,
        rank=1,
        world_size=4,
        slot_bytes=1 << 20,
    )
    with pytest.raises(RuntimeError, match="not built for 9 rows"):
        fake.qa.gemm_all_gather_push(
            torch.zeros(9, 6144, dtype=BF16),
            weight,
            tactic=(32, 16, 256, 9, 2),
            **kwargs,
        )
    with pytest.raises(ValueError, match="built at"):
        fake.qa.gemm_all_gather_push(
            torch.zeros(8, 6144, dtype=BF16),
            weight,
            tactic=(32, 8, 256, 10, 2),
            **kwargs,
        )
    assert not fake.launches


def test_qkv_a_launch_passes_the_slot_layout(fake):
    weight = torch.zeros(2784, 6144, dtype=BF16)
    fake.qa.build(weight, [8])
    fake.qa.gemm_all_gather_push(
        torch.zeros(8, 6144, dtype=BF16),
        weight,
        tactic=(32, 8, 256, 11, 2),
        mc_base=1 << 40,
        epoch_ptr=4096,
        rank=3,
        world_size=4,
        slot_bytes=1 << 20,
    )
    ((kernel, args),) = fake.launches
    assert kernel.token_tile == 8 and kernel.stages == 11
    # mc_base, the epoch word, rank r's slot and the phase stride, in 16 B packs
    assert args[2:6] == (
        ("i64", 1 << 40),
        ("i64", 4096),
        ("i64", 3 * (1 << 16)),
        ("i64", 4 * (1 << 16)),
    )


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
    fake.picks[(24, 6144, 4096)] = pick
    assert fake.oproj.push_tactic(24, 6144, 4096) == served


@pytest.mark.parametrize(
    "m, n, k", [(0, 6144, 4096), (24, 6140, 4096), (24, 6144, 4092)]
)
def test_oproj_push_tactic_refuses_shapes_before_picking(fake, m, n, k):
    assert fake.oproj.push_tactic(m, n, k) is None


@pytest.mark.parametrize(
    "change, m, runs_tgv",
    [
        ({}, 20, True),
        # the low-M autotuned mm_bf16 takes up to 16 rows under capture
        ({}, 16, False),
        ({"_mm_bf16": None}, 16, True),
        ({"_mm_bf16": None}, 4, True),
        # a tuned split-K table entry goes first
        ({"use_bf16_splitk_gemm": lambda m, n, k: m == 20}, 20, False),
        (
            {
                "use_bf16_splitk_gemm": lambda m, n, k: True,
                "_enable_bf16_splitk_gemm": False,
            },
            20,
            True,
        ),
        ({"_use_hopper_bf16_tiny_gemv": lambda m, n, k: False}, 20, False),
        ({"_use_hopper_bf16_gemv": lambda m, n, k: False}, 20, False),
        # TGV's own shape rule, or no cutedsl backend at all
        ({"_use_cutedsl_bf16_gemm": lambda m, n, k: m != 20}, 20, False),
        ({"_use_cutedsl_bf16_gemm": None}, 20, False),
    ],
)
def test_oproj_stock_runs_tgv_follows_the_dispatch(fake, change, m, runs_tgv):
    for name, value in change.items():
        setattr(fake.unquant, name, value)
    assert fake.oproj.stock_runs_tgv(m, 6144, 4096) is runs_tgv


def test_oproj_serves_even_rows_on_stock_tgv_with_a_tactic(fake):
    fake.picks.update({(m, 6144, 4096): 21 for m in range(1, 65)})
    fake.picks[(32, 6144, 4096)] = 24
    fake.unquant._use_cutedsl_bf16_gemm = lambda m, n, k: m != 28
    served = {m: fake.oproj.serves(m, 6144, 4096, 4) for m in range(0, 41)}
    assert {m: t for m, t in served.items() if t is not None} == {
        20: 21,
        24: 21,
        36: 21,
        40: 21,
    }
    assert fake.oproj.serves(20, 6144, 4096, 0) is None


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


# ------------------------------------------- the GB300 production setup (SGLang's rules)

# SGLang's TGV tactic pick and shape rule, and its BF16 split-K tables and low-M bound,
# exactly as SGLang main 9e29fd260f defines them (ast.unparse digest under Python 3.12):
# the production rows below are derived from these.
_TGV_RULES = (
    "kernels/ops/gemm/cutedsl_bf16_gemm.py",
    (
        "_TGV_CUTE_EXT_CTA_K",
        "_TGV_CUTE_EXT_DEFAULT_TACTIC",
        "_TGV_CUTE_EXT_TACTIC_CONFIGS",
        "_resolve_tactic",
        "_TGV_TACTIC_LADDER",
        "_grid_ctas",
        "_pick_tactic",
        "_K3_TGV_WIN_SHAPES",
        "_K3_FRONT_WARP_SPLITK",
        "TGVMRanges",
        "_MODEL_TGV_M_RANGES",
        "_model_takes_tgv",
        "_model_tgv_tactic",
        "_MUSE_SPARK_TGV_M_RANGES",
        "use_cutedsl_bf16_gemm",
    ),
    "6e0e700fd1ef2d64",
)
_DISPATCH_RULES = (
    "srt/layers/quantization/unquant.py",
    (
        "_BF16_LOW_M_AUTOTUNE_MAX_M",
        "_BF16_SPLITK_TUNED_TACTICS",
        "_BF16_WARP_SPLITK_TUNED_TACTICS",
        "_active_warp_splitk_tactics",
        "use_bf16_splitk_gemm",
    ),
    "89399aa2f9cf5c57",
)


def _top_level_name(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
        return target.id if isinstance(target, ast.Name) else None
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    return None


def _sglang_rules(rules, env):
    """SGLang's own definitions of ``names``, run from its installed source (the
    modules import CuTe DSL and SGLang's runtime, so they are not imported)."""
    sglang = pytest.importorskip("sglang")
    rel, names, digest = rules
    path = Path(sglang.__file__).resolve().parent / rel
    if not path.exists():
        pytest.skip(f"SGLang has no {rel}")
    nodes = {_top_level_name(n): n for n in ast.parse(path.read_text()).body}
    missing = [name for name in names if name not in nodes]
    if missing:
        pytest.skip(f"SGLang's {rel} has no {missing}")
    got = hashlib.sha256(
        "".join(ast.unparse(nodes[name]) for name in names).encode()
    ).hexdigest()[:16]
    if got != digest:
        pytest.skip(
            f"SGLang's {rel} rules differ from those the production rows were derived "
            f"on ({got} != {digest})"
        )
    module = ast.Module(body=[nodes[name] for name in names], type_ignores=[])
    code = compile(
        module,
        str(path),
        "exec",
        flags=__future__.annotations.compiler_flag,
        dont_inherit=True,
    )
    namespace = dict(env)
    exec(code, namespace)
    return namespace


def test_oproj_serves_the_gb300_production_rows(fake, monkeypatch):
    """GB300 (SM103, 152 SMs), --bf16-gemm-backend auto (cutedsl), FlashInfer autotune
    on; o_proj [6144, 4096] at attention TP 4. SGLang runs TGV for 17-44 and 49-63 of
    these rows (cuBLAS at 48 and 64; the low-M autotuner up to 16), at tactic 21 up to
    32 rows and 23 above; both fit with the staging tile."""
    import bisect
    from typing import List, Optional, Tuple

    arch = SimpleNamespace(
        num_sms=152, is_sm=lambda major, minor: (major, minor) == (10, 3)
    )
    tgv = _sglang_rules(
        _TGV_RULES,
        {
            "bisect": bisect,
            "List": List,
            "Optional": Optional,
            "Tuple": Tuple,
            "current_arch": lambda: arch,
        },
    )
    dispatch = _sglang_rules(_DISPATCH_RULES, {})
    monkeypatch.setattr(fake.oproj, "_pick_tactic", tgv["_pick_tactic"])
    monkeypatch.setattr(fake.oproj, "_resolve_tactic", tgv["_resolve_tactic"])
    monkeypatch.setattr(fake.oproj, "_TGV_CUTE_EXT_CTA_K", tgv["_TGV_CUTE_EXT_CTA_K"])
    fake.unquant._BF16_LOW_M_AUTOTUNE_MAX_M = dispatch["_BF16_LOW_M_AUTOTUNE_MAX_M"]
    fake.unquant.use_bf16_splitk_gemm = dispatch["use_bf16_splitk_gemm"]
    fake.unquant._use_cutedsl_bf16_gemm = tgv["use_cutedsl_bf16_gemm"]
    served = {
        m: t
        for m in range(1, 129)
        if (t := fake.oproj.serves(m, 6144, 4096, 4)) is not None
    }
    assert served == {
        20: 21,
        24: 21,
        28: 21,
        32: 21,
        36: 23,
        40: 23,
        44: 23,
        52: 23,
        56: 23,
        60: 23,
    }
    assert tgv["_resolve_tactic"](21) == (64, 32, 11, True)
    assert tgv["_resolve_tactic"](23) == (64, 64, 9, True)
