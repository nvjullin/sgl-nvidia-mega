# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The early-trigger fused add + RMSNorm (glm5_3/sm103/attn_tp/rmsnorm_early.py), on CPU.

SGLang's JIT loader, device arch and the norm modules ``reasons`` reads are faked:
nothing compiles or touches a GPU.

- ``rmsnorm_early.cuh`` is the installed SGLang's ``rmsnorm.cuh`` plus the early PDL
  trigger and a namespace of its own (the difference is pinned), keeps the source's
  attribution, and includes exactly the SGLang headers ``SGLANG_HEADERS`` lists, which
  define the names listed;
- the schedule picked for a call, and the template arguments built for it, are SGLang's
  (``precompile_rmsnorm`` / ``_jit_rmsnorm_module`` of the installed SGLang source, run
  against the same fakes) for rows 1..1024 at hidden 6144 / 7168 / 2048 (bf16), and
  equal a recorded table on SM100;
- ``build`` compiles each selected schedule once, refuses capture and bad shapes; a
  launch passes SGLang's arguments, and an unbuilt schedule raises;
- ``reasons`` names each way SGLang's ``RMSNorm.forward`` leaves the JIT fused path.
"""

import __future__

import ast
import difflib
import enum
import functools
import hashlib
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import NamedTuple, Tuple

import pytest
import sglang
import torch

from sgl_nvidia_mega.glm5_3.sm103.attn_tp import rmsnorm_early as mod

CUH = mod.CUH
SGLANG = Path(sglang.__file__).resolve().parent
STOCK_CUH = SGLANG / "kernels/jit/csrc/elementwise/rmsnorm.cuh"
NORM_PY = SGLANG / "kernels/ops/layernorm/norm.py"
INCLUDE = SGLANG / "kernels/jit/include"
# sha256[:16] of the -/+ lines (no hunk headers) of the unified diff from SGLang's
# rmsnorm.cuh to rmsnorm_early.cuh's body: the early trigger and the namespace alone.
# When it changes, read SGLang's change to rmsnorm.cuh, port it to the copy, then pin
# the new digest.
EARLY_DIFF = "d72f433b3be0928e"
DIMS = (6144, 7168, 2048)
ROWS = range(1, 1025)
# (vec bytes, threads per row, rows per CTA) of decode and prefill, and the threshold,
# for the fused add on SM100 (32-B vectors), bf16
SM100_TABLE = {
    6144: ((32, 384, 1), (32, 192, 1), 512),
    7168: ((32, 448, 1), (32, 224, 1), 512),
    2048: ((32, 128, 1), (32, 64, 4), 512),
}


# the kernel source -------------------------------------------------------------------


def _early_diff() -> list:
    stock = STOCK_CUH.read_text().splitlines()
    mk = CUH.read_text().splitlines()
    body = mk[next(i for i, line in enumerate(mk) if line.startswith("#include")) :]
    return [
        line
        for line in difflib.unified_diff(stock, body, lineterm="", n=0)
        if not line.startswith(("@@", "---", "+++"))
    ]


@pytest.mark.skipif(not STOCK_CUH.is_file(), reason=f"no {STOCK_CUH}")
def test_the_kernel_is_sglangs_plus_the_early_trigger():
    lines = _early_diff()
    # the end-of-kernel trigger (and its blank line) is the only removal
    removed = [line for line in lines if line.startswith("-")]
    assert removed == ["-", "-  PDLTriggerSecondary<kUsePDL>();"], removed
    added = [line[1:].strip() for line in lines if line.startswith("+")]
    assert "PDLTriggerSecondary<kUsePDL>();" in added
    assert "inline namespace glm53_rmsnorm_early {" in added
    got = hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]
    assert got == EARLY_DIFF, (
        "SGLang's rmsnorm.cuh no longer differs from rmsnorm_early.cuh by the early "
        f"trigger alone: port SGLang's change to the copy, then pin {got!r} as EARLY_DIFF"
    )


def test_the_trigger_precedes_the_weight_loads_and_the_wait():
    text = CUH.read_text()
    kernel = text[text.index("void rmsnorm_kernel(") :]
    kernel = kernel[: kernel.index("\n}\n")]
    trigger = kernel.index("PDLTriggerSecondary<kUsePDL>();")
    assert kernel.count("PDLTriggerSecondary") == 1
    assert trigger < kernel.index("weight[i].load(") < kernel.index("PDLWaitPrimary")


def test_the_kernel_keeps_its_attribution():
    head = CUH.read_text().splitlines()[:5]
    assert head[0] == "// SPDX-License-Identifier: Apache-2.0"
    assert "NVIDIA CORPORATION" in head[1]
    assert head[2] == "// Portions Copyright 2023-2024 SGLang Team (Apache-2.0)"
    assert "elementwise/rmsnorm.cuh" in head[3]


def test_the_declared_sglang_headers_define_the_names():
    included = set(re.findall(r"#include <(sgl_kernel/[^>]+)>", CUH.read_text()))
    assert included == set(mod.SGLANG_HEADERS)
    if not INCLUDE.is_dir():
        pytest.skip(f"no {INCLUDE}")
    for header, names in mod.SGLANG_HEADERS.items():
        text = (INCLUDE / header).read_text()
        for name in names:
            assert re.search(rf"\b{name}\b", text), f"{header} lacks {name}"


# fakes ---------------------------------------------------------------------------------


class _CppArgs(list):
    def __str__(self):
        return ", ".join(self)


_CPP_DTYPES = {torch.bfloat16: "bf16_t", torch.float16: "fp16_t"}


def _make_cpp_args(*args):
    def convert(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, torch.dtype):
            return _CPP_DTYPES[v]
        return str(v)

    return _CppArgs(convert(v) for v in args)


class _Module:
    """A loaded JIT module: records its load and its launches."""

    def __init__(self, args, kwargs, launches):
        self.args, self.kwargs, self.launches = args, kwargs, launches

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a: self.launches.append((self, name, a))


def _arch(major: int):
    return SimpleNamespace(
        is_sm_at_least=lambda ma, mi=0: (major, 0) >= (ma, mi), supports_pdl=True
    )


@pytest.fixture
def jit(monkeypatch):
    """rmsnorm_early against a fake JIT loader on an SM100 (``state.major``) GPU."""
    state = SimpleNamespace(loads=[], launches=[], major=10, hip=False)

    def load_jit(*args, **kwargs):
        module = _Module(args, kwargs, state.launches)
        state.loads.append(module)
        return module

    utils = ModuleType("sglang.kernels.jit.utils")
    utils.load_jit = load_jit
    utils.make_cpp_args = _make_cpp_args
    utils.is_arch_support_pdl = lambda: True
    utils.is_hip_runtime = lambda: state.hip
    utils.is_musa_runtime = lambda: False
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    arch = ModuleType("sglang.kernels.arch")
    arch.current_arch = lambda: _arch(state.major)
    monkeypatch.setitem(sys.modules, arch.__name__, arch)
    monkeypatch.setattr(mod, "_MODULES", {})
    mod._schedule_rmsnorm.cache_clear()
    state.utils = utils
    yield state
    mod._schedule_rmsnorm.cache_clear()


def _sglang_norm(state):
    """SGLang's schedule, dispatch and module definitions from the installed norm.py,
    run against the fixture's fakes."""
    tree = ast.parse(NORM_PY.read_text())
    wanted = {
        "RMSNormSchedule",
        "RMSNormMode",
        "_RMSNORM_MAX_HIDDEN_SIZE",
        "is_supported_rmsnorm_hidden_size",
        "_div_ceil",
        "_RMSNORM_SCHEDULE_OVERRIDES",
        "_RMSNORM_MAX_THREADS",
        "_RMSNORM_MAX_THREADS_FUSED",
        "_schedule_rmsnorm",
        "_jit_rmsnorm_module",
        "RMSNormDispatch",
        "precompile_rmsnorm",
    }

    def keep(node):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            return node.name in wanted
        if isinstance(node, ast.Assign):
            return any(isinstance(t, ast.Name) and t.id in wanted for t in node.targets)
        return False

    body = [node for node in tree.body if keep(node)]
    code = compile(
        ast.Module(body=body, type_ignores=[]),
        str(NORM_PY),
        "exec",
        flags=__future__.annotations.compiler_flag,
        dont_inherit=True,
    )
    ns = {
        "__name__": "sglang_norm_copy",
        "enum": enum,
        "functools": functools,
        "NamedTuple": NamedTuple,
        "Tuple": Tuple,
        "torch": torch,
        "cache_once": functools.lru_cache(maxsize=None),
        "current_arch": lambda: _arch(state.major),
        "is_hip_runtime": lambda: state.hip,
        "is_musa_runtime": lambda: False,
        "is_arch_support_pdl": lambda: True,
        "make_cpp_args": _make_cpp_args,
        "load_jit": lambda *a, **k: _Module(a, k, []),
        "parallel_compile": lambda fns: [f() for f in fns],
    }
    exec(code, ns)
    assert wanted <= ns.keys(), wanted - ns.keys()
    return SimpleNamespace(**ns)


# schedules -----------------------------------------------------------------------------


@pytest.mark.skipif(not NORM_PY.is_file(), reason=f"no {NORM_PY}")
@pytest.mark.parametrize("major", [10, 9])
@pytest.mark.parametrize("dim", DIMS)
def test_the_schedule_and_template_args_are_sglangs(jit, major, dim):
    jit.major = major
    sg = _sglang_norm(jit)
    dispatch = sg.precompile_rmsnorm(
        dim, torch.bfloat16, sg.RMSNormMode.FUSED_ADD, False
    )
    mod.build(dim, torch.bfloat16, ROWS)
    for rows in ROWS:
        stock = dispatch(rows)
        mk = mod._MODULES[
            (dim, torch.bfloat16, mod.schedule(dim, torch.bfloat16, rows))
        ]
        # load_jit("rmsnorm", *args) vs load_jit(FAMILY, NAME, *args)
        assert stock.args[0] == "rmsnorm" and mk.args[:2] == (mod.FAMILY, mod.NAME)
        assert list(mk.args[2:]) == list(stock.args[1:]), rows
        ((_, stock_kernel),) = stock.kwargs["cuda_wrappers"]
        ((export, mk_kernel),) = mk.kwargs["cuda_wrappers"]
        assert mk_kernel == stock_kernel and export == mod.WRAPPER
        assert mod.built(dim, torch.bfloat16, rows)
    # no extra compiler flags: SGLang's defaults, as its own module
    for module in jit.loads:
        assert module.kwargs["cuda_files"] == [str(CUH)]
        assert "extra_cuda_cflags" not in module.kwargs


@pytest.mark.parametrize("dim", DIMS)
def test_the_sm100_schedules_match_the_recorded_table(jit, dim):
    decode, prefill, threshold = SM100_TABLE[dim]
    assert mod._schedule_rmsnorm(dim, 2, True) == (
        mod.RMSNormSchedule(*decode),
        mod.RMSNormSchedule(*prefill),
        threshold,
    )
    for rows in ROWS:
        want = decode if rows <= threshold else prefill
        assert tuple(mod.schedule(dim, torch.bfloat16, rows)) == want


# build and launch ------------------------------------------------------------------------


def test_build_compiles_each_selected_schedule_once(jit):
    summary = mod.build(6144, torch.bfloat16, range(1, 65))
    assert len(jit.loads) == 1 and "6144" in summary
    (module,) = jit.loads
    assert module.args == (
        mod.FAMILY,
        mod.NAME,
        "bf16_t",
        "6144",
        "FUSED_ADD",
        "false",
        "true",
        "32",
        "384",
        "1",
    )
    assert module.kwargs["cuda_wrappers"] == [
        (
            "fused_add_rmsnorm_early",
            "RMSNormKernel<bf16_t, 6144, FUSED_ADD, false, true, 32, 384, 1>::run",
        )
    ]
    mod.build(6144, torch.bfloat16, [1, 512])
    assert len(jit.loads) == 1
    assert not mod.built(6144, torch.bfloat16, 513)
    mod.build(6144, torch.bfloat16, [513])
    assert len(jit.loads) == 2 and mod.built(6144, torch.bfloat16, 1024)


def test_build_refuses_capture(jit, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="capture"):
        mod.build(6144, torch.bfloat16, [8])
    assert not jit.loads


@pytest.mark.parametrize(
    "dim, dtype, rows, match",
    [
        (6144, torch.float32, [1], "bf16 / fp16"),
        (6100, torch.bfloat16, [1], "hidden size"),
        (16400, torch.bfloat16, [1], "hidden size"),
        (6144, torch.bfloat16, [0, 4], "positive"),
    ],
)
def test_build_refuses_what_sglangs_jit_norm_does_not_serve(
    jit, dim, dtype, rows, match
):
    with pytest.raises(ValueError, match=match):
        mod.build(dim, dtype, rows)
    assert not jit.loads


def test_a_launch_passes_sglangs_arguments(jit):
    x, res = (
        torch.zeros(8, 6144, dtype=torch.bfloat16),
        torch.zeros(8, 6144, dtype=torch.bfloat16),
    )
    w = torch.ones(6144, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="not built"):
        mod.fused_add_rmsnorm_early(x, res, w, 1e-5)
    mod.build(6144, torch.bfloat16, [8])
    mod.fused_add_rmsnorm_early(x, res, w, 1e-5)
    ((module, name, args),) = jit.launches
    assert module is jit.loads[0] and name == mod.WRAPPER
    # SGLang's fused_add_rmsnorm: rmsnorm(input, weight, None, residual, None, eps)
    assert args[0] is x and args[1] is w and args[3] is res
    assert args[2] is None and args[4] is None and args[5] == 1e-5
    # an empty batch launches nothing
    mod.fused_add_rmsnorm_early(x[:0], res[:0], w, 1e-5)
    assert len(jit.launches) == 1
    # 600 rows select the prefill schedule, which was not built
    big = torch.zeros(600, 6144, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="not built"):
        mod.fused_add_rmsnorm_early(big, big.clone(), w, 1e-5)
    # another dtype is another module
    with pytest.raises(RuntimeError, match="not built"):
        mod.fused_add_rmsnorm_early(x.half(), res.half(), w.half(), 1e-5)


# reasons -------------------------------------------------------------------------------


class _Backend(enum.Enum):
    TORCH = "torch"


@pytest.fixture
def norms(monkeypatch):
    """Fake SGLang modules for ``reasons``: an RMSNorm on CUDA with the JIT family on."""
    state = SimpleNamespace(forced=None, invariant=False, scale=None)

    fused_op = ModuleType("sglang.kernels.fused_op")

    class BaseFusedOp(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._forward_method = None
            self.is_torch_compile = False

        def forward(self, *args, **kwargs):
            method = self._forward_method or self._resolve_forward_method()
            return method(*args, **kwargs)

        def _resolve_forward_method(self):
            return self.forward_cuda

    fused_op.BaseFusedOp = BaseFusedOp
    fused_op.get_fused_op_backend = lambda: state.forced

    layernorm = ModuleType("sglang.srt.layers.layernorm")

    class RMSNorm(BaseFusedOp):
        _quant_linear = None

        def __init__(
            self,
            hidden_size,
            *,
            var_hidden_size=None,
            cast_x_before_out_mul=False,
            weight_dtype=torch.bfloat16,
            use_jit=True,
            force_native=False,
        ):
            super().__init__()
            self.cast_x_before_out_mul = cast_x_before_out_mul
            self.weight = torch.nn.Parameter(
                torch.ones(hidden_size, dtype=weight_dtype)
            )
            self.variance_epsilon = 1e-5
            self.hidden_size = hidden_size
            self.variance_size_override = (
                None if var_hidden_size == hidden_size else var_hidden_size
            )
            self.use_jit_rmsnorm = use_jit
            if force_native:
                self._forward_method = self.forward_native

        def fuse_input_quant(self, linear):
            self.__dict__["_quant_linear"] = linear

        def forward_cuda(self, x, residual=None, post_residual_addition=None):
            raise AssertionError("not run")

        def forward_native(self, x, residual=None, post_residual_addition=None):
            raise AssertionError("not run")

    layernorm.RMSNorm = RMSNorm
    layernorm._fp8_static_input_scale = lambda linear: state.scale
    layernorm._JIT_RMSNORM_DTYPES = (torch.bfloat16, torch.float16)

    invariant = ModuleType("sglang.srt.batch_invariant_ops")
    invariant.is_batch_invariant_mode_enabled = lambda: state.invariant

    for module in (fused_op, layernorm, invariant):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    state.RMSNorm = RMSNorm
    return state


def test_a_plain_cuda_norm_takes_the_jit_path(norms):
    assert mod.reasons(norms.RMSNorm(6144)) == []
    assert mod.reasons(norms.RMSNorm(6144), torch.bfloat16) == []
    assert mod.reasons(norms.RMSNorm(6144, weight_dtype=torch.float16)) == []


def _one(norm, dtype=None):
    why = mod.reasons(norm, dtype)
    assert len(why) == 1, why
    return why[0]


def test_each_way_off_the_jit_fused_path_is_a_reason(norms, monkeypatch):
    RMSNorm = norms.RMSNorm
    assert "not SGLang's RMSNorm" in _one(torch.nn.LayerNorm(8))

    class Override(RMSNorm):
        def forward_cuda(self, x, residual=None, post_residual_addition=None):
            pass

    assert "dispatches to" in _one(Override(6144))
    assert "dispatches to" in _one(RMSNorm(6144, force_native=True))
    norm = RMSNorm(6144)
    norm.is_torch_compile = True
    assert "torch.compile" in _one(norm)
    norm = RMSNorm(6144)
    norm.register_forward_hook(lambda *a: None)
    assert "hooks" in _one(norm)
    assert "variance" in _one(RMSNorm(6144, var_hidden_size=128))
    assert "HF form" in _one(RMSNorm(6144, cast_x_before_out_mul=True))
    assert "hidden size" in _one(RMSNorm(6144, use_jit=False))
    assert "float32" in _one(RMSNorm(6144, weight_dtype=torch.float32))
    assert "input is torch.float16" in _one(RMSNorm(6144), torch.float16)

    norm = RMSNorm(6144)
    norm.fuse_input_quant(torch.nn.Linear(4, 4))
    assert mod.reasons(norm) == []  # not a static per-tensor FP8 linear
    norms.scale = torch.ones(1)
    assert "FP8" in _one(norm)
    norms.scale = None

    norms.forced = _Backend.TORCH
    assert "'torch' is forced" in _one(RMSNorm(6144))
    norms.forced = None
    norms.invariant = True
    assert "batch-invariant" in _one(RMSNorm(6144))


def test_the_real_rmsnorm_attributes_are_read():
    """Against the installed SGLang's RMSNorm when it imports on this host (it needs
    SGLang's dependencies), with the CUDA JIT family forced on."""
    try:
        from sglang.srt.layers import layernorm
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"sglang.srt.layers.layernorm does not import here: {e!r}")
    norm = layernorm.RMSNorm(6144, eps=1e-5, weight_dtype=torch.bfloat16)
    norm.use_jit_rmsnorm = True
    norm._forward_method = norm.forward_cuda
    jit_dtypes = getattr(layernorm, "_JIT_RMSNORM_DTYPES", None)
    try:
        layernorm._JIT_RMSNORM_DTYPES = (torch.bfloat16, torch.float16)
        assert mod.reasons(norm) == []
        native = layernorm.RMSNorm(6144, weight_dtype=torch.bfloat16, force_native=True)
        native.use_jit_rmsnorm = True
        assert any("dispatches to" in w for w in mod.reasons(native))
        hf = layernorm.RMSNorm(
            6144, weight_dtype=torch.bfloat16, cast_x_before_out_mul=True
        )
        hf.use_jit_rmsnorm = True
        hf._forward_method = hf.forward_cuda
        assert any("HF form" in w for w in mod.reasons(hf))
    finally:
        if jit_dtypes is None:
            del layernorm._JIT_RMSNORM_DTYPES
        else:
            layernorm._JIT_RMSNORM_DTYPES = jit_dtypes
