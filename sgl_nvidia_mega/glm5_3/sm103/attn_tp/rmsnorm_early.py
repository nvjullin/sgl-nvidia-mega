# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Portions Copyright 2023-2024 SGLang Team (Apache-2.0)
# Adapted from SGLang (Apache-2.0, SGLang Team): python/sglang/kernels/ops/layernorm/norm.py
# (RMSNormSchedule, is_supported_rmsnorm_hidden_size, _schedule_rmsnorm, _jit_rmsnorm_module,
# RMSNormDispatch, fused_add_rmsnorm), python/sglang/srt/layers/layernorm.py (RMSNorm.forward_cuda).
"""SGLang's JIT fused residual add + RMSNorm, with the PDL trigger at the kernel's start.

``fused_add_rmsnorm_early(input, residual, weight, eps)`` is SGLang's
``sglang.kernels.ops.layernorm.norm.fused_add_rmsnorm`` (in place: ``residual =
T(input + residual)``, ``input = rmsnorm(residual) * weight``) on this package's copy
of its kernel (``rmsnorm_early.cuh``). The copy lets the next kernel launched with PDL
start when the norm starts rather than when it ends, so that kernel's prologue (the
qkv_a push GEMM loads its weights before its PDL wait) overlaps the norm and the
norm's predecessor. The kernel launched next with PDL must not read the norm's
outputs before its ``griddepcontrol.wait``; a kernel launched without PDL is
unaffected.

``reasons(norm)`` says why SGLang's ``norm(x, residual, None)`` (``RMSNorm.forward``)
would not run that JIT kernel for a norm module; use the early kernel only for a norm
with no reason, where it equals SGLang's path. The decision reads host facts alone
(module attributes and process-wide modes), alike on every rank.

Build: ``build(hidden_size, dtype, rows)`` compiles, on SGLang's ``load_jit`` and
cache, the kernel for every schedule the row counts ``rows`` select. A schedule is
what SGLang's ``precompile_rmsnorm`` / ``_schedule_rmsnorm`` pick for the same call
(copied below), so the launch has SGLang's template arguments. It raises during
CUDA-graph capture; a launch whose rows select an unbuilt schedule raises and never
compiles.

Numerics: bitwise identical to SGLang's ``fused_add_rmsnorm`` on the same inputs (both
outputs): the same kernel source except the trigger, the same template arguments, the
same compiler flags (SGLang's defaults, no extra flags).
"""

from __future__ import annotations

import functools
import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, List, NamedTuple, Optional, Tuple

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": (
        "is_arch_support_pdl",
        "is_hip_runtime",
        "is_musa_runtime",
        "load_jit",
        "make_cpp_args",
    ),
    "kernels/jit/utils/compile/loader.py": (
        "load_jit(cuda_files)",
        "load_jit(cuda_wrappers)",
    ),
    "kernels/arch/*.py": ("current_arch", "is_sm_at_least"),
    "kernels/fused_op.py": (
        "BaseFusedOp",
        "forward",
        "get_fused_op_backend",
        "is_torch_compile",
        "_forward_method",
        "_resolve_forward_method",
    ),
    "srt/batch_invariant_ops/__init__.py": ("is_batch_invariant_mode_enabled",),
    "srt/layers/layernorm.py": (
        "RMSNorm",
        "forward_cuda",
        "_fp8_static_input_scale",
        "_JIT_RMSNORM_DTYPES",
        "_quant_linear",
        "cast_x_before_out_mul",
        "hidden_size",
        "use_jit_rmsnorm",
        "variance_epsilon",
        "variance_size_override",
        "weight",
    ),
}
# SGLang's C++ headers rmsnorm_early.cuh includes and names it uses from them; the files
# are under python/sglang/kernels/jit/include (test_glm5_3_rmsnorm_early.py checks them)
SGLANG_HEADERS = {
    "sgl_kernel/tensor.h": (
        "TensorMatcher",
        "SymbolicSize",
        "SymbolicDevice",
        "is_type",
    ),
    "sgl_kernel/utils.h": ("CHECK_HOST", "div_ceil"),
    "sgl_kernel/math.cuh": ("rsqrt", "fma_f32_bf16"),
    # included as SGLang's rmsnorm.cuh includes it; no name used directly
    "sgl_kernel/runtime.cuh": (),
    "sgl_kernel/type.cuh": (
        "packed_t",
        "unpack",
        "cast",
        "fp32x2_t",
        "bf16_t",
        "fp32_t",
        "fp8_e4m3_t",
        "fp8x2_e4m3_t",
        "ReductionTrait",
        "ReductionOp",
    ),
    "sgl_kernel/utils.cuh": (
        "LaunchKernel",
        "enable_pdl",
        "PDLWaitPrimary",
        "PDLTriggerSecondary",
        "assume_global",
        "pointer",
        "kWarpThreads",
        "is_pow2",
        "SGL_DEVICE",
        "SGL_ARCH_BLACKWELL_OR_GREATER",
    ),
    "sgl_kernel/vec.cuh": ("AlignedVector", "kMaxVecBytes"),
    "sgl_kernel/warp.cuh": ("reduce_sum",),
}
# The SGLang code this module copies or reproduces, by the digest of its code
# (test/unit/test_contract.py pins them): the schedule pick, the module's template
# arguments, the launch, and the route reasons() follows (BaseFusedOp.forward to
# RMSNorm.forward_cuda). rmsnorm_early.cuh is SGLang's
# kernels/jit/csrc/elementwise/rmsnorm.cuh plus the early trigger
# (test_glm5_3_rmsnorm_early.py pins the difference).
SGLANG_MIRRORS = {
    "kernels/ops/layernorm/norm.py:is_supported_rmsnorm_hidden_size": "61a96081ce8f5132",
    "kernels/ops/layernorm/norm.py:_schedule_rmsnorm": "28240c79c2c7036b",
    "kernels/ops/layernorm/norm.py:_jit_rmsnorm_module": "3283cce2e8d9f3c5",
    "kernels/ops/layernorm/norm.py:RMSNormDispatch.__call__": "c1aec00fd94e9b35",
    "kernels/ops/layernorm/norm.py:precompile_rmsnorm": "8cdbf5880833b955",
    "kernels/ops/layernorm/norm.py:fused_add_rmsnorm": "d9d86268ae17e544",
    "srt/layers/layernorm.py:RMSNorm.forward_cuda": "dbd32e038eb061b3",
    "kernels/fused_op.py:BaseFusedOp.forward": "96ca2953bfe4c858",
}

if TYPE_CHECKING:
    from tvm_ffi.module import Module

CUH = Path(__file__).with_suffix(".cuh")
# The JIT module family of this package (SGLang's cache directory key), this module's
# name in it and its one export
FAMILY = "sgl_nvidia_mega_glm5_3"
NAME = "rmsnorm_early"
WRAPPER = "fused_add_rmsnorm_early"
# The dtypes of SGLang's JIT RMSNorm (layernorm.py's _JIT_RMSNORM_DTYPES)
DTYPES = (torch.bfloat16, torch.float16)


class RMSNormSchedule(NamedTuple):
    """One JIT instantiation of the rmsnorm template (see ``rmsnorm_early.cuh``)."""

    vec_bytes: int  # bytes per vector access: 32 on Blackwell, 16 before
    threads_per_row: int  # whole warps per row
    rows_per_cta: int  # rows handled by one CTA


_RMSNORM_MAX_HIDDEN_SIZE = 16384


def is_supported_rmsnorm_hidden_size(hidden_size: int) -> bool:
    # whole 32 B vectors; tuned for the sizes in the schedule table, generic elsewhere
    return hidden_size % 16 == 0 and 32 <= hidden_size <= _RMSNORM_MAX_HIDDEN_SIZE


def _div_ceil(a: int, b: int) -> int:
    return -(-a // b)


# SGLang's table (measured on B200)
_RMSNORM_SCHEDULE_OVERRIDES = {
    1536: ((96, 1), (96, 2)),
    3072: ((192, 1), (64, 1)),
}
_RMSNORM_MAX_THREADS = 256
_RMSNORM_MAX_THREADS_FUSED = 512


@functools.lru_cache(maxsize=None)
def _schedule_rmsnorm(
    dim: int,
    dtype_bytes: int,
    fused_add: bool,
) -> Tuple[RMSNormSchedule, RMSNormSchedule, int]:
    """(decode schedule, prefill schedule, token threshold)."""

    def _rmsnorm_vec_bytes() -> int:
        from sglang.kernels.arch import current_arch
        from sglang.kernels.jit.utils import is_hip_runtime, is_musa_runtime

        if is_hip_runtime() or is_musa_runtime():
            return 16
        return 32 if current_arch().is_sm_at_least(10) else 16

    def _threads_per_row(num_vecs: int, vecs_per_thread: int, max_threads: int) -> int:
        if num_vecs < 32:
            # a row shorter than a warp takes a power-of-two slice of it
            # only one vector per thread
            return 1 << (num_vecs - 1).bit_length()
        threads = _div_ceil(_div_ceil(num_vecs, vecs_per_thread), 32) * 32
        return min(max_threads, threads)

    vec_bytes = _rmsnorm_vec_bytes()
    num_vecs = _div_ceil(dim * dtype_bytes, vec_bytes)
    threads = _threads_per_row(num_vecs, 2, _RMSNORM_MAX_THREADS)
    if num_vecs < 32:
        # several short rows share a warp; the CTA is always 4 warps, one vector per thread
        decode = prefill = (threads, 128 // threads)
    else:
        default_config = (threads, 1), (threads, max(1, min(8, 256 // threads)))
        decode, prefill = _RMSNORM_SCHEDULE_OVERRIDES.get(dim, default_config)
        if fused_add:
            # two streams per thread: one vector each at decode, at most two at prefill
            decode = (_threads_per_row(num_vecs, 1, _RMSNORM_MAX_THREADS_FUSED), 1)
            threads = _threads_per_row(num_vecs, 2, _RMSNORM_MAX_THREADS_FUSED)
            if threads > prefill[0]:
                prefill = (threads, max(1, min(8, 256 // threads)))
    # small rows switch to the packed form earlier: at D <= 1536 the one-row CTA loses from N = 256
    threshold = 128 if dim <= 1536 else 512
    return (
        RMSNormSchedule(vec_bytes, *decode),
        RMSNormSchedule(vec_bytes, *prefill),
        threshold,
    )


def schedule(hidden_size: int, dtype: torch.dtype, rows: int) -> RMSNormSchedule:
    """The schedule SGLang's ``fused_add_rmsnorm`` launches for ``rows`` rows of
    ``hidden_size`` (``precompile_rmsnorm``'s FUSED_ADD dispatch)."""
    decode, prefill, threshold = _schedule_rmsnorm(hidden_size, dtype.itemsize, True)
    # RMSNormDispatch.__call__
    return decode if rows <= threshold else prefill


# (hidden size, dtype, schedule) -> the compiled module
_MODULES: Dict[Tuple[int, torch.dtype, RMSNormSchedule], Module] = {}


def built(hidden_size: int, dtype: torch.dtype, rows: int) -> bool:
    """Whether a launch of ``rows`` rows has its schedule compiled."""
    return (hidden_size, dtype, schedule(hidden_size, dtype, rows)) in _MODULES


def build(hidden_size: int, dtype: torch.dtype, rows: Iterable[int]) -> str:
    """Compile (or load from SGLang's JIT cache) the kernel of every schedule the row
    counts ``rows`` select for ``hidden_size`` columns of ``dtype``; callable again to
    add row counts. Runs in the megakernel build; raises during CUDA-graph capture."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "the early-trigger RMSNorm compiles at the megakernel build, not during "
            "CUDA-graph capture"
        )
    if dtype not in DTYPES:
        raise ValueError(f"the early-trigger RMSNorm serves bf16 / fp16, not {dtype}")
    if not is_supported_rmsnorm_hidden_size(hidden_size):
        raise ValueError(
            f"SGLang's JIT RMSNorm does not serve hidden size {hidden_size}"
        )
    rows = sorted({int(r) for r in rows})
    if any(r < 1 for r in rows):
        raise ValueError(f"row counts must be positive, got {rows}")
    from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args

    picks = dict.fromkeys(schedule(hidden_size, dtype, r) for r in rows)
    for pick in picks:
        key = (hidden_size, dtype, pick)
        if key in _MODULES:
            continue
        # _jit_rmsnorm_module(hidden_size, dtype, RMSNormMode.FUSED_ADD, False, pick)
        args = make_cpp_args(
            dtype,
            hidden_size,
            "FUSED_ADD",
            False,
            is_arch_support_pdl(),
            pick.vec_bytes,
            pick.threads_per_row,
            pick.rows_per_cta,
        )
        _MODULES[key] = load_jit(
            FAMILY,
            NAME,
            *args,
            cuda_files=[str(CUH)],
            cuda_wrappers=[(WRAPPER, f"RMSNormKernel<{args}>::run")],
        )
    return (
        f"early-trigger fused add + RMSNorm (hidden {hidden_size}, {dtype}): rows "
        f"{rows} on schedules {[tuple(p) for p in picks]}"
    )


def fused_add_rmsnorm_early(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    """In place: residual = T(input + residual); input = rmsnorm(residual) * weight
    (SGLang's ``fused_add_rmsnorm``), letting the next PDL kernel launch at this one's
    start. ``input`` and ``residual``: [rows, hidden] with unit column stride;
    ``weight``: [hidden]; all of one dtype (the kernel checks). An empty input launches
    nothing; rows whose schedule ``build`` did not compile raise."""
    if input.numel() == 0:
        return
    hidden_size, rows = input.size(-1), input.size(0)
    module = _MODULES.get(
        (hidden_size, input.dtype, schedule(hidden_size, input.dtype, rows))
    )
    if module is None:
        raise RuntimeError(
            f"the early-trigger RMSNorm was not built for {rows} rows of hidden size "
            f"{hidden_size} ({input.dtype}); build() runs at the megakernel build"
        )
    getattr(module, WRAPPER)(input, weight, None, residual, None, eps)


def reasons(norm, dtype: Optional[torch.dtype] = None) -> List[str]:
    """Why SGLang's ``norm(x, residual, None)`` (``RMSNorm.forward``, for a non-empty
    2-D ``x`` of ``dtype``, default the norm's weight dtype, and a residual of the
    same dtype and shape) would not run SGLang's JIT ``fused_add_rmsnorm`` in its
    plain form (not the HF ``cast_x_before_out_mul`` form); [] when it would, and
    then ``fused_add_rmsnorm_early(x, residual, norm.weight.data,
    norm.variance_epsilon)`` computes the same.

    It follows ``BaseFusedOp.forward`` to ``RMSNorm.forward_cuda``. It reads the
    process-wide modes (a forced fused-op backend, batch-invariant mode, the
    module's torch.compile mode) as they stand when called: call it at the build.
    ``forward_cuda`` does not consult ``fp32_residual``; the kernel takes a residual
    of ``x``'s dtype only, in SGLang and here alike."""
    from sglang.kernels.fused_op import BaseFusedOp, get_fused_op_backend
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.layernorm import RMSNorm, _fp8_static_input_scale

    layernorm = importlib.import_module("sglang.srt.layers.layernorm")

    if not isinstance(norm, RMSNorm):
        return [f"{type(norm).__name__} is not SGLang's RMSNorm"]
    why = []
    # BaseFusedOp.forward through nn.Module.__call__
    if type(norm).forward is not BaseFusedOp.forward:
        why.append(f"{type(norm).__name__} overrides BaseFusedOp.forward")
    if norm._forward_pre_hooks or norm._forward_hooks:
        why.append("the norm module has forward hooks")
    forced = get_fused_op_backend()
    if forced is not None:
        why.append(f"the fused-op backend {forced.value!r} is forced")
    if norm.is_torch_compile:
        why.append("the norm module is in torch.compile mode")
    else:
        method = norm._forward_method or norm._resolve_forward_method()
        if getattr(method, "__func__", None) is not RMSNorm.forward_cuda:
            name = getattr(method, "__qualname__", repr(method))
            why.append(
                f"the norm module dispatches to {name}, not RMSNorm.forward_cuda"
            )
    # RMSNorm.forward_cuda with a residual and no post-residual addition
    if norm.variance_size_override is not None:
        why.append(
            f"the variance runs over {norm.variance_size_override} of "
            f"{norm.hidden_size} columns (forward_native)"
        )
    if is_batch_invariant_mode_enabled():
        why.append("batch-invariant mode")
    quant_linear = norm._quant_linear
    if (
        quant_linear is not None
        and not norm.cast_x_before_out_mul
        and _fp8_static_input_scale(quant_linear) is not None
    ):
        why.append("the norm fuses its consumer's static FP8 input quantization")
    if norm.cast_x_before_out_mul:
        why.append(
            "cast_x_before_out_mul (the HF form; the early-trigger build is the plain form)"
        )
    elif not norm.use_jit_rmsnorm:
        why.append(
            f"SGLang's JIT RMSNorm does not serve hidden size {norm.hidden_size} on "
            "this GPU (forward_cuda runs sgl_kernel's fused_add_rmsnorm)"
        )
    weight_dtype = norm.weight.dtype
    # layernorm.py defines the JIT dtypes on CUDA only
    jit_dtypes = getattr(layernorm, "_JIT_RMSNORM_DTYPES", None)
    if jit_dtypes is None:
        why.append("SGLang did not load its JIT RMSNorm (not CUDA)")
    elif weight_dtype not in jit_dtypes:
        why.append(f"the norm's weight is {weight_dtype}, not one of {jit_dtypes}")
    if dtype is not None and dtype != weight_dtype:
        why.append(f"the input is {dtype}, the norm's weight {weight_dtype}")
    return why
