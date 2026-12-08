# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""uk_qpack for the DP-attention attention step: the W_UK absorb, the q / k RoPE + FP8
quantization and the layer's MLA KV-cache row write in one launch.

``UkQpack(...)`` takes what the stock steps ``q_absorb`` + ``rope_cache``
(``glm5_3/attention/step.py``) take, the pre-absorb ``q_nope``, ``q_pe``, ``k_nope``, ``k_pe``,
the positions, the RoPE cos / sin cache and W_UK, plus the layer's KV rows and write slots
(``write_target``), and returns the FP8 query for the TRT-LLM sparse MLA kernel; the KV rows
are written in the kernel, so the stock ``set_mla_kv_buffer`` call does not run.

Kernel per row count, fixed at build (``pick``): the tcgen05 kernel
(``sm103/attention/uk_qpack_tcgen05.py``) at 17-128 rows, at most 16 heads per rank and at
most 8 rows a head on an SM100-family GPU, the Triton kernel (``sm103/attention/uk_qpack.py``)
otherwise. Declared
numerics: the tcgen05 kernel is bitwise identical to the three-kernel stock path (the bf16
``torch.bmm`` absorb, ``mla_quantize_and_rope_for_fp8`` at scale 1 and ``set_mla_kv_buffer``'s
row scatter, which skips the padding slot 0); the Triton kernel is not declared so (its RoPE
contraction and dot instruction are the compiler's): on GB300 it matched at 16 heads and
differed in rare FP8 query bytes at 32 heads. Both write the stock path's KV rows.

Where it serves (``decline_reasons``, host facts every rank of the attention-TP group shares):
decode and target-verify forwards on a DSA backend whose KV rows are raw FP8 ``[512 nope | 64
rope]`` (576 bytes, no tile scales), without decode context parallelism, with write slots marked
physical and per-layer key buffers of ``[slots, (1,) 576]`` FP8 rows. There the rows and slots
are exactly where ``set_mla_kv_buffer`` writes: the layer's key buffer at the forward's
``out_cache_loc``.

``build`` compiles and launches every kernel at every row count it is given (before the KV
cache is sized); a call at another row count, or with layouts the build did not warm, raises
instead of compiling.
"""

from __future__ import annotations

import functools
import logging
from typing import Iterable, Optional, Sequence

import torch

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/kernel_plugins/nvidia/binding.py": (
        "dsa",
        "dcp_size",
        "kv_store_layout",
        "raw_fp8",
        "row_bytes",
        "nope_width",
        "rope_width",
        "rope_offset",
        "kv_pool",
        "get_key_buffer",
        "write",
        "out_cache_loc",
        "physical",
    ),
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "is_decode",
        "is_target_verify",
    ),
    "srt/runtime_context.py": ("get_parallel", "tp_rank"),
}

# The SGLang code whose result the fused write reproduces, by the digest of its code
# (test/unit/test_contract.py pins them): the stock path's quantize and the pool's write door
# on a raw FP8 MLA pool (the DSA pool inherits them): FP8 rows scattered unchanged into the
# layer's key buffer at the write slots, skipping slot 0
SGLANG_MIRRORS = {
    "kernels/ops/attention/utils.py:mla_quantize_and_rope_for_fp8": "36dd6bb276c813a1",
    "srt/mem_cache/memory_pool.py:MLATokenToKVPool.set_mla_kv_buffer": (
        "c50401ac30a6c000"
    ),
    "srt/mem_cache/memory_pool.py:MLATokenToKVPool._write_mla_kv_buffer": (
        "1d5069ee785d933d"
    ),
    "srt/mem_cache/memory_pool.py:MLATokenToKVPool._scatter_mla_rows": (
        "16005a6806c1c47d"
    ),
    "srt/mem_cache/memory_pool.py:MLATokenToKVPool.get_key_buffer": "0458e4951731087f",
}

# The KV row both kernels write: kv_lora_rank FP8 nope values, then qk_rope_head_dim FP8 rope
# values, no scales (DsaView.kv_store_layout with raw_fp8)
NOPE_DIM = 512
ROPE_DIM = 64
ROW_BYTES = NOPE_DIM + ROPE_DIM
# The CUDA-graph padding slot: never written (set_mla_kv_buffer's reserved_skip_index)
SKIP_LOC = 0

# Where the tcgen05 kernel serves, measured on GB300 at K 192, N 512: the Triton kernel is
# faster at <= 16 rows (2.71 vs 3.33 us at 14); from 17 to 128 rows one 128-row tile covers
# every row. At more than 16 heads per rank its grid (one CTA per 64-column N tile and head)
# overflows one wave of 148 SMs: 32 heads measured twice the Triton kernel's time in a server.
TCGEN05_MIN_ROWS = 17
TCGEN05_MAX_ROWS = 128
TCGEN05_MAX_HEADS = 16
# The tcgen05 kernel's q RoPE runs on two warps of each CTA, each warp serving at most half
# the heads of one row, so it writes every head only with at least two warps a row: at most
# (N / 64) * heads rows (uk_qpack_tcgen05.qpe_covers)
TCGEN05_ROWS_PER_HEAD = NOPE_DIM // 64

TRITON = "triton"
TCGEN05 = "tcgen05"


def pick(
    rows: int, *, heads: int, k_dim: int, n_dim: int, rope_dim: int, sm100: bool
) -> str:
    """The kernel that serves ``rows`` rows of ``heads`` heads: ``TCGEN05`` or ``TRITON``."""
    if (
        sm100
        and k_dim % 64 == 0
        and n_dim == NOPE_DIM
        and rope_dim == ROPE_DIM
        and TCGEN05_MIN_ROWS <= rows <= TCGEN05_MAX_ROWS
        and heads <= TCGEN05_MAX_HEADS
        and rows <= TCGEN05_ROWS_PER_HEAD * heads
    ):
        return TCGEN05
    return TRITON


# Attention heads per rank up to which the slot ships: measured faster than SGLang's
# three kernels at 16 heads (attention TP 4); the Triton kernel measured slower than
# them at 64, and at 32 above 60 rows. Above it the slot runs only when SLOTS_ENV lists it.
SHIPPED_MAX_HEADS = 16


def heads_reason(heads: int, listed: bool) -> Optional[str]:
    """Why uk_qpack does not run at ``heads`` attention heads per rank, or None: it
    ships up to ``SHIPPED_MAX_HEADS``; above, it runs only when ``listed`` (the slot is
    named in SGLANG_NVIDIA_MEGAKERNEL_SLOTS)."""
    if heads <= SHIPPED_MAX_HEADS or listed:
        return None
    return (
        f"{heads} attention heads per rank (it ships at <= {SHIPPED_MAX_HEADS}; list "
        "dp.attn_tp_uk_qpack in SGLANG_NVIDIA_MEGAKERNEL_SLOTS to run it)"
    )


def _triton_k(k_dim: int) -> bool:
    """Whether the Triton kernel's two-dot K split serves K: a power of two, or a sum of two
    powers of two, each at least 16."""
    k1 = k_dim - (1 << (k_dim.bit_length() - 1))
    return k_dim >= 16 and (k1 == 0 or (k1 >= 16 and k1 & (k1 - 1) == 0))


def setup_reasons(
    *, w_kc: torch.Tensor, cos_sin_cache: torch.Tensor, is_neox: bool
) -> list[str]:
    """Why W_UK and the RoPE cannot take uk_qpack (empty when they can)."""
    reasons = []
    if not w_kc.is_cuda:
        reasons.append("W_UK is not on a CUDA device")
    if w_kc.dtype != torch.bfloat16 or w_kc.dim() != 3:
        reasons.append(
            f"W_UK is a {w_kc.dim()}-d {w_kc.dtype} tensor, not [heads, K, N] bf16"
        )
    else:
        _, k_dim, n_dim = w_kc.shape
        if n_dim != NOPE_DIM:
            reasons.append(f"kv_lora_rank is {n_dim}, not {NOPE_DIM}")
        if k_dim == n_dim:
            reasons.append("qk_nope_head_dim equals kv_lora_rank (no W_UK absorb)")
        if not _triton_k(k_dim):
            reasons.append(
                f"qk_nope_head_dim {k_dim} is not a power of two or a sum of two (each >= 16)"
            )
    if (
        cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.dim() != 2
        or cos_sin_cache.shape[-1] != ROPE_DIM
    ):
        reasons.append(
            f"the RoPE cache is {tuple(cos_sin_cache.shape)} {cos_sin_cache.dtype}, not "
            f"[max_pos, {ROPE_DIM}] fp32"
        )
    if is_neox:
        reasons.append("NeoX RoPE (uk_qpack applies the interleaved form)")
    return reasons


def mode_reason(forward_mode) -> Optional[str]:
    """Why a forward of ``forward_mode`` does not take uk_qpack, or None: it serves decode
    and target verify."""
    if forward_mode.is_decode() or forward_mode.is_target_verify():
        return None
    return f"{getattr(forward_mode, 'name', forward_mode)} forward (uk_qpack serves decode and target verify)"


def _rows_of(buf: torch.Tensor) -> Optional[torch.Tensor]:
    """The [slots, row] rows of a layer's key buffer: [slots, 1, row] or [slots, row]."""
    if buf.dim() == 3 and buf.shape[1] == 1:
        return buf[:, 0, :]
    if buf.dim() == 2:
        return buf
    return None


def kv_write_reasons(view, layer_ids: Iterable[int]) -> list[str]:
    """Why uk_qpack cannot write the KV rows of ``layer_ids`` where the stock
    ``set_mla_kv_buffer`` call writes them, for the forward ``view`` (a ForwardView) describes
    (empty when it can)."""
    dsa = view.dsa
    if dsa is None:
        return ["the attention backend is not DSA"]
    reasons = []
    layout = dsa.kv_store_layout
    if not layout.raw_fp8:
        reasons.append(
            "the KV rows are not raw FP8 (fp8_ds_mla tile scales or BF16 rows)"
        )
    elif (
        layout.row_bytes != ROW_BYTES
        or layout.nope_width != NOPE_DIM
        or layout.rope_width != ROPE_DIM
        or layout.rope_offset != NOPE_DIM
    ):
        reasons.append(
            f"a {layout.row_bytes}-byte KV row of {layout.nope_width} nope values and "
            f"{layout.rope_width} rope values at byte {layout.rope_offset}, not "
            f"[{NOPE_DIM} | {ROPE_DIM}] FP8"
        )
    if dsa.dcp_size != 1:
        reasons.append("decode context parallelism places the KV rows by owner rank")
    write = view.write
    if write is None or write.out_cache_loc is None:
        reasons.append("the forward has no write slots")
    else:
        if not write.physical:
            reasons.append("the write slots are not marked physical")
        if not write.out_cache_loc.is_contiguous():
            reasons.append("the write slots are not contiguous")
    if reasons:
        return reasons
    shapes = {}
    for layer_id in layer_ids:
        buf = view.kv_pool.get_key_buffer(layer_id)
        rows = _rows_of(buf)
        if (
            rows is None
            or rows.dtype != torch.float8_e4m3fn
            or rows.shape[1] != ROW_BYTES
            or rows.stride(1) != 1
        ):
            key = f"{tuple(buf.shape)} {buf.dtype}"
            shapes.setdefault(key, []).append(layer_id)
    reasons += [
        f"layers {ids}: the key buffer is {key}, not [slots, (1,) {ROW_BYTES}] "
        "float8_e4m3fn rows"
        for key, ids in shapes.items()
    ]
    return reasons


def decline_reasons(view, layer_ids: Iterable[int], forward_mode) -> list[str]:
    """Every reason a forward declines uk_qpack (``mode_reason`` and ``kv_write_reasons``);
    host facts, alike on the ranks of an attention-TP group."""
    why = mode_reason(forward_mode)
    return ([why] if why else []) + kv_write_reasons(view, layer_ids)


def write_target(view, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(rows, loc) where layer ``layer_id``'s KV rows go: its key buffer as [slots, 576]
    float8_e4m3fn rows, and the forward's write slots; exactly where the stock
    ``set_mla_kv_buffer(layer, KVWriteLoc.for_batch(forward_batch), k, k_rope)`` scatters.
    Only where ``kv_write_reasons`` names nothing."""
    rows = _rows_of(view.kv_pool.get_key_buffer(layer_id))
    if rows is None:
        raise ValueError(
            f"layer {layer_id}: the key buffer is paged (kv_write_reasons)"
        )
    return rows.view(torch.float8_e4m3fn), view.write.out_cache_loc


def _rank0() -> bool:
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().tp_rank == 0


@functools.cache
def _log_declined(role: str, reasons: tuple) -> None:
    if _rank0():
        logger.info(
            "NVIDIA megakernel: GLM-5.3 %s attention runs the W_UK bmm, RoPE + FP8 "
            "quantize and KV write as three kernels (no uk_qpack): %s",
            role,
            "; ".join(reasons),
        )


def _squeeze_heads(t: torch.Tensor) -> torch.Tensor:
    # the key as the attention backend hands it: [rows, 1, width] -> [rows, width]
    return t.squeeze(1) if t.dim() == 3 and t.shape[1] == 1 else t


class UkQpack:
    """uk_qpack built for one W_UK shape at a set of row counts (``build``)."""

    def __init__(
        self,
        *,
        device: torch.device,
        heads: int,
        k_dim: int,
        n_dim: int,
        rope_dim: int,
        kernels: dict,
    ) -> None:
        self.device = device
        self.heads = heads
        self.k_dim = k_dim
        self.n_dim = n_dim
        self.rope_dim = rope_dim
        # row count -> TCGEN05 or TRITON
        self.kernels = dict(kernels)

    @property
    def rows(self) -> tuple:
        return tuple(sorted(self.kernels))

    def kernel(self, rows: int) -> Optional[str]:
        """The kernel built for ``rows`` rows, or None."""
        return self.kernels.get(rows)

    def summary(self) -> str:
        by = {}
        for rows, name in sorted(self.kernels.items()):
            by.setdefault(name, []).append(rows)
        parts = ", ".join(f"{name} at {rows} rows" for name, rows in sorted(by.items()))
        return (
            f"uk_qpack (W_UK absorb + q / k RoPE + FP8 + KV write) on {self.heads} heads: "
            f"{parts or 'no rows'}"
        )

    def served(
        self, view, layer_ids: Sequence[int], forward_mode, *, role: str = "target"
    ) -> bool:
        """Whether a forward takes uk_qpack (``decline_reasons`` names nothing); a decline is
        logged once on TP rank 0. Decide once per captured width, before any launch."""
        reasons = decline_reasons(view, layer_ids, forward_mode)
        if reasons:
            _log_declined(role, tuple(reasons))
        return not reasons

    def __call__(
        self,
        *,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        w_kc: torch.Tensor,
        kv_rows: torch.Tensor,
        loc: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The FP8 query ``[rows, heads, n + rope]`` (into ``out`` when given) of
        ``q_absorb`` + ``rope_cache``; writes the KV rows of the rows' slots ``loc`` (not slot
        0) into ``kv_rows`` (``write_target``).

        ``q_nope`` [rows, heads, K] and ``q_pe`` [rows, heads, rope] bf16 (views of the q_b
        output), ``k_nope`` [rows, (1,) n] and ``k_pe`` [rows, (1,) rope] bf16 before RoPE,
        ``positions`` [>= rows] (the first rows read), ``cos_sin_cache`` [max_pos, rope] fp32,
        ``w_kc`` [heads, K, n] bf16, ``loc`` [rows]. Raises RuntimeError at a row count the
        build did not cover."""
        rows = q_nope.shape[0]
        if q_nope.dim() != 3 or tuple(q_nope.shape[1:]) != (self.heads, self.k_dim):
            raise ValueError(
                f"uk_qpack: q_nope is {tuple(q_nope.shape)}, not [rows, {self.heads}, "
                f"{self.k_dim}]"
            )
        if loc.shape != (rows,):
            raise ValueError(
                f"uk_qpack: {rows} rows but {tuple(loc.shape)} write slots"
            )
        if positions.dim() != 1 or positions.shape[0] < rows:
            raise ValueError(
                f"uk_qpack: {rows} rows but {tuple(positions.shape)} positions"
            )
        if out is None:
            out = q_nope.new_empty(
                (rows, self.heads, self.n_dim + self.rope_dim),
                dtype=torch.float8_e4m3fn,
            )
        if rows == 0:
            return out
        kernel = self.kernels.get(rows)
        if kernel is None:
            raise RuntimeError(
                f"uk_qpack is not built for {rows} rows (built: {list(self.rows)})"
            )
        args = dict(
            q_nope=q_nope,
            w_kc=w_kc,
            q_pe=q_pe,
            k_nope=_squeeze_heads(k_nope),
            k_pe=_squeeze_heads(k_pe),
            cos_sin_cache=cos_sin_cache,
            # the stock quantize reads the first rows positions
            positions=positions[:rows],
            q_out=out,
            kv_rows=kv_rows,
            loc=loc,
            skip_loc=SKIP_LOC,
        )
        if kernel == TCGEN05:
            from sgl_nvidia_mega.glm5_3.sm103.attention.uk_qpack_tcgen05 import (
                uk_qpack_tcgen05,
            )

            uk_qpack_tcgen05(**args)
        else:
            from sgl_nvidia_mega.glm5_3.sm103.attention.uk_qpack import uk_qpack

            uk_qpack(**args)
        return out


def build(
    *,
    w_kc: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    rows: Iterable[int],
    positions_dtype: torch.dtype = torch.int64,
    loc_dtype: torch.dtype = torch.int64,
) -> UkQpack:
    """uk_qpack for W_UK ``w_kc`` ([heads, K, N] bf16, as the layers store it; every layer's
    has the same shape and strides) and the RoPE cache ``cos_sin_cache`` at each of ``rows``
    (the attention step's row counts in the captured steps): picks the kernel per row count
    (``pick``), then compiles and launches it once at that row count, on dummy operands laid
    out as the attention step's (q_nope / q_pe views of one [rows, heads, K + rope] q_b
    output, k_nope / k_pe of [rows, N + rope] rows, a contiguous FP8 query, [slots, N + rope]
    KV rows, ``positions_dtype`` positions, ``loc_dtype`` slots); the tcgen05 compile also
    allocates its unit q scale. Runs in the megakernel build, before the KV cache is sized.
    Raises ValueError naming ``setup_reasons``, and RuntimeError inside CUDA-graph capture."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("uk_qpack: building inside CUDA-graph capture")
    reasons = setup_reasons(w_kc=w_kc, cos_sin_cache=cos_sin_cache, is_neox=is_neox)
    if reasons:
        raise ValueError("uk_qpack: " + "; ".join(reasons))
    device = w_kc.device
    heads, k_dim, n_dim = w_kc.shape
    rope_dim = cos_sin_cache.shape[-1]
    sm100 = torch.cuda.get_device_capability(device)[0] == 10
    built = sorted({int(r) for r in rows if int(r) > 0})
    kernels = {
        r: pick(
            r, heads=heads, k_dim=k_dim, n_dim=n_dim, rope_dim=rope_dim, sm100=sm100
        )
        for r in built
    }
    if built:
        _warm(
            w_kc=w_kc,
            cos_sin_cache=cos_sin_cache,
            kernels=kernels,
            positions_dtype=positions_dtype,
            loc_dtype=loc_dtype,
        )
    return UkQpack(
        device=device,
        heads=heads,
        k_dim=k_dim,
        n_dim=n_dim,
        rope_dim=rope_dim,
        kernels=kernels,
    )


def _warm(
    *,
    w_kc: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    kernels: dict,
    positions_dtype: torch.dtype,
    loc_dtype: torch.dtype,
) -> None:
    from sgl_nvidia_mega.glm5_3.sm103.attention.uk_qpack import warm_uk_qpack

    if TCGEN05 in kernels.values():
        # CuTe DSL imports only where a row count runs it
        from sgl_nvidia_mega.glm5_3.sm103.attention.uk_qpack_tcgen05 import (
            compile_uk_qpack_tcgen05,
            uk_qpack_tcgen05,
        )

    device = w_kc.device
    heads, k_dim, n_dim = w_kc.shape
    rope_dim = cos_sin_cache.shape[-1]
    top = max(kernels)
    with torch.cuda.device(device):
        q = torch.zeros(
            (top, heads, k_dim + rope_dim), dtype=torch.bfloat16, device=device
        )
        latent = torch.zeros(
            (top, n_dim + rope_dim), dtype=torch.bfloat16, device=device
        )
        positions = torch.zeros((top,), dtype=positions_dtype, device=device)
        # every slot is the padding slot: the warm-up writes no KV row
        loc = torch.full((top,), SKIP_LOC, dtype=loc_dtype, device=device)
        kv_rows = torch.empty(
            (1, n_dim + rope_dim), dtype=torch.float8_e4m3fn, device=device
        )
        q_out = torch.empty(
            (top, heads, n_dim + rope_dim), dtype=torch.float8_e4m3fn, device=device
        )
        for r, kernel in sorted(kernels.items()):
            args = dict(
                q_nope=q[:r, :, :k_dim],
                w_kc=w_kc,
                q_pe=q[:r, :, k_dim:],
                k_nope=latent[:r, :n_dim],
                k_pe=latent[:r, n_dim:],
                cos_sin_cache=cos_sin_cache,
                positions=positions[:r],
                q_out=q_out[:r],
                kv_rows=kv_rows,
                loc=loc[:r],
            )
            if kernel == TCGEN05:
                compile_uk_qpack_tcgen05(**args)
                # one launch loads the compiled module outside any capture
                uk_qpack_tcgen05(**args, skip_loc=SKIP_LOC)
            else:
                warm_uk_qpack(**args, skip_loc=SKIP_LOC)
        torch.cuda.synchronize(device)


__all__ = [
    "SKIP_LOC",
    "TCGEN05",
    "TRITON",
    "UkQpack",
    "build",
    "decline_reasons",
    "kv_write_reasons",
    "mode_reason",
    "pick",
    "setup_reasons",
    "write_target",
]
