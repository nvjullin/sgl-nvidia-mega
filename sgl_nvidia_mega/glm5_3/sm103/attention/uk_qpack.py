# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Absorbed-q W_UK bmm fused with the MLA RoPE + FP8 quantize of q and k, and the KV-cache row write.

One launch replaces ``torch.bmm(q_nope, w_kc)``, ``flashinfer.rope.mla_rope_quantize_fp8`` and the
``[k_nope | k_rope]`` row scatter on the DSA raw-FP8 decode path:

* ``q_out[t, h, :N] = fp8(bf16(q_nope[t, h, :K] @ w_kc[h]))``: fp32 accumulate, the bf16 output
  rounding of the bf16 bmm, then the bf16 -> fp8 cast at scale 1;
* ``q_out[t, h, N:] = fp8(rope(q_pe[t, h]))``;
* KV row ``loc[t]`` = ``[fp8(k_nope[t]) | fp8(rope(k_pe[t]))]``; rows at ``skip_loc`` (the CUDA-graph
  padding slot) are not written.

RoPE is the interleaved (GPT-J) form over a ``[max_pos, R]`` fp32 cache holding
``[cos(R / 2) | sin(R / 2)]`` per position, as ``mla_rope_quantize_fp8(is_neox=False)``.
Each W_UK tile is loaded before the programmatic-dependent-launch wait, since the weight does not
depend on the preceding kernel.

Coverage: CUDA, bf16 inputs, fp8 e4m3 outputs, K a power of two or a sum of two powers of two
(each >= 16), N and R powers of two, interleaved RoPE only.

Numerics: not declared bitwise identical to the three-kernel path it replaces (the bf16
``torch.bmm`` W_UK absorb, ``mla_quantize_and_rope_for_fp8`` at scale 1, then
``set_mla_kv_buffer``'s row scatter). It computes the same steps, but two roundings are the
compiler's choice: the FMA contraction of the RoPE and the tensor-core instruction, hence the
fp32 summation, of each ``tl.dot``. On GB300 (K 192, N 512, R 64, 6-128 tokens) it matched that
path bit for bit at 16 heads, and at 32 heads differed from it in one FP8 query byte at 5 of 123
token counts (rounding-boundary elements). The KV rows matched everywhere.

``warm_uk_qpack`` compiles and launches the kernel for its arguments' Triton specialization (at
build); ``uk_qpack`` launches only a warmed specialization and raises otherwise, so a step never
compiles.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Launched as a programmatic dependent (the weight tiles load before the wait).
PDL = True
NUM_WARPS = 4


@triton.jit
def _rope_interleaved(x_even, x_odd, cos, sin):
    # Same expression as FlashInfer's interleaved RoPE, so the fp32 result rounds the same way.
    out_even = x_even * cos + (-x_odd) * sin
    out_odd = x_odd * cos + x_even * sin
    return out_even, out_odd


@triton.jit
def _uk_qpack_kernel(
    q_out_ptr,  # [T, H, N + R] fp8
    q_nope_ptr,  # [T, H, K] bf16, pre-absorb
    w_ptr,  # [H, K, N] bf16
    q_pe_ptr,  # [T, H, R] bf16
    k_nope_ptr,  # [T, N] bf16
    k_pe_ptr,  # [T, R] bf16
    kv_ptr,  # [slots, >= N + R] fp8 KV-cache rows
    cos_sin_ptr,  # [max_pos, R] fp32
    pos_ptr,  # [T]
    loc_ptr,  # [T]
    T,
    skip_loc,
    qo_s0,
    qo_s1,
    a_s0,
    a_s1,
    b_s0,
    b_s1,
    b_s2,
    r_s0,
    r_s1,
    kn_s0,
    kp_s0,
    kv_s0,
    H: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid = tl.program_id(1)
    N_SPLIT: tl.constexpr = N // BLOCK_N
    HALF: tl.constexpr = R // 2
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < T
    offs_m64 = offs_m.to(tl.int64)
    offs_j = tl.arange(0, HALF)
    fp8 = q_out_ptr.dtype.element_ty
    if pid < H * N_SPLIT:
        h = pid // N_SPLIT
        nb = pid % N_SPLIT
        offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k0 = tl.arange(0, K0)
        w_head = w_ptr + h * b_s0
        b0 = tl.load(w_head + offs_k0[:, None] * b_s1 + offs_n[None, :] * b_s2)
        if K1 > 0:
            offs_k1 = K0 + tl.arange(0, K1)
            b1 = tl.load(w_head + offs_k1[:, None] * b_s1 + offs_n[None, :] * b_s2)
        if USE_GDC:
            tl.extra.cuda.gdc_wait()
        a_row = q_nope_ptr + offs_m64[:, None] * a_s0 + h * a_s1
        a0 = tl.load(a_row + offs_k0[None, :], mask=m_mask[:, None], other=0.0)
        acc = tl.dot(a0, b0)
        if K1 > 0:
            a1 = tl.load(a_row + offs_k1[None, :], mask=m_mask[:, None], other=0.0)
            acc = tl.dot(a1, b1, acc)
        q_head = q_out_ptr + offs_m64[:, None] * qo_s0 + h * qo_s1
        val = acc.to(tl.bfloat16).to(tl.float32)
        tl.store(q_head + offs_n[None, :], val.to(fp8), mask=m_mask[:, None])
        if nb == 0:
            pos = tl.load(pos_ptr + offs_m, mask=m_mask, other=0).to(tl.int64)
            cs_row = cos_sin_ptr + pos[:, None] * R
            cos = tl.load(cs_row + offs_j[None, :], mask=m_mask[:, None], other=0.0)
            sin = tl.load(
                cs_row + HALF + offs_j[None, :], mask=m_mask[:, None], other=0.0
            )
            pe_row = q_pe_ptr + offs_m64[:, None] * r_s0 + h * r_s1
            x_even = tl.load(
                pe_row + 2 * offs_j[None, :], mask=m_mask[:, None], other=0.0
            ).to(tl.float32)
            x_odd = tl.load(
                pe_row + 2 * offs_j[None, :] + 1, mask=m_mask[:, None], other=0.0
            ).to(tl.float32)
            out_even, out_odd = _rope_interleaved(x_even, x_odd, cos, sin)
            tl.store(
                q_head + N + 2 * offs_j[None, :], out_even.to(fp8), mask=m_mask[:, None]
            )
            tl.store(
                q_head + N + 2 * offs_j[None, :] + 1,
                out_odd.to(fp8),
                mask=m_mask[:, None],
            )
    else:
        if USE_GDC:
            tl.extra.cuda.gdc_wait()
        loc = tl.load(loc_ptr + offs_m, mask=m_mask, other=0).to(tl.int64)
        w_mask = m_mask & (loc != skip_loc)
        row = kv_ptr + loc[:, None] * kv_s0
        offs_nn = tl.arange(0, N)
        kn = tl.load(
            k_nope_ptr + offs_m64[:, None] * kn_s0 + offs_nn[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        tl.store(
            row + offs_nn[None, :], kn.to(tl.float32).to(fp8), mask=w_mask[:, None]
        )
        pos = tl.load(pos_ptr + offs_m, mask=m_mask, other=0).to(tl.int64)
        cs_row = cos_sin_ptr + pos[:, None] * R
        cos = tl.load(cs_row + offs_j[None, :], mask=m_mask[:, None], other=0.0)
        sin = tl.load(cs_row + HALF + offs_j[None, :], mask=m_mask[:, None], other=0.0)
        kp_row = k_pe_ptr + offs_m64[:, None] * kp_s0
        x_even = tl.load(
            kp_row + 2 * offs_j[None, :], mask=m_mask[:, None], other=0.0
        ).to(tl.float32)
        x_odd = tl.load(
            kp_row + 2 * offs_j[None, :] + 1, mask=m_mask[:, None], other=0.0
        ).to(tl.float32)
        out_even, out_odd = _rope_interleaved(x_even, x_odd, cos, sin)
        tl.store(row + N + 2 * offs_j[None, :], out_even.to(fp8), mask=w_mask[:, None])
        tl.store(
            row + N + 2 * offs_j[None, :] + 1, out_odd.to(fp8), mask=w_mask[:, None]
        )
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


def block_config(num_tokens: int) -> tuple[int, int]:
    """(BLOCK_M, BLOCK_N) at ``num_tokens`` rows."""
    # Measured on GB300 at 16 heads (14-112 tokens).
    if num_tokens <= 16:
        return 32, 32
    return 64, 64


def _facts(value) -> tuple:
    """What Triton may specialize an argument on: a tensor's dtype and 16-byte alignment;
    an integer's equality to 1, divisibility by 16 and 32-bit range."""
    if isinstance(value, torch.Tensor):
        return (str(value.dtype), value.data_ptr() % 16 == 0)
    value = int(value)
    return (value == 1, value % 16 == 0, -(1 << 31) <= value < (1 << 31))


def _launch_spec(
    *,
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_out: torch.Tensor,
    kv_rows: torch.Tensor,
    loc: torch.Tensor,
    skip_loc: int,
):
    """(grid, arguments, constexprs, specialization key) of a launch; grid None at 0 rows."""
    num_tokens, num_heads, k_dim = q_nope.shape
    n_dim = w_kc.shape[-1]
    rope_dim = q_pe.shape[-1]
    if w_kc.shape != (num_heads, k_dim, n_dim) or q_out.shape != (
        num_tokens,
        num_heads,
        n_dim + rope_dim,
    ):
        raise ValueError(
            f"uk_qpack: shapes w_kc {tuple(w_kc.shape)} q_out {tuple(q_out.shape)}"
        )
    if q_out.dtype != torch.float8_e4m3fn or kv_rows.dtype != torch.float8_e4m3fn:
        raise ValueError("uk_qpack writes fp8 e4m3 q and KV rows")
    if cos_sin_cache.dtype != torch.float32 or cos_sin_cache.shape[-1] != rope_dim:
        raise ValueError("uk_qpack needs an fp32 [max_pos, rope_dim] cos/sin cache")
    if kv_rows.dim() != 2 or kv_rows.shape[1] < n_dim + rope_dim:
        raise ValueError(f"uk_qpack: kv_rows must be [slots, >= {n_dim + rope_dim}]")
    for t in (q_nope, q_pe, k_nope, k_pe, q_out, kv_rows):
        if t.stride(-1) != 1:
            raise ValueError("uk_qpack needs unit stride on the last dim")
    for name, t in (("positions", positions), ("loc", loc)):
        # read at flat offsets 0..T-1
        if (
            t.dim() != 1
            or t.shape[0] < num_tokens
            or (t.shape[0] > 1 and t.stride(0) != 1)
        ):
            raise ValueError(
                f"uk_qpack: {name} must be a contiguous [>= {num_tokens}] vector"
            )
    k0 = 1 << (k_dim.bit_length() - 1)
    k1 = k_dim - k0
    if k1 != 0 and (k1 & (k1 - 1) != 0 or k1 < 16):
        raise ValueError(
            f"uk_qpack: K={k_dim} must be a power of two or a sum of two (each >= 16)"
        )
    if num_tokens == 0:
        return None, (), {}, None
    block_m, block_n = block_config(num_tokens)
    if n_dim % block_n != 0:
        raise ValueError(f"uk_qpack: N={n_dim} must be a multiple of {block_n}")
    grid = (triton.cdiv(num_tokens, block_m), num_heads * (n_dim // block_n) + 1)
    args = (
        q_out,
        q_nope,
        w_kc,
        q_pe,
        k_nope,
        k_pe,
        kv_rows,
        cos_sin_cache,
        positions,
        loc,
        num_tokens,
        skip_loc,
        q_out.stride(0),
        q_out.stride(1),
        q_nope.stride(0),
        q_nope.stride(1),
        w_kc.stride(0),
        w_kc.stride(1),
        w_kc.stride(2),
        q_pe.stride(0),
        q_pe.stride(1),
        k_nope.stride(0),
        k_pe.stride(0),
        kv_rows.stride(0),
    )
    constexprs = dict(
        H=num_heads,
        K0=k0,
        K1=k1,
        N=n_dim,
        R=rope_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        USE_GDC=PDL,
    )
    key = (
        q_nope.device.index,
        tuple(sorted(constexprs.items())),
        tuple(_facts(a) for a in args),
    )
    return grid, args, constexprs, key


# specialization key (_launch_spec) -> the kernel warm_uk_qpack compiled for it
_WARMED: dict = {}


def _launch(grid, args, constexprs, device):
    with torch.cuda.device(device):
        return _uk_qpack_kernel[grid](
            *args, **constexprs, num_warps=NUM_WARPS, launch_pdl=PDL
        )


def warm_uk_qpack(
    *,
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_out: torch.Tensor,
    kv_rows: torch.Tensor,
    loc: torch.Tensor,
    skip_loc: int = 0,
) -> None:
    """Compile the kernel for these arguments' specialization and launch it once (``uk_qpack``'s
    contract); a later ``uk_qpack`` call with the same row count, layouts and alignments reuses it.
    Raises inside CUDA-graph capture."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("uk_qpack: compiling inside CUDA-graph capture")
    grid, args, constexprs, key = _launch_spec(
        q_nope=q_nope,
        w_kc=w_kc,
        q_pe=q_pe,
        k_nope=k_nope,
        k_pe=k_pe,
        cos_sin_cache=cos_sin_cache,
        positions=positions,
        q_out=q_out,
        kv_rows=kv_rows,
        loc=loc,
        skip_loc=skip_loc,
    )
    if grid is None:
        return
    _WARMED[key] = _launch(grid, args, constexprs, q_nope.device)


def uk_qpack_warmed(**kwargs) -> bool:
    """Whether ``uk_qpack(**kwargs)`` would launch a warmed kernel (``uk_qpack``'s arguments)."""
    grid, _, _, key = _launch_spec(skip_loc=kwargs.pop("skip_loc", 0), **kwargs)
    return grid is None or key in _WARMED


def uk_qpack(
    *,
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_out: torch.Tensor,
    kv_rows: torch.Tensor,
    loc: torch.Tensor,
    skip_loc: int = 0,
) -> None:
    """Fused absorbed-q projection, MLA RoPE, FP8 quantize and KV-cache row write.

    * ``q_nope``: [T, H, K] bf16 pre-absorb query (strided views OK).
    * ``w_kc``: [H, K, N] bf16 absorbed weight (any strides).
    * ``q_pe``: [T, H, R] bf16 pre-RoPE query rope part.
    * ``k_nope``: [T, N] bf16; ``k_pe``: [T, R] bf16 pre-RoPE.
    * ``cos_sin_cache``: [max_pos, R] fp32; ``positions``: [T] int32 / int64.
    * ``q_out``: [T, H, N + R] fp8 e4m3; ``kv_rows``: [slots, >= N + R] fp8 e4m3 rows indexed by
      ``loc`` (int32 / int64, contiguous, its first T entries read).

    Launches only a kernel ``warm_uk_qpack`` compiled for the same specialization; raises
    RuntimeError before any launch otherwise, and after the launch if Triton compiled anyway.
    """
    grid, args, constexprs, key = _launch_spec(
        q_nope=q_nope,
        w_kc=w_kc,
        q_pe=q_pe,
        k_nope=k_nope,
        k_pe=k_pe,
        cos_sin_cache=cos_sin_cache,
        positions=positions,
        q_out=q_out,
        kv_rows=kv_rows,
        loc=loc,
        skip_loc=skip_loc,
    )
    if grid is None:
        return
    warmed = _WARMED.get(key)
    if warmed is None:
        raise RuntimeError(
            f"uk_qpack: no kernel warmed for {q_nope.shape[0]} rows of {q_nope.shape[1]} heads "
            "with these layouts (warm_uk_qpack at build)"
        )
    if _launch(grid, args, constexprs, q_nope.device) is not warmed:
        raise RuntimeError(
            "uk_qpack: Triton compiled a specialization the build did not warm "
            f"({q_nope.shape[0]} rows of {q_nope.shape[1]} heads)"
        )


__all__ = ["block_config", "uk_qpack", "uk_qpack_warmed", "warm_uk_qpack"]
