# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Portions Copyright 2023-2024 SGLang Team (Apache-2.0)
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/srt/speculative/sharded_verify.py (_shard_key_kernel, shard_keys) and
# python/sglang/kernels/ops/speculative/topk1.py (_draft_topk1_finalize_kernel).
"""The draft decode's top-1 from LM-head vocabulary shards.

``shard_keys`` reduces each row of this rank's ``[rows, V / tp]`` logits shard to
SGLang's sharded-verify keys: int64 ``(order-preserving FP32 bits of the best value) <<
32 | (0xFFFFFFFF - global token id)``, so the largest key over every rank and column
range is ``draft_topk1_postprocess``'s token on the gathered logits. The draft's rule
differs from verify's in one place: a NaN logit scores -1e30 (``draft_topk1_postprocess``
does ``where(x == x, x, -1e30)``), where verify's keys score it -inf. Ties go to the
lowest token id, and -0.0 ties +0.0. SGLang's ``reduce_sharded_token_keys`` exchanges the
keys; the key layout and floor are its.

``token_finalize`` writes what ``draft_topk1_postprocess`` writes, from known tokens:
``topk_index[row] = token``, ``topk_p[row] = 1.0``, ``draft_tokens[row, column] = token``
and ``positions[row] += 1``.

Coverage: CUDA; logits rows with unit column stride; int64 tokens and positions. Triton
compiles each kernel per specialization on its first launch; ``dp.draft_top1`` launches
both at build.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# SGLang's key floor (sharded_verify._KEY_FLOOR): the high word of -inf's key, low word 0,
# below every valid column's key
KEY_FLOOR = -2139095041 << 32
# columns per program iteration (sharded_verify._KEY_BLOCK)
KEY_BLOCK = 2048


@triton.jit
def _shard_key_kernel(
    logits_ptr,
    stride_row,
    keys_ptr,
    start,
    valid,
    vocab_size,
    span,
    KEY_FLOOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # program (row, part): columns [part * span, (part + 1) * span) of the row's shard
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    lo = part * span
    hi = tl.minimum(lo + span, valid)
    best = tl.full([BLOCK], KEY_FLOOR, tl.int64)
    for off in range(lo, hi, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        gid = start + cols
        mask = (cols < hi) & (gid < vocab_size)
        x = tl.load(
            logits_ptr + row * stride_row + cols, mask=mask, other=float("-inf")
        )
        x = x.to(tl.float32)
        # NaN scores -1e30, as in draft_topk1_postprocess; -0.0 ties +0.0 as in its argmax
        x = tl.where(x == x, x, -1e30) + 0.0
        bits = x.to(tl.int32, bitcast=True)
        # monotone in x as a signed int32; the low word prefers the smaller token id
        ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(tl.int64)
        key = (ordered << 32) | (4294967295 - gid.to(tl.int64))
        key = tl.where(mask, key, KEY_FLOOR)
        best = tl.maximum(best, key)
    tl.store(keys_ptr + row * tl.num_programs(1) + part, tl.max(best, axis=0))


def shard_keys(
    logits: torch.Tensor, start: int, valid: int, vocab_size: int, splits: int
) -> torch.Tensor:
    """``[rows, splits]`` keys (``[rows]`` at one split) of this rank's shard, whose
    columns ``[0, valid)`` are the global token ids ``start + column``."""
    assert logits.stride(-1) == 1
    rows = logits.shape[0]
    keys = torch.empty(
        (rows, splits) if splits > 1 else (rows,),
        dtype=torch.int64,
        device=logits.device,
    )
    if rows == 0:
        return keys
    _shard_key_kernel[(rows, splits)](
        logits,
        logits.stride(0),
        keys,
        start,
        valid,
        vocab_size,
        -(-valid // splits),
        KEY_FLOOR=KEY_FLOOR,
        BLOCK=KEY_BLOCK,
        num_warps=8,
    )
    return keys


@triton.jit
def _token_finalize_kernel(
    tokens,
    topk_p,
    topk_index,
    positions,
    draft_tokens,
    draft_tokens_stride,
    draft_token_column,
    WRITE_DRAFT_TOKEN: tl.constexpr,
):
    row = tl.program_id(0)
    index = tl.load(tokens + row)
    tl.store(topk_index + row, index)
    tl.store(topk_p + row, 1.0)
    if WRITE_DRAFT_TOKEN:
        tl.store(draft_tokens + row * draft_tokens_stride + draft_token_column, index)
    position = tl.load(positions + row)
    tl.store(positions + row, position + 1)


def token_finalize(
    tokens: torch.Tensor,
    positions: torch.Tensor,
    draft_tokens: torch.Tensor | None = None,
    draft_token_column: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(topk_p [bs, 1] float32, topk_index [bs, 1] int64)`` and the in-place writes of
    ``draft_topk1_postprocess``, for rows whose top-1 ``tokens`` ([bs] int64) are known."""
    assert tokens.ndim == 1 and tokens.dtype == torch.int64 and tokens.is_contiguous()
    assert positions.ndim == 1 and positions.is_contiguous()
    assert positions.shape[0] == tokens.shape[0]
    write = draft_tokens is not None
    if write:
        assert draft_tokens.ndim == 2 and draft_tokens.dtype == torch.long
        assert draft_tokens.shape[0] == tokens.shape[0] and draft_tokens.stride(1) == 1
        assert 0 <= draft_token_column < draft_tokens.shape[1]
    bs = tokens.shape[0]
    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=tokens.device)
    topk_index = torch.empty((bs, 1), dtype=torch.int64, device=tokens.device)
    if bs == 0:
        return topk_p, topk_index
    _token_finalize_kernel[(bs,)](
        tokens,
        topk_p,
        topk_index,
        positions,
        draft_tokens if write else topk_index,
        draft_tokens.stride(0) if write else 0,
        draft_token_column,
        WRITE_DRAFT_TOKEN=write,
        num_warps=1,
    )
    return topk_p, topk_index
