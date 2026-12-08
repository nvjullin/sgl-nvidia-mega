# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Row movement of the DSA decode indexer split over attention TP.

``gather_rows_pair`` takes this rank's local rows of the indexer's FP8 q and its head
weights in one launch. ``decode_gathered_slots`` maps the all-gathered, XOR-encoded
top-k slots back to row order and pads the rows past the plan with -1, also in one
launch. Both are pure data movement: bit-identical to ``index_select`` followed by the
XOR and the pad (``dp/indexer_split.py`` runs that path where these do not fit).

Coverage: CUDA; contiguous inputs whose row width in bytes is a multiple of 4; int64
row indices that are in range (the caller's plan guarantees it, pads read row 0).
Triton compiles each kernel per specialization on its first launch;
``IndexerTpSplit.build`` launches both at every built width, before any step.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_PAIR_BLOCK = 256
_SLOT_BLOCK = 1024


@triton.jit
def _gather_rows_pair_kernel(
    idx_ptr,
    a_src,
    a_dst,
    a_words,
    b_src,
    b_dst,
    b_words,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    src = tl.load(idx_ptr + row).to(tl.int64)
    ma = cols < a_words
    tl.store(
        a_dst + row * a_words + cols,
        tl.load(a_src + src * a_words + cols, mask=ma),
        mask=ma,
    )
    mb = cols < b_words
    tl.store(
        b_dst + row * b_words + cols,
        tl.load(b_src + src * b_words + cols, mask=mb),
        mask=mb,
    )


def _as_words(t: torch.Tensor) -> torch.Tensor:
    # [rows, row_bytes / 4] int32 view of a contiguous row-major tensor.
    return t.view(t.shape[0], -1).view(torch.uint8).view(torch.int32)


def gather_rows_pair(
    a: torch.Tensor, b: torch.Tensor, row_idx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(a.index_select(0, row_idx), b.index_select(0, row_idx))`` in one launch."""
    assert a.is_contiguous() and b.is_contiguous() and row_idx.is_contiguous()
    assert a.shape[0] == b.shape[0] and row_idx.dtype == torch.int64
    a_out = a.new_empty((row_idx.shape[0], *a.shape[1:]))
    b_out = b.new_empty((row_idx.shape[0], *b.shape[1:]))
    if row_idx.numel() == 0 or a.shape[0] == 0:
        return a_out, b_out
    a_words, b_words = _as_words(a), _as_words(b)
    width = max(a_words.shape[1], b_words.shape[1])
    _gather_rows_pair_kernel[(row_idx.shape[0], triton.cdiv(width, _PAIR_BLOCK))](
        row_idx,
        a_words,
        _as_words(a_out),
        a_words.shape[1],
        b_words,
        _as_words(b_out),
        b_words.shape[1],
        BLOCK=_PAIR_BLOCK,
    )
    return a_out, b_out


@triton.jit
def _decode_gathered_slots_kernel(
    gathered_ptr,
    src_rows_ptr,
    out_ptr,
    num_src_rows,
    width,
    mask_word,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = cols < width
    if row < num_src_rows:
        src = tl.load(src_rows_ptr + row).to(tl.int64)
        v = tl.load(gathered_ptr + src * width + cols, mask=m) ^ mask_word
    else:
        v = tl.full([BLOCK], -1, tl.int32)
    tl.store(out_ptr + row.to(tl.int64) * width + cols, v, mask=m)


def decode_gathered_slots(
    gathered: torch.Tensor, src_rows: torch.Tensor, num_rows: int, mask_word: int
) -> torch.Tensor:
    """[num_rows, K] int32: row r < len(src_rows) is ``gathered[src_rows[r]] ^ mask_word``,
    the rest are -1. ``gathered`` is the contiguous [world * local_rows, K] int32 all-gather."""
    assert gathered.dtype == torch.int32 and gathered.is_contiguous()
    assert src_rows.dtype == torch.int64 and src_rows.is_contiguous()
    assert num_rows >= src_rows.shape[0]
    width = gathered.shape[1]
    out = gathered.new_empty((num_rows, width))
    if num_rows == 0:
        return out
    _decode_gathered_slots_kernel[(num_rows, triton.cdiv(width, _SLOT_BLOCK))](
        gathered,
        src_rows,
        out,
        src_rows.shape[0],
        width,
        mask_word,
        BLOCK=_SLOT_BLOCK,
    )
    return out
