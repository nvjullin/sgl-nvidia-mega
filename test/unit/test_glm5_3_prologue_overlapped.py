# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The MLA prologue's overlapped form (``MlaPrologue(overlapped=True)``), on CPU: its
shared-memory layout, and that the TP 8 units of ``compile_specs`` do not take it."""

import dataclasses

import pytest

from sgl_nvidia_mega.glm5_3.attention import fused
from sgl_nvidia_mega.glm5_3.sm103.attention import api
from sgl_nvidia_mega.glm5_3.sm103.attention import mla_prologue as mp

SMEM_LIMIT = 227 * 1024


def _overlapped(max_rows, numerics=None):
    return mp.MlaPrologue(
        max_rows, numerics or fused._prologue_numerics(), overlapped=True, heads=16
    )


def test_needs_strided_sums():
    contiguous = dataclasses.replace(
        fused._prologue_numerics(), norm_order="lane_contiguous"
    )
    for max_rows in (8, 16):
        assert _overlapped(max_rows).overlapped
        with pytest.raises(ValueError):
            _overlapped(max_rows, contiguous)


def test_layout_8():
    base = mp.layout(8)
    off = _overlapped(8).off
    for k in ("wqb", "wuk", "xs", "pub", "qn", "red"):
        assert off[k] == base[k]
    # q_b partials: 8 warps x 8 tokens padded rows; absorb: 2 halves x 8 tokens
    assert off["ssq"] - off["red"] == mp.P8_RED_BYTES
    assert mp.P8_RED_BYTES >= 8 * 8 * mp.P8_RED_QB_ROW * 4
    assert mp.P8_RED_BYTES >= 2 * 8 * mp.P8_RED_UK_ROW * 4
    keys = ["wqb", "wuk", "xs", "pub", "qn", "red", "ssq", "mbar", "total"]
    assert [off[k] for k in keys] == sorted(off[k] for k in keys)
    assert off["mbar"] % 8 == 0 and off["total"] <= SMEM_LIMIT


def test_layout_16():
    off = _overlapped(16).off
    # the peers push into QN while this CTA still reads its token rows, whose region the
    # partials reuse (q_b: 8 warps x 2 tiles x 8 tokens; absorb: 2 halves x 2 x 8)
    assert off["red"] == off["xs"]
    assert off["qn"] >= off["xs"] + 16 * mp.XS_STRIDE
    assert off["qn"] >= off["red"] + 8 * 2 * 8 * mp.RED_QB_ROW * 4
    assert off["qn"] >= off["red"] + 2 * 2 * 8 * mp.RED_UK_ROW * 4
    assert off["ssq"] >= off["qn"] + 16 * mp.QN_STRIDE
    assert off["mbar"] % 8 == 0 and off["total"] <= SMEM_LIMIT


@pytest.mark.parametrize(
    "row", [mp.P8_RED_QB_ROW, mp.P8_RED_UK_ROW, mp.RED_QB_ROW, mp.RED_UK_ROW]
)
def test_partials_have_no_bank_conflict(row):
    # a warp's 32 stores (lane 8 t + g to token 2 t, word g) hit distinct banks
    assert len({(2 * t * row + g) % 32 for t in range(4) for g in range(8)}) == 32


def test_tp8_units_do_not_take_it():
    specs = api.compile_specs(
        (8, 16),
        numerics=fused._prologue_numerics(),
        index_q_rope_form=fused.INDEX_Q_ROPE_FORM,
        warps=(16,),
        prologue_end=True,
    )
    for name in ("prologue.8", "prologue_end.8", "prologue.16", "prologue_end.16"):
        assert not specs[name][0].overlapped
