# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DP-attention step's attention-TP collectives in SGLang's ``attn_tp_collectives``
slot (glm5_3.dp.collectives), on CPU with the push kernels faked: each collective runs
on the push where the build covered the group's rows and the push takes the tensors,
and declines (None, before any communication) otherwise; the reduce-scatter writes this
rank's slice in place, as SGLang's does; the build makes one push per process for the
setups it serves."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3.dp import collectives


@pytest.fixture(autouse=True)
def sglang(monkeypatch):
    mod = ModuleType("sglang.srt.runtime_context")
    mod.get_parallel = lambda: sglang.parallel
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    sglang.parallel = SimpleNamespace(
        tp_rank=0,
        attn_tp_size=4,
        attn_tp_rank=1,
        attn_tp_group="attn_tp",
        moe_dense_tp_size=1,
    )
    monkeypatch.setattr(collectives, "_PUSH", {})
    collectives._log_once.cache_clear()
    yield sglang
    collectives._log_once.cache_clear()


class _Push:
    """AttnTpPush built at 8 group rows; ``takes``: whether its kernels take a call."""

    def __init__(self, takes=True, rows=(8,)):
        self.takes, self.rows = takes, set(rows)
        self.calls = []

    def serves(self, rows):
        return rows in self.rows

    def all_gather(self, out, x):
        self.calls.append(("all_gather", out, x))
        return self.takes

    def reduce_scatter(self, local, x):
        self.calls.append(("reduce_scatter", local, x))
        return self.takes

    def reduce_scatter_add_rmsnorm(self, hidden, residual, norm):
        self.calls.append(("fused", hidden, residual, norm))
        return ("normed", "residual") if self.takes else None


def test_a_gather_the_push_takes_returns_its_output():
    push = _Push()
    slot = collectives.AttnTpSlot(push, fused_rs_norm=False)
    out, x = torch.zeros(8, 4), torch.zeros(2, 4)
    assert slot.all_gather(out, x) is out
    assert push.calls == [("all_gather", out, x)]
    push.takes = False
    assert slot.all_gather(out, x) is None


def test_the_reduce_scatter_writes_this_ranks_slice_in_place():
    push = _Push()
    slot = collectives.AttnTpSlot(push, fused_rs_norm=False)
    x = torch.arange(32.0).view(8, 4)
    local = slot.reduce_scatter(x)
    # attention-TP rank 1 of 4: rows 2-3, a view of x (SGLang's slice)
    assert torch.equal(local, x[2:4]) and local.data_ptr() == x[2:4].data_ptr()
    assert push.calls[0][1] is local or push.calls[0][1].data_ptr() == local.data_ptr()
    push.takes = False
    assert slot.reduce_scatter(x) is None


def test_the_fused_entry_runs_only_with_its_slot_and_a_residual():
    push = _Push()
    hidden = torch.zeros(8, 4)
    assert (
        collectives.AttnTpSlot(push, fused_rs_norm=False).reduce_scatter_add_norm(
            hidden, "res", "norm"
        )
        is None
    )
    slot = collectives.AttnTpSlot(push, fused_rs_norm=True)
    assert slot.reduce_scatter_add_norm(hidden, None, "norm") is None
    assert push.calls == []
    assert slot.reduce_scatter_add_norm(hidden, "res", "norm") == ("normed", "residual")
    assert push.calls == [("fused", hidden, "res", "norm")]
    push.takes = False
    assert slot.reduce_scatter_add_norm(hidden, "res", "norm") is None


def test_rows_the_build_did_not_cover_run_sglangs_collectives(caplog):
    push = _Push(rows=(8,))
    slot = collectives.AttnTpSlot(push, fused_rs_norm=True)
    x = torch.zeros(12, 4)
    with caplog.at_level("INFO", logger=collectives.logger.name):
        assert slot.all_gather(x, torch.zeros(3, 4)) is None
        assert slot.reduce_scatter(x) is None
        assert slot.reduce_scatter_add_norm(x, "res", "norm") is None
        assert slot.reduce_scatter(x) is None
    assert push.calls == []
    assert [r.getMessage() for r in caplog.records] == [
        "NVIDIA megakernel: GLM-5.3 dp.attn_tp_push: 12 group rows run SGLang's " + what
        for what in ("all-gather", "reduce-scatter", "reduce-scatter + add + norm")
    ]


@pytest.mark.parametrize(
    "slots, attn_tp, dense_tp, why",
    [
        (set(), 4, 1, None),
        ({"dp.attn_tp_push"}, 1, 1, "attention TP 1"),
        ({"dp.attn_tp_push"}, 4, 4, "the dense layers' MLP runs at TP 4"),
    ],
)
def test_the_build_declines_a_setup_the_push_does_not_serve(
    sglang, monkeypatch, caplog, slots, attn_tp, dense_tp, why
):
    from sgl_nvidia_mega.glm5_3.dp import attn_tp as attn_tp_mod

    monkeypatch.setattr(
        attn_tp_mod, "AttnTpPush", lambda *a, **k: pytest.fail("made a push")
    )
    sglang.parallel.attn_tp_size = attn_tp
    sglang.parallel.moe_dense_tp_size = dense_tp
    with caplog.at_level("INFO", logger=collectives.logger.name):
        assert collectives.build(sglang.parallel, slots, [8]) is None
    if why:
        assert f"dp.attn_tp_push not applied: {why}" in caplog.text


def test_the_build_makes_one_push_per_process_and_adds_rows(sglang, monkeypatch):
    from sgl_nvidia_mega.glm5_3.dp import attn_tp

    made = []

    class Push:
        def __init__(self, group, *, fused_rs_norm):
            made.append((group, fused_rs_norm))
            self.built = []

        def build(self, rows):
            self.built.append(list(rows))

    monkeypatch.setattr(attn_tp, "AttnTpPush", Push)
    slots = {"dp.attn_tp_push", "dp.attn_tp_fused_rs_norm"}
    target = collectives.build(sglang.parallel, slots, [8, 16])
    draft = collectives.build(sglang.parallel, slots, range(1, 4))
    assert made == [("attn_tp", True)]
    assert target.push is draft.push and target.fused_rs_norm
    assert target.push.built == [[8, 16], [1, 2, 3]]
    assert not collectives.build(
        sglang.parallel, {"dp.attn_tp_push"}, [8]
    ).fused_rs_norm
