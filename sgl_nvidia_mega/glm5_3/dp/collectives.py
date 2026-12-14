# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The attention-TP collectives of a DP-attention step's layer boundaries on the push
kernels (``MegakernelSlots.attn_tp_collectives``).

At attention TP > 1 SGLang's layer boundaries all-gather each attention's input over the
attention-TP group and reduce-scatter its output onto each rank's slice of the rows.
``AttnTpSlot`` runs them on ``dp.attn_tp.AttnTpPush`` (slot ``dp.attn_tp_push``): a
gather is a copy; the push reduce-scatter sums the group's partials in rank order. With
``fused_rs_norm`` (slot ``dp.attn_tp_fused_rs_norm``) the MLP input's reduce-scatter,
residual add and RMSNorm run as one kernel: its residual equals the separate steps',
its normed output may differ in the last bits (the sum of squares is reduced in
another order). Each call declines, before any communication, a row count the build
did not cover or a tensor the kernels cannot take (``AttnTpPush``'s checks); SGLang's
collective then runs.
"""

from __future__ import annotations

import functools
import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/runtime_context.py": (
        "get_parallel",
        '"attn_tp_group"',
        '"attn_tp_size"',
        '"attn_tp_rank"',
        '"tp_rank"',
    ),
    "srt/arg_groups/fields/*.py": ("moe_dense_tp_size",),
}

# The attention-TP push collectives of this process (one per attention-TP group: the
# target and the NextN draft share its workspace and phase word), made by the first build
# that asks for them.
_PUSH = {}


@functools.cache
def _log_once(message: str) -> None:
    from sglang.srt.runtime_context import get_parallel

    if get_parallel().tp_rank == 0:
        logger.info("NVIDIA megakernel: GLM-5.3 " + message)


class AttnTpSlot:
    """SGLang's ``AttnTpCollectives`` on the attention-TP push collectives ``push``
    (``dp.attn_tp.AttnTpPush``); ``fused_rs_norm``: the MLP input's reduce-scatter,
    residual add and RMSNorm in one kernel."""

    def __init__(self, push, *, fused_rs_norm: bool) -> None:
        self.push = push
        self.fused_rs_norm = fused_rs_norm

    def _serves(self, rows: int, what: str) -> bool:
        if self.push.serves(rows):
            return True
        _log_once(f"dp.attn_tp_push: {rows} group rows run SGLang's {what}")
        return False

    def all_gather(self, out: torch.Tensor, x: torch.Tensor) -> Optional[torch.Tensor]:
        """Gather this rank's slice ``x`` into ``out`` in rank order, or None."""
        if not self._serves(out.shape[0], "all-gather"):
            return None
        return out if self.push.all_gather(out, x) else None

    def reduce_scatter(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """The sum of the group's partials of ``x`` on this rank's slice, written into
        the slice's view of ``x`` (as SGLang's reduce-scatter writes it), or None."""
        from sglang.srt.runtime_context import get_parallel

        if not self._serves(x.shape[0], "reduce-scatter"):
            return None
        parallel = get_parallel()
        local = x.tensor_split(parallel.attn_tp_size)[parallel.attn_tp_rank]
        return local if self.push.reduce_scatter(local, x) else None

    def reduce_scatter_add_norm(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm: torch.nn.Module,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """(input, residual) of the MLP on this rank's slice in one kernel, or None."""
        if not self.fused_rs_norm or residual is None:
            return None
        if not self._serves(hidden_states.shape[0], "reduce-scatter + add + norm"):
            return None
        return self.push.reduce_scatter_add_rmsnorm(hidden_states, residual, norm)


def tp_reason(parallel) -> Optional[str]:
    """Why the push collectives do not serve this setup's boundaries (None if they do):
    attention TP > 1, the dense layers' MLP on each rank's slice."""
    if parallel.attn_tp_size == 1:
        return "attention TP 1"
    if parallel.moe_dense_tp_size != 1:
        return (
            f"the dense layers' MLP runs at TP {parallel.moe_dense_tp_size} over the "
            "DP-gathered rows (served at moe_dense_tp_size 1)"
        )
    return None


def build(parallel, slots, rows, **flags) -> Optional[AttnTpSlot]:
    """The boundary collectives a build serves the group row counts ``rows`` with, or
    None (SGLang's): with slot ``dp.attn_tp_push`` where ``tp_reason`` admits the setup.
    The process's ``AttnTpPush`` is made on first use with ``flags`` (its constructor's
    push GEMMs; a collective: it requests the group's workspace) and built for ``rows``
    (each call adds its rows; later calls' flags are ignored)."""
    if "dp.attn_tp_push" not in slots:
        return None
    from sgl_nvidia_mega.glm5_3.dp.attn_tp import AttnTpPush

    why = tp_reason(parallel)
    if why is not None:
        _log_once(f"dp.attn_tp_push not applied: {why}")
        return None
    fused = "dp.attn_tp_fused_rs_norm" in slots
    push = _PUSH.get("attn_tp")
    if push is None:
        push = _PUSH["attn_tp"] = AttnTpPush(
            parallel.attn_tp_group, fused_rs_norm=fused, **flags
        )
    push.build(rows)
    return AttnTpSlot(push, fused_rs_norm=fused)
