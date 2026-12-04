# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The GLM-5.3 NextN draft under DP attention: ``DpDraft`` runs every captured
draft-decode and draft-extend step on its stock body, the draft model's own forward
(``original``), so the draft graphs are SGLang's bit for bit. Eager draft steps run
SGLang's forward directly.
"""

from __future__ import annotations

from typing import Optional

import torch
from sglang.kernels.plugin_kernels.nvidia.spec import Step

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    # Step, and the BuiltMegakernel members SGLang reads
    "kernels/plugin_kernels/nvidia/spec.py": (
        "Step",
        "mode",
        "rows",
        "widths",
        "summary",
        "plan",
        "forward",
    ),
    "srt/model_executor/forward_batch_info.py": ("forward_mode",),
    # the NextN draft model's forward, which the stock body calls
    "srt/models/deepseek_nextn.py": ("forward(pp_proxy_tensors)",),
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "is_draft_extend_v2",
        "is_decode",
    ),
}


class DpDraft:
    """One rank's NextN draft steps under DP attention (SGLang's BuiltMegakernel)."""

    draft_sampler = None
    draft_loop = None
    draft_extend = None
    begin_draft_round = None
    graph_variants = None
    speculative_runtime_hooks = None

    def __init__(self, widths) -> None:
        self.widths = tuple(widths)

    def summary(self) -> str:
        return (
            "NextN draft under DP attention: the captured draft steps on the stock body"
        )

    def plan(self, input_ids, forward_batch, pp_proxy_tensors=None) -> Optional[Step]:
        """A draft step for every captured draft-extend and draft-decode graph (draft
        decode has one row a request, off the width grid: SGLang's dispatch does not
        check widths), decided alike on every rank at capture; else None."""
        if pp_proxy_tensors is not None or not torch.cuda.is_current_stream_capturing():
            return None
        rows = int(input_ids.shape[0])
        if rows < 1:
            return None
        mode = forward_batch.forward_mode
        if mode.is_draft_extend_v2():
            return Step(mode="draft_extend", rows=rows)
        if mode.is_decode():
            return Step(mode="draft_decode", rows=rows)
        return None

    def forward(
        self,
        step: Step,
        original,
        input_ids,
        positions,
        forward_batch,
        pp_proxy_tensors=None,
    ):
        """The draft model's own forward (``original``)."""
        return original(input_ids, positions, forward_batch, pp_proxy_tensors)


def build_draft(model, hf_config, ctx) -> DpDraft:
    return DpDraft(ctx.widths)
