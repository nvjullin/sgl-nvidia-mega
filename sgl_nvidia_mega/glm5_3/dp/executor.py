# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The GLM-5.3 target's verify step under DP attention: SGLang's own forward with this
package's kernels in its slots.

``DpVerify.plan`` covers a target-verify forward of a built width that SGLang captures
(or runs eagerly as the decode graph runner's warm-up before a capture, which every
rank runs alike), decided from host state every rank shares, and returns it with the
width's slot table (``MegakernelSlots``) on ``Step.slots``. SGLang activates the table
for exactly that forward, and ``DpVerify.forward`` runs the model's own forward: SGLang
calls the kernels at their named points (``dp.slots``). Every other forward is handed
back (SGLang's forward runs it with no slot). With no slot built, no step is covered.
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
        "slots",
        "widths",
        "summary",
        "plan",
        "forward",
    ),
    "srt/model_executor/forward_batch_info.py": ("forward_mode", "can_run_tbo"),
    "srt/model_executor/forward_mode.py": ("is_target_verify",),
    "srt/model_executor/runner_utils/capture_mode.py": ("get_is_capture_mode",),
}


class DpVerify:
    """One rank's verify steps under DP attention (SGLang's BuiltMegakernel).
    ``slots``: the ``MegakernelSlots`` of every built width, or None (no slot built)."""

    # the target offers no speculative entries or graph variants (BuiltMegakernel)
    draft_sampler = None
    draft_loop = None
    draft_extend = None
    begin_draft_round = None
    graph_variants = None
    speculative_runtime_hooks = None

    def __init__(self, slots, *, widths, summary: str) -> None:
        self.slots = slots
        self.widths = tuple(sorted(widths))
        self._summary = summary

    def summary(self) -> str:
        return self._summary

    def plan(
        self, input_ids, forward_batch, input_embeds=None, pp_proxy_tensors=None
    ) -> Optional[Step]:
        """The step with its slots if this forward is covered, else None (SGLang's
        forward runs it with no slot)."""
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        rows = int(input_ids.shape[0])
        # two-batch overlap would interleave two rounds on the push all-to-all, which
        # serves one round at a time (the spec refuses it; a step is never covered)
        if (
            self.slots is None
            or rows not in self.widths
            or not forward_batch.forward_mode.is_target_verify()
            or getattr(forward_batch, "can_run_tbo", False)
        ):
            return None
        # A captured step, or one of the decode graph runner's eager warm-up runs before
        # each capture, alike on every rank.
        if torch.cuda.is_current_stream_capturing() or get_is_capture_mode():
            return Step(mode="target_verify", rows=rows, slots=self.slots)
        return None

    def forward(self, step: Step, original, *args, **kwargs):
        """The covered step: the model's own forward (``original``, bound), with
        ``step.slots`` active."""
        return original(*args, **kwargs)
