# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The GLM-5.3 NextN draft under DP attention: SGLang's own NextN forward with this
package's kernels in its slots.

``DpDraft.plan`` covers every captured draft-decode and draft-extend step (decided alike
on every rank at capture) and returns it with the mode's slot table: the MoE router on
the tiny GEMM (``dp.router_tiny_gemm``; the draft's MoE dispatch is BF16, which the push
all-to-all does not carry) masking the padded rows in its launch
(``dp.router_mask_padded_rows``), the attention-TP push collectives (``dp.collectives``), the
attention's kernels (``dp.attention``: uk_qpack in draft decode, kmla, the top-k
discard), and in a draft decode the worker passed one of this draft's folds the top-1
from the LM head's vocabulary shards (``dp.draft_top1``). ``DpDraft.forward`` runs the
draft model's own forward with the table active. Eager draft steps run SGLang's forward
with no slot.
"""

from __future__ import annotations

import functools
import logging
from typing import Optional

import torch
from sglang.kernels.plugin_kernels.megakernel.spec import Step

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    # Step, MegakernelSlots, and the BuiltMegakernel members SGLang reads
    "kernels/plugin_kernels/megakernel/spec.py": (
        "Step",
        "MegakernelSlots",
        "mode",
        "rows",
        "slots",
        "lm_head_vocab_reduce",
        "summary",
        "plan",
        "forward",
    ),
    "srt/model_executor/forward_batch_info.py": ("forward_mode", "spec_info"),
    "srt/model_executor/forward_mode.py": ("is_draft_extend_v2", "is_decode"),
    "srt/runtime_context.py": (
        "get_parallel",
        "get_exec",
        "get_spec",
        "tp_rank",
        '"attn_tp_size"',
    ),
    "srt/arg_groups/fields/*.py": ("speculative_num_draft_tokens", "cuda_graph_config"),
    "srt/model_executor/cuda_graph_config.py": ("decode", "max_bs"),
    "srt/speculative/eagle_info.py": ("EagleDraftExtendInput", "kv_only"),
}


class DpDraft:
    """One rank's NextN draft steps under DP attention (SGLang's BuiltMegakernel):
    ``decode`` / ``extend``: the ``MegakernelSlots`` of a draft decode / extend, or None;
    ``top1``: the draft decode's top-1 from the LM head's shards (``draft_top1``), or
    None."""

    draft_sampler = None
    draft_loop = None
    draft_extend = None
    begin_draft_round = None
    graph_variants = None
    speculative_runtime_hooks = None
    draft_step_fold = None

    def __init__(self, widths, *, decode, extend, top1=None, summary: str) -> None:
        self.widths = tuple(widths)
        self.decode = decode
        self.extend = extend
        self.top1 = top1
        self._summary = summary
        # id(fold) -> the draft decode's table with that fold's top-1 reduce
        self._fold_slots: dict = {}
        if top1 is not None:
            self.draft_step_fold = top1.fold

    def summary(self) -> str:
        return self._summary

    def plan(self, input_ids, forward_batch, pp_proxy_tensors=None) -> Optional[Step]:
        """A draft step with its slots for every captured draft-extend and draft-decode
        graph (draft decode has one row a request, off the width grid: SGLang's dispatch
        does not check widths), decided alike on every rank at capture; else None."""
        from sglang.srt.speculative.eagle_info import EagleDraftExtendInput

        if pp_proxy_tensors is not None or not torch.cuda.is_current_stream_capturing():
            return None
        rows = int(input_ids.shape[0])
        spec_info = forward_batch.spec_info
        if rows < 1 or (
            isinstance(spec_info, EagleDraftExtendInput) and spec_info.kv_only
        ):
            return None
        mode = forward_batch.forward_mode
        if mode.is_draft_extend_v2():
            slots = self.extend
            name = "draft_extend"
        elif mode.is_decode():
            fold = self.top1.owns(forward_batch) if self.top1 is not None else None
            slots = self.decode if fold is None else self._with_top1(fold)
            name = "draft_decode"
        else:
            return None
        if slots is None:
            return None
        return Step(mode=name, rows=rows, slots=slots)

    def _with_top1(self, fold):
        """The draft decode's table with the top-1 reduce of ``fold``'s graph (one table
        per fold, made at its graph's capture)."""
        import msgspec
        from sglang.kernels.plugin_kernels.megakernel.spec import MegakernelSlots

        slots = self._fold_slots.get(id(fold))
        if slots is None:
            reduce = functools.partial(self.top1.reduce, fold=fold)
            slots = (
                MegakernelSlots(lm_head_vocab_reduce=reduce)
                if self.decode is None
                else msgspec.structs.replace(self.decode, lm_head_vocab_reduce=reduce)
            )
            self._fold_slots[id(fold)] = slots
        return slots

    def forward(self, step: Step, original, *args, **kwargs):
        """The covered draft step: the draft model's own forward (``original``, bound),
        with ``step.slots`` active."""
        return original(*args, **kwargs)


def build_draft(model, hf_config, ctx) -> DpDraft:
    """The draft's steps: the slots of ``runtime.SLOTS`` that its setup takes, each
    built for the draft's row counts before the KV cache is sized (each one not applied
    is logged), and with ``dp.draft_top1_vocab_shards`` the draft decode's top-1 from the
    LM head's shards where ``draft_top1.reasons`` admits it."""
    from sglang.srt.runtime_context import get_exec, get_parallel, get_spec

    from sgl_nvidia_mega.glm5_3 import dp
    from sgl_nvidia_mega.glm5_3.dp import attention, collectives, draft_top1, moe
    from sgl_nvidia_mega.glm5_3.dp.slots import table
    from sgl_nvidia_mega.glm5_3.runtime import SLOTS

    parallel = get_parallel()
    rank0 = parallel.tp_rank == 0
    # draft decode runs one row a request and draft extend a request's draft tokens, up
    # to the decode graphs' batch size (off the width grid): every DP group row count up
    # to the widest of them
    max_bs = int(get_exec().graph.cuda_graph_config.decode.max_bs or 1)
    tokens = int(get_spec().speculative_num_draft_tokens or 1)
    decode_rows = range(1, max_bs + 1)
    extend_rows = [r * tokens for r in decode_rows]
    common = {}
    if "dp.router_tiny_gemm" in SLOTS:
        common["router_tiny_gemm_max_rows"] = moe.ROUTER_TINY_GEMM_MAX_ROWS
        if rank0:
            logger.info(
                "NVIDIA megakernel: GLM-5.3 draft %s", moe.router_tiny_gemm_summary()
            )
    if dp.router_mask(
        model, dp.moe_rows(range(1, max_bs * tokens + 1), parallel.attn_tp_size), rank0
    ):
        common["moe_router_masks_padded_rows"] = True
    push = collectives.build(parallel, SLOTS, range(1, max_bs * tokens + 1))
    if push is not None:
        common["attn_tp_collectives"] = push
        if rank0:
            logger.info("NVIDIA megakernel: GLM-5.3 draft %s", push.push.summary())
    topk = attention.build_topk_discard(SLOTS)
    if topk is not None:
        common["topk_v2_paged_kernel"] = topk
    kmla = attention.build_kmla(
        model,
        SLOTS,
        sorted(set(decode_rows) | set(extend_rows)),
        modes=("draft_decode", "draft_extend"),
        role="draft",
    )
    if kmla is not None:
        common["sparse_mla_decode"] = kmla
    uk = attention.build_uk_qpack(model, SLOTS, decode_rows, role="draft decode")
    top1 = None
    if draft_top1.SLOT in SLOTS:
        why = draft_top1.reasons(model)
        if not why:
            top1 = draft_top1.build(model)
        if rank0:
            logger.info(
                "NVIDIA megakernel: GLM-5.3 draft %s: %s",
                draft_top1.SLOT,
                "; ".join(why)
                if why
                else "the draft decode reduces its LM-head shard to top-1 keys and "
                "exchanges them instead of all-gathering the logits",
            )
    decode = table(**common, mla_query_kv_write=uk)
    extend = table(**common)
    on = [s for s, t in (("decode", decode), ("extend", extend)) if t is not None]
    summary = "NextN draft under DP attention: " + (
        f"the captured draft {' and '.join(on)} steps on their slots"
        if on
        else "SGLang's forward"
    )
    if top1 is not None:
        summary += "; draft decode's top-1 from the LM head's vocabulary shards"
    return DpDraft(ctx.widths, decode=decode, extend=extend, top1=top1, summary=summary)
