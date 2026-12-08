# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Portions Copyright 2023-2024 SGLang Team (Apache-2.0)
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/srt/models/deepseek_nextn.py (DeepseekModelNextN.forward, DeepseekV3ForCausalLMNextN.forward).
"""The GLM-5.3 NextN draft under DP attention.

``DpDraft`` runs every captured draft-decode and draft-extend step as SGLang's NextN
forward does (embedding, the eh projection of the target's hidden states, the draft's
decoder layer, the final norm, the logits), the decoder layer on the step groups of
``executor.run_layer``: the stock groups, and with ``dp.router_tiny_gemm`` the MoE
router on the tiny GEMM up to ``moe.ROUTER_TINY_GEMM_MAX_ROWS`` rows (``moe.PushMoe``
without a push transport: the draft's MoE dispatch is BF16, which the push does not
carry). At attention TP > 1 the attention group is ``draft_attention.DraftTpAttention``
when a slot of its kernels applies (uk_qpack in draft decode, kmla, the top-k discard).
With ``dp.draft_top1_vocab_shards`` a draft decode takes its top-1 from the LM head's
vocabulary shards (``draft_top1``) through the draft's ``draft_step_fold`` entry. With
every group stock the step is SGLang's bit for bit. Eager draft steps run
SGLang's forward, except the draft graph runners' warm-up runs under the test-only
parity switch (``runtime.parity``), whose stock pass runs the attention copy at
attention TP > 1.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
from sglang.kernels.plugin_kernels.nvidia.spec import Step

from sgl_nvidia_mega.glm5_3.dp.executor import DpProviders, LayerContext, run_layer
from sgl_nvidia_mega.glm5_3.runtime import parity

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    # Step, and the BuiltMegakernel members SGLang reads
    "kernels/plugin_kernels/nvidia/spec.py": (
        "Step",
        "mode",
        "rows",
        "view",
        "widths",
        "summary",
        "plan",
        "forward",
    ),
    "srt/model_executor/forward_batch_info.py": ("forward_mode", "spec_info"),
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "is_draft_extend_v2",
        "is_decode",
        "is_idle",
    ),
    "srt/model_executor/runner_utils/capture_mode.py": ("get_is_capture_mode",),
    "srt/runtime_context.py": ("get_parallel", "get_exec", "get_spec"),
    "srt/arg_groups/fields/*.py": ("speculative_num_draft_tokens", "cuda_graph_config"),
    "srt/model_executor/cuda_graph_config.py": ("decode", "max_bs"),
    "srt/speculative/eagle_info.py": ("EagleDraftExtendInput", "kv_only"),
    "srt/utils/common.py": ("BumpAllocator",),
    "srt/eplb/expert_distribution.py": (
        "get_global_expert_distribution_recorder",
        "disable_this_region",
    ),
    "srt/layers/attention/index_topk_share.py": (
        "IndexTopKShareState",
        "from_mtp_carry",
        "topk_indices",
        "update",
        "publish",
    ),
    # the NextN draft model, whose forward the step copies
    "srt/models/deepseek_nextn.py": (
        "model",
        "embed_input_ids",
        "_project_with_target_hidden",
        "_project_with_target_hidden(forward_batch)",
        "decoder",
        "shared_head",
        "logits_processor",
        "lm_head",
        "residual_batch",
    ),
    # the draft's MoE layer (layer_reasons)
    "srt/models/deepseek_v2.py": (
        "DeepseekV2MoE",
        "mlp",
        "num_fused_shared_experts",
        "_fuse_shared_experts_inside_sbo",
        "is_hash",
    ),
}

# The SGLang function bodies this module copies, by the digest of their code
# (test/unit/test_contract.py pins them)
SGLANG_MIRRORS = {
    "srt/models/deepseek_nextn.py:DeepseekModelNextN.forward": "c779de58258cf814",
    "srt/models/deepseek_nextn.py:DeepseekV3ForCausalLMNextN.forward": (
        "6eb4f3c3f815af1e"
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
    draft_step_fold = None

    def __init__(self, nextn, widths, providers: DpProviders, top1=None) -> None:
        self.nextn = nextn
        self.widths = tuple(widths)
        self.providers = providers
        # draft_top1.DraftTop1, whose folds carry the draft decode's top-1
        self.top1 = top1
        if top1 is not None:
            self.draft_step_fold = top1.fold

    def summary(self) -> str:
        on = "kernels" if self.providers.serves() else "the stock step copy"
        top1 = (
            "; draft decode's top-1 from the LM head's vocabulary shards"
            if self.top1 is not None
            else ""
        )
        return f"NextN draft under DP attention: the captured draft steps on {on}{top1}"

    def plan(self, input_ids, forward_batch, pp_proxy_tensors=None) -> Optional[Step]:
        """A draft step for every captured draft-extend and draft-decode graph (draft
        decode has one row a request, off the width grid: SGLang's dispatch does not
        check widths), decided alike on every rank at capture; under the parity switch
        also the draft graph runners' warm-up runs; else None."""
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )
        from sglang.srt.speculative.eagle_info import EagleDraftExtendInput

        if pp_proxy_tensors is not None:
            return None
        if not torch.cuda.is_current_stream_capturing() and not (
            parity.eager_steps_allowed() and get_is_capture_mode()
        ):
            return None
        rows = int(input_ids.shape[0])
        spec_info = forward_batch.spec_info
        if rows < 1 or (
            isinstance(spec_info, EagleDraftExtendInput) and spec_info.kv_only
        ):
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
        """The covered draft step (``original``: the draft model's own forward, for the
        parity check)."""
        if not torch.cuda.is_current_stream_capturing():
            # plan() covers eager steps only under the test-only parity switch
            return parity.run_draft(
                self, step, original, input_ids, positions, forward_batch
            )
        return self._logits(
            self.providers, input_ids, positions, forward_batch, step.view, self.top1
        )

    def run_stock(self, step: Step, input_ids, positions, forward_batch):
        """The covered step on every step group's stock body (the parity check): at
        attention TP > 1 the draft attention copy, on the step's view."""
        from sgl_nvidia_mega.glm5_3.dp.draft_attention import stock_providers

        return self._logits(
            stock_providers(self.nextn), input_ids, positions, forward_batch, step.view
        )

    @torch.no_grad()
    def _logits(self, providers, input_ids, positions, forward_batch, view, top1=None):
        """``DeepseekV3ForCausalLMNextN.forward`` of a draft step (not a KV-only
        extend), on ``providers``; with ``top1``, a draft decode the worker passed one
        of its folds reduces its top-1 from the LM head's shards."""
        nextn = self.nextn
        hidden = self._hidden(providers, input_ids, positions, forward_batch, view)
        fold = top1.owns(forward_batch) if top1 is not None else None
        if fold is not None:
            return top1.logits(
                nextn.logits_processor,
                input_ids,
                hidden,
                nextn.lm_head,
                forward_batch,
                fold,
            )
        return nextn.logits_processor(input_ids, hidden, nextn.lm_head, forward_batch)

    def _hidden(self, providers, input_ids, positions, forward_batch, view):
        """``DeepseekModelNextN.forward`` on CUDA without input embeddings."""
        from sglang.srt.eplb.expert_distribution import (
            get_global_expert_distribution_recorder,
        )
        from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
        from sglang.srt.utils.common import BumpAllocator

        mm = self.nextn.model
        zero_allocator = BumpAllocator(
            buffer_size=2, dtype=torch.float32, device=input_ids.device
        )
        hidden = mm.embed_input_ids(input_ids, forward_batch)
        if hidden.shape[0] > 0:
            hidden = mm._project_with_target_hidden(hidden, forward_batch=forward_batch)
        step = LayerContext(
            forward_batch=forward_batch,
            positions=positions,
            zero_allocator=zero_allocator,
            view=view,
            owns_residual=providers.hops.owns_residual,
        )
        hidden = providers.hops.start(hidden, step)
        topk_share = IndexTopKShareState.from_mtp_carry(forward_batch)
        with get_global_expert_distribution_recorder().disable_this_region():
            hidden, topk_indices = run_layer(
                providers, mm.decoder, hidden, topk_share.topk_indices, None, step
            )
        hidden = providers.hops.finish(hidden, mm.shared_head.norm, step)
        topk_share.update(topk_indices)
        topk_share.publish()
        return hidden


def layer_reasons(nextn) -> list[str]:
    """This rank's reasons the draft's MoE layer does not take the path ``moe.PushMoe``
    copies (without a push transport)."""
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    moe = nextn.model.decoder.mlp
    if not isinstance(moe, DeepseekV2MoE):
        return []
    why = []
    if moe.num_fused_shared_experts:
        why.append("fused shared experts")
    if moe._fuse_shared_experts_inside_sbo:
        why.append("shared experts inside single-batch overlap")
    if getattr(moe, "is_hash", False):
        why.append("hash routing")
    return [f"the NextN draft's MoE layer: {', '.join(why)}"] if why else []


def build_draft(model, hf_config, ctx) -> DpDraft:
    """The draft's steps: the MoE router on the tiny GEMM with ``dp.router_tiny_gemm``;
    at attention TP > 1 the attention's kernels of the slots that apply
    (``draft_attention.build_draft_attention``); every other group stock; and with
    ``dp.draft_top1_vocab_shards`` the draft decode's top-1 from the LM head's shards
    where ``draft_top1.reasons`` admits it (declined with the reasons logged)."""
    from sglang.srt.runtime_context import get_exec, get_parallel, get_spec

    from sgl_nvidia_mega.glm5_3.dp import draft_top1, moe, router
    from sgl_nvidia_mega.glm5_3.dp.hops import build_hops
    from sgl_nvidia_mega.glm5_3.runtime import SLOTS

    parallel = get_parallel()
    # draft decode runs one row a request and draft extend a request's draft tokens, up
    # to the decode graphs' batch size (off the width grid): every DP group row count up
    # to the widest of them
    max_bs = int(get_exec().graph.cuda_graph_config.decode.max_bs or 1)
    tokens = int(get_spec().speculative_num_draft_tokens or 1)
    group_rows = range(1, max_bs * tokens + 1)
    hops, collectives = build_hops(parallel, SLOTS, group_rows)
    if collectives is not None and parallel.tp_rank == 0:
        logger.info("NVIDIA megakernel: GLM-5.3 draft %s", collectives.summary())
    providers = DpProviders(hops=hops)
    if getattr(hops, "owns_residual", False):
        # attention TP > 1 (hops.TpHops): a draft decode's DP-group rows (one a request)
        # and a draft extend's (a request's draft tokens each)
        from sgl_nvidia_mega.glm5_3.dp.draft_attention import build_draft_attention

        decode_rows = range(1, max_bs + 1)
        attention = build_draft_attention(
            model,
            SLOTS,
            decode_rows=decode_rows,
            extend_rows=[r * tokens for r in decode_rows],
            rank0=parallel.tp_rank == 0,
        )
        if attention is not None:
            providers.attention = attention
    tiny = "dp.router_tiny_gemm" in SLOTS
    mask = router.SLOT in SLOTS
    if tiny and parallel.tp_rank == 0:
        logger.info(
            "NVIDIA megakernel: GLM-5.3 draft %s", moe.router_tiny_gemm_summary()
        )
    if mask:
        # the MoE input: a DP group's rows over the attention TP ranks
        attn_tp = parallel.attn_tp_size
        rows = range(1, -(-(max_bs * tokens) // attn_tp) + 1)
        done = router.build(model, list(rows))
        if get_parallel().tp_rank == 0:
            logger.info("NVIDIA megakernel: GLM-5.3 draft %s", done)
    if tiny or mask:
        providers.mlp = moe.PushMoe(
            None,
            router_rows=moe.ROUTER_TINY_GEMM_MAX_ROWS if tiny else None,
            mask_padded_rows=mask,
        )
    top1 = None
    if draft_top1.SLOT in SLOTS:
        why = draft_top1.reasons(model)
        if not why:
            top1 = draft_top1.build(model)
        if parallel.tp_rank == 0:
            logger.info(
                "NVIDIA megakernel: GLM-5.3 draft %s: %s",
                draft_top1.SLOT,
                "; ".join(why)
                if why
                else "the draft decode reduces its LM-head shard to top-1 keys and "
                "exchanges them instead of all-gathering the logits",
            )
    return DpDraft(model, ctx.widths, providers, top1)
