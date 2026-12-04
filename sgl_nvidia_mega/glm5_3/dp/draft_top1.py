# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Portions Copyright 2023-2024 SGLang Team (Apache-2.0)
# Adapted from SGLang (Apache-2.0, SGLang Team): python/sglang/srt/layers/logits_processor.py
# (LogitsProcessor.forward, LogitsProcessor._get_logits).
"""The NextN draft's top-1 from LM-head vocabulary shards under DP attention (slot
``dp.draft_top1_vocab_shards``).

SGLang's logits processor gives a draft-decode step the ``[rows, V]`` logits of its own
rows: every rank computes its vocabulary shard of the LM head for every DP rank's rows,
all-gathers the shards over TP, and scatters each DP rank's rows back, only for the EAGLE
worker to take each row's top-1 (``draft_topk1_postprocess``). Here each rank reduces its
shard to one key per row and column range (``sm103/draft/top1_keys.py``), SGLang's
``reduce_sharded_token_keys`` exchanges the keys over TP, and the step's own rows' tokens
reach the worker through the draft's ``draft_step_fold`` entry: the fold's ``finalize``
writes them where ``draft_topk1_postprocess`` writes its argmax. The step's
``next_token_logits`` is then this rank's shard of every DP rank's rows
(``next_token_logits_vocab_shard`` says so); with a fold the worker reads it only in its
debug probes.

The worker passes the fold to a top-1 greedy chain only (no draft probabilities,
logprobs, token map or input embeddings); a step whose fold it withheld, an eager step
and the parity check's stock pass keep SGLang's gathered logits, and the fold's
``finalize`` then runs ``draft_topk1_postprocess`` on them. Draft extend keeps the
gathered logits.

Numerics: the token is ``draft_topk1_postprocess``'s on the gathered logits, bit for bit:
the keys order the FP32 values with the lowest token id winning ties, -0.0 tying +0.0,
and a NaN logit scoring -1e30.

The key exchange is SGLang's (``sharded_verify``): one LL multimem launch up to its
``_LL_MAX_ROWS`` rows (a power-of-two TP group of at most 16 ranks), a multimem
all-gather up to ``_MC_MAX_ROWS``, else NCCL. Their symmetric buffers are built by the
first eager exchange of each; ``build`` makes those exchanges, on every rank, for the
row counts the draft's graphs reach. Its wait is SGLang's, as is the logits all-gather
it replaces (SGLang's multimem all-gather, with no deadline), the same as the SGLang
collectives the stock step bodies run: the LL exchange traps after SGLang's own bound,
the multimem all-gather and NCCL have none. This package's wait bound
(``dp.WAIT_TIMEOUT_NS``) is that of its own kernels' waits.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

SLOT = "dp.draft_top1_vocab_shards"

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    # the draft entry SGLang calls before capturing each top-1 draft graph
    "kernels/plugin_kernels/nvidia/spec.py": ('"draft_step_fold"',),
    "srt/model_executor/forward_batch_info.py": ("draft_step_fold", "forward_mode"),
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "is_decode",
    ),
    "srt/runtime_context.py": (
        "get_parallel",
        "get_spec",
        "get_exec",
        "get_forward",
        "LoRABatchLayout",
        "TP_GLOBAL",
        "scoped",
        '"tp_group"',
        '"attn_dp_size"',
    ),
    "srt/arg_groups/fields/*.py": (
        "speculative_eagle_topk",
        "speculative_use_rejection_sampling",
        "speculative_num_steps",
        "cuda_graph_config",
    ),
    "srt/environ.py": ("envs", "SGLANG_ENABLE_ASYNC_ASSERT"),
    "srt/layers/layernorm_sp.py": ("maybe_exit_gather",),
    "srt/layers/logits_processor.py": (
        "layernorm_sp",
        "LogitsMetadata",
        "from_forward_batch",
        "LogitsProcessorOutput",
        "next_token_logits",
        "next_token_logits_vocab_shard",
        "hidden_states",
        "last_hidden_states",
        "mm_input_embeds",
        "extend_return_logprob",
        "get_in_autotune_dummy_run",
        "_get_pruned_states",
        "_get_hidden_states_to_store",
        "_get_last_hidden_states_to_store",
        "_gather_dp_attn_hidden_states",
        "_compute_lm_head",
        "_scatter_dp_attn_logits",
        "do_tensor_parallel_all_gather_dp_attn",
        "use_attn_tp_group",
        "final_logit_softcapping",
        "expected_aux_hidden_states",
        "beam_trie_output_head",
        "logit_scale",
        "vocab_size",
    ),
    # the NextN model's HF config, for the probe row's width (build)
    "srt/models/deepseek_nextn.py": ("config",),
    "srt/layers/vocab_parallel_embedding.py": (
        "VocabParallelEmbedding",
        "shard_indices",
        "org_vocab_start_index",
        "num_org_elements",
        "num_added_elements_padded",
        "weight",
    ),
    "srt/speculative/sharded_verify.py": (
        "VocabShard",
        "key_splits",
        "reduce_sharded_token_keys",
        "_LL_MAX_ROWS",
    ),
    "kernels/ops/speculative/topk1.py": ("draft_topk1_postprocess",),
}

# The SGLang code this module and its kernels copy, by the digest of their code
# (test/unit/test_contract.py pins them): the logits processor's decode path up to the
# TP gather, the keys and their floor, and the postprocess whose writes the fold makes
SGLANG_MIRRORS = {
    "srt/layers/logits_processor.py:LogitsProcessor.forward": "f1604e7bcf4cd8fa",
    "srt/layers/logits_processor.py:LogitsProcessor._get_logits": (
        "835923a6dc3f1a84",
        # SGLang main: a target-verify-only LM head, and a logit scale of 1.0 skips its
        # multiply (the same values); the draft decode takes the same branch
        "4eaae8f154f3849c",
    ),
    "srt/speculative/sharded_verify.py:_shard_key_kernel": "d5cea997e9490911",
    "kernels/ops/speculative/topk1.py:_draft_topk1_partial_argmax_kernel": (
        "621be715e83fab14"
    ),
    "kernels/ops/speculative/topk1.py:_draft_topk1_finalize_kernel": (
        "37fddfdaeecacb74"
    ),
}


class Top1Fold:
    """The ``draft_step_fold`` of one captured top-1 draft graph. A draft-decode step's
    forward leaves its rows' tokens in ``tokens`` (``DraftTop1.logits``); ``finalize``
    writes them, or runs ``draft_topk1_postprocess`` on the step's logits when the
    forward kept SGLang's gathered logits."""

    def __init__(self, owner: DraftTop1) -> None:
        self.owner = owner
        self.tokens: Optional[torch.Tensor] = None

    def finalize(self, logits, positions, draft_tokens, column, mrope_positions=None):
        """``(topk_p, topk_index)`` of the step, its token in ``draft_tokens[:, column]``
        and the positions (and M-RoPE positions, when given) advanced by one."""
        tokens, self.tokens = self.tokens, None
        if tokens is None:
            from sglang.kernels.ops.speculative.topk1 import draft_topk1_postprocess

            out = draft_topk1_postprocess(logits, positions, draft_tokens, column)
        else:
            from sgl_nvidia_mega.glm5_3.sm103.draft.top1_keys import token_finalize

            out = token_finalize(tokens, positions, draft_tokens, column)
        if mrope_positions is not None:
            mrope_positions.add_(1)
        return out


class DraftTop1:
    """One rank's top-1 reduction of the draft's LM-head shard."""

    def __init__(self, start: int, valid: int, vocab_size: int, splits: int) -> None:
        self.start = start
        self.valid = valid
        self.vocab_size = vocab_size
        self.splits = splits

    def fold(self, *, batch_size: int, num_steps: int) -> Top1Fold:
        """SGLang's ``draft_step_fold`` entry: a fold for each captured top-1 draft graph."""
        return Top1Fold(self)

    def owns(self, forward_batch) -> Optional[Top1Fold]:
        """The step's fold when this rank reduces the step's top-1 (a draft decode the
        worker passed one of this draft's folds), else None; host state only."""
        fold = getattr(forward_batch, "draft_step_fold", None)
        if not isinstance(fold, Top1Fold) or fold.owner is not self:
            return None
        if not forward_batch.forward_mode.is_decode():
            return None
        return fold

    def logits(self, processor, input_ids, hidden_states, lm_head, forward_batch, fold):
        """``processor(input_ids, hidden_states, lm_head, forward_batch)`` of a draft
        decode with the vocabulary gather replaced by the top-1 key exchange; the
        tokens of the step's rows go to ``fold``."""
        from sglang.srt.layers import layernorm_sp
        from sglang.srt.layers.logits_processor import (
            LogitsMetadata,
            LogitsProcessorOutput,
            get_in_autotune_dummy_run,
        )
        from sglang.srt.runtime_context import (
            LoRABatchLayout,
            get_forward,
            get_parallel,
        )
        from sglang.srt.speculative.sharded_verify import (
            VocabShard,
            reduce_sharded_token_keys,
        )

        from sgl_nvidia_mega.glm5_3.sm103.draft.top1_keys import shard_keys

        if get_in_autotune_dummy_run() or processor.beam_trie_output_head is not None:
            return processor(input_ids, hidden_states, lm_head, forward_batch)
        meta = LogitsMetadata.from_forward_batch(forward_batch)
        hidden_states, _ = layernorm_sp.maybe_exit_gather(
            hidden_states=hidden_states,
            hidden_states_before_norm=None,
            input_ids=input_ids,
            forward_mode=meta.forward_mode,
        )
        pruned, pruned_before_norm, aux_pruned, sample_indices, _, _ = (
            processor._get_pruned_states(hidden_states, None, None, meta)
        )
        to_store = processor._get_hidden_states_to_store(
            hidden_states,
            None,
            None,
            pruned,
            pruned_before_norm,
            aux_pruned,
            sample_indices,
            meta,
        )
        last_to_store = processor._get_last_hidden_states_to_store(
            hidden_states, None, meta
        )
        del hidden_states
        # _get_logits up to the TP gather (do_tensor_parallel_all_gather_dp_attn: build)
        gathered, local = processor._gather_dp_attn_hidden_states(pruned, meta)
        with get_forward().scoped(lora_batch_layout=LoRABatchLayout.TP_GLOBAL):
            logits = processor._compute_lm_head(gathered, lm_head, None)
        if processor.logit_scale is not None:
            logits.mul_(processor.logit_scale)
        keys = shard_keys(logits, self.start, self.valid, self.vocab_size, self.splits)
        tokens = reduce_sharded_token_keys(
            keys, get_parallel().tp_group, splits=self.splits
        )
        tokens = processor._scatter_dp_attn_logits(tokens.view(-1, 1), local, meta)
        tokens = tokens.view(-1)
        if sample_indices is not None:
            tokens = tokens[sample_indices]
        fold.tokens = tokens.contiguous()
        return LogitsProcessorOutput(
            next_token_logits=logits,
            next_token_logits_vocab_shard=VocabShard(
                start=self.start, valid=self.valid, vocab_size=self.vocab_size
            ),
            hidden_states=to_store,
            last_hidden_states=last_to_store,
            mm_input_embeds=meta.mm_input_embeds,
        )


def reasons(nextn) -> list[str]:
    """Why this server's draft decode cannot take its top-1 from the LM-head shards
    (configuration and the loaded draft only, alike on every rank), or []."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from sglang.srt.runtime_context import get_spec

    spec = get_spec()
    lp, lm_head = nextn.logits_processor, nextn.lm_head
    why = []
    topk = int(spec.speculative_eagle_topk or 1)
    if topk != 1:
        why.append(f"EAGLE top-k {topk}")
    if spec.speculative_use_rejection_sampling:
        why.append("rejection sampling reads the draft distribution")
    if lp.use_attn_tp_group:
        why.append("the DP LM head")
    elif not lp.do_tensor_parallel_all_gather_dp_attn:
        why.append("no vocabulary-parallel LM head under DP attention")
    if lp.final_logit_softcapping is not None:
        why.append("final logit softcapping")
    if lp.expected_aux_hidden_states is not None:
        why.append("aux hidden-state capture")
    if not isinstance(lm_head, VocabParallelEmbedding) or hasattr(lm_head, "set_lora"):
        why.append(f"LM head {type(lm_head).__name__}")
    elif lm_head.shard_indices.num_added_elements_padded:
        why.append("an added vocabulary")
    if envs.SGLANG_ENABLE_ASYNC_ASSERT.get():
        why.append(
            "SGLANG_ENABLE_ASYNC_ASSERT (the draft step's bounds probe reads the gathered "
            "logits' width)"
        )
    return why


def build(nextn) -> DraftTop1:
    """The rank's shard reduction for ``nextn``, which ``reasons`` admits: compiles both
    kernels, and makes SGLang's key exchange build its buffers in an eager exchange on
    every rank at each row bound the draft's graphs reach."""
    from sglang.srt.runtime_context import get_exec, get_parallel, get_spec
    from sglang.srt.speculative.sharded_verify import (
        _LL_MAX_ROWS,
        key_splits,
        reduce_sharded_token_keys,
    )

    from sgl_nvidia_mega.glm5_3.sm103.draft.top1_keys import (
        shard_keys,
        token_finalize,
    )

    processor, lm_head = nextn.logits_processor, nextn.lm_head
    indices = lm_head.shard_indices
    device = lm_head.weight.device
    # the LM head's output width and dtype, which the kernels specialize on, from one
    # hidden-state row: the draft's hidden size in the model's dtype (the spec admits
    # bfloat16 only). Not the weight's shape and dtype: a quantized LM head (NVFP4)
    # stores packed uint8 at half the width.
    probe = processor._compute_lm_head(
        torch.zeros((1, nextn.config.hidden_size), dtype=torch.bfloat16, device=device),
        lm_head,
        None,
    )
    width = int(probe.shape[-1])
    top1 = DraftTop1(
        start=int(indices.org_vocab_start_index),
        valid=int(indices.num_org_elements),
        vocab_size=int(processor.vocab_size),
        splits=key_splits(width),
    )
    parallel = get_parallel()
    # a draft decode's rows over every DP rank: one a request, up to the decode graphs'
    # batch size on each; the exchange builds its LL buffer at the first row count and
    # its multimem all-gather past the LL's bound
    max_bs = int(get_exec().graph.cuda_graph_config.decode.max_bs or 1)
    most = max_bs * int(parallel.attn_dp_size)
    for rows in (1, _LL_MAX_ROWS + 1):
        if rows > most:
            break
        logits = torch.zeros((rows, width), dtype=probe.dtype, device=device)
        keys = shard_keys(logits, top1.start, top1.valid, top1.vocab_size, top1.splits)
        reduce_sharded_token_keys(keys, parallel.tp_group, splits=top1.splits)
    steps = int(get_spec().speculative_num_steps or 1)
    tokens = torch.zeros(1, dtype=torch.int64, device=device)
    positions = torch.zeros(1, dtype=torch.int64, device=device)
    draft_tokens = torch.zeros((1, max(steps, 2)), dtype=torch.int64, device=device)
    for column in range(1, max(steps, 2)):
        token_finalize(tokens, positions, draft_tokens, column)
    torch.cuda.synchronize(device)
    return top1
