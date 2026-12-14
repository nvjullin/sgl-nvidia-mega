# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The NextN draft's top-1 from LM-head vocabulary shards under DP attention (slot
``dp.draft_top1_vocab_shards``).

SGLang's logits processor gives a draft-decode step the ``[rows, V]`` logits of its own
rows: every rank computes its vocabulary shard of the LM head for every DP rank's rows,
all-gathers the shards over TP, and scatters each DP rank's rows back, only for the EAGLE
worker to take each row's top-1 (``draft_topk1_postprocess``). Here SGLang's
``lm_head_vocab_reduce`` slot hands this rank's shard to ``DraftTop1.reduce``, which
reduces it to one key per row and column range (SGLang's ``shard_keys`` with the draft
top-1's NaN score), exchanges the keys over TP (SGLang's ``reduce_sharded_token_keys``),
and keeps the step's own rows' tokens on the step's fold: the draft's
``draft_step_fold`` entry, whose ``finalize`` writes them where
``draft_topk1_postprocess`` writes its argmax (SGLang's
``draft_topk1_finalize_tokens``). The step's ``next_token_logits`` is then this rank's
shard of every DP rank's rows (``next_token_logits_layout`` says so); with a fold the
worker reads it only in its debug probes.

The worker passes the fold to a top-1 greedy chain only (no draft probabilities,
logprobs, token map or input embeddings); a step whose fold it withheld, an eager step,
and a step where SGLang keeps the gather (it offers the slot on a decode step with a
vocabulary-parallel LM head under DP attention only) keep SGLang's gathered logits, and
the fold's ``finalize`` then runs ``draft_topk1_postprocess`` on them. Draft extend
keeps the gathered logits.

Numerics: the token is ``draft_topk1_postprocess``'s on the gathered logits, bit for bit:
the keys order the FP32 values with the lowest token id winning ties, -0.0 tying +0.0,
and a NaN logit scoring ``DRAFT_TOPK1_NAN_SCORE``.

The key exchange is SGLang's (``sharded_verify``): one LL multimem launch up to its
``_LL_MAX_ROWS`` rows (a power-of-two TP group of at most 16 ranks), a multimem
all-gather up to ``_MC_MAX_ROWS``, else NCCL. Their symmetric buffers are built by the
first eager exchange of each; ``build`` makes those exchanges, on every rank, for the
row counts the draft's graphs reach. Its wait is SGLang's, as is the logits all-gather
it replaces.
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
    "srt/model_executor/forward_mode.py": ("is_decode",),
    "srt/runtime_context.py": ("get_parallel", "get_spec", "get_exec", '"tp_group"'),
    "srt/arg_groups/fields/*.py": (
        "attn_dp_size",
        "speculative_eagle_topk",
        "speculative_use_rejection_sampling",
        "speculative_num_steps",
        "cuda_graph_config",
    ),
    "srt/environ.py": ("envs", "SGLANG_ENABLE_ASYNC_ASSERT"),
    # the LM head's output width and dtype, from one probe row (build)
    "srt/layers/logits_processor.py": ("_compute_lm_head", "vocab_size"),
    "srt/models/deepseek_nextn.py": ("config", "logits_processor", "lm_head"),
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
        "shard_keys",
        "shard_keys(nan_score)",
        "key_splits",
        "reduce_sharded_token_keys",
        "_LL_MAX_ROWS",
    ),
    "kernels/ops/speculative/topk1.py": (
        "DRAFT_TOPK1_NAN_SCORE",
        "draft_topk1_postprocess",
        "draft_topk1_finalize_tokens",
    ),
}


class Top1Fold:
    """The ``draft_step_fold`` of one captured top-1 draft graph. A draft-decode step's
    forward leaves its rows' tokens in ``tokens`` (``DraftTop1.reduce``); ``finalize``
    writes them, or runs ``draft_topk1_postprocess`` on the step's logits when the
    forward kept SGLang's gathered logits."""

    def __init__(self, owner: DraftTop1) -> None:
        self.owner = owner
        self.tokens: Optional[torch.Tensor] = None

    def finalize(self, logits, positions, draft_tokens, column, mrope_positions=None):
        """``(topk_p, topk_index)`` of the step, its token in ``draft_tokens[:, column]``
        and the positions (and M-RoPE positions, when given) advanced by one."""
        from sglang.kernels.ops.speculative.topk1 import (
            draft_topk1_finalize_tokens,
            draft_topk1_postprocess,
        )

        tokens, self.tokens = self.tokens, None
        if tokens is None:
            out = draft_topk1_postprocess(logits, positions, draft_tokens, column)
        else:
            out = draft_topk1_finalize_tokens(tokens, positions, draft_tokens, column)
        if mrope_positions is not None:
            mrope_positions.add_(1)
        return out


class DraftTop1:
    """One rank's top-1 reduction of the draft's LM-head shard ``shard`` (a
    ``VocabShard``) over ``splits`` key ranges per row."""

    def __init__(self, shard, splits: int) -> None:
        self.shard = shard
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

    def reduce(self, logits, *, scatter, sample_indices, fold: Top1Fold):
        """``MegakernelSlots.lm_head_vocab_reduce`` of a step whose fold is ``fold``:
        ``logits`` is this rank's vocabulary shard of every DP rank's rows; the step's
        rows' tokens go to ``fold`` and the shard is returned."""
        from sglang.kernels.ops.speculative.topk1 import DRAFT_TOPK1_NAN_SCORE
        from sglang.srt.runtime_context import get_parallel
        from sglang.srt.speculative.sharded_verify import (
            reduce_sharded_token_keys,
            shard_keys,
        )

        keys = shard_keys(
            logits, self.shard, self.splits, nan_score=DRAFT_TOPK1_NAN_SCORE.value
        )
        tokens = reduce_sharded_token_keys(
            keys, get_parallel().tp_group, splits=self.splits
        )
        tokens = scatter(tokens.view(-1, 1)).view(-1)
        if sample_indices is not None:
            tokens = tokens[sample_indices]
        fold.tokens = tokens.contiguous()
        return self.shard


def reasons(nextn) -> list[str]:
    """Why this server's draft decode cannot take its top-1 from the LM-head shards
    (configuration and the loaded draft only, alike on every rank), or []."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from sglang.srt.runtime_context import get_spec

    spec = get_spec()
    lm_head = nextn.lm_head
    why = []
    topk = int(spec.speculative_eagle_topk or 1)
    if topk != 1:
        why.append(f"EAGLE top-k {topk}")
    if spec.speculative_use_rejection_sampling:
        why.append("rejection sampling reads the draft distribution")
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
    """The rank's shard reduction for ``nextn``, which ``reasons`` admits: compiles the
    key and finalize kernels, and makes SGLang's key exchange build its buffers in an
    eager exchange on every rank at each row bound the draft's graphs reach."""
    from sglang.kernels.ops.speculative.topk1 import (
        DRAFT_TOPK1_NAN_SCORE,
        draft_topk1_finalize_tokens,
    )
    from sglang.srt.runtime_context import get_exec, get_parallel, get_spec
    from sglang.srt.speculative.sharded_verify import (
        _LL_MAX_ROWS,
        VocabShard,
        key_splits,
        reduce_sharded_token_keys,
        shard_keys,
    )

    processor, lm_head = nextn.logits_processor, nextn.lm_head
    indices = lm_head.shard_indices
    device = lm_head.weight.device
    # the LM head's output width and dtype, which the key kernel specializes on, from
    # one hidden-state row: the draft's hidden size in the model's dtype (the spec admits
    # bfloat16 only). Not the weight's shape and dtype: a quantized LM head (NVFP4)
    # stores packed uint8 at half the width.
    probe = processor._compute_lm_head(
        torch.zeros((1, nextn.config.hidden_size), dtype=torch.bfloat16, device=device),
        lm_head,
        None,
    )
    width = int(probe.shape[-1])
    top1 = DraftTop1(
        VocabShard(
            start=int(indices.org_vocab_start_index),
            valid=int(indices.num_org_elements),
            vocab_size=int(processor.vocab_size),
        ),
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
        keys = shard_keys(
            logits, top1.shard, top1.splits, nan_score=DRAFT_TOPK1_NAN_SCORE.value
        )
        reduce_sharded_token_keys(keys, parallel.tp_group, splits=top1.splits)
    steps = int(get_spec().speculative_num_steps or 1)
    tokens = torch.zeros(1, dtype=torch.int64, device=device)
    positions = torch.zeros(1, dtype=torch.int64, device=device)
    draft_tokens = torch.zeros((1, max(steps, 2)), dtype=torch.int64, device=device)
    for column in range(1, max(steps, 2)):
        draft_topk1_finalize_tokens(tokens, positions, draft_tokens, column)
    torch.cuda.synchronize(device)
    return top1
