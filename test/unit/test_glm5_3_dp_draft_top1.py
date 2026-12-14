# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The NextN draft decode's top-1 from LM-head vocabulary shards under DP attention
(glm5_3.dp.draft_top1, slot dp.draft_top1_vocab_shards): the reasons a server keeps
the gathered logits, the fold the draft offers SGLang and what its finalize writes,
which steps reduce their top-1, the reduce SGLang's lm_head_vocab_reduce slot calls,
the build's eager key exchanges, and (on CUDA) SGLang's keys with the draft's NaN score
reducing to draft_topk1_postprocess's token on the gathered logits."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3.dp import draft_top1


def _module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


class _Vocab:
    """Stands in for VocabParallelEmbedding."""

    def __init__(self, added=0, width=8, start=8, valid=8):
        self.shard_indices = SimpleNamespace(
            num_added_elements_padded=added,
            org_vocab_start_index=start,
            num_org_elements=valid,
        )
        self.weight = torch.zeros(width, 4)


def _reasons_env(monkeypatch, *, topk=1, rejection=False, async_assert=False):
    _module(
        monkeypatch,
        "sglang.srt.environ",
        envs=SimpleNamespace(
            SGLANG_ENABLE_ASYNC_ASSERT=SimpleNamespace(get=lambda: async_assert)
        ),
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.vocab_parallel_embedding",
        VocabParallelEmbedding=_Vocab,
    )
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_spec=lambda: SimpleNamespace(
            speculative_eagle_topk=topk, speculative_use_rejection_sampling=rejection
        ),
    )


def _nextn(lm_head=None):
    return SimpleNamespace(
        logits_processor=SimpleNamespace(vocab_size=16),
        lm_head=_Vocab() if lm_head is None else lm_head,
    )


def test_a_top1_greedy_draft_with_a_sharded_head_is_admitted(monkeypatch):
    _reasons_env(monkeypatch)
    assert draft_top1.reasons(_nextn()) == []


@pytest.mark.parametrize(
    "env, nextn, why",
    [
        (dict(topk=4), {}, "EAGLE top-k 4"),
        (dict(rejection=True), {}, "rejection sampling"),
        (dict(async_assert=True), {}, "SGLANG_ENABLE_ASYNC_ASSERT"),
        ({}, dict(lm_head=_Vocab(added=64)), "added vocabulary"),
        ({}, dict(lm_head=SimpleNamespace()), "LM head SimpleNamespace"),
    ],
)
def test_each_reason_is_named(monkeypatch, env, nextn, why):
    _reasons_env(monkeypatch, **env)
    got = draft_top1.reasons(_nextn(**nextn))
    assert len(got) == 1 and why in got[0], got


def _fold_env(monkeypatch, log):
    _module(
        monkeypatch,
        "sglang.kernels.ops.speculative.topk1",
        draft_topk1_postprocess=lambda logits, pos, toks, col: (
            log.append(("postprocess", logits, col)) or ("p", "i")
        ),
        draft_topk1_finalize_tokens=lambda tokens, pos, toks, col: (
            log.append(("tokens", tokens, col)) or ("tp", "ti")
        ),
    )


def _top1(splits=1):
    return draft_top1.DraftTop1("shard", splits=splits)


def test_the_fold_writes_the_forwards_tokens_once(monkeypatch):
    log = []
    _fold_env(monkeypatch, log)
    top1 = _top1()
    fold = top1.fold(batch_size=4, num_steps=5)
    assert isinstance(fold, draft_top1.Top1Fold) and fold.owner is top1
    fold.tokens = "t"
    assert fold.finalize("logits", "pos", "draft", 2) == ("tp", "ti")
    # the tokens are consumed: a step whose forward kept the gathered logits
    # runs SGLang's postprocess on them
    assert fold.finalize("logits", "pos", "draft", 3) == ("p", "i")
    assert log == [("tokens", "t", 2), ("postprocess", "logits", 3)]


def test_the_fold_advances_the_mrope_positions_it_is_given(monkeypatch):
    _fold_env(monkeypatch, [])
    fold = _top1().fold(batch_size=2, num_steps=3)
    mrope = torch.zeros(3, 2, dtype=torch.long)
    fold.finalize("logits", "pos", "draft", 1, mrope)
    assert mrope.eq(1).all()
    fold.finalize("logits", "pos", "draft", 2, None)


class _Mode:
    def __init__(self, decode):
        self.decode = decode

    def is_decode(self):
        return self.decode


def test_only_a_draft_decode_with_its_own_fold_reduces_its_top1():
    top1, other = _top1(), _top1()
    fold = top1.fold(batch_size=4, num_steps=5)

    def fb(fold, decode=True):
        return SimpleNamespace(draft_step_fold=fold, forward_mode=_Mode(decode))

    assert top1.owns(fb(fold)) is fold
    # the worker withheld the fold (draft probabilities, logprobs, a token map)
    assert top1.owns(fb(None)) is None
    assert top1.owns(SimpleNamespace(forward_mode=_Mode(True))) is None
    assert top1.owns(fb(other.fold(batch_size=4, num_steps=5))) is None
    assert top1.owns(fb(object())) is None
    assert top1.owns(fb(fold, decode=False)) is None


@pytest.mark.parametrize("sample", [False, True])
def test_the_reduce_leaves_the_steps_tokens_on_its_fold(monkeypatch, sample):
    """SGLang's lm_head_vocab_reduce: this rank's shard of every DP rank's rows to keys
    (with the draft's NaN score), exchanged over TP, scattered to this DP rank's rows,
    the sampled rows' tokens kept on the fold; it returns the shard."""
    log = []
    tp_group = object()
    _module(
        monkeypatch,
        "sglang.kernels.ops.speculative.topk1",
        DRAFT_TOPK1_NAN_SCORE=SimpleNamespace(value=-1e30),
    )
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_parallel=lambda: SimpleNamespace(tp_group=tp_group),
    )
    _module(
        monkeypatch,
        "sglang.srt.speculative.sharded_verify",
        shard_keys=lambda logits, shard, splits, nan_score: (
            log.append(("keys", tuple(logits.shape), shard, splits, nan_score))
            or "keys"
        ),
        reduce_sharded_token_keys=lambda keys, group, splits: (
            log.append(("exchange", keys, group is tp_group, splits))
            or torch.arange(12, dtype=torch.int64)
        ),
    )

    def scatter(tokens):
        log.append(("scatter", tuple(tokens.shape)))
        return tokens[4:8]  # this DP rank's rows

    top1 = _top1(splits=2)
    fold = top1.fold(batch_size=4, num_steps=3)
    indices = torch.tensor([3, 1]) if sample else None
    out = top1.reduce(
        torch.zeros(12, 8), scatter=scatter, sample_indices=indices, fold=fold
    )
    assert out == "shard"
    assert log == [
        ("keys", (12, 8), "shard", 2, -1e30),
        ("exchange", "keys", True, 2),
        ("scatter", (12, 1)),
    ]
    want = [7, 5] if sample else [4, 5, 6, 7]
    assert fold.tokens.tolist() == want and fold.tokens.is_contiguous()


@pytest.mark.parametrize(
    "max_bs, dp, want", [(4, 4, [1]), (32, 4, [1, 65]), (8, 8, [1]), (9, 8, [1, 65])]
)
def test_the_build_exchanges_eagerly_at_each_bound_the_graphs_reach(
    monkeypatch, max_bs, dp, want
):
    log = []
    tp_group = object()
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_exec=lambda: SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(max_bs=max_bs))
            )
        ),
        get_parallel=lambda: SimpleNamespace(attn_dp_size=dp, tp_group=tp_group),
        get_spec=lambda: SimpleNamespace(speculative_num_steps=3),
    )
    _module(
        monkeypatch,
        "sglang.kernels.ops.speculative.topk1",
        DRAFT_TOPK1_NAN_SCORE=SimpleNamespace(value=-1e30),
        draft_topk1_finalize_tokens=lambda tokens, pos, toks, col: log.append(
            ("finalize", col)
        ),
    )
    _module(
        monkeypatch,
        "sglang.srt.speculative.sharded_verify",
        _LL_MAX_ROWS=64,
        VocabShard=lambda **kw: SimpleNamespace(**kw),
        key_splits=lambda width: log.append(("splits", width)) or 2,
        shard_keys=lambda logits, shard, splits, nan_score: (
            tuple(logits.shape),
            logits.dtype,
            shard,
            splits,
            nan_score,
        ),
        reduce_sharded_token_keys=lambda keys, group, splits: log.append(
            ("exchange", keys, group is tp_group, splits)
        ),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    lm_head = _Vocab(width=8, start=8, valid=7)
    # an NVFP4 LM head: packed uint8 weights at half the hidden width
    lm_head.weight = torch.zeros(8, 3, dtype=torch.uint8)
    probes = []
    processor = SimpleNamespace(
        vocab_size=15,
        _compute_lm_head=lambda h, head, bias: (
            probes.append((h.dtype, h.shape))
            or torch.zeros(h.shape[0], 8, dtype=torch.float32)
        ),
    )
    top1 = draft_top1.build(
        SimpleNamespace(
            lm_head=lm_head,
            logits_processor=processor,
            config=SimpleNamespace(hidden_size=6),
        )
    )
    # the probe is a hidden-state row, whatever the LM head's weight storage
    assert probes == [(torch.bfloat16, torch.Size([1, 6]))]
    shard = top1.shard
    assert (shard.start, shard.valid, shard.vocab_size, top1.splits) == (8, 7, 15, 2)
    assert log[0] == ("splits", 8)
    exchanges = [e for e in log if e[0] == "exchange"]
    assert [e[1][0][0] for e in exchanges] == want
    assert all(
        e[1][1:] == (torch.float32, shard, 2, -1e30) and e[2] and e[3] == 2
        for e in exchanges
    )
    assert [e for e in log if e[0] == "finalize"] == [("finalize", 1), ("finalize", 2)]


def _reference_token(full: torch.Tensor) -> torch.Tensor:
    """draft_topk1_postprocess's token: NaN -> -1e30, the first maximum."""
    x = torch.where(full == full, full, torch.full_like(full, -1e30))
    best = x.max(dim=1, keepdim=True).values
    cols = torch.arange(x.shape[1], device=x.device).expand_as(x)
    return torch.where(x == best, cols, x.shape[1]).min(dim=1).values


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("splits", [1, 4])
def test_the_shard_keys_reduce_to_the_gathered_draft_argmax(splits):
    """SGLang's shard keys with the draft's NaN score, maxed over the shards, name
    draft_topk1_postprocess's token on the gathered logits (the reduce's numerics)."""
    from sglang.kernels.ops.speculative.topk1 import DRAFT_TOPK1_NAN_SCORE
    from sglang.srt.speculative.sharded_verify import VocabShard, shard_keys

    tp, local, vocab = 4, 4096, 4 * 4096 - 100  # the last shard padded
    torch.manual_seed(0)
    full = torch.randn(9, tp * local, device="cuda").bfloat16()
    full[0, 5] = float("nan")  # NaN scores -1e30 and loses to every number
    full[1, :] = float("-inf")
    full[1, 7] = float("nan")  # ... but beats -inf
    full[2, :] = 0.0
    full[2, 3] = -0.0  # -0.0 ties +0.0: the lowest id wins
    full[3, :] = -5.0
    full[3, local - 1] = 9.0
    full[3, local] = 9.0  # a tie across a shard boundary
    full[4, :] = float("-inf")  # all -inf: token 0
    full[5, vocab:] = 100.0  # padding never wins
    keys = []
    for r in range(tp):
        logits = full[:, r * local : (r + 1) * local].contiguous()
        shard = VocabShard(
            start=r * local, valid=min(local, vocab - r * local), vocab_size=vocab
        )
        keys.append(
            shard_keys(logits, shard, splits, nan_score=DRAFT_TOPK1_NAN_SCORE.value)
        )
    best = torch.stack([k.view(k.shape[0], -1) for k in keys], 0).amax(dim=(0, 2))
    tokens = 0xFFFFFFFF - (best & 0xFFFFFFFF)
    want = _reference_token(full[:, :vocab].float())
    assert torch.equal(tokens, want), (tokens, want)
    assert tokens[:5].tolist() == [want[0].item(), 7, 0, local - 1, 0]
