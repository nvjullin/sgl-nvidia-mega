# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The NextN draft decode's top-1 from LM-head vocabulary shards under DP attention
(glm5_3.dp.draft_top1, slot dp.draft_top1_vocab_shards): the reasons a server keeps
the gathered logits, the fold the draft offers SGLang and what its finalize writes,
which steps reduce their top-1, the build's eager key exchanges, and (on CUDA) the
keys reducing to draft_topk1_postprocess's token on the gathered logits."""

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


def _nextn(lm_head=None, **lp):
    processor = dict(
        use_attn_tp_group=False,
        do_tensor_parallel_all_gather_dp_attn=True,
        final_logit_softcapping=None,
        expected_aux_hidden_states=None,
        vocab_size=16,
    )
    processor.update(lp)
    return SimpleNamespace(
        logits_processor=SimpleNamespace(**processor),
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
        ({}, dict(use_attn_tp_group=True), "the DP LM head"),
        (
            {},
            dict(do_tensor_parallel_all_gather_dp_attn=False),
            "no vocabulary-parallel",
        ),
        ({}, dict(final_logit_softcapping=30.0), "softcapping"),
        ({}, dict(expected_aux_hidden_states=2), "aux hidden-state"),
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
    )
    from sgl_nvidia_mega.glm5_3.sm103.draft import top1_keys

    monkeypatch.setattr(
        top1_keys,
        "token_finalize",
        lambda tokens, pos, toks, col: (
            log.append(("tokens", tokens, col)) or ("tp", "ti")
        ),
    )


def test_the_fold_writes_the_forwards_tokens_once(monkeypatch):
    log = []
    _fold_env(monkeypatch, log)
    top1 = draft_top1.DraftTop1(start=0, valid=8, vocab_size=16, splits=1)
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
    fold = draft_top1.DraftTop1(start=0, valid=8, vocab_size=16, splits=1).fold(
        batch_size=2, num_steps=3
    )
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
    top1 = draft_top1.DraftTop1(start=0, valid=8, vocab_size=16, splits=1)
    other = draft_top1.DraftTop1(start=0, valid=8, vocab_size=16, splits=1)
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


def _draft_with(monkeypatch, top1, log):
    from sgl_nvidia_mega.glm5_3.dp import draft as dp_draft
    from sgl_nvidia_mega.glm5_3.dp import executor

    nextn = SimpleNamespace(
        lm_head="head",
        logits_processor=lambda ids, h, head, fb: log.append("gathered") or "stock",
    )
    built = dp_draft.DpDraft(nextn, (6,), executor.DpProviders(), top1)
    monkeypatch.setattr(built, "_hidden", lambda *a: "h")
    return built


def test_the_draft_offers_the_fold_entry_only_with_the_reduction(monkeypatch):
    top1 = draft_top1.DraftTop1(start=0, valid=8, vocab_size=16, splits=1)
    assert _draft_with(monkeypatch, None, []).draft_step_fold is None
    assert _draft_with(monkeypatch, top1, []).draft_step_fold == top1.fold
    assert "vocabulary shards" in _draft_with(monkeypatch, top1, []).summary()


def test_a_captured_draft_decode_reduces_and_the_stock_pass_gathers(monkeypatch):
    log = []
    top1 = draft_top1.DraftTop1(start=0, valid=8, vocab_size=16, splits=1)
    monkeypatch.setattr(
        top1,
        "logits",
        lambda lp, ids, h, head, fb, fold: (
            log.append(("top1", h, head, fold)) or "top1"
        ),
    )
    built = _draft_with(monkeypatch, top1, log)
    fold = top1.fold(batch_size=4, num_steps=5)
    fb = SimpleNamespace(draft_step_fold=fold, forward_mode=_Mode(True))
    step = SimpleNamespace(mode="draft_decode", rows=4, view=None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert built.forward(step, None, torch.zeros(4), "pos", fb) == "top1"
    assert log == [("top1", "h", "head", fold)]
    # the parity check's stock pass keeps the gathered logits (the fold then runs
    # SGLang's postprocess on them)
    log.clear()
    from sgl_nvidia_mega.glm5_3.dp import draft_attention

    monkeypatch.setattr(draft_attention, "stock_providers", lambda nextn: None)
    assert built.run_stock(step, torch.zeros(4), "pos", fb) == "stock"
    assert log == ["gathered"]
    # a draft extend keeps the gathered logits
    log.clear()
    fb.forward_mode = _Mode(False)
    assert built.forward(step, None, torch.zeros(4), "pos", fb) == "stock"
    assert log == ["gathered"]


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
        "sglang.srt.speculative.sharded_verify",
        _LL_MAX_ROWS=64,
        key_splits=lambda width: log.append(("splits", width)) or 2,
        reduce_sharded_token_keys=lambda keys, group, splits: log.append(
            ("exchange", keys, group is tp_group, splits)
        ),
    )
    from sgl_nvidia_mega.glm5_3.sm103.draft import top1_keys

    monkeypatch.setattr(
        top1_keys,
        "shard_keys",
        lambda logits, start, valid, vocab, splits: (
            tuple(logits.shape),
            logits.dtype,
            start,
            valid,
            vocab,
            splits,
        ),
    )
    monkeypatch.setattr(
        top1_keys,
        "token_finalize",
        lambda tokens, pos, toks, col: log.append(("finalize", col)),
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
    assert (top1.start, top1.valid, top1.vocab_size, top1.splits) == (8, 7, 15, 2)
    assert log[0] == ("splits", 8)
    exchanges = [e for e in log if e[0] == "exchange"]
    assert [e[1][0][0] for e in exchanges] == want
    assert all(
        e[1][1:] == (torch.float32, 8, 7, 15, 2) and e[2] and e[3] == 2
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
    from sgl_nvidia_mega.glm5_3.sm103.draft import top1_keys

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
        shard = full[:, r * local : (r + 1) * local].contiguous()
        valid = min(local, vocab - r * local)
        keys.append(top1_keys.shard_keys(shard, r * local, valid, vocab, splits))
    best = torch.stack([k.view(k.shape[0], -1) for k in keys], 0).amax(dim=(0, 2))
    tokens = 0xFFFFFFFF - (best & 0xFFFFFFFF)
    want = _reference_token(full[:, :vocab].float())
    assert torch.equal(tokens, want), (tokens, want)
    assert tokens[:5].tolist() == [want[0].item(), 7, 0, local - 1, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_token_finalize_writes_what_the_postprocess_writes():
    from sgl_nvidia_mega.glm5_3.sm103.draft import top1_keys

    tokens = torch.tensor([5, 0, 123456], dtype=torch.int64, device="cuda")
    positions = torch.tensor([10, 20, 30], dtype=torch.int64, device="cuda")
    draft = torch.full((3, 4), -7, dtype=torch.int64, device="cuda")
    p, i = top1_keys.token_finalize(tokens, positions, draft, 2)
    assert p.shape == (3, 1) and p.dtype == torch.float32 and p.eq(1.0).all()
    assert i.view(-1).tolist() == tokens.tolist() and i.shape == (3, 1)
    assert draft[:, 2].tolist() == tokens.tolist() and draft[:, [0, 1, 3]].eq(-7).all()
    assert positions.tolist() == [11, 21, 31]
