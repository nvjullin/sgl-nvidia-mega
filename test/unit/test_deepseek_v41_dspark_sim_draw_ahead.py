# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""simulation draw-ahead: the simulated acceptance draw and the sim
bonus seed move before the draft launch. They read only the server-seeded generator,
the batch size and the request temperatures, so the ahead order writes exactly what
the after-draft order wrote; with real acceptance the switch is inert."""

import sys
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.speculative.dspark_components.dspark_verify import (
    TargetVerifyExecutor,
)
from sglang.srt.speculative.spec_utils import simulated_acc_len_generator

from sgl_nvidia_mega.deepseek_v41.dspark import accept as accept_mod
from sgl_nvidia_mega.deepseek_v41.dspark import runtime as worker_mod
from sgl_nvidia_mega.deepseek_v41.dspark.accept import VerifyExecutor
from sgl_nvidia_mega.deepseek_v41.dspark.verify import (
    VerifyEpilogue as DsparkVerifyEpilogue,
)

GAMMA, BS = 5, 3


def _target_worker():
    return SimpleNamespace(
        random_seed=1234,
        model_runner=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type="deepseek_v41")
            )
        ),
    )


def _worker():
    correct_len = torch.zeros((1,), dtype=torch.int64)
    epilogue = DsparkVerifyEpilogue(
        max_bs=BS + 1,
        verify_num_draft_tokens=GAMMA + 1,
        device="cpu",
        tp_sync=SimpleNamespace(sync=lambda site, t: None, enabled=lambda s: False),
        simulated_num_correct_drafts=correct_len,
        simulate_fold=True,
    )
    # SGLang's own constructor, so the executor holds every member its draw reads
    # (sgl-project/sglang#56519 added the lean draw and the host seed buffer); its
    # generator is simulated_acc_len_generator(random_seed), as the plugin's below.
    executor = TargetVerifyExecutor(
        target_worker=_target_worker(),
        gamma=GAMMA,
        verify_num_draft_tokens=GAMMA + 1,
        model_runner=object(),
        tp_sync=SimpleNamespace(sync=lambda site, t: None, enabled=lambda s: False),
        verify_epilogue=epilogue,
        simulate_acc_len=3.51,
        simulated_num_correct_drafts=correct_len,
    )
    w = worker_mod.DSparkRuntime.__new__(worker_mod.DSparkRuntime)
    w._verify_executor = executor
    w.num_sim_draws_ahead = 0
    return w


def _draft_stand_in():
    # The draft's host path draws no host randomness; device work is order-free here.
    torch.ones(4, 4) @ torch.ones(4, 4)


def _snapshot(w):
    e = w._verify_executor.verify_epilogue
    return (
        int(w._verify_executor._simulated_num_correct_drafts.item()),
        int(e.sim_seed_buf.item()),
        e.sim_temperatures_buf[:BS].tolist(),
    )


def _temps(step):
    # Greedy (no bonus temperature) and sampled steps interleaved.
    return None if step % 3 == 0 else torch.tensor([0.7, 1.0, 0.3]) + step / 100


def test_ahead_matches_after_draft():
    steps = 40
    after, w = [], _worker()
    for step in range(steps):
        _draft_stand_in()
        w._verify_executor.begin_simulated_step()
        temps = _temps(step)
        w._verify_executor.verify_epilogue.begin_sim_bonus(BS, temps)
        after.append(_snapshot(w))

    ahead, w = [], _worker()
    for step in range(steps):
        temps = _temps(step)
        info = None if temps is None else SimpleNamespace(temperatures=temps)
        w._begin_simulated_step_ahead(bs=BS, simulate_bonus_sampling_info=info)
        _draft_stand_in()
        ahead.append(_snapshot(w))

    assert ahead == after
    assert len({s[0] for s in after}) > 1  # the draw really varies across steps
    assert w.num_sim_draws_ahead == steps


def _plugin_executor(**kwargs):
    return VerifyExecutor(
        target_worker=_target_worker(),
        gamma=GAMMA,
        verify_num_draft_tokens=GAMMA + 1,
        model_runner=object(),
        **kwargs,
    )


def test_alternating_stock_and_plugin_keeps_one_simulation_sequence():
    reference, stock, plugin = _worker(), _worker(), _worker()
    shared = stock._verify_executor
    plugin._verify_executor = _plugin_executor(
        tp_sync=object(),
        verify_epilogue=plugin._verify_executor.verify_epilogue,
        simulate_acc_len=3.51,
        simulated_num_correct_drafts=shared._simulated_num_correct_drafts,
        simulated_acc_len_rng=shared._simulated_acc_len_rng,
    )
    for step in range(40):
        temps = _temps(step)
        reference._verify_executor.begin_simulated_step()
        reference._verify_executor.verify_epilogue.begin_sim_bonus(BS, temps)
        current = plugin if step % 2 else stock
        info = None if temps is None else SimpleNamespace(temperatures=temps)
        current._begin_simulated_step_ahead(bs=BS, simulate_bonus_sampling_info=info)
        assert _snapshot(current) == _snapshot(reference)


def test_eager_accept_reads_the_executors_own_copies(monkeypatch):
    tp_sync, correct_len = object(), torch.zeros((1,), dtype=torch.int64)
    executor = _plugin_executor(
        tp_sync=tp_sync,
        simulated_num_correct_drafts=correct_len,
        simulated_acc_len_rng=simulated_acc_len_generator(1234),
        block_verification=True,
    )
    # Whatever SGLang's base keeps under its private names is not what is read.
    for name in ("_tp_sync", "_block_verification", "_simulated_num_correct_drafts"):
        setattr(executor, name, object())
    seen = {}
    monkeypatch.setattr(
        accept_mod, "accept_draft_tokens", lambda **kw: seen.update(kw) or (1, 2, 3)
    )
    monkeypatch.setattr(
        accept_mod, "build_block_accept", lambda **kw: seen.update(kw) or "accept"
    )
    out = executor.accept_and_finalize(
        folded_accept=False,
        bs=BS,
        verify_ids_2d=None,
        target_logits=None,
        draft_block=None,
        sampling_info=SimpleNamespace(facts=SimpleNamespace(all_greedy=True)),
        draft_input=None,
        layout=None,
        prefix_lens=None,
        draft_tokens=None,
    )
    assert out == "accept"
    assert seen["tp_sync"] is tp_sync
    assert seen["block_verification"] is True
    assert seen["simulated_num_correct_drafts"] is correct_len


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
