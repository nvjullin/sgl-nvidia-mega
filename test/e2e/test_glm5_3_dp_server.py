# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-5.3 / GLM-5.2 (NVFP4) with DP attention on GB300 (glm5_3/dp): TP4 as attention
DP 4 (attention TP 1, SGLang's boundary) and as attention DP 2 (attention TP 2, the
step's copy of the boundary), EP4, MTP 5 steps / topk 1 / 6 draft tokens.

``TestDpStockStep*``: with no DP slot listed (``SGLANG_NVIDIA_MEGAKERNEL_SLOTS=draft``
keeps the NextN draft spec on) the target verify, draft decode and draft extend steps
run the stock step groups, which must reproduce SGLang's forward exactly. The test-only
parity switch (``SGLANG_NVIDIA_MEGAKERNEL_PARITY=1``) runs SGLang's forward and then
the stock copy on the decode and draft graph runners' eager warm-up steps, which every
DP rank runs alike, and logs the largest differences (``runtime/parity.py``). Startup
runs those steps for every captured width, so the test sends no request.

``TestDpAccuracy*``: the baseline (no ``--enable-nvidia-megakernel``), then the
candidate (the flag, the shipped slots), each scored on few-shot GSM8K (5 shots, all
1319 test questions, greedy) with DP_RANK_REQUESTS requests a DP rank, so the verify
steps reach the widest captured width. The verdicts apply test_glm5_3_server.py's
rules, fixed before any candidate was measured. The candidate's log must show the DP
branch active for the target and the NextN draft on every rank; the baseline's no
megakernel line.

At attention TP > 1, SGLang must admit FlashInfer's one-sided all-to-all with
attention TP inside DP attention; an SGLang that refuses it at launch skips that
layout's tests with a notice.
"""

import os
import re
import tempfile
import unittest
from pathlib import Path

from glm5_3_server import DP_RANK_REQUESTS, DP_SIZES, ENV, MODEL, TOKENS, URL, dp_args
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)
from test_glm5_3_server import (
    ANY_MEGAKERNEL,
    _accept_verdict,
    _accuracy_verdict,
    _gsm8k,
    _refused_env,
)

from sgl_nvidia_mega.glm5_3.runtime import SLOTS_ENV
from sgl_nvidia_mega.glm5_3.runtime.parity import PARITY_ENV
from sgl_nvidia_mega.plugin import FLAG_CLI

LAUNCH_TIMEOUT = 3600
TP = 4
PARITY = {SLOTS_ENV: "draft", PARITY_ENV: "1"}
# runtime/parity.py: run() logs the logits' difference, run_draft() also the hidden
# states'; "0 (rel ...)" for equal tensors, "n/a" when neither forward returned them
LINE = re.compile(
    r"NVIDIA megakernel parity (\S+) rows=(\d+) logits_max_abs=(\S+)"
    r"(?: hidden_max_abs=(\S+))?"
)
EQUAL = ("0", "n/a")
# the active lines of the target's and the draft's specs (one per rank)
TARGET_ACTIVE = re.compile(
    r"NVIDIA megakernel: active \(GLM-5\.3 / GLM-5\.2: DP attention: "
)
DRAFT_ACTIVE = re.compile(
    r"NVIDIA megakernel: active \(GLM-5\.3 / GLM-5\.2 NextN draft: NextN draft under "
    r"DP attention"
)
# SGLang's refusal of FlashInfer's all-to-all at attention TP > 1
A2A_REFUSED = "Flashinfer MoE A2A requires --attn-dp-size equal to --tp-size"


def _launch(attn_dp_size: int, flag: list, env: dict):
    """(process, log files) of a server at ``attn_dp_size``; skips the calling class
    when SGLang refuses the layout's all-to-all."""
    files = tuple(tempfile.NamedTemporaryFile("w+", suffix=s) for s in (".out", ".err"))
    try:
        process = popen_launch_server(
            MODEL,
            DEFAULT_URL_FOR_TEST,
            timeout=LAUNCH_TIMEOUT,
            other_args=dp_args(attn_dp_size) + flag,
            env={**os.environ, **ENV, **env},
            return_stdout_stderr=files,
        )
    except Exception:
        refused = A2A_REFUSED in _read(files)
        _close(files)
        if refused:
            raise unittest.SkipTest(
                f"attention DP {attn_dp_size} at TP{TP}: this SGLang refuses "
                "FlashInfer's all-to-all with attention TP > 1 inside DP attention"
            )
        raise
    return process, files


def _read(files) -> str:
    return "".join(Path(f.name).read_text(errors="replace") for f in files)


def _close(files):
    for f in files:
        f.close()


class _StockStep:
    """The stock step groups against SGLang's forward at ATTN_DP_SIZE."""

    ATTN_DP_SIZE: int

    @classmethod
    def setUpClass(cls):
        process, files = _launch(cls.ATTN_DP_SIZE, [FLAG_CLI], PARITY)
        terminate_and_kill_process_tree(process)
        cls.log = _read(files)
        _close(files)

    def test_every_captured_step_is_bitwise(self):
        found = LINE.findall(self.log)
        modes = {mode for mode, *_ in found}
        self.assertLessEqual(
            {"target_verify", "draft_decode", "draft_extend"}, modes, "steps not run"
        )
        diffs = [
            line
            for line in found
            if line[2] not in EQUAL or (line[3] and line[3] not in EQUAL)
        ]
        self.assertEqual(diffs, [], f"{len(diffs)} of {len(found)} steps differ")
        # at least one step compared real logits (not only n/a)
        self.assertIn("0", {line[2] for line in found})
        rows = {
            mode: {int(r) for m, r, *_ in found if m == mode}
            for mode in ("target_verify", "draft_decode", "draft_extend")
        }
        # the narrowest and widest captured verify step: 1 and DP_RANK_REQUESTS requests
        self.assertLessEqual({TOKENS, TOKENS * DP_RANK_REQUESTS}, rows["target_verify"])
        self.assertEqual(max(rows["draft_decode"]), DP_RANK_REQUESTS)
        self.assertEqual(max(rows["draft_extend"]), TOKENS * DP_RANK_REQUESTS)


class _Accuracy:
    """The baseline, then the candidate, at ATTN_DP_SIZE on the same questions."""

    ATTN_DP_SIZE: int

    @classmethod
    def setUpClass(cls):
        # popen_launch_server adds this process's environment to the launch's
        refused = _refused_env()
        if refused:
            raise RuntimeError(
                f"unset {refused}: the comparison runs the shipped configuration with "
                "real speculative acceptance"
            )
        cls.parallel = DP_RANK_REQUESTS * cls.ATTN_DP_SIZE
        cls.results, cls.logs = {}, {}
        for arm, flag in (("baseline", []), ("candidate", [FLAG_CLI])):
            process, files = _launch(cls.ATTN_DP_SIZE, flag, {})
            try:
                cls.results[arm] = _gsm8k(DEFAULT_URL_FOR_TEST, cls.parallel)
            finally:
                terminate_and_kill_process_tree(process)
                cls.logs[arm] = _read(files)
                _close(files)

    def test_candidate_runs_the_dp_branch_and_the_baseline_does_not(self):
        cand, base = self.logs["candidate"], self.logs["baseline"]
        self.assertEqual(len(TARGET_ACTIVE.findall(cand)), TP)
        self.assertEqual(len(DRAFT_ACTIVE.findall(cand)), TP)
        self.assertIsNone(ANY_MEGAKERNEL.search(base), "the baseline ran the plugin")

    def test_gsm8k(self):
        passed, line = _accuracy_verdict(
            self.results["baseline"], self.results["candidate"]
        )
        self.assertTrue(passed, line)

    def test_acceptance_length(self):
        passed, line = _accept_verdict(
            self.results["baseline"], self.results["candidate"]
        )
        self.assertIsNotNone(passed, line)
        self.assertTrue(passed, line)


@unittest.skipIf(URL, "launches its own servers")
class TestDpStockStepAttnTp1(_StockStep, CustomTestCase):
    ATTN_DP_SIZE = DP_SIZES[0]


@unittest.skipIf(URL, "launches its own servers")
class TestDpStockStepAttnTp2(_StockStep, CustomTestCase):
    ATTN_DP_SIZE = DP_SIZES[1]


@unittest.skipIf(URL, "launches its own servers")
class TestDpAccuracyAttnTp1(_Accuracy, CustomTestCase):
    ATTN_DP_SIZE = DP_SIZES[0]


@unittest.skipIf(URL, "launches its own servers")
class TestDpAccuracyAttnTp2(_Accuracy, CustomTestCase):
    ATTN_DP_SIZE = DP_SIZES[1]


if __name__ == "__main__":
    unittest.main()
