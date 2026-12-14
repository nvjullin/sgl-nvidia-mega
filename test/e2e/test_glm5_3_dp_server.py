# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-5.3 / GLM-5.2 (NVFP4) with DP attention on GB300 (glm5_3/dp): TP4 as attention
DP 4 (attention TP 1) and as attention DP 2 (attention TP 2), EP4, MTP 5 steps / topk 1
/ 6 draft tokens. The covered steps are SGLang's own forward with this package's kernels
in its slots (no stock step code of this package's own, so no stock-parity test).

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

from glm5_3_server import DP_RANK_REQUESTS, DP_SIZES, ENV, MODEL, URL, dp_args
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

from sgl_nvidia_mega.plugin import FLAG_CLI

LAUNCH_TIMEOUT = 3600
TP = 4
# the active lines of the target's and the draft's specs (one per rank); the target's
# names the verify widths its slots serve
TARGET_ACTIVE = re.compile(
    r"NVIDIA megakernel: active \(GLM-5\.3 / GLM-5\.2: DP attention: verify widths "
    r"\[[\d, ]+\] on slots "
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
class TestDpAccuracyAttnTp1(_Accuracy, CustomTestCase):
    ATTN_DP_SIZE = DP_SIZES[0]


@unittest.skipIf(URL, "launches its own servers")
class TestDpAccuracyAttnTp2(_Accuracy, CustomTestCase):
    ATTN_DP_SIZE = DP_SIZES[1]


if __name__ == "__main__":
    unittest.main()
