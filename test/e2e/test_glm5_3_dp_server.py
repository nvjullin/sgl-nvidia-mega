# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-5.3 / GLM-5.2 (NVFP4) with DP attention on GB300 (glm5_3/dp): TP4 as attention
DP 4 (attention TP 1) and as attention DP 2 (attention TP 2), EP4, MTP 5 steps / topk 1
/ 6 draft tokens. The covered steps are SGLang's own forward with this package's kernels
in its slots (no stock step code of this package's own, so no stock-parity test).

``TestDpAgainstNative*``: the baseline (no ``--enable-megakernel``), then the
candidate (the flag, the shipped slots), one launch each on the same GPUs, one after the
other, with real speculative acceptance.

- Accuracy: each arm scored on few-shot GSM8K (5 shots, all 1319 test questions,
  greedy) with DP_RANK_REQUESTS requests a DP rank, so the verify steps reach the widest
  captured width. The verdicts apply test_glm5_3_server.py's rules, fixed before any
  candidate was measured.
- Performance: after its GSM8K pass, which warms both arms alike, each arm runs one
  untimed and PERF_PASSES timed passes of the same decode workload at one request a DP
  rank and at DP_RANK_REQUESTS a DP rank; the rules below are fixed before measuring.
- Engagement: the candidate's log shows the DP branch active for the target, on exactly
  the slots its layout runs, and for the NextN draft on every rank, and names exactly the
  slots that do not apply there; the baseline's no megakernel line.

SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_PASSES sets the timed passes (default 3, the least
the rules take).
"""

import ast
import concurrent.futures
import os
import re
import statistics
import tempfile
import time
import unittest
from pathlib import Path

import requests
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
    _questions,
    _refused_env,
)

from sgl_nvidia_mega.plugin import FLAG_CLI

LAUNCH_TIMEOUT = 3600
TP = 4
# the active lines of the target's and the draft's specs (one per rank); the target's
# names the verify widths and SGLang's slot fields it fills
TARGET_ACTIVE = re.compile(
    r"NVIDIA megakernel: active \(GLM-5\.3 / GLM-5\.2: DP attention: verify widths "
    r"\[[\d, ]+\] on slots (\[[^\]]*\])"
)
# a slot of this package that the server does not run (rank 0, with the reason)
NOT_APPLIED = re.compile(r"NVIDIA megakernel: GLM-5\.3 (dp\.\w+) not applied")
DRAFT_ACTIVE = re.compile(
    r"NVIDIA megakernel: active \(GLM-5\.3 / GLM-5\.2 NextN draft: NextN draft under "
    r"DP attention"
)

# Performance rule, fixed before measuring. A pass sends, at concurrency c, the first
# PERF_PROMPTS[point] x c GSM8K prompts c at a time (closed loop), greedy, exactly
# PERF_NEW_TOKENS new tokens each (ignore_eos), so both arms decode the same tokens; its
# number is the output tokens over the pass's wall time. The points: one request a DP
# rank ("low", where the slots shorten the step most) and DP_RANK_REQUESTS a DP rank
# ("high", the widest captured verify width). An arm's spread at a point is half its
# passes' range over their mean. Per point:
# - no regression: the candidate's mean >= the baseline's mean x (1 - the larger of
#   PERF_FLOOR and the two arms' spreads summed);
# - at "low" with attention TP 2, a speed-up beyond the noise: the candidate's slowest
#   pass beats the baseline's fastest. With attention TP 1 the change there is smaller
#   than PERF_FLOOR (SGLang itself exchanges only the greedy draft's top-1), so it is
#   printed with its spread and not asserted as a speed-up.
# PERF_FLOOR is about the launch-to-launch difference of one arm at these points.
PERF_PASSES = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_PASSES", "3"))
PERF_MIN_PASSES = 3
PERF_NEW_TOKENS = 256
PERF_PROMPTS = {"low": 8, "high": 2}
PERF_FLOOR = 0.03


def _launch(attn_dp_size: int, flag: list, env: dict):
    """(process, log files) of a server at ``attn_dp_size``."""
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
        _close(files)
        raise
    return process, files


def _read(files) -> str:
    return "".join(Path(f.name).read_text(errors="replace") for f in files)


def _close(files):
    for f in files:
        f.close()


def _perf_pass(url: str, prompts: list, concurrency: int) -> float:
    """Output tokens per second of ``prompts`` sent ``concurrency`` at a time."""

    def one(prompt):
        r = requests.post(
            url + "/generate",
            json={
                "text": prompt,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": PERF_NEW_TOKENS,
                    "ignore_eos": True,
                },
            },
            timeout=1800,
        )
        r.raise_for_status()
        return r.json()["meta_info"]["completion_tokens"]

    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
        tokens = sum(pool.map(one, prompts))
    return tokens / (time.perf_counter() - start)


def _perf(url: str, points: dict) -> dict:
    """Point -> the timed passes' output tokens per second, after one untimed pass;
    alternate passes visit the points in reverse order."""
    prompts, _ = _questions()
    work = {p: prompts[: PERF_PROMPTS[p] * c] for p, c in points.items()}
    passes = {p: [] for p in points}
    for i in range(PERF_PASSES + 1):
        for p in sorted(points, reverse=i % 2 == 1):
            tps = _perf_pass(url, work[p], points[p])
            if i:
                passes[p].append(tps)
    return passes


def _spread(passes: list) -> float:
    return (max(passes) - min(passes)) / 2 / statistics.mean(passes)


def _perf_verdict(
    point: str, concurrency: int, base: list, cand: list, faster_at_low: bool
) -> dict:
    """The performance rules at one point, with their verdict line. ``faster_at_low``:
    whether the speed-up at "low" is one of them."""
    b, c = statistics.mean(base), statistics.mean(cand)
    tolerance = max(PERF_FLOOR, _spread(base) + _spread(cand))
    verdict = {"no_regression": c >= b * (1 - tolerance)}
    if point == "low" and faster_at_low:
        verdict["faster"] = min(cand) > max(base)
    words = ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in verdict.items())
    verdict["line"] = (
        f"glm5_3 dp speed {point} c={concurrency}: baseline {b:.1f} tok/s "
        f"(+-{_spread(base):.1%}), candidate {c:.1f} tok/s (+-{_spread(cand):.1%}), "
        f"change {c / b - 1:+.2%}; {words} (regression tolerance {tolerance:.1%}); "
        f"passes {[round(x, 1) for x in base]} / {[round(x, 1) for x in cand]}"
    )
    print(verdict["line"])
    return verdict


class _Comparison:
    """The baseline, then the candidate, at ATTN_DP_SIZE: the same GSM8K questions,
    then the same decode passes."""

    ATTN_DP_SIZE: int
    # whether the candidate must beat the baseline at one request a DP rank
    FASTER_AT_LOW: bool
    # the MegakernelSlots fields the target's step fills, and the slots of this package
    # whose rule leaves the layout out
    SLOTS: tuple
    NOT_APPLIED: frozenset

    @classmethod
    def setUpClass(cls):
        # popen_launch_server adds this process's environment to the launch's
        refused = _refused_env()
        if refused:
            raise RuntimeError(
                f"unset {refused}: the comparison runs the shipped configuration with "
                "real speculative acceptance"
            )
        if PERF_PASSES < PERF_MIN_PASSES:
            raise ValueError(
                f"{PERF_PASSES} timed passes: the performance rules take "
                f"{PERF_MIN_PASSES}"
            )
        cls.parallel = DP_RANK_REQUESTS * cls.ATTN_DP_SIZE
        cls.points = {"low": cls.ATTN_DP_SIZE, "high": cls.parallel}
        cls.results, cls.passes, cls.logs = {}, {}, {}
        for arm, flag in (("baseline", []), ("candidate", [FLAG_CLI])):
            process, files = _launch(cls.ATTN_DP_SIZE, flag, {})
            try:
                cls.results[arm] = _gsm8k(DEFAULT_URL_FOR_TEST, cls.parallel)
                cls.passes[arm] = _perf(DEFAULT_URL_FOR_TEST, cls.points)
            finally:
                terminate_and_kill_process_tree(process)
                cls.logs[arm] = _read(files)
                _close(files)
        cls.perf = {
            p: _perf_verdict(
                p,
                c,
                cls.passes["baseline"][p],
                cls.passes["candidate"][p],
                cls.FASTER_AT_LOW,
            )
            for p, c in cls.points.items()
        }

    def test_candidate_runs_the_dp_branch_and_the_baseline_does_not(self):
        cand, base = self.logs["candidate"], self.logs["baseline"]
        slots = [ast.literal_eval(s) for s in TARGET_ACTIVE.findall(cand)]
        self.assertEqual(slots, [sorted(self.SLOTS)] * TP)
        self.assertEqual(set(NOT_APPLIED.findall(cand)), self.NOT_APPLIED)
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

    def test_speed_does_not_regress(self):
        failed = [v["line"] for v in self.perf.values() if not v["no_regression"]]
        self.assertEqual(failed, [])


# the slot fields every layout fills: the MoE, the router and the indexer's top-k
COMMON_SLOTS = (
    "mlp_gate_up_act",
    "moe_a2a_transport",
    "moe_router_masks_padded_rows",
    "moe_shared_output_fold",
    "router_tiny_gemm_max_rows",
    "topk_v2_paged_kernel",
)


@unittest.skipIf(URL, "launches its own servers")
class TestDpAgainstNativeAttnTp1(_Comparison, CustomTestCase):
    ATTN_DP_SIZE = DP_SIZES[0]
    FASTER_AT_LOW = False
    SLOTS = COMMON_SLOTS
    NOT_APPLIED = frozenset(
        {
            "dp.attn_tp_indexer_split",
            "dp.attn_tp_kmla",
            "dp.attn_tp_push",
            "dp.attn_tp_qkv_a_gather",
            "dp.attn_tp_uk_qpack",
        }
    )


@unittest.skipIf(URL, "launches its own servers")
class TestDpAgainstNativeAttnTp2(_Comparison, CustomTestCase):
    ATTN_DP_SIZE = DP_SIZES[1]
    FASTER_AT_LOW = True
    SLOTS = COMMON_SLOTS + (
        "attn_input_on_slices",
        "attn_tp_collectives",
        "indexer_key_gate",
        "indexer_paged_topk",
        "mla_qk_norms",
        "mla_qkv_latent",
        "rmsnorm_pdl_trigger_at_start",
    )
    # uk_qpack, kmla and the o_proj push need attention TP 4 (16 heads a rank)
    NOT_APPLIED = frozenset(
        {
            "dp.attn_tp_kmla",
            "dp.attn_tp_oproj_push",
            "dp.attn_tp_uk_qpack",
            "dp.tp1_proj_tgv",
        }
    )

    def test_one_request_a_rank_is_faster_than_native(self):
        self.assertTrue(self.perf["low"]["faster"], self.perf["low"]["line"])


if __name__ == "__main__":
    unittest.main()
