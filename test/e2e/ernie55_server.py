# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
"""Shared launcher, workload helpers and comparison verdicts for ERNIE 5.5 E2E tests."""

from __future__ import annotations

import contextlib
import decimal
import math
import os
import random
import re
import statistics
import tempfile
from dataclasses import dataclass
from pathlib import Path

MODEL = os.environ.get(
    "SGLANG_NVIDIA_MEGAKERNEL_E2E_MODEL_PATH", "baidu/ERNIE-5.5-Flash-Preview"
)
TP = 4
SIMULATED_ACCEPTANCE = "SGLANG_SIMULATE_ACC_"
LAUNCH_TIMEOUT = 3600
BASELINE, CANDIDATE = "native SGLang", "megakernel"
ARMS = {BASELINE: False, CANDIDATE: True}
SPEC_NAME = "ERNIE 5.5 Flash low-latency decode"
CASE = "ERNIE-5.5-Flash-Preview, 4 x SM103, TP4 vs attention DP4 + EP4, MXFP4/FP8, DSpark block 5"
PASS, FAIL, UNAVAILABLE = "pass", "fail", "unavailable"
MIN_PASSES = 3

COMMON = [
    "--trust-remote-code",
    "--tp-size",
    str(TP),
    "--quantization",
    "fp8",
    "--bf16-gemm-backend",
    "torch",
    "--speculative-algorithm",
    "DSPARK",
    "--speculative-draft-model-path",
    MODEL,
    "--speculative-dspark-block-size",
    "5",
    "--cuda-graph-max-bs-decode",
    "1",
    "--mem-fraction-static",
    "0.8",
    "--context-length",
    "131072",
    "--random-seed",
    "42",
    "--watchdog-timeout",
    "600",
] + os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_EXTRA_ARGS", "").split()

ARGS = COMMON + ["--max-running-requests", "1"]

# Native SGLang serves the FP4 checkpoint's routed experts as w4a8 through DeepGEMM
# MegaMoE over attention DP and EP; --max-running-requests is one per DP rank.
BASELINE_ARGS = COMMON + [
    "--max-running-requests",
    str(TP),
    "--attn-dp-size",
    str(TP),
    "--ep-size",
    str(TP),
    "--moe-runner-backend",
    "deep_gemm",
    "--moe-a2a-backend",
    "megamoe",
    "--enable-dp-lm-head",
]

GSM8K_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/test.jsonl"
)
_NUMBER = re.compile(r"(?<!\w)[-+]?\d[\d,]*(?:\.\d+)?")
_MARK = "NVIDIA megakernel:"
_RANK = re.compile(r"^\[[^\]\n]*\bTP(\d+)\b[^\]\n]*\]", re.M)
_ACTIVE = re.compile(
    r"^\[[^\]\n]*\bTP(\d+)\b[^\]\n]*\] NVIDIA megakernel: active \(([^:\n]+): ", re.M
)
_GRAPHS = re.compile(
    r"NVIDIA megakernel: ([^\n]+?) runs the decode graphs of batch sizes \[([\d, ]*)\]"
)


@dataclass(frozen=True)
class Accuracy:
    questions: int
    baseline: int
    candidate: int
    b: int
    c: int

    @property
    def bound(self) -> int:
        return max(2, math.ceil(2 * math.sqrt(self.b + self.c)))

    @property
    def verdict(self) -> str:
        if not self.baseline:
            return UNAVAILABLE
        return PASS if self.b - self.c <= self.bound else FAIL


def accuracy_verdict(baseline, candidate) -> Accuracy:
    baseline, candidate = list(baseline), list(candidate)
    if not baseline or len(baseline) != len(candidate):
        raise ValueError(
            f"arms answered {len(baseline)} and {len(candidate)} questions"
        )
    return Accuracy(
        questions=len(baseline),
        baseline=sum(map(bool, baseline)),
        candidate=sum(map(bool, candidate)),
        b=sum(1 for x, y in zip(baseline, candidate) if x and not y),
        c=sum(1 for x, y in zip(baseline, candidate) if y and not x),
    )


@dataclass(frozen=True)
class Speed:
    baseline: tuple[float, ...]
    candidate: tuple[float, ...]

    @property
    def baseline_mean(self) -> float:
        return statistics.mean(self.baseline)

    @property
    def candidate_mean(self) -> float:
        return statistics.mean(self.candidate)

    @property
    def change(self) -> float:
        return self.candidate_mean / self.baseline_mean - 1

    @property
    def verdict(self) -> str:
        return PASS if min(self.candidate) > max(self.baseline) else FAIL


def speed_verdict(baseline, candidate) -> Speed:
    baseline, candidate = tuple(baseline), tuple(candidate)
    for name, passes in (("baseline", baseline), ("candidate", candidate)):
        if len(passes) < MIN_PASSES:
            raise ValueError(f"{name} has {len(passes)} passes; need {MIN_PASSES}")
        if not all(isinstance(x, (int, float)) and x > 0 for x in passes):
            raise ValueError(f"{name} passes must be positive numbers: {passes}")
    return Speed(baseline=baseline, candidate=candidate)


def candidate_reasons(
    log: str,
    ranks: int = TP,
    spec_name: str = SPEC_NAME,
    expected_batch_sizes: tuple[int, ...] = (1,),
    min_active_per_rank: int = 2,
) -> list[str]:
    reasons = []
    counts: dict[int, int] = {}
    for rank, name in _ACTIVE.findall(log):
        if name == spec_name:
            idx = int(rank)
            counts[idx] = counts.get(idx, 0) + 1
    missing = [r for r in range(ranks) if counts.get(r, 0) < min_active_per_rank]
    if missing:
        reasons.append(
            f"{spec_name}: expected >= {min_active_per_rank} active lines on ranks {missing}"
        )
    graphs = [
        [int(size) for size in sizes.split(",") if size.strip()]
        for name, sizes in _GRAPHS.findall(log)
        if name == spec_name
    ]
    if not graphs:
        reasons.append(f"{spec_name}: no decode-graph coverage line")
    elif not all(set(expected_batch_sizes) <= set(found) for found in graphs):
        reasons.append(
            f"{spec_name}: decode graphs {graphs} do not all cover {list(expected_batch_sizes)}"
        )
    return reasons


def baseline_reasons(log: str, ranks: int = TP) -> list[str]:
    reasons = []
    missing = sorted(set(range(ranks)) - {int(rank) for rank in _RANK.findall(log)})
    if missing:
        reasons.append(f"log holds no line of ranks {missing}")
    lines = [line for line in log.splitlines() if _MARK in line]
    if lines:
        reasons.append(f"{len(lines)} megakernel lines, first: {lines[0]!r}")
    return reasons


def extract_number(text: str) -> decimal.Decimal | None:
    final = text.rsplit("</ernie:think>", 1)[-1]
    tail = final.rsplit("####", 1)[-1] if "####" in final else final
    nums = _NUMBER.findall(tail)
    if not nums:
        return None
    try:
        return decimal.Decimal(nums[-1].replace(",", "").rstrip("."))
    except decimal.InvalidOperation:
        return None


class Server:
    def __init__(self, megakernel: bool, logs):
        from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

        self.url, self.megakernel, self.process = DEFAULT_URL_FOR_TEST, megakernel, None
        self._logs, self._log = logs, None

    def log(self) -> str:
        if self._log is not None:
            return self._log
        return "".join(Path(f.name).read_text(errors="replace") for f in self._logs)

    def reasons(self) -> list[str]:
        if self.megakernel:
            return candidate_reasons(self.log())
        return baseline_reasons(self.log())

    def close(self) -> None:
        from sglang.test.test_utils import terminate_and_kill_process_tree

        if self.process is not None:
            terminate_and_kill_process_tree(self.process)
        self._log = self.log()
        for log in self._logs:
            log.close()


@contextlib.contextmanager
def serve(megakernel: bool, extra_env=None, extra_args=()):
    """Launch one arm and tear it down on exit; a launch that fails raises."""
    from sglang.test.test_utils import popen_launch_server

    from sgl_nvidia_mega.plugin import FLAG_CLI

    inherited = sorted(k for k in os.environ if k.startswith(SIMULATED_ACCEPTANCE))
    if inherited:
        raise RuntimeError(
            f"unset {inherited}: accuracy runs on real acceptance, and perf sets its own override"
        )
    env = {**os.environ, **(extra_env or {})}
    server = Server(
        megakernel,
        tuple(tempfile.NamedTemporaryFile("w+", suffix=s) for s in (".out", ".err")),
    )
    try:
        server.process = popen_launch_server(
            MODEL,
            server.url,
            timeout=LAUNCH_TIMEOUT,
            other_args=(ARGS if megakernel else BASELINE_ARGS)
            + ([FLAG_CLI] if megakernel else [])
            + list(extra_args),
            env=env,
            return_stdout_stderr=server._logs,
        )
        yield server
    finally:
        server.close()


def engagement_failures(servers: dict) -> dict:
    return {name: why for name, s in servers.items() if (why := s.reasons())}


def questions(n: int) -> list[dict]:
    from sglang.utils import download_and_cache_file, read_jsonl

    path = os.environ.get(
        "SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K"
    ) or download_and_cache_file(GSM8K_URL)
    rows = list(read_jsonl(path))[:n]
    if n < 1 or len(rows) < n:
        raise ValueError(f"{path} holds {len(rows)} of the {n} questions asked for")
    return rows


def gsm8k(url: str, n: int) -> list[bool]:
    import requests

    results = []
    for row in questions(n):
        r = requests.post(
            url + "/v1/chat/completions",
            json={
                "model": "default",
                "messages": [
                    {
                        "role": "user",
                        "content": row["question"]
                        + "\nSolve step by step, then give the final answer after '####'.",
                    }
                ],
                "temperature": 0,
                "seed": 42,
                "max_tokens": 2048,
            },
            timeout=900,
        )
        r.raise_for_status()
        text = r.json()["choices"][0]["message"].get("content") or ""
        pred = extract_number(text)
        gold = extract_number(row["answer"])
        results.append(pred is not None and gold is not None and pred == gold)
    return results


def passkeys(url: str) -> list[tuple[int, bool]]:
    import requests

    rng, found = random.Random(1), []
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. "
    for _ in range(3):
        key = rng.randint(10000, 99999)
        body = filler * 700
        cut = rng.randint(len(body) // 4, 3 * len(body) // 4)
        prompt = (
            f"{body[:cut]} The pass key is {key}. Remember it. {body[cut:]}\n"
            "What is the pass key? The pass key is"
        )
        r = requests.post(
            url + "/v1/completions",
            json={
                "model": "default",
                "prompt": prompt,
                "max_tokens": 64,
                "temperature": 0,
            },
            timeout=900,
        )
        r.raise_for_status()
        out = r.json()
        found.append(
            (out["usage"]["prompt_tokens"], str(key) in out["choices"][0]["text"])
        )
    return found
