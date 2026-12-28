# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
"""Paired decode speed of ERNIE 5.5 Flash with --enable-megakernel vs native SGLang."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import ernie55_server as srv
from sglang.test.test_utils import CustomTestCase

STATIC_TABLE = Path(__file__).resolve().parents[2] / "benchmark" / "static_table.py"
ISL = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_ISL", "8192"))
OSL = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_OSL", "1024"))
PASSES = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_PASSES", "3"))
PASS_TIMEOUT = 1800
MEASUREMENT_ENV = {
    "SGLANG_SIMULATE_ACC_LEN": os.environ.get(
        "SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_ACC_LEN", "5.5"
    ),
    "SGLANG_SIMULATE_ACC_GREEDY": "1",
    "SGLANG_DSPARK_SIMULATE_FOLD": "1",
}


def _static_table(url: str, out: Path, salt: str) -> float:
    command = [
        sys.executable,
        str(STATIC_TABLE),
        "--base-url",
        url,
        "--isl",
        str(ISL),
        "--osl",
        str(OSL),
        "--conc",
        "1",
        "--salt",
        salt,
        "--label",
        f"{out.parent.name}-{out.name}",
        "--out",
        str(out),
    ]
    subprocess.run(command, check=True, timeout=PASS_TIMEOUT)
    rows = [
        json.loads(line)
        for line in (out / "summary.jsonl").read_text().splitlines()
        if line.strip()
    ]
    points = {row["conc"]: row["tps_user_p50"] for row in rows}
    if 1 not in points:
        raise RuntimeError(f"{out.name} did not report conc=1: {points}")
    return float(points[1])


def _measure(url: str, out: Path) -> list[float]:
    _static_table(url, out / "warm-up", salt="warm-up")
    return [
        _static_table(url, out / f"r{i}", salt=f"r{i}") for i in range(1, PASSES + 1)
    ]


class TestErnie55PerformanceAgainstNativeSGLang(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if PASSES < srv.MIN_PASSES:
            raise ValueError(f"{PASSES} passes; need at least {srv.MIN_PASSES}")
        cls.servers, cls.passes = {}, {}
        with tempfile.TemporaryDirectory() as out:
            for arm, megakernel in srv.ARMS.items():
                with srv.serve(megakernel, extra_env=MEASUREMENT_ENV) as server:
                    cls.servers[arm] = server
                    cls.passes[arm] = _measure(
                        server.url, Path(out) / arm.replace(" ", "-")
                    )
        cls.verdict = srv.speed_verdict(
            cls.passes[srv.BASELINE], cls.passes[srv.CANDIDATE]
        )
        print(
            f"\n{srv.CASE}; ISL={ISL} OSL={OSL} conc=1 {MEASUREMENT_ENV}; "
            f"baseline={cls.verdict.baseline_mean:.1f} tok/s/user "
            f"candidate={cls.verdict.candidate_mean:.1f} tok/s/user "
            f"({100 * cls.verdict.change:+.1f}%, verdict={cls.verdict.verdict})",
            flush=True,
        )

    def test_one_request_is_faster_than_native(self):
        self.assertEqual(self.verdict.verdict, srv.PASS, self.verdict)

    def test_only_the_candidate_runs_the_megakernel(self):
        self.assertEqual(srv.engagement_failures(self.servers), {})


if __name__ == "__main__":
    unittest.main()
