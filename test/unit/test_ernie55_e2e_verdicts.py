# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
import decimal
import sys
from pathlib import Path

import pytest

E2E = Path(__file__).resolve().parents[1] / "e2e"
if str(E2E) not in sys.path:
    sys.path.insert(0, str(E2E))

import ernie55_server as srv  # noqa: E402


def test_accuracy_and_speed_verdicts():
    acc = srv.accuracy_verdict([True, True, False, True], [True, False, True, True])
    assert acc.b == 1 and acc.c == 1 and acc.verdict == srv.PASS
    assert (
        srv.accuracy_verdict([False, False], [False, False]).verdict == srv.UNAVAILABLE
    )

    spd = srv.speed_verdict([600.0, 605.0, 610.0], [1070.0, 1075.0, 1080.0])
    assert spd.verdict == srv.PASS
    assert (
        srv.speed_verdict([900.0, 910.0, 920.0], [915.0, 930.0, 940.0]).verdict
        == srv.FAIL
    )

    with pytest.raises(ValueError):
        srv.speed_verdict([600.0, 605.0], [1070.0, 1075.0])


def test_extract_number_handles_think_tags_and_markers():
    assert srv.extract_number("reasoning 99</ernie:think>#### 42") == decimal.Decimal(
        "42"
    )
    assert srv.extract_number("The answer is 1,234.5.") == decimal.Decimal("1234.5")
    assert srv.extract_number("no number here") is None


def test_log_engagement_checks():
    cand = "\n".join(
        [
            f"[2026-12-02 00:00:00 TP{r} PID1] NVIDIA megakernel: active ({srv.SPEC_NAME}: rows [6, 12])"
            for r in range(4)
            for _ in range(2)
        ]
        + [
            f"[2026-12-02 00:00:01 TP0 PID1] NVIDIA megakernel: {srv.SPEC_NAME} runs the decode graphs of batch sizes [1] (1 of 1)"
        ]
    )
    assert srv.candidate_reasons(cand) == []
    assert srv.candidate_reasons(cand.replace("TP3", "TP0")) != []

    base = "\n".join(f"[2026-12-02 00:00:00 TP{r} PID1] Load weight" for r in range(4))
    assert srv.baseline_reasons(base) == []
    assert srv.baseline_reasons(base + "\nNVIDIA megakernel: active") != []
