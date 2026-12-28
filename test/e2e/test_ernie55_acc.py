# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
"""Paired accuracy of ERNIE 5.5 Flash with --enable-megakernel vs native SGLang."""

import os
import unittest

import ernie55_server as srv
from sglang.test.test_utils import CustomTestCase

QUESTIONS = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K_QUESTIONS", "200"))


class TestErnie55AccuracyAgainstNativeSGLang(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.servers, cls.answers, cls.keys = {}, {}, {}
        for arm, megakernel in srv.ARMS.items():
            with srv.serve(megakernel) as server:
                cls.servers[arm] = server
                cls.answers[arm] = srv.gsm8k(server.url, QUESTIONS)
                cls.keys[arm] = srv.passkeys(server.url)
        cls.verdict = srv.accuracy_verdict(
            cls.answers[srv.BASELINE], cls.answers[srv.CANDIDATE]
        )
        print(
            f"\n{srv.CASE}; GSM8K {cls.verdict.baseline}/{cls.verdict.questions} -> "
            f"{cls.verdict.candidate}/{cls.verdict.questions} "
            f"(b={cls.verdict.b}, c={cls.verdict.c}, bound={cls.verdict.bound}, "
            f"verdict={cls.verdict.verdict})",
            flush=True,
        )

    def test_gsm8k_one_request_at_a_time(self):
        self.assertEqual(self.verdict.verdict, srv.PASS, self.verdict)

    def test_passkey_at_13k_tokens(self):
        baseline, candidate = self.keys[srv.BASELINE], self.keys[srv.CANDIDATE]
        for tokens, _ in baseline + candidate:
            self.assertGreater(tokens, 12000)
        self.assertTrue(
            any(found for _, found in baseline),
            "unavailable: baseline retrieves no pass key",
        )
        lost = [
            i
            for i, ((_, b), (_, c)) in enumerate(zip(baseline, candidate))
            if b and not c
        ]
        self.assertEqual(lost, [], "keys only baseline retrieves")

    def test_only_the_candidate_runs_the_megakernel(self):
        self.assertEqual(srv.engagement_failures(self.servers), {})


if __name__ == "__main__":
    unittest.main()
