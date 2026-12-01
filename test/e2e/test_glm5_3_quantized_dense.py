# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""``ll.moe.quantized_dense`` on GB300 TP4 with nvidia/GLM-5.3-NVFP4, whose dense layers
0-2 hold FP8 linears: the dense layers the slot serves are bitwise SGLang's.

With the slot listed and the test hook ``SGLANG_NVIDIA_MEGAKERNEL_GLM_DENSE_PARITY=1``,
the ``ll.moe`` family build runs, on every rank, each FP8 dense layer's served forward
(``ll/moe.py`` ``dense_forward``) against SGLang's own ``DeepseekV2MLP.forward`` on the
same random input at every row count ``ll.moe`` is built for, and logs one line per
rank (``dense_parity``). The test reads those lines: every (layer, rows) pair must be
bitwise equal. It also checks that the family served the MoE layers (``ll.moe`` among
the composed kernel units), which it cannot without the slot on this checkpoint.

Needs four GB300 GPUs and the checkpoint (``SGLANG_NVIDIA_MEGAKERNEL_E2E_MODEL_PATH``).
"""

import os
import re
import tempfile
import unittest
from pathlib import Path

from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

from sgl_nvidia_mega.glm5_3.ll.moe import DENSE_PARITY_ENV, QUANTIZED_DENSE_UNIT
from sgl_nvidia_mega.glm5_3.runtime import SHIPPED_SLOTS, SLOTS_ENV
from sgl_nvidia_mega.plugin import FLAG_CLI

MODEL = os.environ.get(
    "SGLANG_NVIDIA_MEGAKERNEL_E2E_MODEL_PATH", "nvidia/GLM-5.3-NVFP4"
)
TP = 4
# FP8 dense layers of nvidia/GLM-5.3-NVFP4 (first_k_dense_replace = 3)
DENSE_LAYERS = [0, 1, 2]
LAUNCH_TIMEOUT = 3600
ENV = {
    # the NextN draft step (slot draft) reads the replicated embedding table
    "SGLANG_ENABLE_EMBED_REPLICATION": "1",
    SLOTS_ENV: ",".join(list(SHIPPED_SLOTS) + [QUANTIZED_DENSE_UNIT]),
    DENSE_PARITY_ENV: "1",
}
# The TP4 launch the spec admits, with MTP (EAGLE 4 steps, 5 tokens a request)
ARGS = [
    FLAG_CLI,
    "--trust-remote-code",
    "--tp",
    str(TP),
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--page-size",
    "64",
    "--attention-backend",
    "dsa",
    "--dsa-decode-backend",
    "trtllm",
    "--moe-runner-backend",
    "flashinfer_trtllm",
    "--disable-shared-experts-fusion",
    "--speculative-algorithm",
    "EAGLE",
    "--speculative-num-steps",
    "4",
    "--speculative-eagle-topk",
    "1",
    "--speculative-num-draft-tokens",
    "5",
    "--cuda-graph-max-bs-decode",
    "8",
    "--max-running-requests",
    "8",
] + os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_EXTRA_ARGS", "").split()
# ll/moe.py dense_parity
PARITY = re.compile(
    r"GLM LL MoE dense parity rank=(\d+): (\d+) of (\d+) \(layer, rows\) bitwise "
    r"equal, layers (\[[^\]]*\]), rows \[([^\]]*)\]; differ: (.*)"
)
UNITS = re.compile(r"kernel units \[([^\]]*)\]")


class TestQuantizedDenseIsSGLangs(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.logs = tuple(
            tempfile.NamedTemporaryFile("w+", suffix=s) for s in (".out", ".err")
        )
        cls.process = popen_launch_server(
            MODEL,
            DEFAULT_URL_FOR_TEST,
            timeout=LAUNCH_TIMEOUT,
            other_args=ARGS,
            env={**os.environ, **ENV},
            return_stdout_stderr=cls.logs,
        )

    @classmethod
    def tearDownClass(cls):
        terminate_and_kill_process_tree(cls.process)
        for log in cls.logs:
            log.close()

    def _text(self) -> str:
        return "".join(Path(f.name).read_text(errors="replace") for f in self.logs)

    def test_every_served_dense_layer_is_bitwise_sglangs(self):
        text = self._text()
        # the evidence, for the run's log (pytest -s)
        for line in sorted(set(re.findall(r"GLM LL MoE dense parity rank=.*", text))):
            print(line)
        found = {int(m[0]): m for m in PARITY.findall(text)}
        self.assertEqual(sorted(found), list(range(TP)), "a rank logged no parity line")
        for rank, (_, equal, checked, layers, rows, differ) in found.items():
            with self.subTest(rank=rank):
                self.assertEqual(layers, str(DENSE_LAYERS))
                self.assertTrue(rows.strip(), "no built width was checked")
                self.assertEqual(int(checked), len(DENSE_LAYERS) * len(rows.split(",")))
                self.assertEqual((equal, differ.strip()), (checked, "none"))

    def test_the_moe_layers_are_served(self):
        units = UNITS.findall(self._text())
        self.assertTrue(units, "no composed kernel units were logged")
        self.assertTrue(any("ll.moe" in u for u in units), units)


if __name__ == "__main__":
    unittest.main()
