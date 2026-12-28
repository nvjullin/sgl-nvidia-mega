# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import sglang

if not (
    Path(sglang.__file__).resolve().parent
    / "srt/kernel_plugins/nvidia/ernie55_low_latency_binding.py"
).is_file():
    pytest.skip(
        "this SGLang has no ERNIE 5.5 low-latency binding", allow_module_level=True
    )

from sglang.srt.kernel_plugins.nvidia import ernie55_low_latency_binding as binding
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.models import ernie55
from sglang.srt.runtime_context import get_parallel, override_platform
from sglang.test.test_utils import CustomTestCase

from sgl_nvidia_mega.ernie55 import low_latency_gemm as gemm
from sgl_nvidia_mega.ernie55 import low_latency_moe as moe_module
from sgl_nvidia_mega.ernie55.low_latency_moe import Ernie5_5LowLatencyMoE


class TestErnie55LowLatencyMoE(CustomTestCase):
    def test_shared_expert_layout_and_workspace(self):
        config = SimpleNamespace(
            n_routed_experts=2,
            n_shared_experts=1,
            num_experts_per_tok=1,
            norm_topk_prob=True,
            hidden_size=8,
            moe_latent_size=8,
            moe_intermediate_size=8,
            activation_situ_beta=1.0,
            activation_situ_linear_beta=1.0,
            rms_norm_eps=1e-6,
        )
        quant = SimpleNamespace(is_fp4_experts=True)
        for tp_size, shared_group in (
            (1, None),
            (2, "replicated"),
            (4, None),
            (8, "replicated"),
        ):
            halops = Mock()
            with (
                self.subTest(tp_size=tp_size),
                patch.object(binding, "megakernel_enabled", return_value=True),
                override_platform(is_sm100=True),
                get_parallel().override(
                    tp_size=tp_size,
                    moe_tp_size=tp_size,
                    tp_group=Mock(world_size=tp_size),
                ),
                patch.dict(sys.modules, halops=halops),
                patch.object(Ernie5_5LowLatencyMoE, "_workspaces", {}),
                patch.object(gemm.Ernie5_5LowLatencyGemm, "register_hooks"),
                patch.object(ernie55, "TopK"),
                patch.object(ernie55, "get_moe_impl_class"),
                patch.object(ernie55, "Ernie5_5MLP") as shared,
                patch.object(ernie55, "ReplicatedLinear"),
                patch.object(
                    ernie55, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE
                ),
                patch.object(
                    moe_module, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE
                ),
            ):
                ernie55.Ernie5_5Moe(config, 0, quant, "")
                self.assertEqual(
                    shared.call_args.kwargs["parallel_group"], shared_group
                )
                self.assertEqual(
                    halops.get_workspace_for_moe.called, shared_group is None
                )

    def test_non_sm100_or_a2a_uses_stock_layout(self):
        quant = SimpleNamespace(is_fp4_experts=True)
        with (
            override_platform(is_sm100=False),
            get_parallel().override(tp_size=4, moe_tp_size=4),
            patch.object(
                moe_module, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE
            ),
        ):
            self.assertFalse(Ernie5_5LowLatencyMoE.enabled(quant))
        with (
            override_platform(is_sm100=True),
            get_parallel().override(tp_size=1, moe_tp_size=1),
            patch.object(
                moe_module, "get_moe_a2a_backend", return_value=MoeA2ABackend.DEEPEP
            ),
        ):
            self.assertFalse(Ernie5_5LowLatencyMoE.enabled(quant))


if __name__ == "__main__":
    unittest.main()
