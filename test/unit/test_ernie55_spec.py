# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from sglang.kernels.plugin_kernels.megakernel.spec import (
    MEGAKERNEL_API_VERSION,
    BuildContext,
    Step,
    find_spec,
    register,
)
from sglang.srt.model_executor.forward_mode import ForwardMode

from sgl_nvidia_mega.ernie55.spec import (
    ARCHITECTURE,
    SPEC,
    BuiltErnie55,
    _build,
    _config_disable_reasons,
    _model_disable_reasons,
)


def _valid_cfg(**overrides):
    base = dict(
        tp_size=4,
        attn_cp_size=1,
        attn_dp_size=1,
        ep_size=1,
        moe_dp_size=1,
        disable_custom_all_reduce=False,
        fp8_gemm_runner_backend="auto",
        moe_a2a_backend="none",
        speculative_algorithm="DSPARK",
        speculative_dspark_block_size=5,
        speculative_num_draft_tokens=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _valid_hf_config(**overrides):
    base = dict(
        q_lora_rank=1024,
        hc_mult=4,
        num_experts_per_tok=10,
        quantization_config={"quant_method": "fp8", "expert_dtype": "mxfp4"},
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class TestErnie55Spec(unittest.TestCase):
    def test_api_and_requirements(self):
        self.assertEqual(SPEC.api_version, MEGAKERNEL_API_VERSION)
        self.assertEqual(SPEC.requires.device_targets, {"sm_100", "sm_103"})
        self.assertEqual(SPEC.requires.tp_sizes, {4})
        self.assertEqual(SPEC.requires.resident_blocks, 128)
        self.assertEqual(SPEC.requires.env, {"SGLANG_DSV4_KV_LAYOUT": "v4"})
        self.assertEqual(SPEC.requires.hf_config["hidden_size"], 4096)

    def test_sglang_resolves_registered_spec(self):
        with patch.dict(
            "sglang.kernels.plugin_kernels.megakernel.spec._REGISTRY", {}, clear=True
        ):
            register(
                architecture=ARCHITECTURE, path="sgl_nvidia_mega.ernie55.spec:SPEC"
            )
            for target in ("sm_100", "sm_103"):
                with self.subTest(target=target):
                    spec, reason = find_spec(architectures=[ARCHITECTURE], isa=target)
                    self.assertIs(spec, SPEC)
                    self.assertEqual(reason, "")
            spec, reason = find_spec(architectures=[ARCHITECTURE], isa="sm_107")
            self.assertIsNone(spec)
            self.assertIn("not sm_107", reason)

    def test_build_filters_widths_and_propagates_deadline(self):
        hca_deadline, mla_deadline = Mock(), Mock()
        layers = [
            SimpleNamespace(self_attn=SimpleNamespace(set_wait_deadline=hca_deadline)),
            SimpleNamespace(self_attn=SimpleNamespace(set_wait_deadline=mla_deadline)),
        ]
        model = SimpleNamespace(model=SimpleNamespace(layers=layers))
        built = _build(
            model,
            _valid_hf_config(),
            BuildContext(
                widths=(1, 16, 17),
                tokens_per_request=1,
                deadline_s=15.0,
                binding=object(),
            ),
        )
        self.assertEqual(built.widths, (1, 16))
        self.assertEqual(built.deadline_s, 15.0)
        self.assertIsNone(built.speculative_runtime_hooks)
        hca_deadline.assert_called_once_with(15.0)
        mla_deadline.assert_called_once_with(15.0)

        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                _build(
                    model,
                    _valid_hf_config(),
                    BuildContext(
                        widths=(1,),
                        tokens_per_request=1,
                        deadline_s=bad,
                        binding=object(),
                    ),
                )

    def test_plan_only_covers_captured_decode_steps(self):
        built = BuiltErnie55((1, 4, 16))
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        with patch(
            "sgl_nvidia_mega.ernie55.spec.get_is_capture_mode", return_value=True
        ):
            self.assertEqual(
                built.plan(torch.empty(4, 2), batch), Step(mode="decode", rows=4)
            )
            self.assertIsNone(built.plan(torch.empty(5, 2), batch))
            self.assertIsNone(built.plan(torch.empty(4, 2), batch, None, object()))

    def test_dspark_positional_get_embedding_is_not_pp_proxy(self):
        class _DSparkStub:
            uses_own_vocab_modules = False
            stages = ()

            def forward(
                self,
                input_ids,
                positions,
                forward_batch,
                input_embeds=None,
                get_embedding=False,
                pp_proxy_tensors=None,
            ):
                pass

        built = _build(
            _DSparkStub(),
            None,
            BuildContext(
                widths=(6, 12),
                tokens_per_request=6,
                deadline_s=5.0,
                binding=object(),
            ),
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        with patch(
            "sgl_nvidia_mega.ernie55.spec.get_is_capture_mode", return_value=True
        ):
            self.assertEqual(
                built.plan(torch.empty(5, 2), batch, None, False),
                Step(mode="target_verify", rows=5),
            )
            self.assertIsNone(
                built.plan(torch.empty(5, 2), batch, None, False, object())
            )

    def test_plan_falls_back_for_prefill_and_uncaptured(self):
        built = BuiltErnie55((1, 4))
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        with patch(
            "sgl_nvidia_mega.ernie55.spec.get_is_capture_mode", return_value=True
        ):
            self.assertIsNone(built.plan(torch.empty(4, 2), batch))
        with patch(
            "sgl_nvidia_mega.ernie55.spec.get_is_capture_mode", return_value=False
        ):
            batch.forward_mode = ForwardMode.DECODE
            self.assertIsNone(built.plan(torch.empty(4, 2), batch))

    def test_nextn_admission_and_attention_fallback_refusal(self):
        runtime = SimpleNamespace(prepared=True)
        attn = SimpleNamespace(_max_tokens=16)
        decoder = SimpleNamespace(
            self_attn=attn,
            mlp=SimpleNamespace(experts=object(), _low_latency_moe=runtime),
        )
        model = SimpleNamespace(
            model=SimpleNamespace(decoder=decoder), lm_head=object()
        )
        with patch(
            "sgl_nvidia_mega.ernie55.spec.get_parallel",
            return_value=SimpleNamespace(attn_tp_size=4, moe_tp_size=4),
        ):
            self.assertEqual(_model_disable_reasons(model, None), [])
            attn._max_tokens = 0
            self.assertIn("attention fell back", _model_disable_reasons(model, None)[0])
            attn._max_tokens = 16
            runtime.prepared = False
            self.assertIn("not prepared", _model_disable_reasons(model, None)[0])

    def test_sglang_admits_the_speculative_algorithms_the_decode_serves(self):
        from sglang.srt.environ import envs

        from sgl_nvidia_mega.common.host import host_module

        binding = host_module()
        from sglang.srt.server_args import ServerArgs

        hf = _valid_hf_config(architectures=[ARCHITECTURE], **SPEC.requires.hf_config)
        for algorithm in (None, "DSPARK", "EAGLE", "NEXTN"):
            with (
                self.subTest(algorithm=algorithm),
                patch.object(binding, "find_spec", return_value=(SPEC, "")),
                envs.SGLANG_DSV4_KV_LAYOUT.override("v4"),
            ):
                cfg = ServerArgs(
                    model_path="dummy",
                    tp_size=4,
                    ep_size=1,
                    attn_dp_size=1,
                    attn_cp_size=1,
                    moe_dp_size=1,
                    speculative_algorithm=algorithm,
                    attention_backend="ernie55",
                    kv_cache_dtype="fp8_e4m3",
                    page_size=256,
                    cuda_graph_config=SimpleNamespace(
                        decode=SimpleNamespace(backend="full")
                    ),
                )
                if hasattr(binding, "ForwardBinding"):
                    from sgl_nvidia_mega.binding import BINDING

                    admission = BINDING
                else:
                    admission = binding
                _, reasons = admission.megakernel_disable_reasons(
                    cfg=cfg, hf_config=hf, isa="sm_103"
                )
                self.assertEqual(reasons, [])

    def test_config_refusals(self):
        self.assertEqual(_config_disable_reasons(_valid_cfg(), _valid_hf_config()), [])
        self.assertTrue(
            _config_disable_reasons(
                _valid_cfg(speculative_algorithm="EAGLE3"), _valid_hf_config()
            )
        )
        self.assertTrue(
            _config_disable_reasons(
                _valid_cfg(disable_custom_all_reduce=True), _valid_hf_config()
            )
        )
        self.assertTrue(
            _config_disable_reasons(
                _valid_cfg(fp8_gemm_runner_backend="flashinfer_trtllm"),
                _valid_hf_config(),
            )
        )
        self.assertTrue(
            _config_disable_reasons(
                _valid_cfg(moe_a2a_backend="deepep"), _valid_hf_config()
            )
        )
        self.assertTrue(
            _config_disable_reasons(
                _valid_cfg(speculative_dspark_block_size=16), _valid_hf_config()
            )
        )
        self.assertTrue(
            _config_disable_reasons(
                _valid_cfg(), _valid_hf_config(quantization_config=None)
            )
        )
        self.assertTrue(
            _config_disable_reasons(_valid_cfg(), _valid_hf_config(q_lora_rank=1600))
        )


if __name__ == "__main__":
    unittest.main()
