# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import sglang
import torch

if not (
    Path(sglang.__file__).resolve().parent
    / "srt/kernel_plugins/nvidia/ernie55_low_latency_binding.py"
).is_file():
    pytest.skip(
        "this SGLang has no ERNIE 5.5 low-latency binding", allow_module_level=True
    )

from sglang.srt.layers.attention.ernie55_backend import Ernie5_5AttnBackend
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import override_platform
from sglang.test.test_utils import CustomTestCase

from sgl_nvidia_mega.ernie55 import low_latency_attention as attention


class TestErnie55LowLatencyAttention(CustomTestCase):
    def test_hca_weight_hook_and_decode_dispatch(self):
        comm = Mock(
            spec=attention.CustomAllReduceV2, disabled=False, _max_push_size=65536
        )
        group = SimpleNamespace(ca_comm=comm, world_size=4)
        parallel = SimpleNamespace(attn_tp_size=group.world_size, tp_group=group)
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        hca = attention.Ernie5_5LowLatencyHcaAttention
        parent = attention.Ernie5_5HcaAttention

        for sm100, wo_a_fp8, fused_qkv, streams, enabled in (
            (False, True, True, [object(), object(), object()], False),
            (True, False, True, [object(), object(), object()], False),
            (True, True, False, [object(), object(), object()], False),
            (True, True, True, [object(), object()], False),
            (True, True, True, [object(), object(), object()], True),
        ):
            original = Mock()

            def init_projections(layer, *_):
                torch.nn.Module.__init__(layer)
                layer.n_local_heads, layer.head_dim = 16, 512
                layer.wo_a_fp8 = wo_a_fp8
                layer.fuse_wqa_wkv = fused_qkv
                layer.wo_a = Mock(
                    quant_method=Mock(process_weights_after_loading=original)
                )

            with (
                self.subTest(
                    sm100=sm100,
                    wo_a_fp8=wo_a_fp8,
                    fused_qkv=fused_qkv,
                    n_streams=len(streams),
                ),
                override_platform(is_sm100=sm100),
                patch.object(attention, "get_parallel", return_value=parallel),
                patch.object(attention, "get_is_capture_mode", return_value=True),
                patch.object(parent, "__init__", init_projections),
                patch.object(parent, "forward") as stock,
                patch.object(hca, "_low_latency_forward") as fused,
            ):
                attn = hca(None, 0, None, "", alt_streams=streams)
                hook = attn.wo_a.quant_method.process_weights_after_loading
                self.assertEqual(hook is not original, enabled)
                for tokens, fits in ((4, True), (5, False)):
                    output = attn(torch.empty(tokens, 1), None, batch)
                    self.assertIs(
                        output, (fused if enabled and fits else stock).return_value
                    )
                attn.set_wait_deadline(12.5)
                self.assertEqual(attn._deadline_s, 12.5)
                with self.assertRaises(ValueError):
                    attn.set_wait_deadline(0)

    def test_mla_decode_dispatch_and_fallbacks(self):
        mla = attention.Ernie5_5LowLatencyMlaAttention
        comm = Mock(
            spec=attention.CustomAllReduceV2, disabled=False, _max_push_size=65536
        )
        group = SimpleNamespace(ca_comm=comm, world_size=4)
        parallel = SimpleNamespace(attn_tp_size=4, tp_group=group)
        backend = Ernie5_5AttnBackend.__new__(Ernie5_5AttnBackend)
        dsa = backend.mla_attn_backend = SimpleNamespace()

        def init_projections(layer, *_):
            torch.nn.Module.__init__(layer)
            layer.num_local_heads, layer.v_head_dim = 16, 256
            layer.indexer = SimpleNamespace(use_dsa_indexer_fusion=True)
            layer.kv_cache_dtype = "fp8_e4m3"
            layer.q_b_proj = Mock()

        with (
            override_platform(is_sm100=True),
            patch.object(attention, "get_parallel", return_value=parallel),
            patch.object(attention, "get_is_capture_mode", return_value=True),
            patch.object(attention.Ernie5_5MlaAttention, "__init__", init_projections),
            patch.object(attention.DeepseekV2AttentionMLA, "forward") as stock,
            patch.object(mla, "_low_latency_forward") as fused,
            forward_context(ForwardContext(attn_backend=backend)),
        ):
            short = mla(None, 0, None, "", alt_streams=[object(), object()])
            self.assertEqual(short._max_tokens, 0)

            attn = mla(None, 0, None, "", alt_streams=[None, object(), object()])
            attn.set_wait_deadline(20.0)
            self.assertEqual(attn._deadline_s, 20.0)
            with self.assertRaises(ValueError):
                attn.set_wait_deadline(float("nan"))
            stock.return_value = (torch.zeros(8, 4), None)
            for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
                batch = SimpleNamespace(forward_mode=mode)
                for fused_topk, hisparse, tokens, fast in (
                    (False, None, 8, False),
                    (True, object(), 8, False),
                    (True, None, 8, True),
                    (True, None, 9, False),
                ):
                    with self.subTest(
                        mode=mode,
                        fused_topk=fused_topk,
                        tokens=tokens,
                        hisparse=hisparse is not None,
                    ):
                        dsa.use_fused_topk = fused_topk
                        dsa.hisparse_coordinator = hisparse
                        out = attn(
                            None,
                            torch.empty(tokens, 1),
                            batch,
                            None,
                            x_quant=object(),
                            defer_all_reduce=True,
                        )
                        self.assertIs(
                            out.partial,
                            fused.return_value if fast else stock.return_value[0],
                        )
            plain_tensor = torch.ones(4, 4)
            stock.return_value = plain_tensor
            dsa.use_fused_topk = False
            out = attn(
                None,
                torch.empty(4, 1),
                SimpleNamespace(forward_mode=ForwardMode.EXTEND),
                None,
                x_quant=object(),
                defer_all_reduce=True,
            )
            self.assertIs(out.partial, plain_tensor)


if __name__ == "__main__":
    unittest.main()
