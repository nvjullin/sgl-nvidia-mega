# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The stock attention step's query buffer on CPU: it asks SGLang's
``MQALayer._kernel_num_heads`` for the query width with the forward's attention
backend, as ``MQALayer.forward`` does, and pads to that width."""

import importlib
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

# the attention package's step() shadows its step module
step = importlib.import_module("sgl_nvidia_mega.deepseek_v41.attention.step")


def _step(width: int):
    seen = []

    def kernel_num_heads(num_tokens, attn_backend):
        seen.append((num_tokens, attn_backend))
        return width

    attn = SimpleNamespace(
        n_local_heads=32, head_dim=512, _kernel_num_heads=kernel_num_heads
    )
    st = step.AttentionStep.__new__(step.AttentionStep)
    st.attn = attn
    return st, seen


@pytest.mark.parametrize("width", [32, 64])
def test_the_query_width_comes_from_the_forwards_attention_backend(width):
    backend = SimpleNamespace(forward_metadata=SimpleNamespace(q_pad_buffer=None))
    view = SimpleNamespace(metadata=backend.forward_metadata)
    st, seen = _step(width)
    x = torch.zeros(3, 7, dtype=torch.bfloat16)
    with forward_context(ForwardContext(attn_backend=backend)):
        heads, q_padded, q_out, tp_slice = st._query_buffer(x, view)
    assert seen == [(3, backend)]
    assert heads == width
    if width == 32:
        assert q_padded is None and q_out is None and tp_slice == slice(None)
        return
    assert q_padded.shape == (3, 64, 512) and q_padded.dtype == torch.bfloat16
    assert not q_padded.any()
    assert backend.forward_metadata.q_pad_buffer is q_padded
    assert tp_slice == slice(0, 32) and q_out.shape == (3, 32, 512)
