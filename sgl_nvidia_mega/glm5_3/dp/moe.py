# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Portions Copyright 2023-2024 SGLang Team (Apache-2.0)
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/srt/models/deepseek_v2.py (MoEGate.forward, DeepseekV2MoE.forward_deepep),
# python/sglang/srt/layers/moe/fused_moe_triton/layer.py (FusedMoE.forward_impl) and
# python/sglang/srt/layers/moe/token_dispatcher/flashinfer.py (FlashinferDispatcher.dispatch and combine).
"""The MoE layers of a DP-attention verify step on MK's kernels (step group ``mlp``).

``PushMoe.forward`` runs a MoE layer as SGLang's ``DeepseekV2MoE.forward_deepep`` does
on the FlashInfer all-to-all (decode rows, shared experts on the layer's side stream,
no single-batch overlap), with these kernel slots:

- ``dp.router_tiny_gemm``: the router GEMM runs on the tiny GEMM up to
  ``ROUTER_TINY_GEMM_MAX_ROWS`` rows, where SGLang switches to cuBLAS earlier. The two
  GEMMs sum the products in different orders: the router logits change in the last
  bits (declared numerics change).
- ``dp.push_a2a``: the dispatch and combine run on the push all-to-all
  (``sm103/ep``) when each source's rows fit its inbox; otherwise on SGLang's
  dispatcher. The receive rows, expert ids and weights the expert body reads are the
  FlashInfer dispatch's, except that unrouted slots carry expert id -1, which the
  CuTe DSL runner treats as non-local. The combine sums each row's expert outputs in
  fp32 in rank order.
- ``dp.push_fused_quant`` (with ``dp.push_a2a``): the push dispatch quantizes the
  BF16 rows to NVFP4 itself, bit-identical to FlashInfer's ``fp4_quantize`` with
  linear scales, instead of a separate quantize kernel before it.

Dense layers run the stock MLP body (``executor.DpMlp``).
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn.functional as F

from sgl_nvidia_mega.glm5_3.dp.executor import DpMlp, LayerContext

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/runtime_context.py": (
        "get_parallel",
        '"tp_group"',
        '"attn_tp_size"',
        '"tp_rank"',
    ),
    "srt/layers/dp_attention.py": (
        "get_dp_global_num_tokens",
        "is_allocation_symmetric",
    ),
    "srt/distributed/device_communicators/pynccl_allocator.py": (
        "use_symmetric_memory",
    ),
    "srt/distributed/communication_op.py": ("tensor_model_parallel_all_reduce",),
    "srt/model_executor/runner_backend_utils/breakable_cuda_graph/context.py": (
        "is_in_breakable_cuda_graph",
    ),
    "kernels/ops/gemm/tiny_gemm.py": ("tiny_gemm_bf16",),
    "kernels/ops/gemm/bf16_fp32.py": ("linear_bf16_fp32",),
    "srt/layers/quantization/fp4_utils.py": ("fp4_quantize",),
    "srt/layers/moe/topk.py": (
        "StandardTopKOutput",
        "TopKOutputChecker",
        "format_is_bypassed",
        "to_standard",
        "topk_ids",
        "topk_weights",
        "router_logits",
        "empty_topk_output",
    ),
    "srt/layers/moe/utils.py": ("FlashinferA2ADispatchType", "NVFP4"),
    "srt/layers/moe/token_dispatcher/flashinfer.py": (
        "FlashinferDispatchOutput",
        "dispatch_type",
        '"input_global_scale"',
    ),
    "srt/layers/moe/token_dispatcher/base.py": ("quant_config",),
    "srt/layers/moe/moe_runner/base.py": ("moe_output_buffer_ctx", "inplace"),
    "srt/layers/moe/fused_moe_triton/layer.py": (
        "moe_runner_config",
        "dispatcher",
        "run_moe_core",
        "reduce_results",
        "moe_tp_size",
        "moe_ep_size",
    ),
    # DeepseekV2MoE and MoEGate, whose forward the layer runs
    "srt/models/deepseek_v2.py": (
        "DeepseekV2MoE",
        "_scale_routed_and_add_shared",
        "_forward_shared_experts",
        "gate",
        "weight",
        "tiny_router_gemm_max_tokens",
        "topk",
        "experts",
        "alt_stream",
        "routed_scaling_factor",
        "routed_scaling_factor_fused_in_topk",
        "num_fused_shared_experts",
        "_fuse_shared_experts_inside_sbo",
        "is_hash",
        "ffn_boundary",
        "mlp",
    ),
}

# The SGLang function bodies this module copies, by the digest of their code
# (test/unit/test_contract.py pins them)
SGLANG_MIRRORS = {
    "srt/models/deepseek_v2.py:MoEGate.forward": "72e7c455167adfbf",
    # forward hands a FlashInfer all-to-all layer to forward_deepep
    "srt/models/deepseek_v2.py:DeepseekV2MoE.forward": (
        "5390b85f2e4019eb",
        # SGLang main: a pre-quantized routed input that only ROCm's DP gather sets
        "eaea0a36a01735ec",
    ),
    "srt/models/deepseek_v2.py:DeepseekV2MoE.forward_deepep": (
        "47c4c711fa2cae14",
        # SGLang main: the single-batch-overlap arguments take the runner backend
        # (single-batch overlap is refused)
        "4e606d751d2ade2b",
    ),
    # forward runs forward_impl outside piecewise prefill graphs
    "srt/layers/moe/fused_moe_triton/layer.py:FusedMoE.forward": "8f8872b5ee64da79",
    "srt/layers/moe/fused_moe_triton/layer.py:FusedMoE.forward_impl": "0842f421bde04eed",
    "srt/layers/moe/token_dispatcher/flashinfer.py:FlashinferDispatcher.dispatch": (
        "e1eed8fdb4ea3433"
    ),
    "srt/layers/moe/token_dispatcher/flashinfer.py:FlashinferDispatcher.combine": (
        "6f5ba7281d294200"
    ),
    "srt/layers/moe/token_dispatcher/flashinfer.py:_max_tokens_per_scattered_source": (
        "02a18aa19bcfdab7"
    ),
}

# Rows up to which the tiny GEMM serves the router (GLM-5.3 on GB300: 256 experts x 6144)
ROUTER_TINY_GEMM_MAX_ROWS = 160
# Rows per source the push inbox holds; a call with more runs SGLang's dispatcher
PUSH_MAX_ROWS = 128


def router_tiny_gemm_summary() -> str:
    """What ``dp.router_tiny_gemm`` serves, for the build's startup line."""
    return (
        "dp.router_tiny_gemm: the MoE router GEMM on the tiny GEMM up to "
        f"{ROUTER_TINY_GEMM_MAX_ROWS} rows, cuBLAS above"
    )


def rows_per_source() -> int:
    """Rows each EP source sends in this forward, equal on every rank: the largest
    DP group's tokens over the attention TP size, rounded up (DP attention always
    has the per-group token counts)."""
    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
    from sglang.srt.runtime_context import get_parallel

    tokens = get_dp_global_num_tokens()
    attn_tp = get_parallel().attn_tp_size
    return (max(tokens) + attn_tp - 1) // attn_tp


class PushMoe:
    """Step group ``mlp`` of a DP-attention verify width: the MoE layers on the slots
    built (``transport``: the push all-to-all, or None; ``router_rows``: the router's
    tiny-GEMM cutoff, or None for the layer's own)."""

    def __init__(
        self,
        transport=None,
        *,
        router_rows: Optional[int] = None,
        fused_quant: bool = False,
        mask_padded_rows: bool = False,
    ) -> None:
        self.transport = transport
        self.router_rows = router_rows
        # the push dispatch quantizes (dp.push_fused_quant)
        self.fused_quant = fused_quant and transport is not None
        self._quant_logged: set = set()
        # the router masks the graph's padded rows in its own launch
        # (dp.router_mask_padded_rows: dp.router.route)
        self.mask_padded_rows = mask_padded_rows
        self._dense = DpMlp()

    def forward(self, layer, x, buffer: Optional[torch.Tensor], step: LayerContext):
        """As ``DpMlp.forward``, with the MoE on this group's kernels."""
        from sglang.srt.layers.moe.moe_runner.base import moe_output_buffer_ctx
        from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

        moe = layer.mlp
        if not isinstance(moe, DeepseekV2MoE):
            return self._dense.forward(layer, x, buffer, step)
        if (
            not moe.experts.moe_runner_config.inplace
            and not torch.compiler.is_compiling()
            and isinstance(buffer, torch.Tensor)
        ):
            buffer_ctx = moe_output_buffer_ctx(buffer)
        else:
            buffer_ctx = nullcontext()
        with step.mlp_exit(layer) as ffn_exit, buffer_ctx:
            out = self._moe(moe, x)
        return ffn_exit.finish(out)

    def _moe(self, moe, hidden_states: torch.Tensor) -> torch.Tensor:
        """``DeepseekV2MoE.forward_deepep`` without single-batch overlap or fused
        shared experts (``layer_reasons``)."""
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
            is_in_breakable_cuda_graph,
        )
        from sglang.srt.models.deepseek_v2 import _scale_routed_and_add_shared

        shared_output = None
        if hidden_states.shape[0] > 0:
            router_logits = self._gate(moe.gate, hidden_states)
            if moe.alt_stream is not None:
                moe.alt_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(moe.alt_stream):
                    shared_output = moe._forward_shared_experts(hidden_states)
                    shared_output.record_stream(moe.alt_stream)
                    shared_event = moe.alt_stream.record_event()
                if is_in_breakable_cuda_graph():
                    torch.cuda.current_stream().wait_event(shared_event)
            else:
                shared_output = moe._forward_shared_experts(hidden_states)
            if self.mask_padded_rows:
                from sgl_nvidia_mega.glm5_3.dp import router

                topk_output = router.route(moe.topk, hidden_states, router_logits)
            else:
                topk_output = moe.topk(hidden_states, router_logits)
        else:
            topk_output = moe.topk.empty_topk_output(hidden_states.device)

        final_hidden_states = self._experts(moe.experts, hidden_states, topk_output)

        if (
            hidden_states.shape[0] > 0
            and moe.alt_stream is not None
            and not is_in_breakable_cuda_graph()
        ):
            torch.cuda.current_stream().wait_event(shared_event)

        return _scale_routed_and_add_shared(
            final_hidden_states,
            shared_output,
            routed_scaling_factor=moe.routed_scaling_factor,
            fused_in_topk=moe.routed_scaling_factor_fused_in_topk,
        )

    def _gate(self, gate, hidden_states: torch.Tensor) -> torch.Tensor:
        """``MoEGate.forward`` on CUDA without deterministic inference (refused at
        admission), at this group's tiny-GEMM cutoff."""
        from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
        from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

        if gate.weight.dtype == torch.float32:
            return F.linear(hidden_states.float(), gate.weight)
        rows = self.router_rows
        if rows is None:
            rows = gate.tiny_router_gemm_max_tokens
        if hidden_states.shape[0] <= rows:
            return tiny_gemm_bf16(hidden_states, gate.weight, out_dtype=torch.float32)
        return linear_bf16_fp32(hidden_states, gate.weight)

    def _experts(self, experts, hidden_states: torch.Tensor, topk_output):
        """``FusedMoE.forward_impl`` with the push dispatch and combine, when the push
        takes this forward's rows per source; else SGLang's ``FusedMoE.forward``."""
        from sglang.srt.distributed.communication_op import (
            tensor_model_parallel_all_reduce,
        )
        from sglang.srt.distributed.device_communicators.pynccl_allocator import (
            use_symmetric_memory,
        )
        from sglang.srt.layers.dp_attention import is_allocation_symmetric
        from sglang.srt.runtime_context import get_parallel

        rows = rows_per_source()
        if self.transport is None or not self.transport.takes(rows):
            return experts(hidden_states=hidden_states, topk_output=topk_output)
        origin_hidden_states_dim = hidden_states.shape[-1]
        dispatch_output, sent = self._dispatch(
            experts.dispatcher, hidden_states, topk_output, rows
        )
        combine_input = experts.run_moe_core(dispatch_output=dispatch_output)
        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            final_hidden_states = self._combine(combine_input, sent)
            final_hidden_states = final_hidden_states[
                ..., :origin_hidden_states_dim
            ].contiguous()
        if experts.reduce_results and (
            experts.moe_tp_size > 1 or experts.moe_ep_size > 1
        ):
            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)
        return final_hidden_states

    def _dispatch(
        self, dispatcher, hidden_states: torch.Tensor, topk_output, rows: int
    ):
        """``FlashinferDispatcher.dispatch`` of a decode / verify forward with an NVFP4
        payload (``layer_reasons``), on the push all-to-all. Returns the dispatch
        output and what the combine needs."""
        from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
            FlashinferDispatchOutput,
        )
        from sglang.srt.layers.moe.topk import StandardTopKOutput, TopKOutputChecker
        from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

        output_dtype = hidden_states.dtype
        hidden = hidden_states.shape[-1]
        x = hidden_states
        if TopKOutputChecker.format_is_bypassed(topk_output):
            topk_output = topk_output.to_standard()
        topk_ids = topk_output.topk_ids.to(torch.int32)
        topk_weights = topk_output.topk_weights
        global_scale = dispatcher.quant_config["input_global_scale"]
        if x.shape[0] > 0 and self._quantizes_in_dispatch(x, global_scale):
            # every rank's rows per source are equal, so all ranks take one kernel
            assert rows >= x.shape[0], (rows, x.shape[0])
            x, x_sf, ids_recv, weights_recv = self.transport.dispatch_quant(
                x.contiguous(),
                global_scale.reshape(1),
                topk_ids,
                topk_weights.float(),
                rows,
                early=False,
            )
            output = FlashinferDispatchOutput(
                x,
                x_sf,
                StandardTopKOutput(weights_recv, ids_recv, topk_output.router_logits),
                None,
                output_dtype,
            )
            return output, (ids_recv, topk_ids, rows)
        if x.shape[0] > 0:
            x, x_sf = fp4_quantize(x, global_scale, is_sf_swizzled_layout=False)
        else:
            x = torch.zeros(0, hidden // 2, dtype=torch.uint8, device=x.device)
            x_sf = torch.zeros(0, hidden // 16, dtype=torch.uint8, device=x.device)
        # every source's own rows fit the receive slots it owns
        assert rows >= x.shape[0], (rows, x.shape[0])
        x_sf = x_sf.view(torch.uint8).reshape(x.shape[0], hidden // 16)
        x, x_sf, ids_recv, weights_recv = self.transport.dispatch(
            x, x_sf, topk_ids, topk_weights.float(), rows
        )
        output = FlashinferDispatchOutput(
            x,
            x_sf,
            StandardTopKOutput(weights_recv, ids_recv, topk_output.router_logits),
            None,
            output_dtype,
        )
        return output, (ids_recv, topk_ids, rows)

    def _quantizes_in_dispatch(self, x: torch.Tensor, global_scale) -> bool:
        """Whether the push dispatch quantizes ``x`` (dp.push_fused_quant): BF16 rows
        and one fp32 global scale, the same on every rank. Rank 0 logs each outcome
        once."""
        from sglang.srt.runtime_context import get_parallel

        if not self.fused_quant:
            return False
        why = []
        if x.dtype != torch.bfloat16:
            why.append(f"the MoE input is {x.dtype}, not BF16")
        if global_scale.dtype != torch.float32 or global_scale.numel() != 1:
            why.append("the NVFP4 input global scale is not one fp32 value")
        message = (
            f"not applied: {'; '.join(why)}"
            if why
            else "engaged: the push dispatch quantizes the MoE input"
        )
        if message not in self._quant_logged:
            self._quant_logged.add(message)
            if get_parallel().tp_rank == 0:
                logger.info(
                    "NVIDIA megakernel: GLM-5.3 dp.push_fused_quant %s", message
                )
        return not why

    def _combine(self, combine_input, sent) -> torch.Tensor:
        """The push combine of the expert body's output (``FlashinferDispatcher.combine``
        after a push dispatch)."""
        ids_recv, topk_ids, rows = sent
        hidden_states = combine_input.hidden_states
        if hidden_states.dtype != torch.bfloat16:
            raise TypeError(
                f"the push all-to-all combines BF16 expert output, got {hidden_states.dtype}"
            )
        return self.transport.combine(
            hidden_states.contiguous(), ids_recv, topk_ids, rows
        )


def layer_reasons(model) -> list[str]:
    """This rank's reasons the MoE layers do not take the path ``PushMoe`` copies."""
    from sglang.srt.layers.moe.utils import FlashinferA2ADispatchType
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    inner = model.model
    reasons = []
    for layer in inner.layers[inner.start_layer : inner.end_layer]:
        moe = layer.mlp
        if not isinstance(moe, DeepseekV2MoE):
            continue
        why = []
        if moe.num_fused_shared_experts:
            why.append("fused shared experts")
        if moe._fuse_shared_experts_inside_sbo:
            why.append("shared experts inside single-batch overlap")
        if getattr(moe, "is_hash", False):
            why.append("hash routing")
        dispatcher = moe.experts.dispatcher
        if (
            getattr(dispatcher, "dispatch_type", None)
            != FlashinferA2ADispatchType.NVFP4
        ):
            why.append("the dispatch payload is not NVFP4")
        elif (dispatcher.quant_config or {}).get("input_global_scale") is None:
            why.append("no NVFP4 input global scale")
        if why:
            reasons.append(f"MoE layer {layer.layer_id}: {', '.join(why)}")
    return reasons
