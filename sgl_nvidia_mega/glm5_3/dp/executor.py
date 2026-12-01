# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Portions Copyright 2023-2024 SGLang Team (Apache-2.0)
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/srt/models/deepseek_v2.py (DeepseekV2ForCausalLM.forward, DeepseekV2Model.forward and DeepseekV2DecoderLayer.forward: a target-verify step under DP attention).
"""The GLM-5.3 target's verify step under DP attention, as step groups.

``DpVerify.forward`` takes and returns what ``GlmMoeDsaForCausalLM.forward`` does. It
owns the layer loop and runs each layer as three step groups:

- ``hops.pre_attention``: the layer's attention-input boundary (the residual add and
  input norm, and any attention-TP gather the boundary plans);
- ``attention.forward``: the attention module, up to its (attention-TP partial)
  output, and the top-k indices it hands to the next skip-top-k layer;
- ``hops.post_attention``: the attention-output boundary and the MLP-input boundary
  (the attention-TP reduction, residual add and norm);
- ``mlp.forward``: the dense MLP or MoE (the MoE all-to-all included) inside the
  MLP-output boundary.

The stock bodies below call SGLang's own boundary, attention and MLP modules in
``DeepseekV2DecoderLayer.forward``'s order, so with every group stock the step equals
SGLang's forward bit for bit. Kernel families replace groups per built width.

``plan`` decides from host state that every rank shares: whether the step is a
target-verify forward of a built width that this copy reproduces, captured or one of
the decode graph runner's eager warm-up runs before a capture (which every rank runs
alike). Such a step runs the width's groups, stock where no kernel family serves (with
every slot off, the stock copy runs every captured step); every other step is handed
back (SGLang's forward runs it). Under the test-only parity switch
(``runtime.parity``), the warm-up runs run SGLang's forward and then the stock copy and
log the difference.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
from sglang.kernels.plugin_kernels.nvidia.spec import Step

from sgl_nvidia_mega.glm5_3.runtime import parity

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    # Step, and the BuiltMegakernel members SGLang reads
    "kernels/plugin_kernels/nvidia/spec.py": (
        "Step",
        "mode",
        "rows",
        "view",
        "widths",
        "summary",
        "plan",
        "forward",
    ),
    "srt/kernel_plugins/nvidia/binding.py": ("dp_view",),
    "srt/model_executor/forward_batch_info.py": ("forward_mode", "can_run_tbo"),
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "is_target_verify",
        "is_idle",
    ),
    "srt/model_executor/runner_utils/capture_mode.py": ("get_is_capture_mode",),
    "srt/runtime_context.py": (
        "get_parallel",
        '"attn_tp_size"',
        "get_forward",
        "scoped",
        '"defer_moe_finalize"',
    ),
    "srt/model_executor/cuda_graph_config.py": (
        "check_cuda_graph_backend",
        "Phase",
        "PREFILL",
        "Backend",
        "TC_PIECEWISE",
    ),
    "srt/utils/common.py": ("BumpAllocator",),
    "srt/eplb/expert_distribution.py": (
        "get_global_expert_distribution_recorder",
        "with_current_layer",
    ),
    "srt/layers/attention/dsa/utils.py": ("maybe_prefetch_next_full_attention_kv",),
    "srt/layers/attention/index_topk_share.py": (
        "IndexTopKShareState",
        "topk_indices",
        "update",
    ),
    "srt/layers/layer_boundary/__init__.py": ("get_attn_tp_context",),
    "srt/layers/layer_boundary/adapters/attention.py": (
        "maybe_input_scattered",
        "clear_attn_inputs",
    ),
    "srt/layers/layer_boundary/residual/access.py": ("buffer",),
    "srt/layers/layer_boundary/residual/batch.py": (
        "start",
        "complete_output",
        "final_norm",
    ),
    "srt/layers/layer_boundary/stage.py": (
        "prepare",
        "finish",
        "exit",
        "input_on_attn_tp_slices",
    ),
    "srt/layers/moe/moe_runner/base.py": ("moe_output_buffer_ctx", "inplace"),
    "srt/layers/moe/fused_moe_triton/layer.py": ("moe_runner_config",),
    # GlmMoeDsaForCausalLM / DeepseekV2Model / DeepseekV2DecoderLayer, which the
    # executor stands in for
    "srt/models/deepseek_v2.py": (
        "capture_aux_hidden_states",
        "logits_processor",
        "lm_head",
        "model",
        "embed_tokens",
        "norm",
        "start_layer",
        "end_layer",
        "layers",
        "next_full_attention_layer_id",
        "gemm_output_zero_allocator_size",
        # the residual modules as the model imports them
        "residual_access",
        "residual_batch",
        "attn_boundary",
        "ffn_boundary",
        "_resolve_gfx95_quant_format",
        "self_attn",
        "maybe_use_decode_attn_tp",
        "forward(input_on_attn_tp_slices)",
        "forward(prev_topk_indices)",
        "mlp",
        "experts",
        "DeepseekV2MLP",
        "DeepseekV2MoE",
    ),
}

# The SGLang function bodies this module's stock steps copy, by the digest of their
# code (test/unit/test_contract.py pins them)
SGLANG_MIRRORS = {
    "srt/models/deepseek_v2.py:DeepseekV2ForCausalLM.forward": "bbdd93599bb4ff3d",
    "srt/models/deepseek_v2.py:DeepseekV2Model.forward": "25335aebe84fee87",
    "srt/models/deepseek_v2.py:DeepseekV2DecoderLayer.forward": (
        "228c19b34f667210",
        "900db5edf6e80c13",
    ),
}


@dataclass
class LayerContext:
    """What a step's layers share: the forward batch, the positions and the
    allocators ``DeepseekV2Model.forward`` creates per step."""

    forward_batch: Any
    positions: torch.Tensor
    zero_allocator: Any
    gemm_output_zero_allocator: Any = None
    view: Any = None  # SGLang's ForwardView of the step (None for the stock copy)
    # Hops that hold the residual between layers themselves (hops.TpHops) keep it
    # here (None before the stack's first layer); the MLP group then leaves SGLang's
    # FFN exit out (the next hop or ``hops.finish`` completes the output).
    owns_residual: bool = False
    residual: Optional[torch.Tensor] = None
    # Set by hops.TpHops per layer: the attention input stayed on this rank's slice of
    # the rows (the attention gathers its projection), and the hops' gather of a slice
    # (an attention that runs SGLang's module gathers the input first)
    input_on_slices: bool = False
    gather_input: Any = None
    # the attention group's per-step state (dp.attention.TpAttention.begin / end)
    split_view: Any = None

    def mlp_exit(self, layer):
        """The MLP group's exit scope: SGLang's FFN exit of ``layer``, or (with the
        residual held by the hops) a scope with no deferred MoE finalize whose
        ``finish`` returns the output as it is."""
        if self.owns_residual:
            return _CompleteOutput()
        return layer.ffn_boundary.exit(self.forward_batch)


class _CompleteOutput:
    """An MLP exit whose output is complete: the MoE finalizes in its own call."""

    def __enter__(self):
        from sglang.srt.runtime_context import get_forward

        self._scope = get_forward().scoped(defer_moe_finalize=False)
        self._scope.__enter__()
        return self

    def __exit__(self, *exc_info):
        return self._scope.__exit__(*exc_info)

    def finish(self, hidden):
        return hidden


class DpHops:
    """Stock boundary steps of a layer: SGLang's attention-input, attention-output
    and MLP-input boundaries."""

    owns_residual = False

    def start(self, hidden, step: LayerContext):
        """The stack's input (the embedding, or the NextN draft's projection)."""
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        residual_batch.start(step.forward_batch)
        return hidden

    def finish(self, hidden, norm, step: LayerContext):
        """The stack's output: the last layer's output completed, then ``norm``."""
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        fb = step.forward_batch
        hidden = residual_batch.complete_output(hidden, fb)
        if not fb.forward_mode.is_idle():
            hidden = residual_batch.final_norm(hidden, fb, norm)
        return hidden

    def pre_attention(self, layer, hidden, step: LayerContext):
        """The attention input from the previous layer's output (first layer: the
        embedding)."""
        return layer.attn_boundary.prepare(
            hidden,
            step.forward_batch,
            capture_gathered=None,
            quant_format=layer._resolve_gfx95_quant_format(),
        )

    def post_attention(self, layer, attn_out, step: LayerContext):
        """The MLP input from the attention output."""
        hidden = layer.attn_boundary.finish(attn_out, step.forward_batch)
        return layer.ffn_boundary.prepare(hidden, step.forward_batch)


class DpAttention:
    """Stock attention of a layer: SGLang's attention module, inside its decode
    attention-TP weight context."""

    def forward(self, layer, x, prev_topk_indices, step: LayerContext):
        """The attention output and the top-k indices this layer computed (None
        when it reused the previous layer's)."""
        from sglang.srt.layers.layer_boundary import get_attn_tp_context

        with layer.self_attn.maybe_use_decode_attn_tp(step.forward_batch):
            out = layer.self_attn(
                positions=step.positions,
                hidden_states=x,
                forward_batch=step.forward_batch,
                zero_allocator=step.zero_allocator,
                llama_4_scaling=None,
                input_on_attn_tp_slices=layer.attn_boundary.input_on_attn_tp_slices,
                prev_topk_indices=prev_topk_indices,
            )
        out, topk_indices = out if isinstance(out, tuple) else (out, None)
        get_attn_tp_context().clear_attn_inputs()
        return out, topk_indices


class DpMlp:
    """Stock dense MLP / MoE of a layer, inside SGLang's MLP-output boundary."""

    def forward(self, layer, x, buffer: Optional[torch.Tensor], step: LayerContext):
        """``buffer``: the layer input's storage, dead once the attention input is
        read (an out-of-place MoE may write its output into it)."""
        from sglang.srt.layers.moe.moe_runner.base import moe_output_buffer_ctx
        from sglang.srt.models.deepseek_v2 import DeepseekV2MLP, DeepseekV2MoE

        mlp = layer.mlp
        gemm_zero = (
            None if isinstance(mlp, DeepseekV2MLP) else step.gemm_output_zero_allocator
        )
        if (
            isinstance(mlp, DeepseekV2MoE)
            and not mlp.experts.moe_runner_config.inplace
            and not torch.compiler.is_compiling()
            and isinstance(buffer, torch.Tensor)
        ):
            buffer_ctx = moe_output_buffer_ctx(buffer)
        else:
            buffer_ctx = nullcontext()
        with step.mlp_exit(layer) as ffn_exit, buffer_ctx:
            out = mlp(x, step.forward_batch, gemm_zero)
        return ffn_exit.finish(out)


@dataclass
class DpProviders:
    """The step groups of one width; each stock unless a kernel family serves it."""

    hops: Any = field(default_factory=DpHops)
    attention: Any = field(default_factory=DpAttention)
    mlp: Any = field(default_factory=DpMlp)

    def serves(self) -> bool:
        """Whether any group runs a kernel family instead of its stock body."""
        return not (
            getattr(self.hops, "is_stock", type(self.hops) is DpHops)
            and getattr(self.attention, "is_stock", type(self.attention) is DpAttention)
            and type(self.mlp) is DpMlp
        )

    @staticmethod
    def stock(model=None) -> DpProviders:
        """Every group on its stock body: SGLang's boundary at attention TP 1, its
        copy (``hops.TpHops`` on SGLang's collectives) above; with ``model`` (a target
        verify step served by ``hops.TpHops``) the attention copy too
        (``attention.TpAttention`` on ``AttentionStep``)."""
        from sglang.srt.runtime_context import get_parallel

        from sgl_nvidia_mega.glm5_3.dp.hops import hops_for

        hops = hops_for(get_parallel())
        if model is None or not getattr(hops, "owns_residual", False):
            return DpProviders(hops=hops)
        from sgl_nvidia_mega.glm5_3.dp.attention import TpAttention

        return DpProviders(hops=hops, attention=TpAttention(model))


class DpVerify:
    """One rank's verify steps under DP attention (SGLang's BuiltMegakernel)."""

    # the target offers no speculative entries or graph variants (BuiltMegakernel)
    draft_sampler = None
    draft_loop = None
    draft_extend = None
    begin_draft_round = None
    graph_variants = None
    speculative_runtime_hooks = None

    def __init__(self, lm, providers: dict, *, widths, binding=None) -> None:
        self.lm = lm
        # width -> DpProviders
        self.providers = providers
        self.widths = tuple(sorted(widths))
        # SGLang's MegakernelBinding (BuildContext.binding)
        self.binding = binding

    def summary(self) -> str:
        served = [w for w in self.widths if self.providers[w].serves()]
        stock = [w for w in self.widths if w not in served]
        parts = [f"verify widths {served} on kernels"] if served else []
        if stock:
            parts.append(f"widths {stock} on the stock step copy")
        return "DP attention: " + "; ".join(parts)

    def plan(
        self, input_ids, forward_batch, input_embeds=None, pp_proxy_tensors=None
    ) -> Optional[Step]:
        """The step if this forward is covered, else None (SGLang's forward runs)."""
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        rows = int(input_ids.shape[0])
        if rows not in self.widths or not self._copied(
            forward_batch, input_embeds, pp_proxy_tensors
        ):
            return None
        if torch.cuda.is_current_stream_capturing():
            return Step(mode="target_verify", rows=rows)
        # The decode graph runner's eager warm-up runs before each capture, alike on
        # every rank: they run the groups too (a routing tile the push learns there
        # serves the capture), or the parity check under its switch.
        if get_is_capture_mode():
            return Step(mode="target_verify", rows=rows)
        return None

    def _copied(self, forward_batch, input_embeds, pp_proxy_tensors) -> bool:
        """A DP-attention verify forward that the stock copy reproduces."""
        return (
            forward_batch.forward_mode.is_target_verify()
            and input_embeds is None
            and pp_proxy_tensors is None
            and not getattr(forward_batch, "can_run_tbo", False)
            and not getattr(self.lm, "capture_aux_hidden_states", False)
            and self.binding is not None
            and self.binding.dp_view(forward_batch) is not None
        )

    def forward(
        self,
        step: Step,
        original,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
    ):
        """The covered step (``original``: the model's own forward, bound, for the
        parity check)."""
        if (
            parity.eager_steps_allowed()
            and not torch.cuda.is_current_stream_capturing()
        ):
            # the graph runner's warm-up steps, under the test-only parity switch
            return parity.run(
                self, step, original, input_ids, positions, forward_batch, input_embeds
            )
        return self._logits(
            self.providers[step.rows], input_ids, positions, forward_batch, step.view
        )

    def run_stock(self, step: Step, input_ids, positions, forward_batch):
        """The covered step on every step group's stock body (the parity check)."""
        return self._logits(
            DpProviders.stock(self.lm), input_ids, positions, forward_batch, step.view
        )

    @torch.no_grad()
    def _logits(self, providers, input_ids, positions, forward_batch, view):
        """``DeepseekV2ForCausalLM.forward`` on a covered step, on ``providers``."""
        from sglang.srt.layers.layer_boundary import get_attn_tp_context

        lm = self.lm
        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            hidden = self._stack(providers, input_ids, positions, forward_batch, view)
        return lm.logits_processor(input_ids, hidden, lm.lm_head, forward_batch, None)

    def _stack(self, providers, input_ids, positions, forward_batch, view):
        """``DeepseekV2Model.forward`` on a covered step (one pipeline stage, no input
        embeddings, no two-batch overlap, no auxiliary hidden states), on
        ``providers``."""
        from sglang.srt.eplb.expert_distribution import (
            get_global_expert_distribution_recorder,
        )
        from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
        from sglang.srt.model_executor.cuda_graph_config import (
            Backend,
            Phase,
            check_cuda_graph_backend,
        )
        from sglang.srt.utils.common import BumpAllocator

        mm = self.lm.model
        device = positions.device
        gemm_zero_size = getattr(mm, "gemm_output_zero_allocator_size", 0)
        step = LayerContext(
            forward_batch=forward_batch,
            positions=positions,
            zero_allocator=BumpAllocator(
                buffer_size=(mm.end_layer - mm.start_layer) * 2,
                dtype=torch.float32,
                device=device,
            ),
            gemm_output_zero_allocator=(
                BumpAllocator(
                    buffer_size=gemm_zero_size, dtype=torch.float32, device=device
                )
                if gemm_zero_size > 0
                else None
            ),
            view=view,
            owns_residual=providers.hops.owns_residual,
        )
        hidden = providers.hops.start(mm.embed_tokens(input_ids), step)
        begin = getattr(providers.attention, "begin", None)
        if begin is not None:
            begin(step)
        topk_share = IndexTopKShareState(forward_batch, None)
        no_layer_context = check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
        recorder = get_global_expert_distribution_recorder()
        for i in range(mm.start_layer, mm.end_layer):
            layer = mm.layers[i]
            ctx = nullcontext() if no_layer_context else recorder.with_current_layer(i)
            with ctx:
                hidden, topk_indices = run_layer(
                    providers,
                    layer,
                    hidden,
                    topk_share.topk_indices,
                    mm.next_full_attention_layer_id.get(i),
                    step,
                )
                topk_share.update(topk_indices)
        end = getattr(providers.attention, "end", None)
        if end is not None:
            end(step)
        return providers.hops.finish(hidden, mm.norm, step)


def run_layer(
    providers, layer, hidden, prev_topk_indices, next_full_attention_layer_id, step
):
    """``DeepseekV2DecoderLayer.forward`` of one layer on ``providers``' step groups:
    the layer output and the top-k indices it computed (None when it reused
    ``prev_topk_indices``)."""
    from sglang.srt.layers.attention.dsa.utils import (
        maybe_prefetch_next_full_attention_kv,
    )
    from sglang.srt.layers.layer_boundary.residual import access as residual_access

    # The consumed layer output's storage may take this layer's MoE output.
    buffer = residual_access.buffer(hidden)
    x = providers.hops.pre_attention(layer, hidden, step)
    out, topk_indices = providers.attention.forward(layer, x, prev_topk_indices, step)
    maybe_prefetch_next_full_attention_kv(
        step.forward_batch, next_full_attention_layer_id
    )
    x = providers.hops.post_attention(layer, out, step)
    return providers.mlp.forward(layer, x, buffer, step), topk_indices
