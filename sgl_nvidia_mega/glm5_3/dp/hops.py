# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Portions Copyright 2023-2024 SGLang Team (Apache-2.0)
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/srt/layers/layer_boundary/ (the ordinary DP-attention boundary at attention TP > 1:
# ops.attn_tp_reduce_scatter, ops.update_attn_tp_gather_output, adapters.attention.attn_tp_gather,
# prepare._attn_tp_reduce_scatter_update_read, prepare._attn_input_default,
# residual.add_norm._update_and_read_residual_plain).
"""The boundaries of a DP-attention step at attention TP > 1, with the residual held
by the step (``LayerContext.residual``) instead of SGLang's residual stream.

A DP group's R rows (R a multiple of the attention TP size T) are split over its T
ranks: rank r owns rows [r R/T, (r + 1) R/T), its "slice". SGLang's boundary (the
ordinary variant, which every DP-attention batch takes) runs:

- stack start: the embedding (or the NextN draft's projection), R rows alike on the
  group's ranks, is the residual; the first layer's attention input is its plain
  RMSNorm;
- attention: R rows in, R rows of partial sums over the group out;
- MLP input: the reduce-scatter of the attention output onto this rank's slice
  (written into the slice's view of the attention output), the residual sliced the
  same way while it is still on R rows, then the fused residual add + RMSNorm in place;
- MLP output: complete on the slice (the MoE's all-to-all returns this rank's rows);
- next attention input: the fused add + RMSNorm on the slice in place, then the
  all-gather of the normed rows into the local DP buffer (R rows);
- stack end: the output added into the residual (slice), the all-gather, the plain
  final RMSNorm on R rows.

``TpHops`` runs exactly those steps with SGLang's own norm modules and collectives, so
with ``collectives`` None it is SGLang's boundary bit for bit (the stock copy at
attention TP > 1). With an attention-TP push (``dp.attn_tp.AttnTpPush``: slot
``dp.attn_tp_push``) the gathers and reduce-scatters it takes run on the push kernels
(a gather is a copy; the push reduce-scatter sums the T partials in rank order), and
with ``fused_rs_norm`` (slot ``dp.attn_tp_fused_rs_norm``) the MLP input's
reduce-scatter, add and norm run as one kernel (its residual equals the separate
steps', the normed output may differ in the last bits: the sum of squares is reduced
in another order). With ``early_norm`` (slot ``dp.attn_tp_input_norm_early``) a
layer's input add + RMSNorm on the slice runs on this package's copy of SGLang's kernel
(``sm103/attn_tp/rmsnorm_early``, bit for bit) that lets the next PDL launch start when
it starts, where that launch is the qkv_a push GEMM (which waits before reading it).
"""

from __future__ import annotations

from typing import Optional

import torch

from sgl_nvidia_mega.glm5_3.dp.executor import LayerContext

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/runtime_context.py": (
        "get_parallel",
        '"attn_tp_group"',
        '"attn_tp_size"',
        '"attn_tp_rank"',
    ),
    "srt/arg_groups/fields/*.py": ("moe_dense_tp_size",),
    "srt/layers/dp_attention.py": (
        "attn_tp_all_gather_into_tensor",
        "attn_tp_reduce_scatter_tensor",
        "get_local_dp_buffer",
        "get_local_dp_buffer(hidden_size)",
    ),
    "srt/layers/layer_boundary/__init__.py": ("get_attn_tp_context",),
    "srt/layers/layer_boundary/adapters/attention.py": (
        "AttentionInputs",
        "set_attn_inputs",
        "attn_tp_slice",
    ),
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "is_idle",
    ),
    # the decoder layer's norms and its attention's QKV hook
    "srt/models/deepseek_v2.py": (
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn",
        "prepare_qkv_latent",
    ),
}

# The SGLang function bodies the steps copy, by the digest of their code
# (test/unit/test_contract.py pins them)
SGLANG_MIRRORS = {
    "srt/layers/layer_boundary/ops.py:attn_tp_reduce_scatter": "df1451f1aab3e2d2",
    "srt/layers/layer_boundary/ops.py:update_attn_tp_gather_output": "ed72251cf1233f47",
    "srt/layers/layer_boundary/adapters/attention.py:attn_tp_gather": "2e8e20430c8f7c74",
    "srt/layers/layer_boundary/prepare.py:_attn_tp_reduce_scatter_update_read": "70c8a8f4fcd35c5c",
    "srt/layers/layer_boundary/prepare.py:_attn_input_default": "5a935c7ebb395d50",
    "srt/layers/layer_boundary/residual/add_norm.py:_update_and_read_residual_plain": (
        "4d97834b2f09f7c1"
    ),
}


class TpHops:
    """Step group ``hops`` of a DP-attention step at attention TP > 1 (see the
    module docstring); it holds the residual on ``LayerContext.residual``."""

    owns_residual = True

    def __init__(
        self,
        collectives=None,
        *,
        fused_rs_norm: bool = False,
        slice_inputs: frozenset = frozenset(),
    ) -> None:
        # dp.attn_tp.AttnTpPush, or None for SGLang's collectives
        self.collectives = collectives
        self.fused_rs_norm = fused_rs_norm and collectives is not None
        # layer ids whose attention gathers its qkv_a projection instead of its input
        # (dp.qkv_a): their input stays on this rank's slice
        self.slice_inputs = frozenset(slice_inputs)
        # (layer ids, pushes(layer, x, step)) set by the build: the layers of
        # slice_inputs whose input norm may trigger early, where ``pushes`` says the
        # step's next launch is the qkv_a push GEMM on x
        self.early_norm = None

    @property
    def is_stock(self) -> bool:
        """Whether these are SGLang's boundary steps bit for bit."""
        return (
            self.collectives is None
            and not self.slice_inputs
            and self.early_norm is None
        )

    def start(self, hidden, step: LayerContext):
        """The stack's input (R rows); it becomes the residual at the first layer."""
        step.residual = None
        step.gather_input = self.gather
        return hidden

    def pre_attention(self, layer, hidden, step: LayerContext):
        """The attention input (R rows) from the previous layer's output (this
        rank's slice), or from the stack's input at the first layer."""
        from sglang.srt.layers.layer_boundary import get_attn_tp_context
        from sglang.srt.layers.layer_boundary.adapters.attention import (
            AttentionInputs,
        )

        norm = layer.input_layernorm
        step.input_on_slices = False
        if step.residual is None:
            # The stack's first layer: the plain norm of its R rows (an empty batch
            # skips it), which stay the residual.
            x = hidden if hidden.shape[0] == 0 else norm(hidden)
            step.residual = hidden
        else:
            if hidden.shape[0] == 0:
                x = step.residual = hidden
            elif self._triggers_early(layer, hidden, step):
                from sgl_nvidia_mega.glm5_3.sm103.attn_tp.rmsnorm_early import (
                    fused_add_rmsnorm_early,
                )

                fused_add_rmsnorm_early(
                    hidden, step.residual, norm.weight.data, norm.variance_epsilon
                )
                x = hidden
            else:
                # residual += output; x = norm(residual), both in place on the slice
                x, step.residual = norm(hidden, step.residual, None)
            if layer.self_attn.layer_id in self.slice_inputs:
                step.input_on_slices = True
            else:
                x = self.gather(x)
        get_attn_tp_context().set_attn_inputs(
            AttentionInputs(x, step.forward_batch, layer.self_attn.prepare_qkv_latent)
        )
        return x

    def _triggers_early(self, layer, hidden, step: LayerContext) -> bool:
        """Whether this layer's input norm runs the early-trigger kernel: a served
        layer whose input stays on the slice, a row count the build compiled, and the
        qkv_a push GEMM as the step's next launch (host state only)."""
        if self.early_norm is None:
            return False
        layers, pushes = self.early_norm
        from sgl_nvidia_mega.glm5_3.sm103.attn_tp.rmsnorm_early import built

        return (
            layer.self_attn.layer_id in layers
            and built(hidden.shape[-1], hidden.dtype, hidden.shape[0])
            and pushes(layer, hidden, step)
        )

    def post_attention(self, layer, attn_out, step: LayerContext):
        """The MLP input (this rank's slice) from the attention output (R rows of
        partial sums over the group)."""
        from sglang.srt.layers.layer_boundary.adapters.attention import attn_tp_slice

        norm = layer.post_attention_layernorm
        residual = step.residual
        if self.fused_rs_norm:
            fused = self.collectives.reduce_scatter_add_rmsnorm(
                attn_out, residual, norm
            )
            if fused is not None:
                x, step.residual = fused
                return x
        x = self.reduce_scatter(attn_out)
        if residual.shape[0] == attn_out.shape[0]:
            # still on R rows (after the stack's first attention): slice it alike
            residual = attn_tp_slice(residual)
        if x.shape[0] == 0:
            step.residual = x
            return x
        x, step.residual = norm(x, residual, None)
        return x

    def finish(self, hidden, norm, step: LayerContext):
        """The stack's output: the last layer's output (this rank's slice) added into
        the residual and gathered to R rows, then ``norm`` (an idle batch: no norm)."""
        hidden += step.residual
        step.residual = None
        hidden = self.gather(hidden)
        if step.forward_batch.forward_mode.is_idle():
            return hidden
        return norm(hidden)

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's slice gathered into the R rows of the local DP buffer."""
        from sglang.srt.layers.dp_attention import (
            attn_tp_all_gather_into_tensor,
            get_local_dp_buffer,
        )
        from sglang.srt.runtime_context import get_parallel

        out = get_local_dp_buffer(get_parallel().attn_tp_group, hidden_size=x.shape[-1])
        if self.collectives is None or not self.collectives.all_gather(out, x):
            attn_tp_all_gather_into_tensor(out, x)
        return out

    def reduce_scatter(self, x: torch.Tensor) -> torch.Tensor:
        """The sum of the group's partials of ``x`` (R rows) on this rank's slice,
        written into the slice's view of ``x``."""
        from sglang.srt.layers.dp_attention import attn_tp_reduce_scatter_tensor
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        local = x.tensor_split(parallel.attn_tp_size)[parallel.attn_tp_rank]
        if self.collectives is None or not self.collectives.reduce_scatter(local, x):
            attn_tp_reduce_scatter_tensor(local, x)
        return local


def hops_for(
    parallel,
    collectives=None,
    *,
    fused_rs_norm: bool = False,
    slice_inputs: frozenset = frozenset(),
):
    """The ``hops`` group of a DP-attention step on SGLang's parallel state
    (``get_parallel()``): ``TpHops`` at attention TP > 1 with the dense layers' MLP on
    each rank's slice (``moe_dense_tp_size`` 1; the boundary it copies), else SGLang's
    boundary (``executor.DpHops``)."""
    from sgl_nvidia_mega.glm5_3.dp.executor import DpHops

    if tp_hops_reason(parallel) is not None:
        return DpHops()
    return TpHops(collectives, fused_rs_norm=fused_rs_norm, slice_inputs=slice_inputs)


def tp_hops_reason(parallel) -> Optional[str]:
    """Why ``TpHops`` does not serve this setup (None if it does)."""
    if parallel.attn_tp_size == 1:
        return "attention TP 1"
    if parallel.moe_dense_tp_size != 1:
        return (
            f"the dense layers' MLP runs at TP {parallel.moe_dense_tp_size} over the "
            "DP-gathered rows (served at moe_dense_tp_size 1)"
        )
    return None


# The attention-TP push collectives of this process (one per attention-TP group: the
# target and the NextN draft share its workspace and phase word), made by the first build
# that asks for them.
_PUSH = {}


def attn_tp_collectives(parallel, *, rows, **flags) -> object:
    """The process's ``dp.attn_tp.AttnTpPush`` on SGLang's attention-TP group, made on
    first use with ``flags`` (its constructor's: the fused RS + norm and the push GEMMs;
    a collective: it requests the group's workspace) and built for the group row counts
    ``rows`` (each call adds its rows; later calls' flags are ignored)."""
    from sgl_nvidia_mega.glm5_3.dp.attn_tp import AttnTpPush

    push = _PUSH.get("attn_tp")
    if push is None:
        push = _PUSH["attn_tp"] = AttnTpPush(parallel.attn_tp_group, **flags)
    push.build(rows)
    return push


def build_hops(parallel, slots, rows, *, slice_inputs=frozenset(), **flags):
    """The ``hops`` group a build serves ``rows`` (DP group row counts) with: ``hops_for``
    with the attention-TP push collectives when slot ``dp.attn_tp_push`` is requested
    and ``TpHops`` serves the setup (``flags``: the collectives' push GEMMs, for the
    first build). Returns (hops, collectives or None)."""
    if tp_hops_reason(parallel) is not None:
        return hops_for(parallel), None
    if "dp.attn_tp_push" not in slots:
        return hops_for(parallel, slice_inputs=slice_inputs), None
    fused = "dp.attn_tp_fused_rs_norm" in slots
    push = attn_tp_collectives(parallel, rows=rows, fused_rs_norm=fused, **flags)
    hops = hops_for(parallel, push, fused_rs_norm=fused, slice_inputs=slice_inputs)
    return hops, push
