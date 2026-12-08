# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The qkv_a projection of a DP-attention verify step at attention TP > 1, gathered
after the GEMM (slot ``dp.attn_tp_qkv_a_gather``) and pushed from its epilogue (slot
``dp.attn_tp_qkv_a_push``).

SGLang gathers each layer's 6144-wide attention input over the attention-TP group, then
projects all of the group's rows ([q_lora | kv_lora + rope], and the indexer's
[key | head gate] in a second GEMM). With the gather slot, a layer whose input is on
this rank's slice of the rows projects only its slice with one merged weight
``[fused_qkv_a | indexer wk_weights_proj]`` (2784 rows; 2624 on a skip-top-k layer, which
has no indexer) and gathers the 2784-wide projection instead. The merged weight is
SGLang's own parameters moved into one storage at build (``relayout_weights``); the
modules keep views of it. The stack's first layer (its input on all rows) projects its
rows with the merged weight and gathers nothing. With the push slot, the GEMM (warp
split-K) stores its rows into every rank's all-gather slot from its epilogue and the
receive also writes the q_a / kv_a RMSNorms (``dp.attn_tp``).

Numerics: changes the arithmetic on purpose. The merged GEMM's tactic depends on its
row count and width, so the projection may round differently from SGLang's two GEMMs on
all rows; the push GEMM is bit for bit its warp split-K tactic, and the receive's norms
are within 1 bf16 ulp of SGLang's RMSNorm.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import torch

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/plugin_kernels/nvidia/spec.py": ("WeightRelayout", "params", "row_pad"),
    "srt/kernel_plugins/nvidia/binding.py": ("relayout_weights",),
    "srt/layers/quantization/unquant.py": (
        "bf16_gemm_dispatch",
        "UnquantizedLinearMethod",
    ),
    "srt/layers/dp_attention.py": ("attn_tp_all_gather_into_tensor",),
    "srt/runtime_context.py": (
        "get_parallel",
        '"attn_tp_size"',
        '"attn_cp_size"',
        '"attn_dcp_size"',
        '"pp_size"',
        "get_exec",
        "get_spec",
    ),
    "srt/arg_groups/fields/*.py": (
        "enable_attn_tp_input_scattered",
        "enable_two_batch_overlap",
        "enable_fp4_indexer",
        "speculative_algorithm",
    ),
    "srt/environ.py": (
        "envs",
        "SGLANG_USE_AG_AFTER_QLORA",
        "SGLANG_DISABLE_DSA_INDEXER_FUSION",
    ),
    "srt/configs/model_config.py": ("get_dsa_index_kpool",),
    "srt/models/deepseek_v2.py": (
        "model",
        "layers",
        "start_layer",
        "end_layer",
        "self_attn",
        "fused_qkv_a_proj_with_mqa",
        "indexer",
        "skip_topk",
        "q_lora_rank",
        "kv_lora_rank",
        "qk_rope_head_dim",
        "q_a_layernorm",
        "kv_a_layernorm",
        "layer_id",
    ),
    "srt/layers/attention/dsa/dsa_indexer.py": (
        "wk_weights_proj",
        "use_dsa_indexer_fusion",
    ),
    "srt/layers/linear.py": ("weight", "bias", "quant_method"),
}

GATHER_SLOT = "dp.attn_tp_qkv_a_gather"
PUSH_SLOT = "dp.attn_tp_qkv_a_push"


def setup_reasons(parallel, config) -> list[str]:
    """Why the setup cannot gather the attention after the qkv_a GEMM (empty: it can):
    the conditions of the attention-TP layout it was built for, beyond attention TP > 1."""
    from sglang.srt.configs.model_config import get_dsa_index_kpool
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_exec, get_spec

    why = []
    if getattr(config, "q_lora_rank", None) is None:
        why.append("the attention has no q_lora projection")
    if not getattr(config, "indexer_rope_interleave", False):
        why.append("the indexer's RoPE is not interleaved")
    if parallel.attn_cp_size != 1 or parallel.attn_dcp_size != 1:
        why.append("attention context parallelism")
    if parallel.pp_size != 1:
        why.append("pipeline parallelism")
    if parallel.enable_attn_tp_input_scattered:
        why.append("the attention-TP input is scattered")
    if envs.SGLANG_USE_AG_AFTER_QLORA.get():
        why.append("SGLANG_USE_AG_AFTER_QLORA gathers after q_lora")
    if envs.SGLANG_DISABLE_DSA_INDEXER_FUSION.get():
        why.append("the indexer's projections are not fused")
    if get_exec().overlap.enable_two_batch_overlap:
        why.append("two-batch overlap")
    if get_exec().kernel.enable_fp4_indexer:
        why.append("the FP4 indexer")
    if get_spec().speculative_algorithm in ("EAGLE3", "DFLASH"):
        why.append(f"{get_spec().speculative_algorithm} speculative decoding")
    if get_dsa_index_kpool(config) > 1:
        why.append("an index K-pool")
    return why


def _plain_bf16(linear) -> bool:
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    return (
        isinstance(linear.quant_method, UnquantizedLinearMethod)
        and linear.weight.dtype == torch.bfloat16
        and linear.bias is None
    )


def layer_reasons(model) -> list[str]:
    """Why the target's layers cannot take the merged projection (empty: they can)."""
    mm = model.model
    why = []
    for i in range(mm.start_layer, mm.end_layer):
        attn = mm.layers[i].self_attn
        if not _plain_bf16(attn.fused_qkv_a_proj_with_mqa):
            why.append(f"layer {i}: fused_qkv_a is not a bias-free bf16 linear")
        elif not attn.skip_topk:
            indexer = attn.indexer
            if indexer is None or not indexer.use_dsa_indexer_fusion:
                why.append(f"layer {i}: no fused indexer [wk | weights_proj]")
            elif not _plain_bf16(indexer.wk_weights_proj):
                why.append(f"layer {i}: the indexer projection is not bf16")
        if len(why) > 4:
            break
    return why


class QkvAGather:
    """The merged qkv_a weights of the target's layers (by layer id) and how a layer's
    projection is gathered (see the module docstring)."""

    def __init__(self, weights: Dict[int, torch.Tensor], norms: Dict, collectives=None):
        self.weights = weights
        # layer id -> (q_a, kv_a) SegmentNorms for the pushed receive, or None
        self.norms = norms
        # dp.attn_tp.AttnTpPush, or None (SGLang's all-gather); with its qkv_a push
        # built (dp.attn_tp_qkv_a_push) the GEMM pushes its rows
        self.collectives = collectives
        self.layers = frozenset(weights)

    def project(self, attn, x: torch.Tensor, step) -> torch.Tensor:
        """``prepare_qkv_latent`` with the merged weight: [R, q_lora + kv_lora + rope
        (+ index key + gate)] for the group's R rows; ``step.input_on_slices``: ``x``
        is this rank's slice (gathered after the GEMM). Sets ``step.pre_normed`` when
        the pushed receive wrote the q_a / kv_a norms."""
        from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

        weight = self.weights[attn.layer_id]
        if not step.input_on_slices:
            # the stack's first layer: its own rows, nothing to gather
            return bf16_gemm_dispatch(x, weight, None)
        if self.collectives is not None:
            pushed = self.collectives.projection_all_gather_pushed(
                x, weight, norms=self.norms.get(attn.layer_id)
            )
            if pushed is not None:
                step.pre_normed = pushed.normed
                return pushed.gathered
        y = bf16_gemm_dispatch(x, weight, None)
        return self._gather(y)

    def _gather(self, y: torch.Tensor) -> torch.Tensor:
        """``attn_tp_gather(y, owned=True)``: the slice's projection gathered over the
        group into a buffer of its own."""
        from sglang.srt.layers.dp_attention import attn_tp_all_gather_into_tensor
        from sglang.srt.runtime_context import get_parallel

        out = y.new_empty((y.shape[0] * get_parallel().attn_tp_size, y.shape[-1]))
        if self.collectives is None or not self.collectives.all_gather(out, y):
            attn_tp_all_gather_into_tensor(out, y)
        return out


def relayout(model, binding) -> Dict[int, torch.Tensor]:
    """Move each indexed layer's [fused_qkv_a | indexer wk_weights_proj] into one
    storage (SGLang's ``relayout_weights``: the modules keep views of it) and return
    every layer's merged weight by layer id (a skip-top-k layer's is its fused_qkv_a
    weight). Runs in the build, before the KV cache is sized."""
    from sglang.kernels.plugin_kernels.nvidia.spec import WeightRelayout

    mm = model.model
    specs, indexed = [], []
    weights: Dict[int, torch.Tensor] = {}
    for i in range(mm.start_layer, mm.end_layer):
        attn = mm.layers[i].self_attn
        if attn.skip_topk:
            weights[attn.layer_id] = attn.fused_qkv_a_proj_with_mqa.weight
            continue
        specs.append(
            WeightRelayout(
                params=(
                    f"model.layers.{i}.self_attn.fused_qkv_a_proj_with_mqa.weight",
                    f"model.layers.{i}.self_attn.indexer.wk_weights_proj.weight",
                )
            )
        )
        indexed.append(attn.layer_id)
    storages = binding.relayout_weights(specs)
    for layer_id, storage in zip(indexed, storages):
        weights[layer_id] = storage
    return weights


def build(model, binding, *, collectives=None, push_rows=None) -> QkvAGather:
    """The merged projection of the target's layers (``relayout``); with ``push_rows``
    (this rank's rows per call) also the qkv_a push GEMM compiled for every merged
    width (``collectives`` must carry the push)."""
    from sgl_nvidia_mega.glm5_3.dp.attn_tp import qkv_a_segment_norms

    weights = relayout(model, binding)
    mm = model.model
    norms = {}
    for i in range(mm.start_layer, mm.end_layer):
        attn = mm.layers[i].self_attn
        norms[attn.layer_id] = qkv_a_segment_norms(
            attn.q_a_layernorm, attn.kv_a_layernorm, attn.q_lora_rank
        )
    if push_rows:
        from sgl_nvidia_mega.glm5_3.sm103.attn_tp import qa_push

        widths = {}
        for w in weights.values():
            widths.setdefault(tuple(w.shape), w)
        for w in widths.values():
            qa_push.build(w, push_rows)
    return QkvAGather(weights, norms, collectives)


def push_gemm(device: torch.device):
    """The qkv_a push GEMM as ``dp.attn_tp.PushGemm``: the tactic its build compiled
    (None declines the push before any launch) and its launch."""
    from sgl_nvidia_mega.glm5_3.dp.attn_tp import PushGemm
    from sgl_nvidia_mega.glm5_3.sm103.attn_tp import qa_push

    index = device.index

    def tactic(m: int, n: int, k: int) -> Optional[tuple]:
        return qa_push.built_tactic(index, m, n, k)

    return PushGemm(tactic=tactic, launch=qa_push.gemm_all_gather_push)
