# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The qkv_a projection of a DP-attention verify step at attention TP > 1, gathered
after the GEMM (slot ``dp.attn_tp_qkv_a_gather``) and pushed from its epilogue (slot
``dp.attn_tp_qkv_a_push``), and the input norm that lets the push GEMM launch at its
start (slot ``dp.attn_tp_input_norm_early``).

SGLang gathers each layer's 6144-wide attention input over the attention-TP group, then
projects all of the group's rows ([q_lora | kv_lora + rope], and the indexer's
[key | head gate] in a second GEMM). With the gather slot the target's verify table sets
``attn_input_on_slices``: a layer whose entry would gather its input leaves it on this
rank's slice of the rows, and ``QkvAGather`` projects the slice with one merged weight
``[fused_qkv_a | indexer wk_weights_proj]`` (2784 rows; 2624 on a skip-top-k layer,
which has no indexer) and gathers the 2784-wide projection instead
(``mla_qkv_latent``). The indexer then reads its gathered [key | head gate] columns
(``indexer_key_gate``). The merged weight is SGLang's own parameters moved into one
storage at build (``MegakernelBinding.relayout_weights``); the modules keep views of
it, so a layer whose input is on all rows (the stack's first) runs SGLang's own
projection on the same values. With the push slot, the GEMM (warp split-K) stores its
rows into every rank's all-gather slot from its epilogue, and the receive also writes
the q_a / kv_a RMSNorms (``mla_qk_norms``; ``dp.attn_tp``). With the early-norm slot,
those layers' input add + RMSNorm let the push GEMM launch when the norm starts
(``rmsnorm_pdl_trigger_at_start``); the GEMM loads its weights before its PDL wait.

A slice layer's projection cannot decline (SGLang raises where its own code would read
the slice): where the push does not take a call (a row count it was not built for, a
shape its tactic table lacks), the slice runs SGLang's BF16 GEMM dispatch on the merged
weight and the attention-TP all-gather (the push collectives' or SGLang's).

Numerics: changes the arithmetic on purpose. The merged GEMM's tactic depends on its row
count and width, so the projection may round differently from SGLang's two GEMMs on all
rows; the push GEMM is bit for bit its warp split-K tactic, and the receive's norms are
within 1 bf16 ulp of SGLang's RMSNorm. The early trigger moves only the PDL trigger.
"""

from __future__ import annotations

import logging
from typing import Dict, NamedTuple, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/plugin_kernels/megakernel/spec.py": ("WeightRelayout", "params"),
    "srt/kernel_plugins/megakernel/binding.py+srt/kernel_plugins/megakernel/views.py|srt/kernel_plugins/nvidia/binding.py|srt/megakernels/binding.py": (
        "relayout_weights",
    ),
    "srt/layers/quantization/unquant.py": (
        "bf16_gemm_dispatch",
        "UnquantizedLinearMethod",
    ),
    "srt/layers/dp_attention.py": ("attn_tp_all_gather_into_tensor",),
    "srt/layers/layer_boundary/__init__.py": ("get_attn_tp_context",),
    "srt/layers/layer_boundary/adapters/attention.py": ("attn_input_on_slices",),
    "kernels/ops/layernorm/norm.py": (
        "precompile_rmsnorm",
        "precompile_rmsnorm(pdl_trigger_at_start)",
        "RMSNormMode",
        "FUSED_ADD",
    ),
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
        "input_layernorm",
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
EARLY_NORM_SLOT = "dp.attn_tp_input_norm_early"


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


class _Projected(NamedTuple):
    """The current layer's gathered projection [rows, latent (+ key + gate)] and the
    q_a / kv_a norms its receive wrote, or None."""

    layer_id: int
    gathered: torch.Tensor
    normed: Optional[Tuple[torch.Tensor, torch.Tensor]]


class QkvAGather:
    """The merged qkv_a weights of the target's layers (by layer id) and the slots that
    project a layer's slice and gather it (see the module docstring). ``gather``:
    the attention-TP all-gather ``gather(out, x) -> out or None`` (None: SGLang's);
    ``push``: ``dp.attn_tp.AttnTpPush`` with its qkv_a push built, or None."""

    def __init__(
        self,
        weights: Dict[int, torch.Tensor],
        norms: Dict,
        *,
        latent_widths: Dict[int, int],
        indexers: Dict[int, int],
        gather=None,
        push=None,
    ) -> None:
        self.weights = weights
        # layer id -> (q_a, kv_a) SegmentNorms for the pushed receive, or None
        self.norms = norms
        # layer id -> q_lora + kv_lora + rope (the latent's columns of the projection)
        self.latent_widths = latent_widths
        # id(indexer module) -> its attention's layer id
        self.indexers = indexers
        self.gather = gather
        self.push = push
        self.layers = frozenset(weights)
        self._current: Optional[_Projected] = None

    # MegakernelSlots.mla_qkv_latent
    def latent(self, module, hidden_states, forward_batch) -> Optional[torch.Tensor]:
        """The latent [rows, q_lora + kv_lora + rope] of every row of the attention for
        a layer whose input is on this rank's slice; None (SGLang's projection) for a
        layer whose input is on all rows."""
        from sglang.srt.layers.layer_boundary import get_attn_tp_context

        self._current = None
        layer_id = module.layer_id
        if (
            layer_id not in self.layers
            or not get_attn_tp_context().attn_input_on_slices
        ):
            return None
        x = hidden_states
        weight = self.weights[layer_id]
        pushed = None
        if self.push is not None and self.push.serves(
            x.shape[0] * self.push.world_size
        ):
            pushed = self.push.projection_all_gather_pushed(
                x, weight, norms=self.norms.get(layer_id)
            )
        if pushed is not None:
            gathered, normed = pushed.gathered, pushed.normed
        else:
            from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

            gathered, normed = self._gather(bf16_gemm_dispatch(x, weight, None)), None
        self._current = _Projected(layer_id, gathered, normed)
        return gathered[:, : self.latent_widths[layer_id]]

    # MegakernelSlots.mla_qk_norms
    def qk_norms(
        self, module, q, k_nope
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """The q_a / kv_a norms of this layer's latent when the push receive wrote
        them, else None (SGLang's norms)."""
        cur = self._current
        if cur is None or cur.layer_id != module.layer_id or cur.normed is None:
            return None
        if cur.normed[0].shape[0] != q.shape[0]:
            return None
        return cur.normed

    # MegakernelSlots.indexer_key_gate
    def key_gate(self, indexer, x) -> Optional[torch.Tensor]:
        """The gathered [key | head gate] columns of this layer's projection, or None
        (SGLang's GEMM) for a layer whose latent this object did not project."""
        cur = self._current
        layer_id = self.indexers.get(id(indexer))
        if cur is None or layer_id is None or cur.layer_id != layer_id:
            return None
        width = self.latent_widths[layer_id]
        if cur.gathered.shape[1] <= width:
            return None
        return cur.gathered[:, width:]

    def _gather(self, y: torch.Tensor) -> torch.Tensor:
        """The slice's projection gathered over the attention-TP group into a buffer of
        its own."""
        from sglang.srt.layers.dp_attention import attn_tp_all_gather_into_tensor
        from sglang.srt.runtime_context import get_parallel

        out = y.new_empty((y.shape[0] * get_parallel().attn_tp_size, y.shape[-1]))
        if self.gather is None or self.gather(out, y) is None:
            attn_tp_all_gather_into_tensor(out, y)
        return out


class EarlyNorm:
    """``MegakernelSlots.rmsnorm_pdl_trigger_at_start``: the input add + RMSNorms of the
    qkv_a push layers let the next kernel (the push GEMM) launch at their start."""

    def __init__(self, norms) -> None:
        self._ids = frozenset(id(norm) for norm in norms)

    def __len__(self) -> int:
        return len(self._ids)

    def __call__(self, norm) -> bool:
        return id(norm) in self._ids


def relayout(model, binding) -> Dict[int, torch.Tensor]:
    """Move each indexed layer's [fused_qkv_a | indexer wk_weights_proj] into one
    storage (SGLang's ``relayout_weights``: the modules keep views of it) and return
    every layer's merged weight by layer id (a skip-top-k layer's is its fused_qkv_a
    weight). Runs in the build, before the KV cache is sized."""
    from sglang.kernels.plugin_kernels.megakernel.spec import WeightRelayout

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


def build(model, binding, *, gather=None, push=None, push_rows=None) -> QkvAGather:
    """The merged projection of the target's layers (``relayout``); with ``push_rows``
    (this rank's rows per call) also the qkv_a push GEMM compiled for every merged
    width (``push`` must carry it)."""
    from sgl_nvidia_mega.glm5_3.dp.attn_tp import qkv_a_segment_norms

    weights = relayout(model, binding)
    mm = model.model
    norms, latent_widths, indexers = {}, {}, {}
    for i in range(mm.start_layer, mm.end_layer):
        attn = mm.layers[i].self_attn
        norms[attn.layer_id] = qkv_a_segment_norms(
            attn.q_a_layernorm, attn.kv_a_layernorm, attn.q_lora_rank
        )
        latent_widths[attn.layer_id] = (
            attn.q_lora_rank + attn.kv_lora_rank + attn.qk_rope_head_dim
        )
        if not attn.skip_topk:
            indexers[id(attn.indexer)] = attn.layer_id
    if push_rows:
        from sgl_nvidia_mega.glm5_3.sm103.attn_tp import qa_push

        widths = {}
        for w in weights.values():
            widths.setdefault(tuple(w.shape), w)
        for w in widths.values():
            qa_push.build(w, push_rows)
    return QkvAGather(
        weights,
        norms,
        latent_widths=latent_widths,
        indexers=indexers,
        gather=gather,
        push=push if push_rows else None,
    )


def build_early_norm(model, layers, hidden_size: int) -> EarlyNorm:
    """The early trigger for ``layers``' input norms, with SGLang's early-trigger fused
    add + RMSNorm compiled now (both schedules), not inside a step."""
    from sglang.kernels.ops.layernorm.norm import RMSNormMode, precompile_rmsnorm

    # positional, as fused_add_rmsnorm calls it (the cache keys on the arguments):
    # (dim, dtype, mode, cast_x_before_out_mul, pdl_trigger_at_start)
    precompile_rmsnorm(hidden_size, torch.bfloat16, RMSNormMode.FUSED_ADD, False, True)
    mm = model.model
    return EarlyNorm(
        mm.layers[i].input_layernorm
        for i in range(mm.start_layer, mm.end_layer)
        if mm.layers[i].self_attn.layer_id in layers
    )


def push_gemm(device: torch.device):
    """The qkv_a push GEMM as ``dp.attn_tp.PushGemm``: the tactic its build compiled
    (None declines the push before any launch) and its launch."""
    from sgl_nvidia_mega.glm5_3.dp.attn_tp import PushGemm
    from sgl_nvidia_mega.glm5_3.sm103.attn_tp import qa_push

    index = device.index

    def tactic(m: int, n: int, k: int) -> Optional[tuple]:
        return qa_push.built_tactic(index, m, n, k)

    return PushGemm(tactic=tactic, launch=qa_push.gemm_all_gather_push)
