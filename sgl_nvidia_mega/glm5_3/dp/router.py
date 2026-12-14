# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The MoE router masking the CUDA graph's padded rows in its own launch (slot
``dp.router_mask_padded_rows``, SGLang's ``moe_router_masks_padded_rows`` option).

With the option set on a covered step, SGLang's ``select_experts`` hands its
non-padded row count to ``moe_fused_gate`` on the ungrouped sigmoid route (GLM-5.3's),
which writes id -1 and weight 0 on the padded rows in the same launch, and skips its
separate padded-row mask launch. Numerics: every real row's ids and weights, and every
padded row's id (-1), are SGLang's; the padded rows' weights become 0 instead of the
weights computed from padding logits (nothing reads the weight of an id -1).

``warm`` runs SGLang's ``moe_fused_gate`` with a padding count at each MoE input row
count the steps serve, for each distinct router config of the model's MoE layers on
that route, before any step: the variant with the count compiles at the build, not
inside a CUDA-graph capture.
"""

from __future__ import annotations

import torch

SLOT = "dp.router_mask_padded_rows"

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/layers/moe/topk.py": (
        "TopK",
        "topk_config",
        "top_k",
        "use_grouped_topk",
        "num_expert_group",
        "topk_group",
        "renormalize",
        "correction_bias",
        "routed_scaling_factor",
        "apply_routed_scaling_factor_on_output",
        "num_shared_topk_slots",
    ),
    "kernels/ops/moe/moe_fused_gate.py": (
        "moe_fused_gate",
        "moe_fused_gate(scoring_func)",
        "moe_fused_gate(renormalize)",
        "moe_fused_gate(routed_scaling_factor)",
        "moe_fused_gate(apply_routed_scaling_factor_on_output)",
        "moe_fused_gate(num_token_non_padded)",
    ),
    # the MoE layers of the target and of the NextN draft
    "srt/models/deepseek_v2.py": (
        "DeepseekV2MoE",
        "model",
        "layers",
        "start_layer",
        "end_layer",
        "mlp",
        "topk",
    ),
    "srt/models/deepseek_nextn.py": ("decoder",),
}


def _moe_layers(model):
    """The MoE layers of a loaded target (its decoder layers on this rank) or NextN
    draft (its decoder layer)."""
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    inner = model.model
    if hasattr(inner, "decoder"):
        layers = [inner.decoder]
    else:
        layers = inner.layers[inner.start_layer : inner.end_layer]
    return [layer for layer in layers if isinstance(layer.mlp, DeepseekV2MoE)]


def _on_the_fused_gate(topk) -> bool:
    """Whether the layer's top-k is the ungrouped biased sigmoid route where SGLang
    hands the count to moe_fused_gate: one expert group kept of one, a 1-D correction
    bias, no fused shared-expert slots."""
    from sglang.srt.layers.moe.topk import TopK

    if type(topk) is not TopK:
        return False
    cfg = topk.topk_config
    bias = cfg.correction_bias
    return bool(
        cfg.use_grouped_topk
        and bias is not None
        and bias.ndim == 1
        and not cfg.num_shared_topk_slots
        and (cfg.num_expert_group or 1) == 1
        and (cfg.topk_group or 1) == 1
    )


def warm(model, rows) -> str:
    """Run SGLang's ``moe_fused_gate`` with a padding count at each of ``rows`` (the
    MoE input row counts the steps serve) for each distinct router config of
    ``model``'s MoE layers on the fused-gate route; returns a summary. Runs in the
    megakernel build; raises during CUDA-graph capture."""
    from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("the router warm-up compiles kernels: run it before capture")
    rows = sorted({int(r) for r in rows if int(r) > 0})
    layers = [
        layer for layer in _moe_layers(model) if _on_the_fused_gate(layer.mlp.topk)
    ]
    warmed = set()
    for layer in layers:
        cfg = layer.mlp.topk.topk_config
        bias = cfg.correction_bias.to(torch.float32)
        scale = cfg.routed_scaling_factor
        key = (
            bias.shape[0],
            cfg.top_k,
            bool(cfg.renormalize),
            scale,
            bool(cfg.apply_routed_scaling_factor_on_output),
        )
        if key in warmed:
            continue
        warmed.add(key)
        count = torch.zeros(1, dtype=torch.int32, device=bias.device)
        for m in rows:
            # the router logits are fp32 (the router GEMM's output)
            logits = torch.zeros(
                m, bias.shape[0], dtype=torch.float32, device=bias.device
            )
            count.fill_(m - 1)
            moe_fused_gate(
                logits,
                bias,
                cfg.top_k,
                scoring_func="sigmoid",
                renormalize=cfg.renormalize,
                routed_scaling_factor=scale if scale is not None else 1.0,
                apply_routed_scaling_factor_on_output=(
                    cfg.apply_routed_scaling_factor_on_output
                ),
                num_token_non_padded=count,
            )
    return (
        f"{SLOT}: SGLang's router masks the padded rows in its launch on "
        f"{len(layers)} MoE layers; compiled for rows {rows}"
    )
