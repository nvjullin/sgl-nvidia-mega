# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot ``dp.tp1_proj_tgv``: at attention TP 1, the attention's o_proj [hidden, heads *
v_head_dim] and q_b [heads * qk_head_dim, q_lora_rank] BF16 GEMMs run on SGLang's CuTe
DSL TGV kernel at ``M_LO``-``M_HI`` decode rows a rank, where SGLang's BF16 picker
takes cuBLAS, and each target layer's o_proj weight is stored with its row stride
padded by ``O_PROJ_ROW_PAD`` elements (the same values, read through a [:, :K] view).

TGV issues its weight loads before its programmatic-dependent-launch wait, which hides
its predecessor's tail. It sums in another order than cuBLAS: the projections change in
the last bits (declared numerics change). The TGV routing is SGLang's per-shape
registry (``register_tgv_m_ranges``), so every GEMM of these shapes at these rows takes
it, the NextN draft's included.

Where it runs: wherever a rank runs the whole attention projections (attention TP 1, at
any TP size) and TGV can load both weights (each shape's K a multiple of 8, TMA's 16 B
rows), on the cutedsl BF16 GEMM backend.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

SLOT = "dp.tp1_proj_tgv"

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel", '"attn_tp_size"', "get_model"),
    "srt/layers/quantization/unquant.py": ("get_bf16_gemm_backend", "is_cutedsl"),
    "kernels/ops/gemm/cutedsl_bf16_gemm.py": ("register_tgv_m_ranges",),
    "kernels/plugin_kernels/megakernel/spec.py": (
        "WeightRelayout",
        "params",
        "row_pad",
    ),
    "srt/kernel_plugins/megakernel/binding.py+srt/kernel_plugins/megakernel/views.py|srt/kernel_plugins/nvidia/binding.py|srt/megakernels/binding.py": (
        "relayout_weights",
    ),
    "srt/models/deepseek_v2.py": (
        "model",
        "config",
        "layers",
        "start_layer",
        "end_layer",
        "self_attn",
        "o_proj",
        "weight",
    ),
    "srt/arg_groups/fields/*.py": (
        "load_format",
        "remote_instance_weight_loader_start_seed_via_transfer_engine",
    ),
}

# Decode rows per attention rank (requests x verify tokens) that take TGV: measured on
# GB300 GLM-5.3 at 48-112 rows, extended to 32-128
M_LO, M_HI = 32, 128
# Extra elements per o_proj row: one 256 B line; GB300 GLM-5.3 o_proj [6144, 16384]
# streams 1.6-1.9 us faster with it
O_PROJ_ROW_PAD = 128


def tgv_shapes(config) -> dict:
    """The (n, k) of the attention-TP1 o_proj and q_b weights."""
    heads = config.num_attention_heads
    qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
    return {
        "o_proj": (config.hidden_size, heads * config.v_head_dim),
        "q_b": (heads * qk_head_dim, config.q_lora_rank),
    }


def build_reason(config) -> Optional[str]:
    """Why the slot does not apply on this setup (``config``: the model's), or None."""
    from sglang.srt.layers.quantization.unquant import get_bf16_gemm_backend
    from sglang.srt.runtime_context import get_model, get_parallel

    if get_parallel().attn_tp_size != 1:
        return "attention TP is not 1 (its shapes are the whole attention projections)"
    misaligned = [
        f"{name} [{n}, {k}]" for name, (n, k) in tgv_shapes(config).items() if k % 8
    ]
    if misaligned:
        return (
            "TGV loads weight rows of a multiple of 8 BF16 values (16 B), not "
            + ", ".join(misaligned)
        )
    if not get_bf16_gemm_backend().is_cutedsl():
        return "the BF16 GEMM backend is not cutedsl"
    # remote-instance weight transfer registers the target's parameter addresses at
    # load, and SGLang's relayout_weights then refuses to move them (its target check)
    cfg = get_model()
    if (
        cfg.remote_instance_weight_loader_start_seed_via_transfer_engine
        or cfg.load_format == "remote_instance"
    ):
        return (
            "remote-instance weight transfer registers the o_proj weights' addresses "
            "before the build would move them"
        )
    return None


def build(model, binding) -> str:
    """Register the TGV shapes and pad each BF16 target o_proj (``binding``: SGLang's
    MegakernelBinding, during the build). Returns what was done, for the startup log."""
    from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import register_tgv_m_ranges
    from sglang.kernels.plugin_kernels.megakernel.spec import WeightRelayout

    shapes = tgv_shapes(model.config)
    register_tgv_m_ranges({shape: ((M_LO, M_HI, None),) for shape in shapes.values()})
    inner = model.model
    specs = []
    for i in range(inner.start_layer, inner.end_layer):
        weight = inner.layers[i].self_attn.o_proj.weight
        if weight.dtype == torch.bfloat16:
            specs.append(
                WeightRelayout(
                    params=(f"model.layers.{i}.self_attn.o_proj.weight",),
                    row_pad=O_PROJ_ROW_PAD,
                )
            )
    storages = binding.relayout_weights(specs)
    pad = sum(s.shape[0] * O_PROJ_ROW_PAD * s.element_size() for s in storages)
    return (
        f"o_proj {shapes['o_proj']} and q_b {shapes['q_b']} on TGV at {M_LO}-{M_HI} "
        f"rows; o_proj row stride K + {O_PROJ_ROW_PAD} in {len(storages)} layers "
        f"(+{pad / 2**20:.1f} MiB per rank)"
    )
