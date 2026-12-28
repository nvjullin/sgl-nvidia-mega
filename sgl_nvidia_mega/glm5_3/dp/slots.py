# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The slot tables of the DP-attention steps.

A covered step's ``Step.slots`` is SGLang's ``MegakernelSlots``: one field per point in
SGLang's own forward where it calls this package's code, the rest left to SGLang. The
DP slots fill these fields (``runtime.DP_SLOTS``):

- ``moe_a2a_transport``: ``dp.push_a2a`` (``dp.push_fused_quant``), ``moe.PushA2A``;
- ``router_tiny_gemm_max_rows``: ``dp.router_tiny_gemm``;
- ``moe_router_masks_padded_rows``: ``dp.router_mask_padded_rows`` (``router.warm``);
- ``mlp_gate_up_act``: ``dp.shared_gate_up_silu``, ``shared_mlp.SharedGateUpSilu``;
- ``attn_tp_collectives``: ``dp.attn_tp_push`` (``dp.attn_tp_fused_rs_norm``),
  ``collectives.AttnTpSlot``;
- ``attention_output_projection``: ``dp.attn_tp_oproj_push``, ``attention.OprojPushSlot``;
- ``mla_query_kv_write``: ``dp.attn_tp_uk_qpack``, ``attention.UkQpackSlot``;
- ``sparse_mla_decode``: ``dp.attn_tp_kmla``, ``attention.KmlaSlot``;
- ``topk_v2_paged_kernel``: ``dp.attn_tp_topk_discard``;
- ``lm_head_vocab_reduce``: ``dp.draft_top1_vocab_shards`` (draft decode),
  ``draft_top1.DraftTop1.reduce``.

A table is built once per step kind at the build, the same on every rank, and fixed for
every width it serves: a captured graph replays the choice made at capture. Each callable
decides per call from host facts of the call and declines (returns None) before any
launch, so SGLang's code runs there.
"""

from __future__ import annotations

from typing import Optional

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/plugin_kernels/megakernel/spec.py": ("MegakernelSlots",),
}


def table(**fields) -> Optional[object]:
    """``MegakernelSlots`` of the given fields that are set (not None), or None when
    none is."""
    from sglang.kernels.plugin_kernels.megakernel.spec import MegakernelSlots

    fields = {k: v for k, v in fields.items() if v is not None}
    return MegakernelSlots(**fields) if fields else None
