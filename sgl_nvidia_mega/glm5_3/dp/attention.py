# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The attention slots of a DP-attention step, filled into SGLang's own attention.

- ``dp.attn_tp_uk_qpack`` (``MegakernelSlots.mla_query_kv_write``): ``UkQpackSlot``
  runs uk_qpack (``dp.uk_qpack``) in place of SGLang's plain bf16 W_UK absorb, the q /
  k RoPE + FP8 quantization and the layer's KV row write, where SGLang's
  ``forward_absorb_prepare`` offers it (the pool's MLA rows written externally, at
  the stock door's slots). Numerics: ``dp.uk_qpack``'s (its tcgen05 kernel bit for bit
  the three stock kernels, its Triton kernel not declared so).
- ``dp.attn_tp_kmla`` (``MegakernelSlots.sparse_mla_decode``): ``KmlaSlot`` runs kmla
  (``dp.kmla``) in place of the TRT-LLM sparse MLA on SGLang's plain TRT-LLM route,
  with SGLang's page table, lengths and live-row plan. Changes the arithmetic (softmax
  over 8 or 4 KV splits).
- ``dp.attn_tp_oproj_push`` (``MegakernelSlots.attention_output_projection``):
  ``OprojPushSlot`` runs the o_proj GEMM pushing its rows into the FFN entry's fused
  reduce-scatter + add + RMSNorm (``dp.collectives``), where SGLang's BF16 GEMM runs TGV;
  the pushed rows are SGLang's TGV GEMM's bit for bit.
- ``dp.attn_tp_topk_discard`` (``MegakernelSlots.topk_v2_paged_kernel``): the
  indexer's paged top-k on the build that drops its scores from L2 after their last
  read (``sm103/attention/topk_v2_discard``; the same top-k, an L2 cache hint).

Each slot declines, before any launch, a row count its build did not cover or operands
its kernel cannot read (host facts of the call, alike on the ranks of an attention-TP
group); SGLang's code then runs, the reason logged once on TP rank 0.
"""

from __future__ import annotations

import functools
import logging
from typing import Iterable, Optional

import torch

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/models/deepseek_v2.py": (
        "model",
        "layers",
        "start_layer",
        "end_layer",
        "self_attn",
        "attn_mqa",
        "w_kc",
        "rotary_emb",
        "num_local_heads",
        "kv_lora_rank",
        "qk_rope_head_dim",
        "indexer",
        "layer_id",
        "o_proj",
        "post_attention_layernorm",
    ),
    "srt/models/deepseek_nextn.py": ("decoder",),
    "srt/layers/radix_attention.py": ("layer_id", "k_scale_float"),
    "srt/layers/rotary_embedding/base.py": ("cos_sin_cache", "is_neox_style"),
    "srt/layers/attention/dsa/dsa_indexer.py": ("index_topk",),
    "srt/runtime_context.py": (
        "get_parallel",
        "tp_rank",
        '"attn_dcp_size"',
        "get_exec",
    ),
    "srt/arg_groups/fields/*.py": ("dsa_topk_backend",),
    "srt/layers/attention/dsa/dsa_topk_backend.py": ("DSATopKBackend",),
}


def _rank0() -> bool:
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().tp_rank == 0


@functools.cache
def _log_once(message: str) -> None:
    if _rank0():
        logger.info("NVIDIA megakernel: GLM-5.3 " + message)


def _key_rows(buf: torch.Tensor) -> Optional[torch.Tensor]:
    """The [slots, row] rows of a layer's key buffer: [slots, 1, row] or [slots, row]."""
    if buf.dim() == 3 and buf.shape[1] == 1:
        return buf[:, 0, :]
    if buf.dim() == 2:
        return buf
    return None


class UkQpackSlot:
    """``MegakernelSlots.mla_query_kv_write`` on uk_qpack (``dp.uk_qpack.UkQpack``),
    built at the attention's row counts; ``role`` names the step in its log lines."""

    def __init__(self, uk, *, role: str) -> None:
        self.uk = uk
        self.role = role

    def reasons(self, *, q_nope, w_kc, kv_rows, loc) -> list[str]:
        """Why this call cannot take uk_qpack (empty when it can): its row count, W_UK
        and the KV rows and slots it writes."""
        from sgl_nvidia_mega.glm5_3.dp.uk_qpack import ROW_BYTES

        uk = self.uk
        rows = q_nope.shape[0]
        why = []
        if uk.kernel(rows) is None:
            why.append(f"{rows} rows (built: {list(uk.rows)})")
        if tuple(w_kc.shape) != (uk.heads, uk.k_dim, uk.n_dim):
            why.append(f"W_UK {tuple(w_kc.shape)} (built for {uk.heads} heads)")
        key = _key_rows(kv_rows)
        if (
            key is None
            or key.element_size() != 1
            or key.shape[1] != ROW_BYTES
            or key.stride(1) != 1
        ):
            why.append(
                f"a {tuple(kv_rows.shape)} {kv_rows.dtype} key buffer, not [slots, "
                f"(1,) {ROW_BYTES}] raw FP8 rows"
            )
        if loc.shape != (rows,) or not loc.is_contiguous():
            why.append(f"{tuple(loc.shape)} write slots for {rows} rows")
        return why

    def __call__(
        self,
        *,
        layer,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        w_kc: torch.Tensor,
        kv_rows: torch.Tensor,
        loc: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        why = self.reasons(q_nope=q_nope, w_kc=w_kc, kv_rows=kv_rows, loc=loc)
        if why:
            _log_once(
                f"dp.attn_tp_uk_qpack: the {self.role} attention runs the W_UK bmm, "
                f"RoPE + FP8 quantize and KV write as three kernels: {'; '.join(why)}"
            )
            return None
        return self.uk(
            q_nope=q_nope,
            q_pe=q_pe,
            k_nope=k_nope,
            k_pe=k_pe,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            w_kc=w_kc,
            kv_rows=_key_rows(kv_rows).view(torch.float8_e4m3fn),
            loc=loc,
        )


class KmlaSlot:
    """``MegakernelSlots.sparse_mla_decode`` on kmla (``dp.kmla.KmlaSparseMLA``), built
    at the sparse MLA's row counts; ``role`` names the step in its log lines."""

    def __init__(self, kmla, *, role: str) -> None:
        self.kmla = kmla
        self.role = role

    def reasons(self, *, q, kv_cache, page_table, sparse_mla_top_k) -> list[str]:
        """Why this call cannot take kmla (empty when it can): its row count and the
        operands of the TRT-LLM call it replaces."""
        from sgl_nvidia_mega.glm5_3.dp.kmla import KV_ROW, TOP_K

        kmla = self.kmla
        rows = q.shape[0]
        why = []
        if not kmla.serves(rows):
            why.append(f"{rows} rows (served: {list(kmla.rows)})")
        if (
            q.dim() != 3
            or q.dtype != torch.float8_e4m3fn
            or tuple(q.shape[1:]) != (kmla.heads, KV_ROW)
        ):
            why.append(
                f"a {tuple(q.shape)} {q.dtype} query, not [rows, {kmla.heads}, "
                f"{KV_ROW}] FP8"
            )
        if (
            kv_cache.element_size() != 1
            or kv_cache.shape[-1] != KV_ROW
            or not kv_cache.is_contiguous()
        ):
            why.append(
                f"a {tuple(kv_cache.shape)} {kv_cache.dtype} cache, not raw FP8 rows of "
                f"{KV_ROW} bytes"
            )
        if (
            sparse_mla_top_k != TOP_K
            or page_table.dtype != torch.int32
            or tuple(page_table.shape) != (rows, TOP_K)
        ):
            why.append(
                f"a {tuple(page_table.shape)} {page_table.dtype} page table at top-k "
                f"{sparse_mla_top_k}, not [rows, {TOP_K}] int32"
            )
        return why

    def __call__(
        self,
        *,
        layer,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        page_table: torch.Tensor,
        seq_lens: torch.Tensor,
        sparse_mla_top_k: int,
        bmm1_scale: float,
        max_seq_len: int,
    ) -> Optional[torch.Tensor]:
        from sgl_nvidia_mega.glm5_3.dp.kmla import KV_LORA_RANK

        why = self.reasons(
            q=q,
            kv_cache=kv_cache,
            page_table=page_table,
            sparse_mla_top_k=sparse_mla_top_k,
        )
        if why:
            _log_once(
                f"dp.attn_tp_kmla: the {self.role} sparse MLA runs TRT-LLM: "
                + "; ".join(why)
            )
            return None
        out = self.kmla.forward(q, kv_cache, page_table, seq_lens, bmm1_scale)
        # FlashInfer's output layout: [rows, 1, heads, kv_lora_rank]
        return out.view(q.shape[0], 1, self.kmla.heads, KV_LORA_RANK)


def _layers(model) -> list:
    """The decoder layers of a loaded target (those on this rank) or NextN draft (its
    one decoder layer)."""
    mm = model.model
    if hasattr(mm, "decoder"):
        return [mm.decoder]
    return [mm.layers[i] for i in range(mm.start_layer, mm.end_layer)]


def build_uk_qpack(
    model, slots, rows: Iterable[int], *, role: str
) -> Optional[UkQpackSlot]:
    """uk_qpack for ``model``'s attention at ``rows`` with slot ``dp.attn_tp_uk_qpack``
    where its setup takes it (each reason it does not is logged), else None. Runs in the
    megakernel build, before the KV cache is sized."""
    from sgl_nvidia_mega.glm5_3.dp import uk_qpack

    if uk_qpack.SLOT not in slots:
        return None
    attn = _layers(model)[0].self_attn
    why = uk_qpack.setup_reasons(
        w_kc=attn.w_kc,
        cos_sin_cache=attn.rotary_emb.cos_sin_cache,
        is_neox=attn.rotary_emb.is_neox_style,
    )
    heads = uk_qpack.heads_reason(attn.num_local_heads)
    if heads is not None:
        why.append(heads)
    if why:
        _log_once(f"{uk_qpack.SLOT} not applied to the {role}: {'; '.join(why)}")
        return None
    uk = uk_qpack.build(
        w_kc=attn.w_kc,
        cos_sin_cache=attn.rotary_emb.cos_sin_cache,
        is_neox=False,
        rows=rows,
    )
    _log_once(f"{uk_qpack.SLOT} ({role}): {uk.summary()}")
    return UkQpackSlot(uk, role=role)


def build_kmla(
    model, slots, rows: Iterable[int], *, modes: Iterable[str], role: str
) -> Optional[KmlaSlot]:
    """kmla for ``model``'s sparse MLA at ``rows`` in steps of ``modes`` with slot
    ``dp.attn_tp_kmla`` where its setup takes it (each reason it does not is logged),
    else None. Runs in the megakernel build, before the KV cache is sized."""
    from sgl_nvidia_mega.glm5_3.dp import kmla as kmla_mod

    if kmla_mod.SLOT not in slots:
        if kmla_mod.wide_on():
            _log_once(
                f"{kmla_mod.WIDE_ENV}: set but inactive for the {role}: slot "
                f"{kmla_mod.SLOT} is off"
            )
        return None
    from sglang.srt.runtime_context import get_parallel

    layers = _layers(model)
    attn = layers[0].self_attn
    device = attn.w_kc.device
    why = kmla_mod.setup_reasons(
        capability=torch.cuda.get_device_capability(device),
        heads=attn.num_local_heads,
        top_k=attn.indexer.index_topk if attn.indexer is not None else 0,
        kv_lora_rank=attn.kv_lora_rank,
        qk_rope_head_dim=attn.qk_rope_head_dim,
        dcp_size=get_parallel().attn_dcp_size,
        modes=modes,
        k_scales={
            layer.self_attn.attn_mqa.layer_id: layer.self_attn.attn_mqa.k_scale_float
            for layer in layers
        },
    )
    if why:
        _log_once(f"{kmla_mod.SLOT} not applied to the {role}: {'; '.join(why)}")
        if kmla_mod.wide_on():
            _log_once(
                f"{kmla_mod.WIDE_ENV}: set but inactive for the {role}: "
                f"{kmla_mod.SLOT} not applied"
            )
        return None
    kmla = kmla_mod.build(device=device, heads=attn.num_local_heads, rows=rows)
    _log_once(f"{kmla_mod.SLOT} ({role}): {kmla.summary()}")
    if kmla_mod.wide_on():
        wide = kmla.wide_rows()
        if wide:
            _log_once(
                f"{kmla_mod.WIDE_ENV}: engaged for the {role}: "
                + "; ".join(f"rows {r} on {s} KV splits" for s, r in wide.items())
            )
        else:
            _log_once(
                f"{kmla_mod.WIDE_ENV}: set but inactive for the {role}: no row count "
                f"from {kmla_mod.WIDE_MIN_ROWS} past the 4-split wave"
            )
    return KmlaSlot(kmla, role=role)


TOPK_DISCARD_SLOT = "dp.attn_tp_topk_discard"


def build_topk_discard(slots):
    """The indexer's paged top-k v2 kernel that drops its scores from L2 with slot
    ``dp.attn_tp_topk_discard`` where the server's top-k takes SGLang's top-k v2 paged
    route, else None (logged)."""
    if TOPK_DISCARD_SLOT not in slots:
        return None
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
    from sglang.srt.runtime_context import get_exec

    from sgl_nvidia_mega.glm5_3.sm103.attention import topk_v2_discard

    why = topk_v2_discard.setup_reasons(
        DSATopKBackend(get_exec().kernel.dsa_topk_backend)
    )
    if why:
        _log_once(f"{TOPK_DISCARD_SLOT} not applied: {'; '.join(why)}")
        return None
    topk_v2_discard.build()
    _log_once(
        f"{TOPK_DISCARD_SLOT}: the indexer top-k on SGLang's top-k v2 paged route "
        "drops its scores from L2"
    )
    return topk_v2_discard.topk_transform_paged_v2_discard


OPROJ_PUSH_SLOT = "dp.attn_tp_oproj_push"


class OprojPushSlot:
    """``MegakernelSlots.attention_output_projection`` on the o_proj push (slot
    ``dp.attn_tp_oproj_push``): the o_proj GEMM pushes each row of its attention-TP
    partial sums into its owner rank's slot of ``push`` (``dp.attn_tp.AttnTpPush``,
    built with the o_proj push GEMM and the fused RS + norm), and returns a placeholder
    that SGLang's layer boundary hands, unread, to the FFN entry's reduce-scatter + add
    + norm, which only receives. ``norms``: each layer's post-attention RMSNorm, by the
    attention's layer id. Declines (None, before any launch) where the push does not
    take the call; SGLang's o_proj then runs."""

    def __init__(self, push, norms: dict) -> None:
        self.push = push
        self.norms = norms

    def __call__(self, module, x: torch.Tensor) -> Optional[torch.Tensor]:
        norm = self.norms.get(module.layer_id)
        if norm is None:
            return None
        return self.push.projection_reduce_scatter_push(
            x, module.o_proj.weight, norm=norm
        )


def oproj_push_gemm(model, rows, world_size: int):
    """The o_proj push GEMM (slot ``dp.attn_tp_oproj_push``) as ``dp.attn_tp.PushGemm``,
    compiled for the group row counts ``rows`` where SGLang's BF16 GEMM runs TGV
    (``oproj_push.build``; every target layer's o_proj has one shape), with the tactic
    its build compiled (None declines the push before any launch); None, logged, when
    it serves none of them."""
    from sgl_nvidia_mega.glm5_3.dp.attn_tp import PushGemm
    from sgl_nvidia_mega.glm5_3.sm103.attn_tp import oproj_push

    weight = _layers(model)[0].self_attn.o_proj.weight
    served = oproj_push.build(weight, rows, world_size)
    n, k = weight.shape
    if not served:
        _log_once(
            f"{OPROJ_PUSH_SLOT} not applied: at none of the group row counts "
            f"{sorted(set(rows))} does SGLang's BF16 GEMM run the [{n} x {k}] o_proj on "
            f"a TGV tactic the push runs, with the rows split over {world_size} ranks"
        )
        return None
    _log_once(
        f"{OPROJ_PUSH_SLOT}: the [{n} x {k}] o_proj pushes its rows from its GEMM at "
        f"group rows {sorted(served)} (TGV tactics {sorted(set(served.values()))}); "
        "SGLang's o_proj runs at the others"
    )
    index = weight.device.index

    def tactic(m: int, n: int, k: int):
        return oproj_push.built_tactic(index, m, n, k, world_size)

    return PushGemm(tactic=tactic, launch=oproj_push.gemm_reduce_scatter_push)


def oproj_norms(model) -> dict:
    """Each target layer's post-attention RMSNorm, by its attention's layer id (the
    norm the FFN entry's fused reduce-scatter applies after the pushed o_proj)."""
    return {
        layer.self_attn.layer_id: layer.post_attention_layernorm
        for layer in _layers(model)
    }
