# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Portions Copyright 2023-2024 SGLang Team (Apache-2.0)
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py (forward_absorb_prepare: its decode branch),
# python/sglang/srt/layers/attention/dsa_backend.py (DeepseekSparseAttnBackend.forward_decode, forward_extend: the sparse MLA's lengths).
"""Step group ``attention`` of the NextN draft's steps under DP attention at attention
TP > 1, with the attention slots' kernels the draft takes.

``DraftSteps`` runs the NextN layer's ``DeepseekV2AttentionMLA`` (``is_nextn``: its own
indexer, run whenever no MTP top-k carry is passed in, and its top-k handed on) as
SGLang does in a draft decode (``ForwardMode.DECODE``, one row a request) and a draft
extend (``DRAFT_EXTEND_V2``), on the DSA backend's TRT-LLM sparse MLA over the raw FP8
cache. It is ``dp.attention.KernelSteps`` (the stock copy
``attention.step.AttentionStep`` of the target-verify branches, the attention slots'
kernels as overrides) with what the draft modes take differently:

- draft decode in capture mode, with the layer's alt stream: ``forward_absorb_prepare``
  forks after the q_a / kv_a norms, runs the indexer (or mirrors the carried top-k) on
  the current stream and ``q_b_proj`` on the alt stream, issued after it, then joins
  (``indexer_split`` / ``_split_indexer_layer``). Eager draft decode and draft extend
  take the verify order (``q_b_proj``, then the indexer);
- the sparse MLA's lengths: ``forward_decode`` passes the per-request
  ``cache_seqlens_int32``; ``forward_extend`` (draft extend, as target verify) the
  per-token ``dsa_cache_seqlens_int32`` (``draft_seq_lens``). Where they cover fewer
  rows than the query (eager DP padding), SGLang runs the kernel on their rows only;
  ``draft_step_reasons`` hands such a step back;
- ``forward_decode`` takes the TRT-LLM route without ``forward_extend``'s ``use_mha``
  test, and in decode the indexer skips its logits only in a dense capture variant,
  which ``draft_step_reasons`` refuses (none exists on CUDA). Every other branch
  (the indexer's fused projection and quantization, ``_get_topk_paged`` called whole,
  the RoPE + FP8 quantization, the KV write, the W_UV projection) is the verify one.

The attention slots' kernels (one slot each, as for the target): uk_qpack (slot
``dp.attn_tp_uk_qpack``) in draft decode only, decided per (mode, rows); kmla (slot
``dp.attn_tp_kmla``) in both modes; the top-k build that drops the indexer scores from
L2 (slot ``dp.attn_tp_topk_discard``) on every indexer call. The draft takes no qkv_a
gather or push, o_proj push or indexer split. Numerics: the stock steps are SGLang's
draft attention bit for bit; each kernel's are its module's (``dp.uk_qpack``,
``dp.kmla``, ``sm103.attention.topk_v2_discard``).

``DraftTpAttention`` is ``dp.attention.TpAttention`` deciding per (mode, rows, capture
attention variant), at the first such step, from ``draft_step_reasons``; a step it
does not copy runs SGLang's attention module. ``build_draft_attention`` builds the
kernels for the draft's row counts before the KV cache is sized; ``stock_providers``
is the draft step's groups on their stock bodies (the parity check).
"""

from __future__ import annotations

import logging
from typing import Iterable, List, Optional, Sequence

import torch

from sgl_nvidia_mega.glm5_3.attention.step import PrologueOut, StepContext
from sgl_nvidia_mega.glm5_3.dp.attention import KernelSteps, TpAttention

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/model_executor/runner_utils/capture_mode.py": (
        "get_is_capture_mode",
        "get_capture_attention_variant",
    ),
    "srt/models/deepseek_common/attention_forward_methods/forward_methods.py": (
        "AttnForwardMethod",
        "MLA",
    ),
    "srt/runtime_context.py": (
        "get_parallel",
        "tp_rank",
        '"attn_dcp_size"',
        "get_spec",
    ),
    # the draft worker's DSA top-k backend (DSATopKBackend.resolve)
    "srt/arg_groups/fields/*.py": ("speculative_dsa_topk_backend",),
    # ForwardView, DsaView
    "srt/kernel_plugins/nvidia/binding.py|srt/megakernels/binding.py": (
        "dsa",
        "metadata",
        "decode_impl",
        "use_mha",
        "kv_cache_dtype",
        "use_fused_topk",
        "topk_backend",
        "dcp_size",
        "index_kpool",
        "hisparse",
    ),
    "srt/layers/attention/dsa/dsa_topk_backend.py": (
        "DSATopKBackend",
        "is_sgl_kernel",
        "is_flashinfer",
    ),
    # DSAMetadata
    "srt/layers/attention/dsa_backend.py": (
        "cache_seqlens_int32",
        "dsa_cache_seqlens_int32",
    ),
    "srt/model_executor/forward_batch_info.py": (
        "forward_mode",
        "attn_cp_metadata",
        "input_ids",
        "seq_lens",
    ),
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "is_decode",
        "is_draft_extend_v2",
    ),
    # the NextN draft model and its decoder layer's attention
    "srt/models/deepseek_nextn.py": ("model", "decoder"),
    "srt/models/deepseek_v2.py": (
        "self_attn",
        "alt_stream",
        "q_lora_rank",
        "kv_lora_rank",
        "qk_rope_head_dim",
        "q_a_layernorm",
        "kv_a_layernorm",
        "q_b_proj_forward",
        "rotary_emb",
        "w_kc",
        "attn_mqa",
        "num_local_heads",
        "indexer",
        "dispatch_attn_forward_method",
        "skip_topk",
        "is_nextn",
    ),
    "srt/models/deepseek_common/attention_forward_methods/forward_mla.py": (
        "should_run_indexer",
        "_split_q_nope_pe",
        "_fuse_rope_for_trtllm_mla",
        "_can_fuse_bmm_into_attention",
        "dsa_decode_absorb_under_indexer",
    ),
    "srt/layers/attention/dsa/dsa_indexer.py": (
        "index_topk",
        "use_dsa_indexer_fusion",
        "skip_rope",
        "is_neox_style",
        "fused_indexer_hadamard",
        "use_gfx950_fused_indexer",
        "dsa_enable_prefill_cp",
        "_aiter_fused_fp8_active",
    ),
    "srt/layers/radix_attention.py": (
        "is_cross_attention",
        "layer_id",
        "k_scale_float",
    ),
    "srt/layers/rotary_embedding/base.py": ("cos_sin_cache", "is_neox_style"),
}

# The SGLang function bodies whose draft-mode branches this module's steps copy or
# select, by the digest of their code (test/unit/test_contract.py pins them)
SGLANG_MIRRORS = {
    # the DECODE branch under capture mode (DraftSteps._split_indexer_layer); the other
    # draft branches are the verify ones attention.step copies
    "srt/models/deepseek_common/attention_forward_methods/forward_mla.py:DeepseekMLAForwardMixin.forward_absorb_prepare": "b5725ae563f87c3f",
    # the NextN layer runs its own indexer whenever no top-k carry is passed in
    "srt/models/deepseek_common/attention_forward_methods/forward_mla.py:DeepseekMLAForwardMixin.should_run_indexer": "ff6236921ec90a5a",
    # DECODE to forward_decode, DRAFT_EXTEND_V2 to forward_extend
    "srt/layers/attention/base_attn_backend.py:AttentionBackend.forward": "bc5fa8fffe7afd20",
    # no live-row narrowing of a DRAFT_EXTEND_V2 batch before the backend
    "srt/layers/attention/graph_utils.py:padded_extend_real_tokens": "cab3d0542cb3031b",
    # the lengths and route each draft mode hands the TRT-LLM sparse MLA (draft_seq_lens)
    "srt/layers/attention/dsa_backend.py:DeepseekSparseAttnBackend.forward_decode": (
        "57de1662b8b623f2",
        # SGLang main: a ROCm-only asm_q8 argument; the TRT-LLM route is unchanged
        "43117a356fe7395e",
    ),
    "srt/layers/attention/dsa_backend.py:DeepseekSparseAttnBackend.forward_extend": (
        "7560c15d7ae0fea5",
        # SGLang main: a ROCm-only asm_q8 argument and the decode-context-parallel
        # gathered prefill (DCP is handed back); the TRT-LLM route is unchanged
        "fe2d89455c7135fe",
    ),
    # is_prefill (draft extend) changes only the in-place attention output (same
    # values) and allows the eager row plan, which draft_step_reasons hands back
    "srt/layers/attention/dsa_backend.py:DeepseekSparseAttnBackend._forward_trtllm": (
        "daf33ae84bd4b6d1",
        # SGLang main, without the eager DP-padded row plan and the in-place output
        # above: the captured draft steps take the same branches
        "55b7e463512ba3cd",
    ),
    "srt/layers/attention/dsa_backend.py:_plan_live_rows": "558f39087260e381",
    # DECODE and DRAFT_EXTEND_V2 take the fused projection and _get_topk_paged, as verify
    "srt/layers/attention/dsa/dsa_indexer.py:Indexer.forward_cuda": (
        "c66ceb7c2d877a5f",
        # SGLang main: the eager-idle test and the fused head-gate scale gain non-CUDA
        # forms; on CUDA the same branches
        "4c7b80c1cccbcb50",
    ),
    # DECODE skips the logits only in a dense capture variant (draft_step_reasons)
    "srt/layers/attention/dsa/dsa_indexer.py:Indexer._should_skip_logits_computation": (
        "6aa364a226461612",
        # SGLang main renames a local
        "19151bfc187e1642",
    ),
}

# The step modes (Step.mode) the draft's attention serves
DRAFT_MODES = ("draft_decode", "draft_extend")
# indexer_split's fork of forward_absorb_prepare's capture-mode DECODE branch
DECODE_FORK = "decode"


def mode_name(mode) -> str:
    """``Step.mode`` of a draft forward mode, else the mode's name."""
    if mode.is_decode():
        return "draft_decode"
    if mode.is_draft_extend_v2():
        return "draft_extend"
    return str(getattr(mode, "name", mode))


def draft_seq_lens(metadata, decode: bool):
    """The cache lengths SGLang hands the TRT-LLM sparse MLA: ``forward_decode`` the
    per-request ``cache_seqlens_int32``; ``forward_extend`` the per-token
    ``dsa_cache_seqlens_int32`` (``_forward_trtllm`` falls back to
    ``cache_seqlens_int32`` when it is None)."""
    if decode:
        return metadata.cache_seqlens_int32
    seq_lens = metadata.dsa_cache_seqlens_int32
    return metadata.cache_seqlens_int32 if seq_lens is None else seq_lens


def draft_step_reasons(model, forward_batch, view) -> List[str]:
    """Why SGLang's draft attention would leave the branches ``DraftSteps`` copies
    (empty if it would not); ``model`` is the NextN draft model, ``view`` the running
    forward's ForwardView. Host facts of the step, alike on the ranks of the
    attention-TP group; read at the first step of each (mode, rows, capture variant)."""
    from sglang.srt.model_executor.runner_utils.capture_mode import (
        get_capture_attention_variant,
    )
    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_methods import (
        AttnForwardMethod,
    )

    mode = forward_batch.forward_mode
    decode = mode.is_decode()
    if not (decode or mode.is_draft_extend_v2()):
        return [f"{mode_name(mode)} forward (served: draft decode, draft extend)"]
    if view is None:
        return ["the step has no forward view"]
    dsa = view.dsa
    if dsa is None:
        return ["the attention backend is not the DSA backend (no DSA view)"]
    reasons: List[str] = []
    if dsa.decode_impl != "trtllm":
        reasons.append(
            f"the sparse MLA is not the TRT-LLM kernel (impl {dsa.decode_impl!r})"
        )
    if not decode and dsa.use_mha:
        # forward_extend's route test (forward_decode has none)
        reasons.append("the draft extend runs MHA")
    if dsa.kv_cache_dtype != torch.float8_e4m3fn:
        reasons.append(f"KV cache dtype {dsa.kv_cache_dtype} is not fp8_e4m3")
    if not dsa.use_fused_topk:
        reasons.append("the fused DSA top-k page table is off")
    elif not (dsa.topk_backend.is_sgl_kernel() or dsa.topk_backend.is_flashinfer()):
        reasons.append(f"DSA top-k backend {dsa.topk_backend} is not supported")
    if dsa.dcp_size != 1 or dsa.index_kpool > 1:
        reasons.append(
            "decode context parallelism / index K-pool layouts are not supported"
        )
    if dsa.hisparse:
        reasons.append("HiSparse is not supported")
    if forward_batch.attn_cp_metadata is not None:
        reasons.append("attention context parallelism is not supported")
    variant = get_capture_attention_variant()
    if variant is not None:
        reasons.append(f"capture attention variant {variant!r}")
    rows = int(forward_batch.input_ids.shape[0])
    seq_lens = draft_seq_lens(view.metadata, decode)
    if forward_batch.seq_lens.numel() == 0 or seq_lens is None:
        reasons.append("the batch has no sequence lengths")
    elif seq_lens.shape[0] != rows:
        reasons.append(
            f"the attention metadata covers {seq_lens.shape[0]} of {rows} query rows"
        )

    attn = model.model.decoder.self_attn
    indexer = getattr(attn, "indexer", None)
    why = []
    if attn.dispatch_attn_forward_method(forward_batch) != AttnForwardMethod.MLA:
        why.append("not absorbed MLA")
    if attn.q_lora_rank is None or attn.rotary_emb is None:
        why.append("no q_lora / RoPE")
    if not attn._fuse_rope_for_trtllm_mla(forward_batch):
        why.append("RoPE is not fused into the FP8 query quantization")
    if attn._can_fuse_bmm_into_attention(forward_batch):
        why.append("the W_UK bmm is fused into attention")
    if getattr(attn, "w_kc", None) is None or attn.w_kc.dtype != torch.bfloat16:
        why.append("W_UK is not bf16")
    if getattr(attn, "_kimi_split_gguf_kv_b", False) or hasattr(
        attn, "prepare_attention_output_gate"
    ):
        why.append("unsupported attention variant")
    if getattr(attn, "dsa_decode_absorb_under_indexer", False):
        why.append("the Q absorb runs under the indexer")
    if attn.attn_mqa.is_cross_attention:
        why.append("cross attention")
    # should_run_indexer: a NextN layer runs its own indexer without a top-k carry
    runs_indexer = attn.skip_topk is not None and (
        not attn.skip_topk or getattr(attn, "is_nextn", False)
    )
    if attn.skip_topk is None or (runs_indexer and indexer is None):
        why.append("no DSA indexer")
    elif indexer is not None:
        if not indexer.use_dsa_indexer_fusion:
            why.append("the indexer projections are not fused")
        if indexer.skip_rope:
            why.append("the indexer has no RoPE")
        if indexer.is_neox_style or indexer.fused_indexer_hadamard:
            # the indexer query copy rotates interleaved pairs, without a Hadamard
            why.append("the indexer's RoPE is NeoX style")
        if (
            indexer.use_gfx950_fused_indexer
            or indexer.dsa_enable_prefill_cp
            or indexer._aiter_fused_fp8_active(forward_batch)
        ):
            why.append("unsupported indexer path")
    if why:
        reasons.append("the draft layer: " + ", ".join(why))
    return reasons


class DraftSteps(KernelSteps):
    """The attention steps of the NextN draft layer in draft decode and draft extend
    (see the module docstring), with the attention slots' kernels ``uk``
    (``dp.uk_qpack.UkQpack``), ``kmla`` (``dp.kmla.KmlaSparseMLA``) and ``discard``
    (the top-k discard build); none of them: the stock steps."""

    def __init__(
        self,
        *,
        uk=None,
        kmla=None,
        discard: bool = False,
        layer_ids: Sequence[int] = (),
    ) -> None:
        super().__init__(uk=uk, kmla=kmla, discard=discard, layer_ids=layer_ids)

    @property
    def is_stock(self) -> bool:
        """Whether every step is SGLang's (no kernel serves)."""
        return self.uk is None and self.kmla is None and not self.discard

    def check_mode(self, attn, mode) -> None:
        if not (mode.is_decode() or mode.is_draft_extend_v2()):
            raise RuntimeError(
                "DraftSteps serves draft decode and draft extend forwards only "
                f"(got {mode})"
            )

    def indexer_split(self, attn, step: StepContext, run_indexer: bool):
        """``DECODE_FORK`` where ``forward_absorb_prepare`` takes its DECODE branch
        (capture mode, the layer's alt stream; q_lora set and no DCP Q replication,
        which ``draft_step_reasons`` holds), else None (the verify order)."""
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        if (
            step.forward_batch.forward_mode.is_decode()
            and attn.alt_stream is not None
            and get_is_capture_mode()
        ):
            return DECODE_FORK
        return None

    def _split_indexer_layer(
        self, attn, x, qkv_latent, prev_topk_indices, step: StepContext, fork: str
    ):
        """(prologue out, top-k indices) of the DECODE branch: the q_a / kv_a norms
        overlapped, then the indexer (or the carried top-k mirrored into this layer's
        capture slot) on the current stream and ``q_b_proj`` on the alt stream, issued
        after it so the join stays on the main lane at graph replay."""
        if fork != DECODE_FORK:
            return super()._split_indexer_layer(
                attn, x, qkv_latent, prev_topk_indices, step, fork
            )
        if step.pre_normed is not None:
            raise RuntimeError("draft decode: the draft layer gathers no projection")
        # forward_absorb_prepare (q_lora_rank set), capture mode with the alt stream
        q, latent_cache = qkv_latent.split(
            [attn.q_lora_rank, attn.kv_lora_rank + attn.qk_rope_head_dim], dim=-1
        )
        k_nope = latent_cache[..., : attn.kv_lora_rank]
        alt = attn.alt_stream
        current_stream = torch.cuda.current_stream()
        alt.wait_stream(current_stream)
        q = attn.q_a_layernorm(q)
        with torch.cuda.stream(alt):
            k_nope = attn.kv_a_layernorm(k_nope)
        current_stream.wait_stream(alt)
        q_lora = q
        # the decode branch (no Q absorb under the indexer)
        current_stream = torch.cuda.current_stream()
        alt.wait_stream(current_stream)
        k_nope = k_nope.unsqueeze(1)
        index_q = None
        if attn.should_run_indexer(prev_topk_indices):
            index_q = self._index_query(attn, x, q_lora, step)
        topk_indices = self.indexer(attn, index_q, prev_topk_indices, step)
        with torch.cuda.stream(alt):
            q = attn.q_b_proj_forward(q)
        current_stream.wait_stream(alt)
        q_nope, q_pe, k_pe = attn._split_q_nope_pe(q, latent_cache)
        return PrologueOut(q_lora, q_nope, q_pe, k_nope, k_pe), topk_indices

    def _index_query(self, attn, x, q_lora, step: StepContext):
        """The indexer key store and query, as ``AttentionStep.forward`` runs them."""
        if self._stock_index_steps():
            return self._index_k_and_q(attn, x, q_lora, step)
        self.index_k(attn, x, step.positions, step)
        return self.index_q(attn, x, q_lora, step)

    def sparse_mla_seq_lens(self, metadata, step: StepContext, rows: int):
        """``draft_seq_lens`` of the step's mode. Raises when they do not cover
        exactly ``rows`` rows (SGLang would run the kernel on their rows only; such a
        step was handed back by ``draft_step_reasons``)."""
        seq_lens = draft_seq_lens(metadata, step.forward_batch.forward_mode.is_decode())
        if seq_lens is None or seq_lens.shape[0] != rows:
            raise RuntimeError(
                f"draft attention: {rows} query rows, lengths for "
                f"{None if seq_lens is None else seq_lens.shape[0]} rows"
            )
        return seq_lens

    def _uk_serves(self, step: StepContext, rows: int) -> bool:
        """uk_qpack serves a built row count of a draft decode (``uk_qpack.mode_reason``:
        decode and target verify, not draft extend), decided once per (mode, rows):
        draft decode and draft extend can share a row count."""
        if self.uk is None:
            return False
        from sgl_nvidia_mega.glm5_3.dp import uk_qpack

        mode = step.forward_batch.forward_mode
        key = (mode.is_decode(), rows)
        got = self._uk_rows.get(key)
        if got is None:
            got = self._uk_rows[key] = bool(
                rows in self.uk.rows
                and uk_qpack.mode_reason(mode) is None
                and self.uk.served(step.view, self.layer_ids, mode, role="draft")
            )
        return got


class DraftTpAttention(TpAttention):
    """The NextN draft's ``attention`` group at attention TP > 1: ``TpAttention`` on
    ``DraftSteps``, with no o_proj push or indexer split. A step whose (mode, rows,
    capture variant) ``draft_step_reasons`` refuses runs SGLang's attention module."""

    def __init__(self, nextn, steps: Optional[DraftSteps] = None) -> None:
        super().__init__(nextn, steps if steps is not None else DraftSteps())

    @property
    def is_stock(self) -> bool:
        return (
            bool(getattr(self.steps, "is_stock", False))
            and self.oproj is None
            and self.split is None
        )

    def _copied(self, rows: int, step) -> bool:
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_capture_attention_variant,
        )

        fb = step.forward_batch
        key = (mode_name(fb.forward_mode), rows, get_capture_attention_variant())
        why = self._reasons.get(key)
        if why is None:
            why = self._reasons[key] = draft_step_reasons(self.model, fb, step.view)
            if why and _rank0():
                logger.info(
                    "NVIDIA megakernel: GLM-5.3 DP attention: %s width %d runs "
                    "SGLang's draft attention: %s",
                    key[0],
                    rows,
                    "; ".join(why),
                )
        return not why


def build_draft_attention(
    nextn,
    slots,
    *,
    decode_rows: Iterable[int],
    extend_rows: Iterable[int],
    rank0: bool,
) -> Optional[DraftTpAttention]:
    """The draft's ``attention`` group at attention TP > 1 with the kernels of the
    requested slots that the setup takes, each built before the KV cache is sized
    (one that cannot serve is logged, not applied): uk_qpack at ``decode_rows`` (a
    draft decode's DP-group rows), kmla at ``decode_rows`` and ``extend_rows`` (a draft
    extend's rows, requests x draft tokens), the top-k discard module. None (SGLang's
    attention module) when none applies."""
    want = {
        "dp.attn_tp_uk_qpack",
        "dp.attn_tp_kmla",
        "dp.attn_tp_topk_discard",
    } & set(slots)
    if not want:
        return None
    from sgl_nvidia_mega.glm5_3 import runtime
    from sgl_nvidia_mega.glm5_3.dp import KV_WRITE, binding_lacks
    from sgl_nvidia_mega.glm5_3.dp import kmla as kmla_mod
    from sgl_nvidia_mega.glm5_3.dp import uk_qpack

    attn = nextn.model.decoder.self_attn
    layer_id = attn.attn_mqa.layer_id
    decode_rows = sorted({int(r) for r in decode_rows if int(r) > 0})
    extend_rows = sorted({int(r) for r in extend_rows if int(r) > 0})
    uk = kmla = None
    if "dp.attn_tp_uk_qpack" in want:
        why = uk_qpack.setup_reasons(
            w_kc=attn.w_kc,
            cos_sin_cache=attn.rotary_emb.cos_sin_cache,
            is_neox=attn.rotary_emb.is_neox_style,
        ) + binding_lacks(KV_WRITE)
        heads = uk_qpack.heads_reason(
            attn.num_local_heads, runtime.listed("dp.attn_tp_uk_qpack")
        )
        if heads is not None:
            why.append(heads)
        if why:
            _log(rank0, "draft dp.attn_tp_uk_qpack not applied: %s", "; ".join(why))
        else:
            uk = uk_qpack.build(
                w_kc=attn.w_kc,
                cos_sin_cache=attn.rotary_emb.cos_sin_cache,
                is_neox=False,
                rows=decode_rows,
            )
            _log(rank0, "draft dp.attn_tp_uk_qpack (draft decode): %s", uk.summary())
    if "dp.attn_tp_kmla" in want:
        from sglang.srt.runtime_context import get_parallel

        device = attn.w_kc.device
        why = kmla_mod.setup_reasons(
            capability=torch.cuda.get_device_capability(device),
            heads=attn.num_local_heads,
            top_k=attn.indexer.index_topk if attn.indexer is not None else 0,
            kv_lora_rank=attn.kv_lora_rank,
            qk_rope_head_dim=attn.qk_rope_head_dim,
            dcp_size=get_parallel().attn_dcp_size,
            modes=DRAFT_MODES,
            k_scales={layer_id: getattr(attn.attn_mqa, "k_scale_float", None)},
        )
        if why:
            _log(rank0, "draft dp.attn_tp_kmla not applied: %s", "; ".join(why))
        else:
            kmla = kmla_mod.build(
                device=device,
                heads=attn.num_local_heads,
                rows=sorted(set(decode_rows) | set(extend_rows)),
            )
            _log(rank0, "draft dp.attn_tp_kmla: %s", kmla.summary())
    discard = False
    if "dp.attn_tp_topk_discard" in want:
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
        from sglang.srt.runtime_context import get_spec

        from sgl_nvidia_mega.glm5_3.sm103.attention import topk_v2_discard

        # the draft worker's top-k backend, as DSATopKBackend.resolve picks it
        why = topk_v2_discard.setup_reasons(
            DSATopKBackend(get_spec().speculative_dsa_topk_backend)
        )
        if why:
            _log(rank0, "draft dp.attn_tp_topk_discard not applied: %s", "; ".join(why))
        else:
            topk_v2_discard.build()
            discard = True
            _log(
                rank0,
                "draft dp.attn_tp_topk_discard: the indexer top-k on SGLang's top-k v2 "
                "paged route drops its scores from L2",
            )
    if uk is None and kmla is None and not discard:
        return None
    return DraftTpAttention(
        nextn, DraftSteps(uk=uk, kmla=kmla, discard=discard, layer_ids=(layer_id,))
    )


def stock_providers(nextn):
    """The step groups of a draft step on their stock bodies (the parity check):
    ``executor.DpProviders.stock()``, and at attention TP > 1 (``hops.TpHops``) the
    attention on ``DraftTpAttention`` with the stock ``DraftSteps``."""
    from sgl_nvidia_mega.glm5_3.dp.executor import DpProviders

    providers = DpProviders.stock()
    if getattr(providers.hops, "owns_residual", False):
        providers.attention = DraftTpAttention(nextn)
    return providers


def _rank0() -> bool:
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().tp_rank == 0


def _log(rank0: bool, msg: str, *args) -> None:
    if rank0:
        logger.info("NVIDIA megakernel: GLM-5.3 " + msg, *args)
