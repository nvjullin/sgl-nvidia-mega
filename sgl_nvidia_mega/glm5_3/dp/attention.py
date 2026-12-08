# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Portions Copyright 2023-2024 SGLang Team (Apache-2.0)
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/srt/models/deepseek_v2.py (DeepseekV2AttentionMLA.forward, forward_prepare, forward_core),
# python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py (_finish_absorb_output).
"""Step group ``attention`` of a DP-attention verify step at attention TP > 1.

``TpAttention`` runs a layer's attention as ``DeepseekV2AttentionMLA.forward`` does on
the absorbed-MLA verify path: the attention steps of ``attention.step.AttentionStep``
(the stock copy of ``forward_absorb_prepare`` / ``forward_absorb_core`` and the DSA
backend's TRT-LLM sparse MLA; the attention slots' kernels replace steps there), then
the output projection of ``_finish_absorb_output``: ``o_proj`` on SGLang's BF16 GEMM,
or (slot ``dp.attn_tp_oproj_push``) the o_proj GEMM pushing its rows into the
attention-TP reduce-scatter that the next hop (``hops.TpHops``) only receives. With
every step stock it is SGLang's attention bit for bit.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

import torch

from sgl_nvidia_mega.glm5_3.attention.step import (
    AttentionStep,
    PrologueOut,
    StepContext,
    pad_topk_indices,
    pad_trtllm_sparse_page_table,
)
from sgl_nvidia_mega.glm5_3.dp.executor import LayerContext

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/models/deepseek_v2.py": (
        "self_attn",
        "o_proj",
        "next_skip_topk",
        "maybe_use_decode_attn_tp",
        "attn_mqa",
        "w_kc",
        "rotary_emb",
        "num_local_heads",
        "kv_lora_rank",
        "qk_rope_head_dim",
        "q_lora_rank",
        "q_b_proj_forward",
        "post_attention_layernorm",
        "weight",
        "indexer",
        "model",
        "layers",
        "start_layer",
        "end_layer",
    ),
    "srt/models/deepseek_common/attention_forward_methods/forward_mla.py": (
        "_split_q_nope_pe",
    ),
    "srt/layers/radix_attention.py": (
        "layer_id",
        "tp_q_head_num",
        "head_dim",
        "scaling",
        "k_scale_float",
    ),
    "srt/layers/rotary_embedding/base.py": ("cos_sin_cache", "is_neox_style"),
    "srt/kernel_plugins/nvidia/binding.py": (
        "dsa",
        "kv_pool",
        "get_key_buffer",
        "metadata",
        "physical_page_size",
        "kv_cache_dim",
    ),
    "srt/model_executor/forward_batch_info.py": (
        "forward_mode",
        "positions",
        "input_ids",
    ),
    "srt/runtime_context.py": (
        "get_parallel",
        "tp_rank",
        '"attn_dcp_size"',
        "get_spec",
        "get_exec",
    ),
    "srt/arg_groups/fields/*.py": ("speculative_num_draft_tokens", "dsa_topk_backend"),
    "srt/layers/attention/dsa/dsa_topk_backend.py": ("DSATopKBackend",),
    "srt/state_capturer/indexer_topk.py": ("maybe_capture_indexer_topk",),
    "srt/layers/attention/dsa/dsa_indexer.py": (
        "index_topk",
        "n_heads",
        "head_dim",
        "_get_topk_paged",
    ),
    "srt/layers/attention/dsa/dsa_indexer_metadata.py": ("topk_transform",),
}

# The SGLang function bodies this module copies, by the digest of their code
# (test/unit/test_contract.py pins them)
SGLANG_MIRRORS = {
    "srt/models/deepseek_v2.py:DeepseekV2AttentionMLA.forward": "6e7db01cc6ff5365",
    "srt/models/deepseek_v2.py:DeepseekV2AttentionMLA.forward_prepare": "385e89362cb6c939",
    "srt/models/deepseek_common/attention_forward_methods/forward_mla.py:_finish_absorb_output": "dfeeb8efe407b273",
}


class TpAttention:
    """One verify width's attention group at attention TP > 1 (see the module
    docstring). ``steps``: the attention steps (``AttentionStep`` or a subclass whose
    overrides run the attention slots' kernels); ``oproj``: the o_proj push
    (``dp.attn_tp`` glue: a callable ``(x, layer) -> placeholder or None``), or None."""

    def __init__(
        self, model, steps: Optional[AttentionStep] = None, *, oproj=None, split=None
    ) -> None:
        self.model = model
        self.steps = steps if steps is not None else AttentionStep()
        self.oproj = oproj
        # the indexer top-k split over attention TP (dp.indexer_split.IndexerTpSplit;
        # slot dp.attn_tp_indexer_split), planned at the step's start, or None
        self.split = split
        # rows -> why SGLang's verify attention leaves the branches AttentionStep copies
        # (decided at a width's first capture; such a width runs SGLang's module)
        self._reasons: dict = {}

    @property
    def is_stock(self) -> bool:
        return (
            type(self.steps) is AttentionStep
            and self.oproj is None
            and self.split is None
        )

    def begin(self, step: LayerContext) -> None:
        """At the step's start: fork the indexer split's plan for this width onto its
        side stream (it overlaps the embedding and the first layers)."""
        step.split_view = None
        if self.split is not None:
            rows = int(step.forward_batch.input_ids.shape[0])
            if self.split.serves(rows):
                view = step.view
                step.split_view = self.split.plan(rows, view.metadata, view.dsa)

    def end(self, step: LayerContext) -> None:
        """At the step's end: join a plan no layer waited for."""
        if self.split is not None:
            self.split.wait(step.split_view)
        step.split_view = None

    def _copied(self, rows: int, step: LayerContext) -> bool:
        from sgl_nvidia_mega.glm5_3.attention.step import attention_step_reasons

        why = self._reasons.get(rows)
        if why is None:
            why = self._reasons[rows] = attention_step_reasons(
                self.model, step.forward_batch, step.view
            )
            if why:
                from sglang.srt.runtime_context import get_parallel

                if get_parallel().tp_rank == 0:
                    logger.info(
                        "NVIDIA megakernel: GLM-5.3 DP attention: verify width %d runs "
                        "SGLang's attention: %s",
                        rows,
                        "; ".join(why),
                    )
        return not why

    def pushes_qkv_a(self, layer, x: torch.Tensor, step: LayerContext) -> bool:
        """Whether this step's first launch for ``layer`` is the qkv_a push GEMM on
        ``x``, this rank's slice of the rows (host state only): the width runs the
        attention copy, the layer's projection is gathered and the push takes it."""
        qkv = getattr(self.steps, "qkv", None)
        if qkv is None or qkv.collectives is None:
            return False
        weight = qkv.weights.get(layer.self_attn.layer_id)
        # the operands projection_all_gather_pushed takes
        if weight is None or x.dim() != 2:
            return False
        if any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (x, weight)):
            return False
        if not self._copied(int(step.forward_batch.input_ids.shape[0]), step):
            return False
        n, k = weight.shape
        return x.shape[-1] == k and qkv.collectives.qkv_a_push_applies(x.shape[0], n, k)

    def forward(self, layer, x, prev_topk_indices, step: LayerContext):
        """The attention output (R rows of partial sums over the attention-TP group,
        or the o_proj push's placeholder) and the top-k indices this layer hands to
        the next skip-top-k layer (None when it hands none)."""
        attn = layer.self_attn
        if x.shape[0] == 0:
            # forward_prepare: an empty batch returns its input
            return x, None
        if not self._copied(int(step.forward_batch.input_ids.shape[0]), step):
            from sgl_nvidia_mega.glm5_3.dp.executor import DpAttention

            if step.input_on_slices:
                # SGLang's module takes the group's rows
                x = step.gather_input(x)
            return DpAttention().forward(layer, x, prev_topk_indices, step)
        sc = StepContext(
            forward_batch=step.forward_batch,
            positions=step.positions,
            zero_allocator=step.zero_allocator,
            view=step.view,
            input_on_slices=step.input_on_slices,
            split_view=step.split_view,
        )
        out, topk_indices = self.steps.forward(layer, x, prev_topk_indices, sc)
        with attn.maybe_use_decode_attn_tp(step.forward_batch):
            # _finish_absorb_output (no attention output gate on this model)
            output = None if self.oproj is None else self.oproj(out, layer)
            if output is None:
                output, _ = attn.o_proj(out)
        return output, topk_indices


class KernelSteps(AttentionStep):
    """``AttentionStep`` with the attention slots' kernels in place of its steps where
    they serve a width (decided once per row count, at its first capture, from facts
    every rank of the group shares):

    - ``uk``: uk_qpack (``dp.uk_qpack.UkQpack``; slot ``dp.attn_tp_uk_qpack``) in
      place of ``q_absorb`` + ``rope_cache``: the W_UK absorb, RoPE, FP8 query and the
      KV-cache write in one kernel (its tcgen05 kernel bit for bit the steps it
      replaces, its Triton kernel with changed arithmetic: ``dp.uk_qpack``);
    - ``kmla``: kmla (``dp.kmla.KmlaSparseMLA``; slot ``dp.attn_tp_kmla``) in place of
      the TRT-LLM sparse MLA (changes the arithmetic: softmax over 8 or 4 KV splits).
    """

    def __init__(
        self,
        *,
        uk=None,
        kmla=None,
        qkv=None,
        split=None,
        discard: bool = False,
        layer_ids: Sequence[int] = (),
    ) -> None:
        self.uk = uk
        self.kmla = kmla
        # dp.qkv_a.QkvAGather (slots dp.attn_tp_qkv_a_gather / _push), or None
        self.qkv = qkv
        # dp.indexer_split.IndexerTpSplit (slot dp.attn_tp_indexer_split), or None
        self.split = split
        # the top-k on the build that drops the scores from L2 after their last read
        # (slot dp.attn_tp_topk_discard; same top-k, an L2 cache hint)
        self.discard = discard
        self.layer_ids = tuple(layer_ids)
        self._uk_rows: dict = {}
        self._kmla_checked = False

    def _uk_serves(self, step: StepContext, rows: int) -> bool:
        if self.uk is None:
            return False
        got = self._uk_rows.get(rows)
        if got is None:
            got = self._uk_rows[rows] = rows in self.uk.rows and self.uk.served(
                step.view, self.layer_ids, step.forward_batch.forward_mode
            )
        return got

    def qkv_a(self, attn, x, step: StepContext):
        """With the merged projection: [q_lora | kv_lora + rope] of the group's rows,
        the indexer's [key | head gate] columns handed on in ``step.index_kw`` and the
        q_a / kv_a norms in ``step.pre_normed`` when the pushed receive wrote them
        (``forward_absorb_prepare``'s split of a gathered projection)."""
        step.pre_normed = None
        if self.qkv is None or attn.layer_id not in self.qkv.layers:
            if step.input_on_slices:
                raise RuntimeError(
                    f"layer {attn.layer_id}: the attention input is on attention-TP "
                    "slices but the layer has no gathered projection"
                )
            return super().qkv_a(attn, x, step)
        latent = self.qkv.project(attn, x, step)
        width = attn.q_lora_rank + attn.kv_lora_rank + attn.qk_rope_head_dim
        if latent.shape[-1] > width:
            latent, step.index_kw = latent.split(
                [width, latent.shape[-1] - width], dim=-1
            )
        return latent

    def prologue(self, attn, qkv_latent, step: StepContext) -> PrologueOut:
        if step.pre_normed is None:
            return super().prologue(attn, qkv_latent, step)
        # forward_absorb_prepare with the norms the gather already wrote
        _, latent_cache = qkv_latent.split(
            [attn.q_lora_rank, attn.kv_lora_rank + attn.qk_rope_head_dim], dim=-1
        )
        q, k_nope = step.pre_normed
        q_lora = q
        k_nope = k_nope.unsqueeze(1)
        q = attn.q_b_proj_forward(q)
        q_nope, q_pe, k_pe = attn._split_q_nope_pe(q, latent_cache)
        return PrologueOut(q_lora, q_nope, q_pe, k_nope, k_pe)

    def indexer(self, attn, index_q, prev_topk_indices, step: StepContext):
        """With the split: the layer's top-k computed on this rank's share of the rows
        and gathered over attention TP; with the discard: on the discard build."""
        if index_q is None or (step.split_view is None and not self.discard):
            return super().indexer(attn, index_q, prev_topk_indices, step)
        from sglang.srt.state_capturer.indexer_topk import maybe_capture_indexer_topk

        # the DSA indexer's forward_cuda, as AttentionStep.indexer runs it
        fb = step.forward_batch
        metadata = step.view.dsa.indexer_metadata(attn.layer_id, fb)
        if metadata is None:
            raise RuntimeError(
                "DP-attention verify step: the attention backend has no indexer metadata"
            )
        indexer = attn.indexer
        local = indexer._get_topk_paged
        if self.discard:

            def local(fb, layer_id, q_fp8, weights, md):
                return indexer._get_topk_paged(
                    fb, layer_id, q_fp8, weights, _DiscardTopk(md)
                )

        if step.split_view is not None:
            topk = self.split.topk(
                step.split_view,
                indexer,
                fb,
                attn.layer_id,
                index_q.q_fp8,
                index_q.weights,
                metadata,
                local_topk=local,
            )
        else:
            topk = local(fb, attn.layer_id, index_q.q_fp8, index_q.weights, metadata)
        return maybe_capture_indexer_topk(attn.layer_id, topk)

    def q_absorb(self, attn, q_nope, step: StepContext):
        if self._uk_serves(step, q_nope.shape[0]):
            # uk_qpack absorbs W_UK itself (rope_cache)
            return q_nope
        return super().q_absorb(attn, q_nope, step)

    def rope_cache(self, attn, q_nope_out, q_pe, k_nope, k_pe, step: StepContext):
        if not self._uk_serves(step, q_pe.shape[0]):
            return super().rope_cache(attn, q_nope_out, q_pe, k_nope, k_pe, step)
        from sgl_nvidia_mega.glm5_3.dp.uk_qpack import write_target

        kv_rows, loc = write_target(step.view, attn.attn_mqa.layer_id)
        return self.uk(
            q_nope=q_nope_out,
            q_pe=q_pe,
            k_nope=k_nope,
            k_pe=k_pe,
            positions=step.forward_batch.positions,
            cos_sin_cache=attn.rotary_emb.cos_sin_cache,
            w_kc=attn.w_kc,
            kv_rows=kv_rows,
            loc=loc,
        )

    def sparse_mla(self, attn, q_fp8, topk_indices, step: StepContext):
        rows = q_fp8.shape[0]
        if self.kmla is None or not self.kmla.serves(rows):
            return super().sparse_mla(attn, q_fp8, topk_indices, step)
        view = step.view
        dsa = view.dsa
        if not self._kmla_checked:
            # the backend's layout, fixed for the server's life (raises: the DP spec's
            # pinned arguments admit no other)
            self.kmla.check_view(dsa)
            self._kmla_checked = True
        layer = attn.attn_mqa
        # the operands of the TRT-LLM call it replaces (AttentionStep.sparse_mla)
        k_cache = view.kv_pool.get_key_buffer(layer.layer_id)
        kv_cache = k_cache.view(-1, dsa.physical_page_size, dsa.kv_cache_dim)
        q_all = q_fp8.view(-1, layer.tp_q_head_num, layer.head_dim)
        if topk_indices is not None:
            topk_indices = pad_topk_indices(topk_indices, rows)
        page_table_1, _ = pad_trtllm_sparse_page_table(topk_indices)
        k_scale = (
            layer.k_scale_float
            if getattr(layer, "k_scale_float", None) is not None
            else 1.0
        )
        seq_lens = self.sparse_mla_seq_lens(view.metadata, step, rows)
        out = self.kmla.forward(
            q_all, kv_cache, page_table_1, seq_lens, 1.0 * k_scale * layer.scaling
        )
        return out.view(-1, attn.num_local_heads, attn.kv_lora_rank)


def build_attention(model, slots, widths, *, rank0: bool, qkv=None, collectives=None):
    """The ``attention`` group of a target verify step served by ``hops.TpHops``:
    ``TpAttention`` on ``KernelSteps`` with the kernels of the requested slots that the
    setup takes (each built before the KV cache is sized; one that cannot serve is
    logged, not applied), ``qkv`` (``dp.qkv_a.QkvAGather``) and the o_proj push of
    ``collectives`` (``dp.attn_tp.AttnTpPush`` built with it), or None (SGLang's
    attention module) with none of them."""
    want = {
        "dp.attn_tp_uk_qpack",
        "dp.attn_tp_kmla",
        "dp.attn_tp_indexer_split",
        "dp.attn_tp_topk_discard",
    } & set(slots)
    oproj = collectives is not None and collectives.has_oproj_push
    if not want and qkv is None and not oproj:
        return None
    from sglang.srt.runtime_context import get_parallel

    from sgl_nvidia_mega.glm5_3 import runtime
    from sgl_nvidia_mega.glm5_3.dp import KV_WRITE, binding_lacks
    from sgl_nvidia_mega.glm5_3.dp import kmla as kmla_mod
    from sgl_nvidia_mega.glm5_3.dp import uk_qpack

    mm = model.model
    layers = [mm.layers[i] for i in range(mm.start_layer, mm.end_layer)]
    attn = layers[0].self_attn
    layer_ids = [layer.self_attn.attn_mqa.layer_id for layer in layers]
    # the attention runs on a DP group's rows (the step's width)
    rows = sorted(set(widths))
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
            _log(rank0, "dp.attn_tp_uk_qpack not applied: %s", "; ".join(why))
        else:
            uk = uk_qpack.build(
                w_kc=attn.w_kc,
                cos_sin_cache=attn.rotary_emb.cos_sin_cache,
                is_neox=False,
                rows=rows,
            )
            _log(rank0, "dp.attn_tp_uk_qpack: %s", uk.summary())
    if "dp.attn_tp_kmla" in want:
        device = attn.w_kc.device
        why = kmla_mod.setup_reasons(
            capability=torch.cuda.get_device_capability(device),
            heads=attn.num_local_heads,
            top_k=attn.indexer.index_topk if attn.indexer is not None else 0,
            kv_lora_rank=attn.kv_lora_rank,
            qk_rope_head_dim=attn.qk_rope_head_dim,
            dcp_size=get_parallel().attn_dcp_size,
            modes=("target_verify",),
            k_scales={
                i: getattr(layer.self_attn.attn_mqa, "k_scale_float", None)
                for i, layer in zip(layer_ids, layers)
            },
        )
        if why:
            _log(rank0, "dp.attn_tp_kmla not applied: %s", "; ".join(why))
        else:
            kmla = kmla_mod.build(device=device, heads=attn.num_local_heads, rows=rows)
            _log(rank0, "dp.attn_tp_kmla: %s", kmla.summary())
    split = None
    if "dp.attn_tp_indexer_split" in want:
        from sglang.srt.runtime_context import get_spec

        from sgl_nvidia_mega.glm5_3.dp import indexer_split

        split = indexer_split.create(
            widths=rows,
            rows_per_req=int(get_spec().speculative_num_draft_tokens or 1),
            all_gather=None if collectives is None else collectives.all_gather,
        )
        if split is not None:
            indexer = next(
                layer.self_attn.indexer
                for layer in layers
                if getattr(layer.self_attn, "indexer", None) is not None
            )
            split.build(
                device=attn.w_kc.device,
                index_heads=indexer.n_heads,
                index_head_dim=indexer.head_dim,
                topk=indexer.index_topk,
            )
            if collectives is not None:
                # the top-k all-gather's output rows, padded past the step's widths
                collectives.build(split.gathered_rows())
            _log(rank0, "dp.attn_tp_indexer_split: %s", split.summary())
    discard = False
    if "dp.attn_tp_topk_discard" in want:
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
        from sglang.srt.runtime_context import get_exec

        from sgl_nvidia_mega.glm5_3.sm103.attention import topk_v2_discard

        why = topk_v2_discard.setup_reasons(
            DSATopKBackend(get_exec().kernel.dsa_topk_backend)
        )
        if why:
            _log(rank0, "dp.attn_tp_topk_discard not applied: %s", "; ".join(why))
        else:
            topk_v2_discard.build()
            discard = True
            _log(
                rank0,
                "dp.attn_tp_topk_discard: the indexer top-k on SGLang's top-k v2 "
                "paged route drops its scores from L2",
            )
    push = None
    if oproj:

        def push(out, layer):
            return collectives.projection_reduce_scatter_push(
                out, layer.self_attn.o_proj.weight, norm=layer.post_attention_layernorm
            )

    steps = (
        KernelSteps(
            uk=uk,
            kmla=kmla,
            qkv=qkv,
            split=split,
            discard=discard,
            layer_ids=layer_ids,
        )
        if uk is not None
        or kmla is not None
        or qkv is not None
        or split is not None
        or discard
        else None
    )
    if steps is None and push is None:
        return None
    return TpAttention(model, steps, oproj=push, split=split)


class _DiscardTopk:
    """An indexer metadata (DSAIndexerMetadata) whose top-k transform runs the top-k v2
    build that drops the scores from L2 after their last read
    (``topk_v2_discard.topk_transform``: the same slots); every other member is the
    metadata's own. The indexer's ``_get_topk_paged`` calls ``topk_transform`` once."""

    def __init__(self, inner) -> None:
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def topk_transform(self, logits, topk):
        from sgl_nvidia_mega.glm5_3.sm103.attention import topk_v2_discard

        return topk_v2_discard.topk_transform(self._inner, logits, topk)


def oproj_push_gemm(model, rows, world_size: int, *, rank0: bool):
    """The o_proj push GEMM (slot ``dp.attn_tp_oproj_push``) as ``dp.attn_tp.PushGemm``,
    compiled for the group row counts ``rows`` where SGLang's BF16 GEMM runs TGV
    (``oproj_push.build``; every target layer's o_proj has one shape), with the tactic
    its build compiled (None declines the push before any launch); None, logged, when
    it serves none of them."""
    from sgl_nvidia_mega.glm5_3.dp.attn_tp import PushGemm
    from sgl_nvidia_mega.glm5_3.sm103.attn_tp import oproj_push

    mm = model.model
    weight = mm.layers[mm.start_layer].self_attn.o_proj.weight
    served = oproj_push.build(weight, rows, world_size)
    n, k = weight.shape
    if not served:
        _log(
            rank0,
            "dp.attn_tp_oproj_push not applied: at none of the group row counts %s "
            "does SGLang's BF16 GEMM run the [%d x %d] o_proj on a TGV tactic the push "
            "runs, with the rows split over %d ranks",
            sorted(set(rows)),
            n,
            k,
            world_size,
        )
        return None
    _log(
        rank0,
        "dp.attn_tp_oproj_push: the [%d x %d] o_proj pushes its rows from its GEMM "
        "at group rows %s (TGV tactics %s); SGLang's o_proj runs at the others",
        n,
        k,
        sorted(served),
        sorted(set(served.values())),
    )
    index = weight.device.index

    def tactic(m: int, n: int, k: int):
        return oproj_push.built_tactic(index, m, n, k, world_size)

    return PushGemm(tactic=tactic, launch=oproj_push.gemm_reduce_scatter_push)


def _log(rank0: bool, msg: str, *args) -> None:
    if rank0:
        logger.info("NVIDIA megakernel: GLM-5.3 " + msg, *args)
