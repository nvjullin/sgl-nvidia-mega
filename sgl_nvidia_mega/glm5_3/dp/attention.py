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
the output projection of ``_finish_absorb_output``: ``o_proj`` on SGLang's BF16 GEMM.
With every step stock it is SGLang's attention bit for bit.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

from sgl_nvidia_mega.glm5_3.attention.step import AttentionStep, StepContext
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
        "model",
        "layers",
        "start_layer",
        "end_layer",
    ),
    "srt/layers/radix_attention.py": ("layer_id",),
    "srt/layers/rotary_embedding/base.py": ("cos_sin_cache", "is_neox_style"),
    "srt/model_executor/forward_batch_info.py": (
        "forward_mode",
        "positions",
        "input_ids",
    ),
    "srt/runtime_context.py": ("get_parallel", "tp_rank"),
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
    overrides run the attention slots' kernels)."""

    def __init__(self, model, steps: Optional[AttentionStep] = None) -> None:
        self.model = model
        self.steps = steps if steps is not None else AttentionStep()
        # rows -> why SGLang's verify attention leaves the branches AttentionStep copies
        # (decided at a width's first capture; such a width runs SGLang's module)
        self._reasons: dict = {}

    @property
    def is_stock(self) -> bool:
        return type(self.steps) is AttentionStep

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

    def forward(self, layer, x, prev_topk_indices, step: LayerContext):
        """The attention output (R rows of partial sums over the attention-TP group)
        and the top-k indices this layer hands to the next skip-top-k layer (None when
        it hands none)."""
        attn = layer.self_attn
        if x.shape[0] == 0:
            # forward_prepare: an empty batch returns its input
            return x, None
        if not self._copied(int(step.forward_batch.input_ids.shape[0]), step):
            from sgl_nvidia_mega.glm5_3.dp.executor import DpAttention

            return DpAttention().forward(layer, x, prev_topk_indices, step)
        sc = StepContext(
            forward_batch=step.forward_batch,
            positions=step.positions,
            zero_allocator=step.zero_allocator,
            view=step.view,
        )
        out, topk_indices = self.steps.forward(layer, x, prev_topk_indices, sc)
        with attn.maybe_use_decode_attn_tp(step.forward_batch):
            # _finish_absorb_output (no attention output gate on this model)
            output, _ = attn.o_proj(out)
        return output, topk_indices


class KernelSteps(AttentionStep):
    """``AttentionStep`` with the attention slots' kernels in place of its steps where
    they serve a width (decided once per row count, at its first capture, from facts
    every rank of the group shares):

    - ``uk``: uk_qpack (``dp.uk_qpack.UkQpack``; slot ``dp.attn_tp_uk_qpack``) in
      place of ``q_absorb`` + ``rope_cache``: the W_UK absorb, RoPE, FP8 query and the
      KV-cache write in one kernel (its tcgen05 kernel bit for bit the steps it
      replaces, its Triton kernel with changed arithmetic: ``dp.uk_qpack``).
    """

    def __init__(self, *, uk=None, layer_ids: Sequence[int] = ()) -> None:
        self.uk = uk
        self.layer_ids = tuple(layer_ids)
        self._uk_rows: dict = {}

    def _uk_serves(self, step: StepContext, rows: int) -> bool:
        if self.uk is None:
            return False
        got = self._uk_rows.get(rows)
        if got is None:
            got = self._uk_rows[rows] = rows in self.uk.rows and self.uk.served(
                step.view, self.layer_ids, step.forward_batch.forward_mode
            )
        return got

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


def build_attention(model, slots, widths, *, rank0: bool):
    """The ``attention`` group of a target verify step served by ``hops.TpHops``:
    ``TpAttention`` on ``KernelSteps`` with the kernels of the requested slots that the
    setup takes (each built before the KV cache is sized; one that cannot serve is
    logged, not applied), or None (SGLang's attention module) with none of them."""
    if "dp.attn_tp_uk_qpack" not in slots:
        return None
    from sgl_nvidia_mega.glm5_3 import runtime
    from sgl_nvidia_mega.glm5_3.dp import KV_WRITE, binding_lacks, uk_qpack

    mm = model.model
    layers = [mm.layers[i] for i in range(mm.start_layer, mm.end_layer)]
    attn = layers[0].self_attn
    layer_ids = [layer.self_attn.attn_mqa.layer_id for layer in layers]
    # the attention runs on a DP group's rows (the step's width)
    rows = sorted(set(widths))
    uk = None
    if "dp.attn_tp_uk_qpack" in slots:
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
    if uk is None:
        return None
    return TpAttention(model, KernelSteps(uk=uk, layer_ids=layer_ids))


def _log(rank0: bool, msg: str, *args) -> None:
    if rank0:
        logger.info("NVIDIA megakernel: GLM-5.3 " + msg, *args)
