# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The MoE slots of a DP-attention step, filled into SGLang's own MoE layer.

- ``dp.push_a2a`` (``MegakernelSlots.moe_a2a_transport``): SGLang's
  ``FlashinferDispatcher`` runs a decode or verify round's dispatch and combine on the
  push all-to-all (``sm103/ep``, ``transport.PushA2ATransport``) when each source's
  rows fit its inbox and the payload is NVFP4; otherwise on FlashInfer's. The receive
  rows, expert ids and weights the expert body reads are FlashInfer's dispatch's,
  except that unrouted slots carry expert id -1, which the CuTe DSL runner treats as
  non-local. The combine sums each row's expert outputs in fp32 in rank order
  (declared numerics change).
- ``dp.push_fused_quant``: the push dispatch quantizes the BF16 rows to NVFP4 itself,
  bit-identical to FlashInfer's ``fp4_quantize`` with linear scales, in place of
  SGLang's quantize before the dispatch (``MoeA2ATransport.quantizes_nvfp4``).
- ``dp.push_fused_tail``: the CuTe DSL MoE's finalize and the push combine run as one
  kernel (``push_tail``: the round's dispatch swaps FlashInfer's finalize for it and its
  combine restores it), the push combine's output bit for bit; with
  ``dp.push_fused_shared_add`` that kernel also adds the shared experts' output (bit for
  bit ``shared.add_(routed)``; ``MegakernelSlots.moe_shared_output_fold``), and with
  ``dp.push_fused_recv`` the dispatch also writes the expert body's routing
  (``moe_sort``'s outputs) at the routing tile learned from an earlier call of the same
  receive-row count.
- ``dp.router_tiny_gemm`` (``MegakernelSlots.router_tiny_gemm_max_rows``): the router
  GEMM runs on the tiny GEMM up to ``ROUTER_TINY_GEMM_MAX_ROWS`` rows, where SGLang
  switches to cuBLAS earlier. The two GEMMs sum the products in different orders: the
  router logits change in the last bits (declared numerics change).
"""

from __future__ import annotations

import functools
import logging
from typing import NamedTuple, Optional

import torch

from sgl_nvidia_mega.glm5_3.dp.push_tail import (
    PushTail,
    SharedFold,
    fused_push_tail,
    push_dispatch,
)

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel", '"tp_rank"'),
    "srt/layers/moe/utils.py": ("FlashinferA2ADispatchType", "NVFP4"),
    # the dispatcher SGLang hands moe_a2a_transport
    "srt/layers/moe/token_dispatcher/flashinfer.py": (
        "dispatch_type",
        "payload_in_workspace",
        '"input_global_scale"',
    ),
    "srt/layers/moe/token_dispatcher/base.py": ("quant_config",),
    # the target's MoE layers (push_reasons)
    "srt/models/deepseek_v2.py": (
        "DeepseekV2MoE",
        "model",
        "layers",
        "start_layer",
        "end_layer",
        "layer_id",
        "mlp",
        "experts",
    ),
    "srt/layers/moe/fused_moe_triton/layer.py": ("dispatcher",),
}

# Rows up to which the tiny GEMM serves the router (GLM-5.3 on GB300: 256 experts x 6144)
ROUTER_TINY_GEMM_MAX_ROWS = 160
# Rows per source the push inbox holds; a round with more runs FlashInfer's all-to-all
PUSH_MAX_ROWS = 128


def router_tiny_gemm_summary() -> str:
    """What ``dp.router_tiny_gemm`` serves, for the build's startup line."""
    return (
        "dp.router_tiny_gemm: the MoE router GEMM on the tiny GEMM up to "
        f"{ROUTER_TINY_GEMM_MAX_ROWS} rows, cuBLAS above"
    )


def _rank0() -> bool:
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().tp_rank == 0


@functools.cache
def _log_once(level: int, message: str) -> None:
    if _rank0():
        logger.log(level, "NVIDIA megakernel: GLM-5.3 " + message)


def dispatch_reasons(dispatcher) -> list[str]:
    """Why the push all-to-all cannot carry ``dispatcher``'s rounds (empty when it
    can): an NVFP4 payload with its input global scale, and the expert output not
    written into FlashInfer's workspace. Static facts of the layer, alike on every
    rank."""
    from sglang.srt.layers.moe.utils import FlashinferA2ADispatchType

    why = []
    if getattr(dispatcher, "dispatch_type", None) != FlashinferA2ADispatchType.NVFP4:
        why.append("the dispatch payload is not NVFP4")
    elif (dispatcher.quant_config or {}).get("input_global_scale") is None:
        why.append("no NVFP4 input global scale")
    if getattr(dispatcher, "payload_in_workspace", False):
        why.append("the MoE runner writes its output into FlashInfer's workspace")
    return why


def push_reasons(model) -> list[str]:
    """Why the target's MoE layers' all-to-all cannot run on the push transport (each
    reason with its layers), or [] when every MoE layer's can."""
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    inner = model.model
    layers: dict[str, list[int]] = {}
    for layer in inner.layers[inner.start_layer : inner.end_layer]:
        if isinstance(layer.mlp, DeepseekV2MoE):
            for why in dispatch_reasons(layer.mlp.experts.dispatcher):
                layers.setdefault(why, []).append(layer.layer_id)
    return [f"MoE layers {ids}: {why}" for why, ids in layers.items()]


def quant_reasons(dispatcher) -> list[str]:
    """Why the push dispatch cannot quantize ``dispatcher``'s BF16 rows itself (empty
    when it can): one fp32 input global scale, as ``fp4_quantize`` takes it."""
    scale = (dispatcher.quant_config or {}).get("input_global_scale")
    if scale is None or scale.dtype != torch.float32 or scale.numel() != 1:
        return ["the NVFP4 input global scale is not one fp32 value"]
    return []


class Received(NamedTuple):
    """A push dispatch's receive rows, as FlashInfer's dispatch returns them."""

    hidden_states: torch.Tensor
    hidden_states_scale: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor


class PushRound:
    """One MoE all-to-all round on the push transport: SGLang's ``MoeA2ATransport``,
    whose dispatch and then combine the dispatcher calls once each, around the expert
    body. ``fused_tail``: the expert body's finalize runs the push combine
    (``push_tail``), adding ``fold``'s shared output when given; ``fused_recv``: the
    dispatch also writes the expert body's routing."""

    def __init__(
        self,
        transport,
        rows_per_src: int,
        *,
        quantizes_nvfp4: bool,
        fused_tail: bool = False,
        fused_recv: bool = False,
        fold: Optional[SharedFold] = None,
    ) -> None:
        self.transport = transport
        self.rows_per_src = rows_per_src
        self.quantizes_nvfp4 = quantizes_nvfp4
        self.fused_tail = fused_tail
        self.fused_recv = fused_recv and fused_tail
        self.fold = fold if fused_tail else None
        # (ids_recv, topk_ids) of the dispatch, for the combine
        self._sent = None
        # the open push_tail.fused_push_tail block and its result, between the
        # dispatch and the combine
        self._tail = None

    @property
    def tail_open(self) -> bool:
        return self._tail is not None

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        hidden_states_scale: Optional[torch.Tensor],
        runtime_max_tokens_per_rank: int,
        input_global_scale: Optional[torch.Tensor] = None,
    ) -> Received:
        """Send this rank's rows: NVFP4 ``hidden_states`` [n, H/2] u8 with
        ``hidden_states_scale`` [n, H/16] linear E4M3 scales, or (with
        ``input_global_scale``) BF16 ``hidden_states`` [n, H] that the dispatch kernel
        quantizes. With the fused tail, FlashInfer's finalize is swapped until the
        combine."""
        rows = self.rows_per_src
        if runtime_max_tokens_per_rank != rows:
            raise RuntimeError(
                f"push all-to-all round of {rows} rows per source dispatched at "
                f"{runtime_max_tokens_per_rank}"
            )
        if self._sent is not None:
            raise RuntimeError("push all-to-all round dispatched twice")
        n = hidden_states.shape[0]
        # every source's own rows fit the receive slots it owns
        assert rows >= n, (rows, n)
        weights = topk_weights.float()
        quant_scale = None
        if input_global_scale is not None and n > 0:
            if hidden_states.dtype != torch.bfloat16:
                raise TypeError(
                    f"the push dispatch quantizes BF16 rows, got {hidden_states.dtype}"
                )
            x, x_sf = hidden_states.contiguous(), None
            quant_scale = input_global_scale.reshape(1)
        elif input_global_scale is not None:
            # no rows to quantize: the packed NVFP4 form of none
            hidden = hidden_states.shape[-1]
            x = hidden_states.new_zeros((0, hidden // 2), dtype=torch.uint8)
            x_sf = hidden_states.new_zeros((0, hidden // 16), dtype=torch.uint8)
        else:
            x = hidden_states
            x_sf = hidden_states_scale.view(torch.uint8).reshape(n, -1)
        x, x_sf, ids_recv, weights_recv, route = push_dispatch(
            self.transport,
            x,
            x_sf,
            topk_ids,
            weights,
            rows,
            quant_scale=quant_scale,
            early=False,
            route=self.fused_recv,
        )
        self._sent = (ids_recv, topk_ids)
        if self.fused_tail:
            block = fused_push_tail(
                PushTail(
                    transport=self.transport,
                    ids_recv=ids_recv,
                    topk_ids=topk_ids,
                    rows_per_src=rows,
                    shared=self.fold,
                    route=route,
                    learn_route=self.fused_recv,
                )
            )
            self._tail = (block, block.__enter__())
        return Received(x, x_sf, weights_recv, ids_recv)

    def close(self) -> None:
        """Restore FlashInfer's finalize if the fused tail's block is open."""
        if self._tail is not None:
            (block, _), self._tail = self._tail, None
            block.__exit__(None, None, None)

    def combine(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's rows: each row's expert outputs (``hidden_states``, the expert
        body's BF16 output on the receive rows) summed in fp32 in rank order; with the
        fused tail, the output its finalize already combined (``hidden_states`` then
        unread)."""
        if self._sent is None:
            raise RuntimeError("push all-to-all combine without its dispatch")
        tail, (ids_recv, topk_ids), self._sent = self._tail, self._sent, None
        self.close()
        if tail is not None and tail[1].out is not None:
            return tail[1].out
        if hidden_states.dtype != torch.bfloat16:
            raise TypeError(
                "the push all-to-all combines BF16 expert output, got "
                f"{hidden_states.dtype}"
            )
        return self.transport.combine(
            hidden_states.contiguous(), ids_recv, topk_ids, self.rows_per_src
        )

    def get_combine_input_buffer(self, dtype: torch.dtype) -> torch.Tensor:
        raise RuntimeError(
            "the push all-to-all has no combine input buffer (PushA2A declines a "
            "runner that writes into FlashInfer's workspace)"
        )


class PushA2A:
    """``MegakernelSlots.moe_a2a_transport`` on the push transport (slot
    ``dp.push_a2a``; ``fused_quant``: ``dp.push_fused_quant``; ``fused_tail``,
    ``shared_add``, ``fused_recv``: ``dp.push_fused_tail``,
    ``dp.push_fused_shared_add``, ``dp.push_fused_recv``). Decides from the round's
    rows per source and the dispatcher's static facts, alike on every EP rank; a
    declined round runs FlashInfer's all-to-all, its reason logged once. With
    ``shared_add``, ``fold`` is ``MegakernelSlots.moe_shared_output_fold``."""

    def __init__(
        self,
        transport,
        *,
        fused_quant: bool,
        fused_tail: bool = False,
        shared_add: bool = False,
        fused_recv: bool = False,
    ) -> None:
        self.transport = transport
        self.fused_quant = fused_quant
        self.fused_tail = fused_tail
        self.shared_add = shared_add and fused_tail
        self.fused_recv = fused_recv and fused_tail
        # the fold of the MoE call about to dispatch (moe_shared_output_fold runs
        # right before it) and the last round, whose combine closes its tail
        self._fold: Optional[SharedFold] = None
        self._round: Optional[PushRound] = None

    def fold(self, moe, shared_output, ready_event) -> Optional[SharedFold]:
        """``MegakernelSlots.moe_shared_output_fold``: the fold of ``moe``'s next call
        into its round's fused tail, or None (SGLang adds) for a shared output the
        tail cannot add (BF16 [n, H] contiguous)."""
        self._fold = None
        if (
            shared_output.dtype != torch.bfloat16
            or shared_output.dim() != 2
            or not shared_output.is_contiguous()
        ):
            return None
        self._fold = SharedFold(
            addend=shared_output, ready=ready_event, dispatcher=moe.experts.dispatcher
        )
        return self._fold

    def __call__(
        self, dispatcher, runtime_max_tokens_per_rank: int
    ) -> Optional[PushRound]:
        # a fold belongs to the MoE call of its own dispatcher, whatever this round decides
        fold, self._fold = self._fold, None
        if fold is not None and fold.dispatcher is not dispatcher:
            fold = None
        last, self._round = self._round, None
        if last is not None and last.tail_open:
            last.close()
            raise RuntimeError(
                "a push all-to-all round's fused tail was left open (its combine never ran)"
            )
        rows = runtime_max_tokens_per_rank
        if not self.transport.takes(rows):
            _log_once(
                logging.INFO,
                f"dp.push_a2a: a round of {rows} rows per source runs FlashInfer's "
                f"all-to-all (the push inbox holds 1-{self.transport.max_tokens})",
            )
            return None
        why = dispatch_reasons(dispatcher)
        if why:
            _log_once(
                logging.INFO,
                "dp.push_a2a: a round runs FlashInfer's all-to-all: " + "; ".join(why),
            )
            return None
        quantizes = False
        if self.fused_quant:
            why = quant_reasons(dispatcher)
            quantizes = not why
            _log_once(
                logging.INFO,
                "dp.push_fused_quant "
                + (
                    f"not applied: {'; '.join(why)}"
                    if why
                    else "engaged: the push dispatch quantizes the MoE input"
                ),
            )
        self._round = PushRound(
            self.transport,
            rows,
            quantizes_nvfp4=quantizes,
            fused_tail=self.fused_tail,
            fused_recv=self.fused_recv,
            fold=fold,
        )
        return self._round
