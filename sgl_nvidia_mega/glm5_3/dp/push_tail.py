# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fused MoE tail of FlashInfer's CuTe DSL MoE on the push all-to-all.

On the push transport the CuTe DSL MoE's deterministic finalize (``moe_unpermute``) writes every one of the
``world * rows_per_src`` receive rows to memory, routed here or not (the unrouted share grows with the EP
size), and the push combine then reads them back and sends the routed ones to their sources. Inside
``fused_push_tail``, one kernel (``PushA2ATransport.finalize_combine``) finalizes only the routed rows, straight
into their sources' combine inboxes, and receives this rank's rows: the push combine's output bit for bit,
with one pass over memory and one kernel fewer. The round's combine (``dp.moe.PushRound``) then returns that
output instead of running the push combine.

- Shared add: with a ``SharedFold`` (SGLang's ``MegakernelSlots.moe_shared_output_fold``), the same kernel
  adds the shared experts' output in place, bit for bit what ``shared.add_(routed)`` computes. A shared output
  computed on another stream joins the MoE's stream right after ``moe_sort``: GEMM1 takes the join, and the
  tail keeps its programmatic (PDL) edge from GEMM2.
- Routed dispatch: a push dispatch at a known routing tile (``push_dispatch``) also writes ``moe_sort``'s six
  outputs while it receives; the hook on ``moe_sort`` hands them to the expert body when the call's tile,
  expert ids and expert range match, and runs ``moe_sort`` otherwise. FlashInfer picks the tile per call
  (its autotuned tactic for the call's row count), so a receive-row count's tile is learned from a call
  that ran (``PushTail.learn_route``).

FlashInfer AutoTuner trials (``AutoTuner.get().is_tuning_mode``) keep FlashInfer's own ``moe_sort`` and
finalize: tuning runs the expert body many times after one dispatch, and only one combine may follow it.

What the tail kernel assumes of its neighbours:

- PDL: it reads the routing (row map, scales) before its PDL wait. That holds because it is launched right
  after GEMM2, which triggers its dependents only after its own wait, when the routing that ``moe_sort`` or
  the routed dispatch wrote before GEMM1 is complete.
- Residency: it runs one CTA per SM, and each CTA's receive waits (under the transport's fail-stop
  deadline) for rows that CTAs on the peer ranks send. So every CTA must become resident while the others
  wait, which holds while the kernels that may share the SMs with it (GEMM2 draining under PDL, an unfolded
  shared-expert stream) finish without waiting for it.

A FlashInfer whose CuTe DSL MoE lacks the hook points (``hook_reason``, ``route_hook_reason``) does not take
the tail: the build logs why and the push combine runs as its own kernel.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator, Optional

import torch

if TYPE_CHECKING:
    from sgl_nvidia_mega.glm5_3.dp.transport import PushA2ATransport

# The SGLang names this module relies on (test/unit/test_contract.py pins them): SGLang's CuTe DSL runner
# for the FlashInfer all-to-all makes the one CuteDslMoEWrapper.run call of FusedMoE.run_moe_core, with the
# dispatch output's int32 expert ids as token_selected_experts (the routed hook matches them by address),
# between the round's dispatch and combine; SharedOutputFold's fields are read after the MoE call.
SGLANG_READS = {
    "srt/layers/moe/moe_runner/flashinfer_cutedsl.py": (
        "fused_experts_flashinfer_to_flashinfer_cutedsl_fp4",
        "wrapper",
    ),
    "kernels/plugin_kernels/nvidia/spec.py": ("SharedOutputFold", "done", "joined"),
}

# The FlashInfer internals this module hooks (hook_reason and route_hook_reason name what a FlashInfer
# lacks): flashinfer.fused_moe.cute_dsl.fused_moe._moe_core_impl calls
# flashinfer.fused_moe.cute_dsl.blackwell.moe_finalize.moe_unpermute, which it either imports on every call
# (FlashInfer up to 0.7.7) or reads from its own module, which imports it once (from 0.7.8), and calls its
# module's moe_sort by keyword; fused_push_tail replaces moe_sort and the moe_unpermute attribute that
# _moe_core_impl reads (_finalize_owner) while its block runs.
_CORE = "flashinfer.fused_moe.cute_dsl.fused_moe._moe_core_impl"
_FINALIZE_LOOKUP = "from .blackwell.moe_finalize import moe_unpermute"
_SORT_CALL = "= moe_sort("
# moe_unpermute's parameters, which the replacement finalize takes
_FINALIZE_PARAMS = (
    "permuted_input",
    "output",
    "expanded_idx_to_permuted_idx",
    "topk_scales",
    "num_tokens",
    "top_k",
    "enable_pdl",
    "input_is_expanded",
)
# A trailing moe_unpermute parameter the replacement takes and ignores: from 0.7.8 it only sizes the launch of
# the finalize kernel the tail replaces
_FINALIZE_HINTS = ("expected_active_slots",)
# moe_sort's arguments other than its preallocated output buffers (a call passing those keeps moe_sort)
_SORT_ARGS = frozenset(
    {
        "token_selected_experts",
        "token_final_scales",
        "num_experts",
        "top_k",
        "local_expert_offset",
        "num_local_experts",
        "tile_tokens_dim",
        "enable_pdl",
    }
)

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class SharedFold:
    """SGLang's ``SharedOutputFold`` of one MoE call: a shared-expert output [n, H] bf16 for the tail to add
    the combined routed output to in place, the event it is ready at when it was computed on another stream,
    the dispatcher of its MoE call, whether the call added it (``done``) and whether the current stream
    joined the shared stream (``joined``); while ``done`` is False SGLang adds it (and joins its stream
    unless ``joined``) itself."""

    addend: torch.Tensor
    ready: Optional[torch.cuda.Event] = None
    dispatcher: object = None
    done: bool = False
    joined: bool = False


@dataclass(frozen=True, eq=False)
class PushRoute:
    """moe_sort's six outputs that a routed push dispatch wrote, for routing tile ``tile``."""

    tile: int
    outputs: tuple


@dataclass(frozen=True, eq=False)
class PushTail:
    """A push dispatch's state that its combine needs: the transport, the received expert ids (the dispatch
    output's, which the expert body routes), this rank's int32 expert ids and the rows per source; ``shared``
    when the tail also adds the shared experts' output; ``route`` when the dispatch was routed, and
    ``learn_route`` when moe_sort calls record their routing tile in ``transport.route_tiles``."""

    transport: PushA2ATransport
    ids_recv: torch.Tensor
    topk_ids: torch.Tensor
    rows_per_src: int
    shared: Optional[SharedFold] = None
    route: Optional[PushRoute] = None
    learn_route: bool = False


@dataclass(eq=False)
class TailResult:
    """The combined [n, H] output once the tail ran (None when the call kept FlashInfer's finalize, and the
    caller runs the push combine), and whether the expert body took the routed dispatch's routing."""

    out: Optional[torch.Tensor] = None
    routed: bool = False


def hook_reason() -> Optional[str]:
    """Why this FlashInfer's CuTe DSL MoE cannot take the tail (it does not read its ``moe_unpermute`` from a
    module attribute the tail can replace, or that takes parameters the tail does not), or None."""
    try:
        from flashinfer.autotuner import AutoTuner  # noqa: F401
        from flashinfer.fused_moe.cute_dsl import fused_moe  # noqa: F401
        from flashinfer.fused_moe.cute_dsl.blackwell import moe_finalize
    except ImportError as e:
        return f"the push tail hooks FlashInfer's CuTe DSL MoE, which does not import here: {e}"
    if _finalize_owner() is None:
        return (
            f"{_CORE} neither runs {_FINALIZE_LOOKUP!r} per call nor calls the moe_unpermute its module "
            "imported from moe_finalize in this FlashInfer, so the push tail cannot replace its finalize"
        )
    params = tuple(inspect.signature(moe_finalize.moe_unpermute).parameters)
    if params not in (_FINALIZE_PARAMS, _FINALIZE_PARAMS + _FINALIZE_HINTS):
        return (
            f"this FlashInfer's moe_unpermute takes {params}; the push tail replaces one taking "
            f"{_FINALIZE_PARAMS} (and optionally {_FINALIZE_HINTS})"
        )
    return None


@functools.cache
def _finalize_owner():
    """The module whose ``moe_unpermute`` attribute FlashInfer's CuTe DSL MoE calls: ``moe_finalize`` when
    ``_moe_core_impl`` imports it per call, the MoE module itself when that module imports it once and
    ``_moe_core_impl`` calls its global, or None."""
    from flashinfer.fused_moe.cute_dsl import fused_moe
    from flashinfer.fused_moe.cute_dsl.blackwell import moe_finalize

    source = inspect.getsource(fused_moe._moe_core_impl)
    if "moe_unpermute(" not in source:
        return None
    if _FINALIZE_LOOKUP in source:
        return moe_finalize
    if vars(fused_moe).get("moe_unpermute") is moe_finalize.moe_unpermute:
        return fused_moe
    return None


def route_hook_reason() -> Optional[str]:
    """Why the routed dispatch cannot stand in for this FlashInfer's ``moe_sort`` (its CuTe DSL MoE does not
    call its module's ``moe_sort`` per call), or None."""
    if not _sort_hookable():
        return (
            f"{_CORE} does not call its module's moe_sort in this FlashInfer, so the routed push dispatch "
            "cannot replace it"
        )
    return None


@functools.cache
def _sort_hookable() -> bool:
    """Whether FlashInfer's CuTe DSL MoE calls its module's ``moe_sort`` per call (so a wrapper sees it)."""
    from flashinfer.fused_moe.cute_dsl import fused_moe

    return "moe_sort" in vars(fused_moe) and _SORT_CALL in inspect.getsource(
        fused_moe._moe_core_impl
    )


@functools.cache
def _log_once(level: int, message: str) -> None:
    logger.log(level, message)


def push_dispatch(
    transport: PushA2ATransport,
    x: torch.Tensor,
    x_sf: Optional[torch.Tensor],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    rows_per_src: int,
    *,
    quant_scale: Optional[torch.Tensor] = None,
    early: bool = False,
    route: bool = False,
) -> tuple:
    """The push transport's NVFP4 dispatch of one call: ``x`` [n, H/2] u8 with ``x_sf`` [n, H/16] u8, or
    ``x`` [n, H] bf16 quantized by the dispatch with ``quant_scale`` [1] fp32 (``early`` as in
    ``PushA2ATransport.dispatch_quant``). With ``route``, and a routing tile learned for its receive-row
    count, the dispatch also writes the CuTe DSL MoE's routing. Returns (x, x_sf, ids_recv, weights_recv,
    the ``PushRoute`` or None)."""
    tile = (
        transport.route_tiles.get(transport.world_size * rows_per_src)
        if route
        else None
    )
    if quant_scale is not None:
        args = (x, quant_scale, topk_ids, topk_weights, rows_per_src)
        if tile is None:
            return (*transport.dispatch_quant(*args, early=early), None)
        *out, sort = transport.dispatch_quant_route(*args, early=early, tile_size=tile)
        return (*out, PushRoute(tile=tile, outputs=sort))
    args = (x, x_sf, topk_ids, topk_weights, rows_per_src)
    if tile is None:
        return (*transport.dispatch(*args), None)
    *out, sort = transport.dispatch_route(*args, tile_size=tile)
    return (*out, PushRoute(tile=tile, outputs=sort))


@contextlib.contextmanager
def fused_push_tail(tail: PushTail) -> Iterator[TailResult]:
    """Within the block (one ``FusedMoE.run_moe_core`` of the CuTe DSL runner on ``tail``'s dispatch), the
    CuTe DSL MoE's finalize runs the push finalize + combine instead and leaves the combined output in the
    yielded result; AutoTuner trials keep FlashInfer's finalize."""
    from flashinfer.autotuner import AutoTuner

    owner = _finalize_owner()
    if owner is None:
        raise RuntimeError(f"the push tail cannot hook this FlashInfer: {hook_reason()}")
    result = TailResult()
    stock = owner.moe_unpermute
    transport = tail.transport
    join = tail.shared is not None and tail.shared.ready is not None
    joined = False

    def take_route(kwargs: dict) -> Optional[tuple]:
        """The routed dispatch's outputs when this moe_sort call (FlashInfer's keyword call) is the one they were
        written for: same routing tile, receive ids and expert range, and no preallocated buffers."""
        route = tail.route
        if route is None or result.routed or not kwargs.keys() <= _SORT_ARGS:
            return None
        ids = kwargs.get("token_selected_experts")
        if (
            ids is None
            or kwargs.get("tile_tokens_dim") != route.tile
            or ids.data_ptr() != tail.ids_recv.data_ptr()
            or kwargs.get("local_expert_offset") != transport.local_expert_offset
            or kwargs.get("num_local_experts") != transport.experts_per_rank
        ):
            return None
        result.routed = True
        if transport.rank == 0:
            _log_once(
                logging.INFO,
                "NVIDIA megakernel: GLM-5.3 push tail: the CuTe DSL MoE takes the push dispatch's routing "
                f"(EP {transport.world_size}, tile {route.tile} at {ids.shape[0]} receive rows)",
            )
        return route.outputs

    def sort_hook(*args, **kwargs):
        nonlocal joined
        tuning = AutoTuner.get().is_tuning_mode
        routing = None
        if not tuning:
            ids = kwargs.get("token_selected_experts")
            if tail.learn_route and ids is not None and "tile_tokens_dim" in kwargs:
                transport.route_tiles[ids.shape[0]] = kwargs["tile_tokens_dim"]
            if not args:
                routing = take_route(kwargs)
        if routing is None:
            routing = stock_sort(*args, **kwargs)
        if join and not joined and not tuning:
            torch.cuda.current_stream().wait_event(tail.shared.ready)
            joined = tail.shared.joined = True
        return routing

    def finalize_and_combine(
        permuted_input: torch.Tensor,
        output: torch.Tensor,
        expanded_idx_to_permuted_idx: torch.Tensor,
        topk_scales: torch.Tensor,
        num_tokens: int,
        top_k: int,
        enable_pdl: bool = False,
        input_is_expanded: bool = False,
        expected_active_slots: Optional[int] = None,
    ) -> None:
        if AutoTuner.get().is_tuning_mode:
            # a FlashInfer that passes the launch hint takes it back
            hints = (
                {}
                if expected_active_slots is None
                else {"expected_active_slots": expected_active_slots}
            )
            stock(
                permuted_input=permuted_input,
                output=output,
                expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
                topk_scales=topk_scales,
                num_tokens=num_tokens,
                top_k=top_k,
                enable_pdl=enable_pdl,
                input_is_expanded=input_is_expanded,
                **hints,
            )
            return
        if result.out is not None:
            raise RuntimeError("the CuTe DSL MoE finalized twice in one call")
        if num_tokens != tail.ids_recv.shape[0]:
            raise RuntimeError(
                f"CuTe DSL MoE finalize over {num_tokens} rows, push receive has {tail.ids_recv.shape[0]}"
            )
        fold = tail.shared
        if join and not joined:
            torch.cuda.current_stream().wait_event(fold.ready)
            fold.joined = True
        result.out = transport.finalize_combine(
            expert_rows=permuted_input,
            row_map=expanded_idx_to_permuted_idx,
            scales=topk_scales,
            expanded=input_is_expanded,
            ids_recv=tail.ids_recv,
            topk_ids=tail.topk_ids,
            rows_per_src=tail.rows_per_src,
            addend=None if fold is None else fold.addend,
            # This runs right after GEMM2, which signals its dependents only after its own wait: the routing
            # FlashInfer's moe_sort (or the dispatch) wrote before GEMM1 is complete.
            routing_ready=True,
        )
        if fold is not None:
            fold.done = True
        if transport.rank == 0:
            _log_once(
                logging.INFO,
                "NVIDIA megakernel: GLM-5.3 push tail engaged: the CuTe DSL MoE finalize and the push combine "
                f"run as one kernel (EP {transport.world_size})",
            )
            if fold is not None:
                _log_once(
                    logging.INFO,
                    "NVIDIA megakernel: GLM-5.3 push tail adds the shared experts' output "
                    f"(EP {transport.world_size})",
                )

    routes = tail.route is not None or tail.learn_route
    hook_sort = (join or routes) and _sort_hookable()
    if join and not hook_sort:
        _log_once(
            logging.WARNING,
            "NVIDIA megakernel: GLM-5.3 push tail: this FlashInfer's CuTe DSL MoE does not call its module's "
            "moe_sort; the shared-expert stream joins right before the tail, which then loses its PDL edge "
            "from GEMM2",
        )
    if hook_sort:
        from flashinfer.fused_moe.cute_dsl import fused_moe

        stock_sort = fused_moe.moe_sort
        fused_moe.moe_sort = sort_hook
    owner.moe_unpermute = finalize_and_combine
    try:
        yield result
    finally:
        owner.moe_unpermute = stock
        if hook_sort:
            fused_moe.moe_sort = stock_sort
    if AutoTuner.get().is_tuning_mode:
        return
    if result.out is None:
        _log_once(
            logging.WARNING,
            "NVIDIA megakernel: GLM-5.3 push tail: the CuTe DSL MoE ran without calling moe_unpermute (e.g. "
            "with FlashInfer's fused finalize), so the push combine runs as its own kernel",
        )
    if tail.route is not None and not result.routed:
        _log_once(
            logging.WARNING,
            "NVIDIA megakernel: GLM-5.3 push tail: a routed push dispatch's routing went unused (the expert "
            "body ran another routing tile or expert range) and the MoE ran its own moe_sort",
        )
