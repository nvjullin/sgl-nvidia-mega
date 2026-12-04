# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Push transport of the expert-parallel MoE all-to-all for small batches: NVFP4 dispatch of decode, target
verify, and any captured shape with at most ``max_tokens`` rows per rank.

One dispatch kernel and one combine kernel per MoE layer, each pushing rows into fixed slots of a symmetric
inbox on the EP group, with no barrier or fence (protocol: ``sm103/ep/push_a2a.cuh``). The dispatch output has
FlashInfer's one-sided all-to-all receive layout (``world * rows_per_src`` rows, expert ids -1 for rows not
routed here), so the MoE runner is unchanged.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/distributed/device_communicators/symm_workspace.py": (
        "SymmetricBuffer",
        "slabs",
    ),
    "srt/distributed/parallel_state.py": (
        "GroupCoordinator",
        "world_size",
        "rank_in_group",
        "cpu_group",
        "device",
    ),
}

logger = logging.getLogger(__name__)

_TOP_K = 8
_MAX_WORLD = 32


class PushA2ATransport:
    """Push inboxes and round word on one EP group, shared by every MoE layer of one path (target decode or
    draft): the round alternates the inbox halves, so each dispatch must be followed by its own combine before
    the next dispatch on this transport (no interleaved micro-batches). Paths that may be live at the same time
    need separate transports. Constructing one is a collective on ``coordinator``'s CPU group."""

    def __init__(
        self,
        coordinator: GroupCoordinator,
        *,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        max_tokens: int,
    ) -> None:
        from sglang.srt.distributed.device_communicators.symm_workspace import (
            SymmetricBuffer,
        )

        from sgl_nvidia_mega.glm5_3.sm103.ep import push_a2a

        world = coordinator.world_size
        if not (2 <= world <= _MAX_WORLD):
            raise ValueError(f"push all-to-all supports EP 2-{_MAX_WORLD}, got {world}")
        if top_k != _TOP_K or hidden_size % 256 or num_experts % world:
            raise ValueError(
                "push all-to-all needs top-k 8, hidden a multiple of 256 and experts divisible by EP; got "
                f"top_k={top_k} hidden={hidden_size} experts={num_experts} ep={world}"
            )
        if max_tokens < 1:
            raise ValueError(
                f"push all-to-all max_tokens must be >= 1, got {max_tokens}"
            )
        self._ops = push_a2a
        self.world_size = world
        self.rank = coordinator.rank_in_group
        self.hidden_size = hidden_size
        self.max_tokens = max_tokens
        self._experts_per_rank = num_experts // world
        dispatch_bytes = push_a2a.dispatch_inbox_bytes(world, max_tokens, hidden_size)
        combine_bytes = push_a2a.combine_inbox_bytes(world, max_tokens, hidden_size)
        self._buffer = SymmetricBuffer(
            coordinator.cpu_group, coordinator.device, dispatch_bytes + combine_bytes
        )
        bases = [slab.data_ptr() for slab in self._buffer.slabs]
        # Host-side launch arguments: explicit CPU, since layers are built under a CUDA default device.
        self._dispatch_peers = torch.tensor(bases, dtype=torch.int64, device="cpu")
        self._combine_peers = torch.tensor(
            [b + dispatch_bytes for b in bases], dtype=torch.int64, device="cpu"
        )
        self._counter = torch.zeros((1,), dtype=torch.int64, device=coordinator.device)
        self._own_dispatch_inbox = bases[self.rank]
        # Set by a routed dispatch, whose receive keeps the inbox headers; its combine zeroes them.
        self._headers_kept = False
        # The CuTe DSL MoE's routing tile per receive-row count, as its tactic last ran it (routed dispatch).
        self.route_tiles: Dict[int, int] = {}
        self._engaged = False
        if self.rank == 0:
            logger.info(
                "NVIDIA megakernel: GLM-5.3 push all-to-all (EP %d, %d rows per rank, %.1f MiB symmetric "
                "inbox per rank, NVFP4 rows)",
                world,
                max_tokens,
                (dispatch_bytes + combine_bytes) / 2**20,
            )

    def build(self) -> None:
        """Compile every launcher this transport calls (one JIT module for its EP size and hidden size), so
        that no step compiles; no kernel runs and no rank communicates."""
        self._ops.load(self.world_size, self.hidden_size)

    @property
    def experts_per_rank(self) -> int:
        return self._experts_per_rank

    @property
    def local_expert_offset(self) -> int:
        return self.rank * self._experts_per_rank

    def takes(self, rows_per_src: int) -> bool:
        """Whether a call with ``rows_per_src`` rows per source fits the inbox (rank-invariant)."""
        return 1 <= rows_per_src <= self.max_tokens

    def _kwargs(self, rows_per_src: int) -> dict:
        return dict(
            counter=self._counter,
            world_size=self.world_size,
            rank=self.rank,
            rows_per_src=rows_per_src,
            m_cap=self.max_tokens,
            experts_per_rank=self._experts_per_rank,
        )

    def _log_engaged(self, rows_per_src: int) -> None:
        if self._engaged:
            return
        self._engaged = True
        if self.rank == 0:
            logger.info(
                "NVIDIA megakernel: GLM-5.3 push all-to-all engaged (%d rows per source, nvfp4 payload)",
                rows_per_src,
            )

    def dispatch(
        self,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        rows_per_src: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """NVFP4 rows with their scales."""
        if x_sf is None:
            raise RuntimeError(
                "push all-to-all inbox holds NVFP4 records only; dispatch needs x_sf"
            )
        self._log_engaged(rows_per_src)
        return self._ops.moe_a2a_push_dispatch(
            x,
            x_sf,
            topk_ids,
            topk_weights,
            peers=self._dispatch_peers,
            **self._kwargs(rows_per_src),
        )

    def dispatch_quant(
        self,
        x: torch.Tensor,
        global_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        rows_per_src: int,
        *,
        early: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``dispatch`` of ``fp4_quantize(x, global_scale)`` (linear scales), quantized by the dispatch kernel;
        ``x`` [n, H] bf16, ``global_scale`` [1] fp32. ``early``: see ``moe_a2a_push_dispatch_quant``."""
        self._log_engaged(rows_per_src)
        return self._ops.moe_a2a_push_dispatch_quant(
            x,
            global_scale,
            topk_ids,
            topk_weights,
            peers=self._dispatch_peers,
            early=early,
            **self._kwargs(rows_per_src),
        )

    def dispatch_route(
        self,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        rows_per_src: int,
        *,
        tile_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple]:
        """NVFP4 ``dispatch`` that also returns the CuTe DSL ``moe_sort`` outputs for the receive rows at
        ``tile_size`` (see ``moe_a2a_push_dispatch_route``)."""
        out = self._ops.moe_a2a_push_dispatch_route(
            x,
            x_sf,
            topk_ids,
            topk_weights,
            tile_size=tile_size,
            peers=self._dispatch_peers,
            **self._kwargs(rows_per_src),
        )
        self._headers_kept = True
        return out

    def dispatch_quant_route(
        self,
        x: torch.Tensor,
        global_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        rows_per_src: int,
        *,
        early: bool,
        tile_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple]:
        """``dispatch_quant`` that also returns the routing of ``dispatch_route``."""
        out = self._ops.moe_a2a_push_dispatch_quant_route(
            x,
            global_scale,
            topk_ids,
            topk_weights,
            tile_size=tile_size,
            peers=self._dispatch_peers,
            early=early,
            **self._kwargs(rows_per_src),
        )
        self._headers_kept = True
        return out

    def _take_rearm(self) -> int:
        """The dispatch inbox address whose kept headers this combine zeroes, or 0."""
        kept, self._headers_kept = self._headers_kept, False
        return self._own_dispatch_inbox if kept else 0

    def combine(
        self,
        moe_out: torch.Tensor,
        ids_recv: torch.Tensor,
        topk_ids: torch.Tensor,
        rows_per_src: int,
    ) -> torch.Tensor:
        return self._ops.moe_a2a_push_combine(
            moe_out,
            ids_recv,
            topk_ids,
            peers=self._combine_peers,
            rearm_inbox=self._take_rearm(),
            **self._kwargs(rows_per_src),
        )

    def finalize_combine(
        self,
        *,
        expert_rows: torch.Tensor,
        row_map: torch.Tensor,
        scales: torch.Tensor,
        expanded: bool,
        ids_recv: torch.Tensor,
        topk_ids: torch.Tensor,
        rows_per_src: int,
        addend: Optional[torch.Tensor] = None,
        routing_ready: bool = False,
    ) -> torch.Tensor:
        """``combine`` of the rows a CuTe DSL ``moe_unpermute`` would write (see
        ``moe_a2a_push_finalize_combine``), finalizing only the rows routed here; with ``addend``, returns
        ``addend.add_(combine)``."""
        return self._ops.moe_a2a_push_finalize_combine(
            expert_rows,
            row_map,
            scales,
            ids_recv,
            topk_ids,
            expanded=expanded,
            peers=self._combine_peers,
            addend=addend,
            routing_ready=routing_ready,
            rearm_inbox=self._take_rearm(),
            **self._kwargs(rows_per_src),
        )
