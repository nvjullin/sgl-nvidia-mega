# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DSA indexer top-k of a target-verify step, split by requests over attention TP
(slot ``dp.attn_tp_indexer_split``, ``MegakernelSlots.indexer_paged_topk``).

Under DP attention with attention TP > 1, the indexer weights and the index-K cache are
replicated, so every rank of a DP group would score all of the group's rows. With the
split, each rank scores a context-balanced subset of whole requests: it runs SGLang's
paged top-k (``Indexer.paged_topk``) on its share of the rows, with the indexer metadata
narrowed to those requests (``DSAIndexerMetadata.select_requests``), then the ranks
all-gather the selected [rows, top-k] over attention TP and each takes them back in row
order. The top-k holds physical KV slots, the same on every rank of the group (its ranks
share one scheduler), so each rank ends with the unsplit result.

Plan. ``device_plan`` deals the requests, sorted by context (heaviest first, ties in
batch order), to the ranks in serpentine order, with tensor ops on the device sequence
lengths only (no host read). The plan and the narrowed metadata are made at the step's
first indexer layer (in a captured step, inside the graph) and reused by its later
layers, whose metadata shares the step's ``attn_metadata``.

Where it serves, from facts every rank of the attention-TP group shares:

- at build (``create``): attention TP > 1 without decode context parallelism, SGLang's
  fused top-k v2, and widths of at least ``MIN_ROWS`` rows made of whole requests;
- each call (``step_reasons``): the metadata holds the step's rows as whole requests and
  the top-k takes SGLang's v2 PAGED route (the narrowed metadata has no page_table_1,
  which the other routes read).

A call the split does not serve returns None before any launch (the reason is logged
once on TP rank 0), and SGLang's unsplit top-k runs.

Numerics: each row gets the unsplit top-k's slots: the row's logits and top-k come from
the same kernels on the same row data, and the gather carries the int32 slots reversibly
(XOR with 2^30 keeps every word non-zero for a push all-gather, sent as BF16 pairs). As
in the unsplit top-k, the order of a row's slots is not fixed (the top-k v2 kernel
varies it run to run, and picks its register, cluster or persistent-cluster variant from
the batch size, which the split changes), nor which of the scores tied at the k-th value
fill the last slots.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/layers/attention/dsa/dsa_indexer_metadata.py": (
        "select_requests",
        "attn_metadata",
        "topk_backend",
        "topk_transform_method",
        "force_unfused_topk",
        "dcp_size",
        "paged_mqa_ctx_lens_2d",
        "indexer_page_table",
    ),
    "srt/layers/attention/dsa_backend.py": (
        "cache_seqlens_int32",
        "dsa_seqlens_expanded",
        "real_page_table",
        "topk_v2_plan",
    ),
    "srt/layers/attention/dsa/dsa_indexer.py": ("paged_topk", "index_topk"),
    "srt/layers/attention/dsa/dsa_topk_backend.py": (
        "DSATopKBackend",
        "should_use_topk_v2",
        "TopkTransformMethod",
        "PAGED",
    ),
    "srt/layers/attention/dsa/utils.py": (
        "resolve_paged_mqa_logits_metadata_fn",
        "resolve_num_sms",
    ),
    "kernels/ops/attention/dsv4/topk.py": ("plan_topk_v2", "plan_topk_v2(out)"),
    "srt/environ.py": ("envs", "SGLANG_DSA_FUSE_TOPK"),
    "srt/layers/dp_attention.py": ("attn_tp_all_gather_into_tensor",),
    "srt/model_executor/forward_batch_info.py": ("forward_mode",),
    "srt/model_executor/forward_mode.py": ("is_target_verify",),
    "srt/runtime_context.py": (
        "get_parallel",
        "get_exec",
        "tp_rank",
        '"attn_tp_size"',
        '"attn_tp_rank"',
        '"attn_dcp_size"',
    ),
    "srt/arg_groups/fields/*.py": ("dsa_topk_backend",),
}

logger = logging.getLogger(__name__)

SLOT = "dp.attn_tp_indexer_split"
# Rows per DP group from which the split serves, tuned on the attention-TP 4 GLM-5.3
# decode servers on GB300 (TP32 / attention DP 8 and TP16 / attention DP 4).
MIN_ROWS = 28
# XOR-ed into every gathered int32 slot: slots are below 2^30 or -1, so no 32-bit word
# of the encoded top-k is zero (a push all-gather treats a zero word as not arrived).
_GATHER_MASK = 1 << 30
# The paged-MQA schedule's block size, as SGLang's DSA backend passes it (the index-K
# page size).
_SCHEDULE_BLOCK = 64

# gather(output, input) -> output, or None to hand the call to SGLang's attention-TP
# all-gather
_Gather = Callable[[torch.Tensor, torch.Tensor], Optional[torch.Tensor]]


def rows_per_rank(num_rows: int, rows_per_req: int, world: int) -> int:
    """Local row slots: each rank scores at most ceil(requests / world) requests. A pure
    function of the (graph-padded) row count, so a graph captured at a size fits every
    batch replayed in it."""
    reqs = -(-num_rows // rows_per_req)
    return -(-reqs // world) * rows_per_req


def device_plan(
    ctx_lens: torch.Tensor, *, rows_per_req: int, world: int, rank: int, cap_reqs: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(local_reqs [cap_reqs] int64: source request of each local request slot, -1 = pad;
    src_rows [num_reqs * rows_per_req] int64: each row's index in the gathered
    [world * cap_reqs * rows_per_req] result). Requests sorted by context (heaviest first,
    ties in batch order) are dealt to ranks in serpentine order (0..W-1, W-1..0, ...), so
    each rank holds at most cap_reqs = ceil(num_reqs / world) of them. Tensor ops on
    ``ctx_lens``' device only, deterministic, so every rank builds the same plan."""
    n = ctx_lens.shape[0]
    device = ctx_lens.device
    weight = ctx_lens.to(torch.int64).clamp(min=1)
    order = torch.sort(weight, descending=True, stable=True).indices
    pos = torch.empty_like(order)
    pos[order] = torch.arange(n, device=device)
    rounds, lane = pos // world, pos % world
    owner = torch.where(rounds % 2 == 0, lane, world - 1 - lane)
    req_src = owner * (cap_reqs * rows_per_req) + rounds * rows_per_req
    src_rows = (
        req_src[:, None] + torch.arange(rows_per_req, device=device)[None, :]
    ).reshape(-1)
    slots = torch.arange(cap_reqs, device=device)
    picked = slots * world + torch.where(slots % 2 == 0, rank, world - 1 - rank)
    local_reqs = torch.where(picked < n, order[picked.clamp(max=n - 1)], -1)
    return local_reqs, src_rows


def width_reason(rows: int, *, rows_per_req: int, min_rows: int) -> Optional[str]:
    """Why the split does not serve a width (None if it does)."""
    if rows < min_rows:
        return f"{rows} rows, below {min_rows}"
    if rows % rows_per_req:
        return f"{rows} rows are not whole requests of {rows_per_req} rows"
    return None


def build_reasons(
    *, attn_tp_size: int, attn_dcp_size: int, topk_v2: bool, fused_topk: bool
) -> List[str]:
    """Why the split cannot serve the server at all (empty if it can)."""
    why = []
    if attn_tp_size <= 1:
        why.append("attention TP 1")
    if attn_dcp_size > 1:
        why.append("decode context parallelism")
    if not (topk_v2 and fused_topk):
        why.append(
            "the DSA top-k is not SGLang's fused top-k v2 (the sgl-kernel backend "
            "with SGLANG_OPT_USE_TOPK_V2 and SGLANG_DSA_FUSE_TOPK)"
        )
    return why


def step_reasons(rows: int, rows_per_req: int, metadata, topk: int) -> List[str]:
    """Why a call cannot take the split (empty if it can), from host facts: the indexer
    metadata's shapes and the top-k route SGLang's ``DSATopKBackend.topk_transform``
    takes for it (``metadata``: the layer's DSAIndexerMetadata)."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    attn = metadata.attn_metadata
    why = []
    num_rows = int(attn.dsa_seqlens_expanded.shape[0])
    num_reqs = int(attn.cache_seqlens_int32.shape[0])
    if num_rows != rows or num_reqs * rows_per_req != rows:
        why.append(
            f"the metadata holds {num_reqs} requests and {num_rows} rows, not {rows} rows of {rows_per_req} per request"
        )
        return why
    if not (
        envs.SGLANG_DSA_FUSE_TOPK.get()
        and not metadata.force_unfused_topk
        and metadata.topk_backend.should_use_topk_v2()
        and metadata.topk_transform_method == TopkTransformMethod.PAGED
        and 0 < topk <= 2048
    ):
        why.append(
            "the indexer top-k does not take SGLang's top-k v2 PAGED route (the narrowed "
            "metadata has no page_table_1, which the other routes read)"
        )
    if attn.topk_v2_plan is None:
        why.append("the metadata has no top-k v2 plan")
    if int(attn.real_page_table.shape[0]) != rows:
        why.append(
            f"the page table has {int(attn.real_page_table.shape[0])} rows, not one per query row"
        )
    if metadata.dcp_size != 1:
        why.append("decode context parallelism")
    page_table = metadata.indexer_page_table
    if page_table is not None and int(page_table.shape[0]) not in (rows, num_reqs):
        why.append(f"an indexer page table of {int(page_table.shape[0])} rows")
    ctx = metadata.paged_mqa_ctx_lens_2d
    if ctx is not None and tuple(ctx.shape) not in (
        (num_reqs, rows_per_req),
        (rows, 1),
    ):
        why.append(
            f"paged-MQA context lengths of shape {tuple(ctx.shape)}, neither per "
            f"request ({num_reqs}, {rows_per_req}) nor per row ({rows}, 1)"
        )
    return why


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


@dataclass(eq=False)
class _Plan:
    """One step's split: the step's attn_metadata it was made for, this rank's rows of
    the step ([rmax] int64, pads read row 0), each row's index in the gathered rows
    ([num_rows] int64) and the narrowed metadata."""

    attn: Any
    row_idx: torch.Tensor
    src_rows: torch.Tensor
    local: Any
    rmax: int


class IndexerTpSplit:
    """The split of one rank of an attention-TP group (``MegakernelSlots.
    indexer_paged_topk``), for the target's verify steps of ``widths`` rows
    (``rows_per_req`` rows per request); ``first_layer``: the layer id of the step's
    first indexer layer, where each step's plan is made. ``gather`` is the attention-TP
    push all-gather (None: SGLang's)."""

    def __init__(
        self,
        *,
        world: int,
        rank: int,
        rows_per_req: int,
        widths: Iterable[int],
        first_layer: int,
        gather: Optional[_Gather] = None,
        min_rows: int = MIN_ROWS,
        log: bool = False,
    ) -> None:
        if world < 2:
            raise ValueError(f"indexer TP split needs attention TP > 1, got {world}")
        if not 0 <= rank < world:
            raise ValueError(f"attention-TP rank {rank} outside 0..{world - 1}")
        if rows_per_req < 1:
            raise ValueError(f"rows per request must be >= 1, got {rows_per_req}")
        self.world = world
        self.rank = rank
        self.rows_per_req = rows_per_req
        self.min_rows = min_rows
        self.first_layer = first_layer
        self.widths = tuple(sorted({int(w) for w in widths}))
        # width -> why the split does not serve it
        self.reasons = {
            w: why
            for w in self.widths
            if (why := width_reason(w, rows_per_req=rows_per_req, min_rows=min_rows))
        }
        self.gather = gather
        self._log = log
        self._logged: set = set()
        self._num_sms: Optional[int] = None
        self._plan: Optional[_Plan] = None

    def serves(self, rows: int) -> bool:
        """Whether the split serves steps of ``rows`` rows (per-call facts aside)."""
        return rows in self.widths and rows not in self.reasons

    def gathered_rows(self) -> frozenset:
        """The row counts of the top-k all-gather's output at the served widths: every
        rank's local row slots (``world * rows_per_rank``), which pad a width whose
        requests the ranks do not share evenly (6-row requests: width 42 gathers 48)."""
        return frozenset(
            self.world * rows_per_rank(w, self.rows_per_req, self.world)
            for w in self.widths
            if self.serves(w)
        )

    def summary(self) -> str:
        served = [w for w in self.widths if self.serves(w)]
        return (
            f"indexer top-k split over attention TP {self.world} at widths {served}"
            + (f" (unsplit at {sorted(self.reasons)})" if self.reasons else "")
        )

    def build(
        self, *, device, num_sms: Optional[int] = None, warm: bool = True
    ) -> None:
        """Take the SM count the paged-MQA schedule is planned for and launch the plan's
        SGLang and DeepGEMM kernels once at each served width (on zeros, no
        communication), so that no step compiles."""
        if _capturing():
            raise RuntimeError("indexer TP split: build inside CUDA-graph capture")
        if num_sms is None:
            from sglang.srt.layers.attention.dsa.utils import resolve_num_sms

            num_sms = resolve_num_sms()
        self._num_sms = int(num_sms)
        if warm:
            self._warm(torch.device(device))
        if self._log:
            logger.info("NVIDIA megakernel: GLM-5.3 %s", self.summary())

    def _warm(self, device) -> None:
        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2
        from sglang.srt.layers.attention.dsa.utils import (
            resolve_paged_mqa_logits_metadata_fn,
        )

        schedule = resolve_paged_mqa_logits_metadata_fn()
        i32 = dict(dtype=torch.int32, device=device)
        for rows in self.widths:
            if not self.serves(rows):
                continue
            rmax = rows_per_rank(rows, self.rows_per_req, self.world)
            cap = rmax // self.rows_per_req
            schedule(
                torch.zeros((cap, self.rows_per_req), **i32),
                _SCHEDULE_BLOCK,
                self._num_sms,
            )
            schedule(torch.zeros((rmax, 1), **i32), _SCHEDULE_BLOCK, self._num_sms)
            plan_topk_v2(torch.zeros((rmax,), **i32))
        torch.cuda.synchronize(device)

    def _once(self, message: str) -> None:
        if self._log and message not in self._logged:
            self._logged.add(message)
            logger.info("NVIDIA megakernel: GLM-5.3 indexer TP split: %s", message)

    def _make_plan(self, rows: int, metadata) -> _Plan:
        """This step's plan, from the device sequence lengths."""
        attn = metadata.attn_metadata
        per_req = self.rows_per_req
        rmax = rows_per_rank(rows, per_req, self.world)
        cap = rmax // per_req
        local_reqs, src_rows = device_plan(
            attn.cache_seqlens_int32,
            rows_per_req=per_req,
            world=self.world,
            rank=self.rank,
            cap_reqs=cap,
        )
        device = attn.cache_seqlens_int32.device
        req_idx = local_reqs.clamp(min=0)
        req_pad = local_reqs < 0
        row_idx = (
            req_idx[:, None] * per_req + torch.arange(per_req, device=device)
        ).reshape(-1)
        row_pad = req_pad.repeat_interleave(per_req)
        local = metadata.select_requests(
            req_idx, req_pad, row_idx, row_pad, per_req, self._num_sms
        )
        self._once(
            f"{rows} rows -> {rmax} local rows per rank (attention TP {self.world})"
        )
        return _Plan(
            attn=attn, row_idx=row_idx, src_rows=src_rows, local=local, rmax=rmax
        )

    def _all_gather(self, output: torch.Tensor, input: torch.Tensor) -> None:
        """``output`` = every attention-TP rank's ``input``, in rank order."""
        if self.gather is not None and self.gather(output, input) is not None:
            return
        from sglang.srt.layers.dp_attention import attn_tp_all_gather_into_tensor

        attn_tp_all_gather_into_tensor(output, input)

    # MegakernelSlots.indexer_paged_topk
    def __call__(
        self, *, indexer, forward_batch, layer_id, q_fp8, weights, metadata
    ) -> Optional[torch.Tensor]:
        """The paged top-k of all ``q_fp8.shape[0]`` rows (rows past the metadata's:
        -1): computed on this rank's share of the requests, then all-gathered over
        attention TP; None (SGLang's unsplit top-k) for a call the split does not serve."""
        if self._num_sms is None:
            raise RuntimeError("indexer TP split: a step before build")
        if not forward_batch.forward_mode.is_target_verify():
            return None
        rows = int(metadata.attn_metadata.dsa_seqlens_expanded.shape[0])
        if not self.serves(rows):
            self._once(
                f"unsplit top-k at {rows} rows: {self.reasons.get(rows, 'not a built width')}"
            )
            return None
        why = step_reasons(rows, self.rows_per_req, metadata, indexer.index_topk)
        if why:
            self._once(f"unsplit top-k at {rows} rows: " + "; ".join(why))
            return None
        plan = self._plan
        if (
            layer_id == self.first_layer
            or plan is None
            or plan.attn is not metadata.attn_metadata
        ):
            plan = self._plan = self._make_plan(rows, metadata)
        q_local = q_fp8.index_select(0, plan.row_idx)
        weights_local = weights.index_select(0, plan.row_idx)
        local = indexer.paged_topk(
            forward_batch, layer_id, q_local, weights_local, plan.local
        )
        encoded = (local ^ _GATHER_MASK).contiguous().view(torch.bfloat16)
        gathered = encoded.new_empty((self.world * encoded.shape[0], encoded.shape[1]))
        self._all_gather(gathered, encoded)
        out = gathered.view(torch.int32).index_select(0, plan.src_rows) ^ _GATHER_MASK
        if out.shape[0] < q_fp8.shape[0]:
            pad = out.new_full((q_fp8.shape[0] - out.shape[0], out.shape[1]), -1)
            out = torch.cat([out, pad], dim=0)
        return out


def create(
    *,
    widths: Iterable[int],
    rows_per_req: int,
    first_layer: int,
    gather: Optional[_Gather] = None,
    topk_backend=None,
) -> Optional[IndexerTpSplit]:
    """The split of the target's verify steps on this rank (not built), or None when
    the server cannot take it (logged on TP rank 0). ``topk_backend``: the target's
    DSATopKBackend (default: from ``--dsa-topk-backend``)."""
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    log = parallel.tp_rank == 0
    if topk_backend is None:
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
        from sglang.srt.runtime_context import get_exec

        topk_backend = DSATopKBackend(get_exec().kernel.dsa_topk_backend)
    why = build_reasons(
        attn_tp_size=parallel.attn_tp_size,
        attn_dcp_size=parallel.attn_dcp_size,
        topk_v2=topk_backend.should_use_topk_v2(),
        fused_topk=envs.SGLANG_DSA_FUSE_TOPK.get(),
    )
    if why:
        if log:
            logger.info(
                "NVIDIA megakernel: GLM-5.3 %s not applied: %s", SLOT, "; ".join(why)
            )
        return None
    return IndexerTpSplit(
        world=parallel.attn_tp_size,
        rank=parallel.attn_tp_rank,
        rows_per_req=rows_per_req,
        widths=widths,
        first_layer=first_layer,
        gather=gather,
        log=log,
    )


def first_indexer_layer(model) -> Optional[int]:
    """The layer id of the target's first layer that runs the indexer, or None."""
    mm = model.model
    for i in range(mm.start_layer, mm.end_layer):
        attn = mm.layers[i].self_attn
        if not attn.skip_topk:
            return attn.layer_id
    return None
