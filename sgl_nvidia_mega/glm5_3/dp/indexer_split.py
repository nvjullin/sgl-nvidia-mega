# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from Xin Li's GLM-5.3 decode indexer split kernel.
"""The DSA indexer top-k of a target-verify step, split by requests over attention TP.

Under DP attention with attention TP > 1, the indexer weights and the index-K cache are
replicated, so every rank of a DP group would score all of the group's rows. With the
split, each rank scores a context-balanced subset of whole requests: it runs the stock
paged logits and top-k (``Indexer._get_topk_paged``, or the caller's copy of it) on a
sub-batch view of the indexer metadata, then the ranks all-gather the selected
[rows, top-k] over attention TP and each takes them back in row order. The top-k holds
physical KV slots, the same on every rank of the group (its ranks share one scheduler),
so each rank ends with the unsplit result.

Plan. ``device_plan`` deals the requests, sorted by context (heaviest first, ties in
batch order), to the ranks in serpentine order, with tensor ops on the device sequence
lengths only (no host read). ``IndexerTpSplit.plan`` runs it at the start of the step,
from the step's DSA metadata (``ForwardView.metadata``), on a side stream forked from
the current one: inside a captured step its ops replay with the graph, overlapped with
the work before the first indexer layer. The first split top-k waits for it; a step
that runs none calls ``wait`` before it ends (a captured fork must rejoin).

The plan reads the DSAMetadata fields ``cache_seqlens_int32``,
``dsa_seqlens_expanded``, ``real_page_table``, ``indexer_page_table``,
``paged_mqa_ctx_lens_2d`` and ``topk_v2_plan``; the local metadata is the step's with
those, ``paged_mqa_schedule_metadata`` and ``dsa_extend_seq_lens_list`` replaced by
the local requests' (pad slots: zero lengths, row 0's page table). The paged-MQA
context lengths are narrowed by request (``[requests, tokens]``) or by row
(``[rows, 1]``), the two layouts SGLang builds for a verify batch.

Where it serves, from facts every rank of the attention-TP group shares:

- at build (``create``, ``IndexerTpSplit``): attention TP > 1 without decode context
  parallelism, the fused top-k v2, and widths of at least ``MIN_ROWS`` rows made of
  whole requests;
- each step (``plan`` / ``plan_reasons``): the metadata holds the step's rows as whole
  requests, the top-k takes SGLang's v2 paged route (``DSATopKBackend.topk_transform``:
  the local metadata keeps the batch's ``page_table_1`` and ``cu_seqlens_q``, which the
  other routes read), and the layouts above.

A width or step the split does not serve returns None from ``plan`` before any launch
(the reason is logged once on TP rank 0); the caller runs the unsplit top-k.

Build (``IndexerTpSplit.build``, before the KV cache is sized): per served width, the
plan's fixed-shape buffers (row maps, local lengths, local top-k v2 plan) and an event,
one side stream, and one launch of every kernel the split runs at that width (the two
row moves of ``sm103/attention/indexer_split_rows.py``, DeepGEMM's paged-MQA schedule
in both layouts and SGLang's top-k v2 plan), so no step compiles. The local page-table
rows, context lengths and schedule take the running metadata's shapes: each plan
produces them (in a captured step, in the graph's memory).

Numerics: each row gets the unsplit top-k's slots: the row's logits and top-k come from
the same kernels on the same row data, the rows move as raw words, and the gather
carries the int32 slots reversibly (XOR with 2^30 keeps every word non-zero for a push
all-gather, sent as BF16 pairs). As in the unsplit top-k, the order of a row's slots is
not fixed (the top-k v2 kernel varies it run to run, and picks its register, cluster or
persistent-cluster variant from the batch size, which the split changes), nor which of
the scores tied at the k-th value fill the last slots.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    # DSAIndexerMetadata: the per-layer indexer metadata the split narrows
    "srt/layers/attention/dsa/dsa_indexer_metadata.py": (
        "attn_metadata",
        "paged_mqa_schedule_metadata",
        "paged_mqa_ctx_lens_2d",
        "indexer_page_table",
    ),
    # DSAMetadata (ForwardView.metadata): the fields the plan reads or replaces
    "srt/layers/attention/dsa_backend.py": (
        "cache_seqlens_int32",
        "dsa_seqlens_expanded",
        "real_page_table",
        "indexer_page_table",
        "paged_mqa_ctx_lens_2d",
        "paged_mqa_schedule_metadata",
        "topk_v2_plan",
        "dsa_extend_seq_lens_list",
    ),
    "srt/layers/attention/dsa/dsa_indexer.py": ("_get_topk_paged",),
    "srt/layers/attention/dsa/utils.py": (
        "resolve_paged_mqa_logits_metadata_fn",
        "resolve_num_sms",
    ),
    "kernels/ops/attention/dsv4/topk.py": ("plan_topk_v2", "plan_topk_v2(out)"),
    "srt/layers/attention/dsa/dsa_topk_backend.py": (
        "DSATopKBackend",
        "should_use_topk_v2",
    ),
    "srt/environ.py": ("envs", "SGLANG_DSA_FUSE_TOPK"),
    "srt/layers/dp_attention.py": ("attn_tp_all_gather_into_tensor",),
    # DsaView (ForwardView.dsa)
    "srt/kernel_plugins/nvidia/binding.py|srt/megakernels/binding.py": (
        "topk_backend",
        "use_fused_topk",
        "dcp_size",
        "index_kpool",
        "hisparse",
    ),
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

# SGLang code whose behaviour the split relies on, by the digest of its code
# (test/unit/test_contract.py pins them): the local top-k reads only the fields the
# local metadata replaces, on the v2 paged route, and the context lengths come in the
# layouts plan_reasons admits.
SGLANG_MIRRORS = {
    "srt/layers/attention/dsa/dsa_indexer.py:Indexer._get_topk_paged": (
        "c4b53cd7c70d0888",
        # SGLang main: a ROCm-only decode-context-parallel row split
        "bef3118d776d1063",
    ),
    "srt/layers/attention/dsa/dsa_topk_backend.py:DSATopKBackend.topk_transform": "ed15ac98a6dfd408",
    "srt/layers/attention/dsa/dsa_topk_backend.py:_topk_transform_v2_paged": "dae1f53e8d628d5a",
    "srt/layers/attention/dsa_backend.py:DeepseekSparseAttnBackend._build_paged_mqa_schedule_2d_ctx_lens": "4b2f8bd6221aa9b7",
}

logger = logging.getLogger(__name__)

# Rows per DP group from which the split serves, tuned on the attention-TP 4 GLM-5.3
# decode servers on GB300 (TP32 / attention DP 8 and TP16 / attention DP 4).
MIN_ROWS = 28
# XOR-ed into every gathered int32 slot: slots are below 2^30 or -1, so no 32-bit word
# of the encoded top-k is zero (a push all-gather treats a zero word as not arrived).
_GATHER_MASK = 1 << 30
# The paged-MQA schedule's block size, as SGLang's DSA backend passes it (the index-K
# page size).
_SCHEDULE_BLOCK = 64

# all_gather(output, input) -> True when it ran the all-gather; False hands the call
# to SGLang's attention-TP group
_AllGather = Callable[[torch.Tensor, torch.Tensor], bool]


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


def local_fields(
    metadata,
    *,
    req_idx: torch.Tensor,
    row_idx: torch.Tensor,
    req_pad: torch.Tensor,
    row_pad: torch.Tensor,
    num_reqs: int,
    num_rows: int,
    num_sms: int,
    out: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    """The DSAMetadata fields the paged top-k reads, restricted to the local requests
    (pads: zero lengths). ``out`` holds buffers for ``cache_seqlens_int32``,
    ``dsa_seqlens_expanded`` and ``topk_v2_plan`` that the plan writes in place."""
    out = out or {}

    def take(t: torch.Tensor):
        """(the local rows of ``t``, their pad mask), by its leading dim."""
        if t.shape[0] == num_rows:
            return t.index_select(0, row_idx), row_pad
        if t.shape[0] == num_reqs:
            return t.index_select(0, req_idx), req_pad
        raise ValueError(
            f"indexer TP split: unexpected leading dim {tuple(t.shape)} "
            f"({num_reqs=}, {num_rows=})"
        )

    def masked(name: str, t: torch.Tensor) -> torch.Tensor:
        local, pad = take(t)
        local = local.masked_fill(pad.view(-1, *([1] * (local.dim() - 1))), 0)
        if name in out:
            return out[name].copy_(local)
        return local

    cache_seqlens = masked("cache_seqlens_int32", metadata.cache_seqlens_int32)
    seqlens_expanded = masked("dsa_seqlens_expanded", metadata.dsa_seqlens_expanded)
    fields = {
        "cache_seqlens_int32": cache_seqlens,
        "dsa_seqlens_expanded": seqlens_expanded,
        "real_page_table": take(metadata.real_page_table)[0],
    }
    if metadata.indexer_page_table is not None:
        fields["indexer_page_table"] = take(metadata.indexer_page_table)[0]
    if metadata.paged_mqa_ctx_lens_2d is not None:
        from sglang.srt.layers.attention.dsa.utils import (
            resolve_paged_mqa_logits_metadata_fn,
        )

        # The backend's layouts: cache lengths per request repeated over its tokens
        # ([requests, tokens]), or each row's expanded length ([rows, 1]); either way
        # the local rows of the same layout, with zero for a pad.
        ctx_2d = masked("paged_mqa_ctx_lens_2d", metadata.paged_mqa_ctx_lens_2d)
        fields["paged_mqa_ctx_lens_2d"] = ctx_2d
        fields["paged_mqa_schedule_metadata"] = resolve_paged_mqa_logits_metadata_fn()(
            ctx_2d, _SCHEDULE_BLOCK, num_sms
        )
    if metadata.topk_v2_plan is not None:
        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2

        fields["topk_v2_plan"] = plan_topk_v2(
            seqlens_expanded, out=out.get("topk_v2_plan")
        )
    return fields


@dataclass(eq=False)
class SplitView:
    """One width's split: the buffers the plan rewrites (allocated at build) and what
    the step's plan produced."""

    num_rows: int
    rows_per_req: int
    cap_reqs: int
    # [rmax] int64: source row of each local row (pads read row 0)
    row_idx: torch.Tensor
    # [num_rows] int64: each row's index in the gathered [world * rmax] rows
    src_rows: torch.Tensor
    # [cap_reqs] / [rmax] int32 local lengths (pads 0) and [rmax + 1, 2] int32 plan
    cache_seqlens: torch.Tensor
    seqlens_expanded: torch.Tensor
    topk_v2_plan: torch.Tensor
    # torch.cuda.Event the plan records on the side stream
    done: Any
    # DSAMetadata of the local requests, and its narrowed fields (set by the plan)
    local_attn: Any = None
    local_fields: Dict[str, torch.Tensor] = field(default_factory=dict)
    # whether the current stream has yet to wait for the plan
    pending: bool = False

    @property
    def num_reqs(self) -> int:
        return self.num_rows // self.rows_per_req

    @property
    def rmax(self) -> int:
        return self.cap_reqs * self.rows_per_req

    def buffers(self) -> Dict[str, torch.Tensor]:
        return {
            "cache_seqlens_int32": self.cache_seqlens,
            "dsa_seqlens_expanded": self.seqlens_expanded,
            "topk_v2_plan": self.topk_v2_plan,
        }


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


def plan_reasons(view: SplitView, metadata, dsa) -> List[str]:
    """Why a step cannot take the split (empty if it can), from host facts: the
    metadata's shapes and the DSA backend's top-k route (``dsa``: SGLang's DsaView)."""
    from sglang.srt.environ import envs

    rows, per_req = view.num_rows, view.rows_per_req
    why = []
    num_rows = int(metadata.dsa_seqlens_expanded.shape[0])
    num_reqs = int(metadata.cache_seqlens_int32.shape[0])
    if num_rows != rows or num_reqs * per_req != rows:
        why.append(
            f"the metadata holds {num_reqs} requests and {num_rows} rows, not {rows} "
            f"rows of {per_req} per request"
        )
        return why
    if not (
        dsa.use_fused_topk
        and envs.SGLANG_DSA_FUSE_TOPK.get()
        and dsa.topk_backend.should_use_topk_v2()
    ) or bool(dsa.hisparse):
        why.append(
            "the indexer top-k does not take SGLang's top-k v2 paged route (the local "
            "metadata keeps the batch's page_table_1 and cu_seqlens_q, which the other "
            "routes read)"
        )
    if metadata.topk_v2_plan is None:
        why.append("the metadata has no top-k v2 plan")
    if int(metadata.real_page_table.shape[0]) != rows:
        why.append(
            f"the page table has {int(metadata.real_page_table.shape[0])} rows, not one "
            "per query row"
        )
    if dsa.dcp_size != 1 or dsa.index_kpool > 1:
        why.append("decode context parallelism or index K-pools")
    page_table = metadata.indexer_page_table
    if page_table is not None and int(page_table.shape[0]) not in (rows, num_reqs):
        why.append(f"an indexer page table of {int(page_table.shape[0])} rows")
    ctx = metadata.paged_mqa_ctx_lens_2d
    if ctx is not None and tuple(ctx.shape) not in ((num_reqs, per_req), (rows, 1)):
        why.append(
            f"paged-MQA context lengths of shape {tuple(ctx.shape)}, neither per "
            f"request ({num_reqs}, {per_req}) nor per row ({rows}, 1)"
        )
    return why


def _new_stream(device: torch.device):
    return torch.cuda.Stream(device=device)


def _new_event():
    return torch.cuda.Event()


@contextlib.contextmanager
def _forked(stream):
    """Run the body on ``stream``, after the work already on the current stream."""
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        yield


def _join(event) -> None:
    torch.cuda.current_stream().wait_event(event)


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


class IndexerTpSplit:
    """The split of one rank of an attention-TP group, for the target's verify steps
    of ``widths`` rows (``rows_per_req`` rows per request). ``all_gather`` is the
    attention-TP push all-gather: ``all_gather(output, input)`` returns False when it
    does not take a call (a decision alike on every rank of the group), which then runs
    on SGLang's attention-TP group (``attn_tp_all_gather_into_tensor``)."""

    def __init__(
        self,
        *,
        world: int,
        rank: int,
        rows_per_req: int,
        widths: Iterable[int],
        all_gather: Optional[_AllGather] = None,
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
        self.widths = tuple(sorted({int(w) for w in widths}))
        # width -> why the split does not serve it
        self.reasons = {
            w: why
            for w in self.widths
            if (why := width_reason(w, rows_per_req=rows_per_req, min_rows=min_rows))
        }
        self._all_gather = all_gather
        self._log = log
        self._logged: set = set()
        # set by build
        self.views: Dict[int, SplitView] = {}
        self._stream = None
        self._num_sms: Optional[int] = None
        self._built = False

    def serves(self, rows: int) -> bool:
        """Whether the split serves steps of ``rows`` rows (per-step facts aside)."""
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
        self,
        *,
        device,
        index_heads: int,
        index_head_dim: int,
        topk: int,
        num_sms: Optional[int] = None,
        warm: bool = True,
    ) -> None:
        """Allocate every served width's buffers and event and the side stream, and
        launch each kernel the split runs at each width once (on zeros, no
        communication), so that no step compiles. ``index_heads`` / ``index_head_dim``
        / ``topk``: the indexer's query heads, head dim and top-k width."""
        if _capturing():
            raise RuntimeError("indexer TP split: build inside CUDA-graph capture")
        if self._built:
            raise RuntimeError("indexer TP split: built twice")
        device = torch.device(device)
        if num_sms is None:
            from sglang.srt.layers.attention.dsa.utils import resolve_num_sms

            num_sms = resolve_num_sms()
        self._num_sms = int(num_sms)
        self._stream = _new_stream(device)
        i64 = dict(dtype=torch.int64, device=device)
        i32 = dict(dtype=torch.int32, device=device)
        for rows in self.widths:
            if not self.serves(rows):
                continue
            cap = (
                rows_per_rank(rows, self.rows_per_req, self.world) // self.rows_per_req
            )
            rmax = cap * self.rows_per_req
            self.views[rows] = SplitView(
                num_rows=rows,
                rows_per_req=self.rows_per_req,
                cap_reqs=cap,
                row_idx=torch.zeros((rmax,), **i64),
                src_rows=torch.zeros((rows,), **i64),
                cache_seqlens=torch.zeros((cap,), **i32),
                seqlens_expanded=torch.zeros((rmax,), **i32),
                topk_v2_plan=torch.zeros((rmax + 1, 2), **i32),
                done=_new_event(),
            )
        if warm:
            self._warm(device, index_heads, index_head_dim, topk)
        self._built = True
        if self._log:
            logger.info("NVIDIA megakernel: GLM-5.3 %s", self.summary())

    def _warm(self, device, index_heads: int, index_head_dim: int, topk: int) -> None:
        """One launch of each kernel the split runs at each served width: Triton
        compiles per specialization (the row moves' row counts), DeepGEMM and SGLang
        JIT-load their modules on first use."""
        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2
        from sglang.srt.layers.attention.dsa.utils import (
            resolve_paged_mqa_logits_metadata_fn,
        )

        from sgl_nvidia_mega.glm5_3.sm103.attention import indexer_split_rows

        schedule = resolve_paged_mqa_logits_metadata_fn()
        i32 = dict(dtype=torch.int32, device=device)
        for rows, view in self.views.items():
            q = torch.zeros(
                (rows, index_heads, index_head_dim),
                dtype=torch.float8_e4m3fn,
                device=device,
            )
            weights = torch.zeros(
                (rows, index_heads, 1), dtype=torch.float32, device=device
            )
            indexer_split_rows.gather_rows_pair(q, weights, view.row_idx)
            gathered = torch.zeros((self.world * view.rmax, topk), **i32)
            indexer_split_rows.decode_gathered_slots(
                gathered, view.src_rows, rows, _GATHER_MASK
            )
            schedule(
                torch.zeros((view.cap_reqs, view.rows_per_req), **i32),
                _SCHEDULE_BLOCK,
                self._num_sms,
            )
            schedule(torch.zeros((view.rmax, 1), **i32), _SCHEDULE_BLOCK, self._num_sms)
            plan_topk_v2(view.seqlens_expanded, out=view.topk_v2_plan)
        torch.cuda.synchronize(device)

    def _once(self, message: str) -> None:
        if self._log and message not in self._logged:
            self._logged.add(message)
            logger.info("NVIDIA megakernel: GLM-5.3 indexer TP split: %s", message)

    def plan(self, rows: int, metadata, dsa) -> Optional[SplitView]:
        """Fork this step's plan onto the side stream: the width's view, which the
        split top-k reads, or None when the step takes the unsplit top-k (decided
        before any launch). ``metadata``: the step's DSAMetadata
        (``ForwardView.metadata``); ``dsa``: its DsaView (``ForwardView.dsa``)."""
        if not self._built:
            raise RuntimeError("indexer TP split: plan before build")
        if rows not in self.widths:
            raise RuntimeError(f"indexer TP split: width {rows} was not built")
        pending = [w for w, v in self.views.items() if v.pending]
        if pending:
            raise RuntimeError(
                f"indexer TP split: the plan of width {pending[0]} was never waited for"
            )
        view = self.views.get(rows)
        if view is None:
            self._once(f"unsplit top-k at {rows} rows: {self.reasons[rows]}")
            return None
        why = plan_reasons(view, metadata, dsa)
        if why:
            self._once(f"unsplit top-k at {rows} rows: " + "; ".join(why))
            return None
        with _forked(self._stream):
            self._refresh(view, metadata)
            view.done.record()
        view.pending = True
        self._once(
            f"{rows} rows -> {view.rmax} local rows per rank (attention TP {self.world})"
        )
        return view

    def _refresh(self, view: SplitView, metadata) -> None:
        """This step's plan into ``view``, from the device sequence lengths."""
        per_req, cap = view.rows_per_req, view.cap_reqs
        local_reqs, src_rows = device_plan(
            metadata.cache_seqlens_int32,
            rows_per_req=per_req,
            world=self.world,
            rank=self.rank,
            cap_reqs=cap,
        )
        device = metadata.cache_seqlens_int32.device
        req_idx = local_reqs.clamp(min=0)
        pad = local_reqs < 0
        row_idx = (
            req_idx[:, None] * per_req + torch.arange(per_req, device=device)
        ).reshape(-1)
        row_pad = pad.repeat_interleave(per_req)
        view.row_idx.copy_(row_idx)
        view.src_rows.copy_(src_rows)
        fields = local_fields(
            metadata,
            req_idx=req_idx,
            row_idx=row_idx,
            req_pad=pad,
            row_pad=row_pad,
            num_reqs=view.num_reqs,
            num_rows=view.num_rows,
            num_sms=self._num_sms,
            out=view.buffers(),
        )
        view.local_fields = fields
        view.local_attn = dataclasses.replace(
            metadata, dsa_extend_seq_lens_list=[per_req] * cap, **fields
        )

    def wait(self, view: Optional[SplitView]) -> None:
        """Make the current stream wait for ``view``'s plan (once per plan)."""
        if view is not None and view.pending:
            _join(view.done)
            view.pending = False

    def all_gather(self, output: torch.Tensor, input: torch.Tensor) -> None:
        """``output`` = every attention-TP rank's ``input``, in rank order."""
        if self._all_gather is not None and self._all_gather(output, input):
            return
        from sglang.srt.layers.dp_attention import attn_tp_all_gather_into_tensor

        attn_tp_all_gather_into_tensor(output, input)

    def topk(
        self,
        view: SplitView,
        indexer,
        forward_batch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata,
        *,
        local_topk: Optional[Callable[..., torch.Tensor]] = None,
    ) -> torch.Tensor:
        """The paged top-k of all ``q_fp8.shape[0]`` rows (rows past the metadata's:
        -1): computed on this rank's local rows, then all-gathered over attention TP.
        ``metadata``: the layer's DSAIndexerMetadata; ``local_topk(forward_batch,
        layer_id, q_fp8, weights, metadata)`` the local top-k (default
        ``indexer._get_topk_paged``)."""
        self.wait(view)
        local_meta = dataclasses.replace(
            metadata,
            attn_metadata=view.local_attn,
            paged_mqa_schedule_metadata=view.local_fields.get(
                "paged_mqa_schedule_metadata"
            ),
            paged_mqa_ctx_lens_2d=view.local_fields.get("paged_mqa_ctx_lens_2d"),
            indexer_page_table=view.local_fields.get("indexer_page_table"),
        )
        fused = self._fused_rows(q_fp8, weights)
        if fused:
            from sgl_nvidia_mega.glm5_3.sm103.attention.indexer_split_rows import (
                gather_rows_pair,
            )

            q_local, weights_local = gather_rows_pair(q_fp8, weights, view.row_idx)
        else:
            q_local = q_fp8.index_select(0, view.row_idx)
            weights_local = weights.index_select(0, view.row_idx)
        if local_topk is None:
            local_topk = indexer._get_topk_paged
        local = local_topk(forward_batch, layer_id, q_local, weights_local, local_meta)
        encoded = (local ^ _GATHER_MASK).contiguous().view(torch.bfloat16)
        gathered = encoded.new_empty((self.world * encoded.shape[0], encoded.shape[1]))
        self.all_gather(gathered, encoded)
        if fused:
            from sgl_nvidia_mega.glm5_3.sm103.attention.indexer_split_rows import (
                decode_gathered_slots,
            )

            return decode_gathered_slots(
                gathered.view(torch.int32), view.src_rows, q_fp8.shape[0], _GATHER_MASK
            )
        out = gathered.view(torch.int32).index_select(0, view.src_rows) ^ _GATHER_MASK
        if out.shape[0] < q_fp8.shape[0]:
            pad = out.new_full((q_fp8.shape[0] - out.shape[0], out.shape[1]), -1)
            out = torch.cat([out, pad], dim=0)
        return out

    def _fused_rows(self, q_fp8: torch.Tensor, weights: torch.Tensor) -> bool:
        """Whether the local rows and the map-back run as the one-kernel row moves:
        CUDA rows of 4-byte multiples, contiguous (alike on every rank: same shapes)."""
        fits = all(
            t.is_cuda
            and t.is_contiguous()
            and (t.stride(0) * t.element_size()) % 4 == 0
            for t in (q_fp8, weights)
        )
        self._once(
            "local q / weights rows and the map-back run as one kernel each"
            if fits
            else "q / weights are not contiguous CUDA rows of 4-byte multiples: the "
            "row moves run as index_select"
        )
        return fits


def create(
    *,
    widths: Iterable[int],
    rows_per_req: int,
    all_gather: Optional[_AllGather] = None,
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
                "NVIDIA megakernel: GLM-5.3 indexer TP split not applied: %s",
                "; ".join(why),
            )
        return None
    return IndexerTpSplit(
        world=parallel.attn_tp_size,
        rank=parallel.attn_tp_rank,
        rows_per_req=rows_per_req,
        widths=widths,
        all_gather=all_gather,
        log=log,
    )
