# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Attention-TP reduce-scatter and all-gather of the DP-attention step over one-round push kernels.

With attention TP inside DP attention, every layer reduce-scatters the attention output over the attention-TP
group and all-gathers the next attention's input. ``AttnTpPush`` runs both as SGLang's one-round Lamport
push kernels (``sp_collective``, with a bounded wait) when the tensor fits a push slot, and declines before
any launch otherwise (the caller then runs NCCL). On top of the plain collectives, this package's kernels
(``sm103/attn_tp/sp_push.cuh``, on the same workspace and protocol):

- the fused reduce-scatter + residual add + RMSNorm (one CTA per row; 3-CTA clusters at width 6144 on SM100);
- the o_proj pushing each partial row into its owner's slot from its GEMM epilogue, received by the fused
  reduce-scatter + add + RMSNorm: ``projection_reduce_scatter_push`` returns a placeholder that only
  ``reduce_scatter_add_rmsnorm`` may take next (``pending``); any other push collective in between raises.

Every decision depends on host facts every rank of the group shares (flags, shapes, row counts, the
workspace), so the ranks decide alike. The kernels share the attention-TP group's symmetric workspace (one
request through ``request_group_workspace``), and with it the double-buffered slots and the phase word of
every other consumer of that group (SGLang's custom all-reduce): all of them run on one stream.

Workspace timing. Requests accumulate on the group's workspace until its first use finalizes it, a
collective that allocates it once at the largest request. SGLang finalizes every pending workspace in the
graph runner's init, after the KV cache is sized and before capture; the megakernel build runs before the KV
cache is sized. ``build`` finalizes the group's workspace there, so it is allocated before KV sizing: every
rank of the group runs the build at the same point, outside capture, and the custom all-reduce's request,
made when the group was created, is already in it. A request on the group after the build attaches to this
workspace when it fits and otherwise opens a second one (own slots and phase word, finalized by SGLang as
before); none is refused.
"""

from __future__ import annotations

import logging
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    FrozenSet,
    Iterable,
    NamedTuple,
    Optional,
    Tuple,
)

import torch

from sgl_nvidia_mega.glm5_3.dp import WAIT_TIMEOUT_NS
from sgl_nvidia_mega.glm5_3.sm103.attn_tp import sp_push

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/distributed/device_communicators/symm_workspace.py": (
        "request_group_workspace",
        "WorkspaceRequest",
        "owner",
        "push_slot_bytes",
        "semaphores",
        # WorkspaceLease and its planes
        "has_multicast",
        "rank",
        "world_size",
        "data",
        "control",
        "get_communicator",
        "push_slots",
        "epoch",
    ),
    "srt/distributed/parallel_state.py": (
        "GroupCoordinator",
        "world_size",
        "device",
    ),
    "srt/runtime_context.py": ("get_parallel",),
    # the plain reduce-scatter and all-gathers: SGLang's SP collectives with a bounded
    # wait, over this group's communicator (registered at build)
    "kernels/ops/communication/sp_collective.py": (
        "Tuning",
        "try_register_comm",
        "try_register_comm(world_size)",
        "precompile",
        "precompile(wait_timeout_ns)",
        "reduce_scatter_res",
        "reduce_scatter_res(wait_timeout_ns)",
        "all_gather",
        "all_gather(wait_timeout_ns)",
        "all_gather_push",
        "all_gather_push(wait_timeout_ns)",
    ),
    "srt/arg_groups/fields/*.py": ("attn_tp_group",),
    "srt/layers/layernorm.py": (
        "RMSNorm",
        "weight",
        "variance_epsilon",
        "variance_size_override",
        "cast_x_before_out_mul",
        "fp32_residual",
        "override_orig_dtype",
    ),
}

logger = logging.getLogger(__name__)

# The owner name of the workspace request (SGLang's workspace log lists it)
OWNER = "sgl_nvidia_mega.attn_tp"
# Rows of one rank's shard the push slot holds at hidden 6144 (bf16): 85. Larger shards decline.
SLOT_BYTES = 1 << 20
MAX_WORLD = sp_push.MAX_WORLD
# Measured on GB300 at attention TP 2 and 4, 8-96 rows per rank; not tuned per shape.
_NUM_BLOCKS = 16
_BLOCK_SIZE = 256
# Measured on GB300, attention TP 4, 7-28 rows per rank: multicast AG 148 CTAs beat 16 by 34-49%
# (512 threads from 14 rows); push RS and fused RS + norm at 512 threads beat 256 by 7-22%.
_WIDE_BLOCK_SIZE = 512
_AG_MAX_BLOCKS = 148
_AG_VECS_PER_BLOCK = 128
_AG_WIDE_MIN_ROWS = 14
# Grid of the fused RS + norm: one CTA per shard row, at least the push tuning's.
_MAX_NORM_BLOCKS = 148
# Measured on GB300 at attention TP 4: with one CTA per row the fused kernel loses to the
# push RS + separate norm at 2 rows per rank (+0.65 us) and wins from 7 (-0.26 us).
_MIN_FUSED_ROWS = 4
# Width-6144 rows on SM100 run over 3-CTA clusters: measured on GB300 at attention TP 4,
# 0.7-1.3 us per layer faster than one CTA per row at 7-28 rows per rank, best with at
# least 16 clusters (the ones without a row only push).
_CLUSTER_ROW_WIDTH = sp_push.CLUSTER_ROW_WIDTH
_CLUSTER_SIZE = sp_push.CLUSTER_SIZE
_MIN_CLUSTERS = 16
# 144 CTAs, under one per SM; more rows stride over the clusters.
_MAX_CLUSTERS = 48

Tuning = sp_push.Tuning


class PushGemm(NamedTuple):
    """A GEMM whose epilogue pushes its rows into the push slots (``sm103/attn_tp/oproj_push.py``).
    ``tactic(m, n, k)``: the tactic ``launch`` was built to run for an [m, k] x [n, k] call, or None when the
    push does not serve it (the collective then declines before any launch); it must depend only on host facts
    every rank shares. It also answers None where SGLang's stock GEMM would not run the kernel the push
    reproduces (``oproj_push.serves``), so the pushed rows are the stock GEMM's. ``launch(x, weight,
    placeholder, *, tactic, owner_bases, phase_stride, epoch_ptr, shard_rows)``."""

    tactic: Callable[[int, int, int], Any]
    launch: Callable[..., Any]


def world_reason(world_size: int) -> Optional[str]:
    """Why the push collectives cannot serve an attention-TP group of ``world_size`` ranks, or None."""
    if not 1 < world_size <= MAX_WORLD:
        return (
            f"attention TP {world_size}: the push collectives serve 2-{MAX_WORLD} ranks"
        )
    return None


def plain_rmsnorm(norm) -> bool:
    """Whether ``norm`` is SGLang's BF16 RMSNorm with no option that changes its arithmetic, the norm the fused
    kernels compute."""
    from sglang.srt.layers.layernorm import RMSNorm

    return (
        type(norm) is RMSNorm
        and norm.weight.dtype == torch.bfloat16
        and norm.variance_size_override is None
        and not norm.cast_x_before_out_mul
        and not norm.fp32_residual
        and norm.override_orig_dtype is None
    )


def fits(shard: torch.Tensor, full: torch.Tensor, world_size: int) -> bool:
    """Whether the plain push RS / AG take ``full`` = ``world_size`` shards of ``shard``'s size."""
    return (
        shard.dtype == torch.bfloat16
        and full.dtype == torch.bfloat16
        and shard.is_contiguous()
        and full.is_contiguous()
        and shard.numel() > 0
        and full.numel() == shard.numel() * world_size
        and shard.numel() * 2 <= SLOT_BYTES
        and (shard.numel() * 2) % 16 == 0
    )


def multicast_all_gather_tuning(shard: torch.Tensor, world_size: int) -> Tuning:
    """Grid sized by the vectors one launch polls (world x shard), from 16 CTAs up to one per SM."""
    polled_vecs = world_size * shard.numel() * shard.element_size() // 16
    num_blocks = min(
        _AG_MAX_BLOCKS, max(_NUM_BLOCKS, polled_vecs // _AG_VECS_PER_BLOCK)
    )
    wide = shard.dim() == 2 and shard.shape[0] >= _AG_WIDE_MIN_ROWS
    return Tuning(num_blocks, _WIDE_BLOCK_SIZE if wide else _BLOCK_SIZE)


def fused_rs_norm_fits(*, rows: int, width: int, norm, world: int) -> bool:
    """Whether the fused RS + norm takes [rows, width] BF16 partial sums with ``norm``, the residual aside."""
    shard_bytes = rows // world * width * 2
    return (
        plain_rmsnorm(norm)
        and rows % world == 0
        and width == norm.weight.numel()
        and rows // world >= _MIN_FUSED_ROWS
        and shard_bytes <= SLOT_BYTES
        and shard_bytes % 16 == 0
    )


def fused_rs_norm_launch(
    *, shard_rows: int, width: int, sm100: bool
) -> Tuple[Tuning, int]:
    """(tuning, cluster_size) of the fused kernel: 3-CTA clusters of width / 24 threads where measured, else
    one CTA per row."""
    if width == _CLUSTER_ROW_WIDTH and sm100:
        clusters = min(max(_MIN_CLUSTERS, shard_rows), _MAX_CLUSTERS)
        block_size = width // 8 // _CLUSTER_SIZE
        return Tuning(_CLUSTER_SIZE * clusters, block_size), _CLUSTER_SIZE
    num_blocks = min(max(_NUM_BLOCKS, shard_rows), _MAX_NORM_BLOCKS)
    return Tuning(num_blocks, _WIDE_BLOCK_SIZE), 1


class AttnTpPush:
    """The attention-TP push collectives of one DP group (``group``, default: SGLang's attention-TP group).

    Constructing one requests the group's workspace (a collective on the group's CPU group); ``build``
    compiles the kernels and finalizes the workspace (a collective), at the megakernel build. Flags: the fused
    RS + norm (``fused_rs_norm``) and the o_proj push GEMM (``oproj_push``, None: off; it needs
    ``fused_rs_norm``). A launch needs ``build`` first and raises for a group row count ``build`` was not
    given."""

    def __init__(
        self,
        group: Optional[GroupCoordinator] = None,
        *,
        fused_rs_norm: bool,
        oproj_push: Optional[PushGemm] = None,
    ) -> None:
        from sglang.srt.distributed.device_communicators.symm_workspace import (
            WorkspaceRequest,
            request_group_workspace,
        )

        if group is None:
            from sglang.srt.runtime_context import get_parallel

            group = get_parallel().attn_tp_group
        world = int(group.world_size)
        why = world_reason(world)
        if why is not None:
            raise ValueError(why)
        lease = request_group_workspace(
            group,
            WorkspaceRequest(owner=OWNER, push_slot_bytes=SLOT_BYTES, semaphores=1),
        )
        if lease is None:
            raise ValueError(
                "the attention-TP group cannot host a symmetric workspace (no NVLink "
                "clique or an unsupported world size)"
            )
        self._lease = lease
        self.world_size = world
        self.rank = int(lease.rank)
        self.has_multicast = bool(lease.has_multicast)
        # SM100 family (GB300 is SM103): where the cluster kernel was measured and the push GEMMs run
        self.sm100 = torch.cuda.get_device_capability(group.device)[0] == 10
        self.fused_rs_norm = bool(fused_rs_norm)
        self._oproj_push = oproj_push
        # The placeholder of a pushed o_proj output whose receive the fused RS + norm still owes;
        # until it runs, the slots of the current phase hold that layer's rows.
        self.pending: Optional[torch.Tensor] = None
        self._rows: FrozenSet[int] = frozenset()
        self._comm = None
        # one provider object for SGLang's SP-collective registry (it keys on identity)
        self._comm_provider = lambda: self._comm
        # whether the plain collectives run SGLang's SP collectives (set at build)
        self._sp_ops = False
        self._slot_stride = 0
        self._epoch_ptr = 0
        self._owner_bases: Optional[torch.Tensor] = None
        self._logged: set = set()

    # build ------------------------------------------------------------------------------------------------

    def build(self, rows: Iterable[int]) -> str:
        """Make the collectives serve the group row counts ``rows`` (the rows of one DP group per call, e.g. a
        step's padded rows): compile every kernel for this world size, finalize the group's workspace (a
        collective; it allocates now, before the KV cache is sized), take the communicator and the o_proj
        owner table. Callable again to add row counts. Raises during CUDA-graph capture."""
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "the attention-TP push collectives build at the megakernel build, not during CUDA-graph capture"
            )
        rows = frozenset(int(r) for r in rows)
        if any(r < 1 for r in rows):
            raise ValueError(f"row counts must be positive, got {sorted(rows)}")
        sp_push.build(self.world_size)
        if self._comm is None:
            from sglang.kernels.ops.communication.sp_collective import (
                precompile,
                try_register_comm,
            )

            lease = self._lease
            data, control = lease.data, lease.control
            slots = data.push_slots
            self._slot_stride = int(slots[self.rank].shape[1])
            self._epoch_ptr = int(control.epoch.data_ptr())
            # int64 [world]: this rank's phase-0 slot in each owner rank's push workspace
            self._owner_bases = torch.tensor(
                [
                    slots[owner][self.rank].data_ptr()
                    for owner in range(self.world_size)
                ],
                dtype=torch.int64,
                device=slots[self.rank].device,
            )
            self._comm = lease.get_communicator()
            # SGLang's SP collectives launch over the one communicator registered for a world size
            if try_register_comm(self._comm_provider, world_size=self.world_size):
                self._sp_ops = True
                # the bounded-wait module, compiled now rather than inside a step
                precompile(self.world_size, wait_timeout_ns=WAIT_TIMEOUT_NS)
            else:
                self._log_once(
                    "sp_ops",
                    "attention-TP reduce-scatter and all-gather run on NCCL: SGLang's SP collectives "
                    "already serve another TP %d group in this process",
                    self.world_size,
                )
        self._rows = self._rows | rows
        return self.summary()

    def summary(self) -> str:
        parts = [
            f"attention-TP push collectives (TP {self.world_size}, multicast {self.has_multicast}, "
            f"slot {self._slot_stride // 1024} KiB",
            f"fused RS + norm {'on' if self.fused_rs_norm else 'off'}",
        ]
        if self._oproj_push is not None:
            parts.append("o_proj push")
        return "; ".join(parts) + f"; group rows {sorted(self._rows)})"

    def serves(self, rows: int) -> bool:
        """Whether ``build`` covered ``rows`` group rows (host state only)."""
        return self._comm is not None and rows in self._rows

    def _check_built(self) -> None:
        if self._comm is None:
            raise RuntimeError("AttnTpPush: a collective ran before build()")

    def _check_rows(self, rows: int) -> None:
        self._check_built()
        if rows not in self._rows:
            raise RuntimeError(
                f"AttnTpPush: {rows} group rows were not built (built: {sorted(self._rows)})"
            )

    def _check_no_pending(self) -> None:
        if self.pending is not None:
            raise RuntimeError(
                "AttnTpPush: a pushed o_proj output was not received by the fused reduce-scatter + RMSNorm "
                "before the next push collective"
            )

    def _log_once(self, key, msg: str, *args) -> None:
        if key in self._logged:
            return
        self._logged.add(key)
        if self.rank == 0:
            logger.info("NVIDIA megakernel: GLM-5.3 " + msg, *args)

    # plain collectives ------------------------------------------------------------------------------------

    def reduce_scatter(self, output: torch.Tensor, input: torch.Tensor) -> bool:
        """Sum ``input`` (the group's rows) over the group into this rank's shard ``output``; False = not taken
        (before any launch)."""
        if not fits(output, input, self.world_size):
            return False
        self._check_no_pending()
        self._check_rows(input.shape[0])
        if not self._sp_ops:
            return False
        # SGLang's Tuning shadows this module's (sp_push's) inside the method
        from sglang.kernels.ops.communication.sp_collective import (
            Tuning,
            reduce_scatter_res,
        )

        reduce_scatter_res(
            self.world_size,
            input,
            output,
            tuning=Tuning(_NUM_BLOCKS, _WIDE_BLOCK_SIZE),
            wait_timeout_ns=WAIT_TIMEOUT_NS,
        )
        return True

    def all_gather(self, output: torch.Tensor, input: torch.Tensor) -> bool:
        """Gather every rank's ``input`` shard into ``output`` in rank order; False = not taken (before any
        launch)."""
        if not fits(input, output, self.world_size):
            return False
        self._check_no_pending()
        self._check_rows(output.shape[0])
        if not self._sp_ops:
            return False
        # SGLang's Tuning shadows this module's (sp_push's) inside the method
        from sglang.kernels.ops.communication.sp_collective import (
            Tuning,
            all_gather,
            all_gather_push,
        )

        if self.has_multicast:
            gather, tuning = (
                all_gather,
                multicast_all_gather_tuning(input, self.world_size),
            )
        else:
            gather, tuning = all_gather_push, (_NUM_BLOCKS, _BLOCK_SIZE)
        gather(
            self.world_size,
            input,
            output,
            tuning=Tuning(*tuning),
            wait_timeout_ns=WAIT_TIMEOUT_NS,
        )
        return True

    # fused reduce-scatter + residual add + RMSNorm ----------------------------------------------------------

    def _fused_rs_norm_input(
        self, hidden_states: torch.Tensor, residual: torch.Tensor, norm
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """(output, this rank's residual rows) of the fused RS + norm for this batch, or None when it
        declines."""
        world = self.world_size
        rows, width = hidden_states.shape[0], hidden_states.shape[-1]
        if (
            hidden_states.dim() != 2
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
            or not fused_rs_norm_fits(rows=rows, width=width, norm=norm, world=world)
        ):
            return None
        shard_rows = rows // world
        if residual.shape[0] == rows:
            residual = residual.tensor_split(world)[self.rank]
        if (
            tuple(residual.shape) != (shard_rows, width)
            or not residual.is_contiguous()
            or residual.dtype != torch.bfloat16
        ):
            return None
        return hidden_states.new_empty((shard_rows, width)), residual

    def reduce_scatter_add_rmsnorm(
        self, hidden_states: torch.Tensor, residual: torch.Tensor, norm
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Complete the attention-TP sum of ``hidden_states`` (the group's rows) onto this rank's rows, add it
        to the residual (the group's rows or this rank's) and RMSNorm it, in one kernel: (normed, residual) for
        this rank's rows, or None before any communication when the batch does not fit. A pushed o_proj output
        (``projection_reduce_scatter_push``) is only received; declining it raises."""
        if not self.fused_rs_norm:
            return None
        pushed = self.pending is not None
        if pushed and hidden_states is not self.pending:
            raise RuntimeError(
                "AttnTpPush: the fused reduce-scatter + RMSNorm got another input while a pushed o_proj "
                "output is pending"
            )
        taken = self._fused_rs_norm_input(hidden_states, residual, norm)
        if taken is None:
            if pushed:
                raise RuntimeError(
                    "AttnTpPush: the fused reduce-scatter + RMSNorm declined a pushed o_proj output of shape "
                    f"{tuple(hidden_states.shape)}"
                )
            return None
        output, residual = taken
        self._check_rows(hidden_states.shape[0])
        world = self.world_size
        tuning, cluster_size = fused_rs_norm_launch(
            shard_rows=output.shape[0], width=output.shape[1], sm100=self.sm100
        )
        self._log_once(
            ("fused_rs_norm", output.shape[1], cluster_size),
            "attention-TP reduce-scatter + residual add + RMSNorm in one push kernel (attention TP %d, width %d, %s)",
            world,
            output.shape[1],
            f"{cluster_size}-CTA cluster per row"
            if cluster_size > 1
            else "one CTA per row",
        )
        if pushed:
            if cluster_size != _CLUSTER_SIZE:
                raise RuntimeError(
                    "AttnTpPush: a pushed o_proj output needs the cluster receive (width "
                    f"{_CLUSTER_ROW_WIDTH} on SM100), got width {output.shape[1]}"
                )
            self.pending = None
            sp_push.reduce_scatter_add_rmsnorm_pushed(
                world,
                self._comm,
                output,
                residual,
                norm.weight,
                norm.variance_epsilon,
                tuning=tuning,
            )
            return output, residual
        sp_push.reduce_scatter_add_rmsnorm(
            world,
            self._comm,
            hidden_states,
            output,
            residual,
            norm.weight,
            norm.variance_epsilon,
            tuning=tuning,
            cluster_size=cluster_size,
        )
        return output, residual

    # o_proj pushing into the fused reduce-scatter -----------------------------------------------------------

    @property
    def has_oproj_push(self) -> bool:
        """Whether the o_proj push GEMM was given (it still declines per call)."""
        return self._oproj_push is not None

    def oproj_push_engages(self, *, hidden_size: int, norm) -> bool:
        """Whether the o_proj push can serve a layer whose post-attention norm is ``norm``: the next stage reads
        through the fused RS + norm, on its 3-CTA cluster kernel (width 6144 on SM100)."""
        if self._oproj_push is None:
            return False
        if (
            self.fused_rs_norm
            and self.sm100
            and 1 < self.world_size <= MAX_WORLD
            and hidden_size == _CLUSTER_ROW_WIDTH
            and plain_rmsnorm(norm)
        ):
            return True
        self._log_once(
            "oproj_push_inactive",
            "o_proj push inactive (needs the fused RS + norm, SM100, attention TP 2-%d, hidden size %d and "
            "a plain BF16 RMSNorm after attention)",
            MAX_WORLD,
            _CLUSTER_ROW_WIDTH,
        )
        return False

    def projection_reduce_scatter_push(
        self, x: torch.Tensor, weight: torch.Tensor, *, norm
    ) -> Optional[torch.Tensor]:
        """``x @ weight.T`` for this rank's partial sums of the group's rows ``x``, with the GEMM pushing each
        row into its owner rank's slot for ``reduce_scatter_add_rmsnorm`` (``oproj_push``). Returns a
        placeholder [M, N] tensor, never written, that only ``reduce_scatter_add_rmsnorm`` may take next; None,
        before any launch, when the push does not apply (the stock GEMM runs instead)."""
        if not self.oproj_push_engages(hidden_size=weight.shape[0], norm=norm):
            return None
        if (
            x.dim() != 2
            or x.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16
            or not x.is_contiguous()
            or not weight.is_contiguous()
        ):
            return None
        (m, k), n = x.shape, weight.shape[0]
        world = self.world_size
        if not fused_rs_norm_fits(rows=m, width=n, norm=norm, world=world):
            return None
        tactic = self._oproj_push.tactic(m, n, k)
        if tactic is None:
            return None
        self._check_no_pending()
        self._check_rows(m)
        placeholder = x.new_empty((m, n))
        self._oproj_push.launch(
            x,
            weight,
            placeholder,
            tactic=tactic,
            owner_bases=self._owner_bases,
            phase_stride=world * self._slot_stride,
            epoch_ptr=self._epoch_ptr,
            shard_rows=m // world,
        )
        self.pending = placeholder
        self._log_once(
            ("oproj_push", n, k),
            "the [%d x %d] attention o_proj pushes its rows into the attention-TP reduce-scatter from its "
            "GEMM epilogue; the fused RS + add + RMSNorm only receives",
            n,
            k,
        )
        return placeholder
