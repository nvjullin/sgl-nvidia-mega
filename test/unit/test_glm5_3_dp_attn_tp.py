# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The attention-TP push collectives of the DP-attention step (glm5_3/dp/attn_tp.py, sm103/attn_tp/sp_push.py),
on CPU with SGLang's workspace, SP collectives, norm and GEMM dispatch faked and every kernel launch recorded.

- construction requests the group's workspace (owner, 1 MiB slot, 1 semaphore) and refuses a world outside
  2-16 or a group without a workspace;
- build refuses CUDA-graph capture before compiling, compiles once per world size, finalizes the workspace,
  takes the o_proj owner table, registers the group's communicator with SGLang's SP collectives and compiles
  their bounded-wait module; a collective before build, or on a row count build was not given, raises;
- the plain reduce-scatter and all-gathers run SGLang's SP collectives with the wait bound, and decline when
  another communicator already holds the world size there;
- each collective declines (before any launch) exactly where the push kernels cannot take the call;
- the launch shapes are the measured tuning: multicast all-gather grid, fused RS + norm clusters, segment-norm
  receive;
- the pushed o_proj output: any other push collective raises until the fused RS + norm receives it, the fused
  RS + norm raises on another input or when it declines it, and the receive clears it;
- the qkv_a push launches its GEMM with the slot layout and receives with or without the segment norms;
- every launcher passes its kernel's arguments in the order sp_push.cuh declares them;
- the SGLang headers sp_push.cuh includes provide the names it uses.
"""

import dataclasses
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3.dp import WAIT_TIMEOUT_NS, attn_tp
from sgl_nvidia_mega.glm5_3.sm103.attn_tp import sp_push

BF16 = torch.bfloat16
WORLD = 4
SLOT = 1 << 20
CUH = Path(sp_push.__file__).with_suffix(".cuh")


def _module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


class _Slots:
    """One rank's push slots ([2 * world, slot] uint8): row i's address is base + i * slot."""

    def __init__(self, base, world, slot):
        self.base = base
        self.shape = (2 * world, slot)
        self.device = torch.device("cpu")

    def __getitem__(self, i):
        return SimpleNamespace(data_ptr=lambda: self.base + i * self.shape[1])


class _Lease:
    def __init__(self, *, rank, world, multicast, slot):
        self.rank = rank
        self.world_size = world
        self.has_multicast = multicast
        self.finalized = 0
        self._data = SimpleNamespace(
            push_slots=[_Slots((o + 1) << 32, world, slot) for o in range(world)],
            push_mc=(0xAB << 32) if multicast else None,
        )
        self._control = SimpleNamespace(epoch=torch.zeros(1, dtype=torch.int64))
        self.comm = object()

    @property
    def data(self):
        self.finalized += 1
        return self._data

    @property
    def control(self):
        self.finalized += 1
        return self._control

    def get_communicator(self):
        return self.comm


@dataclasses.dataclass(frozen=True, kw_only=True)
class _WorkspaceRequest:
    owner: str
    push_slot_bytes: int = 0
    pull_bytes: int = 0
    semaphores: int = 0


class _RMSNorm(torch.nn.Module):
    def __init__(self, width, dtype=BF16, eps=1e-5):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(width, dtype=dtype))
        self.variance_epsilon = eps
        self.variance_size_override = None
        self.cast_x_before_out_mul = False
        self.fp32_residual = False
        self.override_orig_dtype = None


@pytest.fixture
def sg(monkeypatch):
    """SGLang faked; sp_push's launchers and SGLang's SP collectives record into sg.log."""
    state = SimpleNamespace(
        log=[],
        requests=[],
        comms={},
        lease_none=False,
        multicast=True,
        rank=1,
        capability=(10, 3),
        capturing=False,
    )
    group = SimpleNamespace(world_size=WORLD, device=torch.device("cpu"))
    state.group = group

    def request_group_workspace(coordinator, request):
        state.requests.append((coordinator, request))
        if state.lease_none:
            return None
        state.lease = _Lease(
            rank=state.rank,
            world=coordinator.world_size,
            multicast=state.multicast,
            slot=SLOT,
        )
        return state.lease

    _module(
        monkeypatch,
        "sglang.srt.distributed.device_communicators.symm_workspace",
        WorkspaceRequest=_WorkspaceRequest,
        request_group_workspace=request_group_workspace,
    )
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_parallel=lambda: SimpleNamespace(attn_tp_group=group),
    )
    _module(monkeypatch, "sglang.srt.layers.layernorm", RMSNorm=_RMSNorm)

    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: state.capability
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: state.capturing
    )
    monkeypatch.setattr(sp_push, "_MODULES", {})

    def recorder(name):
        def launch(world, comm, *args, **kwargs):
            state.log.append((name, world, comm, args, kwargs))

        return launch

    for name in sp_push.WRAPPERS:
        monkeypatch.setattr(sp_push, name, recorder(name))

    def try_register_comm(provider, *, world_size):
        # SGLang's CommRegistry: one provider per world size
        prev = state.comms.get(world_size)
        if prev is not None and prev is not provider:
            return False
        state.comms[world_size] = provider
        return True

    def sp_op(name):
        def launch(world, input, output, *, tuning, wait_timeout_ns=0):
            comm = state.comms[world]()
            state.log.append(
                (
                    name,
                    world,
                    comm,
                    (input, output),
                    {"tuning": tuning, "wait_timeout_ns": wait_timeout_ns},
                )
            )
            return output

        return launch

    _module(
        monkeypatch,
        "sglang.kernels.ops.communication.sp_collective",
        Tuning=sp_push.Tuning,
        try_register_comm=try_register_comm,
        precompile=lambda world, *, wait_timeout_ns=0: state.log.append(
            ("build", ("sp_collective", world, wait_timeout_ns))
        ),
        reduce_scatter_res=sp_op("reduce_scatter_res"),
        all_gather=sp_op("all_gather"),
        all_gather_push=sp_op("all_gather_push"),
    )
    monkeypatch.setattr(
        sp_push, "build", lambda world: state.log.append(("build", world))
    )
    return state


def _push(sg, **flags):
    flags.setdefault("fused_rs_norm", True)
    return attn_tp.AttnTpPush(sg.group, **flags)


def _built(sg, rows=(4, 16, 28, 64, 128), **flags):
    push = _push(sg, **flags)
    push.build(rows)
    sg.log.clear()
    return push


def _launches(sg):
    return [entry for entry in sg.log if entry[0] != "build"]


def bf16(*shape):
    return torch.zeros(*shape, dtype=BF16)


# construction and build ---------------------------------------------------------------------------------------


def test_construction_requests_the_group_workspace(sg):
    push = _push(sg)
    ((group, request),) = sg.requests
    assert group is sg.group
    assert (request.owner, request.push_slot_bytes, request.semaphores) == (
        "sgl_nvidia_mega.attn_tp",
        1 << 20,
        1,
    )
    assert (push.world_size, push.rank, push.has_multicast, push.sm100) == (
        WORLD,
        1,
        True,
        True,
    )
    # no finalize, no compile yet
    assert sg.lease.finalized == 0 and sg.log == []


def test_construction_defaults_to_the_attention_tp_group(sg):
    attn_tp.AttnTpPush(fused_rs_norm=True)
    assert sg.requests[0][0] is sg.group


@pytest.mark.parametrize("world", [1, 17])
def test_construction_refuses_a_world_outside_2_to_16(sg, world):
    sg.group.world_size = world
    with pytest.raises(ValueError, match="serve 2-16"):
        _push(sg)
    assert sg.requests == []


def test_world_reason():
    assert attn_tp.world_reason(2) is None and attn_tp.world_reason(16) is None
    assert "attention TP 1" in attn_tp.world_reason(1)
    assert "attention TP 32" in attn_tp.world_reason(32)


def test_construction_refuses_a_group_without_a_workspace(sg):
    sg.lease_none = True
    with pytest.raises(ValueError, match="cannot host a symmetric workspace"):
        _push(sg)


def test_build_compiles_finalizes_and_takes_the_owner_table(sg):
    push = _push(sg)
    summary = push.build([28, 16])
    assert ("build", WORLD) in sg.log
    assert ("build", ("sp_collective", WORLD, WAIT_TIMEOUT_NS)) in sg.log
    assert sg.comms[WORLD]() is sg.lease.comm
    assert sg.lease.finalized > 0
    assert push._comm is sg.lease.comm
    # this rank's (1) phase-0 slot in each owner's workspace
    assert push._owner_bases.tolist() == [((o + 1) << 32) + 1 * SLOT for o in range(4)]
    assert push._owner_bases.dtype == torch.int64
    assert push._slot_stride == SLOT
    assert push._epoch_ptr == sg.lease._control.epoch.data_ptr()
    assert "group rows [16, 28]" in summary
    # again: more rows, nothing re-finalized or re-registered
    finalized = sg.lease.finalized
    sg.log.clear()
    push.build([64])
    assert sg.lease.finalized == finalized
    assert push._rows == {16, 28, 64}
    assert sg.log == [("build", WORLD)]


def test_plain_collectives_decline_when_sglang_holds_another_communicator(sg):
    other = lambda: None  # noqa: E731
    sg.comms[WORLD] = other
    push = _built(sg)
    assert sg.comms[WORLD] is other
    assert not push.reduce_scatter(bf16(7, 6144), bf16(28, 6144))
    assert not push.all_gather(bf16(28, 6144), bf16(7, 6144))
    assert _launches(sg) == []
    # the package's own push kernels still run on the group's communicator
    assert push.all_gather_pushed(bf16(28, 2784))
    ((name, _, comm, *_),) = _launches(sg)
    assert name == "all_gather_pushed" and comm is sg.lease.comm


def test_build_refuses_capture_before_compiling(sg):
    push = _push(sg)
    sg.capturing = True
    with pytest.raises(RuntimeError, match="not during CUDA-graph capture"):
        push.build([28])
    assert sg.log == [] and sg.lease.finalized == 0


def test_build_refuses_non_positive_rows(sg):
    with pytest.raises(ValueError, match="positive"):
        _push(sg).build([0, 4])


def test_collectives_before_build_raise(sg):
    push = _push(sg)
    with pytest.raises(RuntimeError, match="before build"):
        push.reduce_scatter(bf16(7, 6144), bf16(28, 6144))
    with pytest.raises(RuntimeError, match="before build"):
        push.all_gather_push_target(7 * 2784 * 2)


def test_a_row_count_not_built_raises_only_where_it_would_launch(sg):
    push = _built(sg, rows=(28,))
    with pytest.raises(RuntimeError, match="32 group rows were not built"):
        push.reduce_scatter(bf16(8, 6144), bf16(32, 6144))
    # a decline does not raise
    assert not push.reduce_scatter(bf16(8, 6144), torch.zeros(32, 6144))
    assert _launches(sg) == []


# sp_push build -------------------------------------------------------------------------------------------------


class _CppArgs(list):
    """SGLang's CPPArgList: template arguments rendered as "a, b"."""

    def __str__(self):
        return ", ".join(self)


def test_sp_push_build_compiles_once_and_refuses_capture(monkeypatch):
    calls = []
    _module(
        monkeypatch,
        "sglang.kernels.jit.utils",
        is_arch_support_pdl=lambda: True,
        make_cpp_args=lambda *a: _CppArgs(str(x).lower() for x in a),
        load_jit=lambda *a, **kw: calls.append((a, kw)) or "module",
    )
    monkeypatch.setattr(sp_push, "_MODULES", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    capturing = [True]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    with pytest.raises(RuntimeError, match="not during CUDA-graph capture"):
        sp_push.build(4)
    assert calls == [] and not sp_push.built(4)
    with pytest.raises(RuntimeError, match="not built for 4 ranks"):
        sp_push._module(4)
    capturing[0] = False
    sp_push.build(4)
    ((args, kw),) = calls
    assert args == ("sgl_nvidia_mega_glm5_3", "attn_tp_push", "4", "true")
    assert kw["cuda_files"] == [str(CUH)]
    assert kw["cuda_wrappers"] == [
        (name, f"Glm53AttnTpPushKernel<4, true>::{name}") for name in sp_push.WRAPPERS
    ]
    assert kw["extra_cuda_cflags"] == ["-O3"]
    # built: a second build compiles nothing, even under capture
    capturing[0] = True
    sp_push.build(4)
    assert len(calls) == 1 and sp_push._module(4) == "module"
    for world in (1, 17):
        with pytest.raises(ValueError, match="serve 2-16"):
            sp_push.build(world)


def _cuh_params(name):
    """The parameter names of Glm53AttnTpPushKernel::name in sp_push.cuh."""
    text = CUH.read_text()
    match = re.search(rf"static void\s+{name}\((.*?)\)\s*\{{", text, re.S)
    assert match, name
    return [p.split()[-1] for p in match.group(1).split(",")]


class _FakeModule:
    def __init__(self):
        self.calls = {}

    def __getattr__(self, name):
        def call(*args):
            self.calls[name] = args

        return call


def test_every_launcher_passes_its_kernels_arguments(monkeypatch):
    fake = _FakeModule()
    monkeypatch.setattr(sp_push, "_MODULES", {4: fake})
    t = sp_push.Tuning(3, 256)
    comm = object()
    full, local, gamma = bf16(8, 64), bf16(2, 64), bf16(64)
    sp_push.reduce_scatter_add_rmsnorm(
        4, comm, full, local, local, gamma, 1e-5, tuning=t, cluster_size=3
    )
    sp_push.reduce_scatter_add_rmsnorm_pushed(
        4, comm, local, local, gamma, 1e-5, tuning=t
    )
    sp_push.all_gather_pushed(4, comm, full, tuning=t)
    sp_push.all_gather_pushed_seg_rmsnorm(
        4,
        comm,
        full,
        bf16(8, 16),
        bf16(8, 8),
        bf16(16),
        bf16(8),
        q_eps=1e-5,
        k_eps=1e-6,
        q_col0=0,
        k_col0=16,
        early_trigger=True,
        tuning=t,
    )
    assert set(fake.calls) == set(sp_push.WRAPPERS)
    for name, args in fake.calls.items():
        params = _cuh_params(name)
        assert len(args) == len(params), (name, params)
        assert args[0] is comm and params[0] == "ref"
        i = params.index("num_blocks")
        assert args[i : i + 2] == (3, 256) and params[i + 1] == "block_size", name
    # the receive-only launchers size this rank's shard from the output
    args = fake.calls["all_gather_pushed"]
    assert args[1].numel() == 2 * 64 and args[2].numel() == 8 * 64
    args = fake.calls["all_gather_pushed_seg_rmsnorm"]
    assert args[1].numel() == 2 * 64 and args[9:13] == (64, 0, 16, True)
    assert fake.calls["reduce_scatter_add_rmsnorm"][-3:] == (3, 256, 3)


# plain collectives ---------------------------------------------------------------------------------------------


def test_reduce_scatter_declines_what_the_slot_cannot_take(sg):
    push = _built(sg, rows=(28, 4 * 86))
    assert not push.reduce_scatter(bf16(7, 6144), torch.zeros(28, 6144))  # fp32
    assert not push.reduce_scatter(bf16(7, 6144), bf16(28, 6144).t())  # strided
    assert not push.reduce_scatter(bf16(7, 6144), bf16(24, 6144))  # not world shards
    assert not push.reduce_scatter(bf16(86, 6144), bf16(4 * 86, 6144))  # > 1 MiB
    assert not push.reduce_scatter(bf16(7, 3), bf16(28, 3))  # 42 B, not 16 B vectors
    assert _launches(sg) == []
    out, inp = bf16(7, 6144), bf16(28, 6144)
    assert push.reduce_scatter(out, inp)
    ((name, world, comm, args, kw),) = _launches(sg)
    assert (name, world, comm) == ("reduce_scatter_res", WORLD, sg.lease.comm)
    assert args[0] is inp and args[1] is out
    assert kw == {"tuning": (16, 512), "wait_timeout_ns": WAIT_TIMEOUT_NS}


@pytest.mark.parametrize(
    "shard, tuning",
    [
        ((1, 6144), (24, 256)),  # 4 x 768 vectors / 128
        ((7, 6144), (148, 256)),  # capped at one CTA per SM; 7 rows < 14
        ((14, 2784), (148, 512)),  # wide from 14 rows
        ((2, 2784), (21, 256)),  # 4 x 2 x 348 vectors / 128
        ((1, 2784), (16, 256)),  # at least 16 CTAs
    ],
)
def test_multicast_all_gather_tuning(shard, tuning):
    assert attn_tp.multicast_all_gather_tuning(bf16(*shard), 4) == tuning


def test_all_gather_runs_multicast_or_unicast(sg):
    push = _built(sg)
    out, inp = bf16(28, 6144), bf16(7, 6144)
    assert push.all_gather(out, inp)
    ((name, *_, kw),) = _launches(sg)
    assert name == "all_gather" and kw == {
        "tuning": (148, 256),
        "wait_timeout_ns": WAIT_TIMEOUT_NS,
    }
    sg.log.clear()
    sg.multicast = False
    sg.comms.clear()  # one push per process in serving; a fresh process here
    push = _built(sg)
    assert push.all_gather(out, inp)
    ((name, *_, kw),) = _launches(sg)
    assert name == "all_gather_push" and kw == {
        "tuning": (16, 256),
        "wait_timeout_ns": WAIT_TIMEOUT_NS,
    }
    assert not push.all_gather(out, torch.zeros(7, 6144))


def test_all_gather_pushed_needs_multicast_and_a_slot(sg):
    push = _built(sg)
    assert not push.all_gather_pushed(torch.zeros(28, 2784))
    assert not push.all_gather_pushed(bf16(7, 6))  # 42 elements: not world shards
    assert not push.all_gather_pushed(bf16(4 * 200, 2784))  # > 1 MiB per shard
    assert _launches(sg) == []
    out = bf16(28, 2784)
    assert push.all_gather_pushed(out)
    ((name, _, _, args, kw),) = _launches(sg)
    assert name == "all_gather_pushed" and args[0] is out
    assert kw["tuning"] == attn_tp.multicast_all_gather_tuning(out[:7], 4)
    sg.multicast = False
    push = _built(sg)
    assert not push.all_gather_pushed(out)
    assert push.all_gather_push_target(7 * 2784 * 2) is None


def test_all_gather_push_target(sg):
    push = _built(sg)
    target = push.all_gather_push_target(7 * 2784 * 2)
    assert target == attn_tp.AllGatherPushTarget(
        mc_base=0xAB << 32,
        slot_bytes=SLOT,
        rank=1,
        world_size=WORLD,
        epoch_ptr=sg.lease._control.epoch.data_ptr(),
    )
    for nbytes in (0, SLOT + 16, 7 * 2784 * 2 + 8):
        assert push.all_gather_push_target(nbytes) is None


# fused reduce-scatter + add + RMSNorm ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shard_rows, width, sm100, launch",
    [
        (7, 6144, True, ((48, 256), 3)),  # at least 16 clusters
        (28, 6144, True, ((84, 256), 3)),
        (64, 6144, True, ((144, 256), 3)),  # at most 48 clusters
        (7, 6144, False, ((16, 512), 1)),
        (7, 4096, True, ((16, 512), 1)),
        (40, 4096, True, ((40, 512), 1)),
        (200, 2048, True, ((148, 512), 1)),
    ],
)
def test_fused_rs_norm_launch(shard_rows, width, sm100, launch):
    got = attn_tp.fused_rs_norm_launch(shard_rows=shard_rows, width=width, sm100=sm100)
    assert got == launch


def test_fused_rs_norm_fits(sg):
    norm = _RMSNorm(6144)
    fits = attn_tp.fused_rs_norm_fits
    assert fits(rows=28, width=6144, norm=norm, world=4)
    assert fits(rows=16, width=6144, norm=norm, world=4)  # 4 rows per rank
    assert not fits(rows=12, width=6144, norm=norm, world=4)  # 3 rows per rank
    assert not fits(rows=30, width=6144, norm=norm, world=4)  # not whole shards
    assert not fits(rows=28, width=4096, norm=norm, world=4)  # another width
    assert fits(rows=4 * 85, width=6144, norm=norm, world=4)
    assert not fits(rows=4 * 86, width=6144, norm=norm, world=4)  # > 1 MiB
    assert not fits(rows=28, width=6144, norm=_RMSNorm(6144, torch.float32), world=4)
    for attr, value in (
        ("variance_size_override", 128),
        ("cast_x_before_out_mul", True),
        ("fp32_residual", True),
        ("override_orig_dtype", BF16),
    ):
        other = _RMSNorm(6144)
        setattr(other, attr, value)
        assert not fits(rows=28, width=6144, norm=other, world=4), attr

    class Other(_RMSNorm):
        pass

    assert not fits(rows=28, width=6144, norm=Other(6144), world=4)


def test_fused_rs_norm_takes_group_or_shard_residual(sg):
    push = _built(sg)
    norm = _RMSNorm(6144, eps=1e-6)
    hidden = bf16(28, 6144)
    residual = torch.arange(28, dtype=BF16)[:, None].expand(28, 6144).contiguous()
    out, res = push.reduce_scatter_add_rmsnorm(hidden, residual, norm)
    # rank 1's rows of the group residual
    assert res.data_ptr() == residual[7:14].data_ptr() and out.shape == (7, 6144)
    ((name, world, comm, args, kw),) = _launches(sg)
    assert name == "reduce_scatter_add_rmsnorm"
    assert args[0] is hidden and args[1] is out and args[2] is res
    assert args[3] is norm.weight and args[4] == 1e-6
    assert kw == {"tuning": (48, 256), "cluster_size": 3}
    sg.log.clear()
    shard = bf16(7, 6144)
    out, res = push.reduce_scatter_add_rmsnorm(hidden, shard, norm)
    assert res is shard
    # declines
    assert push.reduce_scatter_add_rmsnorm(hidden, bf16(6, 6144), norm) is None
    assert push.reduce_scatter_add_rmsnorm(hidden, torch.zeros(7, 6144), norm) is None
    assert push.reduce_scatter_add_rmsnorm(bf16(4, 6144), bf16(1, 6144), norm) is None
    assert push.reduce_scatter_add_rmsnorm(torch.zeros(28, 6144), shard, norm) is None
    off = _built(sg, fused_rs_norm=False)
    assert off.reduce_scatter_add_rmsnorm(hidden, shard, norm) is None
    assert _launches(sg) == []


def test_fused_rs_norm_off_sm100_runs_one_cta_per_row(sg):
    sg.capability = (9, 0)
    push = _built(sg)
    push.reduce_scatter_add_rmsnorm(bf16(28, 6144), bf16(7, 6144), _RMSNorm(6144))
    ((*_, kw),) = _launches(sg)
    assert kw == {"tuning": (16, 512), "cluster_size": 1}


# the pushed o_proj output ----------------------------------------------------------------------------------------


def _oproj(sg, tactic=23):
    def launch(x, weight, placeholder, **kw):
        sg.log.append(("oproj_push", x, weight, placeholder, kw))

    return attn_tp.PushGemm(tactic=lambda m, n, k: tactic, launch=launch)


def test_oproj_push_sets_pending_and_the_fused_receive_clears_it(sg):
    push = _built(sg, oproj_push=_oproj(sg))
    norm = _RMSNorm(6144)
    x, w = bf16(28, 4096), bf16(6144, 4096)
    placeholder = push.projection_reduce_scatter_push(x, w, norm=norm)
    assert push.pending is placeholder and placeholder.shape == (28, 6144)
    ((name, gx, gw, gp, kw),) = _launches(sg)
    assert (name, gx, gw, gp) == ("oproj_push", x, w, placeholder)
    assert kw["tactic"] == 23 and kw["shard_rows"] == 7
    assert kw["owner_bases"] is push._owner_bases
    assert kw["phase_stride"] == WORLD * SLOT
    assert kw["epoch_ptr"] == push._epoch_ptr
    sg.log.clear()
    residual = bf16(7, 6144)
    out, res = push.reduce_scatter_add_rmsnorm(placeholder, residual, norm)
    assert push.pending is None and res is residual
    ((name, _, _, args, kw),) = _launches(sg)
    assert name == "reduce_scatter_add_rmsnorm_pushed"
    assert args[0] is out and args[1] is residual and args[2] is norm.weight
    assert kw == {"tuning": (48, 256)}


def test_pending_raise_rules(sg):
    push = _built(sg, oproj_push=_oproj(sg))
    norm = _RMSNorm(6144)
    placeholder = push.projection_reduce_scatter_push(
        bf16(28, 4096), bf16(6144, 4096), norm=norm
    )
    sg.log.clear()
    pending = "not received by the fused reduce-scatter"
    with pytest.raises(RuntimeError, match=pending):
        push.reduce_scatter(bf16(7, 6144), bf16(28, 6144))
    with pytest.raises(RuntimeError, match=pending):
        push.all_gather(bf16(28, 6144), bf16(7, 6144))
    with pytest.raises(RuntimeError, match=pending):
        push.all_gather_pushed(bf16(28, 2784))
    with pytest.raises(RuntimeError, match=pending):
        push.projection_reduce_scatter_push(bf16(28, 4096), bf16(6144, 4096), norm=norm)
    # a collective that declines before the check does not raise (as before the move)
    assert not push.reduce_scatter(bf16(7, 6144), torch.zeros(28, 6144))
    with pytest.raises(RuntimeError, match="got another input"):
        push.reduce_scatter_add_rmsnorm(bf16(28, 6144), bf16(7, 6144), norm)
    with pytest.raises(RuntimeError, match="declined a pushed o_proj output"):
        push.reduce_scatter_add_rmsnorm(placeholder, bf16(6, 6144), norm)
    assert push.pending is placeholder and _launches(sg) == []
    push.reduce_scatter_add_rmsnorm(placeholder, bf16(7, 6144), norm)
    assert push.pending is None
    assert push.reduce_scatter(bf16(7, 6144), bf16(28, 6144))


def test_oproj_push_declines_before_any_launch(sg):
    norm = _RMSNorm(6144)
    x, w = bf16(28, 4096), bf16(6144, 4096)
    assert _built(sg).projection_reduce_scatter_push(x, w, norm=norm) is None
    off = _built(sg, fused_rs_norm=False, oproj_push=_oproj(sg))
    assert off.projection_reduce_scatter_push(x, w, norm=norm) is None
    push = _built(sg, oproj_push=_oproj(sg))
    assert (
        push.projection_reduce_scatter_push(x, bf16(4096, 4096), norm=_RMSNorm(4096))
        is None
    )
    assert (
        push.projection_reduce_scatter_push(x, w, norm=_RMSNorm(6144, torch.float32))
        is None
    )
    assert (
        push.projection_reduce_scatter_push(bf16(12, 4096), w, norm=norm) is None
    )  # 3 rows per rank
    assert (
        push.projection_reduce_scatter_push(torch.zeros(28, 4096), w, norm=norm) is None
    )
    none = _built(sg, oproj_push=_oproj(sg, tactic=None))
    assert none.projection_reduce_scatter_push(x, w, norm=norm) is None
    sg.capability = (9, 0)
    hopper = _built(sg, oproj_push=_oproj(sg))
    assert hopper.projection_reduce_scatter_push(x, w, norm=norm) is None
    assert _launches(sg) == [] and push.pending is None


def test_oproj_push_asks_the_gemm_for_its_tactic(sg):
    asked = []

    def tactic(m, n, k):
        asked.append((m, n, k))
        return None if m == 16 else 21

    gemm = attn_tp.PushGemm(tactic=tactic, launch=_oproj(sg).launch)
    push = _built(sg, oproj_push=gemm)
    norm = _RMSNorm(6144)
    w = bf16(6144, 4096)
    assert push.projection_reduce_scatter_push(bf16(16, 4096), w, norm=norm) is None
    assert push.projection_reduce_scatter_push(bf16(28, 4096), w, norm=norm) is not None
    assert asked == [(16, 6144, 4096), (28, 6144, 4096)]
    ((*_, kw),) = _launches(sg)
    assert kw["tactic"] == 21


# the qkv_a push ------------------------------------------------------------------------------------------------


def _qkv_a(sg, tactic=(32, 8, 256, 11, 2)):
    def launch(x, weight, **kw):
        sg.log.append(("qkv_a_push", x, weight, kw))

    return attn_tp.PushGemm(tactic=lambda m, n, k: tactic, launch=launch)


def _norms(q=2048, k=512, k0=2048):
    return (
        attn_tp.SegmentNorm(col0=0, gamma=bf16(q), eps=1e-6),
        attn_tp.SegmentNorm(col0=k0, gamma=bf16(k), eps=1e-5),
    )


@pytest.mark.parametrize(
    "rows, width, tuning",
    [
        (28, 2784, (28, 352)),
        (200, 2784, (148, 352)),
        (28, 2624, (28, 352)),
        (4, 6144, (4, 512)),
    ],
)
def test_seg_norm_tuning(rows, width, tuning):
    assert attn_tp.seg_norm_tuning(rows, width) == tuning


def test_qkv_a_push_with_norms_and_early_pdl(sg):
    push = _built(sg, qkv_a_push=_qkv_a(sg), qkv_a_push_norms=True, early_pdl=True)
    x, w, norms = bf16(7, 6144), bf16(2784, 6144), _norms()
    pushed = push.projection_all_gather_pushed(x, w, norms)
    gemm, receive = _launches(sg)
    assert gemm[0] == "qkv_a_push" and gemm[1] is x and gemm[2] is w
    assert gemm[3] == dict(
        tactic=(32, 8, 256, 11, 2),
        mc_base=0xAB << 32,
        epoch_ptr=push._epoch_ptr,
        rank=1,
        world_size=WORLD,
        slot_bytes=SLOT,
    )
    name, _, _, args, kw = receive
    assert name == "all_gather_pushed_seg_rmsnorm"
    assert args[0] is pushed.gathered and pushed.gathered.shape == (28, 2784)
    q_out, k_out = pushed.normed
    assert args[1] is q_out and args[2] is k_out
    assert q_out.shape == (28, 2048) and k_out.shape == (28, 512)
    assert args[3] is norms[0].gamma and args[4] is norms[1].gamma
    assert kw == dict(
        q_eps=1e-6,
        k_eps=1e-5,
        q_col0=0,
        k_col0=2048,
        early_trigger=True,
        tuning=(28, 352),
    )


def test_qkv_a_push_receives_without_norms(sg):
    for flags, norms in (
        (dict(qkv_a_push_norms=False), _norms()),
        (dict(qkv_a_push_norms=True), None),
        # segments the receive cannot write: overlapping, unaligned, past the row
        (dict(qkv_a_push_norms=True), _norms(k0=2040)),
        (dict(qkv_a_push_norms=True), _norms(k=500)),
        (dict(qkv_a_push_norms=True), _norms(k0=2400)),
    ):
        push = _built(sg, qkv_a_push=_qkv_a(sg), **flags)
        pushed = push.projection_all_gather_pushed(
            bf16(7, 6144), bf16(2784, 6144), norms
        )
        gemm, receive = _launches(sg)
        assert receive[0] == "all_gather_pushed" and receive[3][0] is pushed.gathered
        assert pushed.normed is None
        sg.log.clear()


def test_qkv_a_push_declines_before_any_launch(sg):
    x, w = bf16(7, 6144), bf16(2784, 6144)
    assert _built(sg).projection_all_gather_pushed(x, w) is None
    push = _built(sg, qkv_a_push=_qkv_a(sg))
    assert push.projection_all_gather_pushed(x.t(), w) is None
    assert push.projection_all_gather_pushed(torch.zeros(7, 6144), w) is None
    assert push.projection_all_gather_pushed(bf16(7, 6144)[None], w) is None
    assert push.projection_all_gather_pushed(bf16(200, 6144), w) is None  # > 1 MiB
    none = _built(sg, qkv_a_push=_qkv_a(sg, tactic=None))
    assert none.projection_all_gather_pushed(x, w) is None
    sg.multicast = False
    unicast = _built(sg, qkv_a_push=_qkv_a(sg))
    assert unicast.projection_all_gather_pushed(x, w) is None
    sg.multicast, sg.capability = True, (9, 0)
    hopper = _built(sg, qkv_a_push=_qkv_a(sg))
    assert hopper.projection_all_gather_pushed(x, w) is None
    assert _launches(sg) == []


def test_qkv_a_segment_norms(sg):
    q, kv = _RMSNorm(2048, eps=1e-6), _RMSNorm(512, eps=1e-5)
    seg_q, seg_kv = attn_tp.qkv_a_segment_norms(q, kv, 2048)
    assert (seg_q.col0, seg_q.gamma, seg_q.eps) == (0, q.weight, 1e-6)
    assert (seg_kv.col0, seg_kv.gamma, seg_kv.eps) == (2048, kv.weight, 1e-5)
    assert attn_tp.qkv_a_segment_norms(q, _RMSNorm(512, torch.float32), 2048) is None


# SGLang's headers ----------------------------------------------------------------------------------------------


def _include_dir():
    sglang = pytest.importorskip("sglang")
    root = Path(sglang.__file__).resolve().parent / "kernels" / "jit" / "include"
    if not root.is_dir():
        pytest.skip(f"no SGLang JIT headers at {root}")
    return root


def test_sglang_headers_provide_what_the_kernels_use():
    root = _include_dir()
    text = CUH.read_text()
    for header, names in sp_push.SGLANG_HEADERS.items():
        assert f"#include <{header}>" in text or header in (
            "sgl_kernel/utils.h",
            "sgl_kernel/type.cuh",
        ), header
        source = (root / header).read_text()
        missing = [n for n in names if not re.search(rf"\b{re.escape(n)}\b", source)]
        assert not missing, (header, missing)
    included = set(re.findall(r"#include <(sgl_kernel/[^>]+)>", text))
    assert included <= set(sp_push.SGLANG_HEADERS)


@pytest.mark.parametrize(
    "push, sm100, tactic, target, want",
    [
        (True, True, True, True, True),
        (False, True, True, True, False),
        (True, False, True, True, False),
        (True, True, False, True, False),
        (True, True, True, False, False),
    ],
)
def test_the_qkv_a_push_applies_as_its_launch_decides(
    push, sm100, tactic, target, want
):
    from sgl_nvidia_mega.glm5_3.dp.attn_tp import AttnTpPush, PushGemm

    seen = []
    p = AttnTpPush.__new__(AttnTpPush)
    p._qkv_a_push = (
        PushGemm(
            tactic=lambda m, n, k: seen.append((m, n, k)) or ((1,) if tactic else None),
            launch=None,
        )
        if push
        else None
    )
    p.sm100 = sm100
    p.all_gather_push_target = lambda nbytes: (
        seen.append(nbytes) or (object() if target else None)
    )
    assert p.qkv_a_push_applies(8, 2784, 6144) is want
    if push and sm100:
        assert seen[0] == (8, 2784, 6144)
        if tactic:
            assert seen[1] == 8 * 2784 * 2
