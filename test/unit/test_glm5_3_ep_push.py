# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The push all-to-all of the GLM-5.3 expert-parallel MoE (glm5_3/sm103/ep), on CPU.

SGLang's JIT loader and symmetric buffer are faked: nothing compiles or touches a GPU.

- the transport refuses what the kernels are not built for (EP 2-32, top-k 8, hidden a
  multiple of 256, experts divisible by EP, at least one row);
- its inbox is one symmetric allocation of the dispatch inbox (two phases of every
  source's NVFP4 records, laid out as ``push_a2a.cuh``'s ``Layout``) and then the combine
  inbox (two phases of BF16 rows), and its peer tables hold every rank's inbox bases;
- ``build`` compiles the one JIT module of the transport's EP size and hidden size, the
  constructor compiles nothing, and every launcher finds that module cached;
- each transport method reaches its ``push_a2a.cuh`` entry point with the counter,
  peers, rank, rows, inbox capacity and experts per rank in the entry point's parameter
  order, and a routed dispatch's combine re-arms this rank's dispatch inbox once;
- ``dispatch`` refuses a call without NVFP4 scales.
"""

import importlib
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

EP = "sgl_nvidia_mega.glm5_3.sm103.ep"
TRANSPORT = "sgl_nvidia_mega.glm5_3.dp.transport"
CUH = (
    Path(__file__).resolve().parents[2] / "sgl_nvidia_mega/glm5_3/sm103/ep/push_a2a.cuh"
)
HIDDEN = 256
WORLD = 4
EXPERTS = 16
RANK = 2
M_CAP = 4
# the fake symmetric allocation's base address on rank r
BASE = 1 << 32


def _signature(name: str) -> list:
    """Parameter names of ``MoeA2APushKernel::<name>`` in push_a2a.cuh."""
    text = CUH.read_text()
    match = re.search(rf"static void {name}\(([^)]*)\)\s*\{{", text)
    assert match, name
    return [p.split()[-1] for p in match.group(1).split(",")]


class _Jit:
    """A loaded JIT module: each call records (entry point, positional args)."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *args: self.calls.append((name, args))


@pytest.fixture
def ep(monkeypatch):
    """push_a2a and transport imported against fake SGLang JIT utils and symmetric
    buffer; ``loads`` records the load_jit requests, ``buffers`` the allocations and
    ``jit.calls`` the launches."""
    state = SimpleNamespace(loads=[], buffers=[], jit=_Jit(), world=WORLD)
    utils = ModuleType("sglang.kernels.jit.utils")

    def cache_once(fn):
        done = {}

        def wrapper(*args, **kwargs):
            key = (args, tuple(sorted(kwargs.items())))
            if key not in done:
                done[key] = fn(*args, **kwargs)
            return done[key]

        return wrapper

    def load_jit(*args, **kwargs):
        state.loads.append((args, kwargs))
        return state.jit

    class _CppArgs(list):
        def __str__(self):
            return ", ".join(self)

    def make_cpp_args(*args):
        return _CppArgs(
            ("true" if v else "false") if isinstance(v, bool) else str(v) for v in args
        )

    utils.cache_once = cache_once
    utils.load_jit = load_jit
    utils.make_cpp_args = make_cpp_args
    utils.is_arch_support_pdl = lambda: True
    monkeypatch.setitem(sys.modules, utils.__name__, utils)

    symm = ModuleType("sglang.srt.distributed.device_communicators.symm_workspace")

    class SymmetricBuffer:
        def __init__(self, group, device, nbytes):
            state.buffers.append((group, device, nbytes))
            self.slabs = [
                SimpleNamespace(data_ptr=lambda r=r: BASE * (r + 1))
                for r in range(state.world)
            ]

    symm.SymmetricBuffer = SymmetricBuffer
    monkeypatch.setitem(sys.modules, symm.__name__, symm)

    modules = (f"{EP}.push_a2a", TRANSPORT)
    for name in modules:
        monkeypatch.delitem(sys.modules, name, raising=False)
    state.push_a2a = importlib.import_module(modules[0])
    state.transport = importlib.import_module(TRANSPORT)
    monkeypatch.setattr(state.push_a2a, "_num_sms", lambda device: 148)
    yield state
    # drop the modules bound to the fakes
    for name in modules:
        sys.modules.pop(name, None)
        package, _, attr = name.rpartition(".")
        if hasattr(sys.modules.get(package), attr):
            delattr(sys.modules[package], attr)


def _coordinator(world=WORLD, rank=RANK):
    return SimpleNamespace(
        world_size=world,
        rank_in_group=rank,
        cpu_group=object(),
        device=torch.device("cpu"),
    )


def _transport(ep, coordinator=None, **over):
    args = dict(hidden_size=HIDDEN, num_experts=EXPERTS, top_k=8, max_tokens=M_CAP)
    args.update(over)
    return ep.transport.PushA2ATransport(coordinator or _coordinator(), **args)


@pytest.mark.parametrize(
    "world, over, why",
    [
        (1, {}, "EP 2-32"),
        (33, {}, "EP 2-32"),
        (WORLD, dict(top_k=6), "top-k 8"),
        (WORLD, dict(hidden_size=HIDDEN + 128), "hidden a multiple of 256"),
        (WORLD, dict(num_experts=EXPERTS + 2), "experts divisible by EP"),
        (WORLD, dict(max_tokens=0), "max_tokens must be >= 1"),
    ],
)
def test_the_transport_refuses_what_the_kernels_are_not_built_for(ep, world, over, why):
    with pytest.raises(ValueError, match=why):
        _transport(ep, _coordinator(world=world, rank=0), **over)
    assert ep.buffers == [] and ep.loads == []


@pytest.mark.parametrize("hidden, world, m_cap", [(6144, 8, 16), (256, 32, 1)])
def test_the_inbox_sizes_follow_the_record_layout(ep, hidden, world, m_cap):
    push = ep.push_a2a
    # push_a2a.cuh's Layout<kHidden, 8, true>: 4 header vectors of 16 B, then the
    # NVFP4 row (hidden / 2 B) and its E4M3 scales (hidden / 16 B)
    assert "static constexpr uint32_t kHeaderVecs = 4;" in CUH.read_text()
    record = 4 * 16 + hidden // 2 + hidden // 16
    assert push.record_bytes(hidden) == record and record % 16 == 0
    # two phases of world sources x m_cap slots; the combine holds BF16 rows
    dispatch = 2 * world * m_cap * record
    combine = 2 * world * m_cap * hidden * 2
    assert push.dispatch_inbox_bytes(world, m_cap, hidden) == dispatch
    assert push.combine_inbox_bytes(world, m_cap, hidden) == combine

    ep.world = world
    coordinator = _coordinator(world=world, rank=world - 1)
    t = _transport(
        ep, coordinator, hidden_size=hidden, num_experts=8 * world, max_tokens=m_cap
    )
    assert ep.buffers == [
        (coordinator.cpu_group, coordinator.device, dispatch + combine)
    ]
    bases = [BASE * (r + 1) for r in range(world)]
    assert t._dispatch_peers.dtype == torch.int64
    assert t._dispatch_peers.device.type == "cpu"
    assert t._dispatch_peers.tolist() == bases
    assert t._combine_peers.dtype == torch.int64
    assert t._combine_peers.device.type == "cpu"
    assert t._combine_peers.tolist() == [b + dispatch for b in bases]
    assert t._own_dispatch_inbox == bases[world - 1]
    assert t._counter.dtype == torch.int64 and t._counter.tolist() == [0]
    assert t.experts_per_rank == 8 and t.local_expert_offset == 8 * (world - 1)


def test_takes_rows_up_to_the_inbox_capacity(ep):
    t = _transport(ep)
    assert [t.takes(m) for m in range(M_CAP + 2)] == [False] + [True] * M_CAP + [False]


def test_build_compiles_the_one_module_the_launchers_reuse(ep):
    t = _transport(ep)
    assert ep.loads == []
    t.build()
    assert len(ep.loads) == 1
    args, kwargs = ep.loads[0]
    assert args == ("sgl_nvidia_mega_glm5_3", "moe_a2a_push", "4", "256", "8", "true")
    assert kwargs["cuda_files"] == [str(CUH)] and CUH.is_file()
    assert kwargs["extra_cuda_cflags"] == ["-O3"]
    cls = "MoeA2APushKernel<4, 256, 8, true>"
    names = [
        "dispatch",
        "dispatch_quant",
        "dispatch_route",
        "dispatch_quant_route",
        "combine",
        "finalize_combine",
    ]
    assert kwargs["cuda_wrappers"] == [(n, f"{cls}::{n}") for n in names]
    for name in names:
        _signature(name)
    _run_every_method(t)
    assert len(ep.loads) == 1


def _tensors(n=2, rows_per_src=3):
    rows = WORLD * rows_per_src
    return SimpleNamespace(
        x_fp4=torch.zeros((n, HIDDEN // 2), dtype=torch.uint8),
        x_sf=torch.zeros((n, HIDDEN // 16), dtype=torch.uint8),
        x_bf16=torch.zeros((n, HIDDEN), dtype=torch.bfloat16),
        scale=torch.ones((1,), dtype=torch.float32),
        ids=torch.zeros((n, 8), dtype=torch.int32),
        weights=torch.zeros((n, 8), dtype=torch.float32),
        moe_out=torch.zeros((rows, HIDDEN), dtype=torch.bfloat16),
        ids_recv=torch.zeros((rows, 8), dtype=torch.int32),
        row_map=torch.zeros((rows, 8), dtype=torch.int32),
        scales=torch.zeros((rows, 8), dtype=torch.float32),
        expert_rows=torch.zeros((rows * 8, HIDDEN), dtype=torch.bfloat16),
        addend=torch.zeros((n, HIDDEN), dtype=torch.bfloat16),
        rows_per_src=rows_per_src,
    )


def _run_every_method(t, v=None):
    v = v or _tensors()
    m = v.rows_per_src
    t.dispatch(v.x_fp4, v.x_sf, v.ids, v.weights, m)
    t.combine(v.moe_out, v.ids_recv, v.ids, m)
    t.dispatch_quant(v.x_bf16, v.scale, v.ids, v.weights, m, early=True)
    t.finalize_combine(
        expert_rows=v.expert_rows,
        row_map=v.row_map,
        scales=v.scales,
        expanded=True,
        ids_recv=v.ids_recv,
        topk_ids=v.ids,
        rows_per_src=m,
        addend=v.addend,
        routing_ready=True,
    )
    t.dispatch_route(v.x_fp4, v.x_sf, v.ids, v.weights, m, tile_size=8)
    t.combine(v.moe_out, v.ids_recv, v.ids, m)
    t.dispatch_quant_route(
        v.x_bf16, v.scale, v.ids, v.weights, m, early=False, tile_size=16
    )
    t.finalize_combine(
        expert_rows=v.expert_rows,
        row_map=v.row_map,
        scales=v.scales,
        expanded=False,
        ids_recv=v.ids_recv,
        topk_ids=v.ids,
        rows_per_src=m,
    )
    return v


def test_each_method_reaches_its_entry_point_with_the_transport_state(ep):
    t = _transport(ep)
    v = _run_every_method(t)
    m = v.rows_per_src
    rows = WORLD * m
    dispatch_bytes = ep.push_a2a.dispatch_inbox_bytes(WORLD, M_CAP, HIDDEN)
    common = dict(
        rank=RANK, rows_per_src=m, m_cap=M_CAP, experts_per_rank=EXPERTS // WORLD
    )
    expected = [
        ("dispatch", dict(common, num_blocks=64)),
        ("combine", dict(common, num_blocks=64, rearm_inbox=0)),
        ("dispatch_quant", dict(common, num_blocks=64, early=True)),
        (
            "finalize_combine",
            dict(
                common,
                num_blocks=148,
                expanded=True,
                add_out=True,
                routing_ready=True,
                rearm_inbox=0,
            ),
        ),
        ("dispatch_route", dict(common, num_blocks=64, tile_log2=3)),
        # the routed dispatch kept its headers: this rank's dispatch inbox, once
        ("combine", dict(common, num_blocks=64, rearm_inbox=BASE * (RANK + 1))),
        (
            "dispatch_quant_route",
            dict(common, num_blocks=64, early=False, tile_log2=4),
        ),
        (
            "finalize_combine",
            dict(
                common,
                num_blocks=148,
                expanded=False,
                add_out=False,
                routing_ready=False,
                rearm_inbox=BASE * (RANK + 1),
            ),
        ),
    ]
    assert [name for name, _ in ep.jit.calls] == [name for name, _ in expected]
    for (name, args), (_, values) in zip(ep.jit.calls, expected):
        params = _signature(name)
        assert len(args) == len(params), name
        got = dict(zip(params, args))
        assert got["counter"] is t._counter, name
        peers = t._combine_peers if "combine" in name else t._dispatch_peers
        assert got["peers"] is peers, name
        for key, value in values.items():
            assert got[key] == value, (name, key)
        # outputs over every source's rows
        if name.startswith("dispatch"):
            assert got["x_out"].shape == (rows, HIDDEN // 2), name
            assert got["x_sf_out"].shape == (rows, HIDDEN // 16), name
            assert got["ids_out"].shape == (rows, 8), name
            assert got["weights_out"].shape == (rows, 8), name
        if name.endswith("route"):
            assert got["e2p"].shape == (rows, 8), name
    assert t._headers_kept is False


def test_dispatch_needs_nvfp4_scales(ep):
    t = _transport(ep)
    v = _tensors()
    with pytest.raises(RuntimeError, match="NVFP4 records only"):
        t.dispatch(v.x_bf16, None, v.ids, v.weights, v.rows_per_src)
    assert ep.jit.calls == [] and ep.loads == []


def test_rank_zero_logs_the_inbox_and_the_first_dispatch(ep, caplog):
    logger = ep.transport.logger.name
    with caplog.at_level("INFO", logger=logger):
        _run_every_method(_transport(ep, _coordinator(rank=RANK)))
    assert caplog.records == []
    with caplog.at_level("INFO", logger=logger):
        _run_every_method(_transport(ep, _coordinator(rank=0)))
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 2, lines
    assert all(
        line.startswith("NVIDIA megakernel: GLM-5.3 push all-to-all") for line in lines
    )
    assert "symmetric inbox" in lines[0] and "engaged (3 rows per source" in lines[1]
