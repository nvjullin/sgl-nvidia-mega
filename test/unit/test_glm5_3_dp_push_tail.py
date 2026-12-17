# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The fused push MoE tail (glm5_3/dp/push_tail.py), on CPU with FlashInfer faked by a
package on disk whose CuTe DSL MoE body has FlashInfer's call structure (moe_sort by
keyword through its module, moe_unpermute imported per call up to 0.7.7, or imported once
by the module with a launch hint from 0.7.8):

- inside the block the finalize runs the transport's fused finalize + combine once,
  with the expert body's routing, and the stock names come back after the block, also
  when the expert body raises;
- AutoTuner trials keep FlashInfer's moe_sort and finalize (with its launch hint), learn
  no tile, take no routing and leave the shared add to the caller;
- the shared fold passes the shared output to the kernel and reports it; a shared
  output on another stream joins right after moe_sort (before the tail without a
  moe_sort hook), and the fold reports the join (SGLang then does not wait again);
- the routed dispatch's routing stands in for moe_sort only in the call it was written
  for; moe_sort calls record their tile per receive-row count;
- the push dispatch is routed only at a learned tile;
- the hookability checks name what a FlashInfer without the hook points lacks.
"""

import importlib
import logging
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3.dp import push_tail
from sgl_nvidia_mega.glm5_3.dp.push_tail import (
    PushRoute,
    PushTail,
    SharedFold,
    fused_push_tail,
    hook_reason,
    push_dispatch,
    route_hook_reason,
)

_FINALIZE = """
import flashinfer


def moe_unpermute(
    permuted_input,
    output,
    expanded_idx_to_permuted_idx,
    topk_scales,
    num_tokens,
    top_k,
    enable_pdl=False,
    input_is_expanded=False,
):
    flashinfer.LOG.append("stock finalize")
"""

# moe_unpermute with a parameter the replacement finalize does not take
_FINALIZE_WIDER = _FINALIZE.replace(
    "input_is_expanded=False,", "input_is_expanded=False,\n    scale_out=None,"
)

# FlashInfer 0.7.8's moe_unpermute: a trailing launch hint for its own kernel
_FINALIZE_HINTED = _FINALIZE.replace(
    "input_is_expanded=False,",
    "input_is_expanded=False,\n    expected_active_slots=None,",
).replace(
    'flashinfer.LOG.append("stock finalize")',
    'flashinfer.LOG.append(f"stock finalize slots={expected_active_slots}")',
)

_SORT = """
import flashinfer


def moe_sort(
    token_selected_experts,
    token_final_scales,
    num_experts,
    top_k,
    local_expert_offset=0,
    num_local_experts=None,
    tile_tokens_dim=128,
    enable_pdl=False,
    out_tile_idx_to_expert_idx=None,
):
    flashinfer.LOG.append(f"sort(tile={tile_tokens_dim})")
    return tuple(f"sort{i}" for i in range(6))
"""

_CORE = """
import flashinfer

from .moe_utils import moe_sort


def _moe_core_impl(
    x,
    token_selected_experts,
    token_final_scales,
    *,
    num_experts,
    top_k,
    num_local_experts,
    local_expert_offset=0,
    tile_size=128,
    moe_sort_buffers=None,
    swap_ab=True,
    use_fused_finalize=False,
):
    moe_sort_kwargs = moe_sort_buffers or {}
    (
        tile_idx_to_expert_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=local_expert_offset,
        num_local_experts=num_local_experts,
        tile_tokens_dim=tile_size,
        enable_pdl=True,
        **moe_sort_kwargs,
    )
    flashinfer.LOG.append("gemms")
    moe_output = x.new_zeros(x.shape)
    if not use_fused_finalize:
        from .blackwell.moe_finalize import moe_unpermute

        moe_unpermute(
            permuted_input=x,
            output=moe_output,
            expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
            topk_scales=token_final_scales,
            num_tokens=token_selected_experts.shape[0],
            top_k=top_k,
            input_is_expanded=not swap_ab,
            enable_pdl=True,
        )
    return moe_output
"""

# FlashInfer 0.7.8's layout: moe_unpermute imported once by the module (the hook replaces the
# module's name) and called with the launch hint
_CORE_MODULE_FINALIZE = (
    _CORE.replace(
        "from .moe_utils import moe_sort",
        "from .blackwell.moe_finalize import moe_unpermute\nfrom .moe_utils import moe_sort",
    )
    .replace("        from .blackwell.moe_finalize import moe_unpermute\n", "")
    .replace(
        "            enable_pdl=True,\n        )",
        "            enable_pdl=True,\n            expected_active_slots=2,\n        )",
    )
)

# moe_unpermute called through moe_finalize's module object: neither layout the hook knows
_CORE_FOREIGN_FINALIZE = _CORE.replace(
    "        from .blackwell.moe_finalize import moe_unpermute\n",
    "        from .blackwell import moe_finalize\n",
).replace("        moe_unpermute(", "        moe_finalize.moe_unpermute(")

# the FlashInfer layouts the hook replaces moe_unpermute in, and the stock finalize's log line
_LAYOUTS = {
    "per-call import": (dict(), "stock finalize"),
    "module import": (
        dict(core=_CORE_MODULE_FINALIZE, finalize=_FINALIZE_HINTED),
        "stock finalize slots=2",
    ),
}

# moe_sort called through its own module: a hook on this module's name never runs
_CORE_FOREIGN_SORT = _CORE.replace(
    "from .moe_utils import moe_sort", "from . import moe_utils"
).replace(") = moe_sort(", ") = moe_utils.moe_sort(")

_TUNER = """
class _Tuner:
    is_tuning_mode = False


_TUNER = _Tuner()


class AutoTuner:
    @staticmethod
    def get():
        return _TUNER
"""

_FILES = {
    "flashinfer/__init__.py": "LOG = []\n",
    "flashinfer/autotuner.py": _TUNER,
    "flashinfer/fused_moe/__init__.py": "",
    "flashinfer/fused_moe/cute_dsl/__init__.py": "",
    "flashinfer/fused_moe/cute_dsl/moe_utils.py": _SORT,
    "flashinfer/fused_moe/cute_dsl/blackwell/__init__.py": "",
}


def _flashinfer_modules():
    return [m for m in sys.modules if m == "flashinfer" or m.startswith("flashinfer.")]


@pytest.fixture
def fi(tmp_path, monkeypatch):
    """Installs a fake FlashInfer package (``core``: the CuTe DSL MoE module's source,
    ``finalize``: moe_finalize's) and returns its modules; the real one, if any, is
    restored after the test."""
    for name in _flashinfer_modules():
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    push_tail._sort_hookable.cache_clear()
    push_tail._finalize_owner.cache_clear()
    push_tail._log_once.cache_clear()

    def install(core=_CORE, finalize=_FINALIZE):
        files = dict(_FILES)
        files["flashinfer/fused_moe/cute_dsl/fused_moe.py"] = core
        files["flashinfer/fused_moe/cute_dsl/blackwell/moe_finalize.py"] = finalize
        for rel, source in files.items():
            path = tmp_path / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(source))
        importlib.invalidate_caches()
        root = importlib.import_module("flashinfer")
        return SimpleNamespace(
            log=root.LOG,
            tuner=importlib.import_module("flashinfer.autotuner")._TUNER,
            core=importlib.import_module("flashinfer.fused_moe.cute_dsl.fused_moe"),
            finalize=importlib.import_module(
                "flashinfer.fused_moe.cute_dsl.blackwell.moe_finalize"
            ),
        )

    yield install
    for name in _flashinfer_modules():
        del sys.modules[name]
    push_tail._sort_hookable.cache_clear()
    push_tail._finalize_owner.cache_clear()
    push_tail._log_once.cache_clear()


@pytest.fixture
def stream(monkeypatch):
    """torch.cuda.current_stream, faked: each wait appends 'join <event>' to the log
    set on it."""
    fake = SimpleNamespace(log=None)
    fake.wait_event = lambda event: fake.log.append(f"join {event}")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: fake)
    return fake


WORLD, ROWS, EXPERTS_PER_RANK = 4, 2, 64


class _Transport:
    """PushA2ATransport's surface the tail and the dispatch call; each call is logged."""

    def __init__(self, log, *, rank=1):
        self.log, self.rank, self.world_size = log, rank, WORLD
        self.experts_per_rank = EXPERTS_PER_RANK
        self.local_expert_offset = rank * EXPERTS_PER_RANK
        self.route_tiles = {}
        self.calls = []

    def finalize_combine(self, **kwargs):
        self.log.append("tail")
        self.calls.append(kwargs)
        if kwargs["addend"] is not None:
            return kwargs["addend"]
        return torch.full((kwargs["topk_ids"].shape[0], 4), 7.0)

    def _record(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        out = ("x_recv", "sf_recv", "ids_recv", "w_recv")
        return out + (("r0", "r1", "r2", "r3", "r4", "r5"),) if "route" in name else out

    def dispatch(self, *args):
        return self._record("dispatch", *args)

    def dispatch_route(self, *args, **kwargs):
        return self._record("dispatch_route", *args, **kwargs)

    def dispatch_quant(self, *args, **kwargs):
        return self._record("dispatch_quant", *args, **kwargs)

    def dispatch_quant_route(self, *args, **kwargs):
        return self._record("dispatch_quant_route", *args, **kwargs)


def _ids(rows=WORLD * ROWS):
    return torch.zeros((rows, 8), dtype=torch.int32)


def _tail(transport, ids_recv=None, **kwargs):
    return PushTail(
        transport=transport,
        ids_recv=_ids() if ids_recv is None else ids_recv,
        topk_ids=torch.zeros((ROWS, 8), dtype=torch.int32),
        rows_per_src=ROWS,
        **kwargs,
    )


def _route(tile=64):
    return PushRoute(tile=tile, outputs=("r0", "r1", "r2", "r3", "r4", "r5"))


def _body(mods, tail, *, ids=None, tile=128, offset=None, num_local=None, **kwargs):
    """One CuTe DSL MoE expert body (as CuteDslMoEWrapper.run runs it) on ``tail``'s receive."""
    ids = tail.ids_recv if ids is None else ids
    return mods.core._moe_core_impl(
        torch.zeros((ids.shape[0], 4)),
        ids,
        torch.ones((ids.shape[0], 8)),
        num_experts=WORLD * EXPERTS_PER_RANK,
        top_k=8,
        num_local_experts=EXPERTS_PER_RANK if num_local is None else num_local,
        local_expert_offset=(
            tail.transport.local_expert_offset if offset is None else offset
        ),
        tile_size=tile,
        **kwargs,
    )


def _stock(mods):
    """The names the hook replaces: moe_finalize's moe_unpermute, the MoE module's (when it
    imports one) and its moe_sort."""
    return (
        mods.finalize.moe_unpermute,
        vars(mods.core).get("moe_unpermute"),
        mods.core.moe_sort,
    )


def _finalize_name(mods):
    """The moe_unpermute the CuTe DSL MoE calls (the MoE module's when it imports one)."""
    return vars(mods.core).get("moe_unpermute", mods.finalize.moe_unpermute)


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_a_push_call_finalizes_and_combines_once_in_the_fused_kernel(fi, layout):
    mods = fi(**_LAYOUTS[layout][0])
    transport = _Transport(mods.log)
    tail = _tail(transport)
    stock = _stock(mods)
    stock_finalize = _finalize_name(mods)
    with fused_push_tail(tail) as result:
        # no shared stream to join and no routing: moe_sort is not hooked
        assert mods.core.moe_sort is stock[2]
        assert _finalize_name(mods) is not stock_finalize
        _body(mods, tail)
    assert _stock(mods) == stock
    assert mods.log == ["sort(tile=128)", "gemms", "tail"]
    (kwargs,) = transport.calls
    assert kwargs["row_map"] == "sort2"
    assert kwargs["expanded"] is False  # swap-AB GEMM2 rows are permuted
    assert kwargs["ids_recv"] is tail.ids_recv and kwargs["topk_ids"] is tail.topk_ids
    assert kwargs["rows_per_src"] == ROWS and kwargs["addend"] is None
    assert kwargs["routing_ready"] is True
    assert kwargs["expert_rows"].shape == (WORLD * ROWS, 4)
    assert kwargs["scales"].shape == (WORLD * ROWS, 8)
    assert result.out is not None and result.out.shape == (ROWS, 4)
    assert not result.routed


def test_the_finalize_passes_expanded_rows_through(fi):
    mods = fi()
    transport = _Transport(mods.log)
    tail = _tail(transport)
    with fused_push_tail(tail):
        _body(mods, tail, swap_ab=False)
    assert transport.calls[0]["expanded"] is True


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_tuning_trials_keep_flashinfer_sort_and_finalize(fi, stream, caplog, layout):
    """Tuning runs the expert body many times after one dispatch: none of them may
    combine, take the routing, learn a tile or join; the caller adds the shared output.
    The stock finalize gets FlashInfer's launch hint back where FlashInfer passes one."""
    files, stock_line = _LAYOUTS[layout]
    mods = fi(**files)
    mods.tuner.is_tuning_mode = True
    stream.log = mods.log
    transport = _Transport(mods.log)
    fold = SharedFold(addend=torch.ones((ROWS, 4)), ready="ev")
    tail = _tail(transport, shared=fold, route=_route(64), learn_route=True)
    stock = _stock(mods)
    with caplog.at_level(logging.WARNING), fused_push_tail(tail) as result:
        _body(mods, tail, tile=64)
        _body(mods, tail, tile=64)
    assert mods.log == ["sort(tile=64)", "gemms", stock_line] * 2
    assert result.out is None and not result.routed and not fold.done
    assert not fold.joined
    assert transport.calls == [] and transport.route_tiles == {}
    assert "went unused" not in caplog.text
    assert _stock(mods) == stock


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("hook_sort", [False, True])
def test_the_stock_names_come_back_when_the_expert_body_raises(
    fi, stream, hook_sort, layout
):
    mods = fi(**_LAYOUTS[layout][0])
    stream.log = mods.log
    stock = _stock(mods)
    extra = dict(route=_route(), learn_route=True) if hook_sort else {}
    tail = _tail(_Transport(mods.log), **extra)
    with pytest.raises(RuntimeError, match="expert body failed"):
        with fused_push_tail(tail):
            assert (mods.core.moe_sort is not stock[2]) is hook_sort
            raise RuntimeError("expert body failed")
    assert _stock(mods) == stock


def test_a_call_without_the_flashinfer_finalize_leaves_the_combine_to_the_caller(
    fi, caplog
):
    """FlashInfer's fused finalize never calls moe_unpermute: the caller combines."""
    mods = fi()
    transport = _Transport(mods.log)
    tail = _tail(transport)
    stock = _stock(mods)
    with caplog.at_level(logging.WARNING), fused_push_tail(tail) as result:
        _body(mods, tail, use_fused_finalize=True)
    assert result.out is None and transport.calls == []
    assert mods.log == ["sort(tile=128)", "gemms"]
    assert "push combine runs as its own kernel" in caplog.text
    assert _stock(mods) == stock


def test_a_second_finalize_in_one_call_raises(fi):
    mods = fi()
    tail = _tail(_Transport(mods.log))
    stock = _stock(mods)
    with pytest.raises(RuntimeError, match="finalized twice"):
        with fused_push_tail(tail):
            _body(mods, tail)
            _body(mods, tail)
    assert _stock(mods) == stock


def test_a_finalize_over_another_row_count_raises(fi):
    mods = fi()
    tail = _tail(_Transport(mods.log))
    with pytest.raises(RuntimeError, match="push receive has 8"):
        with fused_push_tail(tail):
            _body(mods, tail, ids=_ids(12))


def test_the_shared_fold_goes_to_the_kernel_and_is_reported(fi):
    """The caller skips its shared add exactly when the fold is done: a call whose tail
    ran must hand the addend to the kernel and report it, or it would be added twice."""
    mods = fi()
    transport = _Transport(mods.log)
    fold = SharedFold(addend=torch.ones((ROWS, 4)))
    tail = _tail(transport, shared=fold)
    stock_sort = mods.core.moe_sort
    with fused_push_tail(tail) as result:
        assert mods.core.moe_sort is stock_sort  # same stream: nothing to join
        _body(mods, tail)
    assert transport.calls[0]["addend"] is fold.addend
    assert result.out is fold.addend and fold.done


def test_the_shared_stream_joins_once_right_after_moe_sort(fi, stream):
    """A join right before the tail would cost the tail its PDL edge from GEMM2."""
    mods = fi()
    stream.log = mods.log
    fold = SharedFold(addend=torch.ones((ROWS, 4)), ready="ev")
    tail = _tail(_Transport(mods.log), shared=fold)
    with fused_push_tail(tail):
        _body(mods, tail)
    assert mods.log == ["sort(tile=128)", "join ev", "gemms", "tail"]
    assert fold.done and fold.joined


def test_without_a_moe_sort_hook_the_shared_stream_joins_before_the_tail(
    fi, stream, caplog
):
    mods = fi(core=_CORE_FOREIGN_SORT)
    stream.log = mods.log
    fold = SharedFold(addend=torch.ones((ROWS, 4)), ready="ev")
    tail = _tail(_Transport(mods.log), shared=fold)
    with caplog.at_level(logging.WARNING), fused_push_tail(tail):
        _body(mods, tail)
    assert mods.log == ["sort(tile=128)", "gemms", "join ev", "tail"]
    assert fold.done and fold.joined
    assert "loses its PDL edge" in caplog.text


@pytest.mark.parametrize(
    "case, body",
    [
        ("taken", {}),
        ("another tile", {"tile": 128}),
        ("other ids", {"ids": "clone"}),
        ("another expert offset", {"offset": 0}),
        ("another expert count", {"num_local": 32}),
        (
            "preallocated buffers",
            {"moe_sort_buffers": {"out_tile_idx_to_expert_idx": 0}},
        ),
    ],
)
def test_the_expert_body_takes_the_routing_only_where_it_was_written(
    fi, caplog, case, body
):
    mods = fi()
    transport = _Transport(mods.log)
    tail = _tail(transport, route=_route(64), learn_route=True)
    if body.get("ids") == "clone":
        body = dict(body, ids=tail.ids_recv.clone())
    body = {"tile": 64, **body}
    with caplog.at_level(logging.WARNING), fused_push_tail(tail) as result:
        _body(mods, tail, **body)
    taken = case == "taken"
    assert result.routed is taken
    assert transport.calls[0]["row_map"] == ("r2" if taken else "sort2")
    assert mods.log == ([] if taken else [f"sort(tile={body['tile']})"]) + [
        "gemms",
        "tail",
    ]
    assert transport.route_tiles == {WORLD * ROWS: body["tile"]}
    assert ("went unused" in caplog.text) is not taken


def test_the_routing_stands_in_for_one_moe_sort_call(fi):
    mods = fi()
    transport = _Transport(mods.log)
    tail = _tail(transport, route=_route(64))
    kwargs = dict(
        token_selected_experts=tail.ids_recv,
        token_final_scales=torch.ones((WORLD * ROWS, 8)),
        num_experts=WORLD * EXPERTS_PER_RANK,
        top_k=8,
        local_expert_offset=transport.local_expert_offset,
        num_local_experts=EXPERTS_PER_RANK,
        tile_tokens_dim=64,
        enable_pdl=True,
    )
    with fused_push_tail(tail) as result:
        first = mods.core.moe_sort(**kwargs)
        second = mods.core.moe_sort(**kwargs)
        positional = mods.core.moe_sort(*kwargs.values())
    assert first == _route().outputs and result.routed
    assert second == positional == tuple(f"sort{i}" for i in range(6))
    # route learning is off: no tile recorded
    assert transport.route_tiles == {}


def test_moe_sort_calls_record_their_tile_per_receive_row_count(fi):
    mods = fi()
    transport = _Transport(mods.log)
    for rows, tile in ((8, 64), (16, 32), (8, 128)):
        tail = _tail(transport, ids_recv=_ids(rows), learn_route=True)
        with fused_push_tail(tail):
            _body(mods, tail, tile=tile)
    assert transport.route_tiles == {8: 128, 16: 32}
    # without learning or a routed dispatch moe_sort is not hooked
    stock_sort = mods.core.moe_sort
    with fused_push_tail(_tail(transport)):
        assert mods.core.moe_sort is stock_sort


@pytest.mark.parametrize("quant", [False, True])
@pytest.mark.parametrize(
    "route, tiles, routed",
    [
        (False, {WORLD * ROWS: 64}, False),
        (True, {}, False),
        (True, {WORLD * ROWS + 1: 64}, False),
        (True, {WORLD * ROWS: 64}, True),
    ],
)
def test_the_push_dispatch_is_routed_only_at_a_learned_tile(
    quant, route, tiles, routed
):
    transport = _Transport([])
    transport.route_tiles.update(tiles)
    x, x_sf, ids, weights = "x", "x_sf", "ids", "weights"
    scale = "scale" if quant else None
    *out, push_route = push_dispatch(
        transport,
        x,
        None if quant else x_sf,
        ids,
        weights,
        ROWS,
        quant_scale=scale,
        early=quant,
        route=route,
    )
    assert out == ["x_recv", "sf_recv", "ids_recv", "w_recv"]
    ((name, args, kwargs),) = transport.calls
    if quant:
        assert args == (x, scale, ids, weights, ROWS)
        assert name == ("dispatch_quant_route" if routed else "dispatch_quant")
        assert kwargs == (
            {"early": True, "tile_size": 64} if routed else {"early": True}
        )
    else:
        assert args == (x, x_sf, ids, weights, ROWS)
        assert name == ("dispatch_route" if routed else "dispatch")
        assert kwargs == ({"tile_size": 64} if routed else {})
    if routed:
        assert push_route.tile == 64
        assert push_route.outputs == ("r0", "r1", "r2", "r3", "r4", "r5")
    else:
        assert push_route is None


def test_the_engaged_lines_are_logged_once_on_rank_0(fi, caplog):
    mods = fi()
    with caplog.at_level(logging.INFO, logger=push_tail.__name__):
        for rank in (0, 0, 1):
            transport = _Transport(mods.log, rank=rank)
            fold = SharedFold(addend=torch.ones((ROWS, 4)))
            tail = _tail(transport, shared=fold, route=_route(64))
            with fused_push_tail(tail):
                _body(mods, tail, tile=64)
    messages = [r.getMessage() for r in caplog.records]
    assert messages == [
        "NVIDIA megakernel: GLM-5.3 push tail: the CuTe DSL MoE takes the push dispatch's "
        "routing (EP 4, tile 64 at 8 receive rows)",
        "NVIDIA megakernel: GLM-5.3 push tail engaged: the CuTe DSL MoE finalize and the "
        "push combine run as one kernel (EP 4)",
        "NVIDIA megakernel: GLM-5.3 push tail adds the shared experts' output (EP 4)",
    ]


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_a_flashinfer_with_the_hook_points_is_hookable(fi, layout):
    fi(**_LAYOUTS[layout][0])
    assert hook_reason() is None
    assert route_hook_reason() is None


@pytest.mark.parametrize(
    "files, check, reason",
    [
        (
            dict(core=_CORE_FOREIGN_FINALIZE),
            hook_reason,
            "neither runs 'from .blackwell.moe_finalize import moe_unpermute' per call nor "
            "calls the moe_unpermute its module imported",
        ),
        (
            dict(finalize=_FINALIZE_WIDER),
            hook_reason,
            "the push tail replaces one taking",
        ),
        (
            dict(core=_CORE_MODULE_FINALIZE, finalize=_FINALIZE_WIDER),
            hook_reason,
            "the push tail replaces one taking",
        ),
        (
            dict(core=_CORE_FOREIGN_SORT),
            route_hook_reason,
            "does not call its module's moe_sort",
        ),
    ],
)
def test_a_flashinfer_without_a_hook_point_names_why(fi, files, check, reason):
    fi(**files)
    assert reason in check()


def test_a_missing_flashinfer_names_why(fi, monkeypatch):
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    assert "does not import here" in hook_reason()
