# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DP-attention MoE slots (glm5_3/dp/moe.py), on CPU with SGLang's dispatcher and
the push transport faked.

- ``moe.PushA2A`` (SGLang's ``moe_a2a_transport``) hands a round to the push
  all-to-all when its rows per source fit the inbox and the dispatcher carries an
  NVFP4 payload with its global scale into the expert body; it declines (None) every
  other round before any launch, naming the reason once;
- ``moe.PushRound`` dispatches SGLang's NVFP4 rows (or, quantizing in flight, its BF16
  rows with the input global scale) and combines the expert body's BF16 output, as
  FlashInfer's all-to-all does for the dispatcher;
- with the fused tail, a round's dispatch opens ``push_tail.fused_push_tail`` and its
  combine closes it, returning the tail's output (or running the push combine when the
  tail did not run); a tail left open fails the next round;
- ``PushA2A.fold`` (SGLang's ``moe_shared_output_fold``) hands the shared output to the
  round of the same MoE call only, and declines a shared output the tail cannot add;
- the build puts the push, the fused tail's flags and fold, and the router cutoff in the
  target's slot table for the requested slots, the transport built before the KV cache
  is sized.
"""

import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3.dp import moe


def _module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


class _MoE:
    pass


@pytest.fixture(autouse=True)
def sglang(monkeypatch):
    """The SGLang names the MoE slots read, faked; the once-per-message logs reset."""
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_parallel=lambda: SimpleNamespace(
            tp_rank=0, tp_group="tp", attn_tp_size=1, moe_dense_tp_size=1
        ),
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.moe.utils",
        FlashinferA2ADispatchType=SimpleNamespace(NVFP4="nvfp4", BF16="bf16"),
    )
    _module(monkeypatch, "sglang.srt.models.deepseek_v2", DeepseekV2MoE=_MoE)
    moe._log_once.cache_clear()
    yield
    moe._log_once.cache_clear()


def _dispatcher(dispatch_type="nvfp4", scale=None, in_workspace=False):
    return SimpleNamespace(
        dispatch_type=dispatch_type,
        quant_config={"input_global_scale": torch.ones(1) if scale is None else scale}
        if scale is not False
        else {},
        payload_in_workspace=in_workspace,
    )


class _Transport:
    max_tokens = 128

    def __init__(self, log):
        self.log = log

    def takes(self, rows):
        return 1 <= rows <= self.max_tokens

    def dispatch(self, x, x_sf, ids, weights, rows):
        self.log.append(
            ("dispatch", tuple(x.shape), x.dtype, tuple(x_sf.shape), x_sf.dtype)
            + (ids.dtype, weights.dtype, rows)
        )
        return "x_recv", "sf_recv", "ids_recv", "w_recv"

    def dispatch_quant(self, x, scale, ids, weights, rows, *, early):
        self.log.append(
            ("dispatch_quant", tuple(x.shape), x.dtype, tuple(scale.shape))
            + (ids.dtype, weights.dtype, rows, early)
        )
        return "x_recv", "sf_recv", "ids_recv", "w_recv"

    def combine(self, hidden, ids_recv, topk_ids, rows):
        self.log.append(
            ("combine", tuple(hidden.shape), ids_recv, topk_ids.dtype, rows)
        )
        return torch.ones(topk_ids.shape[0], 32, dtype=torch.bfloat16)


def _ids(rows):
    # SGLang's dispatcher hands int32 expert ids and its top-k weights
    return torch.zeros(rows, 8, dtype=torch.int32), torch.zeros(rows, 8)


@pytest.mark.parametrize(
    "rows, dispatcher, why",
    [
        (129, _dispatcher(), "a round of 129 rows per source"),
        (0, _dispatcher(), "a round of 0 rows per source"),
        (30, _dispatcher("bf16"), "the dispatch payload is not NVFP4"),
        (30, _dispatcher(scale=False), "no NVFP4 input global scale"),
        (30, _dispatcher(in_workspace=True), "FlashInfer's workspace"),
    ],
)
def test_a_round_the_push_cannot_carry_runs_flashinfers(caplog, rows, dispatcher, why):
    slot = moe.PushA2A(_Transport([]), fused_quant=False)
    with caplog.at_level("INFO", logger=moe.logger.name):
        assert slot(dispatcher, rows) is None
        assert slot(dispatcher, rows) is None
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 1 and why in messages[0], messages


def test_the_push_dispatches_sglangs_nvfp4_rows():
    log = []
    round_ = moe.PushA2A(_Transport(log), fused_quant=False)(_dispatcher(), 30)
    assert isinstance(round_, moe.PushRound) and not round_.quantizes_nvfp4
    ids, weights = _ids(5)
    # SGLang's quantized payload: [n, H/2] u8 rows and [n, H/16] scales (fp4_quantize's
    # unswizzled layout)
    x = torch.zeros(5, 16, dtype=torch.uint8)
    x_sf = torch.zeros(5, 2, dtype=torch.float8_e4m3fn)
    received = round_.dispatch(
        x, ids, weights, hidden_states_scale=x_sf, runtime_max_tokens_per_rank=30
    )
    assert received == ("x_recv", "sf_recv", "w_recv", "ids_recv")
    assert (received.topk_weights, received.topk_ids) == ("w_recv", "ids_recv")
    assert log == [
        ("dispatch", (5, 16), torch.uint8, (5, 2), torch.uint8)
        + (torch.int32, torch.float32, 30)
    ]
    out = round_.combine(torch.zeros(240, 32, dtype=torch.bfloat16))
    assert log[-1] == ("combine", (240, 32), "ids_recv", torch.int32, 30)
    assert out.shape == (5, 32)


def test_the_fused_quant_dispatch_quantizes_the_bf16_rows_itself(caplog):
    log = []
    slot = moe.PushA2A(_Transport(log), fused_quant=True)
    with caplog.at_level("INFO", logger=moe.logger.name):
        round_ = slot(_dispatcher(), 30)
    assert round_.quantizes_nvfp4
    assert caplog.records[-1].getMessage() == (
        "NVIDIA megakernel: GLM-5.3 dp.push_fused_quant engaged: the push dispatch "
        "quantizes the MoE input"
    )
    ids, weights = _ids(5)
    x = torch.zeros(5, 32, dtype=torch.bfloat16)
    round_.dispatch(
        x,
        ids,
        weights,
        hidden_states_scale=None,
        runtime_max_tokens_per_rank=30,
        input_global_scale=torch.ones(1),
    )
    assert log == [
        ("dispatch_quant", (5, 32), torch.bfloat16, (1,))
        + (torch.int32, torch.float32, 30, False)
    ]
    # one dispatch a round: the dispatcher combines before its next round
    with pytest.raises(RuntimeError, match="dispatched twice"):
        round_.dispatch(
            x,
            ids,
            weights,
            hidden_states_scale=None,
            runtime_max_tokens_per_rank=30,
            input_global_scale=torch.ones(1),
        )
    # no rows to quantize: the packed NVFP4 form of none, on the plain dispatch
    log.clear()
    ids, weights = _ids(0)
    round_ = slot(_dispatcher(), 30)
    round_.dispatch(
        torch.zeros(0, 32, dtype=torch.bfloat16),
        ids,
        weights,
        hidden_states_scale=None,
        runtime_max_tokens_per_rank=30,
        input_global_scale=torch.ones(1),
    )
    assert log == [
        ("dispatch", (0, 16), torch.uint8, (0, 2), torch.uint8)
        + (torch.int32, torch.float32, 30)
    ]


def test_a_global_scale_the_kernel_cannot_take_keeps_sglangs_quantize(caplog):
    slot = moe.PushA2A(_Transport([]), fused_quant=True)
    with caplog.at_level("INFO", logger=moe.logger.name):
        round_ = slot(_dispatcher(scale=torch.ones(2)), 30)
    assert not round_.quantizes_nvfp4
    assert (
        "dp.push_fused_quant not applied: the NVFP4 input global scale is not one "
        in (caplog.text)
    )
    assert not slot(
        _dispatcher(scale=torch.ones(1, dtype=torch.float16)), 30
    ).quantizes_nvfp4


def test_a_round_checks_its_geometry_and_payload():
    round_ = moe.PushRound(_Transport([]), 30, quantizes_nvfp4=True)
    ids, weights = _ids(5)
    with pytest.raises(RuntimeError, match="dispatched at 31"):
        round_.dispatch(
            torch.zeros(5, 16, dtype=torch.uint8),
            ids,
            weights,
            hidden_states_scale=torch.zeros(5, 2, dtype=torch.uint8),
            runtime_max_tokens_per_rank=31,
        )
    with pytest.raises(TypeError, match="BF16 rows"):
        round_.dispatch(
            torch.zeros(5, 32),
            ids,
            weights,
            hidden_states_scale=None,
            runtime_max_tokens_per_rank=30,
            input_global_scale=torch.ones(1),
        )
    with pytest.raises(RuntimeError, match="without its dispatch"):
        round_.combine(torch.zeros(2, 32, dtype=torch.bfloat16))
    round_.dispatch(
        torch.zeros(5, 16, dtype=torch.uint8),
        ids,
        weights,
        hidden_states_scale=torch.zeros(5, 2, dtype=torch.uint8),
        runtime_max_tokens_per_rank=30,
    )
    with pytest.raises(TypeError, match="BF16 expert output"):
        round_.combine(torch.zeros(2, 32))
    with pytest.raises(RuntimeError, match="no combine input buffer"):
        round_.get_combine_input_buffer(torch.bfloat16)


class _TailBlock:
    """push_tail.fused_push_tail, recording its block and producing ``out``."""

    def __init__(self, log, out):
        self.log, self.out = log, out

    def __call__(self, tail):
        self.tail = tail
        return self

    def __enter__(self):
        self.log.append("tail open")
        self.result = SimpleNamespace(out=None, routed=False)
        return self.result

    def __exit__(self, *exc):
        self.log.append("tail closed")
        self.result.out = self.out
        return False


def _dispatch(round_, rows=5):
    ids, weights = _ids(rows)
    return round_.dispatch(
        torch.zeros(rows, 16, dtype=torch.uint8),
        ids,
        weights,
        hidden_states_scale=torch.zeros(rows, 2, dtype=torch.uint8),
        runtime_max_tokens_per_rank=30,
    )


@pytest.mark.parametrize("ran", [True, False])
def test_the_fused_tail_combines_inside_the_expert_body(monkeypatch, ran):
    log = []
    out = torch.full((5, 32), 7.0, dtype=torch.bfloat16)
    block = _TailBlock(log, out if ran else None)
    monkeypatch.setattr(moe, "fused_push_tail", block)
    slot = moe.PushA2A(_Transport(log), fused_quant=False, fused_tail=True)
    round_ = slot(_dispatcher(), 30)
    _dispatch(round_)
    assert log[-1] == "tail open" and round_.tail_open
    tail = block.tail
    assert (tail.ids_recv, tail.rows_per_src, tail.shared, tail.route) == (
        "ids_recv",
        30,
        None,
        None,
    )
    got = round_.combine(torch.zeros(240, 32, dtype=torch.bfloat16))
    assert not round_.tail_open
    if ran:
        # the tail combined: the expert body's output is not read
        assert got is out and log[-1] == "tail closed"
    else:
        assert log[-2:] == [
            "tail closed",
            ("combine", (240, 32), "ids_recv", torch.int32, 30),
        ]


def test_a_tail_left_open_fails_the_next_round(monkeypatch):
    log = []
    monkeypatch.setattr(moe, "fused_push_tail", _TailBlock(log, None))
    slot = moe.PushA2A(_Transport(log), fused_quant=False, fused_tail=True)
    _dispatch(slot(_dispatcher(), 30))
    with pytest.raises(RuntimeError, match="left open"):
        slot(_dispatcher(), 30)
    # FlashInfer's finalize came back
    assert log[-1] == "tail closed"


def test_the_fold_goes_to_its_own_moe_calls_round(monkeypatch):
    monkeypatch.setattr(moe, "fused_push_tail", _TailBlock([], None))
    slot = moe.PushA2A(
        _Transport([]), fused_quant=False, fused_tail=True, shared_add=True
    )
    mine, other = _dispatcher(), _dispatcher()
    layer = SimpleNamespace(experts=SimpleNamespace(dispatcher=mine))
    shared = torch.zeros(5, 32, dtype=torch.bfloat16)
    fold = slot.fold(layer, shared, "event")
    assert (fold.addend, fold.ready, fold.done, fold.joined) == (
        shared,
        "event",
        False,
        False,
    )
    assert slot(mine, 30).fold is fold
    # taken once: the next round has none
    assert slot(mine, 30).fold is None
    # another MoE call's round, or a declined round, does not take it
    slot.fold(layer, shared, None)
    assert slot(other, 30).fold is None
    slot.fold(layer, shared, None)
    assert slot(mine, 129) is None and slot(mine, 30).fold is None
    # a shared output the tail cannot add stays SGLang's
    assert slot.fold(layer, shared.float(), None) is None
    assert slot.fold(layer, shared.t(), None) is None
    # without the fused tail a round drops it
    plain = moe.PushA2A(_Transport([]), fused_quant=False, shared_add=True)
    assert not plain.shared_add
    plain._fold = fold
    assert plain(mine, 30).fold is None


def _moe_layer(layer_id, dispatcher):
    m = _MoE()
    m.experts = SimpleNamespace(dispatcher=dispatcher)
    return SimpleNamespace(mlp=m, layer_id=layer_id)


def _model(layers):
    config = SimpleNamespace(
        hidden_size=6144, n_routed_experts=256, num_experts_per_tok=8
    )
    return SimpleNamespace(
        model=SimpleNamespace(layers=layers, start_layer=0, end_layer=len(layers)),
        config=config,
    )


def test_each_push_refusal_names_its_layers():
    model = _model(
        [
            SimpleNamespace(mlp=object(), layer_id=0),
            _moe_layer(1, _dispatcher()),
            _moe_layer(2, _dispatcher("bf16")),
            _moe_layer(3, _dispatcher("bf16")),
            _moe_layer(4, _dispatcher(scale=False)),
        ]
    )
    assert moe.push_reasons(model) == [
        "MoE layers [2, 3]: the dispatch payload is not NVFP4",
        "MoE layers [4]: no NVFP4 input global scale",
    ]


@pytest.mark.parametrize(
    "slots, push, router",
    [
        ({"dp.push_a2a", "dp.router_tiny_gemm"}, True, 160),
        ({"dp.push_a2a", "dp.push_fused_quant"}, True, None),
        (
            {
                "dp.push_a2a",
                "dp.push_fused_tail",
                "dp.push_fused_shared_add",
                "dp.push_fused_recv",
            },
            True,
            None,
        ),
        ({"dp.router_tiny_gemm"}, False, 160),
        (set(), False, None),
    ],
)
def test_the_build_puts_the_requested_moe_slots_in_the_table(
    monkeypatch, caplog, slots, push, router
):
    from sgl_nvidia_mega.glm5_3 import dp, runtime
    from sgl_nvidia_mega.glm5_3.dp import push_tail

    monkeypatch.setattr(push_tail, "hook_reason", lambda: None)
    monkeypatch.setattr(push_tail, "route_hook_reason", lambda: None)

    made = []

    class Transport:
        def __init__(self, group, **kw):
            made.append((group, kw))

        def build(self):
            made.append("build")

    _module(
        monkeypatch,
        "sgl_nvidia_mega.glm5_3.dp.transport",
        PushA2ATransport=Transport,
    )
    monkeypatch.setattr(runtime, "SLOTS", frozenset(slots))
    ctx = SimpleNamespace(widths=(4, 8), binding=None, tokens_per_request=4)
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_parallel=lambda: SimpleNamespace(
            tp_rank=0, tp_group="tp", attn_tp_size=1, moe_dense_tp_size=1
        ),
        get_exec=lambda: SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_config=SimpleNamespace(
                    decode=SimpleNamespace(bs=None, max_bs=16)
                )
            )
        ),
    )
    with caplog.at_level("INFO", logger=dp.logger.name):
        built = dp.build_target(_model([_moe_layer(0, _dispatcher())]), None, ctx)
    assert (moe.router_tiny_gemm_summary() in caplog.text) == (router is not None)
    slots_ = built.slots
    if not (push or router):
        assert slots_ is None
        assert made == []
        return
    assert slots_.router_tiny_gemm_max_rows == router
    transport = slots_.moe_a2a_transport
    assert isinstance(transport, moe.PushA2A) == push
    if push:
        assert transport.fused_quant == ("dp.push_fused_quant" in slots)
        tail = "dp.push_fused_tail" in slots
        assert (transport.fused_tail, transport.shared_add, transport.fused_recv) == (
            tail,
            tail,
            tail,
        )
        assert (
            (slots_.moe_shared_output_fold == transport.fold)
            if tail
            else (slots_.moe_shared_output_fold is None)
        )
        assert made == [
            (
                "tp",
                dict(
                    hidden_size=6144,
                    num_experts=256,
                    top_k=8,
                    max_tokens=moe.PUSH_MAX_ROWS,
                ),
            ),
            "build",
        ]


@pytest.mark.parametrize(
    "hook, route, want",
    [
        (None, None, dict(fused_tail=True, shared_add=True, fused_recv=True)),
        (None, "no moe_sort", dict(fused_tail=True, shared_add=True, fused_recv=False)),
        ("no finalize hook", None, {}),
    ],
)
def test_the_fused_tail_takes_what_this_flashinfer_can_hook(
    monkeypatch, caplog, hook, route, want
):
    from sgl_nvidia_mega.glm5_3 import dp
    from sgl_nvidia_mega.glm5_3.dp import push_tail

    monkeypatch.setattr(push_tail, "hook_reason", lambda: hook)
    monkeypatch.setattr(push_tail, "route_hook_reason", lambda: route)
    slots = frozenset(
        {"dp.push_fused_tail", "dp.push_fused_shared_add", "dp.push_fused_recv"}
    )
    with caplog.at_level(logging.WARNING, logger=dp.logger.name):
        assert dp._push_tail_flags(slots, True) == want
        assert dp._push_tail_flags(frozenset(), True) == {}
    for why in (hook, route):
        assert (why is not None and why in caplog.text) or why is None


def test_a_refused_push_builds_no_transport(monkeypatch, caplog):
    from sgl_nvidia_mega.glm5_3 import dp, runtime

    _module(
        monkeypatch,
        "sgl_nvidia_mega.glm5_3.dp.transport",
        PushA2ATransport=lambda *a, **k: pytest.fail("built a refused transport"),
    )
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"dp.push_a2a"}))
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_parallel=lambda: SimpleNamespace(
            tp_rank=0, tp_group="tp", attn_tp_size=1, moe_dense_tp_size=1
        ),
        get_exec=lambda: SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_config=SimpleNamespace(
                    decode=SimpleNamespace(bs=None, max_bs=16)
                )
            )
        ),
    )
    ctx = SimpleNamespace(widths=(4,), binding=None, tokens_per_request=4)
    with caplog.at_level(logging.INFO, logger=dp.logger.name):
        built = dp.build_target(_model([_moe_layer(0, _dispatcher("bf16"))]), None, ctx)
    assert built.slots is None
    assert (
        "dp.push_a2a not applied: MoE layers [0]: the dispatch payload is not NVFP4"
        in caplog.text
    )
