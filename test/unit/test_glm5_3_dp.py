# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The GLM-5.3 spec's DP-attention branch (glm5_3/dp), on CPU.

- the spec selects the branch whenever DP attention is on, before the TP-size
  branches (DP attention at TP16 is not the Rubin TP16 path);
- the branch admits TP 4 to 32 in DP groups of any attention TP size, with EP = TP,
  the one-sided NVLink all-to-all and the CuTe DSL MoE runner, on GB300, in the
  decode role of a PD deployment or without PD, and names every refusal;
- the TP branches refuse expert parallelism, which the spec lists as a feature for
  the DP branch;
- the built target (``dp.executor.DpVerify``) covers every captured verify width
  (and the graph runner's warm-up runs before a capture) with its slot table, hands
  back every other forward, covers none without a slot built, and runs SGLang's own
  forward;
- the NextN draft (``dp.draft.DpDraft``) covers every captured draft-decode and
  draft-extend step except a KV-only extend with the mode's slot table (a draft decode
  with a fold also with the fold's top-1 reduce), and runs SGLang's own forward.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from sgl_nvidia_mega.glm5_3 import dp, draft, spec


def _cfg(tp, dp_size, ep=None, **over):
    args = {k: next(iter(sorted(v, key=str))) for k, v in dp.SERVER_ARGS.items()}
    args.update(
        moe_a2a_backend="flashinfer_nvlink_one_sided",
        moe_runner_backend="flashinfer_cutedsl",
        speculative_moe_runner_backend="flashinfer_trtllm",
        speculative_algorithm="EAGLE",
        kv_cache_dtype="fp8_e4m3",
        attention_backend="dsa",
        dsa_decode_backend="trtllm",
        disaggregation_mode="decode",
    )
    args.update(tp_size=tp, attn_dp_size=dp_size, ep_size=tp if ep is None else ep)
    args.update(watchdog_timeout=300.0)
    args.update(over)
    return SimpleNamespace(**args)


@pytest.fixture
def isa(monkeypatch):
    """SGLang's device_isa (GB300 by default) and wait deadline, set per test; the
    toolchain and binding checks pass (their own tests are spec's), and the shipped
    slot list."""
    from sgl_nvidia_mega.glm5_3 import runtime

    mod = ModuleType("sglang.srt.kernel_plugins.nvidia.binding")
    mod.device_isa = lambda: isa.value
    # SGLang's deadline_s: min(60 s, half the watchdog)
    mod.deadline_s = lambda watchdog: min(60.0, 0.5 * watchdog)
    isa.value = "sm_103"
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setattr(spec, "toolchain_reasons", lambda: [])
    monkeypatch.setattr(spec, "binding_reasons", lambda: [])
    monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
    return isa


@pytest.mark.parametrize(
    "tp, dp_size",
    [
        (2, 2),
        (4, 4),
        (4, 2),
        (8, 8),
        (8, 2),
        (16, 16),
        (16, 4),
        (32, 8),
        (32, 32),
        (32, 2),
    ],
)
def test_every_attention_dp_dividing_a_served_tp_is_admitted(isa, tp, dp_size):
    assert dp.config_reasons(_cfg(tp, dp_size), None) == []
    assert dp.config_reasons(_cfg(tp, dp_size, disaggregation_mode="null"), None) == []


@pytest.mark.parametrize(
    "cfg, why",
    [
        (_cfg(4, 3), "attention DP 3 does not divide TP4"),
        (_cfg(6, 2), "TP6: DP attention is served at TP [2, 4, 8, 16, 32]"),
        (_cfg(64, 8), "TP64: DP attention is served at TP [2, 4, 8, 16, 32]"),
        (_cfg(4, 4, ep=2), "EP size 2"),
        (_cfg(4, 4, moe_runner_backend="flashinfer_trtllm"), "moe_runner_backend"),
        (_cfg(4, 4, moe_a2a_backend="deepep"), "moe_a2a_backend"),
        (_cfg(4, 4, enable_dp_lm_head=True), "enable_dp_lm_head"),
        (_cfg(4, 4, disaggregation_mode="prefill"), "prefill role"),
    ],
)
def test_each_refusal_is_named(isa, cfg, why):
    reasons = dp.config_reasons(cfg, None)
    assert any(why in r for r in reasons), reasons
    assert all(r.startswith("glm5_3/dp: ") for r in reasons)


def test_remote_instance_weight_transfer_is_admitted(isa):
    cfg = _cfg(
        4,
        4,
        load_format="remote_instance",
        remote_instance_weight_loader_start_seed_via_transfer_engine=True,
    )
    assert dp.config_reasons(cfg, None) == []


def test_the_waits_must_fit_sglangs_deadline(isa):
    # 30 s watchdog -> 15 s deadline, under the kernels' 20 s bound
    reasons = dp.config_reasons(_cfg(4, 4, watchdog_timeout=30.0), None)
    assert reasons == [
        "glm5_3/dp: --watchdog-timeout 30 s leaves a wait deadline of 15 s, under "
        "the DP kernels' wait bound of 20 s; pass at least 40"
    ]
    assert dp.config_reasons(_cfg(4, 4, watchdog_timeout=40.0), None) == []


def test_the_toolchain_and_binding_are_checked(isa, monkeypatch):
    monkeypatch.setattr(spec, "toolchain_reasons", lambda: ["needs CuTe DSL"])
    monkeypatch.setattr(spec, "binding_reasons", lambda: ["binding lacks X"])
    assert dp.config_reasons(_cfg(4, 4), None) == [
        "glm5_3/dp: needs CuTe DSL",
        "glm5_3/dp: binding lacks X",
    ]


def test_every_dp_slot_ships(monkeypatch):
    from sgl_nvidia_mega.glm5_3 import runtime

    assert set(runtime.DP_SLOTS) <= set(runtime.SHIPPED_SLOTS)
    assert not [slot for slot in runtime.OPT_IN_SLOTS if slot.startswith("dp.")]
    # the release recipes' EP32 decode runs these at attention TP 4
    assert {
        "dp.attn_tp_qkv_a_gather",
        "dp.attn_tp_qkv_a_push",
        "dp.attn_tp_input_norm_early",
        "dp.attn_tp_indexer_split",
    } <= set(runtime.DP_SLOTS)
    # the shipped default serves: every slot a shipped slot needs ships too
    monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
    assert runtime.slot_reasons() == []


@pytest.mark.parametrize(
    "slots, why",
    [
        (
            {"dp.push_fused_quant"},
            "slot 'dp.push_fused_quant' needs slot 'dp.push_a2a'",
        ),
        ({"dp.attn_tp_fused_rs_norm"}, "needs slot 'dp.attn_tp_push'"),
        (
            {"dp.attn_tp_qkv_a_push", "dp.attn_tp_push"},
            "slot 'dp.attn_tp_qkv_a_push' needs slot 'dp.attn_tp_qkv_a_gather'",
        ),
        (
            {"dp.attn_tp_qkv_a_push", "dp.attn_tp_qkv_a_gather"},
            "slot 'dp.attn_tp_qkv_a_push' needs slot 'dp.attn_tp_push'",
        ),
        (
            {"dp.attn_tp_input_norm_early", "dp.attn_tp_push"},
            "slot 'dp.attn_tp_input_norm_early' needs slot 'dp.attn_tp_qkv_a_push'",
        ),
        ({"dp.typo"}, "unknown slot 'dp.typo'"),
    ],
)
def test_the_slot_list_is_checked_under_dp_attention(isa, monkeypatch, slots, why):
    from sgl_nvidia_mega.glm5_3 import runtime

    monkeypatch.setattr(runtime, "SLOTS", frozenset(slots))
    for reasons in (
        dp.config_reasons(_cfg(4, 2), None),
        spec._config_disable_reasons(_cfg(4, 2), None),
    ):
        assert any(why in r and r.startswith(runtime.SLOTS_ENV) for r in reasons), (
            reasons
        )


def test_the_dp_kernels_compile_the_admitted_wait_bound():
    """Every spin of the push kernels is bounded by kWaitTimeoutNs, the value
    config_reasons checks against SGLang's deadline."""
    import re
    from pathlib import Path

    root = Path(dp.__file__).resolve().parent.parent / "sm103"
    for rel in ("ep/push_a2a.cuh", "attn_tp/sp_push.cuh"):
        src = (root / rel).read_text()
        assert f"kWaitTimeoutNs = {dp.WAIT_TIMEOUT_NS}ull;" in src, rel
        # every receive loop declares a WaitClock and ticks it
        loops = re.findall(r"WaitClock clock;\n\s*(?:do \{|while \(true\) \{)", src)
        spins = re.findall(r"\n\s*(?:do \{|while \(true\) \{)", src)
        assert len(loops) == len(spins) == src.count("clock.tick();"), rel


def test_only_gb300_is_served(isa):
    isa.value = "sm_107"
    assert any("sm_103" in r for r in dp.config_reasons(_cfg(4, 4), None))


def test_the_spec_selects_the_branch_before_the_tp_branches(monkeypatch):
    seen = []
    monkeypatch.setattr(dp, "config_reasons", lambda cfg, hf: seen.append(cfg) or ["x"])
    # DP attention at TP16 (the Rubin TP16 size) goes to glm5_3/dp
    cfg = _cfg(16, 4)
    assert spec._config_disable_reasons(cfg, None) == ["x"]
    assert seen == [cfg]


def test_the_tp_branches_refuse_expert_parallelism():
    assert spec.ep_reasons(SimpleNamespace(ep_size=8)) == [
        "expert parallelism (EP 8) is served with DP attention only"
    ]
    assert spec.ep_reasons(SimpleNamespace(ep_size=1)) == []


def test_the_spec_lists_the_features_and_sizes():
    for which in (spec, draft):
        if which.SPEC.api_version == 5:
            assert {"attn_dp_size", "ep_size"} <= which.SPEC.requires.server_args.keys()
        else:
            names = {feature.name for feature in which.SPEC.features}
            assert {"DP_ATTENTION", "EXPERT_PARALLEL"} <= names
    assert dp.TP_SIZES <= spec.SPEC.requires.tp_sizes


def _parallel(monkeypatch, *, attn_dp_enabled, tp_rank=0, attn_tp_size=1):
    mod = ModuleType("sglang.srt.runtime_context")
    par = SimpleNamespace(
        attn_dp_enabled=attn_dp_enabled,
        tp_rank=tp_rank,
        attn_tp_size=attn_tp_size,
        moe_dense_tp_size=1,
    )
    mod.get_parallel = lambda: par
    decode = SimpleNamespace(max_bs=16, bs=None)
    mod.get_exec = lambda: SimpleNamespace(
        graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=decode))
    )
    mod.get_spec = lambda: SimpleNamespace(speculative_num_draft_tokens=6)
    monkeypatch.setitem(sys.modules, mod.__name__, mod)


def _build(monkeypatch, slots=frozenset(), widths=(4, 8)):
    """The DP build with ``slots`` requested (a slot that needs no GPU: the router
    cutoff)."""
    from sgl_nvidia_mega.glm5_3 import runtime

    monkeypatch.setattr(runtime, "SLOTS", frozenset(slots))
    _parallel(monkeypatch, attn_dp_enabled=True)
    ctx = SimpleNamespace(widths=widths, binding=None, tokens_per_request=widths[0])
    return spec._build(SimpleNamespace(), None, ctx)


ROUTER = frozenset({"dp.router_tiny_gemm"})


def test_without_a_slot_no_step_is_covered(monkeypatch, caplog, capture):
    from sgl_nvidia_mega.glm5_3.dp import executor

    with caplog.at_level("INFO", logger=dp.logger.name):
        built = _build(monkeypatch)
    assert isinstance(built, executor.DpVerify) and built.widths == (4, 8)
    assert built.speculative_runtime_hooks is None and built.draft_loop is None
    want = "DP attention: SGLang's verify step (no slot built)"
    assert built.summary() == want and want in caplog.text
    capture.mode = capture.stream = True
    assert built.slots is None and built.plan(_ids(4), _batch()) is None


def test_the_build_puts_each_slot_in_the_table(monkeypatch, caplog):
    from sgl_nvidia_mega.glm5_3.dp import moe

    with caplog.at_level("INFO", logger=dp.logger.name):
        built = _build(monkeypatch, ROUTER)
    assert built.slots.router_tiny_gemm_max_rows == moe.ROUTER_TINY_GEMM_MAX_ROWS
    # every other point is SGLang's
    assert built.slots.moe_a2a_transport is None
    assert built.slots.attn_tp_collectives is None
    assert built.slots.sparse_mla_decode is None
    assert built.summary() == (
        "DP attention: verify widths [4, 8] on slots ['router_tiny_gemm_max_rows']"
    )
    assert moe.router_tiny_gemm_summary() in caplog.text


def test_the_qkv_a_gather_names_why_it_is_not_applied(monkeypatch, caplog):
    from sgl_nvidia_mega.glm5_3.dp import qkv_a

    monkeypatch.setattr(
        qkv_a, "setup_reasons", lambda parallel, config: ["two-batch overlap"]
    )
    monkeypatch.setattr(qkv_a, "layer_reasons", lambda model: [])
    parallel = SimpleNamespace(attn_tp_size=1, moe_dense_tp_size=1)
    model = SimpleNamespace(config=None)
    ctx = SimpleNamespace(binding=None)
    with caplog.at_level("INFO", logger=dp.logger.name):
        assert dp._qkv_a(model, ctx, parallel, frozenset(), True) == (False, {})
        assert caplog.text == ""
        got = dp._qkv_a(model, ctx, parallel, frozenset({qkv_a.GATHER_SLOT}), True)
    assert got == (False, {})
    assert (
        "dp.attn_tp_qkv_a_gather not applied: attention TP 1 (it runs at attention TP "
        "> 1); SGLang passed no binding (its relayout_weights moves the weights); "
        "two-batch overlap"
    ) in caplog.text
    # attention TP 2 runs it
    monkeypatch.setattr(qkv_a, "setup_reasons", lambda parallel, config: [])
    parallel = SimpleNamespace(attn_tp_size=2, moe_dense_tp_size=1)
    ctx = SimpleNamespace(binding=object())
    caplog.clear()
    with caplog.at_level("INFO", logger=dp.logger.name):
        got = dp._qkv_a(model, ctx, parallel, frozenset({qkv_a.GATHER_SLOT}), True)
    assert got == (True, {})
    assert caplog.text == ""
    # admitted, the push needs the push collectives' setup
    monkeypatch.setattr(qkv_a, "setup_reasons", lambda parallel, config: [])
    parallel = SimpleNamespace(attn_tp_size=4, moe_dense_tp_size=2)
    ctx = SimpleNamespace(binding=object())
    caplog.clear()
    with caplog.at_level("INFO", logger=dp.logger.name):
        slots = frozenset({qkv_a.GATHER_SLOT, qkv_a.PUSH_SLOT})
        assert dp._qkv_a(model, ctx, parallel, slots, True) == (True, {})
    assert "dp.attn_tp_qkv_a_push not applied: the dense layers' MLP" in caplog.text


@pytest.mark.parametrize("attn_tp, split", [(1, False), (2, True), (4, True)])
def test_the_indexer_split_runs_at_attention_tp_above_1(
    monkeypatch, caplog, attn_tp, split
):
    from sgl_nvidia_mega.glm5_3.dp import indexer_split

    _parallel(monkeypatch, attn_dp_enabled=True, attn_tp_size=attn_tp)
    monkeypatch.setattr(indexer_split, "first_indexer_layer", lambda model: 0)
    monkeypatch.setattr(indexer_split, "create", lambda **kw: ("split", kw))
    ctx = SimpleNamespace(tokens_per_request=7)
    with caplog.at_level("INFO", logger=dp.logger.name):
        got = dp._indexer_split(None, ctx, (28, 56), {indexer_split.SLOT}, True)
    if split:
        assert got == (
            "split",
            dict(widths=(28, 56), rows_per_req=7, first_layer=0),
        )
    else:
        assert got is None
        assert "attention TP 1 (it runs at attention TP > 1)" in caplog.text


class _Mode:
    def __init__(self, verify=True):
        self.verify = verify

    def is_target_verify(self):
        return self.verify


def _batch(verify=True, tbo=False):
    return SimpleNamespace(forward_mode=_Mode(verify), can_run_tbo=tbo)


@pytest.fixture
def capture(monkeypatch):
    """The stream-capture and capture-mode state plan() reads, set per test."""
    import torch

    mod = ModuleType("sglang.srt.model_executor.runner_utils.capture_mode")
    mod.get_is_capture_mode = lambda: capture.mode
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: capture.stream
    )
    capture.mode = capture.stream = False
    return capture


def _ids(rows):
    import torch

    return torch.zeros(rows, dtype=torch.long)


@pytest.mark.parametrize(
    "rows, fb",
    [
        (5, _batch()),  # not a built width
        (4, _batch(verify=False)),  # not a target verify
        (4, _batch(tbo=True)),  # two-batch overlap
    ],
)
def test_plan_hands_back_every_other_forward(monkeypatch, capture, rows, fb):
    built = _build(monkeypatch, ROUTER)
    capture.mode = capture.stream = True
    assert built.plan(_ids(rows), fb) is None


def test_plan_covers_every_captured_width_with_its_slots(monkeypatch, capture):
    built = _build(monkeypatch, ROUTER)
    capture.mode = capture.stream = True
    for rows in (4, 8):
        step = built.plan(_ids(rows), _batch())
        assert (step.mode, step.rows) == ("target_verify", rows)
        assert step.slots is built.slots
    # the graph runner's eager warm-up runs before a capture take the slots too
    capture.stream = False
    assert built.plan(_ids(8), _batch()).slots is built.slots
    # other eager steps may differ across DP ranks (IDLE): SGLang's forward
    capture.mode = False
    assert built.plan(_ids(8), _batch()) is None


def test_the_step_runs_the_models_own_forward(monkeypatch, capture):
    built = _build(monkeypatch, ROUTER)
    capture.stream = True
    step = built.plan(_ids(4), _batch())
    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return "logits"

    fb = _batch()
    assert built.forward(step, original, "ids", "pos", fb, input_embeds=None) == (
        "logits"
    )
    assert calls == [(("ids", "pos", fb), {"input_embeds": None})]


class _DraftMode:
    def __init__(self, extend=False, decode=False):
        self.extend, self.decode = extend, decode

    def is_draft_extend_v2(self):
        return self.extend

    def is_decode(self):
        return self.decode


class _ExtendInput:
    def __init__(self, kv_only):
        self.kv_only = kv_only


def _module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def _draft(monkeypatch, slots=frozenset()):
    from sgl_nvidia_mega.glm5_3 import runtime

    monkeypatch.setattr(runtime, "SLOTS", frozenset(slots))
    _parallel(monkeypatch, attn_dp_enabled=True)
    _module(
        monkeypatch,
        "sglang.srt.speculative.eagle_info",
        EagleDraftExtendInput=_ExtendInput,
    )
    return draft._build("nextn", None, SimpleNamespace(widths=(6, 12)))


@pytest.mark.parametrize(
    "mode, spec_info, want",
    [
        (_DraftMode(extend=True), None, "draft_extend"),
        (_DraftMode(decode=True), None, "draft_decode"),
        (_DraftMode(extend=True), _ExtendInput(kv_only=True), None),
        (_DraftMode(extend=True), _ExtendInput(kv_only=False), "draft_extend"),
        (_DraftMode(), None, None),
    ],
)
def test_the_draft_covers_every_captured_draft_graph(
    monkeypatch, capture, mode, spec_info, want
):
    from sgl_nvidia_mega.glm5_3.dp.draft import DpDraft

    built = _draft(monkeypatch, ROUTER)
    assert isinstance(built, DpDraft) and built.widths == (6, 12)
    assert built.speculative_runtime_hooks is None and built.draft_sampler is None
    fb = SimpleNamespace(forward_mode=mode, spec_info=spec_info)
    capture.stream = True
    step = built.plan(_ids(4), fb)
    assert (step and (step.mode, step.rows)) == (want and (want, 4))
    if step is not None:
        assert step.slots.router_tiny_gemm_max_rows == 160
    # off the width grid (one row a request), never on a PP stage
    assert built.plan(_ids(0), fb) is None
    assert built.plan(_ids(4), fb, pp_proxy_tensors=object()) is None
    # eager steps, warm-up runs included, run SGLang's forward with no slot
    capture.stream, capture.mode = False, True
    assert built.plan(_ids(4), fb) is None


def test_without_a_slot_the_draft_covers_nothing(monkeypatch, capture):
    built = _draft(monkeypatch)
    capture.stream = True
    for mode in (_DraftMode(extend=True), _DraftMode(decode=True)):
        fb = SimpleNamespace(forward_mode=mode, spec_info=None)
        assert built.plan(_ids(4), fb) is None
    assert built.summary() == "NextN draft under DP attention: SGLang's forward"


def test_a_draft_decode_with_a_fold_reduces_its_top1(monkeypatch, capture):
    """A draft decode the worker passed one of the draft's folds takes the decode table
    with that fold's top-1 reduce (one table per fold); without a fold, the decode
    table."""
    from sgl_nvidia_mega.glm5_3.dp import draft_top1
    from sgl_nvidia_mega.glm5_3.dp.draft import DpDraft
    from sgl_nvidia_mega.glm5_3.dp.slots import table

    top1 = draft_top1.DraftTop1(shard="shard", splits=2)
    decode = table(router_tiny_gemm_max_rows=160)
    built = DpDraft((6,), decode=decode, extend=None, top1=top1, summary="draft")
    assert built.draft_step_fold == top1.fold
    fold = top1.fold(batch_size=4, num_steps=3)
    mode = _DraftMode(decode=True)
    capture.stream = True
    with_fold = SimpleNamespace(forward_mode=mode, spec_info=None, draft_step_fold=fold)
    slots = built.plan(_ids(4), with_fold).slots
    assert slots.router_tiny_gemm_max_rows == 160
    reduce = slots.lm_head_vocab_reduce
    assert reduce.func == top1.reduce and reduce.keywords == {"fold": fold}
    assert built.plan(_ids(4), with_fold).slots is slots
    other = top1.fold(batch_size=8, num_steps=3)
    with_other = SimpleNamespace(
        forward_mode=mode, spec_info=None, draft_step_fold=other
    )
    assert built.plan(_ids(8), with_other).slots.lm_head_vocab_reduce.keywords == {
        "fold": other
    }
    plain = SimpleNamespace(forward_mode=mode, spec_info=None, draft_step_fold=None)
    assert built.plan(_ids(4), plain).slots is decode
    # a draft extend never takes the reduce, and has no table here
    extend = SimpleNamespace(
        forward_mode=_DraftMode(extend=True), spec_info=None, draft_step_fold=fold
    )
    assert built.plan(_ids(4), extend) is None


def test_the_draft_step_runs_the_draft_models_own_forward(monkeypatch, capture):
    built = _draft(monkeypatch, ROUTER)
    capture.stream = True
    fb = SimpleNamespace(forward_mode=_DraftMode(decode=True), spec_info=None)
    step = built.plan(_ids(4), fb)
    seen = []
    assert built.forward(
        step, lambda *a: seen.append(a) or "out", "ids", "pos", fb
    ) == ("out")
    assert seen == [("ids", "pos", fb)]


@pytest.mark.parametrize(
    "bs, max_bs, want", [(None, 4, (6, 12, 18, 24)), ([1, 2, 8], 8, (6, 12, 48))]
)
def test_the_build_serves_the_widths_the_decode_graphs_capture(
    monkeypatch, bs, max_bs, want
):
    mod = ModuleType("sglang.srt.runtime_context")
    decode = SimpleNamespace(bs=bs, max_bs=max_bs)
    mod.get_exec = lambda: SimpleNamespace(
        graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=decode))
    )
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    # SGLang offers every multiple of the request's rows up to the spec's max_rows
    offered = tuple(range(6, spec.SPEC.max_rows + 1, 6))
    assert dp.captured_widths(offered, 6) == want
    # DEP8 decode (32 requests a rank, 6 tokens) verifies 192 rows a step
    assert spec.SPEC.max_rows >= dp.MAX_ROWS >= 192


def _pad_spec(monkeypatch, *, flag, attn_tp, bs=None, max_bs=8):
    """SGLang's state for the padded verify widths: --speculative-pad-verify-graph-rows
    (``flag``), the attention TP size, the decode graph sizes."""
    mod = ModuleType("sglang.srt.runtime_context")
    par = SimpleNamespace(
        attn_dp_enabled=True, tp_rank=0, attn_tp_size=attn_tp, moe_dense_tp_size=1
    )
    mod.get_parallel = lambda: par
    decode = SimpleNamespace(max_bs=max_bs, bs=bs)
    mod.get_exec = lambda: SimpleNamespace(
        graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=decode))
    )
    mod.get_spec = lambda: SimpleNamespace(
        speculative_num_draft_tokens=7, speculative_pad_verify_graph_rows=flag
    )
    monkeypatch.setitem(sys.modules, mod.__name__, mod)


# MID: 7 rows a request (MTP6), attention TP 4: batch sizes 1-8 verify 7..56 rows
_MID_WIDTHS = tuple(range(7, 57, 7))


@pytest.mark.parametrize(
    "env, flag, attn_tp, want",
    [
        (None, True, 4, ()),  # gate off
        ("0", True, 4, ()),
        ("1", False, 4, ()),  # SGLang does not pad its verify graphs
        ("1", True, 1, ()),  # attention TP 1: nothing to pad
        # bs 1/2/3/5/6/7 -> 7/14/21/35/42/49 rows rounded up to 8/16/24/36/44/52;
        # bs 4 and 8 (28, 56 rows) are aligned already
        ("1", True, 4, (8, 16, 24, 36, 44, 52)),
        ("1", True, 2, (8, 22, 36, 50)),  # attention TP 2: odd rows only
    ],
)
def test_padded_verify_widths_follow_the_gate_and_sglangs_flag(
    monkeypatch, caplog, env, flag, attn_tp, want
):
    if env is None:
        monkeypatch.delenv(dp.PADDED_VERIFY_ENV, raising=False)
    else:
        monkeypatch.setenv(dp.PADDED_VERIFY_ENV, env)
    _pad_spec(monkeypatch, flag=flag, attn_tp=attn_tp)
    with caplog.at_level("INFO", logger=dp.logger.name):
        got = dp.padded_verify_widths(_MID_WIDTHS, attn_tp, rank0=True)
    assert got == want
    if env == "1":
        # one rank-0 line either way: engaged with its widths, or set but inactive
        line = "padded verify widths" if want else "set but inactive"
        assert line in caplog.text


def test_padded_verify_widths_stay_within_the_spec_rows(monkeypatch):
    monkeypatch.setenv(dp.PADDED_VERIFY_ENV, "1")
    _pad_spec(monkeypatch, flag=True, attn_tp=4)
    assert dp.padded_verify_widths((dp.MAX_ROWS - 1,), 4, rank0=False) == (dp.MAX_ROWS,)
    assert dp.padded_verify_widths((dp.MAX_ROWS + 1,), 4, rank0=False) == ()


def test_the_build_serves_padded_verify_widths_beside_the_captured_ones(
    monkeypatch, caplog, capture
):
    from sgl_nvidia_mega.glm5_3 import runtime

    monkeypatch.setattr(runtime, "SLOTS", ROUTER)
    monkeypatch.setenv(dp.PADDED_VERIFY_ENV, "1")
    _pad_spec(monkeypatch, flag=True, attn_tp=4)
    ctx = SimpleNamespace(widths=_MID_WIDTHS, binding=None, tokens_per_request=7)
    with caplog.at_level("INFO", logger=dp.logger.name):
        built = spec._build(SimpleNamespace(), None, ctx)
    assert built.widths == tuple(sorted(set(_MID_WIDTHS) | {8, 16, 24, 36, 44, 52}))
    capture.mode = capture.stream = True
    # bs 5 at attention TP 4: SGLang's padded graph replays 36 rows
    assert built.plan(_ids(36), _batch()).slots is built.slots
    assert built.plan(_ids(35), _batch()).slots is built.slots
    assert built.plan(_ids(37), _batch()) is None
    assert "padded verify widths [8, 16, 24, 36, 44, 52]" in caplog.text


def test_without_the_gate_padded_rows_stay_on_sglangs_forward(monkeypatch, capture):
    from sgl_nvidia_mega.glm5_3 import runtime

    monkeypatch.setattr(runtime, "SLOTS", ROUTER)
    monkeypatch.delenv(dp.PADDED_VERIFY_ENV, raising=False)
    _pad_spec(monkeypatch, flag=True, attn_tp=4)
    ctx = SimpleNamespace(widths=_MID_WIDTHS, binding=None, tokens_per_request=7)
    built = spec._build(SimpleNamespace(), None, ctx)
    assert built.widths == _MID_WIDTHS
    capture.mode = capture.stream = True
    assert built.plan(_ids(36), _batch()) is None
