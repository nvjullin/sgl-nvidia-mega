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
- the built target (``dp.executor.DpVerify``) runs every captured verify width the
  copy reproduces (stock groups where no kernel family serves), runs the stock copy
  eagerly only for the graph runner's warm-up steps under the parity switch, and its
  stock step calls SGLang's modules in ``DeepseekV2DecoderLayer.forward``'s order;
- the NextN draft (``dp.draft.DpDraft``) covers every captured draft-decode and
  draft-extend step except a KV-only extend, and runs SGLang's NextN forward in its
  order.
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
    [(4, 4), (4, 2), (8, 8), (8, 4), (16, 16), (16, 4), (32, 8), (32, 32)],
    ids=[
        "dep4",
        "tp4-dp2",
        "dep8",
        "tp8-dp4",
        "dep16",
        "tp16-dp4",
        "tp32-dp8",
        "dep32",
    ],
)
def test_the_served_layouts_are_admitted(isa, tp, dp_size):
    assert dp.config_reasons(_cfg(tp, dp_size), None) == []
    assert dp.config_reasons(_cfg(tp, dp_size, disaggregation_mode="null"), None) == []


@pytest.mark.parametrize(
    "cfg, why",
    [
        (_cfg(8, 3), "attention DP 3 does not divide TP8"),
        (_cfg(2, 2), "TP2 with DP attention"),
        (_cfg(64, 8), "TP64 with DP attention"),
        (_cfg(32, 8, ep=8), "EP size 8"),
        (_cfg(8, 8, moe_runner_backend="flashinfer_trtllm"), "moe_runner_backend"),
        (_cfg(8, 8, moe_a2a_backend="deepep"), "moe_a2a_backend"),
        (_cfg(8, 8, enable_dp_lm_head=True), "enable_dp_lm_head"),
        (_cfg(8, 8, disaggregation_mode="prefill"), "prefill role"),
    ],
)
def test_each_refusal_is_named(isa, cfg, why):
    reasons = dp.config_reasons(cfg, None)
    assert any(why in r for r in reasons), reasons
    assert all(r.startswith("glm5_3/dp: ") for r in reasons)


def test_remote_instance_weight_transfer_is_admitted(isa):
    """With SGLang's weight relayout present, dp.tp1_proj_tgv declines at build under
    remote-instance weight transfer (tp1_proj.build_reason); admission refuses nothing."""
    binding = sys.modules["sglang.srt.kernel_plugins.nvidia.binding"]
    binding.MegakernelBinding = type(
        "MegakernelBinding", (), {"relayout_weights": lambda self, specs: []}
    )
    cfg = _cfg(
        4,
        4,
        load_format="remote_instance",
        remote_instance_weight_loader_start_seed_via_transfer_engine=True,
    )
    assert dp.config_reasons(cfg, None) == []


def test_the_waits_must_fit_sglangs_deadline(isa):
    # 30 s watchdog -> 15 s deadline, under the kernels' 20 s bound
    reasons = dp.config_reasons(_cfg(8, 8, watchdog_timeout=30.0), None)
    assert reasons == [
        "glm5_3/dp: --watchdog-timeout 30 s leaves a wait deadline of 15 s, under "
        "the DP kernels' wait bound of 20 s; pass at least 40"
    ]
    assert dp.config_reasons(_cfg(8, 8, watchdog_timeout=40.0), None) == []


def test_the_toolchain_and_binding_are_checked(isa, monkeypatch):
    monkeypatch.setattr(spec, "toolchain_reasons", lambda: ["needs CuTe DSL"])
    monkeypatch.setattr(spec, "binding_reasons", lambda: ["binding lacks X"])
    assert dp.config_reasons(_cfg(8, 8), None) == [
        "glm5_3/dp: needs CuTe DSL",
        "glm5_3/dp: binding lacks X",
    ]


def test_a_slot_names_the_binding_members_this_sglang_lacks(monkeypatch):
    """dp.RELAYOUT / dp.KV_WRITE come from SGLang's megakernel DP-attention binding; on
    an SGLang without them the slots that read them decline, naming each."""
    mod = ModuleType("sglang.srt.kernel_plugins.nvidia.binding")
    mod.MegakernelBinding = type("MegakernelBinding", (), {})
    mod.DsaView = type("DsaView", (), {"kv_store_layout": property(lambda self: None)})
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    assert dp.binding_lacks(dp.RELAYOUT) == [
        "SGLang's megakernel binding has no MegakernelBinding.relayout_weights"
    ]
    assert dp.binding_lacks(dp.KV_WRITE) == [
        "SGLang's megakernel binding has no WriteView"
    ]
    mod.MegakernelBinding.relayout_weights = lambda self, specs: []
    mod.WriteView = type("WriteView", (), {})
    assert dp.binding_lacks(dp.RELAYOUT + dp.KV_WRITE) == []


def test_the_qkv_a_gather_and_push_run_only_when_listed(monkeypatch):
    from sgl_nvidia_mega.glm5_3 import runtime

    slots = ("dp.attn_tp_qkv_a_gather", "dp.attn_tp_qkv_a_push")
    for slot in slots:
        assert slot not in runtime.SHIPPED_SLOTS and slot in runtime.OPT_IN_SLOTS
    # listed, they are known slots
    monkeypatch.setattr(runtime, "SLOTS", frozenset({*slots, "dp.attn_tp_push"}))
    assert runtime.slot_reasons() == []


def test_the_early_input_norm_runs_only_when_listed(monkeypatch):
    from sgl_nvidia_mega.glm5_3 import runtime

    slot = "dp.attn_tp_input_norm_early"
    assert slot not in runtime.SHIPPED_SLOTS and slot in runtime.OPT_IN_SLOTS
    # the shipped default serves: no shipped slot needs an opt-in one
    monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
    assert runtime.slot_reasons() == []


def test_the_indexer_split_runs_only_when_listed(monkeypatch):
    from sgl_nvidia_mega.glm5_3 import runtime

    slot = "dp.attn_tp_indexer_split"
    assert slot not in runtime.SHIPPED_SLOTS and slot in runtime.OPT_IN_SLOTS
    monkeypatch.setattr(runtime, "SLOTS", frozenset({slot}))
    assert runtime.slot_reasons() == []


def test_a_slot_is_listed_only_when_the_slot_list_names_it(monkeypatch):
    from sgl_nvidia_mega.glm5_3 import runtime

    slot = "dp.attn_tp_uk_qpack"
    monkeypatch.setattr(runtime, "SLOTS", frozenset({slot}))
    monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    # the shipped default lists nothing
    assert not runtime.listed(slot)
    monkeypatch.setenv(runtime.SLOTS_ENV, slot)
    assert runtime.listed(slot)
    assert not runtime.listed("dp.push_a2a")


@pytest.mark.parametrize(
    "slots, why",
    [
        ({"dp.push_fused_tail"}, "slot 'dp.push_fused_tail' needs slot 'dp.push_a2a'"),
        (
            {"dp.attn_tp_qkv_a_push", "dp.attn_tp_push"},
            "slot 'dp.attn_tp_qkv_a_push' needs slot 'dp.attn_tp_qkv_a_gather'",
        ),
        (
            {"dp.attn_tp_input_norm_early", "dp.attn_tp_push"},
            "slot 'dp.attn_tp_input_norm_early' needs slot 'dp.attn_tp_qkv_a_push'",
        ),
        ({"dp.attn_tp_fused_rs_norm"}, "needs slot 'dp.attn_tp_push'"),
        (
            {"dp.attn_tp_oproj_push", "dp.attn_tp_push"},
            "slot 'dp.attn_tp_oproj_push' needs slot 'dp.attn_tp_fused_rs_norm'",
        ),
        ({"dp.typo"}, "unknown slot 'dp.typo'"),
    ],
)
def test_the_slot_list_is_checked_under_dp_attention(isa, monkeypatch, slots, why):
    from sgl_nvidia_mega.glm5_3 import runtime

    monkeypatch.setattr(runtime, "SLOTS", frozenset(slots))
    for reasons in (
        dp.config_reasons(_cfg(8, 4), None),
        spec._config_disable_reasons(_cfg(8, 4), None),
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
    assert any("sm_103" in r for r in dp.config_reasons(_cfg(8, 8), None))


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
    assert spec.ep_reasons(SimpleNamespace()) == []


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


def _build(monkeypatch, widths=(4, 8)):
    """The DP build with no slot requested (every group stock)."""
    from sgl_nvidia_mega.glm5_3 import runtime

    monkeypatch.setattr(runtime, "SLOTS", frozenset())
    _parallel(monkeypatch, attn_dp_enabled=True)
    ctx = SimpleNamespace(widths=widths, binding=None, tokens_per_request=widths[0])
    return spec._build(SimpleNamespace(capture_aux_hidden_states=False), None, ctx)


def test_without_slots_every_width_runs_the_stock_copy(monkeypatch, caplog):
    from sgl_nvidia_mega.glm5_3.dp import executor

    with caplog.at_level("INFO", logger=dp.logger.name):
        built = _build(monkeypatch)
    assert isinstance(built, executor.DpVerify) and built.widths == (4, 8)
    assert built.speculative_runtime_hooks is None and built.draft_loop is None
    want = "DP attention: widths [4, 8] on the stock step copy"
    assert built.summary() == want and want in caplog.text
    assert not any(p.serves() for p in built.providers.values())
    built.providers[8] = executor.DpProviders(mlp=object())
    assert built.summary() == (
        "DP attention: verify widths [8] on kernels; widths [4] on the stock step copy"
    )


class _Mode:
    def __init__(self, verify=True, idle=False):
        self.verify, self.idle = verify, idle

    def is_target_verify(self):
        return self.verify

    def is_idle(self):
        return self.idle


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
    "rows, fb, embeds",
    [
        (5, _batch(), None),  # not a built width
        (4, _batch(verify=False), None),  # not a target verify
        (4, _batch(tbo=True), None),  # two-batch overlap
        (4, _batch(), "embeds"),  # input embeddings
    ],
)
def test_plan_hands_back_what_the_stock_copy_does_not_reproduce(
    monkeypatch, capture, rows, fb, embeds
):
    from sgl_nvidia_mega.glm5_3.dp import executor
    from sgl_nvidia_mega.glm5_3.runtime import parity

    monkeypatch.setenv(parity.PARITY_ENV, "1")
    built = _build(monkeypatch)
    built.providers[4] = executor.DpProviders(mlp=object())
    capture.mode = capture.stream = True
    assert built.plan(_ids(rows), fb, embeds) is None
    capture.stream = False
    assert built.plan(_ids(rows), fb, embeds) is None


def test_plan_covers_every_captured_width_the_copy_reproduces(monkeypatch, capture):
    from sgl_nvidia_mega.glm5_3.dp import executor

    built = _build(monkeypatch)
    built.providers[8] = executor.DpProviders(mlp=object())
    capture.mode = capture.stream = True
    for rows in (4, 8):  # stock groups, and a width a family serves
        step = built.plan(_ids(rows), _batch())
        assert (step.mode, step.rows) == ("target_verify", rows)
    # the graph runner's eager warm-up runs before a capture run the groups too
    capture.stream = False
    step = built.plan(_ids(8), _batch())
    assert (step.mode, step.rows) == ("target_verify", 8)
    # other eager steps may differ across DP ranks (IDLE): SGLang's forward
    capture.mode = False
    assert built.plan(_ids(8), _batch()) is None


@pytest.mark.parametrize("switch", ["0", "1"])
def test_warm_up_runs_take_the_groups_or_the_parity_check(monkeypatch, capture, switch):
    from sgl_nvidia_mega.glm5_3.runtime import parity

    monkeypatch.setenv(parity.PARITY_ENV, switch)
    built = _build(monkeypatch)
    capture.mode = True
    step = built.plan(_ids(4), _batch())
    ran = []
    monkeypatch.setattr(parity, "run", lambda *a: ran.append("parity") or "p")
    monkeypatch.setattr(built, "_logits", lambda *a: ran.append("groups") or "g")
    built.forward(step, None, _ids(4), None, _batch())
    assert ran == (["parity"] if switch == "1" else ["groups"])
    # a captured step always runs the groups
    ran.clear()
    capture.stream = True
    built.forward(step, None, _ids(4), None, _batch())
    assert ran == ["groups"]


def _module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


class _Ctx:
    def __init__(self, log, name, value=None):
        self.log, self.name, self.value = log, name, value

    def __enter__(self):
        self.log.append(f"enter {self.name}")
        return self.value

    def __exit__(self, *exc):
        self.log.append(f"exit {self.name}")


# names of the tensors the fake layers return (log entries name them)
_NAMES: dict = {}


def _nm(x):
    return _NAMES.get(id(x), x)


def _fake_sglang(monkeypatch, log, *, piecewise=False):
    """The SGLang modules the stock step calls, recording each call in ``log``."""

    class Recorder:
        def with_current_layer(self, i):
            return _Ctx(log, f"layer {i}")

    class TopkShare:
        def __init__(self, fb, initial):
            log.append(f"topk_share({initial})")
            self.topk_indices = initial

        def update(self, topk):
            log.append(f"topk_share.update({topk})")
            self.topk_indices = topk if topk is not None else self.topk_indices

    class Bump:
        def __init__(self, buffer_size, dtype, device):
            log.append(f"BumpAllocator({buffer_size})")

    class MoE:
        pass

    class MLP:
        pass

    context = SimpleNamespace(
        maybe_input_scattered=lambda fb: _Ctx(log, "input_scattered"),
        clear_attn_inputs=lambda: log.append("clear_attn_inputs"),
    )
    _module(
        monkeypatch,
        "sglang.srt.eplb.expert_distribution",
        get_global_expert_distribution_recorder=Recorder,
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.attention.dsa.utils",
        maybe_prefetch_next_full_attention_kv=lambda fb, nxt: log.append(
            f"prefetch({nxt})"
        ),
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.attention.index_topk_share",
        IndexTopKShareState=TopkShare,
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.layer_boundary",
        get_attn_tp_context=lambda: context,
    )
    access = SimpleNamespace(buffer=lambda h: log.append(f"buffer({_nm(h)})") or h)
    batch = SimpleNamespace(
        start=lambda fb: log.append("residual.start"),
        complete_output=lambda h, fb: (
            log.append(f"complete_output({_nm(h)})") or f"c({_nm(h)})"
        ),
        final_norm=lambda h, fb, norm: (
            log.append(f"final_norm({h}, {norm})") or f"n({h})"
        ),
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.layer_boundary.residual",
        access=access,
        batch=batch,
    )
    _module(
        monkeypatch,
        "sglang.srt.model_executor.cuda_graph_config",
        Phase=SimpleNamespace(PREFILL="prefill"),
        Backend=SimpleNamespace(TC_PIECEWISE="tc_piecewise"),
        check_cuda_graph_backend=lambda phase, backend: piecewise,
    )
    _module(monkeypatch, "sglang.srt.utils.common", BumpAllocator=Bump)
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_parallel=lambda: SimpleNamespace(attn_tp_size=1, moe_dense_tp_size=1),
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.moe.moe_runner.base",
        moe_output_buffer_ctx=lambda buf: _Ctx(log, f"moe_output_buffer({_nm(buf)})"),
    )
    _module(
        monkeypatch,
        "sglang.srt.models.deepseek_v2",
        DeepseekV2MoE=MoE,
        DeepseekV2MLP=MLP,
    )
    return MoE, MLP


def _layer(log, i, mlp_cls, topk):
    class Boundary:
        input_on_attn_tp_slices = f"slices{i}"

        def __init__(self, name):
            self.name = name

        def prepare(self, h, fb, **kw):
            log.append(f"{self.name}.prepare({_nm(h)}, {sorted(kw.items())})")
            return f"{self.name}_in{i}"

        def finish(self, h, fb):
            log.append(f"{self.name}.finish({h})")
            return f"{self.name}_out{i}"

        def exit(self, fb):
            import torch

            out = torch.zeros(1)  # a layer output: its storage may take a MoE output
            _NAMES[id(out)] = f"h{i}"
            fin = SimpleNamespace(
                finish=lambda h: log.append(f"exit.finish({h})") or out
            )
            return _Ctx(log, f"{self.name}.exit", fin)

    class Attn:
        def maybe_use_decode_attn_tp(self, fb):
            return _Ctx(log, "decode_attn_tp")

        def __call__(self, **kw):
            log.append(
                f"self_attn({kw['hidden_states']}, {kw['input_on_attn_tp_slices']}, "
                f"prev={kw['prev_topk_indices']}, scaling={kw['llama_4_scaling']})"
            )
            return (f"attn{i}", topk) if topk else f"attn{i}"

    mlp = mlp_cls()
    mlp.experts = SimpleNamespace(moe_runner_config=SimpleNamespace(inplace=False))
    mlp.__class__.__call__ = lambda self, x, fb, gz: (
        log.append(f"mlp({x}, {gz})") or f"m{i}"
    )
    return SimpleNamespace(
        attn_boundary=Boundary("attn"),
        ffn_boundary=Boundary("ffn"),
        _resolve_gfx95_quant_format=lambda: "",
        self_attn=Attn(),
        mlp=mlp,
    )


@pytest.mark.parametrize("piecewise", [False, True])
def test_the_stock_step_runs_sglang_modules_in_the_decoder_order(
    monkeypatch, piecewise
):
    import torch

    from sgl_nvidia_mega.glm5_3.dp import executor

    log = []
    moe_cls, mlp_cls = _fake_sglang(monkeypatch, log, piecewise=piecewise)
    # a dense first layer that computes top-k, then a MoE layer that reuses it
    layers = [_layer(log, 0, mlp_cls, "topk0"), _layer(log, 1, moe_cls, None)]
    inner = SimpleNamespace(
        embed_tokens=lambda ids: log.append("embed") or "emb",
        start_layer=0,
        end_layer=2,
        layers=layers,
        next_full_attention_layer_id={0: 1},
        norm="norm",
        gemm_output_zero_allocator_size=0,
    )
    lm = SimpleNamespace(
        model=inner,
        lm_head="head",
        logits_processor=lambda ids, h, head, fb, aux: (
            log.append(f"logits({h}, {head}, {aux})") or "out"
        ),
    )
    built = executor.DpVerify(lm, {4: executor.DpProviders()}, widths=(4,))
    fb = _batch()
    out = built.run_stock(SimpleNamespace(view=None), _ids(4), torch.zeros(4), fb)
    assert out == "out"

    def layer(i, h, prev, topk, mlp):
        enter = [] if piecewise else [f"enter layer {i}"]
        leave = [] if piecewise else [f"exit layer {i}"]
        # an out-of-place MoE may write into the layer input's storage (a tensor)
        moe = mlp == "MoE" and h != "emb"
        buffer = [f"enter moe_output_buffer({h})"] if moe else []
        buffer_exit = [f"exit moe_output_buffer({h})"] if moe else []
        gz = None
        return [
            *enter,
            f"buffer({h})",
            f"attn.prepare({h}, [('capture_gathered', None), ('quant_format', '')])",
            "enter decode_attn_tp",
            f"self_attn(attn_in{i}, slices{i}, prev={prev}, scaling=None)",
            "exit decode_attn_tp",
            "clear_attn_inputs",
            f"prefetch({ {0: 1}.get(i) })",
            f"attn.finish(attn{i})",
            f"ffn.prepare(attn_out{i}, [])",
            "enter ffn.exit",
            *buffer,
            f"mlp(ffn_in{i}, {gz})",
            *buffer_exit,
            "exit ffn.exit",
            f"exit.finish(m{i})",
            f"topk_share.update({topk})",
            *leave,
        ]

    assert log == [
        "enter input_scattered",
        "BumpAllocator(4)",
        "embed",
        "residual.start",
        "topk_share(None)",
        *layer(0, "emb", None, "topk0", "MLP"),
        *layer(1, "h0", "topk0", None, "MoE"),
        "complete_output(h1)",
        "final_norm(c(h1), norm)",
        "exit input_scattered",
        "logits(n(c(h1)), head, None)",
    ]


class _DraftMode:
    def __init__(self, extend=False, decode=False):
        self.extend, self.decode = extend, decode

    def is_draft_extend_v2(self):
        return self.extend

    def is_decode(self):
        return self.decode

    def is_idle(self):
        return False


class _ExtendInput:
    def __init__(self, kv_only):
        self.kv_only = kv_only


def _draft_fakes(monkeypatch):
    _module(
        monkeypatch,
        "sglang.srt.speculative.eagle_info",
        EagleDraftExtendInput=_ExtendInput,
    )


def _draft(monkeypatch, slots=frozenset()):
    from sgl_nvidia_mega.glm5_3 import runtime

    monkeypatch.setattr(runtime, "SLOTS", frozenset(slots))
    _parallel(monkeypatch, attn_dp_enabled=True)
    _draft_fakes(monkeypatch)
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

    built = _draft(monkeypatch)
    assert isinstance(built, DpDraft) and built.widths == (6, 12)
    assert built.speculative_runtime_hooks is None and built.draft_sampler is None
    fb = SimpleNamespace(forward_mode=mode, spec_info=spec_info)
    capture.stream = True
    step = built.plan(_ids(4), fb)
    assert (step and (step.mode, step.rows)) == (want and (want, 4))
    # off the width grid (one row a request), never on a PP stage
    assert built.plan(_ids(0), fb) is None
    assert built.plan(_ids(4), fb, pp_proxy_tensors=object()) is None
    # eager steps run SGLang's forward (warm-up runs only under the parity switch)
    capture.stream, capture.mode = False, True
    assert built.plan(_ids(4), fb) is None


def test_the_parity_switch_covers_the_draft_warm_up(monkeypatch, capture):
    from sgl_nvidia_mega.glm5_3.runtime import parity

    monkeypatch.setenv(parity.PARITY_ENV, "1")
    built = _draft(monkeypatch)
    fb = SimpleNamespace(forward_mode=_DraftMode(decode=True), spec_info=None)
    capture.mode = True
    step = built.plan(_ids(4), fb)
    assert step.mode == "draft_decode"
    monkeypatch.setattr(parity, "run_draft", lambda *a: "parity")
    assert built.forward(step, None, _ids(4), None, fb) == "parity"


def test_the_draft_router_takes_the_tiny_gemm_with_the_slot(monkeypatch, caplog):
    from sgl_nvidia_mega.glm5_3.dp import draft as dp_draft
    from sgl_nvidia_mega.glm5_3.dp import executor, moe

    with caplog.at_level("INFO", logger=dp_draft.logger.name):
        assert type(_draft(monkeypatch).providers.mlp) is executor.DpMlp
        assert moe.router_tiny_gemm_summary() not in caplog.text
        group = _draft(monkeypatch, {"dp.router_tiny_gemm"}).providers.mlp
    assert isinstance(group, moe.PushMoe) and group.transport is None
    assert group.router_rows == moe.ROUTER_TINY_GEMM_MAX_ROWS
    assert f"GLM-5.3 draft {moe.router_tiny_gemm_summary()}" in caplog.text


def test_the_draft_step_runs_the_nextn_forward_in_order(monkeypatch, capture):
    import torch

    from sgl_nvidia_mega.glm5_3.dp import draft as dp_draft

    log = []

    class Share:
        @classmethod
        def from_mtp_carry(cls, fb):
            log.append("from_mtp_carry")
            share = cls()
            share.topk_indices = "carry"
            return share

        def update(self, topk):
            log.append(f"update({topk})")

        def publish(self):
            log.append("publish")

    class Recorder:
        def disable_this_region(self):
            return _Ctx(log, "no_recording")

    _module(
        monkeypatch,
        "sglang.srt.eplb.expert_distribution",
        get_global_expert_distribution_recorder=Recorder,
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.attention.index_topk_share",
        IndexTopKShareState=Share,
    )
    batch = SimpleNamespace(
        start=lambda fb: log.append("start"),
        complete_output=lambda h, fb: log.append(f"complete_output({h})") or "c",
        final_norm=lambda h, fb, norm: log.append(f"final_norm({h}, {norm})") or "n",
    )
    _module(monkeypatch, "sglang.srt.layers.layer_boundary.residual", batch=batch)
    _module(monkeypatch, "sglang.srt.utils.common", BumpAllocator=lambda **kw: "za")
    monkeypatch.setattr(
        dp_draft,
        "run_layer",
        lambda providers, layer, h, prev, nxt, step: (
            log.append(
                f"layer({layer}, {h}, prev={prev}, next={nxt}, za={step.zero_allocator})"
            )
            or ("h", "topk")
        ),
    )
    model = SimpleNamespace(
        embed_input_ids=lambda ids, fb: log.append("embed") or torch.zeros(4, 2),
        _project_with_target_hidden=lambda h, forward_batch: (
            log.append("eh_proj") or "x"
        ),
        decoder="decoder",
        shared_head=SimpleNamespace(norm="head_norm"),
    )
    nextn = SimpleNamespace(
        model=model,
        lm_head="lm_head",
        logits_processor=lambda ids, h, head, fb: (
            log.append(f"logits({h}, {head})") or "out"
        ),
    )
    built = dp_draft.DpDraft(nextn, (6,), _stock_providers())
    fb = SimpleNamespace(forward_mode=_DraftMode(decode=True), spec_info=None)
    capture.stream = True
    assert (
        built.forward(_draft_step("draft_decode", 4), None, _ids(4), "pos", fb) == "out"
    )
    assert log == [
        "embed",
        "eh_proj",
        "start",
        "from_mtp_carry",
        "enter no_recording",
        "layer(decoder, x, prev=carry, next=None, za=za)",
        "exit no_recording",
        "complete_output(h)",
        "final_norm(c, head_norm)",
        "update(topk)",
        "publish",
        "logits(n, lm_head)",
    ]


def _stock_providers():
    from sgl_nvidia_mega.glm5_3.dp import executor

    return executor.DpProviders()


def _draft_step(mode, rows):
    return SimpleNamespace(mode=mode, rows=rows, view=None)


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


@pytest.mark.parametrize(
    "flags, push_rows, refused, want_layers, want_rows",
    [
        ({"qkv_a_push": 1}, [1, 2, 4], {}, {10, 11}, [1, 2, 4]),
        ({"qkv_a_push": 1}, [1, 2], {11: ["forward hooks"]}, {10}, [1, 2]),
        ({}, None, {}, None, None),  # no qkv_a push: nothing to trigger
    ],
)
def test_the_early_input_norm_serves_the_push_layers_sglangs_jit_norm_runs(
    monkeypatch, caplog, flags, push_rows, refused, want_layers, want_rows
):
    import torch

    from sgl_nvidia_mega.glm5_3 import dp as dp_mod
    from sgl_nvidia_mega.glm5_3.dp import hops
    from sgl_nvidia_mega.glm5_3.sm103.attn_tp import rmsnorm_early

    built = []
    monkeypatch.setattr(
        rmsnorm_early,
        "reasons",
        lambda norm, dtype: (
            refused.get(norm, []) if dtype is torch.bfloat16 else ["dtype"]
        ),
    )
    monkeypatch.setattr(
        rmsnorm_early,
        "build",
        lambda hidden, dtype, rows: (
            built.append((hidden, dtype, list(rows))) or "built"
        ),
    )
    layers = [
        SimpleNamespace(input_layernorm=i, self_attn=SimpleNamespace(layer_id=i))
        for i in (9, 10, 11)
    ]
    model = SimpleNamespace(
        model=SimpleNamespace(layers=layers, start_layer=0, end_layer=3),
        config=SimpleNamespace(hidden_size=6144),
    )
    h = hops.TpHops(slice_inputs=frozenset({10, 11}))
    attention = SimpleNamespace(pushes_qkv_a="pushes")
    caplog.set_level("INFO")
    dp_mod._early_norm(model, h, attention, flags, push_rows, rank0=True)
    if want_layers is None:
        assert h.early_norm is None and built == []
        assert "not applied: no qkv_a push GEMM" in caplog.text
    else:
        assert h.early_norm == (frozenset(want_layers), "pushes")
        assert built == [(6144, torch.bfloat16, want_rows)]
    if refused:
        assert "layer 11: forward hooks" in caplog.text
