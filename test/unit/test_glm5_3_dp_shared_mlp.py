# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DP-attention shared expert with its gate_up GEMM and SiLU-mul in one launch
(glm5_3/dp/shared_mlp.py), on CPU with SGLang, FlashInfer and the kernel launcher faked:

- each setup the fused launch cannot reproduce is refused, by name and layer;
- the tactic lookup replays SGLang's low-M take and FlashInfer's pick: it names the
  warp split-K tactic exactly when SGLang's GEMM would run that kernel;
- a call runs the fused launch, then down_proj, when the lookup names warp split-K and
  the widened tactic was compiled; else gate_up, the activation and down_proj;
- the widened tactic keeps k_tile and takes the deepest legal ring;
- the build compiles every candidate tactic at every requested row count SGLang's
  low-M path takes, and refuses a model with a refused layer.

On an SM100 / SM103 GPU with CuTe DSL and a FlashInfer the slot serves (skipped
elsewhere), with SGLang's and FlashInfer's own code:

- at every warp split-K tactic FlashInfer can run, the kernel writes what FlashInfer's
  GEMM followed by SGLang's ``silu_and_mul`` writes, bit for bit;
- under CUDA graph capture, before and after FlashInfer's autotune, the fused call
  writes what SGLang's low-M BF16 GEMM and ``silu_and_mul`` write, bit for bit.
"""

import contextlib
import dataclasses
import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3.dp import shared_mlp

BF16 = torch.bfloat16
N, K = 64, 256
CPU = torch.device("cpu")


def _module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


class _Cuda(torch.Tensor):
    """A CPU tensor that reads as a CUDA one (the lookup's operand checks)."""

    @property
    def is_cuda(self):
        return True


@dataclasses.dataclass(frozen=True)
class _FiTactic:
    """FlashInfer's WarpSplitKTactic."""

    output_tile: int
    token_tile: int
    k_tile: int
    stages: int
    b_loader_warps: int


@dataclasses.dataclass(frozen=True)
class _Tactic:
    """The kernel module's WarpSplitKTactic."""

    output_tile: int
    token_tile: int
    k_tile: int
    stages: int
    b_loader_warps: int


@pytest.fixture
def sg(monkeypatch):
    """SGLang, FlashInfer and the kernel module, faked; every call appends to sg.log."""
    log = []
    state = SimpleNamespace(
        log=log,
        capture=True,
        capturing=False,
        # the fake kernel's deepest 32-wide ring per k_tile
        max_stages={256: 9, 128: 16},
        compiled=set(),
        tune={},
    )

    class UnquantizedLinearMethod:
        pass

    class MergedColumnParallelLinear(torch.nn.Module):
        def __init__(self, n=N, k=K, dtype=BF16):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.zeros(n, k, dtype=dtype), requires_grad=False
            )
            self.bias = None
            self.quant_method = UnquantizedLinearMethod()

        def forward(self, x):
            log.append(("gate_up", x.shape[0]))
            return torch.ones(x.shape[0], self.weight.shape[0], dtype=BF16), None

    class SiluAndMul:
        def __init__(self):
            self._forward_method = None

        def forward_cuda(self, x):
            raise AssertionError("called through __call__")

        def forward_native(self, x):
            raise AssertionError("called through __call__")

        def __call__(self, x):
            log.append(("act", tuple(x.shape)))
            return torch.full((x.shape[0], x.shape[1] // 2), 2.0, dtype=BF16)

    class DeepseekV2MoE:
        pass

    def moe(n=N, k=K):
        mlp = SimpleNamespace(
            is_replicated=True,
            gate_up_proj=MergedColumnParallelLinear(n, k),
            down_proj=lambda x: (log.append(("down", tuple(x.shape))), (x + 1, None))[
                1
            ],
            act_fn=SiluAndMul(),
            swiglu_limit=None,
            use_fused_clamp_act_mul=False,
        )
        layer = DeepseekV2MoE()
        layer.shared_experts = mlp
        layer.num_fused_shared_experts = 0
        return layer

    class Runner:
        def __init__(self, name):
            self.name, self.ok, self.compatible = name, True, True

        def supports_inputs(self, inputs):
            return self.ok

        def is_tactic_compatible(self, inputs, tactic):
            return self.compatible

        def __repr__(self):
            return self.name

    class CuteDSLBf16Runner(Runner):
        pass

    warp, direct = CuteDSLBf16Runner("warp"), CuteDSLBf16Runner("direct")
    state.warp, state.direct, state.runners = warp, direct, [warp, direct]

    class Tuner:
        is_tuning_mode = False
        _effective_skip_ops = frozenset()
        pick = (warp, (16, 8, 256, 16, 2))

        def choose_one(self, op, runners, config, inputs):
            log.append(("choose_one", op, tuple(runners), config, inputs))
            return self.pick

    tuner = Tuner()
    unquant = _module(
        monkeypatch,
        "sglang.srt.layers.quantization.unquant",
        UnquantizedLinearMethod=UnquantizedLinearMethod,
        _mm_bf16=object(),
        _flashinfer_autotuner=tuner,
        _BF16_LOW_M_AUTOTUNE_MAX_M=16,
        _CUTE_DSL_BF16_CTA_K=128,
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.linear",
        MergedColumnParallelLinear=MergedColumnParallelLinear,
    )
    _module(monkeypatch, "sglang.srt.layers.activation", SiluAndMul=SiluAndMul)
    _module(monkeypatch, "sglang.srt.models.deepseek_v2", DeepseekV2MoE=DeepseekV2MoE)
    _module(
        monkeypatch,
        "sglang.srt.model_executor.runner_utils.capture_mode",
        get_is_capture_mode=lambda: state.capture,
    )
    _module(
        monkeypatch,
        "sglang.srt.model_executor.runner_utils.prefill_graph",
        is_in_prefill_graph_scope=lambda: False,
    )
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_parallel=lambda: SimpleNamespace(tp_rank=0),
    )

    def warp_runner(compute_capability, *auto_pdl):
        log.append(("warp_runner", compute_capability, *auto_pdl))
        return warp

    gemm_base = _module(
        monkeypatch,
        "flashinfer.gemm.gemm_base",
        _get_stream_cache_buf=lambda name, size, device: f"{name}[{size}]",
        DEFAULT_WORKSPACE_SIZE=40 << 20,
        _cute_dsl_bf16_runners=lambda inputs: list(state.runners),
        _BF16_GEMM_SM100_TUNING_CONFIG="bf16_config",
        _CuteDSLBf16Runner=CuteDSLBf16Runner,
        _cute_dsl_warp_splitk_bf16_gemm_runner=warp_runner,
    )
    flashinfer = _module(monkeypatch, "flashinfer", __version__="0.7.4+cu130")
    flashinfer.gemm = _module(monkeypatch, "flashinfer.gemm", gemm_base=gemm_base)

    def default_tactic(m, n, k):
        return _FiTactic(32, 8 if m <= 8 else 16, 256, 9, 2)

    def autotune_tactics(m, n, k):
        log.append(("autotune_tactics", m, n, k))
        return state.tune.get(m, [])

    _module(monkeypatch, "flashinfer.gemm.kernels")
    _module(
        monkeypatch,
        "flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk",
        default_tactic=default_tactic,
        autotune_tactics=autotune_tactics,
    )

    def validate_tactic(tactic, m, n, k):
        if not 2 <= tactic.stages <= state.max_stages[tactic.k_tile]:
            raise ValueError(f"invalid stages={tactic.stages}")

    def compile_silu_mul(device_index, m, n, k, tactic, pdl):
        log.append(("compile", device_index, m, n, k, tactic, pdl))
        state.compiled.add((device_index, m, n, k, tactic, pdl))

    def run_warp_splitk_silu_mul(a, b, out, pdl, tactic):
        log.append(("fused", a.shape[0], tuple(b.shape), tuple(out.shape), pdl, tactic))
        return out.fill_(7.0)

    _module(
        monkeypatch,
        "sgl_nvidia_mega.glm5_3.sm103.ep.warp_splitk",
        WarpSplitKTactic=_Tactic,
        validate_tactic=validate_tactic,
        compile_silu_mul=compile_silu_mul,
        silu_mul_compiled=lambda *key: key in state.compiled,
        run_warp_splitk_silu_mul=run_warp_splitk_silu_mul,
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: (10, 3)
    )
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: state.capturing
    )
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    for cached in (shared_mlp.widen, shared_mlp._log_fused, shared_mlp._log_stock):
        cached.cache_clear()

    state.unquant, state.tuner, state.flashinfer = unquant, tuner, flashinfer
    state.moe, state.linear, state.act_cls = moe, MergedColumnParallelLinear, SiluAndMul
    state.moe_cls = DeepseekV2MoE
    yield state
    for cached in (shared_mlp.widen, shared_mlp._log_fused, shared_mlp._log_stock):
        cached.cache_clear()


def _x(rows, k=K):
    return torch.zeros(rows, k, dtype=BF16).as_subclass(_Cuda)


def _model(sg, mlps):
    """A decoder whose layer i has mlps[i] (None: a dense layer)."""
    layers = [
        SimpleNamespace(layer_id=i, mlp=m if m is not None else object())
        for i, m in enumerate(mlps)
    ]
    return SimpleNamespace(
        model=SimpleNamespace(layers=layers, start_layer=0, end_layer=len(layers))
    )


def _built(rows=(5,), compiled=()):
    probes = {(CPU, N): torch.empty(16, N, dtype=BF16)}
    return shared_mlp.SharedGateUpSilu(probes, ((N, K),), tuple(rows), len(compiled))


def _calls(sg, *kinds):
    return [c for c in sg.log if c[0] in kinds]


# -- admission ------------------------------------------------------------------------


def test_a_replicated_bf16_shared_expert_is_admitted(sg):
    assert shared_mlp.refusal(sg.moe()) is None


def _set(path, value):
    def apply(sg, moe, monkeypatch):
        *owners, name = path.split(".")
        obj = moe
        for owner in owners:
            obj = getattr(obj, owner)
        monkeypatch.setattr(obj, name, value)

    return apply


def _unquant(name, value):
    return lambda sg, moe, mp: mp.setattr(sg.unquant, name, value)


def _wrapped(sg, moe, monkeypatch):
    class LoRAWrapper(sg.linear):
        pass

    moe.shared_experts.gate_up_proj = LoRAWrapper()


def _fp16(sg, moe, monkeypatch):
    moe.shared_experts.gate_up_proj = sg.linear(dtype=torch.float16)


def _rows(sg, moe, monkeypatch):
    moe.shared_experts.gate_up_proj = sg.linear(n=48)


def _native(sg, moe, monkeypatch):
    act = moe.shared_experts.act_fn
    act._forward_method = act.forward_native


@pytest.mark.parametrize(
    "words, setup",
    [
        ("no separate shared expert", _set("shared_experts", None)),
        ("no separate shared expert", _set("num_fused_shared_experts", 1)),
        ("tensor-parallel", _set("shared_experts.is_replicated", False)),
        ("LoRAWrapper", _wrapped),
        ("unquantized BF16", _set("shared_experts.gate_up_proj.quant_method", 0)),
        ("unquantized BF16", _fp16),
        ("bias", _set("shared_experts.gate_up_proj.bias", torch.zeros(N))),
        ("rows (48) are not a multiple of 32", _rows),
        ("swiglu_limit", _set("shared_experts.swiglu_limit", 7.0)),
        ("ROCm", _set("shared_experts.use_fused_clamp_act_mul", True)),
        ("SiluAndMul's CUDA kernel", _native),
        ("SiluAndMul's CUDA kernel", _set("shared_experts.act_fn", lambda x: x)),
    ],
)
def test_each_setup_the_fused_launch_cannot_reproduce_is_refused(
    sg, monkeypatch, words, setup
):
    moe = sg.moe()
    setup(sg, moe, monkeypatch)
    assert words in shared_mlp.refusal(moe)


@pytest.mark.parametrize(
    "version", ["0.7.4+cu130", "0.7.5.post1", "0.7.6", "0.7.6+cu130", "0.7.6.post1"]
)
def test_a_validated_flashinfer_keeps_the_slot(sg, monkeypatch, version):
    monkeypatch.setattr(sg.flashinfer, "__version__", version)
    assert shared_mlp.declined() is None
    assert shared_mlp.refusal(sg.moe()) is None


@pytest.mark.parametrize("version", ["0.7.5", "0.7.7", ""])
def test_another_flashinfer_declines_the_slot_without_refusing_the_layer(
    sg, monkeypatch, version
):
    monkeypatch.setattr(sg.flashinfer, "__version__", version)
    why = shared_mlp.declined()
    assert f"FlashInfer {version or '<unknown>'}:" in why
    assert "validated on 0.7.4, 0.7.5.post1, 0.7.6" in why
    # the version is the install's, not the layer's: the model is not refused for it
    assert shared_mlp.refusal(sg.moe()) is None


def test_no_autotuned_low_m_mm_bf16_declines_the_slot(sg, monkeypatch):
    moe = sg.moe()
    _unquant("_mm_bf16", None)(sg, moe, monkeypatch)
    assert "no autotuned low-M mm_bf16" in shared_mlp.declined()
    assert shared_mlp.refusal(moe) is None


def test_the_refusals_name_each_reason_with_its_layers(sg, monkeypatch):
    biased = [sg.moe() for _ in range(2)]
    for moe in biased:
        moe.shared_experts.gate_up_proj.bias = torch.zeros(N)
    model = _model(sg, [None, sg.moe(), *biased])
    assert shared_mlp.refusals(model) == ["MoE layers [2, 3]: gate_up_proj has a bias"]
    assert shared_mlp.refusals(_model(sg, [None, sg.moe()])) == []


# -- the tactic lookup ----------------------------------------------------------------


def _lookup(sg, rows=5, weight=None, x=None):
    weight = sg.moe().shared_experts.gate_up_proj.weight if weight is None else weight
    out = torch.empty(rows, weight.shape[0], dtype=BF16)
    return shared_mlp.low_m_warp_splitk_tactic(
        _x(rows) if x is None else x, weight, out
    ), out


def test_the_lookup_names_flashinfers_cached_warp_splitk_pick(sg):
    got, out = _lookup(sg)
    assert got == (16, 8, 256, 16, 2)
    [(_, op, runners, config, inputs)] = _calls(sg, "choose_one")
    assert (op, runners, config) == ("bf16_gemm", (sg.warp, sg.direct), "bf16_config")
    a, b, bias, pdl, o, workspace = inputs
    assert a.shape == (5, K) and b.shape == (K, N) and b.stride() == (1, K)
    assert o is out and (bias, pdl) == (None, True)
    assert workspace == f"mm_bf16_workspace[{40 << 20}]"
    # FlashInfer's warp runner for SM103 without auto PDL, as _cute_dsl_bf16_runners
    assert _calls(sg, "warp_runner") == [("warp_runner", 103, False)]


@pytest.mark.parametrize("version", ["0.7.5.post1", "0.7.6+cu130"])
@pytest.mark.parametrize(
    "skip, op",
    [(frozenset(), "bf16_gemm_pdl"), (frozenset({"bf16_gemm"}), "bf16_gemm")],
)
def test_from_flashinfer_075_the_lookup_reads_the_pdl_op_and_runner(
    sg, version, skip, op
):
    """From 0.7.5, FlashInfer tunes a pdl=True mm_bf16 under its own op (unless
    "bf16_gemm" is skipped) and builds its warp runner from the compute capability
    alone."""
    sg.flashinfer.__version__ = version
    sg.tuner._effective_skip_ops = skip
    assert _lookup(sg)[0] == (16, 8, 256, 16, 2)
    [(_, got_op, runners, config, _inputs)] = _calls(sg, "choose_one")
    assert (got_op, runners, config) == (op, (sg.warp, sg.direct), "bf16_config")
    assert _calls(sg, "warp_runner") == [("warp_runner", 103)]


def test_the_lookup_reads_the_default_tactic_without_a_cached_pick(sg):
    sg.tuner.pick = (sg.warp, -1)
    assert _lookup(sg, rows=12)[0] == (32, 16, 256, 9, 2)


def test_an_incompatible_cached_pick_falls_back_to_the_first_runner(sg):
    sg.warp.compatible = False
    assert _lookup(sg)[0] == (32, 8, 256, 9, 2)  # warp first: its default tactic
    sg.runners = [sg.direct, sg.warp]
    assert _lookup(sg)[0] is None


def test_a_pick_on_another_runner_is_not_warp_splitk(sg):
    sg.tuner.pick = (sg.direct, (64, 1, 1))
    assert _lookup(sg)[0] is None


@pytest.mark.parametrize("taken", ["capture mode", "stream capture"])
def test_the_lookup_follows_sglangs_low_m_take(sg, taken):
    sg.capture = taken == "capture mode"
    sg.capturing = taken == "stream capture"
    assert _lookup(sg)[0] == (16, 8, 256, 16, 2)


@pytest.mark.parametrize(
    "case",
    ["no mm_bf16", "autotuning", "eager", "17 rows", "K % 128", "strided", "grad"],
)
def test_the_lookup_names_nothing_where_sglang_does_not_take_mm_bf16(sg, case):
    weight, x, rows = None, None, 5
    if case == "no mm_bf16":
        sg.unquant._mm_bf16 = None
    elif case == "autotuning":
        sg.tuner.is_tuning_mode = True
    elif case == "eager":
        sg.capture = False
    elif case == "17 rows":
        rows = 17
    elif case == "K % 128":
        weight, x = torch.zeros(N, 192, dtype=BF16), _x(5, k=192)
    elif case == "strided":
        x = torch.zeros(K, 5, dtype=BF16).as_subclass(_Cuda).T
    elif case == "grad":
        weight = torch.zeros(N, K, dtype=BF16, requires_grad=True)
    assert _lookup(sg, rows, weight, x)[0] is None
    assert _calls(sg, "choose_one") == []


# -- the call -------------------------------------------------------------------------

FUSED = _Tactic(32, 8, 256, 9, 2)  # (16, 8, 256, 16, 2) widened (fake ring cap 9)


def test_a_warp_splitk_call_runs_the_fused_launch_then_down_proj(sg, caplog):
    sg.compiled.add((None, 5, N, K, FUSED, True))
    caplog.set_level(logging.INFO, logger=shared_mlp.__name__)
    built = _built()
    out = built.shared_experts(sg.moe(), _x(5))
    kinds = [c[0] for c in _calls(sg, "choose_one", "gate_up", "act", "fused", "down")]
    assert kinds == ["choose_one", "fused", "down"]
    assert _calls(sg, "fused") == [("fused", 5, (K, N), (5, N // 2), True, FUSED)]
    # the lookup's out operand is the probe's rows
    probe = built.probes[(CPU, N)]
    assert _calls(sg, "choose_one")[0][4][4].data_ptr() == probe.data_ptr()
    assert out.shape == (5, N // 2) and bool((out == 8).all())
    assert "runs SiLU-mul in the warp split-K epilogue" in caplog.text


def test_another_kernel_runs_gate_up_the_activation_and_down_proj(sg):
    sg.tuner.pick = (sg.direct, (64, 1, 1))
    out = _built().shared_experts(sg.moe(), _x(5))
    kinds = [c[0] for c in _calls(sg, "gate_up", "act", "fused", "down")]
    assert kinds == ["gate_up", "act", "down"]
    assert out.shape == (5, N // 2) and bool((out == 3).all())


def test_a_pick_not_compiled_at_build_runs_the_stock_path_and_warns(sg, caplog):
    out = _built().shared_experts(sg.moe(), _x(5))
    kinds = [c[0] for c in _calls(sg, "gate_up", "act", "fused", "down")]
    assert kinds == ["gate_up", "act", "down"] and bool((out == 3).all())
    assert "was not compiled at build" in caplog.text


def test_a_pick_without_a_legal_32_wide_ring_runs_the_stock_path_and_warns(sg, caplog):
    sg.max_stages[256] = 1
    _built().shared_experts(sg.moe(), _x(5))
    assert [c[0] for c in _calls(sg, "gate_up", "fused")] == ["gate_up"]
    assert "no legal 32-feature variant" in caplog.text


def test_torch_compile_tracing_runs_the_stock_path(sg, monkeypatch):
    sg.compiled.add((None, 5, N, K, FUSED, True))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    _built().shared_experts(sg.moe(), _x(5))
    assert [c[0] for c in _calls(sg, "choose_one", "gate_up", "fused")] == ["gate_up"]


def test_no_rows_or_fused_shared_experts_run_nothing(sg):
    assert _built().shared_experts(sg.moe(), _x(0)) is None
    moe = sg.moe()
    moe.num_fused_shared_experts = 1
    assert _built().shared_experts(moe, _x(5)) is None
    assert sg.log == []


# -- widening -------------------------------------------------------------------------


def test_the_widened_tactic_keeps_k_tile_and_takes_the_deepest_legal_ring(sg):
    assert shared_mlp.widen((32, 16, 256, 9, 2), 14, N, K) == _Tactic(32, 16, 256, 9, 2)
    assert shared_mlp.widen((16, 8, 256, 16, 2), 8, N, K) == _Tactic(32, 8, 256, 9, 2)
    assert shared_mlp.widen((16, 8, 128, 16, 1), 8, N, K) == _Tactic(32, 8, 128, 16, 1)
    sg.max_stages[256] = 1
    shared_mlp.widen.cache_clear()
    assert shared_mlp.widen((16, 8, 256, 16, 2), 8, N, K) is None


# -- the build ------------------------------------------------------------------------


def test_the_build_compiles_every_candidate_at_every_low_m_row_count(sg):
    sg.tune = {
        4: [_FiTactic(16, 8, 256, 16, 2), _FiTactic(32, 8, 128, 12, 1)],
        12: [_FiTactic(32, 8, 128, 12, 1)],
        16: [_FiTactic(16, 8, 256, 16, 2), _FiTactic(32, 16, 256, 9, 2)],
    }
    model = _model(sg, [None, sg.moe(), sg.moe()])
    built = shared_mlp.build(model, [16, 4, 20, 12, 4])
    # FlashInfer's tactics at each row count's buckets: itself and the next power of two
    assert [c[1] for c in _calls(sg, "autotune_tactics")] == [4, 12, 16, 16]
    compiled = {(c[2], c[5]) for c in _calls(sg, "compile")}
    assert compiled == {
        (4, _Tactic(32, 8, 256, 9, 2)),  # default, and (16, 8, 256, 16, 2) widened
        (4, _Tactic(32, 8, 128, 12, 1)),
        (12, _Tactic(32, 16, 256, 9, 2)),  # default
        (12, _Tactic(32, 8, 128, 12, 1)),
        (12, _Tactic(32, 8, 256, 9, 2)),
        (16, _Tactic(32, 16, 256, 9, 2)),
        (16, _Tactic(32, 8, 256, 9, 2)),
    }
    # one gate_up shape, each kernel once, all at PDL on the weight's device
    assert len(_calls(sg, "compile")) == 7
    assert {(c[1], c[3], c[4], c[6]) for c in _calls(sg, "compile")} == {
        (None, N, K, True)
    }
    assert built.rows == (4, 12, 16) and built.kernels == 7
    assert built.probes[(CPU, N)].shape == (16, N)
    assert "[64, 256]" in built.summary() and "[4, 12, 16] rows" in built.summary()
    # a built row count then fuses without compiling
    sg.log.clear()
    built.shared_experts(sg.moe(), _x(4))
    assert [c[0] for c in _calls(sg, "compile", "fused", "gate_up")] == ["fused"]


def test_the_build_refuses_a_model_with_a_refused_layer(sg):
    biased = sg.moe()
    biased.shared_experts.gate_up_proj.bias = torch.zeros(N)
    with pytest.raises(ValueError, match=r"MoE layers \[2\]: gate_up_proj has a bias"):
        shared_mlp.build(_model(sg, [None, sg.moe(), biased]), [4])
    assert _calls(sg, "compile") == []


# -- the kernel module's own checks (where cutlass imports) ---------------------------


def _kernel_module():
    pytest.importorskip("cutlass")
    return pytest.importorskip("sgl_nvidia_mega.glm5_3.sm103.ep.warp_splitk")


def test_the_kernel_rules_widen_glm53_shared_gate_up_picks():
    ws = _kernel_module()
    shared_mlp.widen.cache_clear()
    try:
        kept = shared_mlp.widen((32, 16, 256, 9, 2), 14, 4096, 6144)
        assert kept == ws.WarpSplitKTactic(32, 16, 256, 9, 2)
        # a 16-wide pick at its deepest ring does not fit at 32 features: the widened
        # tactic keeps k_tile and the deepest ring that fits
        widened = shared_mlp.widen((16, 8, 256, 16, 2), 8, 4096, 6144)
        assert (widened.output_tile, widened.k_tile) == (32, 256)
        ws.validate_tactic(widened, 8, 4096, 6144)
        deeper = ws.WarpSplitKTactic(32, 8, 256, widened.stages + 1, 2)
        with pytest.raises(ValueError):
            ws.validate_tactic(deeper, 8, 4096, 6144)
    finally:
        shared_mlp.widen.cache_clear()


def test_the_kernel_takes_only_32_feature_bf16_cuda_operands():
    ws = _kernel_module()
    with pytest.raises(ValueError, match="output_tile 32"):
        ws.compile_silu_mul(
            0, 8, 4096, 6144, ws.WarpSplitKTactic(16, 8, 256, 9, 2), True
        )
    weight = torch.zeros(4096, 6144, dtype=BF16)
    out = torch.empty(8, 2048, dtype=BF16)
    with pytest.raises(ValueError, match="CUDA"):
        ws.run_warp_splitk_silu_mul(
            torch.zeros(8, 6144, dtype=BF16),
            weight.T,
            out,
            True,
            ws.WarpSplitKTactic(32, 8, 256, 9, 2),
        )


# -- on an SM100 / SM103 GPU: bit for bit SGLang's GEMM and activation ------------------

# GLM-5.3's shared expert: gate_up [2 x 2048, 6144]
GLM_N, GLM_K = 4096, 6144


def _gpu():
    """SGLang's BF16 GEMM module, on an SM100 / SM103 GPU with CuTe DSL and a FlashInfer
    the slot serves; skips elsewhere."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("needs an SM100 or SM103 GPU")
    pytest.importorskip("cutlass")
    unquant = pytest.importorskip("sglang.srt.layers.quantization.unquant")
    if shared_mlp._flashinfer_version() not in shared_mlp.PICK_LOOKUP:
        pytest.skip(f"FlashInfer {shared_mlp._flashinfer_version()}")
    return unquant


def _glm_operands(m, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    weight = torch.randn(GLM_N, GLM_K, device="cuda", generator=gen).mul_(0.05)
    x = torch.randn(m, GLM_K, device="cuda", generator=gen)
    return x.to(BF16), weight.to(BF16)


@pytest.mark.parametrize("m", [1, 3, 8, 14, 16, 32])
def test_on_gpu_the_kernel_is_flashinfers_warp_splitk_then_silu_and_mul(m):
    """At every tactic FlashInfer's warp split-K can run at m rows (its default and
    its autotune candidates), the fused kernel at the widened tactic writes what that
    GEMM followed by SGLang's silu_and_mul writes, bit for bit."""
    _gpu()
    from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as fi
    from sglang.srt.layers.activation import silu_and_mul

    from sgl_nvidia_mega.glm5_3.sm103.ep import warp_splitk as ws

    x, weight = _glm_operands(m, seed=m)
    picks = {fi.default_tactic(m, GLM_N, GLM_K)}
    for bucket in {m, 1 << (m - 1).bit_length()}:
        picks.update(fi.autotune_tactics(bucket, GLM_N, GLM_K))
    checked = 0
    for pick in sorted(picks, key=dataclasses.astuple):
        tactic = shared_mlp.widen(dataclasses.astuple(pick), m, GLM_N, GLM_K)
        assert tactic is not None, pick
        gate_up = torch.empty(m, GLM_N, dtype=BF16, device="cuda")
        fi.run_warp_splitk_dense(x, weight.T, gate_up, True, pick)
        want = silu_and_mul(gate_up)
        ws.compile_silu_mul(x.device.index, m, GLM_N, GLM_K, tactic, True)
        got = torch.full_like(want, float("nan"))
        ws.run_warp_splitk_silu_mul(x, weight.T, got, True, tactic)
        torch.cuda.synchronize()
        assert torch.equal(got, want), (pick, tactic)
        checked += 1
    assert checked >= 1


def test_on_gpu_the_shared_gate_up_is_sglangs_low_m_gemm_and_activation(monkeypatch):
    """Under CUDA graph capture, as SGLang runs a decode step: at every row count of
    SGLang's low-M path, before and after FlashInfer's autotune, the fused call writes
    what SGLang's BF16 GEMM (mm_bf16 at FlashInfer's pick) and silu_and_mul write, bit
    for bit, and runs the fused kernel wherever that pick is warp split-K."""
    unquant = _gpu()
    from flashinfer.autotuner import AutoTuner, autotune
    from flashinfer.gemm import mm_bf16
    from sglang.srt.layers.activation import silu_and_mul

    from sgl_nvidia_mega.glm5_3.sm103.ep import warp_splitk as ws

    # as initialize_bf16_gemm_config sets them for the cutedsl backend with FlashInfer
    # autotune on SM100 / SM103
    monkeypatch.setattr(unquant, "_mm_bf16", mm_bf16)
    monkeypatch.setattr(unquant, "_flashinfer_autotuner", AutoTuner.get())
    monkeypatch.setattr(shared_mlp, "_rank0", lambda: False)
    stock_calls = []
    monkeypatch.setattr(shared_mlp, "_log_stock", lambda *a: stock_calls.append(a))
    rows = range(1, unquant._BF16_LOW_M_AUTOTUNE_MAX_M + 1)
    _, weight = _glm_operands(1, seed=0)
    device = weight.device

    class GateUp:
        def __init__(self):
            self.weight = weight

        def __call__(self, x):
            return unquant._bf16_gemm_dispatch_impl(x, weight, None), None

    mlp = SimpleNamespace(gate_up_proj=GateUp(), act_fn=silu_and_mul)
    # the build: every candidate tactic at every row count, before any autotune
    for m in rows:
        for tactic in shared_mlp.candidate_tactics(m, GLM_N, GLM_K, device):
            ws.compile_silu_mul(device.index, m, GLM_N, GLM_K, tactic, shared_mlp.PDL)
    probes = {
        (device, GLM_N): torch.empty(
            unquant._BF16_LOW_M_AUTOTUNE_MAX_M, GLM_N, dtype=BF16, device=device
        )
    }
    fused = shared_mlp.SharedGateUpSilu(probes, ((GLM_N, GLM_K),), tuple(rows), 0)
    taken = []
    lookup = shared_mlp.SharedGateUpSilu._fused_tactic

    def fused_tactic(self, x, w):
        taken.append(lookup(self, x, w))
        return taken[-1]

    monkeypatch.setattr(shared_mlp.SharedGateUpSilu, "_fused_tactic", fused_tactic)

    def check(m):
        x, _ = _glm_operands(m, seed=100 + m)
        # compile what the capture runs: FlashInfer's pick (the same cache lookup) and
        # the activation
        silu_and_mul(mm_bf16(x, weight.T, None, pdl=True, backend="cute-dsl"))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            want = silu_and_mul(mlp.gate_up_proj(x)[0])
            got = fused._gate_up_silu(mlp, x)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(got, want), m

    for m in rows:
        check(m)
    with autotune(True):
        for m in rows:
            unquant._bf16_low_m_autotune(_glm_operands(m, seed=m)[0], weight, None)
    for m in rows:
        check(m)
    assert stock_calls == []
    assert any(t is not None for t in taken)
