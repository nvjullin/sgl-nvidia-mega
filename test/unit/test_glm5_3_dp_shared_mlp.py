# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DP-attention shared expert with its gate_up GEMM and SiLU-mul in one launch
(glm5_3/dp/shared_mlp.py, SGLang's mlp_gate_up_act slot), on CPU with SGLang's BF16 GEMM
route, FlashInfer and the kernel launcher faked:

- each shared expert the fused launch cannot serve is refused, by name and layer;
- the tactic follows SGLang's route: the tuned table's warp split-K tactic, or on the
  low-M route FlashInfer's pick (replayed as bf16_gemm_sm100 picks); any other kernel
  declines;
- a call of a served shared expert runs the fused launch when the tactic is warp
  split-K and its widened form was compiled; else it declines (SGLang's GEMM and
  activation);
- the widened tactic keeps k_tile and takes the deepest legal ring;
- the build compiles, per row count, the table's tactic or every candidate of
  FlashInfer's low-M pick, and refuses a model with a refused layer.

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
        # the fake kernel's deepest 32-wide ring per k_tile
        max_stages={256: 9, 128: 16},
        compiled=set(),
        tune={},
    )

    class MergedColumnParallelLinear(torch.nn.Module):
        def __init__(self, n=N, k=K, dtype=BF16):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.zeros(n, k, dtype=dtype), requires_grad=False
            )
            self.bias = None

    class DeepseekV2MoE:
        pass

    def moe(n=N, k=K):
        mlp = SimpleNamespace(
            is_replicated=True, gate_up_proj=MergedColumnParallelLinear(n, k)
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

    class Kind:
        LOW_M_AUTOTUNE, WARP_SPLITK, CUBLAS = "low_m", "warp_splitk", "cublas"

    def bf16_gemm_route(m, n, k, *, has_bias=False):
        log.append(("route", m, n, k))
        return state.route(m)

    # SGLang's route: the low-M mm_bf16 up to 16 rows, the tuned warp split-K table at
    # 20 rows, cuBLAS elsewhere
    state.table = {20: (32, 16, 256, 9, 2)}
    state.route = lambda m: (
        SimpleNamespace(kind=Kind.LOW_M_AUTOTUNE, warp_splitk_tactic=None)
        if 0 < m <= 16
        else SimpleNamespace(kind=Kind.WARP_SPLITK, warp_splitk_tactic=state.table[m])
        if m in state.table
        else SimpleNamespace(kind=Kind.CUBLAS, warp_splitk_tactic=None)
    )
    unquant = _module(
        monkeypatch,
        "sglang.srt.layers.quantization.unquant",
        Bf16GemmKind=Kind,
        bf16_gemm_route=bf16_gemm_route,
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.linear",
        MergedColumnParallelLinear=MergedColumnParallelLinear,
    )
    _module(monkeypatch, "sglang.srt.models.deepseek_v2", DeepseekV2MoE=DeepseekV2MoE)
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
    flashinfer.autotuner = _module(
        monkeypatch,
        "flashinfer.autotuner",
        AutoTuner=SimpleNamespace(get=lambda: tuner),
    )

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
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    for cached in (shared_mlp.widen, shared_mlp._log_fused, shared_mlp._log_stock):
        cached.cache_clear()

    state.unquant, state.tuner, state.flashinfer = unquant, tuner, flashinfer
    state.moe, state.linear = moe, MergedColumnParallelLinear
    state.moe_cls, state.kind = DeepseekV2MoE, Kind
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


def _built(mlps=(), rows=(5,), compiled=()):
    probes = {(CPU, N): torch.empty(16, N, dtype=BF16)}
    return shared_mlp.SharedGateUpSilu(
        frozenset(id(m) for m in mlps), probes, ((N, K),), tuple(rows), len(compiled)
    )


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


def _wrapped(sg, moe, monkeypatch):
    class LoRAWrapper(sg.linear):
        pass

    moe.shared_experts.gate_up_proj = LoRAWrapper()


def _fp16(sg, moe, monkeypatch):
    moe.shared_experts.gate_up_proj = sg.linear(dtype=torch.float16)


def _rows(sg, moe, monkeypatch):
    moe.shared_experts.gate_up_proj = sg.linear(n=48)


@pytest.mark.parametrize(
    "words, setup",
    [
        ("no separate shared expert", _set("shared_experts", None)),
        ("no separate shared expert", _set("num_fused_shared_experts", 1)),
        ("tensor-parallel", _set("shared_experts.is_replicated", False)),
        ("LoRAWrapper", _wrapped),
        ("not BF16", _fp16),
        ("bias", _set("shared_experts.gate_up_proj.bias", torch.zeros(N))),
        ("rows (48) are not a multiple of 32", _rows),
    ],
)
def test_each_setup_the_fused_launch_cannot_reproduce_is_refused(
    sg, monkeypatch, words, setup
):
    moe = sg.moe()
    setup(sg, moe, monkeypatch)
    assert words in shared_mlp.refusal(moe)


@pytest.mark.parametrize(
    "version",
    ["0.7.4+cu130", "0.7.5.post1", "0.7.6", "0.7.6+cu130", "0.7.6.post1", "0.7.8"],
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


@pytest.mark.parametrize("version", ["0.7.5.post1", "0.7.6+cu130", "0.7.8"])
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


def test_the_lookup_names_nothing_while_flashinfer_autotunes(sg):
    sg.tuner.is_tuning_mode = True
    assert _lookup(sg)[0] is None
    assert _calls(sg, "choose_one") == []


# -- the call -------------------------------------------------------------------------

FUSED = _Tactic(32, 8, 256, 9, 2)  # (16, 8, 256, 16, 2) widened (fake ring cap 9)


def _call(sg, rows=5, mlp=None, x=None):
    mlp = sg.moe().shared_experts if mlp is None else mlp
    return _built([mlp]), mlp


def test_a_low_m_warp_splitk_call_runs_the_fused_launch(sg, caplog):
    sg.compiled.add((None, 5, N, K, FUSED, True))
    caplog.set_level(logging.INFO, logger=shared_mlp.__name__)
    built, mlp = _call(sg)
    out = built(mlp, _x(5))
    kinds = [c[0] for c in _calls(sg, "route", "choose_one", "fused")]
    assert kinds == ["route", "choose_one", "fused"]
    assert _calls(sg, "route") == [("route", 5, N, K)]
    assert _calls(sg, "fused") == [("fused", 5, (K, N), (5, N // 2), True, FUSED)]
    # the lookup's out operand is the probe's rows
    probe = built.probes[(CPU, N)]
    assert _calls(sg, "choose_one")[0][4][4].data_ptr() == probe.data_ptr()
    assert out.shape == (5, N // 2) and bool((out == 7).all())
    assert "runs SiLU-mul in the warp split-K epilogue" in caplog.text


def test_a_tuned_table_call_runs_the_fused_launch_at_the_tables_tactic(sg):
    tactic = _Tactic(32, 16, 256, 9, 2)
    sg.compiled.add((None, 20, N, K, tactic, True))
    built, mlp = _call(sg)
    assert built(mlp, _x(20)) is not None
    # no FlashInfer pick: the table names the tactic
    assert _calls(sg, "choose_one") == []
    assert _calls(sg, "fused") == [("fused", 20, (K, N), (20, N // 2), True, tactic)]


@pytest.mark.parametrize(
    "case", ["another runner", "cublas", "not compiled", "no ring", "compiling"]
)
def test_every_other_call_declines(sg, monkeypatch, caplog, case):
    sg.compiled.add((None, 5, N, K, FUSED, True))
    rows = 5
    if case == "another runner":
        sg.tuner.pick = (sg.direct, (64, 1, 1))
    elif case == "cublas":
        rows = 24
    elif case == "not compiled":
        sg.compiled.clear()
    elif case == "no ring":
        sg.max_stages[256] = 1
    elif case == "compiling":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    built, mlp = _call(sg)
    assert built(mlp, _x(rows)) is None
    assert _calls(sg, "fused") == []
    if case == "not compiled":
        assert "was not compiled at build" in caplog.text
    if case == "no ring":
        assert "no legal 32-feature variant" in caplog.text


@pytest.mark.parametrize("case", ["other mlp", "3-d", "strided", "fp32"])
def test_a_call_the_route_does_not_describe_declines_before_the_route(sg, case):
    built, mlp = _call(sg)
    x = _x(5)
    if case == "other mlp":
        mlp = sg.moe().shared_experts
    elif case == "3-d":
        x = torch.zeros(1, 5, K, dtype=BF16).as_subclass(_Cuda)
    elif case == "strided":
        x = torch.zeros(K, 5, dtype=BF16).as_subclass(_Cuda).T
    elif case == "fp32":
        x = torch.zeros(5, K).as_subclass(_Cuda)
    assert built(mlp, x) is None
    assert _calls(sg, "route", "choose_one", "fused") == []


# -- widening -------------------------------------------------------------------------


def test_the_widened_tactic_keeps_k_tile_and_takes_the_deepest_legal_ring(sg):
    assert shared_mlp.widen((32, 16, 256, 9, 2), 14, N, K) == _Tactic(32, 16, 256, 9, 2)
    assert shared_mlp.widen((16, 8, 256, 16, 2), 8, N, K) == _Tactic(32, 8, 256, 9, 2)
    assert shared_mlp.widen((16, 8, 128, 16, 1), 8, N, K) == _Tactic(32, 8, 128, 16, 1)
    sg.max_stages[256] = 1
    shared_mlp.widen.cache_clear()
    assert shared_mlp.widen((16, 8, 256, 16, 2), 8, N, K) is None


# -- the build ------------------------------------------------------------------------


def test_the_build_compiles_the_routes_tactics_at_every_row_count(sg):
    sg.tune = {
        4: [_FiTactic(16, 8, 256, 16, 2), _FiTactic(32, 8, 128, 12, 1)],
        12: [_FiTactic(32, 8, 128, 12, 1)],
        16: [_FiTactic(16, 8, 256, 16, 2), _FiTactic(32, 16, 256, 9, 2)],
    }
    shared = [sg.moe(), sg.moe()]
    model = _model(sg, [None, *shared])
    built = shared_mlp.build(model, [16, 4, 20, 24, 12, 4])
    # FlashInfer's tactics at each low-M row count's buckets: itself and the next
    # power of two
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
        (20, _Tactic(32, 16, 256, 9, 2)),  # the tuned table's
    }
    # one gate_up shape, each kernel once, all at PDL on the weight's device
    assert len(_calls(sg, "compile")) == 8
    assert {(c[1], c[3], c[4], c[6]) for c in _calls(sg, "compile")} == {
        (None, N, K, True)
    }
    # 24 rows run cuBLAS: nothing to build
    assert built.rows == (4, 12, 16, 20) and built.kernels == 8
    assert built.probes[(CPU, N)].shape == (16, N)
    assert "[64, 256]" in built.summary() and "[4, 12, 16, 20] rows" in built.summary()
    assert built.mlps == frozenset(id(m.shared_experts) for m in shared)
    # a built row count then fuses without compiling
    sg.log.clear()
    assert built(shared[0].shared_experts, _x(4)) is not None
    assert [c[0] for c in _calls(sg, "compile", "fused")] == ["fused"]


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
    SGLang's low-M route, before and after FlashInfer's autotune, the fused call writes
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
    rows = [
        m
        for m in range(1, 33)
        if unquant.bf16_gemm_route(m, GLM_N, GLM_K).kind
        is unquant.Bf16GemmKind.LOW_M_AUTOTUNE
    ]
    assert rows
    _, weight = _glm_operands(1, seed=0)
    device = weight.device

    class GateUp:
        def __init__(self):
            self.weight = weight

        def __call__(self, x):
            return unquant._bf16_gemm_dispatch_impl(x, weight, None), None

    mlp = SimpleNamespace(gate_up_proj=GateUp())
    # the build: every candidate tactic at every row count, before any autotune
    for m in rows:
        for tactic in shared_mlp.candidate_tactics(m, GLM_N, GLM_K, device):
            ws.compile_silu_mul(device.index, m, GLM_N, GLM_K, tactic, shared_mlp.PDL)
    probes = {(device, GLM_N): torch.empty(max(rows), GLM_N, dtype=BF16, device=device)}
    fused = shared_mlp.SharedGateUpSilu(
        frozenset({id(mlp)}), probes, ((GLM_N, GLM_K),), tuple(rows), 0
    )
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
            got = fused(mlp, x)
        graph.replay()
        torch.cuda.synchronize()
        if got is not None:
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
