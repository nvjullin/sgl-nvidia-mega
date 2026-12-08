# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The NextN draft's attention group under DP attention at attention TP > 1
(glm5_3.dp.draft_attention): the draft modes it serves, the DECODE branch's stream
order, the sparse MLA's lengths per mode, where uk_qpack / kmla / the top-k discard
take the draft's steps, and the reasons a draft step runs SGLang's attention."""

import contextlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend

from sgl_nvidia_mega.glm5_3.attention.step import StepContext
from sgl_nvidia_mega.glm5_3.dp import draft_attention
from sgl_nvidia_mega.glm5_3.dp.executor import LayerContext


class _Mode:
    def __init__(self, name):
        self.name = name

    def is_decode(self):
        return self.name == "DECODE"

    def is_draft_extend_v2(self):
        return self.name == "DRAFT_EXTEND_V2"

    def is_target_verify(self):
        return self.name == "TARGET_VERIFY"

    def is_idle(self):
        return self.name == "IDLE"


DECODE = _Mode("DECODE")
EXTEND = _Mode("DRAFT_EXTEND_V2")
VERIFY = _Mode("TARGET_VERIFY")


def _module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


@pytest.fixture
def sglang_state(monkeypatch):
    """The capture mode / variant and the parallel state the module reads."""
    state = SimpleNamespace(
        capture=True, variant=None, tp_rank=0, draft_topk_backend="sgl-kernel"
    )
    _module(
        monkeypatch,
        "sglang.srt.model_executor.runner_utils.capture_mode",
        get_is_capture_mode=lambda: state.capture,
        get_capture_attention_variant=lambda: state.variant,
    )
    _module(
        monkeypatch,
        "sglang.srt.model_executor.runner",
        get_is_capture_mode=lambda: state.capture,
    )
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_parallel=lambda: SimpleNamespace(tp_rank=state.tp_rank, attn_dcp_size=1),
        get_spec=lambda: SimpleNamespace(
            speculative_dsa_topk_backend=state.draft_topk_backend
        ),
    )
    _module(
        monkeypatch,
        "sglang.srt.models.deepseek_common.attention_forward_methods.forward_methods",
        AttnForwardMethod=SimpleNamespace(MLA="MLA"),
    )
    return state


class _Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append(f"{self.name}.wait({other.name})")


@pytest.fixture
def streams(monkeypatch):
    """torch.cuda's current stream and stream context, logging the waits."""
    log = []
    main, alt = _Stream("main", log), _Stream("alt", log)
    stack = [main]

    @contextlib.contextmanager
    def stream(s):
        stack.append(s)
        try:
            yield
        finally:
            stack.pop()

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stack[-1])
    monkeypatch.setattr(torch.cuda, "stream", stream)
    return SimpleNamespace(log=log, alt=alt, current=lambda: stack[-1].name)


def _attn(streams, alt=True):
    log = streams.log

    def on(name):
        return lambda t: log.append(f"{name}@{streams.current()}") or t

    def q_b(q):
        log.append(f"q_b@{streams.current()}")
        return torch.zeros(q.shape[0], 2, 4)

    return SimpleNamespace(
        q_lora_rank=2,
        kv_lora_rank=3,
        qk_rope_head_dim=1,
        layer_id=7,
        next_skip_topk=True,
        alt_stream=streams.alt if alt else None,
        q_a_layernorm=on("q_a_norm"),
        kv_a_layernorm=on("kv_a_norm"),
        q_b_proj_forward=q_b,
        should_run_indexer=lambda prev: prev is None,
        _split_q_nope_pe=lambda q, latent: ("q_nope", "q_pe", "k_pe"),
        prepare_qkv_latent="qkv_a",
        maybe_use_decode_attn_tp=lambda fb: contextlib.nullcontext(),
    )


class _Logged(draft_attention.DraftSteps):
    """DraftSteps whose indexer steps log the stream they run on."""

    def __init__(self, streams, **kw):
        super().__init__(**kw)
        self.streams = streams

    def _index_k_and_q(self, attn, x, q_lora, step):
        self.streams.log.append(f"index@{self.streams.current()}")
        return "iq"

    def indexer(self, attn, index_q, prev, step):
        self.streams.log.append(f"topk({index_q}, {prev})@{self.streams.current()}")
        return "topk" if index_q is not None else prev


def _sc(mode, rows=4, view=None):
    fb = SimpleNamespace(
        forward_mode=mode, input_ids=torch.zeros(rows), positions="pos"
    )
    return StepContext(
        forward_batch=fb, positions="pos", zero_allocator=None, view=view
    )


def test_the_draft_steps_serve_the_draft_modes_only():
    steps = draft_attention.DraftSteps()
    assert steps.is_stock
    steps.check_mode(None, DECODE)
    steps.check_mode(None, EXTEND)
    for mode in (VERIFY, _Mode("IDLE"), _Mode("EXTEND")):
        with pytest.raises(RuntimeError, match="draft decode and draft extend"):
            steps.check_mode(None, mode)
    assert not draft_attention.DraftSteps(discard=True).is_stock
    assert [draft_attention.mode_name(m) for m in (DECODE, EXTEND, VERIFY)] == [
        "draft_decode",
        "draft_extend",
        "TARGET_VERIFY",
    ]


def test_the_sparse_mla_reads_each_modes_lengths():
    per_request, per_token = torch.zeros(4), torch.zeros(16)
    md = SimpleNamespace(
        cache_seqlens_int32=per_request, dsa_cache_seqlens_int32=per_token
    )
    # forward_decode: the per-request lengths; forward_extend: the per-token ones
    assert draft_attention.draft_seq_lens(md, True) is per_request
    assert draft_attention.draft_seq_lens(md, False) is per_token
    no_dsa = SimpleNamespace(
        cache_seqlens_int32=per_request, dsa_cache_seqlens_int32=None
    )
    assert draft_attention.draft_seq_lens(no_dsa, False) is per_request
    steps = draft_attention.DraftSteps()
    assert steps.sparse_mla_seq_lens(md, _sc(DECODE, 4), 4) is per_request
    assert steps.sparse_mla_seq_lens(md, _sc(EXTEND, 16), 16) is per_token
    # metadata on other rows than the query (SGLang's eager row plan): never served
    with pytest.raises(RuntimeError, match="8 query rows"):
        steps.sparse_mla_seq_lens(md, _sc(DECODE, 8), 8)


def test_the_decode_fork_needs_capture_mode_and_the_alt_stream(sglang_state, streams):
    steps = draft_attention.DraftSteps()
    attn = _attn(streams)
    assert steps.indexer_split(attn, _sc(DECODE), True) == draft_attention.DECODE_FORK
    assert steps.indexer_split(attn, _sc(DECODE), False) == draft_attention.DECODE_FORK
    assert steps.indexer_split(attn, _sc(EXTEND), True) is None
    assert steps.indexer_split(_attn(streams, alt=False), _sc(DECODE), True) is None
    sglang_state.capture = False
    assert steps.indexer_split(attn, _sc(DECODE), True) is None


def test_the_decode_fork_runs_q_b_proj_under_the_indexer(sglang_state, streams):
    steps = _Logged(streams)
    attn = _attn(streams)
    latent = torch.zeros(4, 6)
    pro, topk = steps._split_indexer_layer(
        attn, "x", latent, None, _sc(DECODE), draft_attention.DECODE_FORK
    )
    assert topk == "topk"
    assert streams.log == [
        # the q_a / kv_a norms overlapped
        "alt.wait(main)",
        "q_a_norm@main",
        "kv_a_norm@alt",
        "main.wait(alt)",
        # fork; the indexer here, q_b_proj on the alt stream issued after it; join
        "alt.wait(main)",
        "index@main",
        "topk(iq, None)@main",
        "q_b@alt",
        "main.wait(alt)",
    ]
    assert tuple(pro.k_nope.shape) == (4, 1, 3)
    assert tuple(pro.q_lora.shape) == (4, 2)
    assert (pro.q_nope, pro.q_pe, pro.k_pe) == ("q_nope", "q_pe", "k_pe")
    # with the MTP top-k carry: the carried top-k mirrored, no indexer
    streams.log.clear()
    _, topk = steps._split_indexer_layer(
        attn, "x", latent, "carry", _sc(DECODE), draft_attention.DECODE_FORK
    )
    assert topk == "carry"
    assert streams.log[4:] == [
        "alt.wait(main)",
        "topk(None, carry)@main",
        "q_b@alt",
        "main.wait(alt)",
    ]


@pytest.fixture
def boundary(monkeypatch):
    """The attention-TP context AttentionStep.forward sets and reads."""
    ctx = SimpleNamespace(latent=None)
    ctx.set_attn_inputs = lambda inputs: None
    ctx.clear_attn_inputs = lambda: None
    ctx.fetch_qkv_latent = lambda: ctx.latent
    _module(
        monkeypatch,
        "sglang.srt.layers.layer_boundary",
        get_attn_tp_context=lambda: ctx,
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.layer_boundary.adapters.attention",
        AttentionInputs=lambda *a: a,
    )
    return ctx


class _Tail(_Logged):
    """_Logged with the steps after the prologue logged too."""

    def q_absorb(self, attn, q_nope, step):
        self.streams.log.append("q_absorb")
        return q_nope

    def rope_cache(self, attn, q_nope_out, q_pe, k_nope, k_pe, step):
        self.streams.log.append("rope_cache")
        return "q_fp8"

    def sparse_mla(self, attn, q_fp8, topk_indices, step):
        self.streams.log.append(f"sparse_mla({topk_indices})")
        return "o"

    def uv_proj(self, attn, attn_output):
        self.streams.log.append("uv_proj")
        return "uv"


def test_the_step_order_per_draft_mode(sglang_state, streams, boundary):
    boundary.latent = torch.zeros(4, 6)
    steps = _Tail(streams)
    attn = _attn(streams)
    layer = SimpleNamespace(self_attn=attn)
    # draft decode in capture mode: the DECODE branch, then the shared tail
    assert steps.forward(layer, "x", None, _sc(DECODE)) == ("uv", "topk")
    assert streams.log[4:] == [
        "alt.wait(main)",
        "index@main",
        "topk(iq, None)@main",
        "q_b@alt",
        "main.wait(alt)",
        "q_absorb",
        "rope_cache",
        "sparse_mla(topk)",
        "uv_proj",
    ]
    # draft extend: the verify order (q_b_proj before the indexer)
    streams.log.clear()
    assert steps.forward(layer, "x", None, _sc(EXTEND, 4)) == ("uv", "topk")
    assert streams.log[4:] == [
        "q_b@main",
        "index@main",
        "topk(iq, None)@main",
        "q_absorb",
        "rope_cache",
        "sparse_mla(topk)",
        "uv_proj",
    ]


class _Uk:
    def __init__(self, rows):
        self.rows = rows
        self.served_calls = []

    def served(self, view, layer_ids, mode, *, role="target"):
        self.served_calls.append((view, layer_ids, mode.name, role))
        return True


def test_uk_qpack_takes_built_draft_decode_rows_only():
    uk = _Uk(rows=(4,))
    steps = draft_attention.DraftSteps(uk=uk, layer_ids=(9,))
    assert steps._uk_serves(_sc(DECODE, view="v"), 4)
    assert uk.served_calls == [("v", (9,), "DECODE", "draft")]
    # decided once per (mode, rows)
    assert steps._uk_serves(_sc(DECODE, view="v"), 4)
    assert len(uk.served_calls) == 1
    # draft extend at the same row count: the three stock kernels (uk_qpack serves
    # decode and target verify)
    assert not steps._uk_serves(_sc(EXTEND, view="v"), 4)
    # a row count the build did not cover
    assert not steps._uk_serves(_sc(DECODE, view="v"), 8)
    assert len(uk.served_calls) == 1
    assert not draft_attention.DraftSteps()._uk_serves(_sc(DECODE), 4)


def _model(**attn_over):
    indexer = SimpleNamespace(
        index_topk=2048,
        use_dsa_indexer_fusion=True,
        skip_rope=False,
        is_neox_style=False,
        fused_indexer_hadamard=False,
        use_gfx950_fused_indexer=False,
        dsa_enable_prefill_cp=False,
        _aiter_fused_fp8_active=lambda fb: False,
    )
    attn = SimpleNamespace(
        indexer=indexer,
        dispatch_attn_forward_method=lambda fb: "MLA",
        q_lora_rank=2,
        rotary_emb=SimpleNamespace(is_neox_style=False),
        _fuse_rope_for_trtllm_mla=lambda fb: True,
        _can_fuse_bmm_into_attention=lambda fb: False,
        w_kc=torch.zeros(1, dtype=torch.bfloat16),
        attn_mqa=SimpleNamespace(is_cross_attention=False),
        skip_topk=True,
        is_nextn=True,
    )
    for key, value in attn_over.items():
        setattr(attn, key, value)
    return SimpleNamespace(
        model=SimpleNamespace(decoder=SimpleNamespace(self_attn=attn))
    )


def _view(**dsa_over):
    dsa = SimpleNamespace(
        decode_impl="trtllm",
        use_mha=False,
        kv_cache_dtype=torch.float8_e4m3fn,
        use_fused_topk=True,
        topk_backend=SimpleNamespace(
            is_sgl_kernel=lambda: True, is_flashinfer=lambda: False
        ),
        dcp_size=1,
        index_kpool=1,
        hisparse=False,
    )
    for key, value in dsa_over.items():
        setattr(dsa, key, value)
    metadata = SimpleNamespace(
        cache_seqlens_int32=torch.zeros(4), dsa_cache_seqlens_int32=torch.zeros(16)
    )
    return SimpleNamespace(dsa=dsa, metadata=metadata)


def _fb(mode, rows, seq_lens=4):
    return SimpleNamespace(
        forward_mode=mode,
        input_ids=torch.zeros(rows),
        seq_lens=torch.zeros(seq_lens),
        attn_cp_metadata=None,
    )


def test_the_copied_draft_configuration_has_no_reasons(sglang_state):
    reasons = draft_attention.draft_step_reasons
    assert reasons(_model(), _fb(DECODE, 4), _view()) == []
    assert reasons(_model(), _fb(EXTEND, 16), _view()) == []
    # forward_decode routes to TRT-LLM whatever use_mha says; forward_extend does not
    assert reasons(_model(), _fb(DECODE, 4), _view(use_mha=True)) == []
    assert reasons(_model(), _fb(EXTEND, 16), _view(use_mha=True)) == [
        "the draft extend runs MHA"
    ]


def test_the_reasons_a_draft_step_runs_sglangs_attention(sglang_state):
    reasons = draft_attention.draft_step_reasons
    good = (_model(), _fb(DECODE, 4), _view())
    assert reasons(_model(), _fb(VERIFY, 4), _view()) == [
        "TARGET_VERIFY forward (served: draft decode, draft extend)"
    ]
    assert reasons(good[0], good[1], None) == ["the step has no forward view"]
    assert reasons(*good[:2], SimpleNamespace(dsa=None)) == [
        "the attention backend is not the DSA backend (no DSA view)"
    ]
    one = {
        "decode_impl": ("flashmla_kv", "not the TRT-LLM kernel"),
        "kv_cache_dtype": (torch.bfloat16, "is not fp8_e4m3"),
        "use_fused_topk": (False, "fused DSA top-k page table is off"),
        "dcp_size": (2, "decode context parallelism"),
        "index_kpool": (2, "index K-pool"),
        "hisparse": (True, "HiSparse"),
    }
    for key, (value, text) in one.items():
        got = reasons(*good[:2], _view(**{key: value}))
        assert len(got) == 1 and text in got[0], (key, got)
    # the metadata planned for other rows than the query's (eager DP padding)
    assert reasons(_model(), _fb(DECODE, 8), _view()) == [
        "the attention metadata covers 4 of 8 query rows"
    ]
    assert reasons(_model(), _fb(EXTEND, 4), _view()) == [
        "the attention metadata covers 16 of 4 query rows"
    ]
    assert reasons(_model(), _fb(DECODE, 4, seq_lens=0), _view()) == [
        "the batch has no sequence lengths"
    ]
    cp = _fb(DECODE, 4)
    cp.attn_cp_metadata = object()
    assert reasons(_model(), cp, _view()) == [
        "attention context parallelism is not supported"
    ]
    sglang_state.variant = "dense"
    assert reasons(*good) == ["capture attention variant 'dense'"]
    sglang_state.variant = None


def test_the_draft_layers_reasons(sglang_state):
    def why(**over):
        got = draft_attention.draft_step_reasons(
            _model(**over), _fb(DECODE, 4), _view()
        )
        assert len(got) == 1 and got[0].startswith("the draft layer: "), got
        return got[0][len("the draft layer: ") :]

    assert why(dispatch_attn_forward_method=lambda fb: "MHA_ONE_SHOT") == (
        "not absorbed MLA"
    )
    assert why(rotary_emb=None) == "no q_lora / RoPE"
    assert why(_fuse_rope_for_trtllm_mla=lambda fb: False) == (
        "RoPE is not fused into the FP8 query quantization"
    )
    assert why(w_kc=torch.zeros(1, dtype=torch.float8_e4m3fn)) == "W_UK is not bf16"
    assert why(dsa_decode_absorb_under_indexer=True) == (
        "the Q absorb runs under the indexer"
    )
    assert why(prepare_attention_output_gate=None) == "unsupported attention variant"
    assert why(skip_topk=None) == "no DSA indexer"
    # the NextN layer runs its own indexer without a carry, though marked skip_topk
    assert why(indexer=None) == "no DSA indexer"
    model = _model()
    model.model.decoder.self_attn.indexer.is_neox_style = True
    got = draft_attention.draft_step_reasons(model, _fb(DECODE, 4), _view())
    assert got == ["the draft layer: the indexer's RoPE is NeoX style"]
    model = _model()
    model.model.decoder.self_attn.indexer.use_dsa_indexer_fusion = False
    got = draft_attention.draft_step_reasons(model, _fb(DECODE, 4), _view())
    assert got == ["the draft layer: the indexer projections are not fused"]


def _layer_step(mode, rows):
    fb = SimpleNamespace(forward_mode=mode, input_ids=torch.zeros(rows))
    return LayerContext(
        forward_batch=fb, positions="pos", zero_allocator="za", view="v"
    )


def test_the_group_decides_per_mode_rows_and_variant(sglang_state, monkeypatch):
    from sgl_nvidia_mega.glm5_3.dp import executor

    decided, log = [], []
    refuse = {("draft_extend", 4)}

    def reasons(model, fb, view):
        key = (draft_attention.mode_name(fb.forward_mode), int(fb.input_ids.shape[0]))
        decided.append(key + (sglang_state.variant,))
        return ["no"] if key in refuse else []

    monkeypatch.setattr(draft_attention, "draft_step_reasons", reasons)
    monkeypatch.setattr(
        executor.DpAttention,
        "forward",
        lambda self, layer, x, prev, step: log.append("sglang") or ("s", None),
    )

    class Steps(draft_attention.DraftSteps):
        def forward(self, layer, x, prev, step):
            log.append(
                f"copy {draft_attention.mode_name(step.forward_batch.forward_mode)}"
            )
            return "uv", "topk"

    attn = SimpleNamespace(
        maybe_use_decode_attn_tp=lambda fb: contextlib.nullcontext(),
        o_proj=lambda x: (f"o({x})", None),
    )
    layer = SimpleNamespace(self_attn=attn)
    group = draft_attention.DraftTpAttention("nextn", Steps())
    assert group.is_stock
    x = torch.zeros(4, 2)
    assert group.forward(layer, x, None, _layer_step(DECODE, 4)) == ("o(uv)", "topk")
    # draft extend at the same row count: decided on its own, handed back
    assert group.forward(layer, x, None, _layer_step(EXTEND, 4)) == ("s", None)
    assert group.forward(layer, x, None, _layer_step(DECODE, 4)) == ("o(uv)", "topk")
    sglang_state.variant = "sparse"
    group.forward(layer, x, None, _layer_step(DECODE, 4))
    assert decided == [
        ("draft_decode", 4, None),
        ("draft_extend", 4, None),
        ("draft_decode", 4, "sparse"),
    ]
    assert log == [
        "copy draft_decode",
        "sglang",
        "copy draft_decode",
        "copy draft_decode",
    ]
    # an empty batch returns its input
    empty = torch.zeros(0, 2)
    assert group.forward(layer, empty, None, _layer_step(DECODE, 0))[0] is empty
    assert not draft_attention.DraftTpAttention("nextn", Steps(discard=True)).is_stock


@pytest.fixture
def kernels(monkeypatch, sglang_state):
    """uk_qpack / kmla / the top-k discard build, recorded."""
    from sgl_nvidia_mega.glm5_3 import dp
    from sgl_nvidia_mega.glm5_3.dp import kmla, uk_qpack
    from sgl_nvidia_mega.glm5_3.sm103.attention import topk_v2_discard

    rec = SimpleNamespace(uk_why=[], kmla_why=[], calls=[], lacks=set())
    # the installed SGLang's binding, as the test sets it (default: complete)
    monkeypatch.setattr(
        dp, "binding_lacks", lambda members: [m for m in members if m in rec.lacks]
    )
    monkeypatch.setattr(uk_qpack, "setup_reasons", lambda **kw: rec.uk_why)
    monkeypatch.setattr(
        uk_qpack,
        "build",
        lambda **kw: (
            rec.calls.append(("uk", kw["rows"], kw["is_neox"]))
            or SimpleNamespace(summary=lambda: "uk", rows=tuple(kw["rows"]))
        ),
    )

    def kmla_reasons(**kw):
        rec.calls.append(("kmla_setup", kw["modes"], kw["heads"], kw["k_scales"]))
        return rec.kmla_why

    monkeypatch.setattr(kmla, "setup_reasons", kmla_reasons)
    monkeypatch.setattr(
        kmla,
        "build",
        lambda **kw: (
            rec.calls.append(("kmla", kw["rows"], kw["heads"]))
            or SimpleNamespace(summary=lambda: "kmla")
        ),
    )
    monkeypatch.setattr(topk_v2_discard, "build", lambda: rec.calls.append("discard"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    return rec


def _nextn():
    attn = SimpleNamespace(
        w_kc=torch.zeros(1),
        rotary_emb=SimpleNamespace(cos_sin_cache="cs", is_neox_style=False),
        num_local_heads=16,
        indexer=SimpleNamespace(index_topk=2048),
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        attn_mqa=SimpleNamespace(layer_id=78, k_scale_float=None),
    )
    return SimpleNamespace(
        model=SimpleNamespace(decoder=SimpleNamespace(self_attn=attn))
    )


def test_the_build_serves_the_draft_rows(kernels):
    build = draft_attention.build_draft_attention
    slots = {
        "dp.attn_tp_uk_qpack",
        "dp.attn_tp_kmla",
        "dp.attn_tp_topk_discard",
        "dp.attn_tp_qkv_a_gather",
        "dp.attn_tp_indexer_split",
    }
    group = build(
        _nextn(), slots, decode_rows=[4, 8, 0], extend_rows=[16, 32], rank0=True
    )
    assert isinstance(group, draft_attention.DraftTpAttention)
    steps = group.steps
    assert isinstance(steps, draft_attention.DraftSteps)
    # no qkv_a gather / push, o_proj push or indexer split on the draft
    assert steps.qkv is None and steps.split is None and group.oproj is None
    assert steps.discard and steps.layer_ids == (78,)
    assert kernels.calls == [
        ("uk", [4, 8], False),
        ("kmla_setup", draft_attention.DRAFT_MODES, 16, {78: None}),
        ("kmla", [4, 8, 16, 32], 16),
        "discard",
    ]
    # a kernel whose setup it cannot serve is not applied; the others still are
    kernels.calls.clear()
    kernels.kmla_why = ["top-k 1024 (needs 2048)"]
    group = build(_nextn(), slots, decode_rows=[4], extend_rows=[16], rank0=True)
    assert group.steps.kmla is None and group.steps.uk is not None
    # nothing applies: SGLang's attention module
    assert (
        build(
            _nextn(), {"dp.attn_tp_kmla"}, decode_rows=[4], extend_rows=[16], rank0=True
        )
        is None
    )
    assert (
        build(_nextn(), {"dp.push_a2a"}, decode_rows=[4], extend_rows=[16], rank0=True)
        is None
    )


@pytest.mark.parametrize("backend", ["sgl-kernel", "torch"])
def test_the_draft_discard_builds_where_the_draft_top_k_runs_v2(
    kernels, sglang_state, caplog, backend
):
    sglang_state.draft_topk_backend = backend
    applied = DSATopKBackend(backend).should_use_topk_v2()
    slots = {"dp.attn_tp_topk_discard"}
    with caplog.at_level("INFO", logger=draft_attention.logger.name):
        group = draft_attention.build_draft_attention(
            _nextn(), slots, decode_rows=[4], extend_rows=[16], rank0=True
        )
    if applied:
        assert group.steps.discard and kernels.calls == ["discard"]
        assert "draft dp.attn_tp_topk_discard: the indexer top-k" in caplog.text
    else:
        assert group is None and kernels.calls == []
        assert "draft dp.attn_tp_topk_discard not applied: the DSA top-k" in caplog.text
    assert backend == "torch" or applied


def test_uk_qpack_declines_on_an_sglang_without_the_kv_write_binding(kernels, caplog):
    from sgl_nvidia_mega.glm5_3.dp import KV_WRITE

    kernels.lacks = set(KV_WRITE)
    slots = {"dp.attn_tp_uk_qpack", "dp.attn_tp_kmla"}
    with caplog.at_level("INFO", logger=draft_attention.logger.name):
        group = draft_attention.build_draft_attention(
            _nextn(), slots, decode_rows=[4], extend_rows=[16], rank0=True
        )
    assert group.steps.uk is None and group.steps.kmla is not None
    assert "draft dp.attn_tp_uk_qpack not applied: WriteView" in caplog.text


@pytest.mark.parametrize("listed, applied", [(False, False), (True, True)])
def test_the_draft_uk_qpack_above_16_heads_per_rank_runs_only_when_listed(
    kernels, caplog, monkeypatch, listed, applied
):
    from sgl_nvidia_mega.glm5_3 import runtime

    monkeypatch.setattr(runtime, "listed", lambda slot: listed)
    nextn = _nextn()
    nextn.model.decoder.self_attn.num_local_heads = 32
    slots = {"dp.attn_tp_uk_qpack", "dp.attn_tp_kmla"}
    with caplog.at_level("INFO", logger=draft_attention.logger.name):
        group = draft_attention.build_draft_attention(
            nextn, slots, decode_rows=[4], extend_rows=[16], rank0=True
        )
    assert (group.steps.uk is not None) is applied and group.steps.kmla is not None
    if not applied:
        assert (
            "draft dp.attn_tp_uk_qpack not applied: 32 attention heads per rank"
            in caplog.text
        )


def test_the_stock_copy_runs_the_draft_attention_at_attention_tp(monkeypatch):
    from sgl_nvidia_mega.glm5_3.dp import executor

    hops = SimpleNamespace(owns_residual=True)
    monkeypatch.setattr(
        executor.DpProviders,
        "stock",
        staticmethod(lambda model=None: executor.DpProviders(hops=hops)),
    )
    providers = draft_attention.stock_providers("nextn")
    assert isinstance(providers.attention, draft_attention.DraftTpAttention)
    assert providers.attention.is_stock and providers.attention.model == "nextn"
    hops.owns_residual = False
    providers = draft_attention.stock_providers("nextn")
    assert type(providers.attention) is executor.DpAttention
