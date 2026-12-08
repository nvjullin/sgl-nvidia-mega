# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DP-attention step's attention-TP boundaries (glm5_3.dp.hops), on CPU fakes of
SGLang's norms and collectives: the residual's rows and values through a stack, and the
choice between them and SGLang's boundary."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3.dp import hops
from sgl_nvidia_mega.glm5_3.dp.executor import DpHops, LayerContext

T, RANK = 2, 1  # attention TP size, this rank's index in the group


class Norm:
    """RMSNorm stand-in: plain = x * w (new tensor); fused = residual += x in place,
    x = residual * w in place (as SGLang's fused add + RMSNorm writes both)."""

    def __init__(self, w, log, name):
        self.w, self.log, self.name = w, log, name

    def __call__(self, x, residual=None, post=None):
        if residual is None:
            self.log.append(f"{self.name}({x.shape[0]})")
            return x * self.w
        assert post is None
        self.log.append(f"{self.name}+({x.shape[0]})")
        residual += x
        x.copy_(residual * self.w)
        return x, residual


def _module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)


@pytest.fixture
def fake(monkeypatch):
    log = []
    par = SimpleNamespace(
        attn_tp_size=T, attn_tp_rank=RANK, attn_tp_group="g", moe_dense_tp_size=1
    )

    def all_gather(out, x):
        # every rank of the group holds the same slice values here
        log.append(f"ag({x.shape[0]}->{out.shape[0]})")
        out.copy_(torch.cat([x] * T))

    def reduce_scatter(local, x):
        log.append(f"rs({x.shape[0]}->{local.shape[0]})")
        local.copy_(x.tensor_split(T)[RANK] * T)  # T equal partials

    def dp_buffer(group, hidden_size=None):
        return torch.full((fake.rows, hidden_size), float("nan"))

    fake = SimpleNamespace(log=log, rows=0, inputs=[])
    _module(monkeypatch, "sglang.srt.runtime_context", get_parallel=lambda: par)
    _module(
        monkeypatch,
        "sglang.srt.layers.dp_attention",
        attn_tp_all_gather_into_tensor=all_gather,
        attn_tp_reduce_scatter_tensor=reduce_scatter,
        get_local_dp_buffer=dp_buffer,
    )
    ctx = SimpleNamespace(set_attn_inputs=lambda a: fake.inputs.append(a))
    _module(
        monkeypatch,
        "sglang.srt.layers.layer_boundary",
        get_attn_tp_context=lambda: ctx,
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.layer_boundary.adapters.attention",
        AttentionInputs=lambda x, fb, fn: (x, fb, fn),
        attn_tp_slice=lambda t: t.tensor_split(T)[RANK],
    )
    return fake


def _layer(log, i):
    return SimpleNamespace(
        input_layernorm=Norm(2.0, log, f"in{i}"),
        post_attention_layernorm=Norm(3.0, log, f"post{i}"),
        self_attn=SimpleNamespace(prepare_qkv_latent=f"qkv{i}", layer_id=i),
    )


def _step(idle=False):
    fb = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: idle))
    return LayerContext(
        forward_batch=fb, positions=None, zero_allocator=None, owns_residual=True
    )


def test_the_residual_follows_sglangs_boundary_through_a_stack(fake):
    R, H = 4, 3
    fake.rows = R
    log = fake.log
    h = hops.TpHops()
    step = _step()
    emb = torch.arange(R * H, dtype=torch.float32).view(R, H)
    x = h.start(emb.clone(), step)
    want_res = emb.clone()  # the residual on R rows
    for i in range(2):
        layer = _layer(log, i)
        x = h.pre_attention(layer, x, step)
        assert x.shape == (R, H)  # attention input: R rows
        assert fake.inputs[-1][2] == f"qkv{i}"  # the attention's QKV hook gets it
        if i == 0:
            assert torch.equal(x, want_res * 2)  # plain norm of the R rows
        attn = torch.ones(R, H) * (i + 1)  # partial sums over the group
        x = h.post_attention(layer, attn, step)
        assert x.shape == (R // T, H)  # MLP input: this rank's slice
        if i == 0:
            want_res = want_res.tensor_split(T)[RANK].clone()
        want_res += (i + 1) * T
        assert torch.equal(step.residual, want_res)
        assert torch.equal(x, want_res * 3)
        x = torch.full((R // T, H), 0.5)  # MoE output: complete on the slice
        if i == 0:
            want_res += 0.5  # the next layer's fused add
    want_res += 0.5
    out = h.finish(x, Norm(5.0, log, "final"), step)
    assert step.residual is None
    assert torch.equal(out, torch.cat([want_res] * T) * 5)
    assert log == [
        "in0(4)",
        "rs(4->2)",
        "post0+(2)",
        "in1+(2)",
        "ag(2->4)",
        "rs(4->2)",
        "post1+(2)",
        "ag(2->4)",
        "final(4)",
    ]


def test_an_idle_batch_skips_the_final_norm(fake):
    fake.rows = 2
    h = hops.TpHops()
    step = _step(idle=True)
    step.residual = torch.zeros(1, 3)
    out = h.finish(torch.ones(1, 3), Norm(5.0, fake.log, "final"), step)
    assert torch.equal(out, torch.ones(2, 3))
    assert "final(2)" not in fake.log


def test_push_collectives_take_the_hops_they_fit(fake):
    fake.rows = 4
    taken = []

    class Push:
        def all_gather(self, out, x):
            taken.append("ag")
            out.copy_(torch.cat([x] * T))
            return True

        def reduce_scatter(self, local, x):
            taken.append("rs")
            return False  # declined: SGLang's reduce-scatter runs

        def reduce_scatter_add_rmsnorm(self, x, residual, norm):
            taken.append("fused")
            return None

    h = hops.TpHops(Push(), fused_rs_norm=True)
    assert not h.is_stock
    step = _step()
    x = h.start(torch.ones(4, 3), step)
    x = h.pre_attention(_layer(fake.log, 0), x, step)
    h.post_attention(_layer(fake.log, 0), torch.ones(4, 3), step)
    h.finish(torch.ones(2, 3), Norm(1.0, fake.log, "final"), step)
    assert taken == ["fused", "rs", "ag"]
    assert "rs(4->2)" in fake.log  # the declined reduce-scatter fell back


@pytest.mark.parametrize(
    "attn_tp, dense_tp, want",
    [(1, 1, DpHops), (2, 1, hops.TpHops), (4, None, DpHops), (4, 1, hops.TpHops)],
)
def test_the_step_holds_the_residual_where_the_boundary_it_copies_runs(
    attn_tp, dense_tp, want
):
    par = SimpleNamespace(attn_tp_size=attn_tp, moe_dense_tp_size=dense_tp)
    got = hops.hops_for(par)
    assert type(got) is want
    assert got.owns_residual == (want is hops.TpHops)
    assert (hops.tp_hops_reason(par) is None) == (want is hops.TpHops)


def test_the_push_slots_build_one_shared_collectives_object(monkeypatch):
    from sgl_nvidia_mega.glm5_3.dp import attn_tp

    made, built = [], []

    class Push:
        def __init__(self, group, *, fused_rs_norm, **flags):
            made.append((group, fused_rs_norm))

        def build(self, rows):
            built.append(sorted(rows))

        def summary(self):
            return "push"

    monkeypatch.setattr(attn_tp, "AttnTpPush", Push)
    monkeypatch.setattr(hops, "_PUSH", {})
    par = SimpleNamespace(attn_tp_size=4, moe_dense_tp_size=1, attn_tp_group="g")
    both = {"dp.attn_tp_push", "dp.attn_tp_fused_rs_norm"}
    target, push = hops.build_hops(par, both, (8, 16))
    draft, _ = hops.build_hops(par, both, range(1, 4))
    assert push.summary() == "push"
    assert made == [("g", True)]  # one object (one workspace request) per process
    assert built == [[8, 16], [1, 2, 3]]  # each build adds its rows
    assert target.collectives is draft.collectives and target.fused_rs_norm
    # no slot: the stock copy; attention TP 1: SGLang's boundary, nothing requested
    stock, none = hops.build_hops(par, set(), (8,))
    assert type(stock) is hops.TpHops and stock.is_stock and none is None
    one = SimpleNamespace(attn_tp_size=1, moe_dense_tp_size=1, attn_tp_group="g")
    assert type(hops.build_hops(one, both, (8,))[0]) is DpHops
    assert len(made) == 1


def test_a_layer_that_gathers_its_projection_keeps_its_input_on_the_slice(fake):
    R, H = 4, 3
    fake.rows = R
    h = hops.TpHops(slice_inputs=frozenset({1}))
    assert not h.is_stock
    step = _step()
    x = h.start(torch.ones(R, H), step)
    assert step.gather_input == h.gather
    x = h.pre_attention(_layer(fake.log, 0), x, step)
    assert x.shape[0] == R and not step.input_on_slices  # first layer: its own rows
    x = h.post_attention(_layer(fake.log, 0), torch.ones(R, H), step)
    x = h.pre_attention(_layer(fake.log, 1), torch.ones(R // T, H), step)
    assert x.shape[0] == R // T and step.input_on_slices  # no gather
    assert "ag(2->4)" not in fake.log


@pytest.mark.parametrize(
    "layer_id, compiled, pushes, early",
    [
        (1, True, True, True),
        (2, True, True, False),  # a layer the build did not serve
        (1, False, True, False),  # a row count the build did not compile
        (1, True, False, False),  # the next launch is not the qkv_a push GEMM
    ],
)
def test_the_input_norm_triggers_early_only_before_the_push_gemm(
    fake, monkeypatch, layer_id, compiled, pushes, early
):
    from sgl_nvidia_mega.glm5_3.sm103.attn_tp import rmsnorm_early

    R, H = 4, 3
    fake.rows = R
    calls = []

    def early_norm(x, residual, weight, eps):
        calls.append((x.shape[0], weight, eps))
        residual += x
        x.copy_(residual * 2.0)

    monkeypatch.setattr(rmsnorm_early, "fused_add_rmsnorm_early", early_norm)
    monkeypatch.setattr(rmsnorm_early, "built", lambda h, dtype, rows: compiled)
    h = hops.TpHops(slice_inputs=frozenset({1, 2}))
    seen = []
    h.early_norm = (
        frozenset({1}),
        lambda layer, x, step: (
            seen.append((layer.self_attn.layer_id, x.shape[0])) or pushes
        ),
    )
    assert not h.is_stock
    step = _step()
    h.start(torch.ones(R, H), step)
    h.pre_attention(_layer(fake.log, 0), torch.ones(R, H), step)
    h.post_attention(_layer(fake.log, 0), torch.ones(R, H), step)
    layer = _layer(fake.log, layer_id)
    layer.input_layernorm.weight = SimpleNamespace(data="w")
    layer.input_layernorm.variance_epsilon = 1e-5
    residual = step.residual.clone()
    out = torch.full((R // T, H), 0.5)
    x = h.pre_attention(layer, out.clone(), step)
    # either way: residual += output, x = norm(residual) on the slice, no gather
    assert torch.equal(step.residual, residual + 0.5)
    assert torch.equal(x, (residual + 0.5) * 2.0) and step.input_on_slices
    assert calls == ([(R // T, "w", 1e-5)] if early else [])
    assert (f"in{layer_id}+({R // T})" in fake.log) is not early
    if layer_id == 1 and compiled:
        assert seen == [(1, R // T)]
