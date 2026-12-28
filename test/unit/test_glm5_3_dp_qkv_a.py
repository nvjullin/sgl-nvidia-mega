# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The qkv_a projection gathered after the GEMM (glm5_3.dp.qkv_a), on CPU with SGLang
faked:

- ``mla_qkv_latent`` declines a layer whose input is on all rows; on a slice it pushes
  (where the push serves the rows), or runs the GEMM and the gather (the push
  collectives', else SGLang's), and returns the latent columns of the gathered rows;
- ``mla_qk_norms`` returns the norms the push receive wrote for that layer only;
- ``indexer_key_gate`` returns the gathered [key | gate] columns for that layer's
  indexer only;
- the relayout merges each indexed layer's [fused_qkv_a | indexer wk_weights_proj];
- the early norm compiles SGLang's early-trigger fused add + RMSNorm at build and
  chooses the listed layers' input norms.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3.dp import qkv_a

T = 2  # attention TP size
LATENT = 4  # q_lora + kv_lora + rope of the fake layer


def _module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)


@pytest.fixture
def sg(monkeypatch):
    state = SimpleNamespace(log=[], on_slices=True)
    _module(
        monkeypatch,
        "sglang.srt.layers.quantization.unquant",
        bf16_gemm_dispatch=lambda x, w, b: (
            state.log.append(("gemm", x.shape[0])) or x @ w.t()
        ),
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.dp_attention",
        attn_tp_all_gather_into_tensor=lambda out, y: (
            state.log.append("nccl_ag") or out.copy_(torch.cat([y] * T))
        ),
    )
    _module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_parallel=lambda: SimpleNamespace(attn_tp_size=T),
    )
    _module(
        monkeypatch,
        "sglang.srt.layers.layer_boundary",
        get_attn_tp_context=lambda: SimpleNamespace(
            attn_input_on_slices=state.on_slices
        ),
    )
    return state


class _Push:
    """dp.attn_tp.AttnTpPush's qkv_a push: serves ``rows`` group rows, returns
    ``pushed``."""

    world_size = T

    def __init__(self, log, pushed, rows=(4,)):
        self.log = log
        self.pushed = pushed
        self.rows = rows

    def serves(self, rows):
        return rows in self.rows

    def projection_all_gather_pushed(self, x, weight, norms):
        self.log.append(("push", norms))
        return self.pushed


INDEXER = object()


def _gather(weight, **kw):
    return qkv_a.QkvAGather(
        {7: weight},
        {7: kw.pop("norms", None)},
        latent_widths={7: LATENT},
        indexers={id(INDEXER): 7},
        **kw,
    )


ATTN = SimpleNamespace(layer_id=7)


def test_a_layer_on_all_rows_runs_sglangs_projection(sg):
    sg.on_slices = False
    g = _gather(torch.ones(6, 3))
    assert g.latent(ATTN, torch.ones(4, 3), None) is None
    assert g.key_gate(INDEXER, None) is None and sg.log == []
    # a layer the build did not merge
    sg.on_slices = True
    assert g.latent(SimpleNamespace(layer_id=8), torch.ones(2, 3), None) is None


def test_a_slice_runs_the_gemm_and_sglangs_gather(sg):
    w = torch.arange(18, dtype=torch.float32).view(6, 3)
    g = _gather(w)
    x = torch.ones(2, 3)
    latent = g.latent(ATTN, x, None)
    assert sg.log == [("gemm", 2), "nccl_ag"]
    full = torch.cat([x @ w.t()] * T)
    assert torch.equal(latent, full[:, :LATENT])
    # the indexer of this layer reads the rest; another indexer reads nothing
    assert torch.equal(g.key_gate(INDEXER, None), full[:, LATENT:])
    assert g.key_gate(object(), None) is None
    # no norms were written
    assert g.qk_norms(ATTN, latent[:, :2], latent[:, 2:]) is None


def test_the_push_collectives_gather_before_sglang(sg):
    calls = []

    def gather(out, y):
        calls.append(tuple(out.shape))
        out.copy_(torch.cat([y] * T))
        return out

    g = _gather(torch.ones(6, 3), gather=gather)
    g.latent(ATTN, torch.ones(2, 3), None)
    assert calls == [(4, 6)] and sg.log == [("gemm", 2)]
    # declined: SGLang's
    g = _gather(torch.ones(6, 3), gather=lambda out, y: None)
    g.latent(ATTN, torch.ones(2, 3), None)
    assert sg.log == [("gemm", 2), ("gemm", 2), "nccl_ag"]


def test_a_pushed_projection_takes_its_norms(sg):
    gathered = torch.arange(24, dtype=torch.float32).view(4, 6)
    normed = (torch.zeros(4, 2), torch.zeros(4, 1))
    pushed = SimpleNamespace(gathered=gathered, normed=normed)
    g = _gather(torch.ones(6, 3), norms="norms", push=_Push(sg.log, pushed))
    latent = g.latent(ATTN, torch.ones(2, 3), None)
    assert sg.log == [("push", "norms")]
    assert torch.equal(latent, gathered[:, :LATENT])
    assert g.qk_norms(ATTN, latent[:, :2], latent[:, 2:3]) is normed
    # another layer's call, or rows that do not match, take SGLang's norms
    assert g.qk_norms(SimpleNamespace(layer_id=9), latent, latent) is None
    assert g.qk_norms(ATTN, latent[:3], latent[:3]) is None
    assert torch.equal(g.key_gate(INDEXER, None), gathered[:, LATENT:])


@pytest.mark.parametrize("rows, pushed", [((8,), "unused"), ((4,), None)])
def test_a_push_that_does_not_take_the_call_falls_back(sg, rows, pushed):
    g = _gather(torch.ones(6, 3), push=_Push(sg.log, pushed, rows=rows))
    latent = g.latent(ATTN, torch.ones(2, 3), None)
    assert latent.shape == (4, LATENT)
    # rows the push was not built for: it is not asked
    asked = [("push", None)] if pushed is None else []
    assert sg.log == [*asked, ("gemm", 2), "nccl_ag"]


def test_a_skip_topk_layer_has_no_key_gate(sg):
    g = _gather(torch.ones(LATENT, 3))
    g.latent(ATTN, torch.ones(2, 3), None)
    assert g.key_gate(INDEXER, None) is None


def test_the_relayout_merges_the_indexed_layers_weights(monkeypatch):
    calls = []

    class Relayout:
        def __init__(self, params, row_pad=0):
            self.params = params

    _module(
        monkeypatch,
        "sglang.kernels.plugin_kernels.megakernel.spec",
        WeightRelayout=Relayout,
    )

    def layer(i, skip):
        return SimpleNamespace(
            self_attn=SimpleNamespace(
                layer_id=i,
                skip_topk=skip,
                fused_qkv_a_proj_with_mqa=SimpleNamespace(weight=f"qkv{i}"),
            )
        )

    model = SimpleNamespace(
        model=SimpleNamespace(
            start_layer=0,
            end_layer=3,
            layers=[layer(0, False), layer(1, True), layer(2, False)],
        )
    )
    binding = SimpleNamespace(
        relayout_weights=lambda specs: (
            calls.append([s.params for s in specs])
            or [f"merged{k}" for k in range(len(specs))]
        )
    )
    got = qkv_a.relayout(model, binding)
    assert got == {0: "merged0", 1: "qkv1", 2: "merged1"}
    assert calls == [
        [
            (
                "model.layers.0.self_attn.fused_qkv_a_proj_with_mqa.weight",
                "model.layers.0.self_attn.indexer.wk_weights_proj.weight",
            ),
            (
                "model.layers.2.self_attn.fused_qkv_a_proj_with_mqa.weight",
                "model.layers.2.self_attn.indexer.wk_weights_proj.weight",
            ),
        ]
    ]


def test_the_early_norm_compiles_and_chooses_the_listed_layers(monkeypatch):
    compiled = []
    mode = SimpleNamespace(FUSED_ADD="fused_add")
    _module(
        monkeypatch,
        "sglang.kernels.ops.layernorm.norm",
        RMSNormMode=mode,
        precompile_rmsnorm=lambda *a, **kw: compiled.append((a, kw)),
    )
    norms = [object() for _ in range(3)]
    model = SimpleNamespace(
        model=SimpleNamespace(
            start_layer=0,
            end_layer=3,
            layers=[
                SimpleNamespace(
                    input_layernorm=norms[i], self_attn=SimpleNamespace(layer_id=i)
                )
                for i in range(3)
            ],
        )
    )
    early = qkv_a.build_early_norm(model, frozenset({1, 2}), 6144)
    # positional, as SGLang's fused_add_rmsnorm calls it
    assert compiled == [((6144, torch.bfloat16, "fused_add", False, True), {})]
    assert len(early) == 2
    assert [early(n) for n in norms] == [False, True, True]
    assert not early(object())
