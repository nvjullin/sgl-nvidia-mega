# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The kmla sparse MLA in place of the TRT-LLM sparse MLA (glm5_3/dp/kmla.py), on CPU
with the kernel module and the cluster-occupancy query faked.

- every setup and DSA backend kmla cannot serve is refused, each reason named (SGLang's
  TRT-LLM skip-softmax decode among them); above 16 query heads per rank it runs only
  when SGLANG_NVIDIA_MEGAKERNEL_SLOTS lists it;
- a row count takes the finest served split count whose clusters fit one wave, and is
  not served past the 4-split wave;
- the build compiles each selected split variant once and sizes its workspace for the
  largest row count that selects it; it refuses heads the kernel has no layout for and
  refuses to run under CUDA graph capture;
- a call launches the kernel on the TRT-LLM call's operands (the query made
  contiguous, the cache as 576-byte rows, the softmax scale in log2 units) and raises
  for a row count the build did not serve or a head count it was not built for;
- where CuTe DSL is installed, the kernel module's workspace size and operand checks;
- on an SM100-family GPU (skipped elsewhere), the kernel itself: within the FP8-P error
  class of an FP32 reference at every head count and split count, inside one cluster
  wave and past it, with full, partial, one-key and key-less rows (zeros); bitwise
  repeatable and the same when replayed from a CUDA graph; and the build's served rows
  on the device's own cluster wave, launching what the kernel computes directly.
"""

import contextlib
import math
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

import sgl_nvidia_mega.glm5_3.sm103.attention as attention_pkg
from sgl_nvidia_mega.glm5_3.dp import kmla

KERNEL = "sgl_nvidia_mega.glm5_3.sm103.attention.kmla_sparse_mla_decode"
CLUSTERS = {8: 16, 4: 37}
CPU = torch.device("cpu")
FP8 = torch.float8_e4m3fn


def _numel(rows, heads, splits):
    return max(1, rows * splits * max(splits - 1, 1) * (512 // splits) * heads)


@pytest.fixture
def kernel(monkeypatch):
    """The kernel module, faked: records compiles and launches."""
    log = []
    mod = ModuleType(KERNEL)

    def compile_decode(device_index, heads, splits):
        log.append(("compile", device_index, heads, splits))

    def sparse_mla_decode(q, kv_rows, indices, out, workspace, **kw):
        log.append(("launch", q, kv_rows, indices, out, workspace, kw))
        out.fill_(1.0)

    mod.workspace_numel = _numel
    mod.compile_decode = compile_decode
    mod.sparse_mla_decode = sparse_mla_decode
    monkeypatch.setitem(sys.modules, KERNEL, mod)
    monkeypatch.setattr(attention_pkg, "kmla_sparse_mla_decode", mod, raising=False)
    monkeypatch.setattr(kmla, "max_clusters", lambda device: dict(CLUSTERS))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return SimpleNamespace(log=log, module=mod)


def _view(**kw):
    base = dict(
        decode_impl="trtllm",
        kv_cache_dtype=FP8,
        kv_cache_dim=576,
        dcp_size=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def _setup(**kw):
    base = dict(
        capability=(10, 3),
        heads=16,
        top_k=2048,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        dcp_size=1,
        modes=("target_verify", "draft_extend", "draft_decode", "decode"),
        k_scales={0: None, 1: 1.0},
    )
    base.update(kw)
    return kmla.setup_reasons(**base)


# admission -----------------------------------------------------------------------------


def test_admits_the_served_setup_and_backend(monkeypatch):
    from sgl_nvidia_mega.glm5_3 import runtime

    assert _setup() == []
    assert _setup(capability=(10, 0)) == []
    assert kmla.view_reasons(_view()) == []
    monkeypatch.setattr(runtime, "listed", lambda slot: slot == kmla.SLOT)
    assert _setup(heads=32) == [] and _setup(heads=64) == []


@pytest.mark.parametrize(
    "heads, listed, refused",
    [(16, False, False), (32, False, True), (64, False, True), (32, True, False)],
)
def test_ships_up_to_16_heads_per_rank_and_above_runs_only_when_listed(
    monkeypatch, heads, listed, refused
):
    from sgl_nvidia_mega.glm5_3 import runtime

    monkeypatch.setattr(runtime, "listed", lambda slot: listed and slot == kmla.SLOT)
    reasons = _setup(heads=heads)
    if refused:
        assert reasons == [
            f"{heads} query heads per rank (it ships at <= 16; list dp.attn_tp_kmla "
            "in SGLANG_NVIDIA_MEGAKERNEL_SLOTS to run it)"
        ]
    else:
        assert reasons == []
    assert kmla.heads_reason(8, listed=False) is None


@pytest.mark.parametrize(
    "kw, needle",
    [
        (dict(capability=(9, 0)), "SM100-family"),
        (dict(capability=(12, 0)), "SM100-family"),
        (dict(heads=8), "8 query heads"),
        (dict(heads=128), "128 query heads"),
        (dict(top_k=1024), "top-k 1024"),
        (dict(kv_lora_rank=256), "latent / RoPE 256 / 64"),
        (dict(qk_rope_head_dim=0), "latent / RoPE 512 / 0"),
        (dict(dcp_size=2), "DCP 2"),
        (dict(modes=("target_verify", "prefill")), "['prefill']"),
        (dict(k_scales={3: 0.5, 4: None, 5: 2.0}), "layers [3, 5]"),
    ],
)
def test_refuses_each_unserved_setup(kw, needle):
    reasons = _setup(**kw)
    assert len(reasons) == 1 and needle in reasons[0], reasons


def test_refuses_the_trtllm_skip_softmax_decode(monkeypatch):
    from sglang.srt.environ import envs

    knob = envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR
    monkeypatch.setattr(knob, "get", lambda: 0.5)
    assert _setup() == ["TRTLLM-Gen skip-softmax decode is on"]
    monkeypatch.setattr(knob, "get", lambda: None)
    assert _setup() == []


def test_names_every_setup_reason():
    reasons = _setup(capability=(9, 0), heads=8, top_k=512, modes=("prefill",))
    assert len(reasons) == 4, reasons


@pytest.mark.parametrize(
    "kw, needle",
    [
        (dict(decode_impl="flashmla_kv"), "decode backend flashmla_kv"),
        (dict(kv_cache_dtype=torch.bfloat16), "raw FP8 MLA cache"),
        (dict(kv_cache_dim=656), "raw FP8 MLA cache"),
        (dict(dcp_size=2), "DCP 2"),
        (dict(kv_lora_rank=256), "latent / RoPE 256 / 64"),
    ],
)
def test_refuses_each_unserved_backend(kw, needle):
    reasons = kmla.view_reasons(_view(**kw))
    assert len(reasons) == 1 and needle in reasons[0], reasons


def test_refuses_a_backend_that_is_not_dsa():
    assert kmla.view_reasons(None) == ["the attention backend is not DSA"]


# split counts --------------------------------------------------------------------------


def test_split_count_by_cluster_wave():
    picks = {r: kmla.splits_for(r, CLUSTERS) for r in (0, 1, 6, 16, 17, 24, 37, 38, 48)}
    assert picks == {
        0: None,
        1: 8,
        6: 8,
        16: 8,
        17: 4,
        24: 4,
        37: 4,
        38: None,
        48: None,
    }


def test_cluster_wave_is_queried_per_split_at_one_cta_per_sm(monkeypatch):
    calls = []

    def get_max_active_clusters(cluster_size, occupancy):
        calls.append((cluster_size, occupancy))
        return CLUSTERS[cluster_size]

    name = "sglang.kernels.jit.utils.occupancy"
    occupancy = ModuleType(name)
    occupancy.get_max_active_clusters = get_max_active_clusters
    monkeypatch.setitem(sys.modules, name, occupancy)
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    assert kmla.max_clusters(torch.device("cuda", 0)) == CLUSTERS
    assert calls == [(8, 1), (4, 1)]


# build ---------------------------------------------------------------------------------


def test_build_compiles_each_selected_split_once_and_sizes_its_workspace(kernel):
    built = kmla.build(device=CPU, heads=16, rows=(6, 8, 16, 17, 24, 37, 38, 48, 0, 8))
    assert built.rows == (6, 8, 16, 17, 24, 37)
    assert [built.splits(r) for r in built.rows] == [8, 8, 8, 4, 4, 4]
    assert built.unserved == (38, 48)
    assert not built.serves(38) and not built.serves(0) and built.serves(17)
    assert kernel.log == [("compile", None, 16, 8), ("compile", None, 16, 4)]
    ws = built._workspaces
    assert sorted(ws) == [4, 8]
    assert ws[8].numel() == _numel(16, 16, 8) and ws[4].numel() == _numel(37, 16, 4)
    assert all(w.dtype == torch.float32 and not w.any() for w in ws.values())
    summary = built.summary()
    assert "rows [6, 8, 16] on 8 KV splits" in summary
    assert "rows [17, 24, 37] on 4 KV splits" in summary
    assert "rows [38, 48] on TRT-LLM" in summary


def test_build_compiles_only_the_selected_split(kernel):
    built = kmla.build(device=CPU, heads=32, rows=(6, 12))
    assert kernel.log == [("compile", None, 32, 8)]
    assert sorted(built._workspaces) == [8]
    assert built._workspaces[8].numel() == _numel(12, 32, 8)


def test_build_refuses_under_capture(kernel, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="capture"):
        kmla.build(device=CPU, heads=16, rows=(6,))
    assert kernel.log == []


def test_build_refuses_heads_without_a_layout(kernel):
    with pytest.raises(ValueError, match="24 heads"):
        kmla.build(device=CPU, heads=24, rows=(6,))
    assert kernel.log == []


# forward -------------------------------------------------------------------------------


def _operands(rows, heads=16, slots=128):
    q = torch.zeros((rows, heads, 576), dtype=FP8)
    kv = torch.zeros((slots // 64, 1, 64, 576), dtype=torch.uint8)
    page = torch.full((rows, 2048), -1, dtype=torch.int32)
    seq_lens = torch.ones(rows, dtype=torch.int32)
    return q, kv, page, seq_lens


def test_forward_launches_on_the_trtllm_operands(kernel):
    built = kmla.build(device=CPU, heads=16, rows=(6, 24))
    kernel.log.clear()
    for rows, splits in ((6, 8), (24, 4)):
        q, kv, page, seq_lens = _operands(rows)
        out = built.forward(q, kv, page, seq_lens, 0.0625)
        (call,) = kernel.log
        kernel.log.clear()
        _, q_k, kv_k, page_k, out_k, ws_k, kw = call
        assert q_k is q
        assert kv_k.shape == (128, 576) and kv_k.data_ptr() == kv.data_ptr()
        assert page_k is page
        assert out_k is out and out.shape == (rows, 16, 512)
        assert out.dtype == torch.bfloat16 and bool((out == 1).all())
        assert ws_k is built._workspaces[splits]
        assert kw == dict(
            sm_scale_log2=0.0625 * math.log2(math.e), out_scale=1.0, splits=splits
        )


def test_forward_makes_the_query_contiguous(kernel):
    built = kmla.build(device=CPU, heads=16, rows=(6,))
    kernel.log.clear()
    q, kv, page, seq_lens = _operands(6)
    wide = torch.zeros((6, 32, 576), dtype=FP8)[:, :16]
    built.forward(wide, kv, page, seq_lens, 1.0)
    q_k = kernel.log[0][1]
    assert q_k.is_contiguous() and q_k.shape == (6, 16, 576)


def test_forward_raises_for_unbuilt_rows_and_heads(kernel):
    built = kmla.build(device=CPU, heads=16, rows=(6, 48))
    kernel.log.clear()
    for rows in (7, 48):
        q, kv, page, seq_lens = _operands(rows)
        with pytest.raises(RuntimeError, match=f"{rows} rows were not built"):
            built.forward(q, kv, page, seq_lens, 1.0)
    q, kv, page, seq_lens = _operands(6, heads=32)
    with pytest.raises(ValueError, match="built for 16 heads"):
        built.forward(q, kv, page, seq_lens, 1.0)
    assert kernel.log == []


def test_check_view_raises_on_a_backend_kmla_cannot_serve(kernel):
    built = kmla.build(device=CPU, heads=16, rows=(6,))
    built.check_view(_view())
    with pytest.raises(RuntimeError, match="decode backend flashmla_kv"):
        built.check_view(_view(decode_impl="flashmla_kv"))


# the kernel module (needs CuTe DSL) ------------------------------------------------------


@pytest.fixture
def real_kernel(monkeypatch):
    pytest.importorskip("cutlass")
    monkeypatch.delitem(sys.modules, KERNEL, raising=False)
    import importlib

    return importlib.import_module(KERNEL)


def test_kernel_workspace_numel(real_kernel):
    for rows, heads, splits in ((1, 16, 8), (37, 16, 4), (16, 64, 8), (5, 32, 1)):
        assert real_kernel.workspace_numel(rows, heads, splits) == _numel(
            rows, heads, splits
        )


def test_kernel_refuses_operands_it_cannot_address(real_kernel):
    rows, heads = 4, 16
    q = torch.zeros((rows, heads, 576), dtype=FP8)
    kv = torch.zeros((64, 576), dtype=FP8)
    idx = torch.full((rows, 2048), -1, dtype=torch.int32)
    out = torch.empty((rows, heads, 512), dtype=torch.bfloat16)
    ws = torch.zeros(real_kernel.workspace_numel(rows, heads, 8))
    real_kernel._check(q, kv, idx, out, ws, 8)
    bad = [
        (q[:, :8], kv, idx, out, ws, 8),
        (q, kv[:, :512], idx, out, ws, 8),
        (q, kv, idx[:, :1024], out, ws, 8),
        (q, kv, idx.to(torch.int64), out, ws, 8),
        (q, kv, idx, out.float(), ws, 8),
        (q, kv, idx, out, ws[:-1], 8),
        (q, kv, idx, out, ws, 3),
    ]
    for args in bad:
        with pytest.raises(ValueError):
            real_kernel._check(*args)


def test_kernel_refuses_to_compile_under_capture(real_kernel, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="capture"):
        real_kernel.compile_decode(0, 16, 8)


def test_kernel_launch_raises_without_a_compiled_variant(real_kernel):
    rows, heads = 2, 32
    q = torch.zeros((rows, heads, 576), dtype=FP8)
    kv = torch.zeros((64, 576), dtype=FP8)
    idx = torch.full((rows, 2048), -1, dtype=torch.int32)
    out = torch.empty((rows, heads, 512), dtype=torch.bfloat16)
    ws = torch.zeros(real_kernel.workspace_numel(rows, heads, 4))
    with pytest.raises(RuntimeError, match="not compiled"):
        real_kernel.sparse_mla_decode(
            q, kv, idx, out, ws, sm_scale_log2=1.0, out_scale=1.0, splits=4
        )


# the kernel on an SM100-family GPU ----------------------------------------------------

SM100 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10
# cache slots the index rows pick from
SLOTS = 40000
# keys per index row, cycled over the rows: full, partial, one key, none, partial
VALID = (2048, 1500, 1, 0, 777)
SM_SCALE = 1.0 / math.sqrt(576)


@pytest.fixture(scope="module")
def gpu_kernel():
    """The kernel module, on an SM100-family GPU with CuTe DSL installed."""
    if not SM100:
        pytest.skip("kmla runs on SM100-family GPUs")
    pytest.importorskip("cutlass")
    import importlib

    mod = importlib.import_module(KERNEL)
    assert hasattr(mod, "KmlaDecode"), "the kernel module is faked"
    return mod


def _gpu_operands(rows, heads, seed=0):
    gen = torch.Generator().manual_seed(seed)
    kv = torch.randn(SLOTS, 576, generator=gen).clamp(-448, 448).to(FP8).cuda()
    q = torch.randn(rows, heads, 576, generator=gen).clamp(-448, 448).to(FP8).cuda()
    idx = torch.full((rows, 2048), -1, dtype=torch.int32)
    for r in range(rows):
        v = VALID[r % len(VALID)]
        # distinct slots in a shuffled order: the kernel must not assume sorted rows
        idx[r, :v] = torch.randperm(SLOTS, generator=gen)[:v].to(torch.int32)
    return q, kv, idx.cuda()


def _fp32_reference(q, kv, idx):
    out = torch.zeros(q.shape[0], q.shape[1], 512, device=q.device)
    kvf = kv.float()
    for r in range(q.shape[0]):
        sel = idx[r][idx[r] >= 0].long()
        if sel.numel():
            k = kvf[sel]
            p = torch.softmax(q[r].float() @ k.T * SM_SCALE, dim=-1)
            out[r] = p @ k[:, :512]
    return out


def _launch(mod, q, kv, idx, splits):
    rows, heads = q.shape[:2]
    mod.compile_decode(q.device.index, heads, splits)
    ws = torch.zeros(
        mod.workspace_numel(rows, heads, splits), dtype=torch.float32, device=q.device
    )
    out = torch.full(
        (rows, heads, 512), float("nan"), dtype=torch.bfloat16, device=q.device
    )
    mod.sparse_mla_decode(
        q,
        kv,
        idx,
        out,
        ws,
        sm_scale_log2=SM_SCALE * math.log2(math.e),
        out_scale=1.0,
        splits=splits,
    )
    return out, ws


@pytest.mark.parametrize("heads", (16, 32, 64))
@pytest.mark.parametrize("splits", (8, 4))
# 16 and 37 rows run past one wave of clusters on GB300 (15 clusters of 8 CTAs, 36 of 4)
@pytest.mark.parametrize("rows", (1, 7, 16, 37))
def test_kernel_matches_an_fp32_reference(gpu_kernel, rows, splits, heads):
    q, kv, idx = _gpu_operands(rows, heads)
    out, _ = _launch(gpu_kernel, q, kv, idx, splits)
    out = out.float()
    assert torch.isfinite(out).all(), (rows, splits, heads)
    keyless = (idx < 0).all(dim=1)
    assert not out[keyless].any(), "a row without a key must be zeros"
    ref = _fp32_reference(q, kv, idx)
    live = ~keyless
    err = (out[live] - ref[live]).norm(dim=-1) / ref[live].norm(dim=-1).clamp_min(1e-6)
    # P in E4M3 (3 mantissa bits) over up to 2048 keys, and a BF16 output: the error
    # class of the TRT-LLM sparse MLA, which holds P the same way
    worst = err.max().item()
    assert worst < 3e-2, f"rel L2 error {worst:.4f}"


@pytest.mark.parametrize("splits", (8, 4))
def test_kernel_is_repeatable_and_replays_from_a_cuda_graph(gpu_kernel, splits):
    q, kv, idx = _gpu_operands(12, 32, seed=1)
    first, ws = _launch(gpu_kernel, q, kv, idx, splits)
    second, _ = _launch(gpu_kernel, q, kv, idx, splits)
    assert torch.equal(first, second)
    out = torch.empty_like(first)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gpu_kernel.sparse_mla_decode(
            q,
            kv,
            idx,
            out,
            ws,
            sm_scale_log2=SM_SCALE * math.log2(math.e),
            out_scale=1.0,
            splits=splits,
        )
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, first)


def test_build_serves_the_device_cluster_wave(gpu_kernel):
    device = torch.device("cuda", torch.cuda.current_device())
    clusters = kmla.max_clusters(device)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    # a cluster's CTAs share one GPC, so a wave holds at most SMs / splits clusters
    assert 0 < clusters[8] * 8 <= sms and 0 < clusters[4] * 4 <= sms, (clusters, sms)
    edge = clusters[4]
    built = kmla.build(device=device, heads=16, rows=range(1, edge + 3))
    assert built.rows == tuple(range(1, edge + 1))
    assert built.unserved == (edge + 1, edge + 2)
    assert [built.splits(r) for r in built.rows] == [
        8 if r <= clusters[8] else 4 for r in built.rows
    ]
    for rows in (clusters[8], edge):
        q, kv, idx = _gpu_operands(rows, 16, seed=2)
        direct, _ = _launch(gpu_kernel, q, kv, idx, built.splits(rows))
        out = built.forward(q, kv.view(-1, 1, 64, 576), idx, None, SM_SCALE)
        assert torch.equal(out, direct), rows
