# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""uk_qpack, the fused W_UK absorb + q / k RoPE + FP8 + MLA KV write of a DP-attention layer
(glm5_3/dp/uk_qpack.py and sm103/attention/uk_qpack{,_tcgen05}.py), on CPU with the kernel
launches faked:

- the kernel per row count: tcgen05 at 17-128 rows, <= 16 heads and <= 8 rows a head (where
  its q RoPE covers every head) on SM100-family GPUs, Triton otherwise;
- every W_UK / RoPE setup uk_qpack cannot serve is refused at build, by name;
- every KV layout and write-slot fact that would make the fused write differ from the stock
  ``set_mla_kv_buffer`` declines, by name; the write target is the layer's key buffer as
  [slots, 576] FP8 rows at the forward's out_cache_loc;
- nothing compiles inside CUDA-graph capture, and a launch at an unbuilt row count or an
  unwarmed Triton specialization raises before launching;
- a call hands the stock path's operands to the built kernel.
"""

import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_3.dp import uk_qpack as glue

BF16 = torch.bfloat16
FP8 = torch.float8_e4m3fn
H, K, N, R = 16, 192, 512, 64


class _Cuda(torch.Tensor):
    """A CPU tensor that reads as a CUDA one (the setup checks)."""

    @property
    def is_cuda(self):
        return True


def _w_kc(heads=H, k=K, n=N, dtype=BF16):
    # the loader's layout: [heads, K, N] with strides (K * N, 1, K)
    w = torch.zeros((heads, k, n), dtype=dtype).transpose(1, 2).contiguous()
    return w.transpose(1, 2).as_subclass(_Cuda)


def _cos_sin(width=R, dtype=torch.float32):
    return torch.zeros((1024, width), dtype=dtype)


class _Mode:
    def __init__(self, name):
        self.name = name

    def is_decode(self):
        return self.name == "DECODE"

    def is_target_verify(self):
        return self.name == "TARGET_VERIFY"


# DsaView.kv_store_layout as SGLang's kv_store_layout builds it
RAW_FP8 = SimpleNamespace(
    raw_fp8=True, row_bytes=576, nope_width=512, rope_width=64, rope_offset=512
)
FP8_DS_MLA = SimpleNamespace(
    raw_fp8=False, row_bytes=656, nope_width=512, rope_width=64, rope_offset=528
)
BF16_ROWS = SimpleNamespace(
    raw_fp8=False, row_bytes=1152, nope_width=512, rope_width=64, rope_offset=1024
)


def _view(layout=RAW_FP8, dcp=1, loc=None, physical=True, buffers=None, write=True):
    """A ForwardView of a DSA forward: layout, write slots and per-layer key buffers."""
    slots = 32
    if buffers is None:
        buffers = {
            i: torch.zeros((slots, 1, 576), dtype=torch.uint8).view(FP8) for i in (3, 4)
        }
    return SimpleNamespace(
        dsa=SimpleNamespace(kv_store_layout=layout, dcp_size=dcp),
        write=(
            SimpleNamespace(
                out_cache_loc=torch.arange(4) if loc is None else loc,
                physical=physical,
                page_size=64,
            )
            if write
            else None
        ),
        kv_pool=SimpleNamespace(get_key_buffer=lambda layer_id: buffers[layer_id]),
    )


@pytest.fixture(autouse=True)
def _fresh_logs():
    glue._log_declined.cache_clear()
    yield
    glue._log_declined.cache_clear()


# ---- the kernel per row count ----


def _pick(rows, heads=H, k=K, n=N, r=R, sm100=True):
    return glue.pick(rows, heads=heads, k_dim=k, n_dim=n, rope_dim=r, sm100=sm100)


def test_tcgen05_serves_17_to_128_rows_at_16_heads():
    assert [r for r in range(1, 200) if _pick(r) == glue.TCGEN05] == list(
        range(17, 129)
    )


@pytest.mark.parametrize(
    "case",
    [
        dict(heads=32),  # one wave overflows
        dict(sm100=False),
        dict(k=160),  # K not a multiple of 64
        dict(n=256),
        dict(r=32),
    ],
)
def test_triton_serves_everything_else(case):
    assert {_pick(r, **case) for r in range(1, 200)} == {glue.TRITON}


def test_tcgen05_serves_fewer_heads_too():
    assert _pick(17, heads=8) == glue.TCGEN05


@pytest.mark.parametrize("heads, top", [(16, 128), (8, 64), (4, 32)])
def test_tcgen05_serves_at_most_8_rows_a_head(heads, top):
    """Its q RoPE writes every head only with two warps a row (qpe_covers): at 8 heads
    per rank 65-128 rows would leave half the heads' RoPE unwritten."""
    assert [r for r in range(1, 200) if _pick(r, heads=heads) == glue.TCGEN05] == list(
        range(17, top + 1)
    )


# ---- setup refusals ----


def test_uk_qpack_ships_up_to_16_heads_per_rank_and_is_opt_in_above():
    assert glue.heads_reason(16, listed=False) is None
    assert glue.heads_reason(8, listed=False) is None
    why = glue.heads_reason(32, listed=False)
    assert "32 attention heads per rank" in why
    assert "SGLANG_NVIDIA_MEGAKERNEL_SLOTS" in why
    # listed in the slot list, it runs above the bound too
    assert glue.heads_reason(32, listed=True) is None


def test_the_glm5_3_setup_is_served():
    assert (
        glue.setup_reasons(w_kc=_w_kc(), cos_sin_cache=_cos_sin(), is_neox=False) == []
    )


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        (dict(w_kc=_w_kc().as_subclass(torch.Tensor)), "not on a CUDA device"),
        (dict(w_kc=_w_kc(dtype=torch.float16)), "not [heads, K, N] bf16"),
        (dict(w_kc=_w_kc(n=256)), "kv_lora_rank is 256"),
        (dict(w_kc=_w_kc(k=512)), "no W_UK absorb"),
        (dict(w_kc=_w_kc(k=200)), "qk_nope_head_dim 200"),
        (dict(cos_sin_cache=_cos_sin(dtype=BF16)), "the RoPE cache"),
        (dict(cos_sin_cache=_cos_sin(width=32)), "the RoPE cache"),
        (dict(is_neox=True), "NeoX RoPE"),
    ],
)
def test_each_setup_refusal_is_named(kwargs, reason):
    args = dict(w_kc=_w_kc(), cos_sin_cache=_cos_sin(), is_neox=False) | kwargs
    reasons = glue.setup_reasons(**args)
    assert len(reasons) == 1 and reason in reasons[0], reasons


def test_build_refuses_a_setup_by_name(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="NeoX RoPE"):
        glue.build(w_kc=_w_kc(), cos_sin_cache=_cos_sin(), is_neox=True, rows=[8])


# ---- forward modes and the KV write ----


def test_decode_and_target_verify_take_uk_qpack():
    assert glue.mode_reason(_Mode("DECODE")) is None
    assert glue.mode_reason(_Mode("TARGET_VERIFY")) is None
    assert "DRAFT_EXTEND" in glue.mode_reason(_Mode("DRAFT_EXTEND"))


def test_the_raw_fp8_dsa_write_is_served():
    assert glue.kv_write_reasons(_view(), [3, 4]) == []


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        (dict(layout=FP8_DS_MLA), "not raw FP8"),
        (dict(layout=BF16_ROWS), "not raw FP8"),
        (
            dict(layout=SimpleNamespace(**{**vars(RAW_FP8), "row_bytes": 640})),
            "640-byte KV row",
        ),
        (
            dict(layout=SimpleNamespace(**{**vars(RAW_FP8), "rope_offset": 528})),
            "at byte 528",
        ),
        (dict(dcp=2), "decode context parallelism"),
        (dict(write=False), "no write slots"),
        (dict(physical=False), "not marked physical"),
        (dict(loc=torch.arange(8)[::2]), "not contiguous"),
    ],
)
def test_each_write_decline_is_named(kwargs, reason):
    reasons = glue.kv_write_reasons(_view(**kwargs), [3, 4])
    assert len(reasons) == 1 and reason in reasons[0], reasons


def test_a_non_dsa_backend_declines():
    view = _view()
    view.dsa = None
    assert glue.kv_write_reasons(view, [3]) == ["the attention backend is not DSA"]


def test_a_paged_or_mistyped_key_buffer_declines_by_layer():
    buffers = {
        3: torch.zeros((4, 64, 576), dtype=torch.uint8).view(FP8),  # paged
        4: torch.zeros((32, 1, 576), dtype=torch.uint8),  # not the FP8 view
        5: torch.zeros((32, 576), dtype=torch.uint8).view(FP8),  # [slots, row]: served
    }
    reasons = glue.kv_write_reasons(_view(buffers=buffers), [3, 4, 5])
    assert len(reasons) == 2
    assert reasons[0].startswith("layers [3]:") and reasons[1].startswith("layers [4]:")


def test_the_write_target_is_the_stock_store_door():
    """The layer's key buffer (get_key_buffer's [slots, 1, 576] FP8 view of the pool's
    uint8 rows) as [slots, 576] rows, at the forward's out_cache_loc: where
    set_mla_kv_buffer(layer, KVWriteLoc.for_batch(fb), k, k_rope) scatters."""
    view = _view()
    rows, loc = glue.write_target(view, 4)
    buf = view.kv_pool.get_key_buffer(4)
    assert rows.shape == (32, 576) and rows.dtype == FP8
    assert rows.data_ptr() == buf.data_ptr() and rows.stride() == (576, 1)
    assert loc is view.write.out_cache_loc
    flat = _view(buffers={4: torch.zeros((32, 576), dtype=torch.uint8).view(FP8)})
    assert glue.write_target(flat, 4)[0].shape == (32, 576)


def test_decline_reasons_join_mode_and_write():
    reasons = glue.decline_reasons(_view(dcp=2), [3], _Mode("EXTEND"))
    assert len(reasons) == 2 and "EXTEND" in reasons[0]


def test_a_decline_is_logged_once_on_rank_0(monkeypatch, caplog):
    monkeypatch.setattr(glue, "_rank0", lambda: True)
    uk = glue.UkQpack(
        device=torch.device("cpu"), heads=H, k_dim=K, n_dim=N, rope_dim=R, kernels={}
    )
    with caplog.at_level(logging.INFO, logger=glue.__name__):
        assert not uk.served(_view(dcp=2), [3], _Mode("DECODE"))
        assert not uk.served(_view(dcp=2), [3], _Mode("DECODE"))
        assert uk.served(_view(), [3], _Mode("DECODE"))
    declined = [r for r in caplog.records if "no uk_qpack" in r.getMessage()]
    assert (
        len(declined) == 1 and "decode context parallelism" in declined[0].getMessage()
    )


def test_the_real_kv_store_layout_matches_the_rule():
    """With SGLang's binding importable: its raw FP8 576-byte layout is served, fp8_ds_mla
    and BF16 rows decline."""
    try:
        from sglang.srt.kernel_plugins.nvidia.binding import kv_store_layout
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"SGLang's binding does not import here: {type(e).__name__}")

    def layout(row, dtype, scaled):
        return kv_store_layout(
            nope=512,
            rope=64,
            row_elements=row,
            dtype=dtype,
            scaled=scaled,
            scale_ue8m0=False,
        )

    assert glue.kv_write_reasons(_view(layout=layout(576, FP8, False)), [3]) == []
    for args in ((656, FP8, True), (576, BF16, False)):
        assert glue.kv_write_reasons(_view(layout=layout(*args)), [3])


# ---- build ----


@pytest.fixture
def capturing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)


def test_build_refuses_inside_capture(capturing, monkeypatch):
    monkeypatch.setattr(glue, "_warm", lambda **kw: pytest.fail("warmed under capture"))
    with pytest.raises(RuntimeError, match="inside CUDA-graph capture"):
        glue.build(w_kc=_w_kc(), cos_sin_cache=_cos_sin(), is_neox=False, rows=[8])


@pytest.mark.parametrize(
    "heads, capability, tcgen05_rows",
    [(16, (10, 3), [17, 64, 128]), (32, (10, 3), []), (16, (9, 0), [])],
)
def test_build_picks_per_row_count_and_warms_each(
    monkeypatch, heads, capability, tcgen05_rows
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    warmed = []
    monkeypatch.setattr(glue, "_warm", lambda **kw: warmed.append(kw["kernels"]))
    rows = [6, 16, 17, 64, 128, 129, 0]
    uk = glue.build(
        w_kc=_w_kc(heads=heads), cos_sin_cache=_cos_sin(), is_neox=False, rows=rows
    )
    assert uk.rows == (6, 16, 17, 64, 128, 129)
    assert [r for r in uk.rows if uk.kernel(r) == glue.TCGEN05] == tcgen05_rows
    assert warmed == [uk.kernels]
    assert uk.kernel(18) is None
    assert f"on {heads} heads" in uk.summary()


# ---- the call ----


def _operands(rows, heads=H, offset=0):
    """The attention step's operands: q_nope / q_pe views of the q_b output, the normed
    k_nope [rows, 1, N], k_pe a view of the qkv_a latent [rows, 1, R]."""
    q = torch.zeros(rows * heads * (K + R) + offset, dtype=BF16)[offset:]
    q = q.view(rows, heads, K + R)
    latent = torch.zeros((rows, 2048 + N + R), dtype=BF16)
    return dict(
        q_nope=q[..., :K],
        q_pe=q[..., K:],
        k_nope=torch.zeros((rows, 1, N), dtype=BF16),
        k_pe=latent[:, 2048 + N :].unsqueeze(1),
        positions=torch.zeros(rows + 3, dtype=torch.int64),
        cos_sin_cache=_cos_sin(),
        w_kc=_w_kc(heads=heads).as_subclass(torch.Tensor),
        kv_rows=torch.zeros((32, 576), dtype=torch.uint8).view(FP8),
        loc=torch.arange(rows),
    )


def _uk(kernels, heads=H):
    return glue.UkQpack(
        device=torch.device("cpu"),
        heads=heads,
        k_dim=K,
        n_dim=N,
        rope_dim=R,
        kernels=kernels,
    )


def test_a_call_at_an_unbuilt_row_count_raises():
    with pytest.raises(RuntimeError, match="not built for 9 rows"):
        _uk({8: glue.TRITON})(**_operands(9))


def test_a_call_hands_the_stock_operands_to_the_built_kernel(monkeypatch):
    calls = []
    fake = ModuleType("sgl_nvidia_mega.glm5_3.sm103.attention.uk_qpack_tcgen05")
    fake.uk_qpack_tcgen05 = lambda **kw: calls.append((glue.TCGEN05, kw))
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    from sgl_nvidia_mega.glm5_3.sm103.attention import uk_qpack as triton_kernel

    monkeypatch.setattr(
        triton_kernel, "uk_qpack", lambda **kw: calls.append((glue.TRITON, kw))
    )
    uk = _uk({8: glue.TRITON, 24: glue.TCGEN05})
    for rows, kernel in ((8, glue.TRITON), (24, glue.TCGEN05)):
        ops = _operands(rows)
        out = uk(**ops)
        name, kw = calls[-1]
        assert name == kernel
        assert out.shape == (rows, H, N + R) and out.dtype == FP8
        assert kw["q_out"] is out and kw["skip_loc"] == 0
        assert kw["k_nope"].shape == (rows, N) and kw["k_pe"].shape == (rows, R)
        assert kw["k_pe"].data_ptr() == ops["k_pe"].data_ptr()
        # the stock quantize reads the first rows positions
        assert kw["positions"].shape == (rows,)
        assert kw["kv_rows"] is ops["kv_rows"] and kw["loc"] is ops["loc"]
    assert uk(**_operands(0)).shape == (0, H, N + R)
    assert len(calls) == 2


def test_a_call_with_mismatched_slots_raises():
    ops = _operands(8) | dict(loc=torch.arange(9))
    with pytest.raises(ValueError, match="write slots"):
        _uk({8: glue.TRITON})(**ops)


# ---- the Triton kernel's warm-up guard ----


@pytest.fixture
def triton_kernel(monkeypatch):
    pytest.importorskip("triton")
    from sgl_nvidia_mega.glm5_3.sm103.attention import uk_qpack as kernel

    monkeypatch.setattr(kernel, "_WARMED", {})
    state = SimpleNamespace(launches=[], kernel=object())

    def launch(grid, args, constexprs, device):
        state.launches.append((grid, constexprs))
        return state.kernel

    monkeypatch.setattr(kernel, "_launch", launch)
    return SimpleNamespace(mod=kernel, state=state)


def _kernel_args(rows, offset=0):
    ops = _operands(rows, offset=offset)
    return dict(
        q_nope=ops["q_nope"],
        w_kc=ops["w_kc"],
        q_pe=ops["q_pe"],
        k_nope=ops["k_nope"].squeeze(1),
        k_pe=ops["k_pe"].squeeze(1),
        cos_sin_cache=ops["cos_sin_cache"],
        positions=ops["positions"][:rows],
        q_out=torch.empty((rows, H, N + R), dtype=FP8),
        kv_rows=ops["kv_rows"],
        loc=ops["loc"],
    )


def test_triton_launches_only_a_warmed_specialization(triton_kernel):
    mod, state = triton_kernel.mod, triton_kernel.state
    with pytest.raises(RuntimeError, match="no kernel warmed"):
        mod.uk_qpack(**_kernel_args(17))
    assert state.launches == []
    mod.warm_uk_qpack(**_kernel_args(17))
    mod.uk_qpack(**_kernel_args(17))
    # 18 rows: the same Triton specialization (not 1, not a multiple of 16, same blocks)
    mod.uk_qpack(**_kernel_args(18))
    assert mod.uk_qpack_warmed(**_kernel_args(18))
    assert len(state.launches) == 3
    for rows in (16, 32):  # other blocks; a multiple of 16
        assert not mod.uk_qpack_warmed(**_kernel_args(rows))
        with pytest.raises(RuntimeError, match="no kernel warmed"):
            mod.uk_qpack(**_kernel_args(rows))
    # a q_b output that is not 16-byte aligned
    with pytest.raises(RuntimeError, match="no kernel warmed"):
        mod.uk_qpack(**_kernel_args(17, offset=1))
    # int32 slots
    with pytest.raises(RuntimeError, match="no kernel warmed"):
        mod.uk_qpack(
            **(_kernel_args(17) | dict(loc=torch.arange(17, dtype=torch.int32)))
        )
    assert len(state.launches) == 3


def test_triton_raises_when_it_compiled_inside_a_step(triton_kernel):
    mod, state = triton_kernel.mod, triton_kernel.state
    mod.warm_uk_qpack(**_kernel_args(8))
    state.kernel = object()  # Triton compiled another kernel for the call
    with pytest.raises(RuntimeError, match="did not warm"):
        mod.uk_qpack(**_kernel_args(8))


def test_triton_warm_up_refuses_inside_capture(triton_kernel, capturing):
    with pytest.raises(RuntimeError, match="inside CUDA-graph capture"):
        triton_kernel.mod.warm_uk_qpack(**_kernel_args(8))
    assert triton_kernel.state.launches == []


def test_triton_block_config():
    pytest.importorskip("triton")
    from sgl_nvidia_mega.glm5_3.sm103.attention.uk_qpack import block_config

    assert block_config(16) == (32, 32) and block_config(17) == (64, 64)


# ---- the tcgen05 kernel's compile guard ----


@pytest.fixture
def tcgen05_kernel():
    try:
        from sgl_nvidia_mega.glm5_3.sm103.attention import uk_qpack_tcgen05
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"the CuTe DSL does not import here: {type(e).__name__}")
    return uk_qpack_tcgen05


def test_tcgen05_compile_refuses_inside_capture(tcgen05_kernel, capturing, monkeypatch):
    monkeypatch.setattr(tcgen05_kernel, "_COMPILED", {})
    with pytest.raises(RuntimeError, match="inside CUDA-graph capture"):
        tcgen05_kernel.compile_uk_qpack_tcgen05(**_kernel_args(24))
    assert tcgen05_kernel._COMPILED == {}


def test_tcgen05_launches_only_a_compiled_kernel(tcgen05_kernel, monkeypatch):
    monkeypatch.setattr(tcgen05_kernel, "_COMPILED", {})
    with pytest.raises(RuntimeError, match="not compiled"):
        tcgen05_kernel.uk_qpack_tcgen05(**_kernel_args(24))


def test_tcgen05_q_rope_covers_every_head_where_pick_serves_it(tcgen05_kernel):
    tc = tcgen05_kernel
    for heads in range(1, 17):
        for rows in range(17, 129):
            covered = tc.qpe_covers(tc.default_tactic(rows), rows, heads, N)
            assert covered == (rows <= 8 * heads)
            if _pick(rows, heads=heads) == glue.TCGEN05:
                assert covered, (heads, rows)


def test_tcgen05_refuses_a_shape_that_leaves_heads_without_the_rope(tcgen05_kernel):
    heads, rows = 8, 80
    q = torch.zeros((rows, heads, K + R), dtype=BF16)
    latent = torch.zeros((rows, N + R), dtype=BF16)
    with pytest.raises(ValueError, match="without the q RoPE"):
        tcgen05_kernel._prepare(
            q_nope=q[..., :K],
            w_kc=_w_kc(heads=heads).as_subclass(torch.Tensor),
            q_pe=q[..., K:],
            k_nope=latent[:, :N],
            k_pe=latent[:, N:],
            cos_sin_cache=_cos_sin(),
            positions=torch.zeros(rows, dtype=torch.int64),
            q_out=torch.empty((rows, heads, N + R), dtype=FP8),
            kv_rows=torch.zeros((32, 576), dtype=torch.uint8).view(FP8),
            loc=torch.arange(rows),
            q_scale=torch.ones(1),
            tactic=None,
        )


def test_tcgen05_default_tactics_fit():
    """The default tactic of every row count fits the SM100 shared memory at K 192."""
    try:
        from sgl_nvidia_mega.glm5_3.sm103.attention import uk_qpack_tcgen05 as tc
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"the CuTe DSL does not import here: {type(e).__name__}")
    import dataclasses

    for rows in range(1, 129):
        tactic = tc.default_tactic(rows)
        if tactic.mma_n == tc.WIDE_MMA_N:
            tc.validate_tactic(dataclasses.replace(tactic, mma_n=64), 64, N, K)
        else:
            tc.validate_tactic(tactic, rows, N, K)
    assert tc.default_tactic(17).mma_n == tc.WIDE_MMA_N
