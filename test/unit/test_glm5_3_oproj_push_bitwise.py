# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The o_proj push GEMM (glm5_3/sm103/attn_tp/oproj_push.py, SGLang's TGV GEMM with its
row-push epilogue) on an SM100-family GPU: the rows it stores into the owner ranks'
reduce-scatter slots are bit for bit SGLang's stock TGV GEMM's output (``cutedsl_bf16_gemm``, ``_pick_tactic``'s tactic), each 32-bit word
of 0 sent as 0x00008000 (the receive's empty marker), for GLM-5.3's attention-TP 4
o_proj ([6144, 4096]) at every row count it builds, in both phases, and nothing else in
the slots is written. The owners' slots share this GPU: the kernel stores to the
addresses it is given, a peer's or its own. Skips without such a GPU."""

import pytest
import torch

WORLD = 4
N, K = 6144, 4096
SENTINEL = 0xAB


def _sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


pytestmark = pytest.mark.skipif(not _sm100(), reason="needs an SM100-family GPU")


@pytest.fixture(scope="module")
def built():
    pytest.importorskip("cutlass")
    from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import _pick_tactic

    from sgl_nvidia_mega.glm5_3.sm103.attn_tp import oproj_push

    torch.manual_seed(0)
    weight = (torch.randn(N, K, device="cuda") / K**0.5).to(torch.bfloat16)
    # Every row count whose TGV tactic (the TGV GEMM's own pick) the push can run:
    # which of them SGLang's dispatch sends to TGV is a server's configuration
    # (stock_tgv_tactic, SGLang's bf16_gemm_route), not the kernel's numerics.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(oproj_push, "stock_tgv_tactic", _pick_tactic)
        served = oproj_push.build(weight, range(WORLD, 129, WORLD), WORLD)
    assert served
    return oproj_push, weight, served


@pytest.mark.parametrize("phase", [0, 1])
def test_pushed_rows_are_sglangs_tgv_gemm_bit_for_bit(built, phase):
    from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import (
        _pick_tactic,
        cutedsl_bf16_gemm,
    )

    oproj_push, weight, served = built
    slot_bytes = max(served) // WORLD * N * 2
    # [owner][phase][source rank][slot bytes]; this is source rank 0
    slots = torch.empty((WORLD, 2, WORLD, slot_bytes), dtype=torch.uint8, device="cuda")
    bases = torch.tensor(
        [slots[owner, 0, 0].data_ptr() for owner in range(WORLD)],
        dtype=torch.int64,
        device="cuda",
    )
    # the phase is bit 0 of the epoch word's high 32-bit half
    epoch = torch.tensor([phase << 32], dtype=torch.int64, device="cuda")
    for m, tactic in sorted(served.items()):
        assert tactic == _pick_tactic(m, N, K)
        x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
        x[1].zero_()  # an output row of zeros: every word is the empty marker
        want = cutedsl_bf16_gemm(x, weight).view(torch.int32)
        want = torch.where(want == 0, torch.full_like(want, 0x8000), want)
        shard = m // WORLD
        slots.fill_(SENTINEL)
        oproj_push.gemm_reduce_scatter_push(
            x,
            weight,
            torch.empty((m, N), dtype=torch.bfloat16, device="cuda"),
            tactic=tactic,
            owner_bases=bases,
            phase_stride=WORLD * slot_bytes,
            epoch_ptr=epoch.data_ptr(),
            shard_rows=shard,
        )
        torch.cuda.synchronize()
        written = torch.zeros_like(slots, dtype=torch.bool)
        for owner in range(WORLD):
            got = slots[owner, phase, 0, : shard * N * 2].view(torch.int32)
            assert torch.equal(
                got.view(shard, N // 2), want[owner * shard : (owner + 1) * shard]
            ), (m, tactic, owner)
            written[owner, phase, 0, : shard * N * 2] = True
        assert bool((slots[~written] == SENTINEL).all()), (m, tactic)
