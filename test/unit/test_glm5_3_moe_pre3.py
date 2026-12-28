# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""g1 / g2 ``pre`` = 3 form (CPU): which engines take it, and the forms compile_specs builds."""

import pytest

from sgl_nvidia_mega.glm5_3.sm103.moe import api
from sgl_nvidia_mega.glm5_3.sm103.moe.engine import Nvfp4MoeSmallM


def test_engine_forms():
    for mode in ("g1", "g2"):
        assert Nvfp4MoeSmallM(mode).knobs() == {}
        assert Nvfp4MoeSmallM(mode, pre=1).knobs() == {}
        assert Nvfp4MoeSmallM(mode, pre=3).knobs() == {"pre": 3}
    with pytest.raises(ValueError):
        Nvfp4MoeSmallM("g2", merge=False, pre=3)
    with pytest.raises(ValueError):
        Nvfp4MoeSmallM("g1", pre=2)


@pytest.mark.parametrize("quarters", [4, 8])
@pytest.mark.parametrize("pre3", [False, True])
def test_compile_specs(quarters, pre3):
    pytest.importorskip("cutlass")
    specs = api.compile_specs(shared=True, quarters=quarters, pre3=pre3)
    assert ("g4" in specs) is (quarters == 4)
    for mode in ("g1", "g2"):
        kernel = specs[mode][0]
        assert kernel.mode == mode and kernel.quarters == quarters
        assert kernel.pre == (3 if pre3 else 1)
