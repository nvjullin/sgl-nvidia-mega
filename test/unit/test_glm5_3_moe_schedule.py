# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""g1 / g2 schedule tables (CPU): every routed unit and every shared quarter is placed once,
at 4 quarters (TP 8) and 8 (TP 4), and the 4-quarter g2 table is the rule written out."""

import pytest
import torch

from sgl_nvidia_mega.glm5_3.sm103.moe import schedule as S


@pytest.mark.parametrize("nc", [32, 36, 52])
def test_g2_rule(nc):
    want = torch.zeros(nc, S.G2_D, S.G2_ROW, dtype=torch.int16)
    for d in range(S.G2_D):
        units = 4 * d
        lists = [[] for _ in range(nc)]
        rc = nc - S.SH_CLUSTERS
        cap = min((units + 3 * S.SH_CLUSTERS + nc - 1) // nc, S.G2_MAX_UNITS)
        lim = min(units, rc * cap)
        for cl in range(S.SH_CLUSTERS):
            lists[cl].append(-1)
        for u in range(lim):
            lists[S.SH_CLUSTERS + u % rc].append(u)
        for u in range(lim, units):
            lists[(u - lim) % S.SH_CLUSTERS].append(u)
        for cl in range(nc):
            want[cl, d, 0] = len(lists[cl])
            for k, u in enumerate(lists[cl]):
                want[cl, d, 1 + k] = u
    assert torch.equal(S.g2_table(nc, True), want.view(nc, -1))


@pytest.mark.parametrize("quarters", [4, 8])
@pytest.mark.parametrize("nc", [36, 52])
def test_cover(nc, quarters):
    for build, dmax, row in ((S.g1_table, 32, S.G1_ROW), (S.g2_table, 64, S.G2_ROW)):
        flat = build(nc, True, quarters=quarters)
        tab = flat[:, : (dmax + 1) * row].view(nc, dmax + 1, row)
        for d in range(dmax + 1):
            seen = []
            for cl in range(nc):
                n = int(tab[cl, d, 0])
                seen += [int(x) for x in tab[cl, d, 1 : 1 + n]]
            assert sorted(u for u in seen if u >= 0) == list(range(quarters * d))
            assert seen.count(-1) == quarters
