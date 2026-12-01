# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Speculative step hooks vs SGLang's chain top-p verify sampling (CPU): the switches that replace
eagle_utils._tree_accept with this package's copy refuse to start with it, and the others leave
SGLang's _tree_accept in place."""

import pytest

from sgl_nvidia_mega.spec_step import hooks, switches

_TREE_ACCEPT = "sglang.srt.speculative.eagle_utils._tree_accept"


@pytest.fixture
def clean_env(monkeypatch):
    for name in (*switches.ALL, hooks._CHAIN_TOPP):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.mark.parametrize("lifted", hooks._LIFTED_TREE_ACCEPT)
def test_chain_topp_refuses_a_switch_that_replaces_tree_accept(clean_env, lifted):
    """The copy has no chain top-p branch, so the pair would drop the sampling mode silently."""
    clean_env.setenv(lifted, "1")
    clean_env.setenv(hooks._CHAIN_TOPP, "1")
    with pytest.raises(RuntimeError, match=f"{hooks._CHAIN_TOPP}.*{lifted}"):
        hooks.hooks()


def test_chain_topp_keeps_other_switches(clean_env):
    clean_env.setenv(switches.FUSED_DRAFT_EXTEND_TAIL, "1")
    clean_env.setenv(hooks._CHAIN_TOPP, "1")
    targets = [target for target, _, _ in hooks.hooks()]
    assert targets and _TREE_ACCEPT not in targets
