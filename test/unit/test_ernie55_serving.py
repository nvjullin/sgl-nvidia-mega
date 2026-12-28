# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("sglang.srt.arg_groups.resolution_hooks")

from sglang.srt.arg_groups import model_override_base  # noqa: E402

from sgl_nvidia_mega.ernie55 import serving  # noqa: E402

OPT_ENV = "SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION"
SYNC_ENV = "SGLANG_SPEC_TP_SYNC"


@pytest.fixture
def resolve(monkeypatch):
    from sglang.srt import platforms

    monkeypatch.setattr(
        platforms, "_current_platform", SimpleNamespace(is_cuda=lambda: True)
    )

    def run(*, enabled=True, arch="Ernie5_5_MoeForCausalLM"):
        server = SimpleNamespace(enable_megakernel=enabled)
        hf_config = SimpleNamespace(architectures=[arch])
        monkeypatch.setattr(model_override_base, "resolving_view", lambda sa: sa)
        monkeypatch.setattr(
            model_override_base,
            "model_config_of",
            lambda sa: SimpleNamespace(hf_config=hf_config),
        )
        return serving.choose(server)

    for key in (OPT_ENV, SYNC_ENV):
        monkeypatch.setenv(key, "x")
        monkeypatch.delenv(key)
    return run


def test_sets_defaults_for_ernie55_with_megakernel(resolve):
    from sglang.srt.environ import envs

    chosen = resolve()
    assert len(chosen) == 2
    assert envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get() is True
    assert envs.SGLANG_SPEC_TP_SYNC.get() == "rng"


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(enabled=False),
        dict(arch="DeepseekV4ForCausalLM"),
    ],
)
def test_skips_when_disabled_or_other_model(resolve, kwargs):
    assert resolve(**kwargs) == []
    assert OPT_ENV not in os.environ
    assert SYNC_ENV not in os.environ


def test_preserves_user_overrides(resolve, monkeypatch):
    monkeypatch.setenv(OPT_ENV, "0")
    monkeypatch.setenv(SYNC_ENV, "all")
    assert resolve() == []
    assert os.environ.get(OPT_ENV) == "0"
    assert os.environ.get(SYNC_ENV) == "all"


def test_step_runs_only_after_admission_succeeds(resolve):
    def fail(_server_args):
        raise ValueError("refused")

    with pytest.raises(ValueError, match="refused"):
        serving._step(SimpleNamespace(enable_megakernel=True), fail)
    assert OPT_ENV not in os.environ
    assert SYNC_ENV not in os.environ


def test_register_is_idempotent(monkeypatch):
    from sglang.srt.arg_groups import resolution_hooks

    monkeypatch.setattr(resolution_hooks, "_HOOKS", {})
    monkeypatch.setattr(serving, "_registered", False)
    serving.register()
    serving.register()
    assert resolution_hooks._HOOKS == {serving.STEP: [serving._step]}


def test_shared_flag_leaves_other_platforms_unchanged(resolve, monkeypatch):
    from sglang.srt import platforms

    monkeypatch.setattr(
        platforms, "_current_platform", SimpleNamespace(is_cuda=lambda: False)
    )
    assert resolve() == []
