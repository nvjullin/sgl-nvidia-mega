# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The plugin entry point on CPU: it registers each spec with SGLang's megakernels
registry and no hook on SGLang's code, except the parity test's own."""

import pytest
from sglang.kernels.plugin_kernels.megakernel import spec as registry

from sgl_nvidia_mega import plugin
from sgl_nvidia_mega.common.spec import (
    NvidiaMegakernelSpec,
    NvidiaRequirements,
    _supported_api_version,
)


@pytest.mark.parametrize("version", [5, 6])
def test_supported_api_versions(version):
    assert _supported_api_version(version) == version


@pytest.mark.parametrize("version", [4, 7])
def test_unsupported_api_versions(version):
    with pytest.raises(RuntimeError, match=f"SGLang provides version {version}"):
        _supported_api_version(version)


@pytest.fixture
def hooks(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookRegistry

    monkeypatch.setattr(registry, "_REGISTRY", {})
    seen = []
    monkeypatch.setattr(
        HookRegistry, "register", lambda target, hook, kind: seen.append(target)
    )
    return seen


def test_register_registers_every_spec_and_no_hook(hooks, monkeypatch):
    monkeypatch.delenv(plugin.PARITY_SORT_ENV, raising=False)
    plugin.register()
    assert registry.registered_architectures() == sorted(dict(plugin.SPECS))
    assert hooks == []
    # Every registered path resolves to the spec SGLang checks.
    for architecture, _ in plugin.SPECS:
        spec, why = registry.find_spec(architectures=[architecture], isa="sm_103")
        assert isinstance(spec, registry.MegakernelSpec), (architecture, why)
        assert isinstance(spec.requires, registry.Requirements), architecture
        assert isinstance(spec, NvidiaMegakernelSpec), (architecture, why)
        assert isinstance(spec.requires, NvidiaRequirements), architecture
        assert spec.api_version == registry.MEGAKERNEL_API_VERSION, architecture


@pytest.mark.parametrize(
    "switch,disabled,tp", [("0", "", 4), ("1", "", 8), ("1", "verify_mk", 4)]
)
def test_muse_spark_verify_selection(hooks, monkeypatch, switch, disabled, tp):
    from sgl_nvidia_mega.muse_spark import ARCHITECTURE

    monkeypatch.setenv("MUSE_VR_VERIFY_MK", switch)
    monkeypatch.setenv("MUSE_VR_PLUGIN_DISABLE", disabled)
    monkeypatch.delenv(plugin.PARITY_SORT_ENV, raising=False)
    plugin.register()
    spec, path, why = registry.find_spec_with_path(
        architectures=[ARCHITECTURE], isa="sm_103"
    )
    assert spec is not None, why
    assert spec.requires.tp_sizes == {tp}
    assert path.endswith(":VERIFY_SPEC" if tp == 8 else ":SPEC")
    assert hooks == []
    if tp == 8:
        assert spec.max_rows == 8
        assert spec.requires.server_args["ep_size"] == {8}
        assert spec.requires.server_args["speculative_num_draft_tokens"] == {8}
        assert spec.requires.device_targets == {"sm_103"}
        assert registry.find_spec(architectures=[ARCHITECTURE], isa="sm_107")[0] is None
    else:
        assert "nnodes" not in spec.requires.server_args


def test_muse_spark_tp8_admits_two_nodes(hooks, monkeypatch):
    from types import SimpleNamespace

    from provider_admission import admission
    from sglang.srt.model_executor.cuda_graph_config import default_cuda_graph_config
    from sglang.srt.server_args import ServerArgs

    from sgl_nvidia_mega.common.host import host_module
    from sgl_nvidia_mega.muse_spark import ARCHITECTURE, HF_CONFIG

    monkeypatch.setenv("MUSE_VR_VERIFY_MK", "1")
    monkeypatch.delenv("MUSE_VR_PLUGIN_DISABLE", raising=False)
    plugin.register()
    host = host_module()
    hf_config = SimpleNamespace(architectures=[ARCHITECTURE], **HF_CONFIG)
    model = SimpleNamespace(hf_config=hf_config, dtype="bfloat16")
    monkeypatch.setattr(host, "model_config_of", lambda args: model)
    args = ServerArgs(
        model_path="dummy",
        enable_megakernel=True,
        nnodes=2,
        tp_size=8,
        ep_size=8,
        dist_init_addr="127.0.0.1:5000",
        speculative_algorithm="DFLASH",
        speculative_num_draft_tokens=8,
        attention_backend="trtllm_mha",
        kv_cache_dtype="fp8_e4m3",
        page_size=128,
        cuda_graph_config=default_cuda_graph_config(),
    )
    with admission(host, "sm_103") as resolve:
        resolve(args)


def test_the_parity_sort_hook_registers_only_for_its_test(hooks, monkeypatch):
    monkeypatch.setenv(plugin.PARITY_SORT_ENV, "1")
    plugin.register()
    assert hooks == [target for target, _, _ in plugin.TEST_HOOKS]


def test_the_entry_point_is_the_one_sglang_checks():
    import tomllib
    from pathlib import Path

    project = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())
    entry_points = project["project"]["entry-points"]["sglang.srt.plugins"]
    # The static contract test checks the entry point against SGLang's settings.
    assert entry_points == {"nvidia_megakernel": "sgl_nvidia_mega.plugin:register"}


def test_platform_loads_device_policy_after_opt_in(hooks, monkeypatch):
    from types import SimpleNamespace

    import torch
    from sglang.srt.platforms.cuda import CudaSRTPlatform

    if registry.MEGAKERNEL_API_VERSION == 5:
        pytest.skip("the shared provider binding requires sglang#53207")
    from sglang.srt import platforms
    from sglang.srt.kernel_plugins.megakernel.lifecycle import ProviderBinding
    from sglang.srt.kernel_plugins.nvidia import settings

    from sgl_nvidia_mega.muse_spark import ARCHITECTURE
    from sgl_nvidia_mega.muse_spark.spec import VERIFY_SPEC

    platform = CudaSRTPlatform()
    monkeypatch.setattr(platforms, "_current_platform", platform)
    monkeypatch.setattr(settings, "plugin_reasons", lambda: [])
    monkeypatch.setenv("MUSE_VR_VERIFY_MK", "1")
    plugin.register()
    devices = []

    def properties(device):
        devices.append(device)
        return SimpleNamespace(major=10, minor=3, multi_processor_count=148)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    args = SimpleNamespace(
        enable_megakernel=True,
        enable_amd_monokernel=False,
        _model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[ARCHITECTURE])
        ),
    )
    provider = platform.get_megakernel_binding(args)
    assert isinstance(provider, ProviderBinding)
    assert devices == []
    assert provider.get_device_target(3) == "sm_103"
    assert "148 SMs" in provider.device_reasons(VERIFY_SPEC, 3)[0]
    assert devices == [3, 3]
    assert provider.check_spec(VERIFY_SPEC, "") == (VERIFY_SPEC, [])
    missing = SimpleNamespace(
        name="broken",
        binding="",
        prefill_graph=False,
        tensor_verify_build=None,
        tensor_verify_binding_kind=0,
        requires=SimpleNamespace(),
    )
    assert "requires.resident_blocks" in provider.check_spec(missing, "")[1][0]
