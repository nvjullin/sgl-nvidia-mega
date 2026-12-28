# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
"""Runtime-optimization defaults for ERNIE 5.5 under ``--enable-megakernel``."""

from __future__ import annotations

import logging

from sgl_nvidia_mega.common.host import RESOLUTION_STEP

logger = logging.getLogger(__name__)

SGLANG_READS = {
    "srt/platforms/__init__.py": ("current_platform",),
    "srt/platforms/device_mixin.py": ("is_cuda",),
    "srt/arg_groups/resolution_hooks.py": (
        "register_resolution_hook",
        '"resolve_megakernel"|"handle_nvidia_megakernel"',
    ),
    "srt/arg_groups/model_override_base.py": ("resolving_view", "model_config_of"),
    "srt/environ.py": (
        "envs",
        "SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION",
        "SGLANG_SPEC_TP_SYNC",
    ),
    "srt/configs/model_config.py": ("hf_config",),
    "srt/arg_groups/fields/*.py": ("enable_megakernel",),
}

ARCHITECTURE = "Ernie5_5_MoeForCausalLM"
STEP = RESOLUTION_STEP
_DEFAULTS = (
    ("SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION", True),
    ("SGLANG_SPEC_TP_SYNC", "rng"),
)
_registered = False


def register() -> None:
    global _registered
    try:
        from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
    except ImportError:
        return
    if not _registered:
        register_resolution_hook(STEP)(_step)
        _registered = True


def _step(server_args, previous) -> None:
    previous(server_args)
    choose(server_args)


def choose(server_args) -> list[str]:
    from sglang.srt.arg_groups.model_override_base import (
        model_config_of,
        resolving_view,
    )
    from sglang.srt.environ import envs
    from sglang.srt.platforms import current_platform

    cfg = resolving_view(server_args)
    if not cfg.enable_megakernel or not current_platform.is_cuda():
        return []

    hf_config = model_config_of(server_args).hf_config
    if ARCHITECTURE not in (hf_config.architectures or ()):
        return []
    chosen = []
    for name, value in _DEFAULTS:
        env = getattr(envs, name)
        if not env.is_set():
            env.set(value)
            chosen.append(f"{name}={value}")
    for what in chosen:
        logger.info("NVIDIA megakernel: ERNIE 5.5 Flash: set %s", what)
    return chosen
