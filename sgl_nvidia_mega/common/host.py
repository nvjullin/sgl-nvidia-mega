# SPDX-License-Identifier: Apache-2.0
"""SGLang main has the API v5 registry but predates the shared binding in #53207."""

from importlib import import_module

from sgl_nvidia_mega.common.spec import API_VERSION

SHARED_BINDING = API_VERSION == 6
BINDING_MODULE = (
    "sglang.srt.kernel_plugins.megakernel.binding"
    if SHARED_BINDING
    else "sglang.srt.kernel_plugins.nvidia.binding"
)
RESOLUTION_STEP = "resolve_megakernel" if SHARED_BINDING else "handle_nvidia_megakernel"


def host_module(name="binding"):
    """Choose the installed layout without masking a missing dependency."""
    if SHARED_BINDING and name == "views":
        return import_module("sglang.srt.kernel_plugins.megakernel.views")
    return import_module(BINDING_MODULE)


def device_target():
    """The current CUDA device's target, e.g. "sm_103" (None without a GPU)."""
    if SHARED_BINDING:
        from sgl_nvidia_mega.binding import BINDING

        return BINDING.get_device_target(None)
    return host_module().get_device_target()


def megakernel_agree(value, *, what, group=None):
    """Resolve agreement lazily so importing a spec never loads model execution."""
    agree = host_module().megakernel_agree
    if group is None:
        return agree(value, what=what)
    return agree(value, what=what, group=group)
