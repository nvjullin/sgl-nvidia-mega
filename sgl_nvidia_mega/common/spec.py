# SPDX-License-Identifier: Apache-2.0
"""NVIDIA extensions to the shared SGLang megakernel contract."""

from typing import Any, Callable, Optional

from sglang.kernels.plugin_kernels.megakernel.spec import (
    MEGAKERNEL_API_VERSION,
    BuiltMegakernel,
    MegakernelSpec,
    Requirements,
)

SGLANG_READS = {
    "kernels/plugin_kernels/megakernel/spec.py": (
        "MEGAKERNEL_API_VERSION",
        "BuiltMegakernel",
        "MegakernelSpec",
        "Requirements",
    ),
}


# Keep v5 during the transition to the provider-owned binding in SGLang v6.
SUPPORTED_API_VERSIONS = (5, 6)


def _supported_api_version(version: int) -> int:
    if version not in SUPPORTED_API_VERSIONS:
        raise RuntimeError(
            f"sgl-nvidia-mega supports megakernel API versions {SUPPORTED_API_VERSIONS}, "
            f"but SGLang provides version {version}"
        )
    return version


API_VERSION = _supported_api_version(MEGAKERNEL_API_VERSION)


class NvidiaRequirements(Requirements, frozen=True):
    """Launch and device requirements for an NVIDIA provider."""

    resident_blocks: int = 0  # SMs the persistent grids need


class NvidiaMegakernelSpec(MegakernelSpec, frozen=True):
    """Target or draft provider served by the NVIDIA binding."""

    requires: NvidiaRequirements
    # Optional tensor entry for multi-token verify, given weights and a deadline.
    tensor_verify_binding_kind: int = 0
    tensor_verify_build: Optional[Callable[[Any, float], BuiltMegakernel]] = None
    # A key of binding.BINDING_KINDS. Empty selects by architecture.
    binding: str = ""
    # The build offers SupportsPrefillBody.
    prefill_graph: bool = False
