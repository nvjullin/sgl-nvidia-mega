# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""SGLang megakernel contract and runtime views used by Kimi K3/K3.1."""

from sglang.kernels.plugin_kernels.megakernel.spec import (
    BuildContext,
    BuiltMegakernel,
    Numerics,
    NumericsKind,
    Step,
)

from sgl_nvidia_mega.common.host import host_module

HybridPoolView = host_module("views").HybridPoolView
HybridStepView = host_module("views").HybridStepView
PreparationView = host_module("views").PreparationView

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "kernels/plugin_kernels/megakernel/spec.py": (
        "BuildContext",
        "BuiltMegakernel",
        "Numerics",
        "NumericsKind",
        "Step",
    ),
    "srt/kernel_plugins/megakernel/binding.py+srt/kernel_plugins/megakernel/views.py|srt/kernel_plugins/nvidia/binding.py|srt/megakernels/binding.py": (
        "HybridPoolView",
        "HybridStepView",
        "PreparationView",
    ),
}

__all__ = [
    "BuildContext",
    "BuiltMegakernel",
    "HybridPoolView",
    "HybridStepView",
    "Numerics",
    "NumericsKind",
    "PreparationView",
    "Step",
]
