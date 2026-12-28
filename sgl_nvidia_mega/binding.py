# SPDX-License-Identifier: Apache-2.0
"""NVIDIA device policy for SGLang's model-forward binding.

Loaded by the CUDA platform only when megakernels are enabled. The plugin
entry point registers specs without importing the model runner or probing CUDA.
"""

import sglang.srt.kernel_plugins.nvidia.adapters as adapters
import torch
from sglang.srt.kernel_plugins.megakernel.binding import ForwardBinding

SGLANG_OPTIONAL_READS = {
    "srt/kernel_plugins/megakernel/binding.py": ("ForwardBinding",),
    "srt/kernel_plugins/nvidia/adapters.py": (
        "build_widths",
        "binding_class",
        "tensor_entry",
        "BINDING_KINDS",
    ),
}
SGLANG_READS = {
    "srt/utils/device.py": ("get_device_sm",),
}


class NvidiaBinding(ForwardBinding):
    entry_point = "nvidia_megakernel"
    flag_sets_env = frozenset({"SGLANG_ENABLE_EMBED_REPLICATION"})
    log_prefix = "NVIDIA "
    adapters = adapters

    def get_device_target(self, device_id):
        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(device_id)
        return f"sm_{props.major}{props.minor}"

    def target_before_init(self, device_id):
        from sglang.srt.utils.device import get_device_sm

        sm = get_device_sm(device_id)
        return f"sm_{sm}" if sm else None

    def check_spec(self, spec, why):
        spec, reasons = super().check_spec(spec, why)
        if spec is not None and not hasattr(spec.requires, "resident_blocks"):
            return None, [
                f"{spec.name} lacks requires.resident_blocks for the CUDA binding"
            ]
        return spec, reasons

    def device_reasons(self, spec, device_id):
        sms = torch.cuda.get_device_properties(device_id).multi_processor_count
        required = spec.requires.resident_blocks
        if sms < required:
            return [
                f"partitioned GPUs: {sms} SMs, the persistent grids need {required}"
            ]
        return []

    def free_memory(self):
        return torch.cuda.mem_get_info()[0]

    def is_capturing(self):
        return torch.cuda.is_current_stream_capturing()


BINDING = NvidiaBinding()
