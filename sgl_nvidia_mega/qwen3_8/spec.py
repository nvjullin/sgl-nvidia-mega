# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.8 specs: the executor owns the target's and the MTP draft's forward."""

from sglang.kernels.plugin_kernels.megakernel.spec import (
    Numerics,
    NumericsKind,
)

from sgl_nvidia_mega.common.spec import (
    API_VERSION,
    NvidiaMegakernelSpec,
    NvidiaRequirements,
)
from sgl_nvidia_mega.qwen3_8 import runtime

SGLANG_READS = {
    "kernels/plugin_kernels/megakernel/spec.py": (
        "server_args",
        "device_targets",
        "Numerics",
        "NumericsKind",
    ),
}

_REQUIRES = NvidiaRequirements(
    device_targets=frozenset(
        {"sm_100", "sm_100a", "sm_103", "sm_103a", "sm_107", "sm_107a"}
    ),
    tp_sizes=frozenset({1, 4}),
    dtypes=frozenset({"bfloat16"}),
    server_args={
        "speculative_algorithm": frozenset(),
        "enable_hierarchical_cache": frozenset(),
        "disaggregation_decode_enable_offload_kvcache": frozenset(),
        "enable_lmcache": frozenset(),
        "enable_flexkv": frozenset(),
        "disaggregation_mode": frozenset(),
        "enable_memory_saver": frozenset(),
        "enable_weights_cpu_backup": frozenset(),
        "enable_deterministic_inference": frozenset(),
        "rl_on_policy_target": frozenset(),
    },
)
# S0 runs SGLang's own ops; kernel slots declare their tolerances as they land.
# Slot gdn_native_pdl keeps the reference's pre-sgl-project/sglang#46185 ReplaySSM verify
# arithmetic: bit for bit the reference, within 1.5e-5 of SGLang's verify output
# (gdn_front/replayssm_pdl.py).
_NUMERICS = Numerics(kind=NumericsKind.BITWISE)
SPEC = NvidiaMegakernelSpec(
    name="Qwen3.8 forward executor",
    requires=_REQUIRES,
    numerics=_NUMERICS,
    max_rows=runtime.MAX_ROWS,
    build=runtime.build,
    api_version=API_VERSION,
    model_disable_reasons=runtime.model_reasons,
    config_disable_reasons=runtime.config_reasons,
    binding="eagle_hybrid",
    prepare=runtime.prepare,
    prefill_graph=True,
)

DRAFT_SPEC = NvidiaMegakernelSpec(
    name="Qwen3.8 MTP draft executor",
    requires=_REQUIRES,
    numerics=_NUMERICS,
    max_rows=runtime.MAX_ROWS,
    build=runtime.build,
    api_version=API_VERSION,
    model_disable_reasons=runtime.model_reasons,
    prefill_graph=True,
)
