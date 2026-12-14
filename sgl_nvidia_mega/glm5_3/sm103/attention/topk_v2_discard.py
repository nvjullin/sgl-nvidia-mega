# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DSA paged top-k v2 that drops each row's dead indexer scores from L2.

``topk_transform_paged_v2_discard`` fills SGLang's ``topk_v2_paged_kernel`` slot: SGLang
calls it with ``topk_transform_paged_v2``'s arguments in place of that kernel, on the DSA
indexer's paged decode / verify top-k (``Indexer.paged_topk``) where SGLang's top-k takes
the v2 PAGED route and nothing reads the scores after the call. ``setup_reasons`` names
why a server's top-k never takes that route.

Build: ``build`` compiles SGLang's own top-k v2 source (``deepseek_v4/topk_v2.cuh``,
through SGLang's JIT loader and cache) under this package's module name, with the flags
SGLang builds its stock paged kernel with in this process plus its discard option
(``topk_v2_jit_flags(discard_scores=True)``: top-k mode ``SGLANG_TOPK_V2_MODE``, PDL, the
cluster occupancy probes; not deterministic, fp32 scores, as the stock paged call). It
refuses to run under CUDA-graph capture; a launch before it raises and never compiles.
One module serves every shape.

Numerics: SGLang's ``topk_transform_paged_v2`` on the same inputs, plus a
``discard.global.L2`` of each row's scores after the row's last read, a cache hint. Like
the stock kernel, it fixes the set of a row's slots, not their order (the order varies
run to run). The scores read back undefined afterwards, so pass only scores that are
dead after the call; a PDL dependent must not write, before its PDL wait, into storage
that reuses their memory. The plan (``DSAMetadata.topk_v2_plan``) comes from SGLang's
stock module, the same source with the same flags.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("load_jit",),
    "kernels/jit/utils/compile/loader.py": (
        "load_jit(cuda_files)",
        "load_jit(cuda_wrappers)",
        "load_jit(extra_cuda_cflags)",
    ),
    "kernels/ops/attention/dsv4/topk.py": (
        "topk_v2_jit_flags",
        "topk_v2_jit_flags(discard_scores)",
    ),
    "srt/environ.py": ("envs", "SGLANG_DSA_FUSE_TOPK"),
    "srt/layers/attention/dsa/dsa_topk_backend.py": ("should_use_topk_v2",),
}
# SGLang's top-k v2 source, relative to its JIT csrc directory (load_jit resolves it)
SOURCE = "deepseek_v4/topk_v2.cuh"
if TYPE_CHECKING:
    from tvm_ffi.module import Module

# The JIT module family of this package's kernels (SGLang's cache directory key)
_FAMILY = "sgl_nvidia_mega_glm5_3"
# The largest top-k the kernel serves (kMaxTopK)
MAX_TOPK = 2048

_module: Optional[Module] = None


def build() -> None:
    """Compile (or load from SGLang's JIT cache) the discard module, once per process."""
    global _module
    if _module is not None:
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("topk_v2_discard: compiling inside CUDA-graph capture")
    from sglang.kernels.jit.utils import load_jit
    from sglang.kernels.ops.attention.dsv4.topk import topk_v2_jit_flags

    # the stock paged call's build (not deterministic, fp32 scores) with the discard
    mode, flags, args = topk_v2_jit_flags(discard_scores=True)
    _module = load_jit(
        _FAMILY,
        "topk_v2_discard",
        *args,
        f"mode{mode}",
        extra_cuda_cflags=flags,
        cuda_files=[SOURCE],
        cuda_wrappers=[
            ("topk_transform_paged", f"TopKKernel<{args}>::transform_paged")
        ],
    )


def is_built() -> bool:
    return _module is not None


def topk_transform_paged_v2_discard(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    metadata: torch.Tensor,
) -> None:
    """SGLang's ``topk_transform_paged_v2`` with a page table and no raw-index output
    (same arguments and outputs), which drops each row's ``scores[row, :seq_lens[row]]``
    from L2 after its last read: ``scores`` read back undefined afterwards."""
    if _module is None:
        raise RuntimeError("topk_v2_discard: launched before build()")
    _module.topk_transform_paged(
        scores, seq_lens, page_tables, out_page_indices, page_size, metadata, None
    )


def setup_reasons(topk_backend) -> list[str]:
    """Why a server's indexer top-k never takes SGLang's top-k v2 paged route, so the
    discard build would never launch (empty if it can take it). ``topk_backend``: the
    model runner's DSATopKBackend."""
    from sglang.srt.environ import envs

    if envs.SGLANG_DSA_FUSE_TOPK.get() and topk_backend.should_use_topk_v2():
        return []
    return [
        "the DSA top-k is not SGLang's fused top-k v2 (the sgl-kernel backend with "
        "SGLANG_OPT_USE_TOPK_V2 and SGLANG_DSA_FUSE_TOPK)"
    ]
