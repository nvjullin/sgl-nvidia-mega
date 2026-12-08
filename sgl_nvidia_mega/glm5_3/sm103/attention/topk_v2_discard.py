# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Portions Copyright 2023-2024 SGLang Team (Apache-2.0)
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/kernels/ops/attention/dsv4/topk.py (_jit_topk_v2_module, topk_transform_paged_v2),
# python/sglang/srt/layers/attention/dsa/dsa_topk_backend.py (DSATopKBackend.topk_transform, _topk_transform_v2_paged).
"""The DSA paged top-k v2 that drops each row's dead indexer scores from L2.

``topk_transform(metadata, logits, topk)`` stands in for
``metadata.topk_transform(logits, topk)`` (SGLang's ``DSAIndexerMetadata``) in a DSA
indexer's paged decode / verify top-k whose ``logits`` nothing reads after the call (the
indexer's ``_get_topk_paged``). Where SGLang routes that call to the top-k v2 paged
kernel (``DSATopKBackend.topk_transform``: the sgl-kernel backend with top-k v2 and the
fused transform, a PAGED transform, one page-table row per score row, top-k at most
2048), it launches this package's copy of that kernel (``topk_v2_discard.cuh``), built
with ``SGL_TOPK_V2_DISCARD_SCORES``; every other route is SGLang's own call, unchanged
(``takes_discard`` decides from flags, the metadata's backend and shapes alone, alike on
every rank). ``setup_reasons`` names why a server's top-k never takes that route.

Build: ``build`` compiles the one module (SGLang's JIT loader and cache) with the flags
SGLang's ``_jit_topk_v2_module`` builds the stock kernel with in this process (top-k
mode ``SGLANG_TOPK_V2_MODE``, PDL, the cluster occupancy probes), so the two modules
differ only by the discard. It refuses to run under CUDA-graph capture; a launch before
it raises and never compiles. One module serves every shape.

Numerics: SGLang's ``topk_transform_paged_v2`` on the same inputs: the kernel source is
SGLang's plus a ``discard.global.L2`` of each row's scores after the row's last read, a
cache hint. Like the stock kernel, it fixes the set of a row's slots, not their order
(the order varies run to run), and its cluster paths fill the row's last partial 16-B
vector past ``seq_len`` with NaN in place. It drops only whole 128-B lines inside a
row's ``[0, seq_len)``, which hold that row's scores alone; they read back undefined
afterwards, so pass only scores that are dead after the call. The drop runs after the
kernel lets its PDL dependents start: a dependent must not write, before its PDL wait,
into storage that reuses these scores' memory. The plan (``DSAMetadata.topk_v2_plan``)
comes from SGLang's stock module, the same source with the same flags.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("load_jit", "make_cpp_args"),
    "kernels/jit/utils/compile/loader.py": (
        "load_jit(cuda_files)",
        "load_jit(cuda_wrappers)",
        "load_jit(extra_cuda_cflags)",
    ),
    "kernels/jit/utils/occupancy.py": (
        "NoSchedulableClustersError",
        "get_max_active_clusters",
        "get_max_active_clusters(cluster_size)",
        "get_max_active_clusters(occupancy)",
    ),
    "kernels/arch/*.py": ("current_arch", "cuda", "supports_cluster", "supports_pdl"),
    "srt/environ.py": ("envs", "SGLANG_TOPK_V2_MODE", "SGLANG_DSA_FUSE_TOPK"),
    "srt/layers/attention/dsa/dsa_topk_backend.py": (
        "TopkTransformMethod",
        "PAGED",
        "should_use_topk_v2",
    ),
    # DSAIndexerMetadata
    "srt/layers/attention/dsa/dsa_indexer_metadata.py": (
        "attn_metadata",
        "topk_backend",
        "topk_transform_method",
        "force_unfused_topk",
        "get_seqlens_expanded",
        "topk_transform",
    ),
    # DSAMetadata
    "srt/layers/attention/dsa_backend.py": (
        "real_page_table",
        "topk_v2_plan",
        "page_size",
    ),
}
# SGLang's C++ headers topk_v2_discard.cuh includes, and names it uses from them; the
# files are under python/sglang/kernels/jit/include
SGLANG_HEADERS = {
    "sgl_kernel/tensor.h": ("TensorMatcher", "SymbolicSize", "SymbolicDevice"),
    "sgl_kernel/utils.h": ("RuntimeCheck", "Panic"),
    "sgl_kernel/runtime.cuh": ("init_per_device",),
    "sgl_kernel/utils.cuh": (
        "LaunchKernel",
        "PDLTriggerSecondary",
        "PDLWaitPrimary",
        "SGL_DEVICE",
        "SGL_ARCH_BLACKWELL_OR_GREATER",
    ),
    "sgl_kernel/deepseek_v4/topk_impl.cuh": (
        "SGL_TOPK_MODE_NAMESPACE",
        "SGL_TOPK_CONCAT",
        "SUPPORT_CLUSTER",
        "TopKProblem",
        "TopKRegister",
        "TopKStreaming",
        "TopKConfig",
        "TopKCluster",
        "score_t",
        "kDeterministic",
    ),
}
# The SGLang function bodies this module copies, by the digest of their code
# (test/unit/test_contract.py pins them). topk_v2_discard.cuh is SGLang's
# kernels/jit/csrc/deepseek_v4/topk_v2.cuh plus the discard (test_glm5_3_topk_discard.py
# pins the difference).
SGLANG_MIRRORS = {
    "kernels/ops/attention/dsv4/topk.py:_jit_topk_v2_module": "bcc1bbcfe91e266d",
    "kernels/ops/attention/dsv4/topk.py:topk_transform_paged_v2": "4e16d804f82289dc",
    "srt/layers/attention/dsa/dsa_topk_backend.py:DSATopKBackend.topk_transform": "ed15ac98a6dfd408",
    "srt/layers/attention/dsa/dsa_topk_backend.py:_topk_transform_v2_paged": "dae1f53e8d628d5a",
    # the lengths it passes: the expanded sequence lengths without ke_offset
    "srt/layers/attention/dsa/dsa_indexer_metadata.py:DSAIndexerMetadata.topk_transform": "fab7ab79caddcef2",
}

if TYPE_CHECKING:
    from tvm_ffi.module import Module

CUH = Path(__file__).with_suffix(".cuh")
# The JIT module family of this package's kernels (SGLang's cache directory key)
_FAMILY = "sgl_nvidia_mega_glm5_3"
# The largest top-k the kernel serves (kMaxTopK)
MAX_TOPK = 2048

_module: Optional[Module] = None


def _build_flags() -> tuple[int, list[str], list]:
    """(top-k mode, nvcc flags, template args) of SGLang's ``_jit_topk_v2_module()``
    (not deterministic, fp32 scores), with the discard define."""
    from sglang.kernels.arch import current_arch
    from sglang.kernels.jit.utils import make_cpp_args
    from sglang.kernels.jit.utils.occupancy import (
        NoSchedulableClustersError,
        get_max_active_clusters,
    )
    from sglang.srt.environ import envs

    mode = envs.SGLANG_TOPK_V2_MODE.get()
    assert mode in (0, 1, 2), f"SGLANG_TOPK_V2_MODE must be 0, 1 or 2, got {mode}"
    flags = [f"-DSGL_TOPK_MODE={mode}", "-DSGL_TOPK_V2_DISCARD_SCORES=1"]
    arch = current_arch()
    # on CUDA, ptxas schedules kernels in parallel to speed up compilation
    if arch.cuda is not None:
        flags.append("-Xptxas=--split-compile=0")
    # Each cluster path is enabled only when its occupancy probe reports capacity.
    if arch.cuda is not None and arch.cuda.supports_cluster:
        for cluster_size, occupancy in ((8, 2), (16, 1)):
            try:
                max_active_clusters = get_max_active_clusters(
                    cluster_size=cluster_size,
                    occupancy=occupancy,
                )
            except NoSchedulableClustersError:
                max_active_clusters = 0
            flags.append(
                f"-DSGL_TOPK_V2_MAX_C{cluster_size}_OCC{occupancy}={max_active_clusters}"
            )
    args = make_cpp_args(arch.cuda is not None and arch.supports_pdl)
    return mode, flags, args


def build() -> None:
    """Compile (or load from SGLang's JIT cache) the discard module, once per process."""
    global _module
    if _module is not None:
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("topk_v2_discard: compiling inside CUDA-graph capture")
    from sglang.kernels.jit.utils import load_jit

    mode, flags, args = _build_flags()
    _module = load_jit(
        _FAMILY,
        "topk_v2_discard",
        *args,
        f"mode{mode}",
        extra_cuda_cflags=flags,
        cuda_files=[str(CUH)],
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


def takes_discard(metadata, logits: torch.Tensor, topk: int) -> bool:
    """Whether ``metadata.topk_transform(logits, topk)`` runs SGLang's top-k v2 paged
    kernel (``DSATopKBackend.topk_transform``'s first v2 branch, for a call without
    ``ks``, ``cu_seqlens_q``, ``ke_offset`` or ``batch_idx_list``)."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    lengths = metadata.get_seqlens_expanded()
    return bool(
        envs.SGLANG_DSA_FUSE_TOPK.get()
        and not metadata.force_unfused_topk
        and metadata.topk_backend.should_use_topk_v2()
        and metadata.topk_transform_method == TopkTransformMethod.PAGED
        and 0 < topk <= MAX_TOPK
        and lengths.shape[0]
        == logits.shape[0]
        == metadata.attn_metadata.real_page_table.shape[0]
    )


def topk_transform(metadata, logits: torch.Tensor, topk: int) -> torch.Tensor:
    """``metadata.topk_transform(logits, topk)`` (``metadata``: a DSAIndexerMetadata),
    with the v2 paged route on the discard build: ``logits`` must be dead after the
    call. The same ``(rows, topk)`` int32 physical KV slots, -1 padded."""
    if not takes_discard(metadata, logits, topk):
        return metadata.topk_transform(logits, topk)
    # _topk_transform_v2_paged
    attn_metadata = metadata.attn_metadata
    lengths = metadata.get_seqlens_expanded()
    num_rows = logits.shape[0]
    assert (
        logits.dtype == torch.float32
        and logits.stride(1) == 1
        and logits.stride(0) % 4 == 0
    ), (
        "v2 top-k expects fp32 scores with unit row stride and 16B-aligned "
        f"score_stride, got {logits.dtype=} {logits.stride()=}"
    )
    plan = attn_metadata.topk_v2_plan
    assert plan is not None and plan.shape[0] == num_rows + 1, (
        "topk_v2_plan must be preprocessed per forward (see DSAMetadata.topk_v2_plan)"
    )
    out = logits.new_empty((num_rows, topk), dtype=torch.int32)
    topk_transform_paged_v2_discard(
        logits,
        lengths,
        attn_metadata.real_page_table,
        out,
        attn_metadata.page_size,
        plan,
    )
    return out
