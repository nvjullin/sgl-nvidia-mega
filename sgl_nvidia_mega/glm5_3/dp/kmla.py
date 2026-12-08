# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from Xin Li's GLM-5.3 sparse MLA decode kernel (kmla) and its serving glue.
"""The kmla sparse MLA in place of the TRT-LLM sparse MLA of a DSA attention step.

kmla (``sm103/attention/kmla_sparse_mla_decode.py``) reads what the TRT-LLM sparse MLA
decode call reads: the FP8 query with unpadded heads, the raw FP8 MLA cache rows and
the top-k page-table rows; only the attention kernel changes. It serves the decode,
target-verify and draft-extend steps (``MODES``; prefill keeps TRT-LLM) at 16, 32 or
64 query heads per rank and top-k 2048, on SM100-family GPUs; it ships at up to 16
heads per rank and runs above that only when SGLANG_NVIDIA_MEGAKERNEL_SLOTS lists it.

Where it runs is decided at build, so a step never declines:

- ``setup_reasons`` (at build: the GPU, the heads per rank, the top-k width, the
  latent / RoPE widths, the DCP size, the step modes, the layers' KV scales, whether
  the slot is listed above 16 heads, and SGLang's TRT-LLM skip-softmax decode) names
  every reason the setup cannot run kmla. ``view_reasons`` checks the DSA backend
  (SGLang's ``DsaView``: decode backend, raw FP8 cache rows, DCP, latent / RoPE),
  which exists only after the build; ``KmlaSparseMLA.check_view`` raises on a
  backend that disagrees with the build (the server arguments the DP-attention spec
  pins make it agree);
- ``build`` takes the row counts to serve and picks a KV split count per row count:
  the finest of ``SPLITS`` whose clusters (one per row) fit one wave on the GPU.
  Rows past the 4-split wave are not served (``KmlaSparseMLA.serves``): those widths
  keep the TRT-LLM call. It compiles each split variant the row counts select and
  allocates one FP32 workspace per split count, sized for the largest row count that
  selects it (every launch rewrites the slots it reads, so layers share it).
- ``KmlaSparseMLA.forward`` launches; it raises for a row count the build did not
  serve or for operands the kernel cannot read, and never compiles.

Numerics: changes the arithmetic of the TRT-LLM sparse MLA on purpose (another
softmax and a split reduction; see the kernel module). Deterministic.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Optional

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    # DsaView (view_reasons)
    "srt/kernel_plugins/nvidia/binding.py|srt/megakernels/binding.py": (
        "decode_impl",
        "kv_cache_dtype",
        "kv_cache_dim",
        "kv_lora_rank",
        "qk_rope_head_dim",
        "dcp_size",
    ),
    "kernels/jit/utils/occupancy.py": (
        "get_max_active_clusters",
        "get_max_active_clusters(cluster_size)",
        "get_max_active_clusters(occupancy)",
    ),
    "srt/environ.py": ("envs", "SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR"),
}

#: The step modes kmla serves: decode (a draft decode is a decode), target verify and
#: draft extend. Prefill keeps TRT-LLM.
MODES = frozenset({"decode", "draft_decode", "target_verify", "draft_extend"})
#: Query heads per rank the kernel supports.
HEADS = (16, 32, 64)
#: The slot (runtime.DP_SLOTS) these reasons decide, for the target and the draft.
SLOT = "dp.attn_tp_kmla"
#: Query heads per rank up to which the slot ships; above, it runs only when
#: SGLANG_NVIDIA_MEGAKERNEL_SLOTS lists it. At 32 heads its 8-split rows ran slower than
#: TRT-LLM's in the verify step and its 4-split rows level with them.
SHIPPED_MAX_HEADS = 16
#: The top-k width (keys per query row) the kernel reads.
TOP_K = 2048
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
#: Bytes of one raw FP8 MLA cache row (latent + RoPE).
KV_ROW = KV_LORA_RANK + QK_ROPE_HEAD_DIM
#: KV split counts served, finest first. Each split quantizes P against its own max, so
#: the error falls with the split count (measured at 16 heads, relative to trtllm-gen's
#: error: 8 splits ~1x, 4 ~1.1-1.3x, 2 and 1 ~1.25-1.3x); rows past the 4-split wave
#: keep TRT-LLM.
SPLITS = (8, 4)

_LOG2E = math.log2(math.e)


def setup_reasons(
    *,
    capability: tuple,
    heads: int,
    top_k: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    dcp_size: int,
    modes: Iterable[str],
    k_scales: Optional[Mapping[int, Optional[float]]] = None,
) -> list[str]:
    """Every reason kmla cannot serve the sparse MLA of this setup (empty: it can),
    from what the build knows.

    capability: the GPU's (major, minor); heads: query heads per rank; top_k: the
    indexer's top-k width; kv_lora_rank, qk_rope_head_dim: the model's latent and RoPE
    widths; dcp_size: the attention DCP size; modes: the step modes (``Step.mode``)
    the sparse MLA serves; k_scales: each served layer's KV scale
    (``RadixAttention.k_scale_float``; None reads as 1.0). Also refused: more than
    ``SHIPPED_MAX_HEADS`` heads unless the slot is listed (``heads_reason``), and
    SGLang's TRT-LLM skip-softmax decode
    (``SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR`` set), which kmla does not
    implement. The DSA backend's own facts are checked once it exists
    (``view_reasons``)."""
    from sglang.srt.environ import envs

    reasons = []
    if capability[0] != 10:
        reasons.append(
            f"needs an SM100-family GPU, not sm_{capability[0]}{capability[1]}"
        )
    if heads not in HEADS:
        reasons.append(f"{heads} query heads per rank (supported: {HEADS})")
    else:
        from sgl_nvidia_mega.glm5_3 import runtime

        why = heads_reason(heads, runtime.listed(SLOT))
        if why is not None:
            reasons.append(why)
    if top_k != TOP_K:
        reasons.append(f"top-k {top_k} (needs {TOP_K})")
    if (kv_lora_rank, qk_rope_head_dim) != (KV_LORA_RANK, QK_ROPE_HEAD_DIM):
        reasons.append(
            f"latent / RoPE {kv_lora_rank} / {qk_rope_head_dim} (needs "
            f"{KV_LORA_RANK} / {QK_ROPE_HEAD_DIM})"
        )
    if dcp_size > 1:
        reasons.append(f"decode context parallelism (DCP {dcp_size})")
    other = sorted(set(modes) - MODES)
    if other:
        reasons.append(f"step modes {other} (served: {sorted(MODES)})")
    scaled = sorted(
        i for i, s in (k_scales or {}).items() if s is not None and s != 1.0
    )
    if scaled:
        reasons.append(f"layers {scaled} scale their KV (kmla reads unscaled rows)")
    if envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get() is not None:
        reasons.append("TRTLLM-Gen skip-softmax decode is on")
    return reasons


def heads_reason(heads: int, listed: bool) -> Optional[str]:
    """Why kmla does not run at ``heads`` query heads per rank, or None: it ships up to
    ``SHIPPED_MAX_HEADS``; above, it runs only when ``listed`` (the slot is named in
    SGLANG_NVIDIA_MEGAKERNEL_SLOTS)."""
    if heads <= SHIPPED_MAX_HEADS or listed:
        return None
    return (
        f"{heads} query heads per rank (it ships at <= {SHIPPED_MAX_HEADS}; list {SLOT} "
        "in SGLANG_NVIDIA_MEGAKERNEL_SLOTS to run it)"
    )


def view_reasons(dsa) -> list[str]:
    """Every reason the running DSA backend's sparse MLA cannot run kmla (empty: it
    can). ``dsa``: SGLang's ``DsaView`` of the backend, or None (not DSA)."""
    if dsa is None:
        return ["the attention backend is not DSA"]
    reasons = []
    if dsa.decode_impl != "trtllm":
        reasons.append(f"decode backend {dsa.decode_impl} (needs trtllm)")
    if dsa.kv_cache_dtype != torch.float8_e4m3fn or dsa.kv_cache_dim != KV_ROW:
        reasons.append(
            f"needs the raw FP8 MLA cache (fp8_e4m3, {KV_ROW}-byte rows), not "
            f"{dsa.kv_cache_dtype} rows of {dsa.kv_cache_dim}"
        )
    if dsa.dcp_size > 1:
        reasons.append(f"decode context parallelism (DCP {dsa.dcp_size})")
    if (dsa.kv_lora_rank, dsa.qk_rope_head_dim) != (KV_LORA_RANK, QK_ROPE_HEAD_DIM):
        reasons.append(
            f"latent / RoPE {dsa.kv_lora_rank} / {dsa.qk_rope_head_dim} (needs "
            f"{KV_LORA_RANK} / {QK_ROPE_HEAD_DIM})"
        )
    return reasons


def max_clusters(device: torch.device) -> dict[int, int]:
    """Clusters per wave on ``device`` for each served split count (one CTA per SM). A
    cluster's CTAs share one GPC, so this falls short of SMs / splits."""
    from sglang.kernels.jit.utils.occupancy import get_max_active_clusters

    with torch.cuda.device(device):
        return {s: get_max_active_clusters(cluster_size=s, occupancy=1) for s in SPLITS}


def splits_for(rows: int, clusters: Mapping[int, int]) -> Optional[int]:
    """The finest served split count whose ``rows`` clusters (one per row) fit one wave
    (``clusters``: ``max_clusters``); None: not served."""
    for s in SPLITS:
        if 0 < rows <= clusters[s]:
            return s
    return None


class KmlaSparseMLA:
    """The kmla variants ``build`` compiled for one device and head count, the row
    counts they serve and their workspaces."""

    def __init__(
        self,
        kernel,
        device: torch.device,
        heads: int,
        splits: Mapping[int, int],
        unserved: tuple,
        workspaces: Mapping[int, torch.Tensor],
        clusters: Mapping[int, int],
    ) -> None:
        # the kernel module (sm103/attention/kmla_sparse_mla_decode.py)
        self._kernel = kernel
        self.device = device
        self.heads = heads
        # served row count -> its KV split count
        self._splits = dict(splits)
        self.unserved = tuple(unserved)
        # split count -> the FP32 workspace of its launches
        self._workspaces = dict(workspaces)
        self.clusters = dict(clusters)

    @property
    def rows(self) -> tuple:
        """The served row counts."""
        return tuple(sorted(self._splits))

    def serves(self, rows: int) -> bool:
        """Whether ``forward`` serves ``rows`` query rows."""
        return rows in self._splits

    def splits(self, rows: int) -> int:
        """The KV split count of a served row count."""
        return self._splits[rows]

    def summary(self) -> str:
        by_splits: dict = {}
        for r, s in sorted(self._splits.items()):
            by_splits.setdefault(s, []).append(r)
        parts = [
            f"rows {rows} on {s} KV splits"
            for s, rows in sorted(by_splits.items(), reverse=True)
        ]
        if self.unserved:
            parts.append(
                f"rows {list(self.unserved)} on TRT-LLM (past the {SPLITS[-1]}-split "
                f"wave of {self.clusters[SPLITS[-1]]} clusters)"
            )
        return f"kmla sparse MLA ({self.heads} heads): " + "; ".join(parts)

    def check_view(self, dsa) -> None:
        """Raise when the running DSA backend cannot run kmla (``view_reasons``): the
        setup admitted at build disagrees with the backend."""
        reasons = view_reasons(dsa)
        if reasons:
            raise RuntimeError("kmla sparse MLA: " + "; ".join(reasons))

    def forward(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        page_table: torch.Tensor,
        seq_lens: Optional[torch.Tensor],
        sm_scale: float,
    ) -> torch.Tensor:
        """The sparse MLA output ``[rows, heads, 512]`` BF16, in place of the TRT-LLM
        sparse MLA decode call with these operands.

        q: [rows, heads, 576] E4M3 (unpadded heads); kv_cache: the layer's KV cache in
        any view of 576-byte rows (as handed to the TRT-LLM call); page_table: [rows,
        2048] int32 cache slots (-1 = no key); seq_lens: the TRT-LLM call's sequence
        lengths, unread (the -1 entries of the top-k rows mark every key past them);
        sm_scale: the softmax scale (the TRT-LLM call's bmm1 scale). A row without a
        key comes out as zeros. Raises for a row count ``build`` did not serve."""
        del seq_lens
        rows = q.shape[0]
        splits = self._splits.get(rows)
        if splits is None:
            raise RuntimeError(
                f"kmla sparse MLA: {rows} rows were not built (served: {self.rows})"
            )
        if q.dim() != 3 or q.shape[1] != self.heads:
            raise ValueError(
                f"kmla sparse MLA: q {tuple(q.shape)}, built for {self.heads} heads"
            )
        if not q.is_contiguous():
            q = q.contiguous()
        out = q.new_empty((rows, self.heads, KV_LORA_RANK), dtype=torch.bfloat16)
        self._kernel.sparse_mla_decode(
            q,
            kv_cache.view(-1, KV_ROW),
            page_table,
            out,
            self._workspaces[splits],
            sm_scale_log2=sm_scale * _LOG2E,
            out_scale=1.0,
            splits=splits,
        )
        return out


def build(*, device: torch.device, heads: int, rows: Iterable[int]) -> KmlaSparseMLA:
    """kmla for ``heads`` query heads per rank at the row counts ``rows`` (the sparse
    MLA's query rows of every step to serve): picks each row count's split count
    (``splits_for``), compiles each selected split variant and allocates its workspace,
    sized for the largest row count that selects it. Runs in the megakernel build,
    before the KV cache is sized; raises under CUDA graph capture."""
    from sgl_nvidia_mega.glm5_3.sm103.attention import kmla_sparse_mla_decode as kernel

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("kmla sparse MLA: build under CUDA graph capture")
    if heads not in HEADS:
        raise ValueError(f"kmla sparse MLA: {heads} heads (supported: {HEADS})")
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    clusters = max_clusters(device)
    splits, unserved = {}, []
    for r in sorted({int(r) for r in rows if int(r) > 0}):
        s = splits_for(r, clusters)
        if s is None:
            unserved.append(r)
        else:
            splits[r] = s
    largest: dict = {}
    for r, s in splits.items():
        largest[s] = max(largest.get(s, 0), r)
    workspaces = {
        s: torch.zeros(
            kernel.workspace_numel(r, heads, s), dtype=torch.float32, device=device
        )
        for s, r in sorted(largest.items())
    }
    for s in sorted(workspaces, reverse=True):
        kernel.compile_decode(device.index, heads, s)
    return KmlaSparseMLA(
        kernel, device, heads, splits, tuple(unserved), workspaces, clusters
    )
