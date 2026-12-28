# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Tuple

import torch
from sglang.kernels.jit.utils import (
    KERNEL_PATH,
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_QUANT_GROUP = 32


@cache_once
def _jit_module(page_size: int, use_pdl: bool) -> Module:
    args = make_cpp_args(page_size, use_pdl)
    return load_jit(
        "mega_ernie55_hca_qkv_prep",
        *args,
        cuda_files=[str(Path(__file__).with_suffix(".cuh"))],
        extra_include_paths=[str(KERNEL_PATH / "csrc")],
        cuda_wrappers=[("run", f"Ernie55HcaQkvPrepKernel<{args}>::run")],
    )


def hca_qkv_prep(
    qkv_a: torch.Tensor,
    q_weight: torch.Tensor,
    q_eps: float,
    kv_weight: torch.Tensor,
    kv_eps: float,
    freqs_real: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    page_size: int,
    q_lora_rank: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    m = qkv_a.shape[0]
    q = torch.empty((m, q_lora_rank), dtype=torch.float8_e4m3fn, device=qkv_a.device)
    sf = torch.empty(
        (m, q_lora_rank // _QUANT_GROUP), dtype=torch.uint8, device=qkv_a.device
    )
    _jit_module(page_size, is_arch_support_pdl()).run(
        qkv_a,
        q_weight,
        q,
        sf,
        float(q_eps),
        kv_weight,
        freqs_real,
        positions,
        out_loc,
        kvcache,
        float(kv_eps),
        q_lora_rank,
    )
    return q, sf


SGLANG_READS = {
    "kernels/jit/utils/__init__.py": (
        "KERNEL_PATH",
        "cache_once",
        "is_arch_support_pdl",
        "load_jit",
        "make_cpp_args",
    ),
    "kernels/jit/utils/compile/loader.py": (
        "load_jit(cuda_files)",
        "load_jit(extra_include_paths)",
        "load_jit(cuda_wrappers)",
    ),
}
