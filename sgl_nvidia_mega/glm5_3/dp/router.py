# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Portions Copyright 2023-2024 SGLang Team (Apache-2.0)
# Adapted from SGLang (Apache-2.0, SGLang Team): python/sglang/srt/layers/moe/topk.py
# (TopK.forward_cuda, select_experts, biased_grouped_topk_gpu, _post_process_topk_ids,
# BypassedTopKOutput.to_standard).
"""The MoE top-k of a DP-attention step with the padded rows masked in the router's
own launch (slot ``dp.router_mask_padded_rows``).

``route(topk, hidden_states, router_logits)`` returns what the layer's
``topk(hidden_states, router_logits)`` call does (``TopK.forward_cuda``) for a layer
``refusal`` admits: the ungrouped biased sigmoid route (one expert group, no fused
shared experts, at most 512 experts, no expert-location remap table), where SGLang's
``biased_grouped_topk_gpu`` runs ``moe_fused_gate`` without the CUDA-graph padding
count and ``_post_process_topk_ids`` then masks the padded rows' expert ids in a
separate kernel (``mask_topk_ids``). Here the count goes into ``moe_fused_gate``,
which writes id -1 and weight 0 on rows at or past it in the same launch, and the
separate mask is not launched.

Numerics: every real row's ids and weights, and every padded row's id (-1), are bit
for bit SGLang's: ``moe_fused_gate`` picks the same kernel with or without the count
(``moe_route_warp`` for GLM-5.3's fp32 logits and aligned bias, else its Triton
kernel; the radix fast path a count rules out serves 896 experts only), and the count
only ends the padded rows early. The padded rows' weights change on purpose: 0 instead
of the weights the router computed from padding logits (nothing uses the weight of an
id -1). The routed-experts capture, which runs between the router and SGLang's mask,
sees the padded rows' ids as -1.

A top-k in the BYPASSED format (the NextN draft's MoE on the TRT-LLM runner) is
materialized here as ``BypassedTopKOutput.to_standard`` would: the FlashInfer
all-to-all dispatcher, the only reader of the top-k before the expert body, calls it
first thing, so the dispatch and the expert body read the same values.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/layers/moe/topk.py": (
        "TopK",
        "TopKOutputFormat",
        "STANDARD",
        "BYPASSED",
        "StandardTopKOutput",
        "capture_routed_experts_if_allowed",
        "routing_simulation_enabled",
        "_mask_topk_ids_padded_region",
        "fused_topk_deepseek",
        "_is_cuda",
        "_use_aiter",
        "_is_sail",
        # TopK
        "topk_config",
        "layer_id",
        "is_draft",
        "_resolve_routing_inputs",
        "_apply_waterfill",
        "forward_cuda",
        "forward_cuda(num_token_non_padded)",
        "forward_cuda(expert_location_dispatch_info)",
        # TopKConfig
        "output_format",
        "torch_native",
        "top_k",
        "use_grouped_topk",
        "num_expert_group",
        "topk_group",
        "renormalize",
        "correction_bias",
        "routed_scaling_factor",
        "apply_routed_scaling_factor_on_output",
        "num_shared_topk_slots",
    ),
    "kernels/ops/moe/moe_fused_gate.py": (
        "moe_fused_gate",
        "moe_fused_gate(scoring_func)",
        "moe_fused_gate(renormalize)",
        "moe_fused_gate(routed_scaling_factor)",
        "moe_fused_gate(apply_routed_scaling_factor_on_output)",
        "moe_fused_gate(num_token_non_padded)",
    ),
    "kernels/ops/moe/moe_route_warp.py": ("covered", "bias_layout_ok"),
    "kernels/fused_op.py": ("get_fused_op_backend", "_forward_method"),
    "srt/eplb/expert_distribution.py": (
        "get_global_expert_distribution_recorder",
        "get_current_pass_count_buffer",
        "on_select_experts",
        "on_select_experts(topk_ids)",
    ),
    "srt/eplb/expert_location_dispatch.py": (
        "ExpertLocationDispatchInfo",
        "init_new",
        "ep_dispatch_algorithm",
        "topk_ids_logical_to_physical_and_record",
    ),
    "srt/distributed/device_communicators/pynccl_allocator.py": (
        "use_symmetric_memory",
    ),
    "srt/layers/dp_attention.py": ("is_allocation_symmetric",),
    "srt/runtime_context.py": ("get_parallel", '"tp_group"', "tp_rank"),
    "srt/model_executor/runner_backend_utils/tc_piecewise_cuda_graph/__init__.py": (
        "is_in_tc_piecewise_cuda_graph",
    ),
    "srt/layers/moe/fused_moe_triton/layer.py": ("FusedMoE", "dispatcher"),
    "srt/layers/moe/token_dispatcher/flashinfer.py": ("FlashinferDispatcher",),
    # the MoE layers of the target and of the NextN draft (refusals)
    "srt/models/deepseek_v2.py": (
        "DeepseekV2MoE",
        "model",
        "layers",
        "start_layer",
        "end_layer",
        "layer_id",
        "mlp",
        "topk",
        "experts",
    ),
    "srt/models/deepseek_nextn.py": ("decoder",),
}

# The SGLang function bodies this module copies, or whose behaviour its copy relies on,
# by the digest of their code (test/unit/test_contract.py pins them)
SGLANG_MIRRORS = {
    # route copies forward_cuda; select copies select_experts' biased grouped branch,
    # biased_grouped_topk_gpu's ungrouped sigmoid branch and _post_process_topk_ids'
    # CUDA branch without shared slots or a remap table
    "srt/layers/moe/topk.py:TopK.forward_cuda": "4c8227d5045b0b26",
    "srt/layers/moe/topk.py:select_experts": (
        "9eeb5197ca4fb254",
        # SGLang main: the padding rows of a MAX_LEN DP gather (dp_real_rows) route to
        # no expert; only a non-speculative decode with a TP MoE gather has them, so
        # here they are None and the branches are the same
        "86570fb76544b272",
    ),
    "srt/layers/moe/topk.py:biased_grouped_topk_gpu": (
        "837aa6d29e1747cb",
        # SGLang main: the DP-gather padding rows (None here, see select_experts)
        "852cb33a23f34246",
    ),
    "srt/layers/moe/topk.py:_post_process_topk_ids": (
        "c9554e36bd6a44d0",
        # SGLang main: the DP-gather padding rows (None here), SAIL's int64 ids and the
        # LP solver moved into a helper (remap tables are refused); the CUDA branch
        # without them is the same
        "4eeb68f0390d48fa",
    ),
    # the separate mask the copy skips, the identity without it
    "srt/layers/moe/topk.py:_biased_grouped_topk_postprocess": (
        "4c1c8a26dbfd16c3",
        # SGLang main: compiled unless batch-invariant (deterministic inference is
        # refused), and SAIL's int64 cast
        "37ddacdff0816151",
    ),
    # refusal: the remap table resolve_routing_inputs gives the layer
    "srt/layers/moe/topk.py:resolve_routing_inputs": "a202d46371bd22fe",
    # a BYPASSED top-k is materialized as to_standard does, which the FlashInfer
    # dispatcher calls before reading it; FusedMoE hands the top-k to the dispatcher
    "srt/layers/moe/topk.py:BypassedTopKOutput.to_standard": "67892919625caa76",
    "srt/layers/moe/token_dispatcher/flashinfer.py:FlashinferDispatcher.dispatch": (
        "e1eed8fdb4ea3433"
    ),
    "srt/layers/moe/token_dispatcher/flashinfer.py:FlashinferDispatcher._dispatch_prefill_allgather": (
        "3182b7112183b4d6"
    ),
    "srt/layers/moe/fused_moe_triton/layer.py:FusedMoE.forward": "8f8872b5ee64da79",
    "srt/layers/moe/fused_moe_triton/layer.py:FusedMoE.forward_impl": "0842f421bde04eed",
    "srt/layers/moe/fused_moe_triton/layer.py:FusedMoE._dispatch_with_pre_quant": (
        "dcdefc28cf643081",
        # SGLang main: a ROCm MXFP8 gathered scale
        "066065864dbe2a0b",
    ),
    # the count picks the same kernel and changes only the padded rows
    "kernels/ops/moe/moe_fused_gate.py:moe_fused_gate": (
        "fed44b18f1bede68",
        # SGLang main: the DP-gather padding rows (None here, see select_experts)
        "203df12ce84b6cba",
    ),
    # a TopK call runs forward_cuda unless a backend is forced or torch.compile pinned
    # another forward (route then hands the call back)
    "kernels/fused_op.py:BaseFusedOp.forward": "96ca2953bfe4c858",
}

# The slot this module serves (glm5_3/runtime SLOTS)
SLOT = "dp.router_mask_padded_rows"

_handed_back: set = set()


def refusal(moe) -> Optional[str]:
    """Why this MoE layer's top-k does not take the ungrouped biased sigmoid route
    with SGLang's separate padded-row mask, or None. Static facts only: the layer's
    TopK, its config and output format, the server's remap table and routing
    simulation."""
    from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
    from sglang.srt.layers.moe.topk import (
        TopK,
        TopKOutputFormat,
        _is_cuda,
        _use_aiter,
        routing_simulation_enabled,
    )

    topk = moe.topk
    if type(topk) is not TopK:
        return f"the top-k is {type(topk).__name__}, not TopK"
    cfg = topk.topk_config
    why = []
    if not _is_cuda or _use_aiter:
        why.append("not the CUDA router")
    if not cfg.use_grouped_topk:
        why.append("no grouped (noaux_tc) top-k")
    bias = cfg.correction_bias
    if bias is None:
        why.append("no correction bias")
    elif bias.ndim != 1:
        why.append("a per-token correction bias")
    if cfg.num_shared_topk_slots:
        why.append(f"{cfg.num_shared_topk_slots} fused shared-expert slots")
    groups, keep = cfg.num_expert_group, cfg.topk_group
    if groups != 1 or keep != 1:
        why.append(f"grouped routing ({groups} expert groups, {keep} kept)")
    if bias is not None and bias.ndim == 1 and not why:
        why += _branch_reasons(cfg, num_experts=bias.shape[0])
    fmt = cfg.output_format
    if fmt == TopKOutputFormat.BYPASSED:
        why += _bypassed_reasons(moe.experts)
    elif fmt != TopKOutputFormat.STANDARD:
        why.append(f"the top-k output format is {getattr(fmt, 'name', fmt)}")
    if routing_simulation_enabled():
        why.append("routing simulation (SGLANG_SIMULATE_*) rewrites the expert ids")
    # resolve_routing_inputs: a draft layer never remaps
    info = None if topk.is_draft else ExpertLocationDispatchInfo.init_new(topk.layer_id)
    if info is not None:
        why.append(
            f"the expert-location table ({info.ep_dispatch_algorithm}) remaps the ids "
            "after the router, so SGLang keeps the separate mask"
        )
    return ", ".join(why) if why else None


def _branch_reasons(cfg, *, num_experts: int) -> list[str]:
    """Why biased_grouped_topk_gpu would not reach its ungrouped sigmoid branch on
    CUDA for one expert group, no shared slots and a 1-D bias (its branch order)."""
    from sglang.srt.layers.moe.topk import _is_sail, fused_topk_deepseek

    k = cfg.top_k
    pow2 = num_experts > 0 and num_experts & (num_experts - 1) == 0
    if (
        fused_topk_deepseek is not None
        and cfg.renormalize
        and pow2
        and not _is_sail
        and k <= 1
        and num_experts <= 384
    ):
        return [
            f"top-{k} of {num_experts} experts runs FlashInfer's fused_topk_deepseek"
        ]
    if num_experts == 384 or (num_experts <= 1024 and (num_experts > 512 or k > 8)):
        return [f"top-{k} of {num_experts} experts runs the radix / staged router"]
    if num_experts > 512 or k > 32:
        return [f"top-{k} of {num_experts} experts runs the torch router"]
    return []


def _bypassed_reasons(experts) -> list[str]:
    """Why a BYPASSED top-k may not be materialized before the experts call: only
    FusedMoE.forward handing it to the FlashInfer dispatcher reads it, which first
    materializes it."""
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import FlashinferDispatcher

    if type(experts) is not FusedMoE:
        return [f"a BYPASSED top-k feeds {type(experts).__name__}, not FusedMoE"]
    dispatcher = experts.dispatcher
    if type(dispatcher) is not FlashinferDispatcher:
        return [
            f"a BYPASSED top-k feeds the {type(dispatcher).__name__}, not the FlashInfer "
            "all-to-all dispatcher"
        ]
    return []


def _moe_layers(model):
    """The MoE layers of a loaded target (its decoder layers on this rank) or NextN
    draft (its decoder layer)."""
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    inner = model.model
    if hasattr(inner, "decoder"):
        layers = [inner.decoder]
    else:
        layers = inner.layers[inner.start_layer : inner.end_layer]
    return [layer for layer in layers if isinstance(layer.mlp, DeepseekV2MoE)]


def refusals(model) -> list[str]:
    """Every reason the MoE layers of a loaded target or NextN draft do not take this
    route, each with the layers it applies to (evaluated at load, equal on every
    rank)."""
    layers: dict[str, list[int]] = {}
    for layer in _moe_layers(model):
        why = refusal(layer.mlp)
        if why is not None:
            layers.setdefault(why, []).append(layer.layer_id)
    return [f"MoE layers {ids}: {why}" for why, ids in layers.items()]


def build(model, rows) -> str:
    """Compile the router launch ``route`` makes for each MoE layer of ``model`` at
    each of ``rows`` (the MoE input row counts the steps serve), before any step runs:
    one call of ``moe_fused_gate`` per distinct router config and row count, with the
    layer's own correction bias (so the call picks the kernel the step will) and a
    padding count. Returns a summary."""
    from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
    from sglang.kernels.ops.moe.moe_route_warp import bias_layout_ok, covered

    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("the router build compiles kernels: run it before capture")
    rows = sorted({int(r) for r in rows if int(r) > 0})
    built, kernels = set(), set()
    for layer in _moe_layers(model):
        cfg = layer.mlp.topk.topk_config
        bias = cfg.correction_bias.to(torch.float32)
        num_experts = bias.shape[0]
        # the router logits are fp32 (the router GEMM's output)
        warp = covered(torch.float32, num_experts, cfg.top_k, "sigmoid") and (
            bias_layout_ok(bias)
        )
        scale = cfg.routed_scaling_factor
        key = (
            num_experts,
            cfg.top_k,
            bool(cfg.renormalize),
            scale,
            bool(cfg.apply_routed_scaling_factor_on_output),
            warp,
        )
        kernels.add("moe_route_warp" if warp else "the Triton router")
        if key in built:
            continue
        built.add(key)
        count = torch.zeros(1, dtype=torch.int32, device=bias.device)
        for m in rows:
            logits = torch.zeros(
                m, num_experts, dtype=torch.float32, device=bias.device
            )
            count.fill_(m - 1)
            moe_fused_gate(
                logits,
                bias,
                cfg.top_k,
                scoring_func="sigmoid",
                renormalize=cfg.renormalize,
                routed_scaling_factor=scale if scale is not None else 1.0,
                apply_routed_scaling_factor_on_output=(
                    cfg.apply_routed_scaling_factor_on_output
                ),
                num_token_non_padded=count,
            )
    return (
        f"{SLOT}: padded rows masked in the router launch ({', '.join(sorted(kernels))}) "
        f"on {len(_moe_layers(model))} MoE layers, compiled for rows {rows}"
    )


def _stock_reason(topk) -> Optional[str]:
    """Why this call must run the layer's own ``topk(...)``: SGLang would not run
    ``forward_cuda`` (a forced fused-op backend, or torch.compile's forward), or a
    BYPASSED top-k inside a piecewise prefill graph (FusedMoE then hands it to an
    opaque op). Host state, equal on every rank."""
    from sglang.kernels.fused_op import get_fused_op_backend
    from sglang.srt.layers.moe.topk import TopKOutputFormat
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
        is_in_tc_piecewise_cuda_graph,
    )

    if get_fused_op_backend() is not None:
        return "a fused-op backend is forced"
    if topk._forward_method not in (None, topk.forward_cuda):
        return "the top-k runs another forward than forward_cuda (torch.compile)"
    if (
        topk.topk_config.output_format == TopKOutputFormat.BYPASSED
        and is_in_tc_piecewise_cuda_graph()
    ):
        return "a BYPASSED top-k inside a piecewise CUDA graph"
    return None


def _log_hand_back(why: str) -> None:
    from sglang.srt.runtime_context import get_parallel

    if why in _handed_back:
        return
    _handed_back.add(why)
    if get_parallel().tp_rank == 0:
        logger.info(
            "NVIDIA megakernel: GLM-5.3 %s: the MoE top-k runs SGLang's route: %s",
            SLOT,
            why,
        )


@contextmanager
def _symmetric_memory():
    """The symmetric-memory scope TopK.forward_cuda allocates a STANDARD top-k in."""
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        use_symmetric_memory,
    )
    from sglang.srt.layers.dp_attention import is_allocation_symmetric
    from sglang.srt.runtime_context import get_parallel

    with use_symmetric_memory(
        get_parallel().tp_group, disabled=not is_allocation_symmetric()
    ):
        yield


def route(
    topk,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    num_token_non_padded: Optional[torch.Tensor] = None,
    expert_location_dispatch_info=None,
):
    """``topk(hidden_states, router_logits, ...)`` (``TopK.forward_cuda``) of a layer
    ``refusal`` admits, with the padding count in the router launch. The count and the
    remap table resolve as SGLang's (the forward context's
    ``moe_num_token_non_padded``; no table on an admitted layer). Returns a
    ``StandardTopKOutput``; a BYPASSED layer's top-k comes back materialized."""
    from sglang.srt.layers.moe.topk import TopKOutputFormat

    why = _stock_reason(topk)
    if why is not None:
        _log_hand_back(why)
        return topk(
            hidden_states,
            router_logits,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=expert_location_dispatch_info,
        )
    num_token_non_padded, expert_location_dispatch_info = topk._resolve_routing_inputs(
        num_token_non_padded, expert_location_dispatch_info
    )
    if expert_location_dispatch_info is not None:
        raise RuntimeError(
            f"{SLOT}: layer {topk.layer_id} has an expert-location remap table, which "
            "refusal() refuses at load"
        )
    config = topk.topk_config
    if config.output_format is None:
        raise RuntimeError(
            "TopK requires the owning experts' runner backend or an explicit output format."
        )
    if config.output_format == TopKOutputFormat.BYPASSED:
        # BypassedTopKOutput.to_standard(), as the FlashInfer dispatcher calls it
        return select(
            hidden_states,
            router_logits,
            config,
            layer_id=config.layer_id,
            num_token_non_padded=num_token_non_padded,
        )
    config.torch_native = False
    with _symmetric_memory():
        topk_output = select(
            hidden_states,
            router_logits,
            config,
            layer_id=topk.layer_id,
            num_token_non_padded=num_token_non_padded,
        )
    return topk._apply_waterfill(topk_output, hidden_states.shape[0])


def select(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    topk_config,
    *,
    layer_id: Optional[int],
    num_token_non_padded: Optional[torch.Tensor],
):
    """``select_experts`` of an admitted layer (``refusal``) without a remap table: its
    biased grouped branch, which reaches ``biased_grouped_topk_gpu``'s ungrouped
    sigmoid ``moe_fused_gate``, here with ``num_token_non_padded``; then
    ``_post_process_topk_ids``' CUDA branch without shared slots, whose separate
    padded-row mask is skipped (the router masked those rows)."""
    from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
    )
    from sglang.srt.eplb.expert_location_dispatch import (
        topk_ids_logical_to_physical_and_record,
    )
    from sglang.srt.layers.moe.topk import (
        StandardTopKOutput,
        _mask_topk_ids_padded_region,
        capture_routed_experts_if_allowed,
    )

    routed_scaling_factor = topk_config.routed_scaling_factor
    topk_weights, topk_ids = moe_fused_gate(
        router_logits,
        topk_config.correction_bias.to(torch.float32),
        topk_config.top_k,
        scoring_func="sigmoid",
        renormalize=topk_config.renormalize,
        routed_scaling_factor=(
            routed_scaling_factor if routed_scaling_factor is not None else 1.0
        ),
        apply_routed_scaling_factor_on_output=topk_config.apply_routed_scaling_factor_on_output,
        num_token_non_padded=num_token_non_padded,
    )

    capture_routed_experts_if_allowed(topk_config, layer_id, topk_ids)
    recorder = get_global_expert_distribution_recorder()
    load_buffer = recorder.get_current_pass_count_buffer()
    fused_topk_ids = None
    if load_buffer is not None:
        fused_topk_ids = topk_ids_logical_to_physical_and_record(
            topk_ids, None, load_buffer, num_token_non_padded
        )
    if fused_topk_ids is not None:
        topk_ids = fused_topk_ids
        _mask_topk_ids_padded_region(topk_ids, num_token_non_padded)
    else:
        # _biased_grouped_topk_postprocess without a remap table or a mask to apply:
        # the identity
        recorder.on_select_experts(topk_ids=topk_ids)
    return StandardTopKOutput(topk_weights, topk_ids, router_logits)
