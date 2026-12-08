# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-5.3 decode with DP attention and an expert-parallel MoE on GB300: the spec's
DP-attention branch (``spec._config_disable_reasons`` / ``_build`` select it whenever
the server runs DP attention, before any TP-size branch).

Layouts: TP 4 to 32 split into DP groups of any attention TP size (e.g. DP 8 x attention
TP 1, or DP 8 x attention TP 4), the MoE expert-parallel over the whole TP group on
FlashInfer's one-sided NVLink all-to-all with the CuTe DSL runner (the NextN draft's MoE
on TRT-LLM), MTP with top-1 drafts.

The built object (``executor.DpVerify``) runs the target's captured verify steps as
step groups whose stock bodies reproduce SGLang's forward bit for bit, each group on
its kernels where a slot serves it. Admission names every reason a setup is refused.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/runtime_context.py": (
        "get_parallel",
        "tp_rank",
        '"attn_tp_size"',
        "get_exec",
    ),
    "srt/model_executor/cuda_graph_config.py": ("decode", "bs", "max_bs"),
    "srt/kernel_plugins/nvidia/binding.py": (
        "device_isa",
        # binding_lacks: RELAYOUT and KV_WRITE
        "MegakernelBinding",
        "relayout_weights",
        "WriteView",
        "DsaView",
        "kv_store_layout",
    ),
    # BuildContext
    "kernels/plugin_kernels/nvidia/spec.py": (
        "widths",
        "binding",
        "tokens_per_request",
    ),
    # the loaded target (model_reasons)
    "srt/models/deepseek_v2.py": ("model", "llama_4_scaling_config"),
    # the parallel state and the server arguments config_reasons checks (SERVER_ARGS)
    "srt/arg_groups/fields/*.py": (
        "attn_dp_enabled",
        "tp_size",
        "attn_dp_size",
        "ep_size",
        "disaggregation_mode",
        "kv_cache_dtype",
        "page_size",
        "attention_backend",
        "decode_attention_backend",
        "dsa_decode_backend",
        "moe_a2a_backend",
        "moe_runner_backend",
        "speculative_moe_runner_backend",
        "moe_dense_tp_size",
        "init_expert_location",
        "expert_distribution_recorder_mode",
        "ep_num_redundant_experts",
        "speculative_algorithm",
        "speculative_eagle_topk",
        "speculative_adaptive",
        "enable_multi_layer_eagle",
        "enable_dp_lm_head",
        "disable_cuda_graph",
        "disable_decode_cuda_graph",
        "cuda_graph_config",
        "enable_deterministic_inference",
        "enable_two_batch_overlap",
        "enable_single_batch_overlap",
    ),
    "srt/environ.py": ("SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO",),
}

ISA = "sm_103"
# The verify widths (one DP group's rows) the spec offers under DP attention: SGLang asks
# the build for range(tokens, MAX_ROWS + 1, tokens); the build serves the widths its
# decode graphs capture (captured_widths), each kernel up to its own row limit (wider
# steps of a kernel run its stock body). DEP8 / DEP16 decode at 32 requests a rank and 6
# tokens a request verifies 192 rows a step.
MAX_ROWS = 1024
# TP sizes served (the push all-to-all serves EP 2-32; EP = TP)
TP_SIZES = frozenset({4, 8, 16, 32})
# The bound of every cross-GPU wait in the DP kernels (kWaitTimeoutNs in
# sm103/ep/push_a2a.cuh and sm103/attn_tp/sp_push.cuh, pinned by a unit test): past it
# the waiting rank traps. The hops' bound (sm103/hop/constants.py TIMEOUT_NS).
WAIT_TIMEOUT_NS = 20_000_000_000

_OFF = (None, False)
# Server arguments the DP-attention decode step is built for: argument -> the accepted
# values (None: unset). TP size, DP size and EP size are checked in config_reasons.
SERVER_ARGS = {
    "kv_cache_dtype": frozenset({"fp8_e4m3"}),
    "page_size": frozenset({64}),
    "attention_backend": frozenset({"dsa"}),
    "decode_attention_backend": frozenset({None, "dsa"}),
    "dsa_decode_backend": frozenset({"trtllm"}),
    "moe_a2a_backend": frozenset({"flashinfer_nvlink_one_sided"}),
    "moe_runner_backend": frozenset({"flashinfer_cutedsl"}),
    "speculative_moe_runner_backend": frozenset({"flashinfer_trtllm"}),
    "moe_dense_tp_size": frozenset({None, 1}),
    "init_expert_location": frozenset({None, "trivial"}),
    "expert_distribution_recorder_mode": frozenset({None}),
    "ep_num_redundant_experts": frozenset({None, 0}),
    # MTP / EAGLE with top-1 drafts (NEXTN resolves to EAGLE)
    "speculative_algorithm": frozenset({"EAGLE", "NEXTN"}),
    "speculative_eagle_topk": frozenset({1}),
    "speculative_adaptive": frozenset(_OFF),
    "enable_multi_layer_eagle": frozenset(_OFF),
    "enable_dp_lm_head": frozenset(_OFF),
    "disable_cuda_graph": frozenset(_OFF),
    "disable_decode_cuda_graph": frozenset(_OFF),
    # the MoE layer's copy (dp.moe) runs the router and the shared experts as the
    # non-deterministic, non-overlapped decode path does
    "enable_deterministic_inference": frozenset(_OFF),
    "enable_two_batch_overlap": frozenset(_OFF),
    "enable_single_batch_overlap": frozenset(_OFF),
}
ENV = {"SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO": False}
# the slots that put the NextN draft's MoE layer on dp.moe.PushMoe (dp.draft)
DRAFT_MOE_SLOTS = frozenset({"dp.router_tiny_gemm", "dp.router_mask_padded_rows"})


def attention_tp_size(cfg) -> int:
    """The attention TP size of a DP-attention setup (tp_size / attn_dp_size)."""
    dp = int(getattr(cfg, "attn_dp_size", None) or 1)
    return int(cfg.tp_size) // dp


def config_reasons(cfg, hf_config) -> list[str]:
    """Every reason the DP-attention setup cannot be served, at argument resolution."""
    from sglang.srt.kernel_plugins.nvidia.binding import device_isa

    from sgl_nvidia_mega.glm5_3 import runtime
    from sgl_nvidia_mega.glm5_3.spec import (
        binding_reasons,
        deadline_reasons,
        pinned_reasons,
        toolchain_reasons,
    )

    reasons = []
    isa = device_isa()
    if isa != ISA:
        reasons.append(f"DP attention runs on {ISA} (GB300) only, not {isa}")
    tp = int(cfg.tp_size)
    dp = int(getattr(cfg, "attn_dp_size", None) or 1)
    ep = int(getattr(cfg, "ep_size", None) or 1)
    if tp not in TP_SIZES:
        reasons.append(f"TP{tp} with DP attention: served at TP {sorted(TP_SIZES)}")
    if tp % dp:
        reasons.append(f"attention DP {dp} does not divide TP{tp}")
    if ep != tp:
        reasons.append(f"EP size {ep}: the MoE spans the TP group (EP = TP = {tp})")
    reasons += pinned_reasons(cfg, SERVER_ARGS, ENV)
    reasons += toolchain_reasons() + binding_reasons()
    reasons += deadline_reasons(
        cfg, WAIT_TIMEOUT_NS / 1e9, "the DP kernels' wait bound of"
    )
    mode = getattr(cfg, "disaggregation_mode", None) or "null"
    if mode not in ("null", "decode"):
        reasons.append(
            f"PD disaggregation ({mode} role): served in the decode role only; launch "
            f"the {mode} role without --enable-nvidia-megakernel"
        )
    # the slot names and their needs (runtime.SLOT_NEEDS), prefixed with SLOTS_ENV
    return [f"glm5_3/dp: {r}" for r in reasons] + runtime.slot_reasons()


def model_reasons(model) -> list[str]:
    """This rank's reasons the loaded target or draft cannot run, at load."""
    if type(model).__name__ == "GlmMoeDsaForCausalLMNextN":
        from sgl_nvidia_mega.glm5_3.dp import draft, router
        from sgl_nvidia_mega.glm5_3.runtime import SLOTS

        reasons = []
        if SLOTS & DRAFT_MOE_SLOTS:
            reasons += draft.layer_reasons(model)
        if router.SLOT in SLOTS:
            reasons += [f"slot {router.SLOT}: {r}" for r in router.refusals(model)]
        return [f"glm5_3/dp: {r}" for r in reasons]
    inner = getattr(model, "model", None)
    if type(inner).__name__ != "DeepseekV2Model":
        return [
            f"glm5_3/dp: the decoder is {type(inner).__name__}, not DeepseekV2Model"
        ]
    if getattr(inner, "llama_4_scaling_config", None) is not None:
        # the step's copy of DeepseekV2Model.forward passes no attention scaling
        return ["glm5_3/dp: Llama-4 attention scaling"]
    from sgl_nvidia_mega.glm5_3.dp import moe
    from sgl_nvidia_mega.glm5_3.runtime import DP_SLOTS, SLOTS

    reasons = []
    if SLOTS & set(DP_SLOTS):
        reasons += moe.layer_reasons(model)
    if "dp.shared_gate_up_silu" in SLOTS:
        from sgl_nvidia_mega.glm5_3.dp import shared_mlp

        # a declined slot (build_target logs why) runs no layer, so it refuses none
        if shared_mlp.declined() is None:
            reasons += [
                f"slot dp.shared_gate_up_silu: {r}" for r in shared_mlp.refusals(model)
            ]
    from sgl_nvidia_mega.glm5_3.dp import router

    if router.SLOT in SLOTS:
        reasons += [f"slot {router.SLOT}: {r}" for r in router.refusals(model)]
    return [f"glm5_3/dp: {r}" for r in reasons]


def captured_widths(widths, tokens_per_request: int) -> tuple:
    """The ``widths`` SGLang's decode CUDA graphs capture: a decode batch size times
    ``tokens_per_request`` (the target verify graph of each decode batch size)."""
    from sglang.srt.runtime_context import get_exec

    decode = get_exec().graph.cuda_graph_config.decode
    sizes = set(decode.bs or ()) or set(range(1, int(decode.max_bs or 0) + 1))
    captured = {bs * tokens_per_request for bs in sizes}
    return tuple(w for w in widths if w in captured)


# SGLang's megakernel binding members that DP slots read beyond the DSA view: the
# build's weight relayout (dp.tp1_proj, dp.qkv_a), and the forward's KV write slots and
# KV row layout (dp.uk_qpack). On an SGLang without them, those slots decline (logged).
RELAYOUT = ("MegakernelBinding.relayout_weights",)
KV_WRITE = ("WriteView", "DsaView.kv_store_layout")


def binding_lacks(members) -> list[str]:
    """Why this SGLang's megakernel binding cannot serve a slot that reads ``members``
    (``Owner.member``, or a name of the binding module), empty when it can; the same on
    every rank."""
    import importlib

    binding = importlib.import_module("sglang.srt.kernel_plugins.nvidia.binding")
    missing = []
    for member in members:
        owner, _, name = member.rpartition(".")
        if not hasattr(getattr(binding, owner, None) if owner else binding, name):
            missing.append(member)
    if missing:
        return [f"SGLang's megakernel binding has no {', '.join(missing)}"]
    return []


def is_dp_attention(cfg=None) -> bool:
    """Whether the server runs DP attention: from the server arguments when given (at
    argument resolution), else from SGLang's parallel state (at load and build)."""
    if cfg is not None:
        return int(getattr(cfg, "attn_dp_size", None) or 1) > 1
    from sglang.srt.runtime_context import get_parallel

    return bool(get_parallel().attn_dp_enabled)


def _attention_tp(model, ctx, widths, rank0):
    """(hops, attention-TP collectives or None, attention group or None) of the target's
    verify step: SGLang's boundary at attention TP 1; above it ``hops.TpHops``, with the
    push collectives, the merged qkv_a projection and its push, the o_proj push and the
    attention kernels of the requested slots that the setup takes (each not applied is
    logged)."""
    from sglang.srt.runtime_context import get_parallel

    from sgl_nvidia_mega.glm5_3.dp import qkv_a
    from sgl_nvidia_mega.glm5_3.dp.attention import build_attention, oproj_push_gemm
    from sgl_nvidia_mega.glm5_3.dp.hops import build_hops, tp_hops_reason
    from sgl_nvidia_mega.glm5_3.runtime import SLOTS

    parallel = get_parallel()
    if tp_hops_reason(parallel) is not None:
        hops, _ = build_hops(parallel, SLOTS, widths)
        return hops, None, None
    world = parallel.attn_tp_size
    gather = qkv_a.GATHER_SLOT in SLOTS
    if gather:
        why = (
            qkv_a.setup_reasons(parallel, model.config)
            + qkv_a.layer_reasons(model)
            + binding_lacks(RELAYOUT)
        )
        if why:
            gather = False
            if rank0:
                logger.info(
                    "NVIDIA megakernel: GLM-5.3 %s not applied: %s",
                    qkv_a.GATHER_SLOT,
                    "; ".join(why),
                )
    pushes = "dp.attn_tp_push" in SLOTS
    flags = {}
    if gather and pushes and qkv_a.PUSH_SLOT in SLOTS:
        flags.update(
            qkv_a_push=qkv_a.push_gemm(
                torch.device("cuda", torch.cuda.current_device())
            ),
            qkv_a_push_norms=True,
            early_pdl=True,
        )
    if pushes and "dp.attn_tp_oproj_push" in SLOTS:
        if "dp.attn_tp_fused_rs_norm" in SLOTS:
            flags["oproj_push"] = oproj_push_gemm(model, widths, world, rank0=rank0)
    slice_inputs = frozenset()
    if gather:
        mm = model.model
        slice_inputs = frozenset(
            mm.layers[i].self_attn.layer_id for i in range(mm.start_layer, mm.end_layer)
        )
    hops, collectives = build_hops(
        parallel, SLOTS, widths, slice_inputs=slice_inputs, **flags
    )
    if collectives is not None and rank0:
        logger.info("NVIDIA megakernel: GLM-5.3 %s", collectives.summary())
    qkv = push_rows = None
    if gather:
        # the push GEMM projects this rank's rows of a width
        push_rows = (
            sorted({w // world for w in widths if w % world == 0} - {0})
            if "qkv_a_push" in flags
            else None
        )
        qkv = qkv_a.build(
            model, ctx.binding, collectives=collectives, push_rows=push_rows
        )
        if rank0:
            logger.info(
                "NVIDIA megakernel: GLM-5.3 %s: %d layers project their rows' slice "
                "with [fused_qkv_a | indexer wk + gate] and gather the projection%s",
                qkv_a.GATHER_SLOT,
                len(qkv.layers),
                " (pushed from the GEMM)" if push_rows else "",
            )
    attention = build_attention(
        model, SLOTS, widths, rank0=rank0, qkv=qkv, collectives=collectives
    )
    if EARLY_NORM_SLOT in SLOTS:
        _early_norm(model, hops, attention, flags, push_rows, rank0)
    return hops, collectives, attention


# the input add + RMSNorm of a qkv_a push layer triggers the push GEMM at its start
# (dp.hops.TpHops.early_norm)
EARLY_NORM_SLOT = "dp.attn_tp_input_norm_early"


def _early_norm(model, hops, attention, flags, push_rows, rank0) -> None:
    """Set ``hops.early_norm`` for the layers whose input norm is SGLang's JIT fused add
    + RMSNorm (``rmsnorm_early.reasons``), compiled for the slice rows the qkv_a push
    projects; logs what it serves or why not."""
    from sgl_nvidia_mega.glm5_3.sm103.attn_tp import rmsnorm_early

    why = []
    if "qkv_a_push" not in flags or not push_rows:
        why.append("no qkv_a push GEMM")
    elif attention is None or not hasattr(attention, "pushes_qkv_a"):
        why.append("no attention copy")
    layers = set()
    if not why:
        mm = model.model
        for i in range(mm.start_layer, mm.end_layer):
            layer = mm.layers[i]
            if layer.self_attn.layer_id not in hops.slice_inputs:
                continue
            refused = rmsnorm_early.reasons(layer.input_layernorm, torch.bfloat16)
            if refused:
                why.append(f"layer {layer.self_attn.layer_id}: {'; '.join(refused)}")
            else:
                layers.add(layer.self_attn.layer_id)
    if layers:
        built = rmsnorm_early.build(model.config.hidden_size, torch.bfloat16, push_rows)
        hops.early_norm = (frozenset(layers), attention.pushes_qkv_a)
    if rank0:
        logger.info(
            "NVIDIA megakernel: GLM-5.3 %s: %s",
            EARLY_NORM_SLOT,
            (
                f"{len(layers)} layers' input norms trigger the qkv_a push GEMM at their "
                f"start ({built})"
                if layers
                else "not applied"
            )
            + (f"; not applied: {'; '.join(why)}" if why else ""),
        )


def build_target(model, hf_config, ctx):
    """The target's verify step under DP attention (``executor.DpVerify``): every
    width on the MoE slots built (``moe.PushMoe``), the other groups stock. Runs
    before the KV cache is sized: registers the TGV projections and moves the o_proj
    weights into padded storage (``tp1_proj``), and allocates the push all-to-all's
    inbox (a collective on the EP group)."""
    from sglang.srt.runtime_context import get_parallel

    from sgl_nvidia_mega.glm5_3.dp import moe, tp1_proj
    from sgl_nvidia_mega.glm5_3.dp.executor import DpProviders, DpVerify
    from sgl_nvidia_mega.glm5_3.runtime import SLOTS

    rank0 = get_parallel().tp_rank == 0
    # only the captured widths: SGLang offers every multiple of the request's rows up to
    # MAX_ROWS, and only captured verify graphs run the step
    widths = captured_widths(ctx.widths, ctx.tokens_per_request)
    if "dp.tp1_proj_tgv" in SLOTS:
        # every rank decides alike: attention TP and the BF16 backend are global
        why = tp1_proj.build_reason() or "; ".join(binding_lacks(RELAYOUT)) or None
        if why is None:
            done = tp1_proj.build(model, ctx.binding)
            if rank0:
                logger.info("NVIDIA megakernel: GLM-5.3 dp.tp1_proj_tgv: %s", done)
        elif rank0:
            logger.info(
                "NVIDIA megakernel: GLM-5.3 dp.tp1_proj_tgv not applied: %s", why
            )
    transport = None
    if "dp.push_a2a" in SLOTS:
        from sgl_nvidia_mega.glm5_3.dp.transport import PushA2ATransport

        config = model.config
        transport = PushA2ATransport(
            get_parallel().tp_group,
            hidden_size=config.hidden_size,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            max_tokens=moe.PUSH_MAX_ROWS,
        )
        transport.build()
    router_rows = (
        moe.ROUTER_TINY_GEMM_MAX_ROWS if "dp.router_tiny_gemm" in SLOTS else None
    )
    if router_rows is not None and get_parallel().tp_rank == 0:
        logger.info("NVIDIA megakernel: GLM-5.3 %s", moe.router_tiny_gemm_summary())
    # the MoE input's rows: a width's rows over the attention TP ranks (rounded either
    # way, as the boundary pads)
    attn_tp = get_parallel().attn_tp_size
    moe_rows = sorted(
        ({w // attn_tp for w in widths} | {-(-w // attn_tp) for w in widths}) - {0}
    )
    shared = None
    if "dp.shared_gate_up_silu" in SLOTS:
        from sgl_nvidia_mega.glm5_3.dp import shared_mlp

        declined = shared_mlp.declined()
        if declined is not None:
            if rank0:
                logger.warning(
                    "NVIDIA megakernel: GLM-5.3 dp.shared_gate_up_silu declined, the "
                    "shared expert runs SGLang's GEMM and activation: %s",
                    declined,
                )
        else:
            shared = shared_mlp.build(model, moe_rows)
            if rank0:
                logger.info("NVIDIA megakernel: GLM-5.3 %s", shared.summary())
    mask_padded_rows = "dp.router_mask_padded_rows" in SLOTS
    if mask_padded_rows:
        from sgl_nvidia_mega.glm5_3.dp import router

        done = router.build(model, moe_rows)
        if rank0:
            logger.info("NVIDIA megakernel: GLM-5.3 %s", done)
    if (
        transport is not None
        or router_rows is not None
        or shared is not None
        or mask_padded_rows
    ):
        fused_tail = transport is not None and "dp.push_fused_tail" in SLOTS
        fused_recv = fused_tail and "dp.push_fused_recv" in SLOTS
        if fused_tail:
            # every rank decides alike: they run one FlashInfer
            from sgl_nvidia_mega.glm5_3.dp import push_tail

            slot, why = "dp.push_fused_tail", push_tail.hook_reason()
            if why is not None:
                fused_tail = fused_recv = False
            elif fused_recv:
                slot, why = "dp.push_fused_recv", push_tail.route_hook_reason()
                fused_recv = why is None
            if why is not None and rank0:
                logger.warning(
                    "NVIDIA megakernel: GLM-5.3 %s not applied: %s", slot, why
                )
        mlp = moe.PushMoe(
            transport,
            router_rows=router_rows,
            fused_quant="dp.push_fused_quant" in SLOTS,
            fused_tail=fused_tail,
            shared_add=fused_tail and "dp.push_fused_shared_add" in SLOTS,
            fused_recv=fused_recv,
            shared_mlp=shared,
            mask_padded_rows=mask_padded_rows,
        )
    else:
        mlp = None
    # at attention TP > 1 the step holds the residual (dp.hops.TpHops), on the
    # attention-TP push collectives with dp.attn_tp_push; the attention slots' kernels
    hops, collectives, attention = _attention_tp(model, ctx, widths, rank0)
    groups = {"hops": hops}
    if mlp is not None:
        groups["mlp"] = mlp
    if attention is not None:
        groups["attention"] = attention
    providers = {w: DpProviders(**groups) for w in widths}
    built = DpVerify(model, providers, widths=widths)
    if rank0:
        logger.info("NVIDIA megakernel: GLM-5.3 %s", built.summary())
    return built
