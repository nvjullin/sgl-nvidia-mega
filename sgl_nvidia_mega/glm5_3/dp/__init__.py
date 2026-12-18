# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-5.3 decode with DP attention and an expert-parallel MoE on GB300: the spec's
DP-attention branch (``spec._config_disable_reasons`` / ``_build`` select it whenever
the server runs DP attention, before any TP-size branch).

Layouts: TP 2 to 32 (``TP_SIZES``) split into DP groups of any attention TP size, the
MoE expert-parallel over the whole TP group on FlashInfer's one-sided NVLink all-to-all
with the CuTe DSL runner (the NextN draft's MoE on TRT-LLM), MTP with top-1 drafts. Each
slot decides from what its kernels take (the attention TP, the heads a rank, the row
counts) and logs where it does not run.

The built objects (``executor.DpVerify``, ``draft.DpDraft``) run SGLang's own target
verify and draft forwards, with this package's kernels in SGLang's slots
(``MegakernelSlots``, ``dp.slots``). Admission names every reason a setup is refused.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/runtime_context.py": (
        "get_parallel",
        "tp_rank",
        '"tp_group"',
        '"attn_tp_size"',
        "get_exec",
        "get_spec",
    ),
    "srt/model_executor/cuda_graph_config.py": ("decode", "bs", "max_bs"),
    "srt/kernel_plugins/nvidia/binding.py": ("device_isa",),
    # BuildContext
    "kernels/plugin_kernels/nvidia/spec.py": ("widths", "tokens_per_request"),
    "srt/models/deepseek_v2.py": ("config",),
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
        "speculative_pad_verify_graph_rows",
    ),
    "srt/environ.py": ("SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO",),
}

ISA = "sm_103"
# The verify widths (one DP group's rows) the spec offers under DP attention: SGLang asks
# the build for range(tokens, MAX_ROWS + 1, tokens); the build serves the widths its
# decode graphs capture (captured_widths), each kernel up to its own row limit (wider
# steps of a kernel run its stock body). DEP4, DEP8 and DEP16 decode at 32 requests a
# rank and 6 tokens a request verifies 192 rows a step.
MAX_ROWS = 1024
# The TP sizes the DP path serves: the MoE runs expert-parallel over the TP group (EP =
# TP) on the push all-to-all, which serves EP 2-32. Any attention DP size that divides TP
# is admitted; the attention-TP slots take attention TP 2-16 (dp.collectives), uk_qpack
# and kmla up to 16 heads a rank, and each logs where it does not run.
TP_SIZES = frozenset({2, 4, 8, 16, 32})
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
    # the slots change the arithmetic (router GEMM, combine order, sparse MLA)
    "enable_deterministic_inference": frozenset(_OFF),
    # the push all-to-all serves one MoE round at a time: two micro-batches would
    # interleave their rounds
    "enable_two_batch_overlap": frozenset(_OFF),
    "enable_single_batch_overlap": frozenset(_OFF),
}
ENV = {"SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO": False}


def attention_tp_size(cfg) -> int:
    """The attention TP size of a DP-attention setup (tp_size / attn_dp_size)."""
    return int(cfg.tp_size) // int(cfg.attn_dp_size)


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
    dp = int(cfg.attn_dp_size)
    ep = int(cfg.ep_size)
    if tp not in TP_SIZES:
        reasons.append(f"TP{tp}: DP attention is served at TP {sorted(TP_SIZES)}")
    if tp % dp:
        reasons.append(f"attention DP {dp} does not divide TP{tp}")
    if ep != tp:
        reasons.append(f"EP size {ep}: the MoE spans the TP group (EP = TP = {tp})")
    reasons += pinned_reasons(cfg, SERVER_ARGS, ENV)
    reasons += toolchain_reasons() + binding_reasons()
    reasons += deadline_reasons(
        cfg, WAIT_TIMEOUT_NS / 1e9, "the DP kernels' wait bound of"
    )
    mode = cfg.disaggregation_mode
    if mode not in ("null", "decode"):
        reasons.append(
            f"PD disaggregation ({mode} role): served in the decode role only; launch "
            f"the {mode} role without --enable-nvidia-megakernel"
        )
    # the slot names and their needs (runtime.SLOT_NEEDS), prefixed with SLOTS_ENV
    return [f"glm5_3/dp: {r}" for r in reasons] + runtime.slot_reasons()


def captured_widths(widths, tokens_per_request: int) -> tuple:
    """The ``widths`` SGLang's decode CUDA graphs capture: a decode batch size times
    ``tokens_per_request`` (the target verify graph of each decode batch size)."""
    from sglang.srt.runtime_context import get_exec

    decode = get_exec().graph.cuda_graph_config.decode
    sizes = set(decode.bs or ()) or set(range(1, int(decode.max_bs or 0) + 1))
    captured = {bs * tokens_per_request for bs in sizes}
    return tuple(w for w in widths if w in captured)


# SGLANG_NVIDIA_MEGAKERNEL_GLM_PADDED_VERIFY=1 (default off): with SGLang's
# --speculative-pad-verify-graph-rows at attention TP > 1, the verify step also serves
# the padded widths SGLang then captures. A batch size whose rows (batch size x tokens a
# request) are not a multiple of the attention TP size gets its own graph with the rows
# rounded up to that multiple; the pad rows belong to no request (zero positions and
# cache locations, zero-length attention rows, router-masked). Without this, such a
# graph runs SGLang's stock forward. Every slot takes the padded row count as any other
# width, except the indexer split, which keys on the real rows (its metadata) and pads
# its query rows itself.
PADDED_VERIFY_ENV = "SGLANG_NVIDIA_MEGAKERNEL_GLM_PADDED_VERIFY"


def padded_verify_widths(widths, attn_tp: int, rank0: bool) -> tuple:
    """The padded verify widths to serve beside the captured ``widths``
    (``PADDED_VERIFY_ENV``): each width rounded up to a multiple of ``attn_tp``, where
    that is not already a width; () when the gate is off or inactive (logged)."""
    import os

    if os.environ.get(PADDED_VERIFY_ENV, "0") != "1":
        return ()
    from sglang.srt.runtime_context import get_spec

    if not getattr(get_spec(), "speculative_pad_verify_graph_rows", False):
        _log(
            rank0,
            "%s=1 set but inactive: SGLang's --speculative-pad-verify-graph-rows is off "
            "(its verify graphs hold whole requests only)",
            PADDED_VERIFY_ENV,
        )
        return ()
    if attn_tp <= 1:
        _log(
            rank0,
            "%s=1 set but inactive: attention TP 1 (verify rows need no padding)",
            PADDED_VERIFY_ENV,
        )
        return ()
    real = set(widths)
    padded = sorted(
        {-(-w // attn_tp) * attn_tp for w in real if w % attn_tp} - real - {0}
    )
    padded = tuple(w for w in padded if w <= MAX_ROWS)
    _log(
        rank0,
        "padded verify widths %s served beside %d captured widths (%s=1, "
        "--speculative-pad-verify-graph-rows, attention TP %d)",
        list(padded),
        len(real),
        PADDED_VERIFY_ENV,
        attn_tp,
    )
    return padded


def is_dp_attention(cfg=None) -> bool:
    """Whether the server runs DP attention: from the server arguments when given (at
    argument resolution), else from SGLang's parallel state (at load and build)."""
    if cfg is not None:
        return int(cfg.attn_dp_size) > 1
    from sglang.srt.runtime_context import get_parallel

    return bool(get_parallel().attn_dp_enabled)


def _log(rank0: bool, msg: str, *args) -> None:
    if rank0:
        logger.info("NVIDIA megakernel: GLM-5.3 " + msg, *args)


def moe_rows(widths, attn_tp: int) -> list:
    """The MoE input's row counts of steps of ``widths`` group rows: a width's rows over
    the attention TP ranks (rounded either way, as the boundary pads)."""
    return sorted(
        ({w // attn_tp for w in widths} | {-(-w // attn_tp) for w in widths}) - {0}
    )


def router_mask(model, rows, rank0) -> bool:
    """With slot ``dp.router_mask_padded_rows``: SGLang's router masks the padded rows
    in its own launch (``router.warm`` compiles it at the MoE input's ``rows``)."""
    from sgl_nvidia_mega.glm5_3.dp import router
    from sgl_nvidia_mega.glm5_3.runtime import SLOTS

    if router.SLOT not in SLOTS:
        return False
    _log(rank0, "%s", router.warm(model, rows))
    return True


def _shared_gate_up(model, widths, parallel, rank0):
    """The shared experts' fused gate_up + SiLU-mul (slot ``dp.shared_gate_up_silu``,
    ``shared_mlp.SharedGateUpSilu``) at the MoE input's row counts, or None (logged)."""
    from sgl_nvidia_mega.glm5_3.dp import shared_mlp
    from sgl_nvidia_mega.glm5_3.runtime import SLOTS

    if shared_mlp.SLOT not in SLOTS:
        return None
    why = shared_mlp.declined()
    why = [why] if why is not None else shared_mlp.refusals(model)
    if why:
        _log(rank0, "%s not applied: %s", shared_mlp.SLOT, "; ".join(why))
        return None
    shared = shared_mlp.build(model, moe_rows(widths, parallel.attn_tp_size))
    _log(rank0, "%s", shared.summary())
    return shared


def _qkv_a(model, ctx, parallel, slots, rank0):
    """(gather, push GEMM flags) of the qkv_a slots (``dp.qkv_a``) at attention TP > 1:
    whether the target's layers project their slice and gather it, and the
    ``AttnTpPush`` flags of its push GEMM ({}: none); each slot not applied is
    logged."""
    from sgl_nvidia_mega.glm5_3.dp import collectives, qkv_a

    if qkv_a.GATHER_SLOT not in slots:
        return False, {}
    why = []
    if parallel.attn_tp_size == 1:
        why.append("attention TP 1 (it runs at attention TP > 1)")
    if ctx.binding is None:
        why.append("SGLang passed no binding (its relayout_weights moves the weights)")
    why += qkv_a.setup_reasons(parallel, model.config) + qkv_a.layer_reasons(model)
    if why:
        _log(rank0, "%s not applied: %s", qkv_a.GATHER_SLOT, "; ".join(why))
        return False, {}
    if qkv_a.PUSH_SLOT not in slots:
        return True, {}
    why = collectives.tp_reason(parallel)
    if why is not None:
        _log(rank0, "%s not applied: %s", qkv_a.PUSH_SLOT, why)
        return True, {}
    import torch

    device = torch.device("cuda", torch.cuda.current_device())
    return True, dict(
        qkv_a_push=qkv_a.push_gemm(device), qkv_a_push_norms=True, early_pdl=True
    )


def _qkv_a_fields(model, ctx, parallel, widths, push, flags, slots, rank0) -> dict:
    """The table fields of the qkv_a gather (and its push and early norms): the target's
    layers project their slice with the merged weight and gather it."""
    from sgl_nvidia_mega.glm5_3.dp import qkv_a

    world = parallel.attn_tp_size
    pushes = bool(flags) and push is not None
    # the push GEMM projects this rank's rows of a width
    push_rows = (
        sorted({w // world for w in widths if w % world == 0} - {0}) if pushes else None
    )
    qkv = qkv_a.build(
        model,
        ctx.binding,
        gather=None if push is None else push.all_gather,
        push=None if push is None else push.push,
        push_rows=push_rows,
    )
    _log(
        rank0,
        "%s: %d layers project their rows' slice with [fused_qkv_a | indexer wk + gate] and gather the projection%s",
        qkv_a.GATHER_SLOT,
        len(qkv.layers),
        " (pushed from the GEMM)" if push_rows else "",
    )
    fields = dict(
        attn_input_on_slices=True,
        mla_qkv_latent=qkv.latent,
        mla_qk_norms=qkv.qk_norms,
        indexer_key_gate=qkv.key_gate,
    )
    if qkv_a.EARLY_NORM_SLOT in slots:
        if push_rows:
            early = qkv_a.build_early_norm(model, qkv.layers, model.config.hidden_size)
            fields["rmsnorm_pdl_trigger_at_start"] = early
            _log(
                rank0,
                "%s: %d layers' input norms trigger the qkv_a push GEMM at their start",
                qkv_a.EARLY_NORM_SLOT,
                len(early),
            )
        else:
            _log(rank0, "%s not applied: no qkv_a push GEMM", qkv_a.EARLY_NORM_SLOT)
    return fields


def _push_tail_flags(slots, rank0) -> dict:
    """The fused-tail flags of the push all-to-all (``dp.push_tail``): the slots requested
    that this FlashInfer's CuTe DSL MoE can take (each not applied is logged). Every rank
    decides alike: they run one FlashInfer."""
    from sgl_nvidia_mega.glm5_3.dp import push_tail

    if "dp.push_fused_tail" not in slots:
        return {}
    why = push_tail.hook_reason()
    if why is not None:
        if rank0:
            logger.warning(
                "NVIDIA megakernel: GLM-5.3 dp.push_fused_tail not applied: %s", why
            )
        return {}
    flags = dict(
        fused_tail=True,
        shared_add="dp.push_fused_shared_add" in slots,
        fused_recv=False,
    )
    if "dp.push_fused_recv" in slots:
        why = push_tail.route_hook_reason()
        if why is not None and rank0:
            logger.warning(
                "NVIDIA megakernel: GLM-5.3 dp.push_fused_recv not applied: %s", why
            )
        flags["fused_recv"] = why is None
    return flags


def _indexer_split(model, ctx, widths, slots, rank0):
    """The indexer top-k split (``dp.indexer_split``, not built) at attention TP > 1, or
    None (logged)."""
    from sglang.srt.runtime_context import get_parallel

    from sgl_nvidia_mega.glm5_3.dp import indexer_split

    if indexer_split.SLOT not in slots:
        return None
    if get_parallel().attn_tp_size == 1:
        _log(
            rank0,
            "%s not applied: attention TP 1 (it runs at attention TP > 1)",
            indexer_split.SLOT,
        )
        return None
    first = indexer_split.first_indexer_layer(model)
    if first is None:
        _log(rank0, "%s not applied: no layer runs the indexer", indexer_split.SLOT)
        return None
    return indexer_split.create(
        widths=widths, rows_per_req=ctx.tokens_per_request, first_layer=first
    )


def _tp1_proj(model, ctx, rank0) -> None:
    """Slot ``dp.tp1_proj_tgv`` (``dp.tp1_proj``): at attention TP 1, registers SGLang's
    TGV routing for the o_proj and q_b shapes and moves each o_proj weight into padded
    storage; each reason it does not is logged. Every rank decides alike: the attention
    TP, the model's shapes and the BF16 backend are global."""
    from sgl_nvidia_mega.glm5_3.dp import tp1_proj
    from sgl_nvidia_mega.glm5_3.runtime import SLOTS

    if tp1_proj.SLOT not in SLOTS:
        return
    why = tp1_proj.build_reason(model.config)
    if why is None and ctx.binding is None:
        why = "SGLang passed no binding (its relayout_weights moves the weights)"
    if why is not None:
        _log(rank0, "%s not applied: %s", tp1_proj.SLOT, why)
        return
    _log(rank0, "%s: %s", tp1_proj.SLOT, tp1_proj.build(model, ctx.binding))


def build_target(model, hf_config, ctx):
    """The target's verify step under DP attention (``executor.DpVerify``): the slots of
    ``runtime.SLOTS`` that the setup takes, each built for the captured widths (each one
    not applied is logged). Runs before the KV cache is sized: the push all-to-all's inbox
    and the attention-TP push collectives' workspace are collectives on their groups."""
    from sglang.srt.runtime_context import get_parallel

    from sgl_nvidia_mega.glm5_3.dp import attention, collectives, moe
    from sgl_nvidia_mega.glm5_3.dp.executor import DpVerify
    from sgl_nvidia_mega.glm5_3.dp.slots import table
    from sgl_nvidia_mega.glm5_3.runtime import SLOTS

    parallel = get_parallel()
    rank0 = parallel.tp_rank == 0
    # only the captured widths: SGLang offers every multiple of the request's rows up to
    # MAX_ROWS, and only captured verify graphs run the step; with PADDED_VERIFY_ENV also
    # the padded widths of SGLang's padded verify graphs (the indexer split keeps the
    # real ones: it keys on the metadata's rows)
    real_widths = captured_widths(ctx.widths, ctx.tokens_per_request)
    widths = tuple(
        sorted(
            set(real_widths)
            | set(padded_verify_widths(real_widths, parallel.attn_tp_size, rank0))
        )
    )
    _tp1_proj(model, ctx, rank0)
    fields = {}
    if "dp.push_a2a" in SLOTS:
        why = moe.push_reasons(model)
        if why:
            _log(rank0, "dp.push_a2a not applied: %s", "; ".join(why))
        else:
            from sgl_nvidia_mega.glm5_3.dp.transport import PushA2ATransport

            config = model.config
            transport = PushA2ATransport(
                parallel.tp_group,
                hidden_size=config.hidden_size,
                num_experts=config.n_routed_experts,
                top_k=config.num_experts_per_tok,
                max_tokens=moe.PUSH_MAX_ROWS,
            )
            transport.build()
            push_a2a = moe.PushA2A(
                transport,
                fused_quant="dp.push_fused_quant" in SLOTS,
                **_push_tail_flags(SLOTS, rank0),
            )
            fields["moe_a2a_transport"] = push_a2a
            if push_a2a.shared_add:
                fields["moe_shared_output_fold"] = push_a2a.fold
    if "dp.router_tiny_gemm" in SLOTS:
        fields["router_tiny_gemm_max_rows"] = moe.ROUTER_TINY_GEMM_MAX_ROWS
        _log(rank0, "%s", moe.router_tiny_gemm_summary())
    fields["moe_router_masks_padded_rows"] = (
        router_mask(model, moe_rows(widths, parallel.attn_tp_size), rank0) or None
    )
    fields["mlp_gate_up_act"] = _shared_gate_up(model, widths, parallel, rank0)
    # the o_proj push needs the push collectives' fused RS + norm, which receives it
    oproj = None
    if (
        attention.OPROJ_PUSH_SLOT in SLOTS
        and "dp.attn_tp_fused_rs_norm" in SLOTS
        and collectives.tp_reason(parallel) is None
    ):
        oproj = attention.oproj_push_gemm(model, widths, parallel.attn_tp_size)
    gather_qkv_a, qkv_a_flags = _qkv_a(model, ctx, parallel, SLOTS, rank0)
    split = _indexer_split(model, ctx, real_widths, SLOTS, rank0)
    # the split's top-k all-gather runs on the push collectives at its own row counts
    rows = sorted(set(widths) | (split.gathered_rows() if split is not None else set()))
    push = collectives.build(parallel, SLOTS, rows, oproj_push=oproj, **qkv_a_flags)
    if push is not None:
        fields["attn_tp_collectives"] = push
        _log(rank0, "%s", push.push.summary())
        if oproj is not None:
            fields["attention_output_projection"] = attention.OprojPushSlot(
                push.push, attention.oproj_norms(model)
            )
    fields["mla_query_kv_write"] = attention.build_uk_qpack(
        model, SLOTS, widths, role="target"
    )
    fields["sparse_mla_decode"] = attention.build_kmla(
        model, SLOTS, widths, modes=("target_verify",), role="target"
    )
    fields["topk_v2_paged_kernel"] = attention.build_topk_discard(SLOTS)
    if gather_qkv_a:
        fields.update(
            _qkv_a_fields(model, ctx, parallel, widths, push, qkv_a_flags, SLOTS, rank0)
        )
    if split is not None:
        import torch

        split.gather = None if push is None else push.all_gather
        split.build(device=torch.device("cuda", torch.cuda.current_device()))
        fields["indexer_paged_topk"] = split
    slots = table(**fields)
    on = sorted(k for k, v in fields.items() if v is not None)
    summary = "DP attention: " + (
        f"verify widths {list(widths)} on slots {on}"
        if slots is not None
        else "SGLang's verify step (no slot built)"
    )
    built = DpVerify(slots, widths=widths, summary=summary)
    _log(rank0, "%s", built.summary())
    from sgl_nvidia_mega.glm5_3.runtime.compile import compile_stats

    logger.info(
        "NVIDIA megakernel: GLM-5.3 DP attention: CuTe kernels compiled %d, loaded "
        "from cache %d (rank %d), not stored in the cache %d",
        compile_stats["compiled"],
        compile_stats["cached"],
        parallel.tp_rank,
        compile_stats["not_stored"],
    )
    return built
