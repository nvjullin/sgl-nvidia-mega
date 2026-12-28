# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
"""ERNIE 5.5 Flash model-level megakernel admission and dispatch."""

from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Optional

from sglang.kernels.plugin_kernels.megakernel.spec import (
    BuildContext,
    Numerics,
    NumericsKind,
    Step,
)
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.runtime_context import get_parallel

from sgl_nvidia_mega.common.spec import (
    API_VERSION,
    NvidiaMegakernelSpec,
    NvidiaRequirements,
)

from .low_latency_gemm import Ernie5_5LowLatencyGemm
from .serving import ARCHITECTURE as ARCHITECTURE
from .sm103 import MAX_PUSH_BLOCKS

MAX_ROWS = Ernie5_5LowLatencyGemm.MAX_TOKENS
SGLANG_READS = {
    "kernels/plugin_kernels/megakernel/spec.py": (
        "BuildContext",
        "Numerics",
        "NumericsKind",
        "TOLERANCE",
        "Step",
        "api_version",
        "binding",
        "build",
        "config_disable_reasons",
        "device_targets",
        "max_rows",
        "model_disable_reasons",
        "numerics",
        "requires",
    ),
    "srt/arg_groups/fields/*.py": (
        "attn_cp_size",
        "attn_dp_size",
        "disable_custom_all_reduce",
        "ep_size",
        "fp8_gemm_runner_backend",
        "moe_a2a_backend",
        "moe_dp_size",
        "speculative_algorithm",
        "speculative_dspark_block_size",
        "speculative_num_draft_tokens",
        "tp_size",
    ),
    "srt/environ.py": ("SGLANG_DSV4_KV_LAYOUT",),
    "srt/model_executor/runner_utils/capture_mode.py": ("get_is_capture_mode",),
    "srt/runtime_context.py": ("get_parallel", '"attn_tp_size"', '"moe_tp_size"'),
}

REQUIREMENTS = NvidiaRequirements(
    device_targets=frozenset({"sm_100", "sm_103"}),
    tp_sizes=frozenset({4}),
    dtypes=frozenset({"bfloat16"}),
    decode_graph_backends=frozenset({"full"}),
    resident_blocks=MAX_PUSH_BLOCKS,
    server_args={
        "attention_backend": frozenset({"ernie55"}),
        "kv_cache_dtype": frozenset({"fp8_e4m3"}),
        "page_size": frozenset({256}),
        # admitted here (SGLang refuses it by default); _config_disable_reasons names
        # the algorithms the decode serves
        "speculative_algorithm": frozenset(),
    },
    hf_config={
        "hidden_size": 4096,
        "n_routed_experts": 512,
        "moe_latent_size": 2048,
        "moe_intermediate_size": 2048,
        "n_shared_experts": 1,
        "num_attention_heads": 64,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
    },
    env={"SGLANG_DSV4_KV_LAYOUT": "v4"},
)

NUMERICS = Numerics(
    kind=NumericsKind.TOLERANCE,
    tolerances={"logits.abs": 2**-7},
)


def _model_layers(model: Any) -> tuple[Any, ...]:
    body = getattr(model, "model", None)
    if body is None:
        body = model if hasattr(model, "stages") else None
    if body is None:
        return ()
    decoder = getattr(body, "decoder", None)
    if decoder is not None:
        return (decoder,)
    return tuple(getattr(body, "layers", getattr(body, "stages", ())))


def _pp_arg_index(model: Any, *, is_draft: bool) -> Optional[int]:
    forward = getattr(model, "forward", None)
    if not callable(forward):
        return None if is_draft else 1
    params = list(inspect.signature(forward).parameters)
    if "pp_proxy_tensors" not in params:
        return None
    # SGLang's _Dispatch passes (input_ids, forward_batch, *args) to plan(),
    # omitting `positions`, so positional index into `args` shifts by 3.
    idx = params.index("pp_proxy_tensors") - 3
    return idx if idx >= 0 else None


def _config_disable_reasons(cfg: Any, hf_config: Any) -> list[str]:
    reasons = []
    if cfg.attn_cp_size != 1 or cfg.attn_dp_size != 1:
        reasons.append(
            "ERNIE 5.5 low-latency decode requires attention TP without DP or CP"
        )
    attn_tp = cfg.tp_size // cfg.attn_dp_size // cfg.attn_cp_size
    moe_tp = cfg.tp_size // cfg.ep_size // cfg.moe_dp_size
    if attn_tp != 4:
        reasons.append(
            f"ERNIE 5.5 low-latency decode requires effective attention TP4, got {attn_tp}"
        )
    if moe_tp != 4:
        reasons.append(
            f"ERNIE 5.5 low-latency decode requires effective MoE TP4, got {moe_tp}"
        )
    if getattr(cfg, "disable_custom_all_reduce", False):
        reasons.append(
            "ERNIE 5.5 low-latency decode requires custom all-reduce v2 (drop --disable-custom-all-reduce)"
        )
    if getattr(cfg, "fp8_gemm_runner_backend", "auto") == "flashinfer_trtllm":
        reasons.append(
            "ERNIE 5.5 low-latency decode is incompatible with --fp8-gemm-backend flashinfer_trtllm"
        )
    if getattr(cfg, "moe_a2a_backend", "none") not in (None, "none"):
        reasons.append(
            f"ERNIE 5.5 low-latency decode requires --moe-a2a-backend none, got {cfg.moe_a2a_backend!r}"
        )
    if cfg.speculative_algorithm not in (None, "DSPARK", "EAGLE", "NEXTN"):
        reasons.append(
            "ERNIE 5.5 low-latency decode supports DSPARK, EAGLE, NEXTN or no speculation"
        )
    dspark_block = getattr(cfg, "speculative_dspark_block_size", None)
    if (
        cfg.speculative_algorithm == "DSPARK"
        and dspark_block is not None
        and dspark_block + 1 > MAX_ROWS
    ):
        reasons.append(
            f"ERNIE 5.5 low-latency decode supports at most {MAX_ROWS} rows per step, "
            f"got DSPARK block size {dspark_block} ({dspark_block + 1} rows)"
        )
    draft_tokens = getattr(cfg, "speculative_num_draft_tokens", None)
    if draft_tokens is not None and draft_tokens > MAX_ROWS:
        reasons.append(
            f"ERNIE 5.5 low-latency decode supports at most {MAX_ROWS} rows per step, "
            f"got speculative_num_draft_tokens={draft_tokens}"
        )
    if hf_config is not None:
        q_lora_rank = getattr(hf_config, "q_lora_rank", None)
        if q_lora_rank is not None and (
            q_lora_rank <= 0 or q_lora_rank > 2048 or q_lora_rank % 256 != 0
        ):
            reasons.append(
                f"ERNIE 5.5 low-latency HCA requires q_lora_rank in (0, 2048] divisible by 256, got {q_lora_rank}"
            )
        hc_mult = getattr(hf_config, "hc_mult", None)
        if hc_mult is not None and hc_mult not in (2, 4):
            reasons.append(
                f"ERNIE 5.5 low-latency mHC requires hc_mult in (2, 4), got {hc_mult}"
            )
        topk = getattr(hf_config, "num_experts_per_tok", None)
        if topk is not None and not (1 <= topk <= 10):
            reasons.append(
                f"ERNIE 5.5 low-latency MoE requires 1 <= num_experts_per_tok <= 10, got {topk}"
            )
        qcfg = getattr(hf_config, "quantization_config", None)
        if (
            not isinstance(qcfg, dict)
            or qcfg.get("quant_method") != "fp8"
            or qcfg.get("expert_dtype") != "mxfp4"
        ):
            reasons.append(
                "ERNIE 5.5 low-latency decode requires an FP8 checkpoint with MXFP4 routed experts"
            )
    return reasons


def _model_disable_reasons(model: Any, hf_config: Any) -> list[str]:
    body = getattr(model, "model", None)
    if body is None:
        body = model if hasattr(model, "stages") else None
    if body is None:
        return ["ERNIE 5.5 model has no transformer body"]
    if (
        getattr(model, "uses_own_vocab_modules", True)
        and getattr(model, "lm_head", None) is None
    ):
        return ["ERNIE 5.5 model has no language-model head"]
    parallel = get_parallel()
    if parallel.attn_tp_size != 4 or parallel.moe_tp_size != 4:
        return ["ERNIE 5.5 low-latency decode requires attention TP4 and MoE TP4"]
    decoder = getattr(body, "decoder", None)
    if decoder is None and getattr(body, "mhc_chain", None) is None:
        return ["ERNIE 5.5 model has no migrated mHC chain"]
    layers = _model_layers(model)
    moe_layers = [
        getattr(layer, "mlp", None)
        for layer in layers
        if hasattr(getattr(layer, "mlp", None), "experts")
    ]
    runtimes = [getattr(mlp, "_low_latency_moe", None) for mlp in moe_layers]
    if not runtimes or not all(runtime is not None for runtime in runtimes):
        return ["ERNIE 5.5 model has no migrated low-latency MoE layers"]
    if not all(runtime.prepared for runtime in runtimes):
        return ["ERNIE 5.5 low-latency MoE weights are not prepared"]
    attn_layers = [
        getattr(layer, "self_attn", None)
        for layer in layers
        if hasattr(getattr(layer, "self_attn", None), "_max_tokens")
    ]
    if attn_layers and not all(attn._max_tokens > 0 for attn in attn_layers):
        return ["ERNIE 5.5 low-latency attention fell back to the stock path"]
    return []


class BuiltErnie55:
    speculative_runtime_hooks = None
    draft_sampler = None
    draft_loop = None
    draft_extend = None
    begin_draft_round = None
    graph_variants = None

    def __init__(
        self,
        widths: tuple[int, ...],
        *,
        is_draft: bool = False,
        pp_arg_index: Optional[int] = 1,
        deadline_s: float = 60.0,
    ):
        self.widths = tuple(sorted(widths))
        self.is_draft = is_draft
        self.pp_arg_index = pp_arg_index
        self.deadline_s = float(deadline_s)

    def summary(self) -> str:
        return f"ERNIE 5.5 low-latency model path, rows {list(self.widths)}"

    def plan(
        self, input_ids: Any, forward_batch: Any, *args: Any, **kwargs: Any
    ) -> Step | None:
        if not get_is_capture_mode():
            return None
        pp_proxy = kwargs.get("pp_proxy_tensors")
        if (
            pp_proxy is None
            and self.pp_arg_index is not None
            and len(args) > self.pp_arg_index
        ):
            pp_proxy = args[self.pp_arg_index]
        if pp_proxy is not None:
            return None
        mode = forward_batch.forward_mode
        if not (mode.is_decode() or mode.is_target_verify()):
            return None
        rows = int(input_ids.shape[0])
        covered = rows in self.widths or (self.is_draft and 1 <= rows <= MAX_ROWS)
        return (
            Step(
                mode="target_verify" if mode.is_target_verify() else "decode", rows=rows
            )
            if covered
            else None
        )

    def forward(self, step: Step, original: Callable, *args: Any, **kwargs: Any) -> Any:
        covered = step.rows in self.widths or (
            self.is_draft and 1 <= step.rows <= MAX_ROWS
        )
        if step.mode not in ("decode", "target_verify") or not covered:
            raise RuntimeError(f"unsupported ERNIE 5.5 megakernel step: {step}")
        return original(*args, **kwargs)


def _build(model: Any, hf_config: Any, context: BuildContext) -> BuiltErnie55:
    widths = tuple(width for width in context.widths if 1 <= width <= MAX_ROWS)
    if not widths:
        raise ValueError(f"ERNIE 5.5 found no supported row width in {context.widths}")
    if context.binding is None:
        raise ValueError("ERNIE 5.5 requires an SGLang runtime binding")
    if not math.isfinite(context.deadline_s) or context.deadline_s <= 0:
        raise ValueError(
            f"ERNIE 5.5 requires a positive finite wait deadline, got {context.deadline_s}"
        )
    for layer in _model_layers(model):
        set_deadline = getattr(
            getattr(layer, "self_attn", None), "set_wait_deadline", None
        )
        if callable(set_deadline):
            set_deadline(context.deadline_s)
    is_draft = hasattr(getattr(model, "model", None), "decoder") or not getattr(
        model, "uses_own_vocab_modules", True
    )
    return BuiltErnie55(
        widths,
        is_draft=is_draft,
        pp_arg_index=_pp_arg_index(model, is_draft=is_draft),
        deadline_s=context.deadline_s,
    )


SPEC = NvidiaMegakernelSpec(
    name="ERNIE 5.5 Flash low-latency decode",
    requires=REQUIREMENTS,
    numerics=NUMERICS,
    max_rows=MAX_ROWS,
    build=_build,
    api_version=API_VERSION,
    config_disable_reasons=_config_disable_reasons,
    model_disable_reasons=_model_disable_reasons,
)
