# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DSpark target-verify and draft graph runners.

SGLang captures and replays both graphs with its ``DecodeCudaGraphRunner``. These
subclasses add what only the megakernel round needs: the target's metadata prep
through a glue graph (staged beside the draft for the early variants) and its
accept/commit epilogue, the draft's forked metadata prep and deferred KV stores.
The runtime hands SGLang one bound class of each (``bind``); their graphs replay
only inside its round.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from functools import partial

import torch
from sglang.srt.environ import envs
from sglang.srt.layers.attention.graph_variants import Dsv41CandidateGraphVariants
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
    build_replay_fb_view,
)
from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph
from sglang.srt.model_executor.runner_utils.capture_mode import (
    _set_capture_attention_variant,
    get_capture_attention_variant,
)
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyMode,
    read_ragged_verify_mode,
)

from sgl_nvidia_mega.deepseek_v41.dspark.early_verify_metadata import (
    STAGED_SLOTS,
    VerifyInputSources,
)
from sgl_nvidia_mega.deepseek_v41.dspark.forked_metadata_prep import MetadataPrepFork

logger = logging.getLogger(__name__)
EARLY_VARIANTS = frozenset({"candidate_unfiltered", "candidate_filtered"})


def bind(runner_cls, **stores):
    """The class SGLang instantiates for one runtime: ``runner_cls`` with that
    runtime's round and stores as class members."""
    # Without it the class reports the module that called type(): abc.
    return type(
        runner_cls.__name__,
        (runner_cls,),
        {"__module__": runner_cls.__module__, **stores},
    )


class RoundGate:
    """Whether the runtime's round is running, and which one."""

    def __init__(self):
        self.open = False
        self.id = 0


@contextmanager
def _attention_variant_during_prep(attention_variant):
    before = get_capture_attention_variant()
    _set_capture_attention_variant(attention_variant)
    try:
        yield
    finally:
        _set_capture_attention_variant(before)


def target_metadata_refusal(runner) -> str:
    """Why the target's replay prep stays SGLang's: the static verify prep reads the
    runner's slots and the backend's own buffers only where none of these hold."""
    from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend

    backend = runner.attn_backend
    if not isinstance(backend, DeepseekV4AttnBackend):
        return "the backend offers no static verify metadata builder"
    for bad, why in (
        (backend.is_draft_runner, "a draft runner"),
        (backend.needs_cpu_seq_lens, "host sequence lengths"),
        (backend.trtllm_attn, "trtllm-gen attention"),
        (backend.online_c128_mtp.enabled(), "online c128 MTP"),
        (read_ragged_verify_mode() is not RaggedVerifyMode.STATIC, "ragged verify"),
        (backend.token_to_kv_pool.request_window is not None, "a request window"),
        (get_parallel().attn_cp_size != 1, "context parallelism"),
        (runner.model_runner.lora_manager is not None, "LoRA"),
        (runner.enable_two_batch_overlap, "two-batch overlap"),
    ):
        if bad:
            return why
    return ""


def _replan_topk_in_graph(metadata) -> None:
    from sglang.kernels.ops.attention.dsv4 import plan_topk_v2

    for indexer in (
        metadata.indexer_metadata,
        metadata.c1_indexer_metadata,
        metadata.c2_indexer_metadata,
    ):
        if indexer is not None and indexer.use_topk_v2:
            plan_topk_v2(indexer.compressed_seq_lens, out=indexer.topk_metadata)


class _RoundRunner(DecodeCudaGraphRunner):
    """A runner whose graphs replay only inside the runtime's round, once each."""

    gate: RoundGate  # bound by the runtime

    def __init__(self, model_runner, **kwargs):
        # Set before the parent's __init__, which captures the graphs.
        self._replayed_round = 0
        self._captured_hidden: set[int] = set()
        super().__init__(model_runner, **kwargs)

    def can_run_graph(self, forward_batch):
        # A round SGLang runs itself has no use for these graphs' tails.
        return self.gate.open and super().can_run_graph(forward_batch)

    def _run_capture_tail_hooks(self, out, forward_batch, num_tokens: int) -> None:
        super()._run_capture_tail_hooks(out, forward_batch, num_tokens)
        if self.device_module.is_current_stream_capturing():
            self._captured_hidden.add(out.hidden_states.data_ptr())

    def execute(self, forward_batch, pp_proxy_tensors=None):
        if not self.gate.open or self._replayed_round == self.gate.id:
            raise RuntimeError(
                "a DSpark megakernel graph replays once, inside the runtime's round"
            )
        self._replayed_round = self.gate.id
        return super().execute(forward_batch, pp_proxy_tensors)

    def _process_output_after_replay(self, output, forward_batch):
        # The round reads the buffers the captured tail wrote beside this output.
        if output.hidden_states.data_ptr() not in self._captured_hidden:
            raise RuntimeError("a DSpark replay returned an output no capture recorded")
        return super()._process_output_after_replay(output, forward_batch)


class _MetadataBuilder:
    """What the glue graph captures and snapshots in place of the attention backend:
    the early variants' full verify metadata, otherwise the backend's own prep."""

    attn_backend_list = None
    requires_eager_metadata = False

    def __init__(self, runner):
        self._runner = runner
        self.forward_metadata = None

    def requires_eager_metadata_for(self, forward_mode) -> bool:
        # SGLang's MetadataGlueGraph.run asks this of every backend it is handed
        return self.requires_eager_metadata

    def init_forward_metadata_out_graph(self, fb):
        runner = self._runner
        backend = runner.attn_backend
        if runner._stages_early and get_capture_attention_variant() in EARLY_VARIANTS:
            raw = backend.init_forward_metadata_target_verify(
                max_seq_len=backend.max_kv_len,
                req_pool_indices=fb.req_pool_indices,
                seq_lens=fb.seq_lens,
                seq_lens_cpu=fb.seq_lens_cpu,
                out_cache_loc=fb.out_cache_loc,
                use_prefill_cuda_graph=True,
            )
            runner._install_early_verify_metadata(raw, fb.out_cache_loc)
        else:
            backend.init_forward_metadata_out_graph(fb)
        self.forward_metadata = backend.forward_metadata


class TargetGraphRunner(_RoundRunner):
    """The static target-verify graphs."""

    epilogue = None  # VerifyEpilogue: the accept/commit tail of every graph
    accept_graph = None  # DsparkSamplingAcceptGraph: regions over the graphs' IO
    early = None  # EarlyVerifyMetadata, or None: nothing is staged beside the draft

    def __init__(self, model_runner, **kwargs):
        # A recapture: drop what the previous runner's graphs left in the stores.
        self.accept_graph.release_static_io()
        if self.early is not None:
            self.early.discard()
        self._glues = self._stages_early = self._took_staged = False
        # As in SGLang: a failed glue capture fails in CI and runs the prep eagerly
        # while serving.
        self._glue = MetadataGlueGraph(
            model_runner.device, strict=envs.SGLANG_IS_IN_CI.get()
        )
        self._builder = _MetadataBuilder(self)
        # Per batch size: the metadata its early variants' graphs were captured with.
        self._early_metadata: dict = {}
        super().__init__(model_runner, **kwargs)

    def _private_input_slots(self) -> frozenset:
        # The early verify metadata writes these slots beside the draft graph.
        return STAGED_SLOTS

    def capture(self) -> None:
        refusal = target_metadata_refusal(self)
        if refusal:
            logger.info("DSpark target metadata stays stock: %s", refusal)
        self._glues = not refusal
        self._stages_early = (
            self._glues
            and self.early is not None
            and isinstance(self.attention_graph_variants, Dsv41CandidateGraphVariants)
        )
        super().capture()

    def _init_capture_attn_metadata(self, attn_backend, forward_batch) -> None:
        if self._stages_early and get_capture_attention_variant() in EARLY_VARIANTS:
            self._builder.init_forward_metadata_out_graph(forward_batch)
        else:
            super()._init_capture_attn_metadata(attn_backend, forward_batch)

    def _run_in_graph_metadata_prep(self, attn_backend, forward_batch) -> None:
        if not (
            self._stages_early and get_capture_attention_variant() in EARLY_VARIANTS
        ):
            return super()._run_in_graph_metadata_prep(attn_backend, forward_batch)
        # Every forward reads the captured metadata: the backend's post-warmup hook
        # puts back the raw metadata of an earlier capture. The replay prep built it
        # in full except the indexer top-k plans, which the graph records.
        metadata = self._early_metadata[forward_batch.seq_lens.shape[0]]
        attn_backend.forward_metadata = metadata
        attn_backend.tail_forward_metadata = None
        _replan_topk_in_graph(metadata)
        self._record_in_graph_metadata_prep_done()

    def _run_capture_tail_hooks(self, out, forward_batch, num_tokens: int) -> None:
        super()._run_capture_tail_hooks(out, forward_batch, num_tokens)
        self.epilogue.capture_hook(self, out, forward_batch, num_tokens)

    def _install_early_verify_metadata(self, raw_metadata, out_cache_loc) -> None:
        """Build what ``init_forward_metadata_in_graph`` records for target verify and
        copy it into the metadata the early variants' graphs were captured with."""
        backend = self.attn_backend
        # Graph-backed, like the in-graph build it replaces.
        metadata = backend.make_forward_metadata_from_raw_verify(
            raw_metadata=raw_metadata,
            online_c128_state_slot_offset=backend.online_c128_mtp.state_slot_offset(),
            graph_backed=True,
        )
        # The full build leaves the SWA write locations to the in-graph op it replaces.
        pool = backend.token_to_kv_pool
        swa_out_cache_loc = (
            pool.translate_loc_from_full_to_swa(out_cache_loc).to(torch.int32)
            if pool.request_window is None and pool.swa_req_ring_size is None
            else None
        )
        bs = out_cache_loc.shape[0] // self.captured_req_width
        captured = self._early_metadata.get(bs)
        if captured is None:
            metadata.core_attn_metadata.swa_out_cache_loc = swa_out_cache_loc
            captured = self._early_metadata[bs] = metadata
        else:
            # copy_ assigns swa_out_cache_loc; the graphs read the captured tensor.
            captured_swa = captured.core_attn_metadata.swa_out_cache_loc
            captured.copy_(metadata)
            if captured_swa is not None:
                captured_swa.copy_(swa_out_cache_loc)
            captured.core_attn_metadata.swa_out_cache_loc = captured_swa
        backend.forward_metadata = captured
        backend.tail_forward_metadata = None

    def _glue_key(self, bs: int, actual_mode: str, attention_variant) -> tuple:
        key = super()._glue_key(bs, actual_mode, attention_variant)
        if not self._stages_early:
            return key
        # The variant picks the prep's branch; every early variant installs the same
        # metadata, so they share one glue graph.
        if attention_variant in EARLY_VARIANTS:
            return key + ("early",)
        return key + (attention_variant,)

    def stage_verify_metadata_early(
        self,
        *,
        seq_lens,
        req_pool_indices,
        out_cache_loc,
        positions,
        max_seq_len,
        after,
    ) -> bool:
        """After the draft launch, stage the verify inputs and glue replay on a side
        stream waiting on ``after``; False when this batch cannot be staged."""
        if not self._stages_early:
            return False
        bs = seq_lens.shape[0]
        num_tokens = bs * self.captured_req_width
        variant = self.attention_graph_variants.select_for_max_seq_len(max_seq_len)
        key = self._glue_key(bs, str(ForwardMode.TARGET_VERIFY), variant)
        if (
            bs not in self.capture_bs
            or variant not in EARLY_VARIANTS
            or positions.shape[0] != num_tokens
            or out_cache_loc is None
            or out_cache_loc.shape[0] != num_tokens
            or not self._glue.is_captured(key)
        ):
            self.early.discard()
            return False
        self.early.stage(
            glue=self._glue,
            key=key,
            registry=self.buffer_registry,
            sources=VerifyInputSources(
                positions=positions,
                out_cache_loc=out_cache_loc,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
            ),
            after=after,
        )
        return True

    def _take_staged_inputs(
        self, forward_batch, *, raw_bs: int, bs: int, is_ragged: bool, glue_key: tuple
    ) -> frozenset:
        if not self._stages_early:
            return frozenset()
        if is_ragged or raw_bs != bs or not self._glue.is_captured(glue_key):
            self.early.discard()
            self._took_staged = False
        else:
            self._took_staged = self.early.take(
                key=glue_key, forward_batch=forward_batch
            )
        return STAGED_SLOTS if self._took_staged else frozenset()

    def _init_replay_attn_metadata(
        self,
        forward_batch,
        *,
        raw_bs: int,
        bs: int,
        num_tokens: int,
        glue_key: tuple,
        attention_variant,
    ) -> None:
        if not self._glues:
            return super()._init_replay_attn_metadata(
                forward_batch,
                raw_bs=raw_bs,
                bs=bs,
                num_tokens=num_tokens,
                glue_key=glue_key,
                attention_variant=attention_variant,
            )
        staged = self._took_staged
        if staged:
            # The side stream already replayed the glue graph for this step's inputs.
            self._glue.reinstall(glue_key)
        elif self._glue.is_captured(glue_key):
            self._glue.replay(glue_key)
        else:
            fb_view = build_replay_fb_view(
                forward_batch=forward_batch,
                buffers=self.buffers,
                bs=bs,
                raw_bs=raw_bs,
                num_tokens=num_tokens,
                global_num_tokens_cpu=self._global_num_tokens_for_graph(num_tokens),
                seq_len_fill_value=self.seq_len_fill_value,
                capture_forward_mode=self.capture_forward_mode,
                is_encoder_decoder=self.is_encoder_decoder,
            )
            if fb_view.out_cache_loc is not None:
                # The glue graph reads its inputs by address: the registry slot
                # fill_from just wrote, not the step's own tensor.
                fb_view.out_cache_loc = self.buffers.out_cache_loc[:num_tokens]
            with _attention_variant_during_prep(attention_variant):
                if self._glue.disabled:
                    # A capture failed while serving: the prep stays eager.
                    self._builder.init_forward_metadata_out_graph(fb_view)
                else:
                    self._glue.run(self._builder, fb_view, glue_key)
        self.attn_backend.forward_metadata = self._builder.forward_metadata
        self.attn_backend.tail_forward_metadata = None
        if self._stages_early:
            self.early.count_variant(attention_variant, taken=staged)


class DraftGraphRunner(_RoundRunner):
    """The draft graphs: the deferred draft KV stores forked at their head, and the
    metadata prep on a side stream where the megakernel's draft forward joins both."""

    built = None  # the draft megakernel, or None: the draft forward is SGLang's
    deferred = None  # DeferredDraftKVStore, or None

    def __init__(self, model_runner, **kwargs):
        self._fork = None
        # Whether the megakernel's draft forward can wait for work forked here.
        self._joins = self.built is not None and self.built.can_join_before_kv_write
        super().__init__(model_runner, **kwargs)
        if self.deferred is not None:
            # Warmups and captures staged rows of placeholder inputs.
            self.deferred.disarm()

    def capture(self) -> None:
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            DeepseekV4AttnBackend,
        )
        from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
            is_unified_kv_triton,
        )

        if (
            self._joins
            # Its KV store-location reads are where the forked prep joins.
            and isinstance(self.attn_backend, DeepseekV4AttnBackend)
            # The unified-KV store location is not a join point.
            and not is_unified_kv_triton()
            and not get_exec().graph.debug_cuda_graph
            and not self.enable_torch_compile
            and not self.enable_two_batch_overlap
            and self.model_runner.lora_manager is None
        ):
            self._fork = MetadataPrepFork(device=self.device)
            self.built.dspark_metadata_join = self._fork.join
        super().capture()

    def _run_in_graph_metadata_prep(self, attn_backend, forward_batch) -> None:
        prep = partial(super()._run_in_graph_metadata_prep, attn_backend, forward_batch)
        joins = self._joins and forward_batch.input_ids.numel() in self.built.widths
        if self.deferred is not None:
            self.deferred.capture_head_hook(self, forward_batch)
        if joins and self._fork is not None:
            return self._fork.fork(prep)
        prep()
        if not joins and self.deferred is not None:
            # SGLang's draft forward has no join point: the stores overlap the prep only.
            self.deferred.join()

    def _run_capture_tail_hooks(self, out, forward_batch, num_tokens: int) -> None:
        if self._fork is not None and self._fork.join():
            raise RuntimeError(
                "the draft forward never joined its forked metadata prep"
            )
        super()._run_capture_tail_hooks(out, forward_batch, num_tokens)


SGLANG_READS = {
    "kernels/ops/attention/dsv4/__init__.py": ("plan_topk_v2",),
    "srt/arg_groups/fields/*.py": ("attn_cp_size", "debug_cuda_graph"),
    "srt/environ.py": ("SGLANG_IS_IN_CI", "envs"),
    "srt/kernel_plugins/megakernel/binding.py+srt/kernel_plugins/megakernel/views.py|srt/kernel_plugins/nvidia/binding.py": (
        "request_window",
    ),
    "srt/layers/attention/base_attn_backend.py": (
        "attn_backend_list",
        "requires_eager_metadata",
        "requires_eager_metadata_for",
    ),
    "srt/layers/attention/deepseek_v4_backend.py": (
        "DeepseekV4AttnBackend",
        "c1_indexer_metadata",
        "c2_indexer_metadata",
        "copy_",
        "core_attn_metadata",
        "forward_metadata",
        "indexer_metadata",
        "init_forward_metadata_out_graph",
        "init_forward_metadata_target_verify",
        "is_draft_runner",
        "make_forward_metadata_from_raw_verify",
        "max_kv_len",
        "needs_cpu_seq_lens",
        "online_c128_mtp",
        "swa_out_cache_loc",
        "tail_forward_metadata",
        "token_to_kv_pool",
        "trtllm_attn",
    ),
    "srt/layers/attention/dsv4/metadata.py": (
        "compressed_seq_lens",
        "topk_metadata",
        "use_topk_v2",
    ),
    "srt/layers/attention/dsv4/online_c128_mtp.py": ("enabled", "state_slot_offset"),
    "srt/layers/attention/dsv4/unified_kv_gate.py": ("is_unified_kv_triton",),
    "srt/layers/attention/graph_variants.py": (
        "Dsv41CandidateGraphVariants",
        "select_for_max_seq_len",
    ),
    "srt/layers/logits_processor.py": ("hidden_states",),
    "srt/mem_cache/base_swa_memory_pool.py": (
        "swa_req_ring_size",
        "translate_loc_from_full_to_swa",
    ),
    "srt/model_executor/forward_batch_info.py": (
        "input_ids",
        "out_cache_loc",
        "req_pool_indices",
        "seq_lens",
        "seq_lens_cpu",
    ),
    "srt/model_executor/forward_mode.py": ("ForwardMode", "TARGET_VERIFY"),
    "srt/model_executor/model_runner.py": ("device", "lora_manager"),
    "srt/model_executor/runner/base_runner.py": ("device_module",),
    "srt/model_executor/runner/decode_cuda_graph_runner.py": (
        "DecodeCudaGraphRunner",
        "_glue_key(attention_variant)",
        "_global_num_tokens_for_graph",
        "_init_capture_attn_metadata(forward_batch)",
        "_init_replay_attn_metadata(attention_variant)",
        "_private_input_slots",
        "_process_output_after_replay(forward_batch)",
        "_record_in_graph_metadata_prep_done",
        "_run_capture_tail_hooks(num_tokens)",
        "_run_in_graph_metadata_prep(forward_batch)",
        "_take_staged_inputs(glue_key)",
        "attention_graph_variants",
        "attn_backend",
        "buffer_registry",
        "buffers",
        "build_replay_fb_view",
        "can_run_graph(forward_batch)",
        "capture",
        "capture_bs",
        "capture_forward_mode",
        "captured_req_width",
        "enable_torch_compile",
        "enable_two_batch_overlap",
        "execute(pp_proxy_tensors)",
        "is_encoder_decoder",
        "model_runner",
        "seq_len_fill_value",
    ),
    "srt/model_executor/runner/metadata_glue_graph.py": (
        "MetadataGlueGraph",
        "disabled",
        "forward_metadata",
        "is_captured",
        "reinstall",
        "replay",
        "run",
    ),
    "srt/model_executor/runner_utils/capture_mode.py": (
        "_set_capture_attention_variant",
        "get_capture_attention_variant",
    ),
    "srt/runtime_context.py": ("get_exec", "get_parallel"),
    "srt/speculative/dspark_components/dspark_verify.py": ("capture_hook",),
    "srt/speculative/ragged_verify.py": (
        "RaggedVerifyMode",
        "read_ragged_verify_mode",
        "STATIC",
    ),
}
