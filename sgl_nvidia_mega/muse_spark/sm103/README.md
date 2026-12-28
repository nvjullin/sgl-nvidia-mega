# Muse Spark on SM103 (GB300): verify_mk

`verify_mk` runs TensorRT-LLM's Muse Spark decode megakernel on SGLang's one-request DFlash verify step: target layers 1-60 at TP8 = EP8, with FP8 KV pages of 128 slots and 8 draft tokens. Select the TP8 provider with `MUSE_VR_VERIFY_MK=1` and launch SGLang with `--enable-megakernel`. The environment variable alone no longer installs the kernel. The shared registry checks the device target (`sm_103`) and launch settings. The worker checks the GPU, parallelism, KV cache, draft width, conflicting components and loaded model.

The provider builds its weight packs and tap buffer before KV sizing, then binds the layer instances in `prepare` once the ranks agree. Only the one-request verify graph and its warm-ups run the kernel. A planned forward that fails to finish layers 1–60 aborts capture. Eager execution, prefill and other batch shapes keep SGLang's own layers.

| Directory | What |
|---|---|
| `trtllm_ab93b78/` | TensorRT-LLM's megakernel and replicated-experts host code, built for sm_103a. Copied from NVIDIA/TensorRT-LLM ab93b785a476f01d2f1e1907c930780fc6d7832e, `tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open/muse_spark_open_816b_a42b_nvfp4__sm_107__tep/kernels/{megakernel,replicated_experts}/` (Apache License 2.0, `trtllm_ab93b78/LICENSE.tensorrt_llm`) |
| `verify_mk/` | the host runner: the provider lifecycle, TensorRT-LLM-shaped views of SGLang's decoder layers, the cross-GPU workspaces on SGLang's TP group, SGLang's KV buffers as the kernel's TMA maps (its module docstring describes the steps) |

## The TensorRT-LLM copy

The copy holds 35 of the 39 source files; the four that `verify_mk` never imports are left out (`megakernel/check.py`, `replicated_experts/hot_census.py`, `hot_replicas.py` and `ring_buddy.py`). Each file's header names its TensorRT-LLM path and commit. Files are kept as received except the ten below, whose header says "Modified by NVIDIA" and what changed; the changed blocks are marked `verify_mk`. `megakernel/fold.py` is new. pre-commit skips the directory, so the files stay as received; `test_vendored_files_name_their_origin` checks the headers.

- SGLang's KV cache (`MSO_MK_SG_KV=1`, the served `…_sg_s4` build mode; `msoMegakernel.cu`, `stages/attnHalf.cuh`, `stages/fullAttention.cuh`, `library.py`): the attention stages load their K / V pages through TMA maps over SGLang's paged FP8 pool (separate K and V buffers, pages of 128 slots, one int32 page table per pool, the full layers' V as per-head boxes) and append the step's rows at the slots of SGLang's page table. The default build (`MSO_MK_SG_KV=0`) reads TensorRT-LLM's pool, unchanged.
- GB300 (sm_103a) as a second build target (`library.arch_target`, `library.ARCH_DEFINES["103a"]`): one CTA per SM of its 152 (`MSO_MK_CTAS=152`), with TensorRT-LLM's 212 QKV runs kept (`MSO_MK_QKV_RUNS=212` in `msoMegakernel.cu` and `stages/attnHalf.cuh`: a run's weights fit the QKV run region, so some CTAs run two). `serving.refusals` takes sm_103. The sm_107a build is TensorRT-LLM's, unchanged.
- Every launch is planned for 212 CTAs, as TensorRT-LLM plans it, and folded onto the build's CTAs by `fold.fit` with the same units and tiles (`layer_mk.py`, `attn_half.py`, `full_half.py`, `qkv.py`; `schedule.Tables` keeps the placement inputs the fold reuses). In a whole layer's sliding-window launch, the second o_proj unit of a host CTA moves to a free attention CTA, so no CTA of that launch runs two. On sm_107a the plans are TensorRT-LLM's, unchanged. `test/unit/test_muse_spark_sm103_verify_mk_fold.py` checks the fold of the served build's plans on the CPU.
- Outside TensorRT-LLM the watchdog record is pinned host memory (`library.py`, `prefer_pinned`).

## The SGLang contract

The kernel computes layers 1-60 in place of SGLang's code for them and reads SGLang's KV pool through the trtllm_mha backend's verify-graph metadata. `verify_mk/__init__.py` lists that SGLang code in `SGLANG_MIRRORS` (the Muse Spark decoder layer, attention, router, MoE and model forward; the RMS norm and the norm-preserving residual; the NVFP4 experts' input, finalize and weight layout; the backend's verify-graph metadata, page tables and cache locations) and the server arguments it reads in `SGLANG_READS`. `test/unit/test_contract.py` checks both against SGLang. When a digest fails, check the kernel against the SGLang change before you update the digest.
