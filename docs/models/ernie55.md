# ERNIE 5.5 Flash (MXFP4)

| GPU | Tensor parallel | Coverage |
| --- | --- | --- |
| SM103; SM100 | 4 | Captured decode and target verify steps of up to 16 rows (DSPARK, EAGLE or NEXTN), and the DSpark and NextN draft steps of up to 16 rows |

Larger steps, prefill and extend run SGLang's standard path.

The ERNIE 5.5 Flash plugin (`sgl_nvidia_mega/ernie55`) runs the covered decode and verify steps on its low-latency kernels (`sm103/`) and on HALOps (`halops==0.2.0`).

## Requirements

- An SGLang with ERNIE 5.5's low-latency binding (`ernie55_low_latency_binding.py`); without it the spec refuses at startup
- `halops==0.2.0`
- 4 x SM103 or SM100 GPUs on one host
- BF16, an FP8 checkpoint with MXFP4 routed experts, TP4 with attention and MoE both at TP4 (DP, CP and EP off), custom all-reduce on, `--attention-backend ernie55`, and an FP8 E4M3 KV cache with page size 256
- Waits on another GPU carry SGLang's build deadline and trap when they expire, so no token from a failed step is returned, in the attention and combine kernels; the HALOps kernels (`mega_ll_moe`, `fused_all_reduce_mhc`) wait without one

## Launch

4 x SM103 with DSpark speculative decoding:

```bash
python -m sglang.launch_server \
  --model-path baidu/ERNIE-5.5-Flash-Preview \
  --tp-size 4 \
  --quantization fp8 \
  --bf16-gemm-backend torch \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path baidu/ERNIE-5.5-Flash-Preview \
  --speculative-dspark-block-size 5 \
  --max-running-requests 1 \
  --cuda-graph-max-bs-decode 1 \
  --mem-fraction-static 0.8 \
  --context-length 131072 \
  --trust-remote-code \
  --enable-megakernel
```

When `--enable-megakernel` is admitted for ERNIE 5.5 Flash, the plugin sets `SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=True` and `SGLANG_SPEC_TP_SYNC=rng` if left unset.

## What a covered step runs

Each covered step runs SGLang's forward with four parts of every layer on the plugin's low-latency kernels (`sgl_nvidia_mega/ernie55`); the rest of the step is SGLang's own code.

| Part | What it runs |
| --- | --- |
| Projections (`low_latency_gemm.py`) | The FP8 projections on HALOps' low-latency GEMM, cut into fine tiles with an emulated m16n8k32 MMA so that the SMs are filled at few rows, with swap-AB under 8 tokens. The routed experts read FP4 weights against FP8 activations |
| Attention (`low_latency_attention.py`, `sm103/`) | The compressor and the attention over the KV block that depends on it run on a side stream, and the combine kernel on the main stream picks their result up. The query's RMSNorm and RoPE are fused into the attention prologue, the post-mix runs ahead of the inverse RoPE, which is fused with the output projection's quantization, and the combine kernel writes the result to every rank |
| MoE (`low_latency_moe.py`) | HALOps' MegaLLMoE, one kernel per layer and rank: the router, the latent projections and the shared expert in parallel, the routed experts with dynamic task scheduling, and one all-reduce each in the latent and the hidden space, overlapped with the experts still running |
| mHC (`low_latency_mhc.py`) | HALOps' One-Pass mHC: the aggregation weights and the normalization scale in one all-reduce, fused with the cross-GPU reduction and the quantization; the Sinkhorn iterations run on a side stream |

The step's logits are within the tolerance `ernie55/spec.py` declares.

## Tests

The end-to-end tests (`test/e2e/ci_models.yaml` key `ernie55`, label `run-ci-sglang:ernie55`) run on 4 x SM103 against `baidu/ERNIE-5.5-Flash-Preview`, unless `SGLANG_NVIDIA_MEGAKERNEL_E2E_MODEL_PATH` names another checkpoint:

- `test_ernie55_acc.py`: paired greedy GSM8K and 13K passkey retrieval against native SGLang under real speculative acceptance.
- `test_ernie55_perf.py`: paired decode throughput against native SGLang via `benchmark/static_table.py` with fixed simulated acceptance on both arms.

`test/unit/test_ernie55_e2e_verdicts.py` checks the pair's rules on CPU.
