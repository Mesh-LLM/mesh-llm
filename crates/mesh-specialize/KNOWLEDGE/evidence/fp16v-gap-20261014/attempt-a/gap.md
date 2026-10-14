# FP16 V prompt-attention gap

Three fresh full-model processes per side, alternating AB/BA. Ours built-in full-prompt warmup excluded; NInfer receives identical wiki-32k twice and only second-request prompt attention retained. Median of three process per-launch medians, CUDA GPU activity durations from nsys, 2048-row chunks, capacity 40960, BF16 KV, speculation off, GPU0 only.

| Side | Kernel name | Launches | Median us | ours/NInfer |
|---|---|---:|---:|---:|
| ours | `attention_prompt_bf16_pipelined` | 768 | 6058.093 | 1.38511 |
| ninfer | `void ninfer::ops::detail::bf16_kv_tiled_mma_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Bf16KvTiledMmaSchedule<(int)64, (int)64, (int)1>, ninfer::ops::PagedKVBatchMetadata<(bool)0>>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __half *, T3, const int *, float, __nv_bfloat16 *, int)` | 768 | 4373.720 | 1.38511 |

Verdict: gap > 5%.
Recommendation: proceed with a dual-V prompt-only opt-in experiment.

Conversion instruction share: not measured. Stall-sample share: not measured. NCU was denied GPU0 performance-counter access with ERR_NVGPUCTRPERM.
NCU status: UNAVAILABLE; rc=1. ERR_NVGPUCTRPERM
Per-PC executed SASS instruction counters and sampled warp-stall counters on last four attention launches of timed 32767-token prompt. V-load/conversion PCs must be identified by register/data-flow provenance, not opcode alone. These counter fractions are not elapsed-time fractions.

## Limits
- Median spans growing attention contexts; launch-by-chunk data retained.
- NInfer prompt-token count checked at 32767; token IDs originate from matched no-thinking tokenizer/template fixture.
- NInfer HEAD pin read directly without git operations; binary SHA recorded, no rebuild performed.
- SASS instruction and stall-sample fractions do not measure a causal elapsed-time percentage.

## NInfer V storage

NInfer stores V as FP16 even with `--kv-dtype bf16`. It converts BF16 V once during append at `src/ops/kv_cache/append/kernel.cuh:96`, then stores the FP16 vector at line 102. The measured kernel accepts `const __half* cache_v` at `src/ops/softmax_attention/dense/causal_cache/bf16/tiled_mma.cuh:16` and uses FP16 shared V at line 35.

A repeatable 38.51% prompt-attention kernel gap justifies a bounded opt-in experiment, but missing NCU counters leave conversion causality unmeasured. Do not promote FP16 V from this timing alone.

Raw nsys reports and SQLite exports remain in this receipt directory. SHA-256 and byte sizes are in `raw-reports.json`. NCU generated no usable report; its command, rc=1, and permission error are retained. The failed filter attempt is preserved in sibling `fp16v-gap-a-attempt1/`.
