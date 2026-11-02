# Cold prefill gap, 2026-10-29

The established kernel mismatch with the largest remaining 8K opportunity is MTP draft prompt prefill: our five-row sliced-K Q8 FC/KV schedule versus NInfer's whole-chunk tiled Q8 GEMMs. Existing measurements put our draft phase near 29-30 ms, while the new NInfer trace spends only 6.05 ms in all four draft chunks combined. That suggests about 20-24 ms of opportunity, not the entire observed 193 ms TTFT gap.

The supplied TTFTs also contain a large length-independent component. The gaps are 142 ms at 2080 tokens and 193 ms at 8224. A two-point linear fit gives 124.73 ms fixed plus 8.301 us per input token. This is a diagnostic decomposition, not a measured allocation or synchronization cost. Neither attention nor the MTP FC discrepancy justifies claiming that fixed 125 ms is explained. Capture our current default stack before assigning it to a kernel. NInfer's prefill is eager too, so graph replay is not an explanation.

All new execution for this report was CPU-only, including read-only SQLite queries over SSH. No CUDA program, GPU inspection, GPU lock acquisition, build, git index operation, or commit was run. The capture script is written for the parent/operator and has not been executed.

## NInfer measured prefill

Source databases on Carrack:

`/data/parity4-evidence-20261025/ninfer-nsys-mtp4-8192-20261029/{bf16,fp8}.sqlite`

These are 8192 raw prompt tokens, four chunks of 2048, MTP4. Do not silently equate this input with the 8224-token chat-templated TTFT cell. The second `generate` NVTX range is the measured repetition; the first is warmup. Earlier `prefill.mtp_chunk` ranges during engine initialization are excluded.

NVTX spans are CPU enqueue spans, not GPU execution spans. Attribute kernels through `CUPTI_ACTIVITY_KIND_RUNTIME.correlationId = CUPTI_ACTIVITY_KIND_KERNEL.correlationId`, then resolve `demangledName` through `StringIds`. Direct containment of GPU timestamps in NVTX spans is wrong here: the CPU queues far ahead of the GPU. For BF16 the CPU ends the fourth MTP enqueue at 8.103986333 s while GPU prefill spans about 570 ms starting near 7.679 s.

Measured range starts, in trace nanoseconds:

| KV | Second generate start | Four MTP enqueue range ends |
| --- | ---: | --- |
| BF16 | 7679128713 | 7688079952, 7815765200, 7955735841, 8103986333 |
| FP8 | 6870390377 | 6881756871, 7012541869, 7154092694, 7300817346 |

Use those five boundaries to partition launches into chunks. Each chunk contains 48 GDN layers, 16 attention layers, 56 NVFP4 gate/up and 56 down launches. Assign kernels inside the four `prefill.mtp_chunk` enqueue ranges to MTP first, so its norms and Q8 projections are not counted twice. All table values are sums of GPU kernel durations in ms, not NVTX elapsed time. Attention includes the FP8 merge. Quantization includes FP8 and NVFP4 activation quantization. The gate and up are one fused SwiGLU launch and cannot be separated into independent timings.

### BF16 KV

| Family | Chunk 1 | Chunk 2 | Chunk 3 | Chunk 4 | Total ms | Launches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 gate + up + SwiGLU | 30.8662 | 31.7500 | 31.6294 | 31.4745 | 125.7201 | 224 |
| NVFP4 down + residual | 15.1797 | 16.0556 | 15.9901 | 16.2491 | 63.4745 | 224 |
| FP8 GEMMs + split-K reduction | 52.5534 | 54.3474 | 54.0999 | 53.8448 | 214.8455 | 832 |
| Attention | 5.6492 | 14.5379 | 23.2278 | 31.8225 | 75.2373 | 64 |
| GDN recurrence | 8.4007 | 8.5353 | 8.5282 | 8.5059 | 33.9701 | 192 |
| GDN convolution + history state | 3.1963 | 3.2758 | 3.2708 | 3.2666 | 13.0094 | 384 |
| GDN prepare | 1.4918 | 1.5181 | 1.5153 | 1.5182 | 6.0434 | 192 |
| GDN control projections/gating | 1.3151 | 1.3581 | 1.3483 | 1.3445 | 5.3661 | 192 |
| Norms | 2.5217 | 2.5412 | 2.5394 | 2.5437 | 10.1460 | 836 |
| Quantize | 3.0234 | 3.0444 | 3.0473 | 3.0581 | 12.1732 | 1024 |
| MTP chunk, inclusive | 1.5248 | 1.5098 | 1.5122 | 1.5060 | 6.0527 | 40 |
| Other, embedding/RoPE/KV write/gate/control | 0.4660 | 0.4690 | 0.4716 | 0.4808 | 1.8873 | 201 |
| Total | 126.1885 | 138.9425 | 147.1801 | 155.6146 | 567.9257 | 4405 |

### FP8 KV

| Family | Chunk 1 | Chunk 2 | Chunk 3 | Chunk 4 | Total ms | Launches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 gate + up + SwiGLU | 30.9735 | 31.8174 | 31.7099 | 31.7758 | 126.2765 | 224 |
| NVFP4 down + residual | 15.6013 | 16.5002 | 16.1124 | 16.1440 | 64.3578 | 224 |
| FP8 GEMMs + split-K reduction | 53.4250 | 54.4039 | 54.4207 | 54.4804 | 216.7301 | 832 |
| Attention, main + merge | 7.1878 | 15.9050 | 21.2655 | 26.6811 | 71.0395 | 128 |
| GDN recurrence | 8.3987 | 8.4793 | 8.5088 | 8.4490 | 33.8357 | 192 |
| GDN convolution + history state | 3.2284 | 3.2693 | 3.2865 | 3.2713 | 13.0555 | 384 |
| GDN prepare | 1.5052 | 1.5192 | 1.5301 | 1.5245 | 6.0791 | 192 |
| GDN control projections/gating | 1.3265 | 1.3511 | 1.3571 | 1.3526 | 5.3873 | 192 |
| Norms | 2.5348 | 2.5353 | 2.5458 | 2.5386 | 10.1545 | 836 |
| Quantize | 3.0363 | 3.0385 | 3.0560 | 3.0498 | 12.1805 | 1024 |
| MTP chunk, inclusive | 1.5274 | 1.5164 | 1.5125 | 1.5071 | 6.0634 | 40 |
| Other, embedding/RoPE/KV write/gate/control | 0.5096 | 0.5003 | 0.5086 | 0.5184 | 2.0370 | 201 |
| Total | 129.2543 | 140.8360 | 145.8139 | 151.2926 | 567.1968 | 4469 |

Unrounded totals can differ from sums of displayed rows by 0.0002 ms. BF16 GPU first-start to last-end is 570.0384 ms, leaving 2.1127 ms beyond kernel durations. FP8 span is 569.3066 ms, leaving 2.1098 ms. That residual is not a host-overhead attribution; it can include copies and gaps. These tables stop after draft chunk prefill, before the final vocabulary head/sample. The next head costs 0.7759 ms BF16 or 0.7739 ms FP8, plus roughly 0.006 ms of scalar/sample kernels. Decode/verification and graph preparation are excluded. This is a prefill table, not the entire `generate` duration or TTFT.

Useful subdivisions: FP8 GEMM main/reduce totals are 213.586/1.259 ms BF16 and 215.459/1.271 ms FP8. FP8 activation quantization is 4.551/4.558 ms; NVFP4 activation quantization is 7.622/7.623 ms. FP8 attention main is 58.620 ms and merge 12.419 ms. MTP Q8 FC accounts for 4.533/4.541 ms, paired Q8 K/V 1.213/1.215 ms; the remainder is embedding, concat, norms, RoPE, and KV write.

Reproduction query basis:

```sql
SELECT k.start, k.end, r.start AS launch_start, s.value
FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN CUPTI_ACTIVITY_KIND_RUNTIME r USING (correlationId)
JOIN StringIds s ON s.id = k.demangledName
WHERE r.start >= :second_generate_start
  AND r.start < :fourth_mtp_range_end
ORDER BY k.start;
```

Classify MTP by launch containment first, then `nvfp4_a4_tma_kernel` with `SwiGlu` versus residual epilogue, `fp8_a8_tma*`, `*tiled_mma_kernel`/`causal_tiled_merge`, `chunk_recurrence`, `causal_conv`, GDN `prepare_kernel`, `gdn_control`, `rmsnorm`, `quantize`, and other. Divide `end-start` by 1e6 and sum. Do not aggregate the whole database's kernel summary, which includes warmup, graph construction, and decode.

## Closest existing measurement of ours

There ARE 2048-row chunk measurements. They are not a current a5e57a21db default-stack MTP4 nsys capture:

* `crates/mesh-specialize/KNOWLEDGE/evidence/stage3-20261024/prefill-attribution.md`: bundle 6ff61c633, speculation off, FP8 v2, bulk FP8 SwiGLU. At 8K, ours/NInfer target sums are 627.2/585.8 ms. Families are attention 99.4/72.7, GDN 73.8/58.7, FP8 GEMM plus quantization 238.1/234.1, norms/elementwise 13.9/12.0, NVFP4 202.1/208.3 ms.
* `.../prefill-attribution-allflags.md`: bundle 0d01e3fde with all ten stage-3 lanes, ours target 596.3 versus NInfer 585.8 ms at 8K. At 32K, 2931.8 versus 2843.0 ms. It explicitly excludes our separate draft prefill of about 30 ms at 8K and 116 ms at 32K.
* `.../prefill-families-all.md`: despite the filename, the 627.2 ms FP8 and 621.7 ms BF16 rows are the baseline family table, not the improved 596.3 ms all-flags total.
* `crates/mesh-specialize/KNOWLEDGE/evidence/rematch-20261023/prefill-attribution.md`: older 8K target 661.0/585.8 FP8 and 636.1/588.4 BF16. Its FP8 main/merge 82.0/18.1 versus 59.0/12.3 ms must not be called today's v3 gap.
* `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/draft-fc-next-batch-20261026.md`: 8K draft controls 29.2605-29.6161 ms; vector candidate 18.2463-18.4862 ms, but acceptance changed. An 11 ms phase reduction is demonstrated, not a qualified drop-in default.

The synchronized per-kernel profiler is useful for GPU sums but cannot explain host gaps. The new script `.omo/notes/ours-prefill-nsys.sh` captures the exact requested bundle, raw prompt, MTP4, 2048 rows, default selectors, and both KV modes without `STREAM_PROFILE=prefill`. It requires a fresh `EVIDENCE_ROOT`, acquires the GPU lock before doing anything else, and exports SQLite. Run only when the parent is allowed to use GPU0. A new matched trace is needed even though the conditional request for a script was technically satisfied by finding old 2048-row data.

## Concrete schedule comparison and mismatches

Our paths below are relative to `crates/mesh-specialize/`. NInfer paths are relative to Carrack's read-only `/home/ndizazzo/dev/oss/ninfer-dev-2c94555b`, pin `2c94555b8a74c3feff25df8a50b767c22961e559`.

| Family | NInfer measured choice and source | Ours and concrete difference |
| --- | --- | --- |
| MTP FC/KV | `q8_a16_mma` R64T128, grid `[80,16,1]`, 256 threads, 115/118 registers; paired K/V C128. FC 4.54 ms for 4 chunks. `src/ops/linear/projection/q8/shapes/n5120_k10240.cu:32-41` is documented in the draft-FC evidence above. | `src/kernels/mtp_q8_prefill_schedule.rs:49-125` defaults to five-row C8 FC, grid `[320,410,1]` at T2048, and window KV. About 131200 FC CTAs instead of 1280. Wide selectors exist but change accumulation/acceptance. Preserve sliced arithmetic while reducing staging stalls, or qualify a tiled arithmetic change. |
| FP8 projection | `Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128,256,128,2,4,2,1>,170,4,8>`; 256 reduction launches visible. `src/ops/linear_attention/gated_delta_net/input_conv/fp8/projection_a8.cu:10-11`, `src/ops/linear/split/fp8/shapes/n14336_k5120/a8.cu:11`, add/projection shape files. | `src/kernels/cuda/stream_forward/fp8_prefill_tma.rs:21-33,64-74` already has 128x256 two-stage Bulk, but base is 256 threads, and general split-K defaults off. NInfer uses segmented output and shape-selected split plans; ours pair/triple projections and tail reduction differ. Existing all-flags aggregate is faster by 10.5 ms at 32K, so blindly enabling split-K is not justified. |
| FP8 MLP SwiGLU | Bulk FP8 TMA GEMM with fused SwiGLU epilogue, as demangled kernel names establish; shape schedule at `src/ops/linear/swiglu/fp8/shapes/n34816_k5120/a8.cu:10`. | `src/kernels/cuda/stream_forward/fp8_swiglu_prefill_tma.rs:1-16,79-86` defaults TMA off, retaining cp.async `fp8_a8_swiglu_prefill_mxf8`. `bulk` exists but is not the source default. Confirm bundle metadata before charging this mismatch; historical improved timings explicitly enabled bulk. |
| NVFP4 gate/up/down | `Nvfp4A4TmaMmaSchedule<256,3,1>`, warp-specialized 384 threads, 168 registers. Measured grids `[272,8,1]` gate/up and `[40,8,1]` down. `src/ops/linear/swiglu/nvfp4/shapes/n34816_k5120/a4_tma.cu:8-10`, add shape `n5120_k17408_tma.cu:7`. | `src/kernels/cuda/stream_forward/nvfp4_swiglu_tma.rs:32-49,134-143` supports that WS shape and `.maxnreg 168`, but the source WS selector defaults off and uses LDM variants otherwise. User-specified bundle may already select WS; capture/report actual entries. Same geometry is not a proven throughput gap. Old per-op LDM medians 547.2/301.0 us were near historical NInfer 544.4/304.8 us; stage-3 NVFP4 aggregate was at parity. |
| BF16 attention | `CausalGeometry<256,24,4>`, `Bf16KvTiledMmaSchedule<64,64,1>`, grid `[32,24,1]`, 128 threads, 255 registers; 75.237 ms total. | `src/kernels/cuda/stream_forward/prompt_attention.rs:23-32,75-90` already uses 64-row tiled BF16, same grid, 128 threads, 98304 shared bytes. No missing tiling algorithm. Verify emitted resource usage before treating register allocation as cause. |
| FP8 attention | MXFP8 tiled main, 243 registers in this trace, 256 threads, grid `[16,24,4]` first chunk and `[16,24,7]` later; separate causal merge. 58.620 + 12.419 ms. | `src/kernels/kv_fp8_prompt_mma_v3.rs:1-8,20-33` defaults v3 on when MMA is selected; v2 geometry/workspace and separate merge remain, see `prompt_attention.rs:238-260`. Old v1/v2 excess is mostly closed. The all-flags report retains +39.7 ms main and +4.8 merge at 32K, but says 8K main is close to parity. The earlier claim of three versus one CTA barriers is explicitly retracted there. No stall cause has been established. |
| GDN recurrence | `chunk_recurrence_kernel<64>`, grid `[96,1,1]`, 256 threads, 128 registers; 33.84-33.97 ms. Declaration at `src/ops/linear_attention/gated_delta_net/recurrence/chunked/recurrence.cu:153`. | `src/kernels/cuda/stream_forward/gdn_chunked_ninfer.rs:1-38` matches 16-row internal chunks, 64-column value tiles, 256 threads, register-resident state, two launches. Historical recurrence 136.7 versus 137.8 ms at 32K is parity. Do not confuse the older opt-in three-kernel `gdn_chunked.rs` with the default. |
| GDN conv/prepare/control | Packed `causal_conv1d_prefill_pairs_kernel` plus tiny state kernel, `prepare_kernel<true>`, fused `gdn_control::mma_kernel`. Conv is 38 registers, 256 threads, grid `[40960,1,1]`; source `src/ops/linear_attention/causal_conv/launch.cu:49,144`, `kernel.cuh:38`. | `gdn_chunk_ninfer_prepare_fused` is already default-on in `src/kernels/gdn_prefill_fused.rs:1-21`, so the old standalone Q/K norm gap is closed. Remaining control/gating and gated norm use different reductions/fusion. Stage-3 residual GDN difference is 17.2 ms at 32K, while ours convolution was faster, not slower. |
| Norms | Width5120 CTA is 256 threads, ten bf16x2 words per thread. `src/ops/normalization/rmsnorm/launch.cu:67`; `kernel/cta.cuh:50` computes `rsqrtf` once and shares it. | `kernels/nvptx/norm_prefill.rs:1-12,64-85` matches physical geometry but emulates two virtual 512-thread lanes, publishes 16 warp sums, and every thread accumulates them serially. Exact sqrt/div arithmetic differs from NInfer; `src/kernels/prefill_residual_norm.rs:34-41,63-69` defaults exact and on. The existing rsqrt option is a numerical change, not a free identity optimization. |
| FP8 quantize/prep | Packed FP8 activation quantizer, 576 launches, 4.56 ms at 8K, plus packed head norms/RoPE/KV/gate. | Historical row quantizer still cost 36.4 versus 18.5 ms at 32K. Attention prep fusion already defaults on in `src/kernels/attn_prep_fused.rs:1-18`; don't charge the old separate QK/gate overhead again. Match vectorized activation loads/encode and avoid repeated width work; reciprocal multiplication is a separate changed-arithmetic experiment. |

Default source and a historical built bundle are distinct evidence. In particular, the requested `_ws` entries exist with the matching cap, but the selector source still defaults off. A trace or bundle JSON, not the entry's existence, resolves which path produced the supplied TTFTs.

### PTX family mapping for our capture

| PTX entry/prefix | Family |
| --- | --- |
| `nvfp4_a4_swiglu_prefill*` | NVFP4 gate/up/SwiGLU |
| `nvfp4_a4_linear_add_prefill*` | NVFP4 down/residual |
| `fp8_a8_prefill*`, `fp8_gemm_tail_partial*`, tail/split-K reduce | FP8 projection GEMM/reduction |
| `fp8_a8_swiglu_prefill*` | FP8 MLP gate/up/SwiGLU |
| `attention_prompt_bf16*`, `attention_prompt_fp8_mma*_k_rotated`, `attention_prompt_fp8_mma*_merge` | Attention main/merge, keep separate subtotals |
| `gdn_chunk_ninfer_recurrence` | GDN recurrence |
| `causal_conv4_ninfer_prefill*` | GDN conv/history |
| `gdn_chunk_ninfer_prepare*` | GDN prepare, including fused QK norm |
| `gdn_gating*`, `gdn_control*` | GDN control/gating |
| `residual_norm*`, `embedding_norm*`, `gdn_gated_rms_norm*` | Norms |
| `fp8_quantize_bf16*`, `nvfp4*quantize*` | Quantize, split FP8/NVFP4 |
| `attention_prep*`, `attention_qk_prepare*`, `attention_gate*`, `kv_fp8_encode*`, `attention_kv_append*` | Attention preparation, do not hide in main-kernel time |
| `native_mtp_q8_sliced_k_fc_c8*`, `native_mtp_q8_fc_*`, `native_mtp_q8_kv_*` | MTP FC/KV; collect surrounding draft norms/embedding/concat/cache work for inclusive MTP |

Use actual stream order and report phase boundaries to distinguish prompt MTP from decode MTP. Entry-only aggregation over the entire process would count load probes, warmup, and verify/decode. Final target vocabulary GEMV/top-k/sample should be its own TTFT tail subtotal.

## Ranking by expected savings

These are investigation/implementation priorities, not additive promises. The current exact-stack matched capture is missing. The historical 32K figures anchor scale; they do not prove today's 8K delta.

| Priority | Concrete work | Expected ms at 8K | Expected ms at 2K | Confidence and qualification |
| --- | --- | ---: | ---: | --- |
| 0 | Attribute the fixed request cost with our nsys CUDA runtime, allocation/copy, and idle-gap timeline. Separate session/cache initialization, first-use setup, final head, and draft prefill. | Up to roughly 125 ms suggested by TTFT fit, no demonstrated recoverable amount | Same | Largest unexplained bucket. This is an attribution priority, not a kernel speedup claim. |
| 1 | Replace five-row MTP FC/KV scheduling with efficient whole-chunk work, or pipeline C8 staging without changing its reduction. | 20-24 ms potential from 29-30 versus 6.05 ms; 11 ms actually seen for a changed-arithmetic candidate | Roughly 5-6 ms if proportional | Strong schedule evidence. Existing vector/wide alternatives changed acceptance or regressed; do not flip them by name. |
| 2 | Match FP8 SwiGLU Bulk TMA selection if actual default bundle still uses cp.async; then shape-specific FP8 split/tail plans. | 0-15 ms planning range | 0-4 ms | Conditional. Early non-TMA 8K SwiGLU alone cost about 47 ms, but improved-stack aggregate FP8 GEMMs already match or beat NInfer. Confirm selection first. |
| 3 | Finish quantizer vectorization/encode scheduling, retaining exact arithmetic initially. | About 4-5 ms | About 1 ms | Historical improved 32K difference 17.9 ms scales to 4.5 ms at 8K. NInfer current FP8 quantizer budget is only 4.56 ms. |
| 4 | Remove remaining GDN control/gated-norm overhead, not recurrence or convolution. | About 3-5 ms | About 1 ms | Historical improved 32K residual 17.2 ms. QK fusion already on; recurrence/conv aren't the gap. |
| 5 | Simplify norm reduction/epilogue toward packed CTA implementation; qualify arithmetic separately. | About 3-4 ms | About 1 ms | Historical improved 32K norm excess 16.7 ms. A reciprocal/rsqrt change can alter outputs; preserve exact lane as control. |
| 6 | Tune v3 FP8 main and merge from emitted resources and timing, not assumed barrier count. | 0-3 ms expected, unproven | Near zero | Existing 8K all-flags main close to parity. At 32K the main+merge residual is 44.5 ms and becomes a larger priority. BF16 already matches tile geometry. |
| 7 | NVFP4 WS/register occupancy tuning. | 0-3 ms, no established positive gap | 0-1 ms | Both engines have the same 384-thread/168-register WS shape available. Historical per-op/aggregate evidence says parity. Do not lead with the largest absolute GPU family when it is already matched. |

The evidence explains tens of milliseconds of kernel work, especially draft FC/KV, and shows why several older large gaps must not be counted again. It does not explain the full 142/193 ms TTFT deficits. The next decisive experiment is the supplied default-stack capture, with its fixed CPU/runtime cost kept visible. A note claiming that an attention rewrite or register cap alone closes those deficits would overstate the evidence.

## Validation and limits

The SQLite calculation counted 4405 BF16 and 4469 FP8 prefill kernels; all family counts reconcile. Four MTP chunks and 192 GDN ranges were found inside the measured repetition for each mode. The raw duration sums reconcile with the roughly 570 ms GPU spans, excluding the final head. Shell syntax validation is CPU-only. The bash language server is unavailable, so no LSP diagnostics were possible. No GPU measurement of ours was run in this task. Notes only; `kb: none` because the requested deliverable is this scoped investigation, with source and durable knowledge files unchanged.
