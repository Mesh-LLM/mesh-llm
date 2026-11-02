# Prefill kernel attribution, 8192 raw prompt tokens

CPU-only analysis of existing 2026-10-29 Carrack Nsight SQLite traces. All times are ms per single measured 8192-token request, not per token or round. Positive delta means ours is slower. Warmup, model loading, graph preparation, and decode are excluded. Both traces use MTP4.

Sources on Carrack: `/data/parity4-evidence-20261025/ours-prefill-nsys-20261029/` and `/data/parity4-evidence-20261025/ninfer-nsys-mtp4-8192-20261029/`, each with `bf16.sqlite` and `fp8.sqlite`. Our capture is pg19-8k, two output tokens, default stack, `head-bundle-a5e57a21db`, predating `a96acf789a`. NInfer pin is `2c94555b8a74c3feff25df8a50b767c22961e559`. The shared ordered mapper in `verify-attribution.py` is reused and extended for prefill names; MTP launch containment takes precedence over family rules. All intervals use trace nanoseconds. Kernel sum and interval union are both reported, so concurrent launches cannot be mistaken for wall time.

## Findings

The aligned GPU kernel deficit is 85.1584 ms BF16 and 90.2760 ms FP8, 15.0% and 15.9% of NInfer kernel time. These traced kernel ratios do not reproduce or replace the separate approximately 12% cold-prefill wall claim. MTP FC plus FP8 SwiGLU account for 37.07/37.50 ms, followed by FP8 projection main at 13.68/13.18 ms. The capture actually runs NVFP4 `_tma_ldm`, not `_tma_ws`, and FP8 SwiGLU `prefill_mxf8`, not its TMA variant. Those observed entry selections settle the uncertainty in the prior note.

Session zero-fill is separate: the measured BF16 copy burst spans 124.7857 ms, but FP8 spans 67.8001 ms. Do not subtract a blanket 124 ms from both KVs or count those host-driven uploads as kernel time. Target chunk-boundary gaps are small, at most 0.0273 ms BF16 and 0.3005 ms FP8. The largest subsequent gap follows initial sampling and precedes draft prompt, 7.4540/4.1364 ms, and includes further allocation and H2D initialization.

The comparable kernel ledger includes target plus MTP prompt prefill, excluding target vocabulary head/sample. Our schedule runs draft prefill after the first target sample; NInfer interleaves draft chunks before sampling. Therefore stopping ours at first sample alone would omit its approximately 30 ms draft work. Strict target-only and head/sample totals are reported separately. The aligned our envelope includes that head/sample and the transition gap, although its kernel sum excludes them. Envelope residual is not synonymous with CPU idle.

## BF16 KV

Measured target GPU start `62232691625` ns, final norm end `62858211090` ns. First head `62858211346` ns, first sample `62858985138` ns, sample end `62858990386` ns. Warmup head starts `62048701369` ns. The last four 2048-row embedding gathers before the second head select the measured four target chunks, not warmup.

MTP prompt starts `62866444433` ns, ends `62895519918` ns. Next kernel `embedding_norm_bf16` has gridX=2 at `62895530094` ns and begins decode. Four FC launches have gridY=410; the following decode FC has gridY=1. Draft prompt rows are 2048, 2048, 2048, 2046, so this capture processes 8190 draft rows versus NInfer's 8192, a small workload mismatch.

- Strict target pre-sample: 4329 calls, kernel sum 624.1020 ms, GPU span 625.5195 ms, non-kernel residual 1.4175 ms.
- Target head/sample tail: 3 calls, kernel sum 0.7785 ms, GPU span 0.7790 ms, non-kernel residual 0.0005 ms.
- MTP prompt: 44 calls, kernel sum 28.9820 ms, GPU span 29.0755 ms, non-kernel residual 0.0934 ms.

The post-sample gap contains 161 H2D copies totaling 167780352 bytes and 3.5578 ms copy-busy. Runtime records show cuMemAlloc_v2, cuMemcpyHtoD_v2 and context synchronization before draft starts. No JIT activity occurs in this gap. It is allocation/upload overhead after greedy sampling, not evidence of a slow draft kernel or an entirely idle GPU.

Largest measured inter-kernel gaps, including the target-to-draft transition:

| Gap ms | Previous kernel end ns/name | Next kernel start ns/name |
| --- | --- | --- |
| 7.4540 | 62858990386 `greedy_bf16_finish` | 62866444433 `embedding_norm_bf16` |
| 0.0273 | 62367728477 `residual_add_bf16` | 62367755741 `fp8_embedding_gather` |
| 0.0253 | 62521373135 `residual_add_bf16` | 62521398447 `fp8_embedding_gather` |
| 0.0222 | 62685025537 `residual_add_bf16` | 62685047777 `fp8_embedding_gather` |
| 0.0219 | 62888211407 `attention_kv_append` | 62888233327 `embedding_norm_bf16` |

Old session-construction zero-fill upload burst, outside prefill kernel bounds: 2706 copies, 2837446656 bytes, `62107510452` to `62232296169` ns, 124.7857 ms elapsed and 60.2935 ms copy-busy. This is a host-upload schedule, not a compute kernel.

NInfer second `generate` CPU range `7679128713` to `9747657495` ns; four MTP enqueue ends `7688079952, 7815765200, 7955735841, 8103986333` ns. GPU bounds `7679806636` to `8249845023` ns. First/last names `embed_gather_fp8_kernel` / `write_bf16_kernel`. Select CPU launches through the last MTP range end, using correlationId. Do not contain GPU timestamps in NVTX CPU enqueue spans.

Next GPU kernels: `set_i32_scalar_kernel` at 8249874527 ns; `fp8_a16_sliced_k_mma_kernel` at 8249883487 ns; `sampling_partial_topk_kernel` at 8250659646 ns; `sampling_group_finalize_sample_kernel` at 8250662142 ns; `prepare_verify_inputs_kernel` at 8253067165 ns.

### Ranked family deltas

| Family | Ours ms | NInfer ms | Delta ms | Ours calls | NInfer calls |
| --- | --- | --- | --- | --- | --- |
| MTP FC | 23.1322 | 4.5326 | +18.5996 | 4 | 4 |
| FP8 SwiGLU | 51.3674 | 32.8933 | +18.4741 | 32 | 32 |
| FP8 projection main | 194.3740 | 180.6930 | +13.6810 | 608 | 544 |
| NVFP4 down/residual | 71.5233 | 63.4745 | +8.0488 | 224 | 224 |
| NVFP4 gate/up/SwiGLU | 130.2065 | 125.7201 | +4.4864 | 224 | 224 |
| Other embedding/RoPE/KV/gate/residual | 6.0766 | 1.8873 | +4.1892 | 228 | 201 |
| Quantize FP8 | 8.2734 | 4.5511 | +3.7224 | 640 | 576 |
| Norms | 13.8481 | 10.1460 | +3.7021 | 709 | 836 |
| Attention main | 78.7554 | 75.2373 | +3.5181 | 64 | 64 |
| MTP K/V | 4.5556 | 1.2131 | +3.3425 | 8 | 4 |
| Quantize NVFP4 | 10.6741 | 7.6221 | +3.0520 | 448 | 448 |
| GDN prepare | 7.3697 | 6.0434 | +1.3264 | 192 | 192 |
| GDN recurrence | 35.1070 | 33.9701 | +1.1369 | 192 | 192 |
| MTP surrounding kernels | 1.2943 | 0.3071 | +0.9872 | 32 | 32 |
| GDN control/gating | 5.4168 | 5.3661 | +0.0507 | 384 | 192 |
| FP8 projection reduction | 0.3587 | 1.2592 | -0.9005 | 192 | 256 |
| GDN convolution/history | 10.7509 | 13.0094 | -2.2585 | 192 | 384 |
| **Total** | **653.0840** | **567.9257** | **+85.1584** | 4373 | 4405 |

| Aligned window accounting | Ours ms | NInfer ms |
| --- | --- | --- |
| Kernel sum | 653.0840 | 567.9257 |
| Kernel interval union | 653.0840 | 567.9257 |
| First-start to last-end envelope | 662.8283 | 570.0384 |
| Envelope minus kernel union | 9.7443 | 2.1127 |

### Top 10 individual entry deltas

Top 10 individually identifiable our entries, ranked by measured delta against the corresponding NInfer entry or fused entry set. Projection main, norms, control, and other contain multiple our entries with no unique one-to-one NInfer pairing, so those deltas remain in the family table rather than being arbitrarily allocated to individual kernels. NInfer paired K/V and convolution history use fused/split launch counts; they are operator-level comparisons.

| Our exact entries/counts | Ours ms | NInfer entries/counts | NInfer ms | Delta ms |
| --- | --- | --- | --- | --- |
| `native_mtp_q8_sliced_k_fc_c8` x4 | 23.1322 | `q8_a16_mma_kernel` x4 | 4.5326 | +18.5996 |
| `fp8_a8_swiglu_prefill_mxf8` x32 | 51.3674 | `fp8_a8_tma_mma_kernel` x32 | 32.8933 | +18.4741 |
| `nvfp4_a4_linear_add_prefill_tma_ldm` x224 | 71.5233 | `nvfp4_a4_tma_kernel` x224 | 63.4745 | +8.0488 |
| `nvfp4_a4_swiglu_prefill_tma_ldm` x224 | 130.2065 | `nvfp4_a4_tma_kernel` x224 | 125.7201 | +4.4864 |
| `fp8_quantize_bf16_rows` x640 | 8.2734 | `fp8_a8_quantize_kernel` x576 | 4.5511 | +3.7224 |
| `attention_prompt_bf16_tiled` x64 | 78.7554 | `bf16_kv_tiled_mma_kernel` x64 | 75.2373 | +3.5181 |
| `native_mtp_q8_projection_kv_c8` x8 | 4.5556 | `q8_pair_gemm_mma_kernel` x4 | 1.2131 | +3.3425 |
| `nvfp4_quantize_ninfer` x448 | 10.6741 | `nvfp4_a4_quantize_kernel` x448 | 7.6221 | +3.0520 |
| `gdn_chunk_ninfer_prepare_fused` x192 | 7.3697 | `prepare_kernel` x192 | 6.0434 | +1.3264 |
| `gdn_chunk_ninfer_recurrence` x192 | 35.1070 | `chunk_recurrence_kernel` x192 | 33.9701 | +1.1369 |

### Individual kernel ledger

All exact our names and NInfer short names below carry measured time. NInfer template variants are merged only within the stated family; the script uses full demangled names to distinguish SwiGLU from other GEMMs.

| Family | Engine | Entry | Calls | Measured ms |
| --- | --- | --- | --- | --- |
| Attention main | ninfer | `bf16_kv_tiled_mma_kernel` | 64 | 75.2373 |
| Attention main | ours | `attention_prompt_bf16_tiled` | 64 | 78.7554 |
| FP8 SwiGLU | ninfer | `fp8_a8_tma_mma_kernel` | 32 | 32.8933 |
| FP8 SwiGLU | ours | `fp8_a8_swiglu_prefill_mxf8` | 32 | 51.3674 |
| FP8 projection main | ninfer | `fp8_a8_tma_mma_kernel` | 544 | 180.6930 |
| FP8 projection main | ours | `fp8_a8_prefill_tma_mxf8_t128r256` | 352 | 90.5790 |
| FP8 projection main | ours | `fp8_a8_prefill_tma_mxf8_t128r256_pair` | 64 | 4.7217 |
| FP8 projection main | ours | `fp8_gemm_tail_partial` | 192 | 99.0734 |
| FP8 projection reduction | ninfer | `fp8_a8_tma_split_k_reduce` | 256 | 1.2592 |
| FP8 projection reduction | ours | `fp8_gemm_tail_reduce` | 192 | 0.3587 |
| GDN control/gating | ninfer | `mma_kernel` | 192 | 5.3661 |
| GDN control/gating | ours | `gdn_gating_ninfer_finish` | 192 | 0.3635 |
| GDN control/gating | ours | `gdn_gating_ninfer_partial_split4` | 192 | 5.0533 |
| GDN convolution/history | ninfer | `causal_conv1d_prefill_pairs_kernel` | 192 | 12.6612 |
| GDN convolution/history | ninfer | `causal_conv1d_prefill_state_kernel` | 192 | 0.3482 |
| GDN convolution/history | ours | `causal_conv4_ninfer_prefill` | 192 | 10.7509 |
| GDN prepare | ninfer | `prepare_kernel` | 192 | 6.0434 |
| GDN prepare | ours | `gdn_chunk_ninfer_prepare_fused` | 192 | 7.3697 |
| GDN recurrence | ninfer | `chunk_recurrence_kernel` | 192 | 33.9701 |
| GDN recurrence | ours | `gdn_chunk_ninfer_recurrence` | 192 | 35.1070 |
| MTP FC | ninfer | `q8_a16_mma_kernel` | 4 | 4.5326 |
| MTP FC | ours | `native_mtp_q8_sliced_k_fc_c8` | 4 | 23.1322 |
| MTP K/V | ninfer | `q8_pair_gemm_mma_kernel` | 4 | 1.2131 |
| MTP K/V | ours | `native_mtp_q8_projection_kv_c8` | 8 | 4.5556 |
| MTP surrounding kernels | ninfer | `concat_bf16_features_kernel` | 4 | 0.1020 |
| MTP surrounding kernels | ninfer | `embed_gather_fp8_kernel` | 4 | 0.0425 |
| MTP surrounding kernels | ninfer | `rmsnorm_cta_bf16x2_kernel` | 12 | 0.1165 |
| MTP surrounding kernels | ninfer | `rmsnorm_warp_bf16x2_kernel` | 4 | 0.0112 |
| MTP surrounding kernels | ninfer | `rope_fixed_kernel` | 4 | 0.0116 |
| MTP surrounding kernels | ninfer | `write_bf16_kernel` | 4 | 0.0231 |
| MTP surrounding kernels | ours | `attention_kv_append` | 4 | 0.0208 |
| MTP surrounding kernels | ours | `attention_qk_prepare` | 4 | 0.0611 |
| MTP surrounding kernels | ours | `embedding_norm_bf16` | 16 | 0.9076 |
| MTP surrounding kernels | ours | `fp8_embedding_gather` | 4 | 0.1096 |
| MTP surrounding kernels | ours | `native_mtp_concat_rows` | 4 | 0.1951 |
| NVFP4 down/residual | ninfer | `nvfp4_a4_tma_kernel` | 224 | 63.4745 |
| NVFP4 down/residual | ours | `nvfp4_a4_linear_add_prefill_tma_ldm` | 224 | 71.5233 |
| NVFP4 gate/up/SwiGLU | ninfer | `nvfp4_a4_tma_kernel` | 224 | 125.7201 |
| NVFP4 gate/up/SwiGLU | ours | `nvfp4_a4_swiglu_prefill_tma_ldm` | 224 | 130.2065 |
| Norms | ninfer | `rmsnorm_cta_bf16x2_kernel` | 516 | 5.3200 |
| Norms | ninfer | `rmsnorm_d128_bf16x2_kernel` | 192 | 3.4164 |
| Norms | ninfer | `rmsnorm_warp_bf16x2_kernel` | 128 | 1.4095 |
| Norms | ours | `embedding_norm_bf16_prefill` | 260 | 2.8886 |
| Norms | ours | `embedding_norm_bf16_v2` | 1 | 0.0018 |
| Norms | ours | `gdn_gated_rms_norm_ninfer` | 192 | 3.9834 |
| Norms | ours | `residual_norm_bf16_prefill` | 256 | 6.9742 |
| Other embedding/RoPE/KV/gate/residual | ninfer | `embed_gather_fp8_kernel` | 4 | 0.0469 |
| Other embedding/RoPE/KV/gate/residual | ninfer | `fill_i32_positions_kernel` | 4 | 0.0058 |
| Other embedding/RoPE/KV/gate/residual | ninfer | `rope_fixed_kernel` | 64 | 0.3766 |
| Other embedding/RoPE/KV/gate/residual | ninfer | `set_i32_scalar_kernel` | 1 | 0.0012 |
| Other embedding/RoPE/KV/gate/residual | ninfer | `sigmoid_mul_bf16x8_kernel` | 64 | 1.1094 |
| Other embedding/RoPE/KV/gate/residual | ninfer | `write_bf16_kernel` | 64 | 0.3475 |
| Other embedding/RoPE/KV/gate/residual | ours | `attention_gate_fused` | 64 | 1.3025 |
| Other embedding/RoPE/KV/gate/residual | ours | `attention_kv_append` | 64 | 0.5104 |
| Other embedding/RoPE/KV/gate/residual | ours | `attention_prep_qk_fused` | 64 | 3.1132 |
| Other embedding/RoPE/KV/gate/residual | ours | `fp8_embedding_gather` | 4 | 0.0929 |
| Other embedding/RoPE/KV/gate/residual | ours | `residual_add_bf16` | 32 | 1.0576 |
| Quantize FP8 | ninfer | `fp8_a8_quantize_kernel` | 576 | 4.5511 |
| Quantize FP8 | ours | `fp8_quantize_bf16_rows` | 640 | 8.2734 |
| Quantize NVFP4 | ninfer | `nvfp4_a4_quantize_kernel` | 448 | 7.6221 |
| Quantize NVFP4 | ours | `nvfp4_quantize_ninfer` | 448 | 10.6741 |

## FP8 KV

Measured target GPU start `61901009401` ns, final norm end `62531118285` ns. First head `62531118541` ns, first sample `62531893485` ns, sample end `62531898765` ns. Warmup head starts `61779164261` ns. The last four 2048-row embedding gathers before the second head select the measured four target chunks, not warmup.

MTP prompt starts `62536035117` ns, ends `62565678347` ns. Next kernel `embedding_norm_bf16` has gridX=2 at `62565684395` ns and begins decode. Four FC launches have gridY=410; the following decode FC has gridY=1. Draft prompt rows are 2048, 2048, 2048, 2046, so this capture processes 8190 draft rows versus NInfer's 8192, a small workload mismatch.

- Strict target pre-sample: 4457 calls, kernel sum 627.9205 ms, GPU span 630.1089 ms, non-kernel residual 2.1884 ms.
- Target head/sample tail: 3 calls, kernel sum 0.7797 ms, GPU span 0.7802 ms, non-kernel residual 0.0005 ms.
- MTP prompt: 44 calls, kernel sum 29.5523 ms, GPU span 29.6432 ms, non-kernel residual 0.0909 ms.

The post-sample gap contains 83 H2D copies totaling 85860352 bytes and 1.8118 ms copy-busy. Runtime records show cuMemAlloc_v2, cuMemcpyHtoD_v2 and context synchronization before draft starts. No JIT activity occurs in this gap. It is allocation/upload overhead after greedy sampling, not evidence of a slow draft kernel or an entirely idle GPU.

Largest measured inter-kernel gaps, including the target-to-draft transition:

| Gap ms | Previous kernel end ns/name | Next kernel start ns/name |
| --- | --- | --- |
| 4.1364 | 62531898765 `greedy_bf16_finish` | 62536035117 `embedding_norm_bf16` |
| 0.3005 | 62038979531 `residual_add_bf16` | 62039280011 `fp8_embedding_gather` |
| 0.2593 | 62361000696 `residual_add_bf16` | 62361259992 `fp8_embedding_gather` |
| 0.2554 | 62196408642 `residual_add_bf16` | 62196664002 `fp8_embedding_gather` |
| 0.0212 | 62558260363 `attention_kv_append_fp8_hadama_9...` | 62558281579 `embedding_norm_bf16` |

Old session-construction zero-fill upload burst, outside prefill kernel bounds: 1456 copies, 1526726656 bytes, `61832819712` to `61900619769` ns, 67.8001 ms elapsed and 32.3755 ms copy-busy. This is a host-upload schedule, not a compute kernel.

NInfer second `generate` CPU range `6870390377` to `8787202126` ns; four MTP enqueue ends `6881756871, 7012541869, 7154092694, 7300817346` ns. GPU bounds `6871540109` to `7440846758` ns. First/last names `embed_gather_fp8_kernel` / `write_fp8_batch_kernel`. Select CPU launches through the last MTP range end, using correlationId. Do not contain GPU timestamps in NVTX CPU enqueue spans.

Next GPU kernels: `set_i32_scalar_kernel` at 7440886630 ns; `fp8_a16_sliced_k_mma_kernel` at 7440897990 ns; `sampling_partial_topk_kernel` at 7441672134 ns; `sampling_group_finalize_sample_kernel` at 7441674758 ns; `prepare_verify_inputs_kernel` at 7443996933 ns.

### Ranked family deltas

| Family | Ours ms | NInfer ms | Delta ms | Ours calls | NInfer calls |
| --- | --- | --- | --- | --- | --- |
| MTP FC | 23.5645 | 4.5406 | +19.0239 | 4 | 4 |
| FP8 SwiGLU | 51.7297 | 33.2519 | +18.4778 | 32 | 32 |
| FP8 projection main | 195.3874 | 182.2073 | +13.1802 | 608 | 544 |
| Attention main | 66.4101 | 58.6200 | +7.7901 | 64 | 64 |
| NVFP4 down/residual | 71.9340 | 64.3578 | +7.5762 | 224 | 224 |
| Other embedding/RoPE/KV/gate/residual | 7.5371 | 2.0370 | +5.5001 | 292 | 201 |
| NVFP4 gate/up/SwiGLU | 130.3917 | 126.2765 | +4.1152 | 224 | 224 |
| Quantize FP8 | 8.2789 | 4.5575 | +3.7214 | 640 | 576 |
| Norms | 13.7626 | 10.1545 | +3.6081 | 709 | 836 |
| MTP K/V | 4.6537 | 1.2150 | +3.4387 | 8 | 4 |
| Quantize NVFP4 | 10.6426 | 7.6230 | +3.0196 | 448 | 448 |
| GDN prepare | 7.4132 | 6.0791 | +1.3341 | 192 | 192 |
| MTP surrounding kernels | 1.3340 | 0.3077 | +1.0263 | 32 | 32 |
| Attention merge | 13.3956 | 12.4195 | +0.9761 | 64 | 64 |
| GDN recurrence | 34.4147 | 33.8357 | +0.5790 | 192 | 192 |
| GDN control/gating | 5.4112 | 5.3873 | +0.0239 | 384 | 192 |
| FP8 projection reduction | 0.3586 | 1.2709 | -0.9123 | 192 | 256 |
| GDN convolution/history | 10.8532 | 13.0555 | -2.2024 | 192 | 384 |
| **Total** | **657.4728** | **567.1968** | **+90.2760** | 4501 | 4469 |

| Aligned window accounting | Ours ms | NInfer ms |
| --- | --- | --- |
| Kernel sum | 657.4728 | 567.1968 |
| Kernel interval union | 657.4728 | 567.1968 |
| First-start to last-end envelope | 664.6689 | 569.3066 |
| Envelope minus kernel union | 7.1961 | 2.1098 |

### Top 10 individual entry deltas

Top 10 individually identifiable our entries, ranked by measured delta against the corresponding NInfer entry or fused entry set. Projection main, norms, control, and other contain multiple our entries with no unique one-to-one NInfer pairing, so those deltas remain in the family table rather than being arbitrarily allocated to individual kernels. NInfer paired K/V and convolution history use fused/split launch counts; they are operator-level comparisons.

| Our exact entries/counts | Ours ms | NInfer entries/counts | NInfer ms | Delta ms |
| --- | --- | --- | --- | --- |
| `native_mtp_q8_sliced_k_fc_c8` x4 | 23.5645 | `q8_a16_mma_kernel` x4 | 4.5406 | +19.0239 |
| `fp8_a8_swiglu_prefill_mxf8` x32 | 51.7297 | `fp8_a8_tma_mma_kernel` x32 | 33.2519 | +18.4778 |
| `attention_prompt_fp8_mma_v3_k_rotated` x64 | 66.4101 | `mxfp8_kv_tiled_mma_kernel` x64 | 58.6200 | +7.7901 |
| `nvfp4_a4_linear_add_prefill_tma_ldm` x224 | 71.9340 | `nvfp4_a4_tma_kernel` x224 | 64.3578 | +7.5762 |
| `nvfp4_a4_swiglu_prefill_tma_ldm` x224 | 130.3917 | `nvfp4_a4_tma_kernel` x224 | 126.2765 | +4.1152 |
| `fp8_quantize_bf16_rows` x640 | 8.2789 | `fp8_a8_quantize_kernel` x576 | 4.5575 | +3.7214 |
| `native_mtp_q8_projection_kv_c8` x8 | 4.6537 | `q8_pair_gemm_mma_kernel` x4 | 1.2150 | +3.4387 |
| `nvfp4_quantize_ninfer` x448 | 10.6426 | `nvfp4_a4_quantize_kernel` x448 | 7.6230 | +3.0196 |
| `gdn_chunk_ninfer_prepare_fused` x192 | 7.4132 | `prepare_kernel` x192 | 6.0791 | +1.3341 |
| `attention_prompt_fp8_mma_v3_merge` x64 | 13.3956 | `causal_tiled_merge_kernel` x64 | 12.4195 | +0.9761 |

### Individual kernel ledger

All exact our names and NInfer short names below carry measured time. NInfer template variants are merged only within the stated family; the script uses full demangled names to distinguish SwiGLU from other GEMMs.

| Family | Engine | Entry | Calls | Measured ms |
| --- | --- | --- | --- | --- |
| Attention main | ninfer | `mxfp8_kv_tiled_mma_kernel` | 64 | 58.6200 |
| Attention main | ours | `attention_prompt_fp8_mma_v3_k_rotated` | 64 | 66.4101 |
| Attention merge | ninfer | `causal_tiled_merge_kernel` | 64 | 12.4195 |
| Attention merge | ours | `attention_prompt_fp8_mma_v3_merge` | 64 | 13.3956 |
| FP8 SwiGLU | ninfer | `fp8_a8_tma_mma_kernel` | 32 | 33.2519 |
| FP8 SwiGLU | ours | `fp8_a8_swiglu_prefill_mxf8` | 32 | 51.7297 |
| FP8 projection main | ninfer | `fp8_a8_tma_mma_kernel` | 544 | 182.2073 |
| FP8 projection main | ours | `fp8_a8_prefill_tma_mxf8_t128r256` | 352 | 90.6117 |
| FP8 projection main | ours | `fp8_a8_prefill_tma_mxf8_t128r256_pair` | 64 | 4.7206 |
| FP8 projection main | ours | `fp8_gemm_tail_partial` | 192 | 100.0551 |
| FP8 projection reduction | ninfer | `fp8_a8_tma_split_k_reduce` | 256 | 1.2709 |
| FP8 projection reduction | ours | `fp8_gemm_tail_reduce` | 192 | 0.3586 |
| GDN control/gating | ninfer | `mma_kernel` | 192 | 5.3873 |
| GDN control/gating | ours | `gdn_gating_ninfer_finish` | 192 | 0.3661 |
| GDN control/gating | ours | `gdn_gating_ninfer_partial_split4` | 192 | 5.0451 |
| GDN convolution/history | ninfer | `causal_conv1d_prefill_pairs_kernel` | 192 | 12.7049 |
| GDN convolution/history | ninfer | `causal_conv1d_prefill_state_kernel` | 192 | 0.3507 |
| GDN convolution/history | ours | `causal_conv4_ninfer_prefill` | 192 | 10.8532 |
| GDN prepare | ninfer | `prepare_kernel` | 192 | 6.0791 |
| GDN prepare | ours | `gdn_chunk_ninfer_prepare_fused` | 192 | 7.4132 |
| GDN recurrence | ninfer | `chunk_recurrence_kernel` | 192 | 33.8357 |
| GDN recurrence | ours | `gdn_chunk_ninfer_recurrence` | 192 | 34.4147 |
| MTP FC | ninfer | `q8_a16_mma_kernel` | 4 | 4.5406 |
| MTP FC | ours | `native_mtp_q8_sliced_k_fc_c8` | 4 | 23.5645 |
| MTP K/V | ninfer | `q8_pair_gemm_mma_kernel` | 4 | 1.2150 |
| MTP K/V | ours | `native_mtp_q8_projection_kv_c8` | 8 | 4.6537 |
| MTP surrounding kernels | ninfer | `concat_bf16_features_kernel` | 4 | 0.1021 |
| MTP surrounding kernels | ninfer | `embed_gather_fp8_kernel` | 4 | 0.0426 |
| MTP surrounding kernels | ninfer | `rmsnorm_cta_bf16x2_kernel` | 12 | 0.1169 |
| MTP surrounding kernels | ninfer | `rmsnorm_warp_bf16x2_kernel` | 4 | 0.0110 |
| MTP surrounding kernels | ninfer | `rope_fixed_kernel` | 4 | 0.0112 |
| MTP surrounding kernels | ninfer | `write_fp8_batch_kernel` | 4 | 0.0239 |
| MTP surrounding kernels | ours | `attention_kv_append_fp8_hadamard` | 4 | 0.0647 |
| MTP surrounding kernels | ours | `attention_qk_prepare` | 4 | 0.0618 |
| MTP surrounding kernels | ours | `embedding_norm_bf16` | 16 | 0.9047 |
| MTP surrounding kernels | ours | `fp8_embedding_gather` | 4 | 0.1104 |
| MTP surrounding kernels | ours | `native_mtp_concat_rows` | 4 | 0.1924 |
| NVFP4 down/residual | ninfer | `nvfp4_a4_tma_kernel` | 224 | 64.3578 |
| NVFP4 down/residual | ours | `nvfp4_a4_linear_add_prefill_tma_ldm` | 224 | 71.9340 |
| NVFP4 gate/up/SwiGLU | ninfer | `nvfp4_a4_tma_kernel` | 224 | 126.2765 |
| NVFP4 gate/up/SwiGLU | ours | `nvfp4_a4_swiglu_prefill_tma_ldm` | 224 | 130.3917 |
| Norms | ninfer | `rmsnorm_cta_bf16x2_kernel` | 516 | 5.3229 |
| Norms | ninfer | `rmsnorm_d128_bf16x2_kernel` | 192 | 3.4196 |
| Norms | ninfer | `rmsnorm_warp_bf16x2_kernel` | 128 | 1.4120 |
| Norms | ours | `embedding_norm_bf16_prefill` | 260 | 2.8593 |
| Norms | ours | `embedding_norm_bf16_v2` | 1 | 0.0018 |
| Norms | ours | `gdn_gated_rms_norm_ninfer` | 192 | 3.9132 |
| Norms | ours | `residual_norm_bf16_prefill` | 256 | 6.9883 |
| Other embedding/RoPE/KV/gate/residual | ninfer | `embed_gather_fp8_kernel` | 4 | 0.0453 |
| Other embedding/RoPE/KV/gate/residual | ninfer | `fill_i32_positions_kernel` | 4 | 0.0062 |
| Other embedding/RoPE/KV/gate/residual | ninfer | `rope_fixed_kernel` | 64 | 0.3764 |
| Other embedding/RoPE/KV/gate/residual | ninfer | `set_i32_scalar_kernel` | 1 | 0.0013 |
| Other embedding/RoPE/KV/gate/residual | ninfer | `sigmoid_mul_bf16x8_kernel` | 64 | 1.2441 |
| Other embedding/RoPE/KV/gate/residual | ninfer | `write_fp8_kernel` | 64 | 0.3637 |
| Other embedding/RoPE/KV/gate/residual | ours | `attention_gate_fused` | 64 | 1.5020 |
| Other embedding/RoPE/KV/gate/residual | ours | `attention_prep_kv_encode` | 64 | 0.8939 |
| Other embedding/RoPE/KV/gate/residual | ours | `attention_prep_qk_fused` | 64 | 3.2602 |
| Other embedding/RoPE/KV/gate/residual | ours | `fp8_embedding_gather` | 4 | 0.0955 |
| Other embedding/RoPE/KV/gate/residual | ours | `kv_fp8_encode_bf16_width256_hadamard` | 64 | 0.7511 |
| Other embedding/RoPE/KV/gate/residual | ours | `residual_add_bf16` | 32 | 1.0343 |
| Quantize FP8 | ninfer | `fp8_a8_quantize_kernel` | 576 | 4.5575 |
| Quantize FP8 | ours | `fp8_quantize_bf16_rows` | 640 | 8.2789 |
| Quantize NVFP4 | ninfer | `nvfp4_a4_quantize_kernel` | 448 | 7.6230 |
| Quantize NVFP4 | ours | `nvfp4_quantize_ninfer` | 448 | 10.6426 |

## Reproduction and validation

Run with Python 3.10 or later, for example `/opt/homebrew/bin/python3.13 .omo/notes/prefill-attribution.py /tmp/prefill-attribution-20261030`. Local input directories mirror the two read-only Carrack sources as `ours/` and `ninfer/`. The script prints this report and asserts the two measured NInfer totals and call counts against the independent prior calculation in `.omo/notes/prefill-gap.md`: 567.9257 ms / 4405 calls and 567.1968 ms / 4469 calls. It also asserts two requests, four measured MTP ranges and the target sample boundary. Every selected kernel is assigned exactly once. No GPU commands, builds, GPU locks, git index operations or commits were used. `kb: none`, scoped analysis deliverables only.
