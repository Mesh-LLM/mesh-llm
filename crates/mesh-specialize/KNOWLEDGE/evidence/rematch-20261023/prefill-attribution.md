# Prefill attribution, ours vs NInfer 64d10fbf (FP8 KV, speculation off)

Carrack GPU0, same model file and frozen prompts as the matched run. Ours: `qwen-model-bench` with
`MESH_SPECIALIZE_STREAM_PROFILE=prefill` on the bundle from `a967d9d5f`, env `KV_DTYPE=fp8 KV_FP8_VERIFY_MMA=on
KV_FP8_GROUPED=on KV_FP8_PROMPT_MMA=on SESSION_ZERO=device SPECULATION=off`. NInfer: `nsys profile --trace=cuda,nvtx`
around `ninfer-serve --kv-dtype fp8 --prefill-chunk 2048`, warmup then one timed request; kernels whose launch lies in
the timed request's NVTX `prefill.chunk`-level `prefill` ranges (4 at 8K, 16 at 32K). Script: `prefill-profile.sh`,
`attribute.py`.

Limits: our profiler synchronizes around every launch (per-kernel CUDA events), NInfer's trace is unsynchronized.
Kernel durations are comparable; launch gaps are not counted on either side. Our in-profile total at 32K (3347 ms)
is within 1% of the matched-run prefill (3373 ms), so the synchronization does not distort the totals.

## Totals by family (ms)

| Family | 8K ours | 8K NInfer | 8K delta | 32K ours | 32K NInfer | 32K delta |
|---|---|---|---|---|---|---|
| Attention | 117.7 | 72.1 | +45.7 | 1198.5 | 819.8 | **+378.8** |
| FP8 GEMM + quantize | 253.0 | 234.9 | +18.1 | 997.5 | 918.6 | +78.9 |
| GDN | 74.0 | 58.8 | +15.2 | 296.6 | 235.5 | +61.0 |
| Norms and elementwise | 13.9 | 11.9 | +2.0 | 55.5 | 46.9 | +8.6 |
| NVFP4 MLP | 202.5 | 208.2 | -5.7 | 798.7 | 818.2 | -19.5 |
| Total | 661.0 | 585.8 | +75.2 | 3346.7 | 2839.0 | +507.7 |

## Kernel-level gaps at 32K

| Gap | Ours | NInfer | Delta |
|---|---|---|---|
| Prompt attention main kernel | `attention_prompt_fp8_mma_k_rotated` 1055.4 ms, grid [16,24,7], 256 thr, 99,328 B, 255 regs + 64 B spill | `mxfp8_kv_tiled_mma_kernel` 763.4 ms, grid [16,24,7] and [16,24,4], 256 thr, 99,072 B, 249 regs | **+292** |
| Attention merge | `attention_prompt_fp8_mma_merge` 72.5 ms, grid [2048,24] | `causal_tiled_merge_kernel` 54.2 ms, grid [6144] | +18 |
| Attention Q/K prepare, gate, KV write | `attention_qk_prepare` 33.7, `attention_gate_bf16` 27.3, `kv_fp8_encode*` 6.4, `attention_kv_append` 2.4 = 69.8 ms | `rope_fixed` 1.4, `sigmoid_mul` 4.9, `write_fp8` 1.3, plus its share of `rmsnorm_d128` (13.6 total) | about +55 |
| FP8 MLP gate/up | `fp8_a8_swiglu_prefill_mxf8` 189.3 ms (non-TMA, grid [8704], no smem) | no separate kernel; runs inside `fp8_a8_tma_mma_kernel` (288 thr: 8 consumer warps + producer warp) | part of +79 |
| FP8 A8 activation quantize | `fp8_quantize_bf16` 52.0 ms, 2560 launches | `fp8_a8_quantize_kernel` 18.2 ms, 2304 launches | +34 |
| GDN Q/K norm and gated norm | `gdn_qk_norm` 52.0, `gdn_gated_rms_norm_ninfer` 17.1 ms | `rmsnorm_d128_bf16x2` (shared with attention Q/K norm) 13.6 ms | about +55 |

Matches (not gaps): GDN recurrence 136.7 against 137.8 ms, GDN prepare 25.1 against 24.5, GDN gating 23.4 against 21.8,
GDN conv 42.2 against 50.0 (ours faster), NVFP4 MLP 798.7 against 818.2 (ours faster).

The 8K gaps have the same shape: attention kernel 82.0 against 59.0 ms, merge 18.1 against 12.3, Q/K prepare plus
gate 14.1 against about 5, FP8 quantize 13.1 against 4.5, GDN Q/K norm 13.1.

## BF16 KV (same method)

| Family | 8K ours | 8K NInfer | 8K delta | 32K ours | 32K NInfer | 32K delta |
|---|---|---|---|---|---|---|
| Attention | 94.8 | 76.6 | +18.2 | 1259.9 | 1128.4 | +131.5 |
| FP8 GEMM + quantize | 251.7 | 233.6 | +18.0 | 986.2 | 907.2 | +79.1 |
| GDN | 73.8 | 58.7 | +15.1 | 296.2 | 234.1 | +62.1 |
| Norms and elementwise | 14.0 | 11.8 | +2.2 | 55.4 | 47.3 | +8.1 |
| NVFP4 MLP | 201.8 | 207.2 | -5.4 | 788.1 | 809.0 | -20.9 |
| Total | 636.1 | 588.4 | +47.7 | 3385.9 | 3127.3 | +258.6 |

At 32K the BF16 prompt attention kernel is `attention_prompt_bf16_tiled` 1193.4 ms against NInfer `bf16_kv_tiled_mma_kernel`
1127.0 ms with the same geometry (grid [32,24,1], 128 threads, 98,304 B; NInfer 255 registers). The rest of the BF16
attention gap is the same Q/K prepare and gate kernels as the FP8 case.

NInfer's FP8 attention kernel (763 ms) is 32% faster than its own BF16 kernel (1127 ms); ours (1055 ms) is only 12% faster
than our BF16 kernel. The FP8 path is where NInfer's long-context prefill advantage comes from.

## Raw receipts

`prefill-profile/`: our reports (`ours-*.json`), NInfer server logs and responses, `attribution-table.md`, and
`large-files.sha256` for the four `.nsys-rep` reports and their sqlite exports (37 MB, kept on Carrack until cleanup).
NInfer's server does not exit on SIGINT from the profile script's pattern match; `pp-watch.sh` stopped the BF16 and
32K FP8 servers by PID after their timed response, and the 8K FP8 server was stopped by hand (PID 529778).
