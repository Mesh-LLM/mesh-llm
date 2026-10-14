# Current-default target prefill attribution

Three fresh qwen-model-bench processes per length; each discards its full-prompt warmup, runs one uninstrumented timed repetition with 8 output tokens, then runs a separate fresh-session synchronized CUDA-event prefill capture. Arithmetic means across three repetitions; counts per capture. Percent denominator is mean target prefill wall time, not profile sum.

Raw-token target prefill including final logits and first greedy token; 2048-row default chunks. Capture excludes host allocations/copies and serializes every measured launch. Near agreement with wall time is observed, not guaranteed.

## Provenance and settings

GPU0 only; capacity 40960; BF16 KV verified in every raw report; MTP off; eight output tokens. Every MESH_SPECIALIZE_* variable was removed before setting only SPECULATION=off and STREAM_PROFILE=prefill. No decode/verify graph overrides. Inherited CUDA_DISABLE_PERF_BOOST=1 was retained and recorded. The default 2048-row prefill chunks yield four chunks at 8192 and sixteen at 32767, the last containing 2047 rows.

Verified bundle hashes:
- xtask: `acab92e55ffb01ef66c9181a39674bf7c958b56c9bb75784512b650a4e11a8cf`
- probes.ptx: `f1b02ffbf069f8e6696f0c32bad4cd5e8a426f88027c0f2df8fded0e78646330`

Input hashes:
- `80f8859f383e4b8c369841006dd23ad8353135431a9a87f1263593fb68b85671  /home/ndizazzo/dev/mesh/worktrees/optimization-build-20261013.gx5CMO/qkv-qualification-e/inputs/8192.txt`
- `7c0c7d151c87ee5d768285d01f1177129e53127f0e1b59cdb40e9e7a9486485b  /home/ndizazzo/dev/mesh/worktrees/optimization-build-20261013.gx5CMO/qkv-qualification-e/inputs/32767.txt`

Profiler references:
- `crates/mesh-specialize/src/kernels/cuda/resident_model_bench/stream_profile.rs:3-9,22,80-91`
- `crates/mesh-specialize/src/kernels/cuda/resident_model_bench.rs:124-160,239,245-246`
- `crates/mesh-specialize/src/kernels/cuda/launch_profile.rs:13-15,377-433`

Method reused from KNOWLEDGE/findings/stream-prefill-profile-20261006.md:9-16 and gap-budget-20261013.md:10-12. The old 8192-launch cap is now 65536, so the 32767-token capture completes. Nsight was considered but rejected: it is unavailable on PATH, and synchronized events retain comparability with prior receipts. No NCU or CUDA build was used.

The script ran under systemd-run --user with MemoryMax=40G, ManagedOOMPreference=avoid, the shared GPU0 flock, and a carrack-runs:prefill-attr observer window. Runtime was 4m53s.

## Ranked per-op tables

O and FP8 MLP down share a kernel and grid. The receipt cannot split their times by semantic callsite, so they remain one honest row. Fused GEMM/epilogue rows carry both op classes rather than claiming a separate SiLU or residual timing. All launch-shape groups remain in the raw JSON.

### 8192 prompt tokens

Target prefill wall: **650.406 ms**, samples 650.486, 649.979, 650.752 ms. Profile sum: **649.423 ms**, 99.85% of wall, difference -0.982 ms. 4396 launches per capture. Numerically within 1% of wall, but not the same timing scope.

| Op/kernel family | Op class | Total ms | % target prefill | Count | Per-call us |
|---|---|---:|---:|---:|---:|
| A4 fused gate/up + SwiGLU TMA LDM | A4/NVFP4 GEMM + SwiGLU | 119.586 | 18.39 | 224 | 533.86 |
| attention_prompt_bf16_pipelined | attention | 101.766 | 15.65 | 64 | 1590.09 |
| FP8 A8 paired GDN QKV/Z | FP8 A8 GEMM QKV | 97.455 | 14.98 | 192 | 507.58 |
| A4 down + linear-add TMA LDM | A4/NVFP4 GEMM + linear-add | 65.737 | 10.11 | 224 | 293.47 |
| FP8 A8 O + FP8 MLP down (shared family) | FP8 A8 GEMM O/down | 60.258 | 9.26 | 288 | 209.23 |
| FP8 A8 gate/up + SwiGLU MXF8 | FP8 A8 GEMM gate-up + SwiGLU | 46.649 | 7.17 | 32 | 1457.78 |
| gdn_chunk_ninfer_recurrence | GDN/conv | 33.979 | 5.22 | 192 | 176.98 |
| FP8 A8 attention Q/gate | FP8 A8 GEMM QKV | 23.678 | 3.64 | 64 | 369.96 |
| fp8_quantize_bf16 | other | 12.921 | 1.99 | 640 | 20.19 |
| gdn_qk_norm | GDN/conv | 12.916 | 1.99 | 192 | 67.27 |
| nvfp4_quantize_ninfer | other | 11.077 | 1.70 | 448 | 24.73 |
| causal_conv4_ninfer_prefill | GDN/conv | 10.576 | 1.63 | 192 | 55.08 |
| attention_qk_prepare | attention | 8.474 | 1.30 | 128 | 66.20 |
| attention_gate_bf16 | attention | 7.967 | 1.22 | 64 | 124.48 |
| residual_norm_bf16_v2 | norm | 7.822 | 1.20 | 256 | 30.55 |
| gdn_chunk_ninfer_prepare | GDN/conv | 6.279 | 0.97 | 192 | 32.70 |
| gdn_gating_ninfer_partial_split4 | GDN/conv | 5.074 | 0.78 | 192 | 26.43 |
| embedding_norm_bf16_v2 | norm | 4.939 | 0.76 | 261 | 18.92 |
| FP8 A8 paired attention K/V | FP8 A8 GEMM QKV | 4.579 | 0.70 | 64 | 71.55 |
| gdn_gated_rms_norm_ninfer | GDN/conv | 4.282 | 0.66 | 192 | 22.30 |
| residual_add_bf16 | linear-add | 1.102 | 0.17 | 32 | 34.44 |
| gdn_gating_ninfer_finish | GDN/conv | 0.780 | 0.12 | 192 | 4.06 |
| fp8_a16_head_mma | other | 0.776 | 0.12 | 1 | 775.98 |
| attention_kv_append | attention | 0.641 | 0.10 | 64 | 10.02 |
| fp8_embedding_gather | other | 0.101 | 0.02 | 4 | 25.34 |
| greedy_bf16_tiles | other | 0.006 | 0.00 | 1 | 5.85 |
| greedy_bf16_finish | other | 0.004 | 0.00 | 1 | 4.04 |

Top five: A4 fused gate/up + SwiGLU TMA LDM 119.59 ms; attention_prompt_bf16_pipelined 101.77 ms; FP8 A8 paired GDN QKV/Z 97.45 ms; A4 down + linear-add TMA LDM 65.74 ms; FP8 A8 O + FP8 MLP down (shared family) 60.26 ms.

### 32767 prompt tokens

Target prefill wall: **3711.739 ms**, samples 3715.792, 3707.498, 3711.927 ms. Profile sum: **3724.780 ms**, 100.35% of wall, difference +13.041 ms. 17572 launches per capture. Numerically within 1% of wall, but not the same timing scope.

| Op/kernel family | Op class | Total ms | % target prefill | Count | Per-call us |
|---|---|---:|---:|---:|---:|
| attention_prompt_bf16_pipelined | attention | 1556.956 | 41.95 | 256 | 6081.86 |
| A4 fused gate/up + SwiGLU TMA LDM | A4/NVFP4 GEMM + SwiGLU | 473.395 | 12.75 | 896 | 528.34 |
| FP8 A8 paired GDN QKV/Z | FP8 A8 GEMM QKV | 386.636 | 10.42 | 768 | 503.43 |
| A4 down + linear-add TMA LDM | A4/NVFP4 GEMM + linear-add | 258.948 | 6.98 | 896 | 289.00 |
| FP8 A8 O + FP8 MLP down (shared family) | FP8 A8 GEMM O/down | 239.156 | 6.44 | 1152 | 207.60 |
| FP8 A8 gate/up + SwiGLU MXF8 | FP8 A8 GEMM gate-up + SwiGLU | 183.271 | 4.94 | 128 | 1431.80 |
| gdn_chunk_ninfer_recurrence | GDN/conv | 136.341 | 3.67 | 768 | 177.53 |
| FP8 A8 attention Q/gate | FP8 A8 GEMM QKV | 94.017 | 2.53 | 256 | 367.25 |
| gdn_qk_norm | GDN/conv | 51.674 | 1.39 | 768 | 67.28 |
| fp8_quantize_bf16 | other | 51.585 | 1.39 | 2560 | 20.15 |
| nvfp4_quantize_ninfer | other | 43.824 | 1.18 | 1792 | 24.46 |
| causal_conv4_ninfer_prefill | GDN/conv | 42.255 | 1.14 | 768 | 55.02 |
| attention_qk_prepare | attention | 33.974 | 0.92 | 512 | 66.36 |
| residual_norm_bf16_v2 | norm | 31.186 | 0.84 | 1024 | 30.46 |
| attention_gate_bf16 | attention | 30.086 | 0.81 | 256 | 117.52 |
| gdn_chunk_ninfer_prepare | GDN/conv | 25.067 | 0.68 | 768 | 32.64 |
| gdn_gating_ninfer_partial_split4 | GDN/conv | 20.240 | 0.55 | 768 | 26.35 |
| embedding_norm_bf16_v2 | norm | 19.533 | 0.53 | 1041 | 18.76 |
| FP8 A8 paired attention K/V | FP8 A8 GEMM QKV | 18.327 | 0.49 | 256 | 71.59 |
| gdn_gated_rms_norm_ninfer | GDN/conv | 17.119 | 0.46 | 768 | 22.29 |
| residual_add_bf16 | linear-add | 4.401 | 0.12 | 128 | 34.38 |
| gdn_gating_ninfer_finish | GDN/conv | 3.077 | 0.08 | 768 | 4.01 |
| attention_kv_append | attention | 2.553 | 0.07 | 256 | 9.97 |
| fp8_a16_head_mma | other | 0.776 | 0.02 | 1 | 776.05 |
| fp8_embedding_gather | other | 0.373 | 0.01 | 16 | 23.31 |
| greedy_bf16_tiles | other | 0.006 | 0.00 | 1 | 5.95 |
| greedy_bf16_finish | other | 0.004 | 0.00 | 1 | 3.84 |

Top five: attention_prompt_bf16_pipelined 1556.96 ms; A4 fused gate/up + SwiGLU TMA LDM 473.40 ms; FP8 A8 paired GDN QKV/Z 386.64 ms; A4 down + linear-add TMA LDM 258.95 ms; FP8 A8 O + FP8 MLP down (shared family) 239.16 ms.

## Recommendation

Choose item 5 first. A4 SwiGLU plus linear-add consumes 185.32 ms / 732.34 ms at 8192 / 32767. A hypothetical 10-20% reduction saves 18.53-37.06 ms / 73.23-146.47 ms. These are sensitivity estimates, not an established pair-column speedup.

The current hidden-width FP8 O/down family consumes 60.26 ms / 239.16 ms. Its 320-CTA grid has two waves on 170 SMs if shared memory permits one CTA/SM. Perfectly removing wave underfill gives only 3.54 ms / 14.07 ms before split-K overhead. Actual tail-only split-K savings are not measured. This is a scheduling model, not a profiler-derived tail measurement. The broad split-K receipt was negative and changed tokens (KNOWLEDGE/findings/stream-prefill-fp8-splitk-20261010.md:16-29). Other FP8 projection grids also have tails, but no measured or verified policy extends item 3 to all of them. Do not budget their entire GEMM time as split-K savings.

At 32767, attention is the biggest op by far. Neither item 3 nor item 5 addresses it.

## NInfer comparison

Full NInfer per-op prefill profile: **none found**. Historical standalone NInfer op numbers exist at 512/2048 rows in KNOWLEDGE/findings/ninfer-reference-bench-20261009.md:36-53, revision d44ab584. The 2048-row numbers are relevant to chunk size, not matched whole-prompt times:

| Op | Current 8192 us/call | Current 32767 us/call | Historical NInfer T2048 us |
|---|---:|---:|---:|
| A4 SwiGLU | 533.86 | 528.34 | 544.4 |
| A4 linear-add | 293.47 | 289.00 | 304.8 |

Both current A4 kernels are already slightly faster per call than those historical NInfer numbers. There is no measured A4 parity gap to reclaim at this chunk size; item 5 is recommended for its larger tunable budget, not because a historical 512-row gap still exists. NInfer FP8 A8 linear-add K6144 was 198.3 us, GDN input projection 444.5 us, attention input projection 395.2 us, and RMSNorm D5120 16.4 us at T2048. The current O/down row mixes K6144, K10240, and K17408 work and lacks NInfer fused residual semantics, so a one-to-one comparison would be misleading. Likewise current paired input kernels are not equivalent to NInfer standalone projection benches.

## Cleanup

{
  "active_at_start": [
    "ninfer-qwen38.service"
  ],
  "final_services": {
    "ninfer-qwen38.service": "active",
    "battlecity-comfy.service": "inactive"
  },
  "restore_rc": 0,
  "health_http_code": "200"
}

task-exit.json reports exit_code=0. The console ends EXIT=0. ninfer-qwen38.service was restored active; battlecity-comfy.service remained inactive because it was inactive at start. Health returned HTTP 200. No local repository changes, builds, git index writes, or pushes.
