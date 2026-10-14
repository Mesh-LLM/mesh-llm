# A4 per-op GPU times

Nsight Systems CUDA GPU activity durations on both sides; three fresh processes per side/op. Ours excludes the first 224 warmup launches and includes 224 timed launches. NInfer per-op bench capture range contains one warmed cold-L2 launch per process. Median is median of process per-launch medians.

| Op | Side | Median us | Mean us | Launches |
|---|---|---:|---:|---:|
| SwiGLU | ours | 547.199 | 543.138 | 672 |
| linear-add | ours | 300.959 | 298.142 | 672 |
| SwiGLU | NInfer | 2848.790 | 3289.798 | 3 |
| linear-add | NInfer | 3263.641 | 3257.558 | 3 |

SwiGLU: ours/NInfer = 0.1921, ours faster.

linear-add: ours/NInfer = 0.0922, ours faster.

## Kernels and shapes
- SwiGLU ours: nvfp4_a4_swiglu_prefill_tma_ldm; {'rows': 2048, 'K': 5120, 'N': 34816, 'output_N': 17408}
- linear-add ours: nvfp4_a4_linear_add_prefill_tma_ldm; {'rows': 2048, 'K': 17408, 'N': 5120, 'output_N': 5120}
- SwiGLU NInfer: void ninfer::ops::detail::nvfp4_a4_tma_kernel<ninfer::ops::detail::Nvfp4ScheduleInstance<ninfer::ops::detail::Nvfp4A4TmaMmaSchedule<(int)256, (int)3, (int)1, (CUtensorMapL2promotion_enum)0>, (int)5120, (int)0, (bool)0>, ninfer::ops::detail::SwiGluTokenMajorMmaEpilogue, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::SwiGluTokenMajorMmaRows<ninfer::ops::detail::Nvfp4ScheduleInstance<ninfer::ops::detail::Nvfp4A4TmaMmaSchedule<(int)256, (int)3, (int)1, (CUtensorMapL2promotion_enum)0>, (int)5120, (int)0, (bool)0>>>(ninfer::ops::detail::Nvfp4A4TmaDescriptors, float, T2, T3, int, int, int, int); {'rows': 2048, 'K': 5120, 'N': 34816, 'output_N': 17408}
- linear-add NInfer: void ninfer::ops::detail::nvfp4_a4_tma_kernel<ninfer::ops::detail::Nvfp4ScheduleInstance<ninfer::ops::detail::Nvfp4A4TmaMmaSchedule<(int)256, (int)3, (int)1, (CUtensorMapL2promotion_enum)0>, (int)17408, (int)0, (bool)0>, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::Nvfp4IdentityRows>(ninfer::ops::detail::Nvfp4A4TmaDescriptors, float, T2, T3, int, int, int, int); {'rows': 2048, 'K': 17408, 'N': 5120, 'output_N': 5120}

## Limitations
- NInfer synthetic operands and 256 MiB L2 flush, ours real model weights and prompt; same shapes but not identical workload/cache context.
- NInfer one measured launch per process; ours 224 per process.
- Ours requires at least 2 output tokens; decode kernels excluded. No MTP; ours default bf16 KV. NInfer isolated op has no KV.
- This measures baseline gap, not a pair-column candidate speedup.

## Interpretation

Threshold verdicts describe these captured samples only, not a qualified steady-state model comparison.

NInfer SwiGLU samples are 541.445, 6479.160, and 2848.790 us. The first is within 1.1% of ours, while later samples are much slower. NInfer linear-add samples are 3235.988-3273.045 us versus ours about 301 us. Cause unverified; synthetic operands/cache context and sparse capture limit comparison.

Inconclusive: do not use anomalous sparse NInfer timings to claim a 5x-11x advantage or dismiss pair-column candidates.
