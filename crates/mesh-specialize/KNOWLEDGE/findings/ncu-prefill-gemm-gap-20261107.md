# Nsight Compute: prefill GEMMs vs NInfer at 106 tokens (2026-11-07)

Evidence: `$RT/evidence/ncu-gemm-gap-galaxy-20261107-v1` (ncu 2025.1.0 via `sudo -n`, user-approved; script
`ncu-gemm-gap-v1.sh`). Ours: v8 product with TRIPLE, FP8_PREFILL_BOUNDS and PREFILL_LAUNCH_BOUNDS. NInfer: pinned
2c94555b bench build through the parity adapter. Steady-state launches only; matched by grid and operation.

| GEMM | Ours | NInfer | Time ratio | Instructions |
| --- | --- | --- | --- | --- |
| NVFP4 down (grid 160) | 61.25 us | 62.40 us | 0.982 | 16.39M vs 16.33M |
| NVFP4 gate/up SwiGLU (grid 272) | 102.6 us | 105.9 us | 0.969 | 22.0M vs 20.2M |
| FP8 pair (grid 256) | 82.8 us | 73.2 us | 1.131 | 11.68M vs 9.21M |

Down and SwiGLU are at parity or better at the kernel level. The 17-59 extra loop instructions per tile seen in
static SASS cost 0.3% of executed instructions on down. The short-prompt end-to-end gap was the GPU clock ramp
(bench-clock-lead-20261107.md), not these kernels.

The FP8 pair is the only real kernel gap. It has the same QMMA (2,621k) and LDSM (1,966k) counts as NInfer, but:
- Our mbarrier wait is a tight `SYNCS.PHASECHK.TRANS64.TRYWAIT` / `@!P0 BRA` spin: 494k executions, 27% of stall
  samples. NInfer's wait is `TRYWAIT; @!P0 NANOSLEEP.SYNCS 0x989680; @!P0 PHASECHK; @!P0 BRA`, which is
  `mbarrier.try_wait` with a suspend-time hint, so waiting warps give issue slots to the MMA warps.
- LOP3 2.13M vs 0.54M, from 25 main-loop lines next to the wait address math; BRA 999k vs 281k.

Caveat: ncu fixes clocks and serializes kernels; these are diagnostic times, not benchmarks.
