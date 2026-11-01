# 8K target prefill vs NInfer: attribution and limiters (2026-11-01)

Bundle final-bundle-5b38200c8f (default stack including the 65..255-row down tile) against the pinned NInfer
adapter, BF16 KV, MTP off, the final-matrix bf16-off-8192 prompt, chunk 2048. Evidence:
`/data/parity4-evidence-20261025/prefill8k-nsys-5b38200c8f` (nsys, `--cuda-graph-trace=node`; the NInfer adapter is
traced directly because `parity-bench-ninfer` uses `env_clear()`, which drops nsys injection) and
`prefill8k-ncu-5b38200c8f` (ncu `--set full`, 20 launches per engine; ncu needs `sudo -n env -i ...` on Carrack
because `RmProfilingAdminOnly=1`, and sudo strips `LD_LIBRARY_PATH`).

Measured prefill: ours 622.6 ms span / 621.4 ms kernel, NInfer 594.0 / 592.1 (ratio 1.049). Both are kernel-bound.

| Area | Ours ms | NInfer ms | Delta |
|---|---|---|---|
| NVFP4 MLP (gate/up + down + quantize) | 218.9 | 209.5 | +9.3 |
| FP8 projections (all shapes + quantize) | 239.6 | 235.4 | +4.2 |
| Prompt attention kernel | 79.7 | 76.1 | +3.6 |
| Attention side kernels (norm, rope, gate, kv write) | ~5.1 | ~4.6 | ~+0.5 |
| GDN prefill | 64.1 | 59.2 | +4.8 |

Per launch, every large kernel is within about 7% of NInfer's counterpart and uses the same grid:
FP8 producer 1036 CTAs 530.0 vs 508.6 us, 320 CTAs 184.2 vs 191.4 us (ours faster); FP8 SwiGLU 2176 CTAs
1176.5 vs 1101.0 us; NVFP4 down (40,8) 333.6 vs 304.2 us; NVFP4 gate/up (272,8) 605.7 vs 592.9 us;
prompt attention (32,24) 1250.9 vs 1203.4 us.

## NVFP4 down: limiter is MMA issue density, not bank conflicts

ncu on the (40,8) down kernel: ours 2.80 M shared bank conflicts per launch vs NInfer 1.40 M, SM throughput
73.1% vs 80.3%, memory 66.8% vs 65.7%. The excess comes from the 32-bit scale-word `LDS` (lanes at `(lane/4)*16`,
four lanes per bank; `nvfp4_a4_swiglu_tma/fragment.rs` `Lanes::new`). The stall breakdown shows it does not
cost time: short-scoreboard (shared) stalls per issue are 0.278 ours vs 0.250 NInfer. NInfer stalls *more* on
math-pipe throttle (5.74 vs 3.98 per issue), so it keeps the tensor pipe busier; ours loses issue slots to
wait (3.47) and branch-resolving (0.43) stalls around the per-tile barrier and the thread-0 TMA refill. NInfer's
384-thread warp-specialized layout (dedicated producer warpgroup) is the difference. Our `_ws` port of that
layout measured 19% slower on 2026-10-10 because the 168-register cap spills
([prefill-gemm-regs-20261011](prefill-gemm-regs-20261011.md)). A spill-free warp-specialized down kernel is the
remaining lever. Removing the scale-word conflicts alone is not expected to help (cf. the rejected STS.64 Q
staging fix, [prompt-q-bank-conflicts-20261031](prompt-q-bank-conflicts-20261031.md)).

## Not a target

The attention side kernels are within ~0.5 ms: NInfer runs q/k RMSNorm, RoPE, `sigmoid_mul` and the KV write as
separate launches (`src/models/qwen3_5/execution/text.cpp:168-179`). An earlier +3.3 ms reading compared our
fused kernel against only part of NInfer's set.

## GDN prefill (+4.8 ms)

Per launch at 8K (192 launches each): recurrence 182.3 vs 179.8 us (parity), causal conv 57.0 vs 65.5 us (ours
faster), gating 27.8 vs 28.7 us (parity). Two gaps remain. Chunk prepare costs 40.4 vs 32.9 us (+1.4 ms). The gated
RMSNorm costs 25.1 vs 18.0 us (+1.4 ms): ours is `gdn_gated_rms_norm_ninfer` (24,576 CTAs x 4 warps), NInfer
`rmsnorm_d128_bf16x2_kernel<SiluGated, 256>` (12,288 CTAs x 8 warps, `ops/normalization/rmsnorm/kernel/warp.cuh:79`,
dispatched by `silu_gated_rmsnorm`, `rmsnorm.cpp:21`). Load, reduce and store structure is the same. The 8-warp
geometry was already tried as `gdn_gated_rms_norm_ninfer_rows` and measured slower at 32K (19.0 vs 16.0 ms,
[prefill-small-kernels-20261023](prefill-small-kernels-20261023.md) R1), so block size is not the lever. Our SiLU
uses IEEE `div.rn.f32`; a cheaper division would be a CHANGED candidate worth at most ~0.2% of prefill.
