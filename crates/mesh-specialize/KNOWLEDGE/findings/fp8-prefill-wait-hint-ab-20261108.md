# FP8 prefill mbarrier wait-hint candidate: seven-pair A/B (2026-11-08)

Status: NOT PROMOTED. Measured parity in every cell; correctness and sanitizers clean. The candidate stays opt-in and
uncommitted to the default path.

## Candidate

`MESH_SPECIALIZE_FP8_PREFILL_WAIT_HINT=on` replaces the default `t64r128` pair entry `fp8_a8_prefill_tma_mxf8_pair`
with `fp8_a8_prefill_tma_mxf8_pair_wait_hint` (`kernels/nvptx/fp8_a8_prefill_tma_wait_hint.rs`): `mbarrier.try_wait`
with suspendTimeHint 10,000,000 ns on the full and empty barriers (NInfer's 0x989680), plus per-lane swizzle offsets
hoisted out of the K loop (loop OR count 26 -> 1). It came from the Nsight Compute comparison
(`ncu-prefill-gemm-gap-20261107.md`): the FP8 pair at grid 256 was 82.8 vs 73.2 us (1.131x), with a tight mbarrier
spin at 27% of stall samples where NInfer backs off, and about 1.6M extra LOP3.

## Run

- Host: Carrack GPU0 RTX 5090, under `/tmp/mesh-specialize-gpu0.lock`, comfyui-mcp inactive before and after.
- Product: `candidate-gates-20261107-wh-v1/product` (gates wh-v1 fail=0; 67 registers, 0 spills).
- Evidence root: `evidence/fp8-wait-hint-galaxy-20261107-v1` (SHA256SUMS verified 2026-11-10).
- Both arms carry the C2 opt-ins `MESH_SPECIALIZE_FP8_PREFILL_TRIPLE=on` and `MESH_SPECIALIZE_FP8_PREFILL_BOUNDS=on`,
  clock lead 5000 us, legacy timing, speculation off, stream execution, canonical target off.
- Seven alternating off/on pairs per cell with a fresh process per run, at prompt lengths 106/192/512 for BF16 and FP8 KV.
- The selection receipt confirms the arm switch reached the kernel: the second prefill TMA resource entry is 67
  registers with the hint on and 93 with it off, and the opt-in is recorded as `on`/`off` in `benchmark_opt_ins`.

## Result (`summary.tsv`)

| KV | Prompt | Pairs | Median prefill on/off | On faster | Median decode on/off |
|---|---|---|---|---|---|
| BF16 | 106 | 7 | 1.0001 | 3/7 | 1.0001 |
| BF16 | 192 | 7 | 1.0000 | 3/7 | 0.9999 |
| BF16 | 512 | 7 | 1.0000 | 3/7 | 0.9999 |
| FP8 | 106 | 7 | 1.0000 | 4/7 | 0.9999 |
| FP8 | 192 | 7 | 1.0000 | 2/7 | 1.0001 |
| FP8 | 512 | 7 | 1.0003 | 3/7 | 1.0001 |

Correctness: the bitwise check against the default pair passed ten plain repetitions, plus memcheck, racecheck and
synccheck (`check-*.json`, all `passed=true`, exit 0). Generated and prompt token IDs were identical within every pair.

## Interpretation

The isolated kernel gap the profiler showed does not appear end to end. The suspend hint and the hoisted offsets
remove the spin and the extra logic ops, but at these prompt lengths the pair launch sits on a path whose wall time is
unchanged within noise (all medians within 0.03%). The spin is therefore not what limits 106-512-token FP8
prefill. The remaining FP8 short-prompt gap must come from elsewhere, for example the N=5120 grid and split
differences listed in `fp8-prefill-ninfer-schedule-20261107.md`.

## Limitations

- Kernel-level time with the hint on was not re-profiled with ncu, so the in-kernel effect is unmeasured.
- Only prompt lengths up to 512 were measured; 8K was not.
- This is an opt-in A/B on one host and one GPU, not a C2 parity cell.
