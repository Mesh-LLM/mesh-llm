# FP8 verify attention v2 (KV_FP8_VERIFY_V2)

Status: IMPLEMENTED, **GPU NOT RUN**. Host checks and the NVPTX build pass; no register, spill, timing or
numeric result exists yet. Flag `MESH_SPECIALIZE_KV_FP8_VERIFY_V2=off|on`, default off, class CHANGED
(split/merge order, single-plane P). `on` requires `KV_FP8_GROUPED=on` and `KV_FP8_VERIFY_MMA=on`; otherwise startup fails.
Unset/off leaves every launch, argument, kernel name, grid and order unchanged.

Evidence base: `evidence/stage3-20261024/round-attribution.md` (main repo, not in this worktree): per MTP4 round at 32K
ours `fp8_kv_grouped_mma_kernel_position` 1.766 ms (16 launches) + `attention_split_reduce_bf16` 0.300 ms = 2.07 ms;
NInfer 0.847 ms target share + a light natural merge. F1b: 255 regs, ~250 B spill.

## NInfer reference (N = ninfer-src/src/ops/softmax_attention)

| Question | NInfer | Ours before |
| --- | --- | --- |
| Split count rule, 5 rows x context | `dense/causal_cache/fp8/plan.cpp:88-98`: tiles = 4 KV heads; budget = SMs (2 SMs-worth if complete groups leave >10% idle, `:11-16,92-95`); target = clamp(budget/tiles,1,256) (`kernels/causal/partition.h:23-26`); min 2^8 keys per split for >1 row (`plan.cpp:98`); `active(visible)=min(ceil(visible/256),target)` (`partition.h:17-20`). 170 SMs: 42 splits max | `ceil(visible/256)` capped at 85 slots, 16-key-fine grid elsewhere |
| Per-split key range | tile-aligned: `first=split*tiles/active`, `end=(split+1)*tiles/active` tiles of 64 keys (`kernels/causal/fp8/grouped_mma.cuh:121-125`) | same |
| Warp layout | 8 warps; 2 row tiles; warps 0-1 QK producers, 6 V loaders (`fp8/schedule.cuh`, `instances.h`; `grouped_mma.cuh:316-320,431-445`); all 8 do PV | same |
| Scales | K scale folded into the score after the QK mma (`:343-346`); Q scale at the same place; V scale in the FP16 dequant (`:440`) | same, V scale in FP32 |
| Probabilities | one FP16 plane, `__floats2half2_rn` (`:395-401`), one `mma_f16` per k-step (`:497-500`) | hi+lo FP16 pair, 2x PV mma and P traffic |
| Merge | `kernels/causal/merge.cuh:12-110`: one block per (head,row); lanes over splits compute max, weight=exp(m-max), denominator once (`:23-39`); each channel then a single weighted sum (`:90-96`) | each thread re-runs a serial online rescale over all slots with 2 exps per split (`attention_split_reduce.rs`) |

## The three largest differences and what v2 does

1. **Spill / live state.** F1b verify keeps hi and lo P fragments (8 more live registers per k-step) and runs the CTA-wide
   barrier Hadamard per packed row. v2 uses one P plane, a warp-per-row transform (no barriers; strides 1..16 are shuffles,
   32/64/128 register pairs) and `.maxnreg 232`. Expected: <=232 registers, 0 local bytes (**unverified**; op check rejects
   any local byte and any register count >232). Also removes 12.6 KiB of shared (78,592 vs 83,712 B).
2. **Split rule and merge kernel.** The grid is capped at 42 splits (SM-count rule) instead of 85, so a 32K round launches
   half the CTAs and writes half the partials; inactive splits write only a 2-word neutral header. The merge computes weights
   once per query and does one weighted sum per channel. Expected: the 0.300 ms merge falls well below that (it read 85x258
   floats serially per thread with 2 expf each; now 42 headers + 42 accumulators with no exp in the channel loop).
3. **Staging.** The first cp.async tile is issued before the query transform so the 32/64-key fetch overlaps it; the V convert
   is one FP16x2 multiply per pair, and P needs one packed store per fragment. Expected: PV mma count halves; kernel
   target 0.85 ms at 32K (NInfer) from 1.77 ms. This is a hypothesis, not a measurement.

Not copied: NInfer's `__launch_bounds__` form, TMA, or any CUDA text; the reasoning above is design only.

## Limits

- SM count is pinned to 170 (`kv_fp8_verify_v2::SM_COUNT`); the driver wrapper has no device-attribute query. Other parts
  still run correctly (the grid only sets work per split) but are not tuned.
- Rows 2..=5 only. Rows 1 keep the F1b decode entry. Prefill and the draft layer are untouched.
- Single-plane FP16 P loses ~11 mantissa bits of probability relative to F1b; the tolerance (2e-2 max, 2e-3 mean BF16) is the
  gate. Capture-safe: grid depends only on capacity; position is read on device; no allocation in a forward.

## Spill fix (ptxas only, GPU NOT RUN)

Bundle qual2 measured both partial entries at `.maxntid 256 .maxnreg 232`: 232 regs, 296 B stack, 292 B spill
(255: 200 B). Reproduced offline: rustc NVPTX `+nightly-2026-09-25`, `-Ctarget-cpu=sm_120a`, ptxas `-arch=sm_120a -v`
on Carrack with the `launch_bounds()` directives inserted. Cause: the fully unrolled 8 (k) x 8 (n-tile) `mma_mxf8` QK
chain, whose fragment loads and swizzled addresses LLVM hoists above the key loop (288 values live into the loop).
Fix: `scores` k-loop bounded by an opaque `mov.u32` so it stays rolled (n-tiles still unrolled); MMA order per
accumulator is unchanged, so the scores and every later value are unchanged. Result: 168 regs at cap 232 (169 at 255),
0 B stack/spill, both entries; `MAX_REGISTERS` stays 232. Tried and rejected: re-deriving the shared base per tile
(340 B spill at 232). KEYS 64->32 and a 255 cap were not needed.

## Reproduction (GPU NOT RUN)

`xtask specialize kv-fp8-verify-v2-check --ptx PATH --device N --output NEW_FILE`: rows {1,2,5} x past {0,2047,8191,32766};
compares v2 (eager and position) to the F1b partial+reduce and to host FP64 on the dequantized cache, with poisoned guards,
finite check, bit-mismatch counts, and per-entry registers/local bytes from `cuFuncGetAttribute`.
