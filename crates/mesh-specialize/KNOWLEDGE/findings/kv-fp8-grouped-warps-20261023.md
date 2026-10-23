# Eight-warp grouped FP8 attention, 2026-10-23

Lane F1b, base 6fa24091f, follows the F1 pipeline revision. The existing
MESH_SPECIALIZE_KV_FP8_GROUPED=off|on flag remains default off and CHANGED.
No software/OFF attention, append arithmetic, split count rule, or partial layout changes.

## Schedule and arithmetic

Decode now has 256 threads, one producer warp, seven V-loader warps, and eight
PV consumer warps owning 32 channels each. Verify rows 2..5 uses two producer
warps, six loader warps, and four consumers per row tile owning 64 channels each.
The consumer row tile is warp % RowTiles; channel slice is warp / RowTiles.
There is no cross-warp output reduction: each consumer owns disjoint channels,
and only the producer warp of each row tile writes maximum/denominator metadata.
Verify deliberately pads to two row tiles even at rows=2, as requested.

The reference is NInfer 64d10fbf:
- N:ops/softmax_attention/dense/causal_cache/fp8/instances.h:8-16.
- N:ops/softmax_attention/kernels/causal/fp8/schedule.cuh:8-19.
- N:ops/softmax_attention/kernels/causal/fp8/grouped_mma.cuh:27-67,433-496.
- N:ops/softmax_attention/dense/causal_cache/fp8/plan.cpp:88-100.

The logical key tile is 32 for decode and 64 for verify. The 128/256-key split
budget, cap of 85, and tile-proportional partition formula remain unchanged.
The larger verify tile changes floating-point online-softmax grouping and may
move tile-aligned split boundaries by 32 keys, but does not change the split rule.
This is not a bit-exact claim relative to F1. FP8 QK, per-row Q scale, hardware
V conversion, two-part FP16 P, ordered high/low PV MMAs, and the 258-float partial
record are retained. The unchanged independent FP64 check owns the error bounds.

Query preparation uses one channel per thread. The eight Sylvester butterfly
stages and normalization are unchanged; the max reduction first combines channels
separated by 128, then runs the original reduction. Append remains 128 threads.
Producer softmax overwrites its score array and publishes high/low P directly;
consumers load only one 16-key P fragment at a time. This avoids carrying complete
score, P, high-P, and low-P arrays together across PV.

## Shared memory and ordering

All grouped storage is one module-scope extern dynamic shared declaration.
Decode requires 40,320 bytes, verify 83,712. This includes Q, Q scales, 1,024-byte
transform scratch, two code tiles, the FP16 V tile, FP32 K/V scales, both P parts,
and alpha. Host handles opt into the required dynamic bytes before launch.
The first tile is waited before use; the producer/loader barrier ends all current
code reads; next codes are issued before current PV; loop-end wait and CTA barrier
publish next codes and finish V reads. No simultaneous read/write aliases exist.
Inactive splits still write neutral records with a 256-thread stride.

Per-thread output accumulators fall from 64 FP32 values to 16 (decode) or 32
(verify). Decode should fit the <=128-register budget for two CTAs/SM; this is a
compiler expectation, not a ptxas measurement. Verify targets one CTA/SM and its
83,712-byte arena cannot support two CTAs on SM120. Decode's 40,320-byte arena
meets the roughly 50 KiB shared-memory budget for two CTAs. Physical register use,
static compiler scratch, spills, and actual occupancy must be measured on Carrack.

Rust launch preparation inserts entry-specific .maxntid 256,1,1 and
.minnctapersm 2 (decode) / 1 (verify), the same PTX post-processing mechanism
used by existing build-time .maxnreg injection. It runs before Module's CUDA JIT,
so normal benches and the operator check cannot silently omit the bounds.
Unrelated entries are byte-identical. Raw rustc PTX does not contain the inserted
bounds; offline ptxas must apply them to the four grouped entry headers first.

## Qualification

Run xtask specialize kv-fp8-grouped-check with the new PTX. Its fixtures,
independent host FP64 oracle, 20 row/past cases, both position forms, JSON
all_passed result, and max/mean tolerances 2e-2/2e-3 are unchanged. Only its launch
adapter changes to select width-specific entries, 256 threads, and dynamic bytes.

No GPU, ptxas, compute-sanitizer, model quality, or paired timing runs are possible
on this Mac lane. Miri cannot execute NVPTX assembly. The handoff records the six
required local checks and raw PTX inspection. Expected movement is lower grouped
attention latency at short context; no speedup is claimed before matched timing.

## Local receipt

All six required gates exited 0 through the foreground Cargo slot: format, native
and Linux-target mesh-specialize Clippy, 933 library tests, native xtask Clippy,
and nightly-2026-09-25 SM120a NVPTX build. Workspace formatting also passed.
The initial verify codegen materialized a 128-byte score array in local memory;
explicit QK-loop unrolling removed it. All four final entries contain no local
memory declaration. The grouped extern shared symbol is declared exactly once;
each entry retains the initial and loop-end cp.async waits. This is not a proof
of zero ptxas register spills. Output ownership and P-word exchange were enumerated
for both schedules with no overlap and complete coverage.

The NVPTX build retains seven pre-existing warnings in untouched
fp8_a8_prefill_tma_tiles.rs and native_mtp_q8_projection/instructions.rs. The
additional no-console gate exits 1 only on the existing evidence snapshot
KNOWLEDGE/evidence/selected-recurrence-reference-20261017/originals/main.rs
at lines 78, 266, and 284; no changed source contains console printing. Its build
also reported existing aws-lc macOS deployment-target linker warnings.
Rust-analyzer used the macOS target for device files and rejected the PTX ABI;
the target-specific NVPTX build, not those host-target diagnostics, is the gate.
