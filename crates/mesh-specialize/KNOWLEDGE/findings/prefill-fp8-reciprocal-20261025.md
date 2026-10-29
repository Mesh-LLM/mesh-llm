# Standalone reciprocal FP8 prefill candidate, 2026-10-25

Parent checkpoint: host/Linux check and warning-denying Clippy pass, as do PTX
compilation and all 54 focused operator cells with exact candidate-oracle
code/scale equality and guards. Linux oracle tests pass. JIT local memory is
zero. Two reversed-order 8K/16-output pairs show target prefill 0.9973 of control,
but acceptance changes four rounds to five and request wall is 1.0169. Short
output IDs match; this is not a quality gate or a request-speed recommendation.
Memcheck/synccheck pass, zero errors. Racecheck and long-quality qualification remain unrun;
see `../evidence/followup-20261025/`. The worker-only status below is historical.

Status: CHANGED arithmetic, default off, GPU NOT RUN. Worker source-only delivery
in the shared ninfer-direct-runtime checkout. No commits, Cargo, builds, SSH,
GPU execution, service operations, or children were run. Parent owns registration,
compilation, resource inspection, operator/sanitizer checks, and quality gates.
No speedup, exact-control identity, or model-quality claim is made.

## Selection and arithmetic

`MESH_SPECIALIZE_PREFILL_FP8_QUANTIZE=exact|reciprocal`, unset `exact`.
Empty, non-Unicode, and unknown values fail resolution. Selection is process-fixed.
The reciprocal entry is independent of `PREFILL_SMALL_KERNELS` and
`FP8_QUANTIZE_SCHEDULE`; it does not enable GDN row kernels when small kernels
are disabled. Only explicit prefill quantizer calls at K5120/K6144/K17408 select
it. Decode/verify and unsupported widths retain `fp8_quantize_bf16`.
Existing exact row and generic quantizer sources are unchanged. Fused norm/FP8
operations that bypass the standalone helper are not replaced by this flag.

`fp8_quantize_bf16_rows_reciprocal(input: *const u32, codes: *mut u16,
scales: *mut f32, width: u32)` uses the existing quantize launch ABI. Launch
`grid=[rows,1,1]`, `block=[256,1,1]`, zero dynamic shared memory, rows 1..=2048,
width exactly 5120/6144/17408. Input is 4-byte aligned; codes 2-byte aligned;
scales 4-byte aligned. Disjoint allocations cover rows*width BF16 inputs,
rows*width output bytes, and rows FP32 scales and remain live through completion.
No column-tail launch is admitted; selector tests cover neighboring widths.

The positive finite maximum and output `scale=max/448`, zero scale replaced by
one, are retained. Thread zero computes one `div.rn` reciprocal for the row and
broadcasts it through shared memory. Per-pair conversion uses
`cvt.rn.satfinite.e4m3x2.f32`, high element first and low element second.
Input sign bits are reattached after magnitude conversion, including signed zero.

All finite BF16 values, including maximum positive/negative finite and subnormal
rows, are admitted. NaN/Inf remain excluded by the finite-input launch contract.
For scale < 2^-120, both input magnitudes and the reciprocal denominator are
multiplied by 2^24 before reciprocal scaling. This exact binary rebasing keeps
the reciprocal finite even for minimum BF16 subnormal rows; the original output
scale is retained. Normal rows use a rebase of one. The PTX `mul.rn` and `div.rn`
instructions omit `.ftz`; no approximate reciprocal or tolerance relaxation is
used. The extra rounding from reciprocal multiplication is CHANGED arithmetic
and still needs model-quality qualification.

Static source resources: 36 bytes shared, two CTA barriers; 10/12/34 retained
BF16 pairs per thread, literal unrolled indexing. Actual registers, local memory,
shared allocation rounding, and spills are NOT MEASURED. The GPU checker emits
`candidate.resources()` per case; inspect local memory and SASS/PTX before timing.

## Parent wiring and checks

Add `pub(super) mod prefill_fp8_quantize_trial;` to `src/kernels/cuda/mod.rs`.
The trial includes its logical host oracle by path. NVPTX probes already register
the new device sibling. No stream_forward module registration is needed because
`prefill_small.rs` includes its selector by path. Public candidate wrapper is
`kernels::candidate_checks::prefill_fp8_quantize(ptx, device)`.

Register an xtask command, suggested invocation:

```text
xtask specialize prefill-fp8-quantize-check --ptx PATH --device 0 --output NEW_FILE
```

This name is a requested parent registration, not an already available command.
Run normal and memcheck/synccheck/racecheck against the same isolated operator.
The check runs 54 cells: rows 1/7/33, all three widths, six deterministic
patterns covering signed zero, subnormal-only, signed extremes, last-column
maximum, minimum normal, and mixed exponent/sign values. Both candidate and
unchanged row entry are compared to their own independent logical-row oracle
for codes and scale bytes, with zero permitted mismatches, three repetitions,
two poison values, input immutability, and 64-byte input/output tail guards.
It reports finite output, maximum code magnitude, and candidate-vs-exact code
mismatches/max decoded absolute difference without treating changed codes as
an exactness failure. No scalar tolerance is used.

Nearest pure tests are in the selector and oracle files. Linux crate tests will
include them after trial registration. For macOS host coverage, parent may
register these pure modules under `#[cfg(all(test,not(target_os="linux")))]`
in an owned host test registry; no CUDA initialization is needed. Nonfinite,
bad extents, width admission, exact default, and subnormal/zero behavior are tested.
Tests and diagnostics were NOT RUN by the worker under the no-Cargo constraint.

Add assembly inventory entries for candidate shared addressing, reciprocal
broadcast, two barriers, and packed conversion. Parent owns PLAN/knowledge index
updates. Parent-reported pre-edit host/Linux Clippy green and seven untouched
PTX warnings are baseline information, not validation of these changes.
