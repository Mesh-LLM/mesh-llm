# Independent QK address operator oracle, 2026-11-02

V4 host validation and the supported host build passed as reported by the
parent. Device qualification is pending; no device result is recorded here.
The runtime QK address candidate remains unapplied to the product.

## Interface and source contract

The default prefill-attn-vector-io-check retains its single-module v3/VIO
comparison. Optional trailing `--control-ptx PATH` loads frozen and candidate
PTX as separate modules in one context, comparing matching V2, V3, and VIO
entries. V2 uses V2 merge; V3/VIO use V3 merge. No kernel, production selector,
default behavior, or FP64 tolerance changes belong to this oracle.

Inspected owners: `tools/xtask/src/specialize/probe.rs` handles ordered CLI
arguments and exclusive report creation; `prefill_attn_vector_io_check.rs`
binds both supplied PTX SHA256 hashes and rejects empty/identical inputs;
`cuda/prefill_attn_vector_io_trial.rs` owns dual captures; and
`cuda/kv_fp8_prompt_mma_trial.rs` supplies fixtures and independent sampled
FP64 error calculations. Paths here are relative to
`crates/mesh-specialize/src/kernels/` unless otherwise specified.

Each producer runs 56 cases: rows 9/64/127/128/129/513/2048, past
0/2047/8191/30719, random and all-zero Q, with deduplicated splits 1/selected/8.
Both modules consume one frozen-append cache fixture. Each module runs raw=true
twice and raw=false twice with fresh 0xa5/0x5a poison. Active work is exactly
splits*rows*24*258*4 bytes; inactive workspace must retain its own poison.
Active work, full output, and raw-enabled FP32 planes must match across poisons
and modules. Null-raw payload stays poison while work/output match raw-enabled
results. Every launch checks all three end guards and immutable input bytes.
FP64 max/mean limits remain 2e-2/2e-3, with finiteness and repeat checks.

Device partials use `(((split*rows+row)*24+head)*258)`: the four quad lanes
write all 256 channels, and lid=0 writes max/sum. V2 calls partials even for
empty key loops, so empty launched splits are active writes. Host workspace
reserves eight splits; only unlaunched splits are excluded from exact comparison.

## Historical findings resolved in v4

The first dual-module implementation used equal poison in both arms, allowing
shared unwritten locations to compare equal. It also omitted work guards and
the final raw tail from later FP64/null-raw checks. V4 implements distinct-poison
active comparisons, separate inactive-work checks, and complete per-launch
guards. These are implemented source fixes with passing host fixtures, not
GPU-qualified results. Common partition/default checks remain unchanged.

CPU fixtures cover active holes in each plane, legitimate poison-valued and
zero outputs, empty-plane rejection, inactive-work poison, and corruption of
each plane's guard. A residual scope limit remains: snapshots start after
append and do not certify append preserved capacity tails; V codes/scales are
live-prefix allocations. Symbol-only sanitizer dumps cannot establish separate
old/new-module instrumentation when entry names are identical.

## Validation status

Parent-reported Linux v4 results: formatting/check/Clippy passed; 1,904 library
tests passed, zero failed, one existing ignored; one focused CLI test passed.
The supported host build completed. Its xtask SHA256 is
`b1e76b37ce8b117ad3b7649a1c6319c683623237a96c169bcefd0ab8c6b325df`.
The no-console-print check retains the same three archived, pre-existing
println findings. These results were supplied by the parent, not independently
rerun or verified against logs by this note's author.

The parent also executed a real CPU CLI rejection with the validated v4 xtask
and identical PTX in both arms: exit 1, exclusive failure JSON with
all_passed=false and an error containing "must differ", before CUDA context
creation. Evidence root: RT/tmp/qk-identical-cli.XIHVU8. Retained rejected.json
SHA256: `3a9ec4ab68008fe708c5bd16295e6af70d83d2932f012b1b726962794b0990e8`;
command-log SHA256: `c331f762c4eb1be34e9c0287a60afdf4d617726f5fc57c21dfe6fe23c02d7214`.
This parent-reported negative CLI result involved no GPU job and does not
establish positive device-oracle qualification; artifacts were not independently
verified by this note's author.

The earlier device queue was stopped before OUT existed and produced no GPU
samples. Corrected gates are requeued under monitor mon_M9Z8V76791QFCWZN /
bash 393, with QK_ORACLE_XTASK selecting the validated v4/xtask, not v2/v3.
Execution and all device verdicts remain unverified here. No operator exactness,
sanitizer pass, model identity, or speedup is claimed.

## Remaining device gates

Preserve frozen d712 PTX and its external archive/bundle provenance; distinct
PTX hashes alone cannot establish a frozen source revision. Run the optional
dual-module check, default CLI sanity, and scoped memcheck/synccheck/racecheck
through the reviewed device runner under the parent's GPU lock. Require three
entries, 56 cases each, exact active extents, write completeness, inactive-work
poison, immutable inputs, all guards, both FP64 arms, and zero local bytes.
Retain commands, raw reports/logs, real exit codes, hashes, and the separate
nonzero symbol-coverage dump without claiming per-module coverage. Optional
mode provides no timing/model-performance verdict.
