# Candidate Q8 prefill direct operator source

Status on 2026-10-13: source handoff only. No registration, Cargo, compiler,
formatter, SSH, GPU, sanitizer, timing, selector, teacher, or default edits.
Revision and PTX identity remain parent-owned. GPU, driver, clocks, registers,
spills, execution results, and runtime are not measured.

## Private API and dispatch

The parent must register `cuda/candidate_q8_prefill_trial.rs` privately.
It exports only these crate-private entry points:

```rust
pub(crate) fn run_fc(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value>
pub(crate) fn run_kv(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value>
```

FC launches only `native_mtp_q8_fc_r64t128` with five arguments, full
codes `[5120,10240]`, FP16 scales `[5120,320]`, BF16 input `[T,10240]`,
BF16 output `[T,5120]`, grid `[80,ceil(T/128),1]`, block `[256,1,1]`,
static shared 10496 bytes, and dynamic shared zero.

KV launches only `native_mtp_q8_kv_c128_pair` with six arguments, full
codes `[14336,5120]`, scales `[14336,160]`, input `[T,5120]`, and two
separate BF16 outputs `[T,1024]`. Full parent bases are never pre-offset.
The entry selects K6144 and V13312. Grid is `[64,ceil(T/128),1]`, block
`[256,1,1]`, static shared 18432 bytes, and dynamic shared zero.

Both paths require sm80+ and validate compiled static shared bytes and maximum
block threads before submission. Reports include device identity, PTX SHA256,
JIT log, actual compiled resources, launch geometry, and all checked extents.
The pool's actual environment interpretation is recorded without changing it:
only `MESH_SPECIALIZE_DEVICE_POOL=off` disables the current driver pool.
Use fresh parent processes for default, explicit on, and off runs.

## Arithmetic proof before execution

Two separately named fixtures run at T1/5/6/7/15/16/17/127/128/129,
255/256/257, and 2047/2048. T1/T5 here are direct candidate checks, not a
change to existing T1/T5 kernels or model admission. Model prefill stays T>5.

The boundary fixture has seven logical nonzero terms per parent row, at
columns 31, 32, 63, 64, 96, a row-dependent interior G32 column, and K-1.
Codes include -128, 127, -1, and a parent-row signature `1 + row % 61`.
Scales are -1, 1/2, 1, -1, 2, and 1/256. Every other group has nonzero
127 codes with alternating positive/negative zero scales. Selected groups zero their other codes.
The 64/96 terms cancel through signed scales. Input cycles through signed
zero, half, one, and two by logical column and token, with eight token classes.
The full KV parent has live row-distinguishing decoys outside K/V, including
near the offset boundaries. No tile, warp, lane, fragment, or swizzle map
appears in the analytic expectation.

The tie fixture has code 1 at column 0 with scale 1 and code 1 or 3 at
column 32 with scale 1/256. Tokens with activation +1 and -1 produce
positive and negative even/odd BF16 midpoint cases. Tests pin their RNE
results to `3f80/3f82/bf80/bf82` independently of GPU observations.

All activations are multiples of 1/2 and all scales are multiples of 1/256.
Each nonzero-scale G32 contains at most two nonzero products. Their products
and intermediate dots are multiples of 1/2 with absolute value at most 508.
Zero-scale groups may have 32 products; their absolute partial sums are at
most 8192 and also exactly representable. Every scaled sum
is a multiple of 1/512. The sum of absolute numerator contributions is below
2^20, safely below FP32's 24-bit significand. Thus all intermediate group
dots and ascending scaled sums are exact, even before cancellation. The
integer oracle accumulates numerator units and applies one BF16 RNE conversion.
Zero starts at positive FP32 zero. No observed-error tolerance exists.

The oracle table computes all rows for eight token classes once per fixture.
Every live output uses its logical token/row expectation. Independent FC
`run` cross-checks eight selected rows across eight tokens. Independent KV
`run` cross-checks all K/V rows for two nonzero token classes. This bounds
KV dense-reference work to 20,971,520 column visits per fixture rather than
T2048 times all K/V rows. Fixture construction is linear in full parent size;
full readback/comparison is linear in live output and input bytes.
These fixtures do not certify arbitrary real-model reduction equality.

## Poison, lifetime, and failure behavior

Every complete live output plane gets NaN `7fc1`, then NaN `ffc2` on separate
runs. Each initialization has two launches on the same buffers, with the
second launch neither reallocating nor re-poisoning. Every output word is
checked on all four launches. Each output allocation has a 256-byte aligned
prefix guard and 256-byte trailing guard, both `5a93`. Inputs have exactly
their full logical extents, without token padding. Every input byte is read
back and checked unchanged after each launch.

All device allocations exist before the local completion guard is armed.
The guard arms before the first upload. Its declaration after all owners
makes it drain before buffers can destruct on Result errors or unwinding.
The module and context remain borrowed outside the case. Every launch uses
an unconditional context synchronization, including pool-on runs. An uncertain
drain error or panic exits the process with code 70 before owner destruction;
the guard emits no diagnostics. Rust's process-wide panic hook remains outside
this module's control and can report a panic before unwinding begins.
No unsafe out-of-bounds launch is used for malformed boundary testing.

JSON contains counts, hashes, and first mismatch only, never tensor arrays.
An arithmetic failure returns `all_passed=false` with receipts. CUDA submission
errors return Err only after the guard drains or terminates. Successful drains
permit ordinary input/output/module/context cleanup.

## Parent validation commands and remaining gates

After private registration, the parent can run its authorized commands:

```sh
cargo fmt -p mesh-specialize
cargo test -p mesh-specialize --lib candidate_q8_prefill_trial
cargo check -p mesh-specialize
cargo clippy -p mesh-specialize --all-targets -- -D warnings
```

The parent must supply the private runner/CLI registration. No new CLI name
is asserted here. Invoke each API with the frozen all-candidate PTX in fresh
default/on/off processes, then repeat with Compute Sanitizer memcheck,
synccheck, and racecheck. Record command, source/PTX hashes, device, driver,
toolchain, exit status, and complete report. Reject any false case/run/plane
or input check. This worker did not execute any of those commands.

Anticipated runtime is bounded but unmeasured. There are 30 cases and 120
launches per API. KV independent reference work and repeated full-parent
readbacks can dominate CPU time; sanitizer instrumentation can dominate GPU
time. Allocate operational timeouts separately, retain timeouts as incomplete
evidence, and never widen arithmetic budgets to recover a run.

Real-parent activations, model state/cursors, rejection/EOS, long quality,
peak memory, and paired full-request performance remain separate gates.
No throughput or promotion claim follows from this source or its fixtures.

LSP was requested for all seven new Rust files. It returned no diagnostics for
the entry and report modules and `unlinked-file` hints for the remaining files.
No linked type-check or execution evidence is established. Source counts using
`rg -c '^\s*[^\s/]'` are 17..96 lines per Rust file, below 250 even including
attributes and brace-only lines. Files separate fixture construction, analytic
arithmetic, CUDA submission, completion, reporting, and pure tests. The only
new unsafe operation is the frozen-ABI launch; no numeric casts or production
unwrap/expect calls were added. Parent formatting, Clippy, tests, and GPU checks
remain required before qualification.

Source removed in this change (refactor(mesh-specialize): drop unregistered host trial sources); see git history.
