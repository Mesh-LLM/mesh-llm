# Focused C8 pipeline checker, 2026-10-26

Status: host checker and inactive device entry implemented. Parent compilation,
Linux check and warning-denying Clippy passed; 26 related host tests passed and
the supported Rust PTX build emitted the candidate. Native integrated validation
passed 1,816 engine tests, 193 runner tests, check, warning-denying Clippy and
the supported tool build. All 1,151 source hashes matched after compilation.
GPU equivalence, sanitizers and timing are **UNRUN**, queued as one batch.
The pipeline remains inactive and unqualified.

## Parent integration

The only owner-root addition is `mod pipeline_check` and this wrapper in
`src/kernels/cuda/native_mtp_q8_fc_operator.rs`:

```rust
pub(in crate::kernels) fn run_pipeline(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value>
```

The source spells the return type `Result<Value>` using existing imports.
Parent must register a public kernels route/CLI operator dispatch to this wrapper,
and ensure the supplied PTX includes both
`native_mtp_q8_sliced_k_fc_c8_pipeline` and
`native_mtp_q8_sliced_k_fc_c8`. Device compilation roots, selector, assembly
inventory, enqueue counters, public module roots, and CLI remain parent-owned.
No visibility expansion outside the owned operator root was needed.

## Implemented numerical scope

All cases use full N5120/K10240 packed signed codes, FP16 scales and exact-sized
BF16 activation allocations. The control is **current C8**, never R64/K64/wide.
Both entries launch block `[256,1,1]`, zero dynamic shared memory and actual C8
grid `[320,ceil(T/5),1]`. Each case additionally launches one excess y window to
exercise the uniform early return. Grid x stays exactly 320: the fixed-N kernel
has no contract for out-of-range weight-row CTAs. Short and partial windows test
token-row masking without input padding.

Shapes: T1/2/4/5/6/7/11/127/128/129/2048. For every shape, four deterministic
fixtures cover signed dense dyadic operands (including -128 codes), seeded dense
random signed-byte weights with non-dyadic finite BF16 inputs and FP16 scales,
valid zero-scale/zero-code groups, dense cancellation, and dense BF16 even/odd
ties plus neighbors. The rounding fixture cancels all preceding signed pairs,
leaving `1 or 1+1/128` plus a value below/at/above `1/256`; row signs alternate.
Cancellation and rounding also have all-output analytic gates.

Every case performs 16 launches: normal/excess y grids, two NaN poisons,
control/pipeline, and two repeats without re-poisoning between repeats. Every live
BF16 word must equal the first normal-grid current-C8 snapshot. Repeats, poison
independence and excess-grid equivalence share that exact gate. Nonfinite output,
changed 128-word prefix/suffix guards, or mutation of any byte in codes, scales,
or activations rejects immediately. Input planes are checked after every launch.
Errors include the first exact mismatching token/row and BF16 words. A mismatch
rejects this EXACT experiment; it must not be relabeled CHANGED.

T1 and T5 preserve the existing selected-parent-row sliced scalar reference with
its FP64 mathematical values and error bounds. Signed dyadic, cancellation and
rounding fixtures require exact selected scalar BF16 equality. Random non-dyadic
scalar comparisons are diagnostic because scalar G32 summation cannot certify
MMA internal accumulation; this never relaxes the all-output pipeline/current-C8
bit gate. The reference's export admission and error budgets are unchanged.

The checker reuses `Fixture`, geometry, allocation and rounding helpers. Existing
launch helpers fix entry/token contracts and cannot launch this candidate, so
the local guarded launcher owns the identical five-argument ABI and an armed
whole-context drain. No shared checker or device source was edited.

## Report and limits

The JSON retains device information, JIT log, both function resource records,
full per-case geometry, live-word and run counts, exact comparison results,
guards, immutable-plane checks and independent reference diagnostics. It rejects
a candidate reporting less than 33792 static shared bytes or a function block
limit below 256. Actual JIT shared allocation rounding and register/local-byte
values remain measurements for the parent, not assumed results.

The parent subsequently added `pipeline_check/timing.rs`. Only after the full
44-case matrix succeeds, full mode runs seven alternating current-C8/pipeline
CUDA-event pairs at T2048 using seeded random fixtures, one warmup before each
arm and four measured launches. Timed output bits and guards are checked after
each arm, and immutable inputs are checked after timing. Safety mode omits only
that event loop and retains every numerical, reference, guard and repeat check.
No event or model speedup has yet been measured.

Missing proposal coverage is explicit: T3/9/10/255/256/257/2047, actual resident
FC weights with deterministic non-dyadic inputs, captured real stem activations,
strict memcheck/synccheck/racecheck, emitted instruction overlap analysis,
production dispatch/counters, whole-model state/acceptance/quality and all
performance gates. No complete 18-shape or full proposal qualification is claimed.

## Validation receipt

Read in full: existing `k64_check.rs`, `fixture.rs`, `compare.rs`, sliced-K scalar
reference (including its tests), launch helpers, resident checker and
`draft-fc-next-batch-20261026.md`. Source-level review only. No Cargo, build, test,
PTX, rustfmt, SSH, GPU, service, or git command was executed. Diagnostics and
serial validation belong to the parent. The subsequent parent compilation gates
above do not substitute for pending actual operator and safety execution.
