# Selected recurrence host reference

Historical implementation checkpoint: host implementation and deterministic
conformance tests only, then unstaged at baseline HEAD
`372ec24ad3c4987a4c21d75ec926800b94c8d45f`. Compilation and host tests are NOT
GPU arithmetic qualification. The later bounded retained-fixture qualification
is recorded below; it does not broaden this historical host-test evidence.

## Independence and API

`gdn_selected_recurrent_reference::run(&Input, &S0, &Shape)` accepts independent
prepared Q/K FP32, full convolved QKV BF16, beta BF16, decay FP32, and initial
state only. It returns owned complete states for prefixes zero through rows,
FP32/BF16 readouts, and independently derived scalar delta expectations.
No production recurrence, fold, delta, CUDA helper, or old ordered reference
constructs an expectation. Existing OrderedF32, WideF64, and replay references
are unchanged. WideF64 still widens dots only, not the full state computation.

Bounds are rows 1..=5, width128, keyheads 1..=64, valueheads 1..=256, with
valueheads divisible by keyheads. Extents use checked arithmetic before indexing.
All supplied words, including unused Q/K planes in full QKV, must be finite.
Beta and decay admit the closed interval [0,1]. Maximum retained prefix state
payload is 96 MiB, plus a 16 MiB working state and bounded row output buffers.

Q/K layout is `[row,key_head,128]`. Value head h uses key head
`h / (value_heads / key_heads)`. QKV has row stride
`(2*key_heads+value_heads)*128`, with V offset `2*key_heads*128`.
State is `[value_head,key,column]`. Output and delta are `[row,value_head,column]`.
No renormalization, query scaling, or decay recomputation occurs.

Each column models all32 lanes. Lane l owns keys `4*l+c`. Prediction uses four
dependent FP32 FMAs from positive zero on undecayed state. XOR stages16,8,4,2,1
each read a previous-stage copy and perform separate FP32 addition. Every lane
computes its own `beta * fma(-decay,prediction,V)`, with rounded multiplication.
Every owned state entry uses `fma(decay,oldstate,rounded(delta*key))`.
Updated-state query readout uses the same FMA and butterfly schedule. Scalar
record and readout select lane `column % 4`; there is no broadcast assumption.
Every FMA result, chain step, butterfly step, rounded product, state, delta,
readout, and BF16 result must be finite. Fused internal products are neither
separately rounded nor separately rejected. Errors retain operation, row, head,
key, column, lane, and butterfly stage context where applicable.

BF16 conversion independently uses bits + 0x7fff + retained LSB, then high16.
It rejects nonfinite input and BF16 overflow and preserves signed zero.

`history_prefixes(&HistoryInput)` independently returns last-three-row windows
of `[H0,p0,...]`. Inputs are BF16 H0 and supplied projected rows, never convolved
QKV. Rows are1..=5 and width1..=49152. Prefix zero copies H0 exactly. This checks
history shifting only, not projection, convolution, or preparation arithmetic.

## Host evidence

Host: macOS aarch64, rustc1.98.0 `88d9e12ae`, LLVM/compiler environment inherited
from the repository. No GPU, SSH, PTX compilation, external fetch, or model run.
Host assumptions are correctly rounded FP32 FMA, nearest-even multiplication
and addition, and gradual underflow without FTZ/DAZ. The subnormal and cancellation
tests check selected examples on this host, not every operand or another platform.
No unsafe code, FFI, logging, artifact parsing, recorder, executable, or dispatch
change was added. Miri and sanitizers were not run and no soundness claim follows.

21 new tests exercise the shared implementation. They cover asymmetric rows,
heads, keys and columns, ratio mapping, key-major state, full QKV stride versus
packed V, rows1/2/5, prefix ownership, initial signed zero, a hand-computed gated
five-row trajectory, gate endpoints, fused cancellation, finite FMA results whose
internal product overflows, subnormal products, BF16 even/odd ties/carry/signed
zeros, nonfinite inputs, and finite FP32/BF16 overflow rejection. Comparisons use
exact bits or BF16 words, never float PartialEq or tolerance. The cancellation
butterfly has independently known all-lane result1. A test supplies distinct lane
predictions to prove state updates do not broadcast one lane's delta.

Mutation checks temporarily changed the actual shared scalar selector to lane0
and the actual shared butterfly to in-place lane iteration. Each corresponding
single test executed and failed, exit101. Both mutations were restored; the final
targeted suite passes21 tests, exit0. Distinct lane selection is tested directly
because finite butterfly sums can coincide across lanes.

All Cargo commands ran serially through prefix
`MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld`, with `--offline`:

| Cargo arguments after the prefix | Exit / observation |
| --- | --- |
| `cargo test --offline -p mesh-specialize --all-features --lib gdn_selected_recurrent_reference` | 0,21 passed,784 filtered |
| `cargo test --offline -p mesh-specialize --all-features --lib` | 0,805 passed |
| `cargo check --offline -p mesh-specialize -p xtask --all-targets --all-features` | 0, no warnings |
| `cargo clippy --offline -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings` | 0, final run |
| `cargo check --offline -p mesh-specialize --all-features --target x86_64-unknown-linux-gnu --lib` | 0, four existing kv_v_format warnings |
| `cargo check --offline -p mesh-specialize --target x86_64-unknown-linux-gnu --tests` | 0, existing from_environment warning |
| `cargo clippy --offline -p mesh-specialize --all-features --lib --target x86_64-unknown-linux-gnu -- -D warnings` | 101,13 known untouched baseline errors |

Initial host validation found a context-field dead-code warning and four new
test-style Clippy errors. Explicit context field formatting and test-only style
fixes resolved them without allowances. Linux strict failures remain the same
four kv_v_format dead-code errors plus manual_contains, explicit_auto_deref,
drain_collect, two type_complexity cases, collapsible_if,
manual_is_multiple_of, chunks_exact_to_as_chunks, and layers::gdn cognitive
complexity. No new reference error appears. The separately documented all-feature
Linux validation-binary crate::kernels import failure remains unresolved; that
broader command was not rerun. Linux checks typecheck only, not execute tests.

Normal `rustfmt --edition 2024 --config skip_children=true` applied only to owned
Rust paths, followed by the same command with `--check`, exit0. No width override
or unrelated formatting. `MACOSX_DEPLOYMENT_TARGET=26.0 just no-console-print`
exited0. Pure LOC counts: registration71, reference101, arithmetic76, history47,
validation104, test fixture61, arithmetic tests166, layout tests123, prefix tests56,
rejection tests156. Every module is below250.

LSP diagnostics were requested for every changed Rust file. The implementation,
registration, fixture, layout tests, prefix tests, and validation return clean.
The analyzer still reports impossible array indexing/coercion errors in arithmetic
tests and rejection tests, such as expected `&[u16]`, found `&[u16;6]`. Explicit
element types and repeat requests did not clear these analyzer errors. Actual host
compilation, warning-denying Clippy, test execution, and Linux test typecheck pass.
No blanket clean-LSP claim is made.

Architectural review: modules own recurrence, arithmetic, input admission, history,
or scoped tests. Typed slices cross the entry boundary with exact extent/domain
checks; no JSON or untyped value enters the computation. No numeric casts,
allowances, non-test unwraps, speculative fallbacks, or production changes.

## Historical bounded STOP

At the implementation checkpoint, the next stage had not been performed. It
would compare one complete immutable retained
two-row prepared fixture against every prefix state, FP32/BF16 output, and
recorded-delta expectation bitwise. Fixture identity must bind all prepared
operands and S0/H0/projected rows. The retained remote report SHA256 is
`fe173c56746b4246eaf3ce99638eb8a8b46ec3dece90393e99939006f507610e`;
it was not fetched or consumed at that checkpoint. Any mismatch, nonfinite result, or
missing data stops qualification. No tolerance widening or omitted arrays.

Cross-platform/GPU arithmetic remains UNQUALIFIED. No all-layer capture, new
kernel, model quality gate, safety claim, native recovery, throughput, or admission
claim follows. Original serial-M1 compatibility FAIL, strict cases,
`all_passed=false`, native admission, CLI failure propagation, and failed receipts
remain unchanged.

## Bounded retained-fixture qualification, 2026-10-17

On arm64 macOS with rustc 1.98.0, one immutable prepared two-row layer00 fixture
admitted all 26 raw arrays. One independent reference call supplied ten expected
binaries for 20 exact comparisons covering 6,481,920 words and 25,657,344 bytes.
All comparisons passed with no unexecuted components. The input report SHA256
is `fe173c56746b4246eaf3ce99638eb8a8b46ec3dece90393e99939006f507610e`.

The parent independently verified all 26 arrays, ten expected binaries, twenty
comparisons, and history mapping. General reviewer `bg_5bd12858`, session
`ses_eb38264afffdYyO8aHWDiZM08l`, independently verified the retained qualification
and approved only this one-host, one-fixture scope. The reviewer also recomputed
the results using independent Python `fmaf` and explicit FP32 reductions.
Source-only review `bg_d03271e3` and the 21 host tests above are separate evidence,
not substitutes for the retained-fixture comparison.

The [sealed evidence package](../evidence/selected-recurrence-reference-20261017/README.md)
preserves the initial temporary-driver build exit101 separately from the final
build, negative-check, and qualification exits0. Original runner/source bindings,
logs, and failed receipts remain byte-identical. The full report and 37 excluded
arithmetic arrays/report files remain external and hash-bound. Package verification
checks retained integrity and semantics; it does not rerun arithmetic.

This qualifies only one host and one fixture. It does not qualify cross-platform
or general floating-point behavior, numerical or model quality, all layers, native
recovery, performance, sanitizers, or Miri. Original serial-M1 strict failures,
`all_passed=false`, `native_mtp_admitted=false`, and CLI failure propagation remain
unchanged. No diagnostic or preserved failure becomes recovery qualification.
Item24 remains incomplete.
