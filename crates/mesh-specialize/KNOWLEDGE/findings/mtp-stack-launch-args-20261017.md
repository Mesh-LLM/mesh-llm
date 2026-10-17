# Native MTP stack launch arguments

Status: independently approved for retention as a host-allocation simplification,
with bounded GPU identity and timing qualification below. Base revision
`236cfaf60ad081d53ce30c541fd3fdb992a75d37`, 2026-10-17. No speed claim.

## Historical host-only checkpoint

Initial host: aarch64-apple-darwin, rustc 1.98.0, LLVM 22.1.8.
At this checkpoint GPU identity, driver, clocks, model identity checks, sanitizers,
and timing were PENDING. No SSH or GPU commands had run for this checkpoint.

`activation.rs` replaces four argument-vector construction sites with fixed
arrays through an activation-only packing module. ABI order remains three u64
device pointers plus one u32 for `run`, two u64 plus two u32 for paired SiLU,
two u64 plus six u32 for gather, and three u64 plus two u32 for concat.
All pointees remain in caller-owned locals until `Function::launch` returns.
The packers return addresses of borrowed storage, never addresses of moved locals.
The driver consumes host argument values synchronously in `cuLaunchKernel`;
device buffers retain their existing asynchronous completion ownership.

From `execution/stem.rs`, `attention_ops::prepare`, `attention.rs`, and
`execution/feed_forward.rs`, a default M1 forward removes six host Vec
constructions: concat once, gather three times, attention gate once, and paired
SiLU once. These are NOT six GPU allocations. Functions are already cached and
device pooling already exists. The 41 logical Buffer requests and 26 kernel
launches are unchanged. Device-allocation behavior is unchanged; host launch-
argument Vec allocations are removed. No inference, arithmetic, default, flag,
launch-dimension, function-lookup, copy, wait, or error-drain behavior changes.
Suffix scratch and teacher hidden ownership, Pending, ChainCompletion, and its
exit-70 failure policy remain unchanged.

## Local receipts

Logs and standalone regression drivers are under
`/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/opencode/`, prefix `mtp-stack-`.
Cargo commands use `MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld` and run serially.

| Check | Observed result |
| --- | --- |
| `cargo test -p mesh-specialize --all-features --lib mtp_activation_launch_args -- --nocapture` | exit 0, 6 passed; actual production packers feed a synchronous typed-dereference sink, distinct sentinels, 32 fresh fixtures per ABI, error return and caught unwind followed by repacking |
| `cargo check -p mesh-specialize -p xtask --all-features` | exit 0 |
| `cargo clippy -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings` | final exit 0; initial exit 101 for two new test-style lints, corrected without suppressions |
| `cargo test -p mesh-specialize --all-features --lib --quiet` | exit 0, 745 passed |
| `cargo test -p xtask --quiet` | exit 0, 137 passed |
| Standalone rustc test driver with path-imported unchanged completion/cache modules | exit 0, 13 passed, 1 ignored subprocess entry; fatal tests invoke that entry and verify failure termination |
| Standalone suffix/progress test driver | exit 0, 19 passed; unchanged test files, extracted unchanged progress body, token decoding, and selection functions; initial compilation failed on path-module resolution and crate-root visibility, fixed only in temporary driver |
| `cargo check -p mesh-specialize --all-features --lib --target x86_64-unknown-linux-gnu` | exit 0, four existing kv_v_format dead-code warnings |
| Corresponding Linux library Clippy with `-- -D warnings` | exit 101, same 13 documented baseline errors, none in changed code |
| Linux `--all-targets` check | exit 101, existing validation binary cannot resolve two `crate::kernels` imports in driver.rs |
| `MACOSX_DEPLOYMENT_TARGET=26.0 just no-console-print` | exit 0 |
| Changed-file `rustfmt --check --edition 2024 --config skip_children=true` | exit 0; no recursive/package-wide formatting |
| LSP diagnostics on all three Rust files | no diagnostics |
| `cargo +nightly miri --version` through Just | exit 1, cargo-miri not installed; no Miri proof claimed |

The Linux Clippy baseline consists of four kv_v_format dead-code errors and
existing lints in Q8 projection, driver current-context/pool/cache/cleanup,
attention preparation, embedding, stream FP8 status storage, and GDN complexity.
No unrelated fixes or lint suppressions were added.

Durable rule: stack host launch slots may expire after synchronous argument
ingestion, but encoded device pointers must retain their existing completion
owners. Host tests do not establish GPU identity or a performance improvement.

## Historical common benchmark mode receipt, 2026-10-17

`qwen-model-bench` now serializes `speculation.draft_token_mode` directly from
the returned `Speculated.token_mode.name()`, matching the existing stream
speculation diagnostic. The shared decode report supplies both warmup and measured
repetitions. It never rereads the environment. No inference, mode selection,
defaults, timing intervals, or accounting formulas change.

This is common additive QA visibility, not part of the P6 optimization. Overlay
the identical bench-only patch on both pinned baseline and candidate before
building new GPU bundles. The baseline/candidate optimization delta remains the
activation launch-argument arrays only. The prior QA task stopped before GPU
execution, with zero calls; this reporting change is not GPU qualification.

Existing accounting and report tests remain unchanged. There is no direct
serializer test seam in `speculation/bench.rs`; no constant or prose test was
added. At this checkpoint real GPU QA still needed to assert all three actual
returned token modes.

Local validation for this receipt, serial on the same macOS host:

| Check | Observed result |
| --- | --- |
| Changed-file `rustfmt --check --edition 2024 --config skip_children=true` | exit 0 |
| `MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld cargo check -p mesh-specialize -p xtask --all-features` | exit 0 |
| Same prefix, `cargo clippy -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings` | exit 0 |
| Same prefix, `cargo test -p mesh-specialize --all-features --lib --quiet` | exit 0, 745 passed |
| Same prefix, `cargo test -p xtask --quiet` | exit 0, 137 passed |
| Same prefix, `cargo check -p mesh-specialize --all-features --lib --target x86_64-unknown-linux-gnu` | exit 0; CUDA-gated report compiles; four existing kv_v_format warnings |
| Corresponding Linux library Clippy with `-- -D warnings` | exit 101, same 13 baseline errors listed above, none in bench.rs |
| `MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld just no-console-print` | exit 0 |
| LSP diagnostics for bench.rs | no diagnostics; Markdown server unavailable |

No GPU report was generated locally. All-three-mode runtime assertions were
pending at this checkpoint; the later bounded QA below covers them. No unrelated
baseline failures were fixed or suppressed.

Common overlay patch:
`/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/opencode/p6-common-mode-receipt.patch`.
It contains only the additive bench.rs field. Original bench.rs SHA-256:
`3442f5956d97c1cd9ffcb5d86d19cbd2a466855431606026fb81f0b97e33638b`.
Patched bench.rs SHA-256:
`671cd952ce99acefe5df2204a3355846a3b19d0cc9caf8142ad6ed2b8ad9de0c`.
Patch SHA-256:
`37eef60df5545a2170cea412dd24274d27e53f48337e872efd6bdb73c96b7e50`.
`patch --dry-run -R -p1 -i <common-overlay-patch>` passes against the patched
source. Apply the forward patch with `patch -p1 -i <common-overlay-patch>` to
each original snapshot. Require both patched source hashes to match the value
above before building. The Rust file is 93 nonblank, noncomment lines.

## Bounded GPU qualification and independent review

Sealed receipts: [P6 evidence](../evidence/mtp-stack-launch-args-20261017/README.md).
Both pinned builds are OUR runtime with the identical common reporting overlay;
historical `ninfer` statistics labels mean our baseline, not external NInfer.
Build, executable, PTX, input/model, GPU, driver, and clock bindings are retained
in the package. The integration itself runs no Cargo, SSH, GPU, or services.

The completed run has 58 pairs and 116 invocations: 30 identity pairs and 28
timing pairs. Actual returned modes cover 54 host-seed-device-suffix pairs,
two device-seed pairs, and two host pairs, including warmups. All compared prompt
IDs, generated IDs, cursors, acceptance/accounting, EOS behavior, discarded outputs,
and non-timing repetition/warmup fields match. The initial checker failed after
six completed calls on eager graph schema `KeyError: captures`; those calls were
reused after the checker correction. The failing receipts and exit 1 remain.

Four end-to-end timing cells, MTP1/MTP4 at 512/2048 inputs with seven pairs each,
have verdict parity and no CI-supported gain. This does not mean all phases have
parity. Independent recomputation found `draft_teacher_seconds` at MTP1/in512
has conservative 95% candidate/baseline CI
`[1.000066353939046, 1.0012818337249627]`. Lower is better, so this is a small
phase slowdown. The other 23 diagnostic envelopes cross 1, including combined
draft+teacher+verify and sequence/committed-output timing. It establishes neither
a sequence-level regression nor faster inference. Historical `ttft_ms` measures
target prefill, not aligned request TTFT; sequence wall excludes loading and
memory sampling. Gate capacity/provenance fields remain NOT VERIFIED; separate
binding receipts do not widen those gate results.

Independent reviewer `ses_eb5d0991cffe6wloYUnPtmfuuK` approved retention of the
allocation simplification only. The reviewer checked all 58 raw pairs, all 24
diagnostic CIs, 773 SHA256SUMS entries, and source/build/input bindings. Six host
Vec constructions per default M1 forward are removed. No device allocation,
function-cache, or arena behavior changes. No sanitizer, Miri, quality,
cross-engine, arbitrary-state, or full-matrix qualification is granted. The 13
baseline Linux Clippy errors and broader validation import failures remain
failures. No original failed receipt was deleted or rewritten.
