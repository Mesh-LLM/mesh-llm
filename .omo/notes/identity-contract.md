# Declared speculative identity contract

Implemented against local HEAD `b74cca464277c82350c501f1ba7592264a87341e`.
The source patch is `.omo/notes/identity-contract.patch`, with `a/` and `b/`
paths for `patch -p1`. A dry run against a separate HEAD archive exited 0.
The patch has not been applied to the parent's working source or index.

## Behavior

`Manifest.speculative_identity` is a required enum serialized as `exact` or
`quality`, without a serde default. Missing and unknown values fail parsing.
Exact mode retains the collector, target-join, and Generation identity gates.
Quality mode admits differing speculative IDs while retaining build, prompt,
KV, pair, and ordinary-target receipt joins. Copied target IDs must match the
actual joined receipt, and the gate recomputes the recorded comparison.

Samples contain `ordinary_target_identity` with `matches` and a zero-based
`first_divergence_index`. Equal sequences have a null divergence; length-only
differences use the shorter length. Gate reports put `speculative_identity`
next to the claim and include `speculative_identity_comparisons` per local
speculative receipt. Runner errors retain the parsed identity mode; null
means manifest parsing did not establish a mode.

Generation in quality mode drops only MTP/control token equality. The 256-token
length, runaway-special-token, and novel repeated eight-gram guards remain.
NLL thresholds and repeatability hashes are unchanged. The canonical stack
must declare exact; the default CHANGED stack declares quality. Mode selection
is explicit manifest policy, not inferred from environment selectors.

`.omo/notes/parity-manifest-quality.json` copies the original manifest and adds
only `"speculative_identity": "quality"`. The original manifest was compared
byte-for-byte with its initial contents and is unchanged. The quality copy is
a separate deliverable, not embedded in the source patch. Existing build
hashes in that copy are preserved and must match any actual run's binaries.

`matched-runner-contract.md` documents the field and evidence semantics.
`run-parity.sh` is unchanged because it consumes, rather than constructs, the
manifest. Its deterministic preflight tests stop before the GPU lock.

## Validation

All accepted Rust validation ran serially on Carrack in
`/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-identity`, a fresh
archive of local HEAD, under `flock /tmp/mesh-specialize-build.lock`, using
nightly-2026-09-25 and
`CARGO_TARGET_DIR=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/target-identity`.

| Gate | Result | Local log |
| --- | --- | --- |
| `cargo fmt --all --check` | Exit 0 | `.omo/notes/identity-gates/fmt.log` |
| `just with-lld cargo test -p xtask --bins parity_contract` | Exit 0; 77 passed, 0 failed, 1 ignored | `.omo/notes/identity-gates/test.log` |
| `just with-lld cargo clippy -p xtask --all-targets -- -D warnings` | Exit 0 | `.omo/notes/identity-gates/clippy.log` |
| `bash crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/test-parity-runner.sh` | Exit 0; `PARITY_RUNNER_PREFLIGHT_TESTS_PASS` | `.omo/notes/identity-gates/runner.log` |

The ignored test is the existing `producer_child` subprocess fixture, which
the parent tests explicitly invoke. Seven new regressions cover exact-mode
rejection, quality-mode collection and divergence reporting, forged/structural
joins, Generation mode selection, retained degeneration and length failures,
missing manifest mode, and length-only divergence. Rust LSP diagnostics for
the new test module returned no errors.

Cargo emitted existing workspace manifest warnings about unused dependencies,
missing inherited lints, and redundant homepage metadata. The test link emitted
the existing mold-unavailable/probe warning. These are retained in logs; no
warning suppression was added. Clippy completed successfully with `-D warnings`.

The first remote command had a quoting error that launched Cargo locally. It
was stopped and none of its results count as validation. The corrected
`.omo/notes/identity-gates.sh` printed the Carrack hostname, archive root, and
isolated target path before running the accepted gates. No GPU execution,
GPU lock acquisition, git index operation, or commit was performed.

## Scope and assumptions

The user supplied the decision that NInfer's self-divergence permits quality
mode for the CHANGED stack. This implementation changes the contract, not
arithmetic, model quality, or performance. It adds no new model measurements.
The existing quality evidence schema remains the source for degeneration
flags and repeatability checks. New tests live in a focused identity module;
the existing test fixture file only gains required fields and fixture visibility.
The new enum parses policy at the manifest boundary, comparison evidence is
typed, and no dependencies, unsafe code, fallback mode, or suppressions were added.
