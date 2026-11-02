# Offline boundary evidence replay

Status: integrated, host tests and supported build passed; retained native
receipt replay passed without CUDA.
Date: 2026-11-01.
Revision: uncommitted implementation against c7fe82d62f. Hosts: macOS arm64 and
Carrack Linux. GPU, CUDA driver, and GPU clocks: not applicable to replay.
Linux toolchain: nightly-2026-09-25; the parent owns serial validation.

## Interface

```sh
xtask specialize qwen-prefill-boundary-check replay \
  --report /absolute/path/case-0000.json \
  --output /absolute/path/new-replay.json
```

This dispatch returns before the model batch, PTX, device, or CUDA paths.
The output file uses create-new semantics and cannot replace an existing file.
A failed replay writes its verdict and returns an error. Input/open failures,
oversized reports, and output/write failures return an error without claiming
a completed replay.

The input JSON is limited to 64 MiB. A completed verdict records
`prefill-boundary-replay-v1`, the SHA-256 of the exact input report bytes,
`all_passed`, a bounded error, the comparator name, and the unchanged
`phase-b-evidence-only` claim.

## Comparison contract

The persisted report is deserialized into a typed request and Run/Skip trials.
The replay explicitly admits optional producer `identity` and `model_source`
metadata but does not treat those fields as evidence of comparator success.
Unknown unrelated fields remain rejected. The replay requires schema
`prefill-boundary-v2`, claim
`phase-b-evidence-only`, recorded `all_passed: true`, and recorded `error: null`.
It calls `request.validate()` followed by precisely:

```rust
compare::trials(&report.request, &report.run, &report.skip)
```

This is the comparator used by qualification, including immutable manifest and
chunk reopening, canonical defined ranges, byte equality, dispatch checks,
continuation checks, and expected failure receipts. Replay adds no weaker
metadata-only acceptance path.

Snapshot paths retain their persisted semantics. Relative paths resolve against
the process working directory. Preserve that directory or use reports captured
with absolute sidecar paths; replay does not rewrite evidence paths.

Expected failure scenarios remain governed by the existing comparator's failure
branch, which can accept cleanup receipts without snapshot comparisons. Replay
does not strengthen that branch or certify receipts' execution provenance.

## Validation and limits

The five library tests use actual `Blob::capture` storage and canonical target/draft
ranges with synthetic zero payloads. They exercise the real comparator, valid
complete evidence, invalid admission, Run/Skip mismatches, and missing,
writable, or corrupted manifests and chunks. These are not native state tests.
The parent ran the initial four tests on macOS; all five, including producer
metadata admission, passed on Linux. Three focused boundary CLI tests passed on
Linux, including retained failure verdicts, missing input handling, and overwrite
refusal. Linux formatting, Cargo check, warning-denying Clippy, and supported
`just specialize-tools-build` passed for `mesh-specialize` and `xtask`.

An actual saved native receipt at
`qualification-bf16-eager-short/boundary-bf16-off/case-0000.json` under the Carrack
parity evidence root replayed successfully with its original immutable sidecars.
Input SHA-256: `385ae2ba24ffffc17100233754720d03bf15b6baad5a28a907efbcffb12108ab`.
The initial attempt rejected the producer's metadata fields; that failure is
retained as `offline-replay-native-bf16-short.json`. The corrected verdict is
`offline-replay-native-bf16-short-producer-schema.json`, exit zero and
`all_passed: true`. No receipt or snapshot was modified. This verifies the replay
surface only and does not qualify a historical receipt as latest-bundle evidence.

On macOS, warning-denying Clippy fails on unused symbols in unchanged
`device_proposal.rs`, `kv_fp8_verify_v2.rs`, `mtp_ops.rs`, `pdl.rs`, and
`ptx_launch_bounds/fp8_mainloop.rs`. An untouched-HEAD archive reproduced those
same failures. They were not suppressed or edited as part of replay.
Replay establishes saved evidence consistency only, not execution provenance,
new GPU correctness, sanitizer coverage, arithmetic quality, or performance.
