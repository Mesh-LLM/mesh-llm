# `qwen-prefill-boundary-check --case-range A..B`, 2026-11-05

Status: xtask change (`tools/xtask/src/specialize/prefill_boundary_check.rs`); optional trailing flag, no-flag behavior and summary bytes unchanged.
Reviews: `.omo/notes/boundary-case-range-review.md`, `partition-timeout-split-proposal.md`, `boundary-split-review.md`, `split-verifiers-review.md`.
Base: HEAD 6549ee737a plus working-tree changes. Device for the motivating runs: Carrack RTX 5090 sm_120a.

## Motivation (MEASURED)
Each 56-case partition is one native process under a 7200 s supervisor deadline. current224 timings: bf16-off native 6780 s, bf16-auto ~6787 s
(prior run 6838 / 6798 s). That is ~94-95% of the deadline, about 3 average cases (~122 s) of headroom.

## Change
`--case-range A..B` (half-open, canonical decimal, A < B, no leading zeros) runs only those indices of the FULL cases file after the whole
file, PTX/device and shared KV/graph/chunk checks have validated; `B <= cases.len()` checked before `create_dir`. Reports keep the original
index (`case-{index:04}.json`); summary adds `case_range` and `cases_total`. Output directory must still be new.

## MEASURED (CPU only, no GPU)
- `cargo test -p xtask prefill_boundary_check`: 5 pass (range grammar 3 accepted / 21 rejected, no-flag summary bytes
  `{"all_passed":false,"cases":2}`, range 1..3 writes only case-0001/0002, bad/out-of-bounds ranges write nothing).
- `cargo clippy -p xtask --all-targets --no-deps -- -D warnings` 0. With dependencies it fails on a pre-existing dead_code `KERNEL`
  (`ptx_launch_bounds/fp8_mainloop.rs:5`) in the dirty tree, not this change.
- Collector/verifier copies (not in the tree under test; CPU fake-xtask only): `BOUNDARY_SPLIT=2` collector and split-aware replay/union
  verifiers, unit suites 27 / 25 / 36 / 23 OK, `bash -n`/shellcheck clean. `repaired-full224-replay-union-split.py` `main()` was not run end to end.

## PENDING (nothing below is claimed)
- A real split run on Carrack with the `--case-range` xtask: two halves each well below 7200 s, union of 56 reports equal to a single-process run.
- Pin updates (xtask hash, collector/replay hashes) and any product/attestation re-review; the xtask host binary hash changes.
- No claim that splitting is exact or faster in total: it only bounds each supervisor's wall time.

## Limitations
A split run pays process startup, graph capture and PTX load twice. Old v1 roots must never be admitted as split (schema v2 `split:2`).
