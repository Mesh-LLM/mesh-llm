# Recurrence operand observation, 2026-10-17

General review approved bounded diagnostic evidence only; see `review.json`.
Run `python3.12 -B verify.py`; `python3.12 -B test_verify.py` tests owned copies.
One frozen story106/depth1/BF16 eager fixture, capacity108, GPU0 RTX5090.
Exact frozen and effective argv/env/input/cwd/timeouts are in `originals/R/`.
Original workload exit1 and strict checker exit1 remain FAIL.
Observation checker exit0 and orchestration exit0 are diagnostic/cleanup exits.
Both original strict case objects remain unchanged and failing.
Four guards A, A2, B, R compare paused endpoints to uninterrupted controls:
history, recurrent, and carried-hidden bytes exact; cursor106 exact; poison=false exact.
Any endpoint mismatch suppresses all operand comparisons in the retained source.
B/R K, V, beta, decay are bit-equal at both rows, per source-bound report.
M1/M2 row0 K/V/beta/decay differ before recurrence by2048/1936/1/46 words.
Row1 differs by2048/1774/2/39 words; sequential M1 and batched M2 have
different recurrence-entry state trajectories. This is not an isolated-op comparison.
Full operand/recurrent arrays were not retained; summaries, hashes, neighborhoods,
and numerical bounds remain report/source-bound, not independent raw recomputation.
No earliest-op, root-cause, performance, quality, sanitizer, or admission claim.
Strict recovery remains FAIL; all_passed=false and native_mtp_admitted=false.

`originals/R/depth1-off.json.gz` preserves all2,757,836 original report bytes.
Uncompressed SHA256 c0b0070f6d6c17723ece6c2f8324945b9d904bc29e8e080ffa7283a406539908.
`originals/B/` retains actual host/PTX build,29 Linux tests, commands, exits/logs.
Candidate and baseline all-target check/strict Clippy each exit101, not green.
Their diagnostic equivalence checks exit0; failures remain untouched.
`collection-check.json` records23235 source entries checked and matching snapshots.
B/evidence.sha256 has a historical self-entry mismatch; all other receipts match.
This defect is preserved explicitly, not repaired or silently ignored.
`source-binding.json` retains historical snapshot hashes plus a current-doc binding.
Lifecycle receipts retain owned-group cleanup, restored service states and health200.

`inventory.json` and `originals.tsv` list SHA256/bytes for every selected original,
including every omitted raw file. Large archives/manifests and redundant comparison
expansion stay remote; nested build/source trees are bound by their archive/manifests.
No original writer, Cargo, GPU workload, or service operation ran during collection.
All package files are read-only. `package.tsv` seals membership, hashes, sizes/modes.
Verifier checks lossless original hashes and the1,500,000-byte logical-size limit.
The seal is a local integrity anchor, not a signature against coordinated replacement.
