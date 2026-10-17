# Normalization observation, 2026-10-17

Strict recovery remains FAIL. Independent general review APPROVED this narrow
diagnostic scope with no blockers: `bg_3a9e44b4`, session
`ses_eb440c0c2ffePTDlwRm0gG6zuu`. This approval is not recovery qualification.
One frozen story106/depth1/BF16/eager/capacity108 observation on Carrack GPU0
retains workload1/strict1 separately from observation0/orchestration0.
All eight carried-input/normalized BF16 captures and eight field comparisons
are retained in `derived-normalization.json`, extracted from the full pinned report.
All four endpoint summaries report complete history/recurrent/hidden equality,
cursor106 and poison=false against uninterrupted controls. Endpoint bytes are
not retained here; their equality remains source/report-bound.

Run `python3 -B verify.py` for local package integrity and retained-array checks.
Run `python3 -B test_verify.py` for owned temporary-copy tamper tests.
`MANIFEST.tsv` binds every package file except itself. Preserve its external hash.
This is a hash-pinned snapshot, not a signature or protection against coordinated
replacement of the verifier and manifest. Extra, missing, mutated files fail.

`inventory.json` and identical `remote-before.json`/`remote-after.json` list exact
sizes/SHA256 of every top-level regular run/build file, including exclusions.
Small originals are byte-for-byte copies. Historical source/finding copies and
bindings preserve their original hashes; no existing finding was rewritten.
Build receipts retain 40 actual unique Linux tests and candidate/baseline check
and strict Clippy exit101. Equivalence exit0 does not make those failures pass.
Python/tmux prelaunch failures and build-finalization corrections remain retained.

Full `depth1-off.json` is omitted, never truncated: 56152668 bytes, SHA256
`6cbd2e11084f8b6ccedc5ccff4f99946e6db55935e5bfbd752a4ff642b7b29cf`.
The complete original remains under the run path in `inventory.json` on Carrack.
Reproduce extraction read-only with `python3 -B extract.py FULL_REPORT`.
`python3 -B verify.py PACKAGE FULL_REPORT` checks its identity and exact extraction.
No compression attempt was needed; bounded normalization evidence fits locally.
Nested build trees are not exhaustively inventoried. Large preservation manifests,
archives, binary/PTX/model payloads, and other recurrence arrays remain remote.
Lifecycle restoration and full-source preservation are historical receipt claims.

Equality at the normalized BF16 boundary does not rule out fused gating,
projection, or convolution differences. Row1 has different state trajectories.
This does not establish earliest divergence, quality, safety, repair, native
admission, sanitizer correctness, or performance. No original runner was executed.
