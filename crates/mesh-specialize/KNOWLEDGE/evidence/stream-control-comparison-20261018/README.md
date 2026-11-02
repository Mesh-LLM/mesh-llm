# Legacy/stream comparison and separate Carrack recovery

Review: **APPROVED_ARCHIVE_ONLY**. Scoped decisions are in `review.json`.
`validation.json` retains the historical pre-review PENDING verification record.

One comparison passed: prompt `[1]`, four decode steps, capacity 5.
Tokens are `5328, 3165, 264, 220, 16`; both cursors advance 1..5.
All five BF16 logit SHA pairs and all 640 persistent-region SHA pairs agree.
This is shared-weight/shared-kernel legacy/stream equivalence only.
It is not independent mathematical, full-control, full512, M5, native,
quality, performance, or build attestation. Timings are diagnostic only.
The historical M5 cleanup blocker remains.

The original workload and checker exit 0. Original lifecycle FAILED:
final exit 1, restored=false, recovery_needed=true; no original successful
stop/wait/absence proof. Failed receipts remain unchanged except the journal omission.

Separate recovery records a checked exact stop, three bounded absence rounds,
pre-restore absence, service start, port 1235 HTTP 200, workload absence,
pidfd-bound supervisor signal, disappearance and nonblocking lock acquire/release.
It proves bounded current absence/restoration, not original lifecycle success,
universal historical absence, natural observer wait, or waitpid reaping of
the PID1-owned supervisor. Recovery does not retroactively repair evidence.
Recovery ordering follows receipt/source order, not a syscall trace.
`inventory.json` is unchanged historical metadata for all 140 artifact bindings.
`omissions.json` binds two local/original journal rows to one excluded gzip blob.
This current-tree privacy omission removes credential-bearing journal content.
Its payload is unavailable here; historical seal checks compare metadata only.
All other payload bytes and comparison/lifecycle/recovery/source checks remain.
An exact immutable original package is preserved outside Git under the approved
temporary root, in `stream-control-comparison-original-dg3s1m0b/archive`.
Historical Git commit `73a0f3425` still contains the original bytes; no history rewrite.
Remaining gzip payloads are lossless. No original code is executed.
Run `python3.12 -B verify.py` and `python3.12 -B -m unittest -v test_tamper` here.
`seal.json` binds membership/hash/size; the verifier pins inventory SHA256
independently and validates receipt semantics. Trust the externally reported
seal hash for whole-package identity; this is not a signed attestation.
Files are 0444 and directories 0555 after sealing. Tests mutate only temp copies.
Do not run `collect.py` or `finalize.py` against this corrected archive.
