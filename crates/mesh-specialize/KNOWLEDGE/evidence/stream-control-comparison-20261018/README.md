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
stop/wait/absence proof. Failed receipts remain byte-for-byte retained.

Separate recovery records a checked exact stop, three bounded absence rounds,
pre-restore absence, service start, port 1235 HTTP 200, workload absence,
pidfd-bound supervisor signal, disappearance and nonblocking lock acquire/release.
It proves bounded current absence/restoration, not original lifecycle success,
universal historical absence, natural observer wait, or waitpid reaping of
the PID1-owned supervisor. Recovery does not retroactively repair evidence.
Recovery ordering follows receipt/source order, not a syscall trace.

`inventory.json` lists every actual local/remote original and all 20 recovery
files with path, SHA256, bytes, gzip mapping, and equal before/after hashes.
No input artifacts are excluded. Namespace `local` includes `remote-tree`
and `LOCAL-FINAL-SEAL`; `original` is the remote original, `recovery` is separate.
Two standalone Rust checker sources retain historical source-hash bindings.
All payloads are lossless, deduplicated standalone gzip blobs; decompress
the mapped blob to recover exact original bytes. No original code is executed.

Run `python3.12 -B verify.py` and `python3.12 -B -m unittest -v test_tamper` here.
`seal.json` binds membership/hash/size; the verifier pins inventory SHA256
independently and validates receipt semantics. Trust the externally reported
seal hash for whole-package identity; this is not a signed attestation.
Files are 0444 and directories 0555 after sealing. Tests mutate only temp copies.
`collect.py` documents collection; do not rerun it against this sealed archive.
