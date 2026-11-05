# prefill_boundary_check snapshot efficiency, 2026-11-05

Status: code change in `src/kernels/cuda/stream_forward/prefill_boundary_check/snapshot.rs` (no switch; on-disk format unchanged).
Review: `.omo/notes/snapshot-efficiency-review.md`; raw output `.omo/notes/snapshot-efficiency-evidence/`.
Base: HEAD 6549ee737a plus working-tree changes. Host: macOS, Apple M5 Ultra, APFS, release build. Linux/Carrack cost NOT MEASURED.

## NOT MODEL TIMING
All numbers are a synthetic 256 MiB CPU blob benchmark (`snapshot_cpu_benchmark`, `#[ignore]`, tempdirs). They say nothing about model prefill/decode.
Command: `cargo test --release -p mesh-specialize --lib snapshot_cpu_benchmark -- --ignored --nocapture`.

## Change (three removed operations)
1. `persist` returns the chunk digest it already computes; capture no longer hashes each chunk twice (same function and bytes, so same manifest and names).
2. `compare` skips the right-side read/verify when both manifests name the same canonical chunk file with equal extents (left is still read and verified).
3. The right whole-blob hash is forked from the left hash at the first mismatching chunk instead of hashing the equal prefix separately; both digests are still checked against `Blob.sha256`.
Kept: whole-blob SHA-256 check, byte comparison of non-shared chunks, per-chunk `sync_all` (fsync unchanged).

## MEASURED (ms per 256 MiB; before = 3 runs, after = review's 2 runs)
| op | before | after (review) | parent-verified |
|---|---|---|---|
| capture fresh | 2943-3057 | 2791 / 2951 | ~2813 |
| compare, shared chunk files | 433-437 | 205 / 214 | 215 |
| compare, equal bytes, distinct dirs | 397-401 | 326 / 329 | 324 |
| compare, unequal from byte 0 | 339-343 | 343 / 350 | not re-listed |
Fresh capture is dominated by fsync: ~2.6 of ~3.0 s on macOS (`F_FULLFSYNC`); the same capture without `sync_all` took 375 ms (diagnostic, never shipped).
The fresh-capture gain is therefore within run-to-run spread; the shared-file compare gain (~2x) is the clear one.
Tests: `cargo test -p mesh-specialize --lib prefill_boundary_check` 30 pass, 1 ignored; new test `shared_chunk_compare_still_rejects_tampered_file_and_receipt_digest`.

## PENDING / limitations
- Linux ext4/xfs and Carrack cost unmeasured; the "6.7 GB ~ 68 s of fsync" figure is a macOS-derived hypothesis.
- Batching or dropping per-file fsync was not done (durability policy is a parent decision; the directory is not fsynced today either).
- The live 97%-one-core stretches may include GPU readback copies, which the benchmark does not model.
