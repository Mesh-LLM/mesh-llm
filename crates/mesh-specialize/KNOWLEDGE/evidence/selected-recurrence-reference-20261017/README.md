# Selected recurrence reference qualification

Review: **COMPLETED**, narrowly approved by general reviewer `bg_5bd12858`, session
`ses_eb38264afffdYyO8aHWDiZM08l`. The completed receipt is in `review.json`.
Baseline HEAD: `372ec24ad3c4987a4c21d75ec926800b94c8d45f`.
Scope: one host, macOS arm64, rustc 1.98.0, one layer00 prepared two-row fixture.
The original CPU run admitted 26 raw arrays and produced ten expected binaries.
It passed 20 exact comparisons, 6,481,920 words, 25,657,344 bytes,
with one reference call and no unexecuted components. This is bounded evidence,
not an implementation fix, mathematical-quality or model-quality qualification.
No cross-platform, general floating-point, all-layer, sanitizer, Miri, performance, native-admission or recovery
qualification follows. Linux strict Clippy is not green. No gain is claimed.

`originals/` preserves actual runner sources, manifests, receipts, failures,
logs, exit codes and negative inputs byte-for-byte. Initial build exit101 is
distinct from final build, negative checks and qualification exits0.
`sources/` preserves the 14 unchanged source bindings, including reviewed actual
reference files; the reviewed reference SHA is recorded in `review.json`.
`report-metadata.json.gz` is a derivative retaining every non-raw report field.
Only raw hex bodies are replaced by explicit external byte/hash bindings.
Original `all_passed=false`, `native_mtp_admitted=false`, serial-M1 strict failures,
and CLI failure propagation remain unchanged. Item24 remains incomplete.

`excluded.json` lists the full raw report and 26 observed/10 expected binaries
by exact absolute path, logical bytes, SHA256 and reason. `qualification-inventory.json.gz`
inventories every Q file, including executable and target build products, without
copying target. Directory entries carry type; regular files carry bytes/hash/mode.
No symlinks were present. Inventory is a snapshot, not a reproducible-build claim.

Run `/opt/homebrew/bin/python3 -B verify.py` and
`/opt/homebrew/bin/python3 -B tamper_tests.py` here. Python >=3.11.
The independent verifier checks local membership, bytes, hashes, original-copy
bindings and retained semantics. It does NOT reexecute excluded arithmetic or
recompute missing arrays. The parent independently verified the arrays, expected
binaries, comparisons, and history mapping. The general reviewer independently
verified this qualification and additionally recomputed using Python `fmaf` and
explicit FP32 reductions. These prior checks are attributed in `review.json`;
the packager did not perform independent arithmetic. Source-only review
`bg_d03271e3` and 21 host tests are separate evidence. `SEAL.sha256` must be anchored
outside this directory to resist a coordinated rewrite of both evidence and seal.

Files are 0444 and directories 0555 after sealing. A future parent may explicitly
unlock owned metadata only to update review and check receipts, regenerate
`manifest.json` and `SEAL.sha256`, record old/new seals, rerun both checks, and
restore read-only modes. Never rewrite original copies, sources or exclusions.
`package.py` documents construction, refuses an existing payload, and is not a
qualification rerun. Never execute retained `run.sh`, which writes to original Q.
