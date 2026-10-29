# Bounded exact state evidence storage

State snapshots now store immutable 512 KiB content-addressed chunks plus a small
hashed manifest. Equal growing prefixes and repeated Run/Skip images reuse their
chunks. Hashes locate storage candidates; deduplication compares actual bytes,
and later equality reads every active byte from both snapshots and verifies the
complete hashes. A matching digest alone never substitutes for byte comparison.

Each captured region keeps its logical active extent and full SHA256 descriptor.
The store verifies read-only permissions, exact chunk extents, manifest identity,
chunk hashes and total extent on reads. It never reads inactive KV capacity tails.
Buffers stay bounded, and no data chunk reaches 1 MiB. Existing old-format evidence
and immutable test binaries remain untouched.

The CLI shares `state-bytes` across cases and writes compact complete JSON reports.
The first real proof passed both logical Run/Skip cases but failed its file-size
gate because pretty-printed JSON was 1,041,156 bytes. That failed receipt remains.
The corrected fresh proof retains all fields and passed with case reports of
668,398 and 533,605 bytes; no file exceeded 999,999 bytes. Both actual fresh 2049
and retained/fused 2048 GPU cases again passed exact state/hidden/logit, output-ID
and cursor comparison. `COMPACT_STORAGE_HARDWARE_EXIT=0` confirms completion.

Host tests cover exact repeated storage, distinct contents, growing-prefix chunk
reuse, immutable manifest/extent tampering and streamed 32767-row extents. All 21
boundary tests and warning-denying cross-Linux/xtask checks passed. The first lint
run caught an obsolete import after extraction; it was removed, not suppressed.
CLI parser tests and warning-denying xtask Clippy passed after compact reporting.

New hardware evidence lives under the owned
`/data/parity4-evidence-20261025`, where sufficient space was observed, rather than
filling the source filesystem. No older sidecar, failed log, user file or service
was removed or rewritten. Full long-case and exhaustive-matrix storage/performance
remain to be measured; this bounded proof does not qualify that entire matrix.
