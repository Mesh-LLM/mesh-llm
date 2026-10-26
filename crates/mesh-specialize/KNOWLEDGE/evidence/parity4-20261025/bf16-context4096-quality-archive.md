# Completed BF16 context4096 quality archive

The passed exact control, optimized verify/decode and both fresh repeats are
preserved in `bf16-context4096-quality-complete.tar.xz`. The archive contains
35 relative-path members: 31 data files, three exact comparator/admission
sources and a checksum inventory. Twenty members contain raw score records.
All data and source sizes and hashes passed after extraction into a fresh
owned directory. The compressed archive is 39692836 bytes, SHA-256
`fda712c1e3e6842945f22f5f41abeb91272e698d563ecd1a512056d4f0afb172`. Its sidecar passed on Carrack storage.

Archive-only replay used the extracted comparator, scores, repeats and pinned
reference. All eight verify gates and nine decode gates passed, as did the
stricter +0.1% control-relative NLL ceiling. Both fresh-process score repeats
and full-logit determinism passed. Replayed mean NLL agrees with the original
comparisons within 1e-12; score bytes did not change. No inference was repeated.

The adjacent archive and replay receipts bind sizes, hashes and actual results.
Credential-pattern screening found no private-key blocks or nonempty password,
access-token, authorization or API-key fields in the selected JSON. Only reviewed
quality data, corpus IDs, selectors and checker sources are included. Machine
paths and device identity remain provenance; private notes, system journals and
unrelated user files are excluded. This is bounded screening, not a general
privacy certification.

The binary archive is stored outside git under the owned completed-quality
archive directory. Original run files remain intact. This preserves one passed
quality window; it does not qualify canonical or combined arithmetic, complete
other windows, establish performance parity, or permit final cleanup.
