# Matched capacity evidence (2026-10-13)

This evidence records the bounded opt-in 40960-capacity GPU run described in
[`the finding`](../../findings/matched-capacity-20261013.md). `run.tar.gz` preserves
the original reports, source overlay, inputs, scripts and receipts. Its SHA-256
is `494031af260d4f86b937384ed407a85c205c581ea33f5c71b10b5867db730312`.

Verify with `shasum -a 256 -c run.tar.gz.sha256`. Extract into a new directory,
not over the retained originals. Recorded absolute artifact paths refer to the
original Carrack run; reading the archive does not require those paths to exist.

The isolated source was HEAD `59d9d882c` plus the four Rust capacity files.
Head archive SHA-256:
`5c567a52a94506721cb2fdf8dd08c00b1f3fdb05179b8d9ce9f6726c9dbe7ce6`.
Overlay SHA-256:
`217a57f13b5cd9dda985a3417dd91df35b5e5509ad31f85ce2d0bc87d2f707d9`.
Host SHA-256: `c7401475a9698138c8ae11219efe271cb77226d100e63eb7d30e4ee43c318e8b`.
Unchanged PTX SHA-256:
`3417115d569ca6d2636e1061a95689d14b85c28de52fb6b22291920ab4c6fbfd`.

Run start/end: `2026-10-13T11:51:58-04:00` to `2026-10-13T12:03:59-04:00`.
Run exit: `0`. Six pairs each generated 256 tokens and matched all generated
IDs. Capacity allocation and rope-position sizes are reported in the finding.
Peak memory, throughput, quality, NInfer parity, and the final matrix were not
established.

The archive contains:

- `qa/` reports, pair checks, and cleanup receipts
- `negative/` original fixture and `negative-verified/` corrected cases
- `native-tests.log` and `.rc`, `native-check.log` and `.rc`, `native-clippy.log` and `.rc`
- `host-build.log` and `.rc`, `qa-terminal.txt`, `teardown.txt`
- `local-checks.log` and `source-provenance.txt`

See [`QA.md`](QA.md) for the recorded checks and their limits.
