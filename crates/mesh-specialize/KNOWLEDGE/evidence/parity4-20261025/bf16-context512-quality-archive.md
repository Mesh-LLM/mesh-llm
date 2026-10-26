# Completed BF16 context512 evidence archive

The completed control, optimized verify/decode and both fresh repeats are
preserved in `bf16-context512-quality-complete.tar.xz` under the owned Carrack
evidence path named in `bf16-context512-quality-archive-receipt.json`.
The archive is 39,560,848 bytes, with SHA-256
`2bc58f77adf1240831dfa6131469c61984687397461fe717178c87c339e1b373`.
Its checksum sidecar passed verification on the storage host.

All 35 members have relative paths. They contain twenty score files, manifests,
frozen corpus IDs, exact selectors, independent reference/comparison reports,
the per-file checksum inventory and three exact comparator/admission sources.
The parent extracted into a fresh owned directory and verified all 31 data-file
sizes and hashes and all three source hashes. Original run files remain intact.
The binary archive is not added to git.

An archive-only replay subsequently ran the archived comparator using only the
extracted control, candidate, repeat and reference members. Verify passed all
eight gates and decode passed all nine gates; both passed the stricter +0.1%
control-relative ceiling. Fresh score/logit repeatability remained exact. Replay
mean NLL agrees with the original comparisons within 1e-12; the final binary64
digits differ by platform/summation details, not by changed score bytes. The
replay read no active Carrack run data and repeated no inference.

Credential-pattern screening found no private-key blocks or token/password/
authorization values in the selected JSON. Selection is restricted to reviewed
numeric quality data and provenance; machine-local paths and device identity
remain as evidence. No system journals, unrelated user files or private notes
are included. This bounded check is not a general privacy certification.

This package preserves the passed BF16 short-window quality slices only. It
does not complete the final evidence pack, permit live-run cleanup, qualify
other arithmetic/windows, or establish performance and execution-technique parity.
