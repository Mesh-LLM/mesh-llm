# Shared Carrack qualification batches

The three new batch runners share setup and one GPU lock per batch. They do not
run Cargo or GPU processes in parallel, restart a service, alter a container, or
overwrite existing evidence. Every batch remains queued behind the current
combined boundary trial; no hardware completion is claimed here.

- `run-combined-stack-racecheck-batch.sh`: four BF16/FP8 eager/auto-graph
  combined canonical/shared-MLP stack scenarios. It retains the complete 406-row
  inventory while selecting four stack-racecheck rows, binds actual tool/PTX
  hashes, requires complete Run/Skip state/hidden and ordinary/speculative
  identity, and admits only zero-hazard/error/warning racecheck summaries.
- `run-fc-c8-pipeline-batch.sh`: the inactive exact-current-C8 pipeline's
  complete 44-case synthetic matrix, seven alternating T2048 event pairs after
  correctness, then the same numerical matrix under each strict sanitizer.
  Safety omits only event timing; actual weights and model-path proof are not
  substituted by these synthetic cases.
- `run-real-weight-clock-batch.sh`: six actual retained-FC-weight shapes first,
  then 16 KV/graph/depth/reuse request configurations, each with two repetitions.
  Fresh requests require real ordered reader/owner timestamps; retained requests
  require reader completion and intentionally null owner release. EOS, additional
  token modes and draft graphs remain separate unrun obligations.

All three archived scripts passed `bash -n` and ShellCheck. The racecheck archive
uses an explicit filename array before writing `SHA256SUMS`, avoiding ShellCheck
SC2094's potential self-read warning. The already queued temporary runner is
unchanged: it excludes `SHA256SUMS` with `find` and has SHA-256
`46d9452440489810954574baa10e0ffa0de76b31e43dd6894de111b96693df26`.
Its actual run receipt must retain that original script identity; the archive's
manifest-writing-only change is not retroactively attributed to the queued run.
The FC and clock archives match their queued temporary recipes byte for byte.

Native compiler/build receipts bind immutable bundles separately. Neither script
existence nor a clean syntax result proves a device pass, quality, speedup,
source/runtime technique parity, or final matched NInfer performance.
