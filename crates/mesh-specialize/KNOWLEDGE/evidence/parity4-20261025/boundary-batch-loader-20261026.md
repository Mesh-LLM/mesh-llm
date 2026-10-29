# Retained boundary artifact setup

The boundary CLI previously called the single-case package entry for every
request. That entry reopened the model and repeated full source verification
and canonical view planning before every fresh CUDA context. The current
combined boundary trial remains unchanged; its long CPU intervals are not
device performance measurements.

`Batch::open` now owns one verified `ModelArtifact` and its semantic text-object
list. `Batch::run` preserves per-case validation, decoder configuration, token
admission, and the existing CUDA loader. Each call still creates independent
context, module, weights, stream, target/draft session and head-policy owners.
The existing `run(Request)` API remains a single-case wrapper.

The CLI opens the batch once after parsing and shared process requirements. If
opening fails, it writes each numbered failure receipt and the failed summary
instead of losing later cases. The parent added a real CLI regression invoking
two cases with a missing artifact: both error reports and the two-case summary
must remain. No CUDA context is needed for that failure path.

The retained descriptor is not a pathname cache or trusted digest shortcut.
Every target tensor transfer still rehashes canonical output against its saved
length and digest. Native MTP physical parents retain their checked hashes and
copy validation. A failed source copy permanently poisons the batch's source;
later cases cannot reopen it and retry execution. Existing mutation, destination
failure, source-pin, and path-replacement tests cover those underlying contracts.

Parent source review is complete. All eighteen source-integrity tests passed.
The first CLI compile failed because the worker used `anyhow`, which is not an
xtask dependency. The parent preserved error receipts directly without that
dependency; both CLI tests then passed, including the real two-case missing-model
regression. Host and Linux checks and warning-denying Clippy passed. Native
validation subsequently passed the same eighteen source-integrity and two CLI
tests, package/runner check, warning-denying Clippy and the supported tools
build. `boundary-batch-loader-native-gates.json` binds the logs and immutable
tool/PTX. Actual two-case model execution is queued against prior complete
Run/Skip state/hidden/token receipts. No runtime speedup, arithmetic change,
new boundary pass, or final performance parity is claimed.
