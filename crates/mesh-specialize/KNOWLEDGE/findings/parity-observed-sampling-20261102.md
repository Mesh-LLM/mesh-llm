# Matched benchmark sampling is checked at launch and import

The NInfer benchmark wrapper previously sent `--seed 1` while the resolved
parity contract required `greedy-temperature0-penalties0-seed0`. The adapter
uses and reports the supplied seed, so this was a real machine-contract
mismatch even if greedy outputs happen to be seed-insensitive.

`parity_contract/ninfer_bench.rs` now validates that resolved sampling contract
and forwards seed 0 with temperature 0. The importer in `ninfer.rs` requires
numeric `seed:u64` and `temperature:f64` fields from the actual adapter report,
then checks seed 0 and finite temperature 0.0. Missing or malformed options
cannot be replaced with manifest labels. Existing prompt, capacity, head,
warmup, cache and request-identity checks are retained, and unrelated adapter
fields remain accepted.

Tests cover every fixture cell's argv and observed options, missing values,
wrong JSON types, negative or fractional seeds, nonzero/nonfinite temperature
and a contradictory resolved sampling contract. The combined local parity
suite passes 81 tests with no failures and one existing ignored test. Required
full Linux xtask gates pass: formatting, check, 240 tests with no failures and
one existing ignored test, warning-denying Clippy, supported tools build and
source/product checksum postchecks. The isolated rebuilt tool SHA256 is
`6a0d689e8f484f92cbe6c7a545aa051bbc1054fe556be552e5e70c4548666024`.
The workstation Clippy run still reports the unchanged Linux-only producer
symbol constant as dead code; that warning is not suppressed or counted green.

No ordinary-target arithmetic, sampler algorithm, adapter C++ source or model
output is changed by this correction. Existing mismatched benchmark receipts
are not relabeled as current proof. Fresh native benchmark receipts and the
complete matched performance matrix remain required.
