# Matched capacity increment (2026-10-13)

## Result

The opt-in `--capacity 40960` path completes six matched GPU pairs on Carrack
GPU0 (RTX 5090), with all 256 generated token IDs identical within each pair.
This verifies capacity-dependent allocation and token identity for the tested
cases. It is one bounded increment toward item 25, not NInfer parity or full
qualification. The default capacity behavior is unchanged.

Pairs used 512-token BF16 with speculation off, MTP1, and MTP4; 512-token FP8
with speculation off and MTP4; and 2048-token BF16 with MTP4. Each generated
256 tokens. The reported default capacities were 767 for plain decoding, 768
for short MTP, and 2304 for 2K MTP. With explicit 40960 capacity, all six
reports recorded that configured capacity. Completion, mode, KV dtype, MTP
chain, and immutable-artifact hashes passed.

The plain 512 case's `state_arena_payload` grew from 204,210,176 to
2,838,298,624 bytes. Its `weight_arena_payload` stayed at 20,375,678,976 bytes.
`rope_positions` grew from 767 to 40,960. These are reported payload and table
sizes, not a measurement of peak device memory.

## Source and artifacts

The isolated source started at HEAD `59d9d882c` with only four Rust capacity
files overlaid. The head archive SHA-256 is
`5c567a52a94506721cb2fdf8dd08c00b1f3fdb05179b8d9ce9f6726c9dbe7ce6`; the
overlay SHA-256 is
`217a57f13b5cd9dda985a3417dd91df35b5e5509ad31f85ce2d0bc87d2f707d9`.
The GPU host executable SHA-256 is
`c7401475a9698138c8ae11219efe271cb77226d100e63eb7d30e4ee43c318e8b` and the
unchanged PTX SHA-256 is
`3417115d569ca6d2636e1061a95689d14b85c28de52fb6b22291920ab4c6fbfd`.

The run window was 2026-10-13 11:51:58-04:00 to 12:03:59-04:00, exit 0.
Original evidence is preserved under
[`evidence/matched-capacity-20261013/`](../evidence/matched-capacity-20261013/).
The archive SHA-256 is
`494031af260d4f86b937384ed407a85c205c581ea33f5c71b10b5867db730312`.

## Limits and operational checks

This does not measure peak memory, throughput, output quality, or NInfer
parity, and it does not complete the final benchmark matrix. It verifies only
the tested allocation reporting and generated-token identity. Capacity remains
opt-in; omitted capacity retains the existing bench-derived default.

The matched runner passes `--capacity` explicitly. Its stats collector's
`--expect-capacity` rejects missing, wrong, non-integer, or boolean capacity
values. The sample collector intentionally exits 0 while marking such a sample
invalid, so its process status alone is not a pass criterion.

Five malformed, zero, above-maximum, and below-minimum requests were
rejected before artifact loading. A sixth control used the valid MTP minimum
768 and reached the deliberately missing artifact. The initial negative
fixture expectation mistake remains preserved beside the corrected results.
Cleanup restored the initially active USER NInfer service and HTTP 200 health;
all owned process groups and tmux sessions were gone.

Native checks/build and the macOS checks passed. Native Clippy exited 101 on
the same 13 pre-existing findings. Python's 30 tests and stats.py's 11
self-tests passed. See the evidence QA page for logs and exact result paths.

## Durable rule

Treat requested capacity as a separate input from prompt and output lengths.
For a matched capacity trial, pass the requested value to both implementations
and validate each report's actual configured capacity. Describe arena payload
changes as allocation sizing evidence, not as peak-memory or performance
evidence. Keep default capacity behavior unchanged unless separately approved
and qualified.
