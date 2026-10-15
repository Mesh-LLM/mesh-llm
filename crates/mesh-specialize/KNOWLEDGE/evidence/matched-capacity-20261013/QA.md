# Matched capacity QA

## GPU run

Run completed with exit 0 from `2026-10-13T11:51:58-04:00` through
`2026-10-13T12:03:59-04:00`. Six pairs, each with 256 generated tokens:

| Prompt/config | Capacity without override | Opt-in capacity |
| --- | ---: | ---: |
| 512 BF16, off | 767 | 40960 |
| 512 BF16, MTP1 | 768 | 40960 |
| 512 BF16, MTP4 | 768 | 40960 |
| 512 FP8, off | 767 | 40960 |
| 512 FP8, MTP4 | 768 | 40960 |
| 2048 BF16, MTP4 | 2304 | 40960 |

Completion, mode, KV dtype, MTP chain, and immutable artifact hashes passed.
Generated IDs matched across each pair. In the 512 BF16 plain case, reported
`state_arena_payload` changed from 204,210,176 to 2,838,298,624 bytes,
`weight_arena_payload` remained 20,375,678,976 bytes, and `rope_positions`
changed from 767 to 40,960. These are allocation and position-table reports,
not transient peak-memory readings.

## Negative and build checks

All six negative CLI checks passed: malformed value, zero, 40961, plain 766,
and MTP 767 were rejected before artifact loading. The valid MTP minimum 768
reached the deliberately missing artifact. The original negative-fixture
expectation mistake remains preserved in `negative/`; corrected evidence is in
`negative-verified/`.

Native tests passed (1031 library, 42 validation, 134 xtask tests); native
check and host build exited 0. Native Clippy exited 101 with the same 13
pre-existing findings. macOS tests passed (493 library, 134 xtask) and Clippy
exited 0. Python tests passed (30), and stats.py self-tests passed (11).
Matched-function argument tests accepted 40960 and 12345.

## Cleanup and limits

Cleanup restored the initially active USER NInfer service and HTTP 200 health.
All owned process groups and tmux sessions were gone. These checks do not
establish peak memory, throughput, quality, NInfer parity, or final-matrix
coverage. Capacity remains opt-in, and omitted capacity behavior was not
changed.

The archive paths are listed in [`README.md`](README.md). A sample collector
may exit 0 while marking a sample invalid; use its validity/capacity checks,
not its exit status alone, to judge the sample.
