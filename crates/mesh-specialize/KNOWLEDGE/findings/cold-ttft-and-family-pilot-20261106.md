# Current cold TTFT, racecheck family pilot and state-chunk deduplication (2026-11-06)

## Cold TTFT on the current product

Root `$RT/evidence/szab-current-e637-polaris-20261106-v1`, SHA256SUMS 710753ae.

| Item | Value |
|---|---|
| Product | xtask e637d1d8 with PTX 90182bee |
| Sequence | `inputs/sched-prefix-sequence.json`, the same request sequence as `session-zero-ttft-ab-20261029` |
| Configuration | `qwen-request-sequence`, MTP off, decode/verify graphs off, default session zeroing (`selective`) |
| Repetitions | 7 per KV dtype; token IDs identical across all 7 for each dtype |

Medians in ms:

| Request | BF16 | FP8 | Earlier BF16 (a5e57 bundle, 2026-10-29) | NInfer (earlier run) |
|---|---|---|---|---|
| First, ~2080 tokens | 150.2 | 153.4 | 159 | 141 |
| Second, ~2080 tokens | 151.7 | 154.9 | | |
| First, ~8224 tokens | 624.3 | 624.2 | 642 | 574 |
| Second, ~8224 tokens | 624.2 | 624.8 | | |
| Prefix hit | 2.7 | 2.6 | | |

- **Gap to NInfer:** BF16 is about 1.065x at ~2080 tokens and 1.088x at ~8224. NInfer was not re-run here, so these
  ratios compare against its earlier numbers.
- **Where the gap is:** the second request at each length is no faster than the first, so session initialization is
  not where the gap lives. It is prefill compute at these lengths.
- **What this rules out:** the 7.45 ms post-sample burst in the earlier prefill attribution came from the retired
  `host` zero mode, which uploaded 1 MiB chunks of zeros. Reusing session arenas (see
  `.omo/notes/cold-ttft-session-init-analysis-20261106.md`) therefore cannot close this gap.

## Racecheck family pilot (bf16/off)

Root `$RT/evidence/coherent-race-family-pilot-bf16-off-polaris-20261106-v1` is retained as failed evidence, status
1/0/1. It used the three families from the reviewed bf16/off list that span the reviewer's cost range.

The heaviest family, `nvfp4_a4_swiglu_prefill_tma_ldm` (112 launches):
- **Racecheck:** exited 0 after 3399 s with `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`. The
  native receipt passed, the replay exited 0, and the run took 1.97x the reviewer's 1727 s estimate.
- **Coverage memcheck:** exited 0 after 130 s.

The collection then failed. The trace collector's dump contract rejects any `Launch` line that contains "filtered",
but a `--kernel-name` coverage dump lists every process launch:
- 31530 of its records read `Launch #N (filtered: not in include list)`;
- 112 records are unfiltered;
- `ERROR SUMMARY: 31642 errors` counts every record.

The v9 validator's `coverage_dump` already counts every record, and `reuse.raw_observed` returns exactly the 112
unfiltered ordinals (15..16635). Only the collector was wrong, and the families-v3 tests had used unfiltered
fixtures. The fix is `racecheck-default-policy-families-v4.sh` (db6c2cdc), which adds `family_coverage_contract`. It
requires:
- errors equal to all records, filtered or not;
- contiguous ordinals, with every record paired with its kernel;
- each record's filtered/unfiltered decision to match `filter in name`;
- no diagnostic line;
- an exit code of 0 or 1.

On the real dump it accepts, its observed ordinals equal `raw_observed`, and six mutations of the real dump are
rejected. Its 11 tests pass on Carrack Linux.

## State-chunk deduplication

Each boundary receipt stores about 600 MB of content-addressed `state-bytes` chunks (`<sha256>-chunk`) plus
`*-manifest.json` files. Every receipt of the same case carries identical chunk names: the pilot and the trace
receipt share all 1781 names. At about 1.2 GB per family (racecheck plus coverage receipt), the 559 reviewed families
would need roughly 670 GB, and `/home` had 16-64 GB free.

`fresh_admission.py` accepts a chunk when it:
- is a regular file and not a symlink;
- is read-only;
- has the recorded size;
- hashes to its name;
- appears in SHA256SUMS.

Hard links meet all of these conditions.

`.omo/notes/family-chunk-dedupe.py` hard-links identical chunks inside a single family collection root. It touches
only receipts whose replay has finished, compares the full bytes before linking, renames atomically, and refuses any
other root.

It was tested on a copy (`...-family-dedupe-probe-polaris-20261106-v1`; the original was untouched) holding a second
identical receipt:
- it linked all 1390 chunks (627 MB);
- `du` for the two copies fell from 1,228,080 KB to 615,604 KB;
- SHA256SUMS verified after every step, and the chunks stayed mode 0400.

The extra cost per receipt is therefore only its manifests. Still to do: admission validators on a deduplicated real
root.
