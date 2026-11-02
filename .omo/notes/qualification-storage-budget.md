# Qualification storage budget

The 224 boundary rows alone have a **1,930.01 GiB no-dedup logical snapshot upper bound**, before reports, filesystem overhead, the other 182 rows, and temporary files. The largest single boundary row has a **55.76 GiB logical upper bound**. These are not predicted disk usage: the writer already deduplicates identical 512 KiB chunks, including across the 56 cases in each KV/graph batch. The amount of actual reuse is content-dependent. Consequently, the available evidence does **not** establish that the complete 406-row run fits in the stated 178 GiB on `/home`, nor prove that it cannot fit. Do not start it on that capacity as a guaranteed-fit run. The 13 GiB `/data` and 178 GiB `/home` figures are caller-provided, not independently measured here.

## Historical boundary measurements

The parent reports that `.omo/notes/qualification-storage-measure.sh` returned `status: measured` with no warnings for two historical Carrack directories. These are parent-reported results, not independently inspected by this note's author. They are historical evidence, not a measurement of the current default or current qualification; the complete 56-case partition used canonical arithmetic.

For `/data/parity4-evidence-20261025/qualification-bf16-eager-short/boundary-bf16-off`, eight cases share one `state-bytes` store. The parent reports 4,774 chunk files using 2,069,577,728 allocated bytes, 1,560 manifest files using 6,389,760 allocated bytes, and 2,079,444,992 allocated bytes for the measured directory. This historical batch had six passes and two identity failures.

The parent reported these individual short-case values. Unique bytes are allocated bytes for chunks referenced by that case; they are not additive across cases sharing a store.

| Prompt tokens | Per-case unique allocated chunk bytes | Referenced logical bytes |
|---:|---:|---:|
| 1 | ~309,653,504 | 928,182,272 |
| 2,047 | ~490,758,144 | 1,850,028,032 |
| 2,048 | ~473,079,808 | 1,850,486,784 |
| 2,049 | ~627,175,424 | 2,469,203,968 |

For `/data/parity4-evidence-20261025/qualification-core-head-fb5ae9ecbc/boundary-bf16-auto`, the parent reports all 56 cases measured: 6,795,898,880 allocated bytes, 6,786,085,220 apparent bytes, and 17,704 filesystem objects in total. Its 14,164 chunk files accounted for 6,727,364,608 allocated bytes and 6,726,831,104 apparent bytes; its 3,425 manifest files accounted for 17,027,072 allocated bytes and 5,546,808 apparent bytes. Each of the eight 32,767-token cases referenced approximately 5,270,298,624 unique allocated chunk bytes; these per-case values overlap and must not be summed as partition usage.

These measurements make a fit in 178 GiB plausible, but do not guarantee it. They cover historical data, including one 56-case partition, not the full 406-row run. The current run's retained size and available capacity remain unknown. The measurement script checks snapshot names and extents but does not hash chunk contents or certify replay.

## Calculation and scope

The runner's `inventory` function was executed without invoking its `main`: it returned 406 rows, including 224 boundary, 8 EOS, 20 failure, 4 interleaving, 12 stack-sanitizer, 22 operator, 66 operator-sanitizer, 42 quality, and 8 generation rows. `run-qualification.sh` verifies 4 paths x 7 prompt lengths x 2 depths per KV/graph batch, with 2 KV types and 2 graph modes. The four batches each have their own output directory and `state-bytes` store. Each batch contains 56 cases, not 56 separate stores.

For a successful ordinary boundary case, use the following conservative logical byte count before any chunk deduplication. The source owners are `crates/mesh-specialize/src/packages/qwen3_8_27b/schedule.rs`, `decoder.rs`, `src/kernels/cuda/stream_forward/prefill_boundary_check/{compare,capture,live,execution}.rs`, and `tools/xtask/src/specialize/prefill_boundary_check.rs`.

- `G = 48 * (3 * 10240 * 2 + 48 * 128 * 128 * 4) = 153,944,064` bytes of GDN history and recurrent state per target snapshot. The 64-layer schedule has 48 GDN and 16 full-attention layers.
- Target active KV bytes per token `K` are `16 * 2 * 2048 = 65,536` for BF16 and `16 * 2 * (1024 + 8 + 16) = 33,536` for FP8. Inactive capacity tails aren't captured.
- Bound draft KV by `D = 2 * 2048 = 4,096` bytes per token, even for FP8 target rows. Actual draft can be FP8, with `2 * (1024 + 8 + 16) = 2,096` bytes per token, depending on its selected mode. This bound also treats every chunk as having a draft at the full target frontier, although fresh and non-fused cases don't.
- Hidden bytes per active prompt token `H = 5120 * 2 = 10,240`. One terminal logits blob is `L = 248320 * 2 = 496,640` bytes.
- Let `n` be prompt tokens, `E = [min(2048*i, n) for i in 1..ceil(n/2048)]`, and `o = 256` for `n >= 8192`, otherwise `16`. A chunk snapshot is bounded by `G + (K+D+H)*e`. There is one additional draft-initialized snapshot at `n`, with logits; one terminal chunk logits blob; and one final target/draft continuation state at frontier at most `n+o-1`. Run and Skip are independent captures. Thus:

```text
B(n,K) = 2 * ( sum(e in E, G + (K+D+H)*e)
             + G + (K+D+H)*n + L
             + G + (K+D)*(n+o-1) + L )
```

This intentionally counts identical Run/Skip data, unchanged target/hidden/logits on initialization, all cross-case duplicates, and draft-at-frontier repeatedly. Successful comparison enforces equal Run/Skip bytes, so it is an especially loose disk upper bound. It excludes manifests, JSON, file-system block allocation, logs, score data, temporary files, sanitizer family/coverage outputs, opt-in diagnostics, and failure leftovers. It is a bound for logical payload of successful ordinary boundary rows, **not** an upper bound for the full run's disk consumption.

| n | sum(E) | BF16 B, bytes | FP8 B, bytes |
|---:|---:|---:|---:|
| 1 | 1 | 928,198,656 | 927,046,656 |
| 2,047 | 2,047 | 1,866,805,248 | 1,472,821,248 |
| 2,048 | 2,048 | 1,867,264,000 | 1,473,088,000 |
| 2,049 | 4,097 | 2,502,766,592 | 1,977,326,592 |
| 4,096 | 6,144 | 3,441,831,936 | 2,523,367,936 |
| 8,192 | 20,480 | 7,605,858,304 | 5,230,242,304 |
| 32,767 | 278,527 | 59,870,097,408 | 37,833,873,408 |

For each length and KV type there are 16 rows (2 graphs x 4 paths x 2 depths). Therefore `16 * sum_n(B(n,65536) + B(n,33536)) = 2,072,329,412,608 bytes = 1,930.007 GiB`. Max is the BF16 32,767-token row, 59,870,097,408 bytes = 55.758 GiB. These figures were calculated with Python integer arithmetic, not by running inference. 178 GiB is 191,126,044,672 bytes; the logical bound is about 10.84 times that. This ratio cannot be used as a proof of actual disk exhaustion.

Additional storage is material and not quantified here: interleaving takes many extra target snapshots; EOS/failure and stack-sanitizer cases use separate stores, and racecheck can launch per-family runs plus separate coverage runs. Quality scores, JSON reports, logs, manifests, and filesystem metadata also consume space. Actual content identity across chunks and cases, sanitizer family execution/reuse, compression ratio, and current free bytes on the destination remain unknown. Failure runs may retain partial evidence. No source-derived positive lower bound on the unique content sufficient to prove non-fit was established.

## Existing lossless retention

`snapshot.rs` already persists read-only, SHA-256-addressed 512 KiB chunks and hashed manifests. An existing candidate is checked for matching length, read-only permissions, and exact bytes before reuse; replay reads and hashes chunks and checks full content. `xtask` shares a store across the cases in one batch, but not across its four batch directories or separate edge/sanitizer output directories. This is the smallest existing supported in-run reduction; it is automatic and needs no new mechanism. There is no proven maximum deduplication ratio or guaranteed total fit.

The existing quality evidence also records a lossless `.tar.xz` archive with verified extracted hashes and archive-only quality replay: `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/bf16-context4096-quality-archive{.md,-receipt.json,-only-replay.json}`. That is evidence for **quality data**, not a measured boundary snapshot compression ratio or direct replay from a compressed archive. Native boundary replay reopens immutable manifest/chunk paths referenced by the original report and does not relocate them (`src/kernels/prefill_boundary_check/replay.rs`). A compressed archive alone is not directly replayable; extraction must restore the original paths and bytes, readonly metadata, and sufficient space before replay. No archive operation, relocation, deletion, or GPU replay was performed in this check. Additional adequately sized storage remains the only supported guaranteed-capacity answer until actual retained unique bytes and all other outputs are measured.
