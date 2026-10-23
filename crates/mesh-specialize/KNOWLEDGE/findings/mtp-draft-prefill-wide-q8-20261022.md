# Wide Q8 projections for KV-only draft prefill chunks (2026-10-22)

Lane `m5-draft-prefill`, based on a1bcf383b. Carrack qualification pending.

## What changed

Flag: `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_WIDE_Q8=off|on`, default `off`, parsed once per
process (`OnceLock`) in
`src/kernels/cuda/stream_forward/speculation/decode/draft_prefill/wide_q8.rs`, beside
`MESH_SPECIALIZE_MTP_DRAFT_PREFILL_KV` (`draft_prefill/kv.rs`). Any value other than
`on`/`off` is an error.

Draft prefill runs every prompt row except the last 1..=5 as KV-only wide chunks of up to
2048 rows. Before this change, the Q8 FC and K/V projections in those chunks followed the
process selectors `MESH_SPECIALIZE_MTP_Q8_FC_PREFILL` and `MESH_SPECIALIZE_MTP_Q8_KV_PREFILL`.
Both default to the 5-row window entries (`native_mtp_q8_sliced_k_fc_c8` and the windowed
K/V launches). With the flag `on`, the KV-only chunks use `Choices::WIDE`
regardless of those selectors:

| Projection | Entry | Grid | Rows |
| --- | --- | --- | --- |
| FC | `native_mtp_q8_fc_r64t128` | [80, ceil(rows/128), 1] | 6..=2048 |
| K/V pair | `native_mtp_q8_kv_c128_pair` | [64, ceil(rows/128), 1] | 6..=2048 |

No new kernels were added. Both entries already exist and were reachable through the
two process selectors. This lane only lets draft prefill choose them for its own chunks.
Chunks of 1..=5 rows, the final-chunk path, the hidden-only wide forward
(`MESH_SPECIALIZE_MTP_DRAFT_PREFILL_KV=off`) and the decode/verify paths are unchanged.

Plumbing: `mtp_q8_prefill_schedule::Choices` gained the named constants `WINDOW` and
`WIDE`. `wide::stem`, `wide_kv::forward_kv`, `Model::forward_kv_wide`,
`fc_launch::run_device_input_scheduled` and `SlicePairProjectionRequest.schedule` now take
the schedule explicitly. The hidden-producing forward still passes
`mtp_q8_prefill_schedule::current()`. With the flag `off`, draft prefill passes `current()`
too, so behavior is byte-identical to before.

## Class

CHANGED. The wide entries accumulate each G32 group in a different order than the window
entries, so draft K/V cache rows can round differently and draft acceptance can move. The
target model still decides every emitted token, so target output is unaffected.

## Op check

`xtask specialize mtp-draft-prefill-wide-check --artifact PATH --ptx PATH --device N --output NEW_FILE`
(`src/kernels/mtp_draft_prefill_wide_check.rs`, `src/kernels/cuda/mtp_draft_prefill_wide_check.rs`).

The check loads the native MTP draft from a verified NInfer artifact. It generates random
token ids and random BF16 target hidden rows (SplitMix64, fixed seed, uniform [-3, 3)) for
two chunks: 2048 rows at past 0, then 1000 rows at past 2048, which exercises a partial
128-row tile and a nonzero RoPE offset. It runs `forward_kv_wide` over both chunks under
`Choices::WINDOW` (control) and `Choices::WIDE`, twice each, then reads back the full
`mtp.attention.k`/`.v` cache regions.

Pass criteria, applied to K and V separately:

- mean abs difference / control cache RMS <= 1e-3
- max abs difference <= 3e-2
- no non-finite values
- repeated runs of each schedule are bit-identical

The report includes max/mean abs, RMS, the number of differing values, and per-chunk timing.
Timing is synthetic: it covers one KV-only chunk call per entry and is not model prefill.

## Local validation (macOS, no GPU)

- `cargo fmt -p mesh-specialize -- --check`: exit 0.
- `cargo clippy -p mesh-specialize --all-targets -- -D warnings`: exit 0.
- `cargo clippy -p mesh-specialize --all-targets --target x86_64-unknown-linux-gnu -- -D warnings`:
  exit 101, with only the pre-existing baseline errors (11 lib + 4 lib-test; the baseline
  `native_mtp_q8_projection.rs` `contains()` lint was fixed here). None of the errors is in
  a file this lane added.
- `cargo test -p mesh-specialize --lib`: 909 passed.
- `cargo clippy -p xtask --all-targets -- -D warnings` (native): exit 0. Linux xtask clippy
  cannot build `aws-lc-sys` on macOS.

No device run yet. Correctness, tolerance and the draft-prefill speedup (measured baseline
2.4 / 7.8 / 29 / 113 ms at 512 / 2K / 8K / 32K) still need to be checked on Carrack.


## Carrack operator check, 2026-10-22 (batch gap-wave-20261022, source 5a53ef7bb)

`mtp-draft-prefill-wide-check` exited 1. K and V each had mean_abs / reference RMS of
1.76e-5 / 1.15e-5 (limit 1e-3), repeats were bit-identical and nothing was non-finite.
About 0.95% of values differed (29,485 K and 30,089 V of 3,121,152), with max_abs 0.0625,
over the 0.03 absolute limit. 0.0625 is one BF16 step for |x| in [8, 16), so the absolute
limit was mis-set for BF16 cache storage. The check now bounds each value at 2 BF16 steps
(two BF16 roundings sit between the projection accumulator and the cache) and reports a
0/1/2/3+ step histogram. Rerun pending.

The same report's synthetic chunk timing, which is one KV-only chunk call and not model prefill,
was wide 9.02 / 8.95 ms vs window 6.91 / 6.82 ms at 2048 rows, and 3.26 / 3.27 vs
3.35 / 3.31 ms at 1000 rows. The wide entries are slower at 2048 rows on this path.


### Rerun with the BF16-step bound (2026-10-22 21:5x)

The 2-step ordinal bound failed with max steps 29,682 (K) / 29,847 (V) while max_abs stayed 0.0625 and
mean/RMS stayed 1.8e-5 / 1.1e-5. Histogram (0/1/2/3+ steps): K 3,091,667 / 21,881 / 4,925 / 2,679 and
V 3,091,063 / 26,080 / 1,665 / 2,344. The 3+ values are near zero: a dot product that cancels can
change sign under a different accumulation order, which is thousands of ordinal steps but an error of
order one step of the row's operand scale. The check now measures each error in BF16 steps at
max(|reference|, reference RMS), bounded by 2 steps, and reports `values_over_step_limit`. The unit
test covers a near-zero sign flip passing and a 3-step error at 8.0 failing.

### Rerun 3 and verdict (2026-10-22 22:0x, `run/op-mtp_draft_prefill_wide_q8-rerun3.json`)

With fecff03b4's bound, V passes (max 1.0 step at max(|ref|, RMS); 0 values over 2). K fails on 2 of
3,121,152 values, which reach 4.0 steps (an error of 0.0625 on values in [2, 4)). Every other K value is
within 2 steps, mean/RMS is 1.76e-5 and repeats are bit-identical. K alone exceeds the bound, which fits
the key path: projected K goes through key norm and RoPE, so a one-step projection difference is
scaled by the norm weight (likely cause, not isolated).

The bound was not loosened a third time. **Verdict: negative result.** The operator check does not pass at
the 2-step bound, and the flag is slower anyway: draft prefill +26.7% [1.2647, 1.2719] at BF16 8K,
+27-32% in every batch cell. The only full-request gain (BF16 8K, 0.9942) came from one fewer
speculative round on that prompt, not from speed. `MTP_DRAFT_PREFILL_WIDE_Q8` stays default off and is not
recommended. The structural fix is NInfer's: build draft K/V inside target prefill (`mtp_prefill_chunk`),
not a faster separate pass.
