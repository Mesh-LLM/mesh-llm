# Tail-round paired projection (MESH_SPECIALIZE_TAIL_PAIRED): negative evidence

Date 2026-10-30. CPU-only analysis; no GPU, no Cargo, no index operations, no commit.
Strategy reference: `.omo/notes/kernel-research-fable.md` item #10.

## Verdict

Stopped without implementing it. Tail verify rounds are too rare for a paired
tail launch to move the GDN QKV/Z or attention QKV gap. The upper bound is
0.0009 ms/round for GDN and 0.003 ms/round for attention, while the gap to close
is 0.047-0.049 and 0.023-0.026 ms/round. The reattribution's premise
("dominant pair calls at parity, delta is tail count inflation") came from
averaging the tail calls in with the five-row calls. Split by row count, our
five-row GDN pair is 1.0 us per layer slower than NInfer's segmented kernel.
That per-call difference accounts for 98% of the GDN delta.

No `tail.patch`, gate logs, or `tail-run.sh` were produced. With no code change
there was nothing to gate. A seven-pair A/B can't resolve a change worth at most
0.0009 ms/round (0.005% of an 18 ms round).

## Reproduce

```sh
python3 .omo/notes/tail-count.py /tmp/verify-reattribution > .omo/notes/tail-count.txt
```

The inputs are the immutable nsys sqlite/JSON copies used by
`verify-round-reattribution-20261030.md`, with the same windows and round counts.
The output is saved as `.omo/notes/tail-count.txt`. Adjacent split-launch gaps
are in `.omo/notes/tail-gaps.txt`.

## (1) Inventory of tail-round dispatch

Each request is 256 outputs at MTP4. Every round verifies 5 rows except the
final round(s), which are trimmed to the remaining output budget.
`verify_rows`/`rounds` from the run JSON: BF16 486/98, FP8 444/89.

| KV | full 5-row rounds | tail rounds | tail rows |
| --- | --- | --- | --- |
| BF16 | 96 | 2 | one 4-row, one 2-row |
| FP8 | 88 | 1 | one 4-row |

Per tail round, from `verify_schedule.rs::simt_fp8` and the nsys grids:

- GDN (48 layers): two launches per layer instead of one pair launch.
  - qkv `[5120,10240]` uses `fp8_a16_simt_r2v16s_t{2,4}` grid 640.
  - z `[5120,6144]` uses the same kernel at grid 384.
  - Outputs go to the qkv and z `ProjectionSlots` (values + raw).
- Attention (16 layers): three launches per layer instead of two (q+gate
  single plus k+v pair).
  - q+gate `[5120,12288]` uses grid 768.
  - k and v `[5120,1024]` each use grid 64.
  - The kernel is `fp8_a16_simt_r2v16p_t2` at T=2 and `fp8_a16_simt_r2v16s_t4`
    at T=4.

Extra launches per tail round: 48 + 32 = 80. The whole request has 160 BF16 /
80 FP8 such launches. The measured inter-launch gap between adjacent split
launches is 0.180 us mean (max 0.192 us). Recovering it all would be about
14 us per tail round.

## Numbers (ms/round unless noted)

The "as 5-row" column prices every round at our measured five-row per-layer
cost. "tail part" is actual minus as-5-row, the most any tail-only change can
recover. Recovering it would also need the tail launch to be cheaper than the
five-row pair, which a segmented two-row kernel would not be.

| KV, role | ours actual | ours as 5-row | NInfer | per-call part | tail part |
| --- | --- | --- | --- | --- | --- |
| BF16 GDN QKV/Z | 2.582568 | 2.581917 | 2.533995 | +0.047922 | +0.000651 |
| FP8 GDN QKV/Z | 2.585666 | 2.584776 | 2.538721 | +0.046055 | +0.000890 |
| BF16 attn QKV | 0.773401 | 0.770466 | 0.747526 | +0.022940 | +0.002935 |
| FP8 attn QKV | 0.773525 | 0.770796 | 0.747274 | +0.023522 | +0.002729 |

Per-call means for five-row rounds only:

| Kernel | ours mean | ours p10-p90 | NInfer mean | NInfer p10-p90 |
| --- | --- | --- | --- | --- |
| GDN pair `fp8_a16_small_t_w16s1_pair` grid 1024 (vs `fp8_a16_sliced_k_mma_kernel <10240,6144>`) | 53.790 us BF16 / 53.850 FP8 | 53.31-54.11 | 52.792 / 52.890 | 52.29-53.28 |
| Attention per layer: `w16s1` grid 768 + pair grid 128 (vs segmented `<6144,1024,6144,1024>` grid 896) | 39.314 + 8.841 = 48.155 us | | 46.720 | |

The reattribution's 52.727 us "mean" is 2.582568 x 98 / 4800 calls. It mixes
4608 five-row calls (53.79 us) with 192 tail split calls (20-34 us), so it
understates the five-row per-call gap.

## Where the GDN/attention delta actually is

The delta is a steady per-call gap of about +1.0 us per GDN layer and about
+1.4 us per attention layer in five-row verify. The GDN p10/p90 bands don't
overlap: our p10 of 53.31 us is above NInfer's p90 of 53.28. For attention,
part of the gap is our two launches against NInfer's one; the k+v pair alone is
8.84 us.

The follow-ups belong to this five-row path:

- Look at `fp8_a16_small_t_w16s1_pair` against NInfer's
  `Fp8A16SlicedKMmaSchedule<4,16,7,...>`. Our pair runs the `w16s1`
  schedule; NInfer's GDN template has stage parameter 7 where attention uses 2.
- Fold attention q+gate/k/v into one segmented launch.

Neither is a tail-round change.

## Item #10 status

As stated (tail-shape dispatch/packing), item #10 is worth at most
0.0007-0.003 ms/round. Re-scope it to the five-row per-call schedule gap before
further work.
