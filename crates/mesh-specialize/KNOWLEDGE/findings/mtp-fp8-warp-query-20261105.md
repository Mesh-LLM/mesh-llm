# Warp-per-row FP8 MTP draft query transform, 2026-11-05

Status: opt-in, default OFF. ptxas, host tests, GPU bitwise check and all four compute-sanitizer tools MEASURED clean; timing PENDING.
Selector: `MESH_SPECIALIZE_MTP_FP8_WARP_QUERY=off|on` (process-fixed; `on` without the FP8 draft cache is a startup error).
Entries: `fp8_kv_grouped_mma_decode_warp`, `fp8_kv_grouped_mma_decode_warp_position` (native MTP FP8 draft, rows==1 partial, eager and graph).
Review: `.omo/notes/fp8-grouped-mma-warp-row-review.md`; patch `.omo/notes/fp8-grouped-mma-warp-row.patch`.
Base: HEAD 6549ee737a plus working-tree changes. Device: Carrack RTX 5090 sm_120a.

## Change
The current entry transforms the CTA's 6 packed query rows serially (26 `bar.sync` per row, 156 before the first K/V wait).
The new entries give each row to one warp (8 values per lane, shuffle butterfly, one sync), as NInfer `causal/fp8/grouped_mma.cuh`.
Intended EXACT versus the existing partial words (same stride order, operands, scale, cvt); confirmed bitwise on the GPU (see below).

## MEASURED
- ptxas (Carrack, sm_120a): current `fp8_kv_grouped_mma_decode` and `_position` 128 registers, 88 B spill (at the `.maxntid 256/.minnctapersm 2` cap).
  New `_warp` 107 registers, `_warp_position` 109 registers, 0 spill.
- Host tests: 7 pass (`kv_fp8_grouped_warp.rs`: parse/default-off, process-fixed, prerequisite, rows==1 routing, bounds, PDL membership).
- Parent fixes while integrating: a test path `super::grouped` -> `ptx_launch_bounds::grouped`; clippy `chunks_exact` -> `as_chunks`.

## MEASURED on GPU (Carrack RTX 5090, GPU-80ded6bd, driver API 13040; correctness only, no timing)
- `mtp-fp8-warp-query-check`, gates-v2 xtask 7ea91102 / PTX 57508fa4: exit 0, all_passed, 5 cases, 0 failed; bitwise against
  `fp8_kv_grouped_mma_decode[_position]` + `attention_split_reduce_bf16`, reference host FP64. Regression checks in the same run:
  `kv-fp8-grouped-check` and `mtp-draft-fp8-kv-check` both exit 0, all_passed. GPU0 apps empty before and after.
  Evidence root `combined-optin-operator-checks-polaris-20261105-v1`.
- compute-sanitizer 2026.3.0, gates-v3 xtask 49ad0080 / PTX 0e7b9336, root `combined-optin-sanitizer-polaris-20261105-v1`:
  memcheck, synccheck, initcheck `ERROR SUMMARY: 0 errors`; racecheck `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`.
  All exit 0, all_passed.
- ptxas sm_120a on gates-v3: `_warp` 107 and `_warp_position` 109 registers, 0 spill (current entries 128 registers, 88 B spill).

## PENDING (nothing below is claimed)
- Per-call timing (promote only if `_warp*` <= 14.7 us/call) and 7 alternating FP8 pg19-8k mtp4 pairs with identical IDs (MTP partial delta <= 0.02 ms/round).
- The two-part P and doubled PV MMAs remain, so only part of the 10.1 us gap may close (hypothesis).

## Limitations / rule
Zero spill is a compile-time result, not a speedup. The 88 B spill belongs to the current entries only.
Do not report any decode or MTP gain from this entry until the paired GPU runs exist.
