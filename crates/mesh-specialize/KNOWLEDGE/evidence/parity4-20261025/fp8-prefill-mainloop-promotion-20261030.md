# FP8 prefill 128x256 producer-warp mainloop: promotion evidence, 2026-10-30

`MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP` unset now selects `fp8_gemm_tail_partial_producer` (one
TMA producer warp plus eight compute warps, 168-register cap, 0 spill, hot loop 206 instructions per
K128). `off` keeps the single-role entry as the explicit control. Arithmetic: EXACT (same MMAs in the
same K order per accumulator; split partials, reduce, scales and BF16 rounding unchanged).

Cause addressed (static SASS comparison, `findings/fp8-prefill-mainloop-20261030.md`): our thread 0
both computed and refilled TMA stages behind the slowest warp; NInfer uses a dedicated ninth producer
warp. Hot loop 284 -> 206 instructions per K128 (NInfer 245); epilogue scale loads 192 -> per-tile.

Operator (`fp8-prefill-mainloop-check`): 16 cases at rows 1/2047/2048/2049, split and unsplit,
0 bit mismatches vs the current entry, FP64 tolerance pass; existing `fp8-gemm-tail-check` passes.

Prefill A/B (Carrack GPU0, 7 alternating pairs, pg19, 2 outputs;
`/data/parity4-evidence-20261025/fp8ml-20261030/summary.tsv`):

| KV | Prompt | off ms | on ms | Paired delta | Pairs faster | IDs identical |
|---|---|---|---|---|---|---|
| BF16 | 8192 | 599.49 | 595.31 | -0.656% | 7/7 | 7/7 |
| BF16 | 2048 | 132.48 | 131.90 | -0.563% | 5/7 | 7/7 |
| FP8 | 8192 | 604.35 | 600.37 | -0.630% | 7/7 | 7/7 |
| FP8 | 2048 | 135.51 | 134.72 | -0.600% | 5/7 | 7/7 |

Safety (`/data/parity4-evidence-20261025/fp8ml-san-20261030`): synccheck 0 errors, racecheck
0 hazards, memcheck 0 errors on the operator check (all_passed true).
Host gates: cargo fmt --all --check, mesh-specialize lib tests (1835 passed), clippy -D warnings.
