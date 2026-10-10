# FP8 A8 TMA tile table (2026-10-10)

`MESH_SPECIALIZE_FP8_PREFILL_TMA_TILE` selects the FP8 A8 prefill TMA tile:
`t64r128` (default, the existing `fp8_a8_prefill_tma`), `t32r64`, `t64r256`,
`t96r256`, `t192r128`. The extra tiles are ports of the shapes in NInfer
d44ab584 `src/ops/linear/fp8/shapes/*.cu`. Same K order and epilogue, so tokens
match the default.

## Result (Carrack RTX 5090, 32 output tokens, 2 reps)

| Tile | pg19-512 prefill tok/s | story-128 (106 rows) tok/s |
|---|---|---|
| t64r128 (default) | 8,364-8,368 | 3,374-3,377 |
| t32r64 | 7,297-7,299 | 3,299-3,301 |
| t64r256 | 8,155-8,167 | 2,799 |
| t96r256 | 7,557-7,564 | 2,354-2,356 |
| t192r128 | 7,469-7,475 | 2,331-2,333 |

Tokens identical in every arm (pg19-512 `fc866aa3`, story-128 `f85b8435`).

Every alternative tile is slower when applied to all FP8 projections, so the
default stays `t64r128` and the table stays opt-in. NInfer picks tiles per
(N, K) and token count; a per-shape router was not built because no single
tile won at either size. Sanitizers were not run on the opt-in tiles.

Evidence: `evidence/stream-prefill-fp8-tile-table-20261010/`.
