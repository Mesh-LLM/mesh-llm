# TMA FP8 A8 prefill tile (2026-10-09)

## Change

`fp8_a8_prefill_tma` is a TMA form of the existing 64x128x128 E4M3 A8 prefill
tile `fp8_a8_prefill_ninfer`. It follows NInfer d44ab584
`fp8_a8_tma_mma.cuh` `Fp8A8TmaMmaSchedule<64,128,128,2,4,3,1>`: three stages,
one 64-token activation box and one 128-row weight box per K128 stage, both
`SWIZZLE_128B`, mbarrier full/empty pairs, thread 0 issues the tiles (no
producer warp), 74,816 B dynamic shared. The swizzled shared layout, MMA
order and epilogue are the cooperative kernel's, so results are bit-identical.

Host: `stream_forward/fp8_prefill_tma.rs` encodes tensor maps lazily, keyed by
(address, rows, width), and `ops.rs` uses the TMA kernel wherever
`fp8_a8_prefill_ninfer` is admitted. `driver_tensor_map.rs` gained
`Swizzle::Bytes128`.

Switch: `MESH_SPECIALIZE_FP8_PREFILL_TMA_SCHEDULE=tma` (default) or `cp-async`
(control).

## Results (RTX 5090, Carrack GPU0)

| Prompt | cp-async tok/s | TMA tok/s | Change | Tokens |
|---|---:|---:|---:|---|
| pg19-512 (qwen-model-bench, 2x2 reps) | 7635-7639 | 7839-7841 | +2.6% | identical (fc866aa3) |
| wiki-2k (2048 chunks, 2x2 reps) | 9061-9069 | 9217-9219 | +1.7% | identical (eb383a56) |
| pg19-8k (2048 chunks, 2x2 reps) | 8267-8288 | 8425-8429 | +1.8% | identical (dc620de6) |

ptxas: 77 registers, no spills (`fp8_a8_prefill_ninfer` 79).

Sanitizers on a 2048-row wiki-2k chunk with `--kernel-name regex=fp8_a8_prefill_tma`:
memcheck 0, synccheck 0, racecheck 0 (racecheck limited to 4 launches).

## Gap that remains

NInfer prefill is 10,588 / 15,218 / 14,421 tok/s on the same prompts. NInfer
routes FP8 A8 shapes to wider TMA tiles (`<128,128>`, `<128,256>`, `<192,128>`)
and split-K "Bulk" schedules above ~192-768 tokens. This port keeps our 64x128
tile, so the per-launch FP8 cost at 512+ rows is still above NInfer's op-bench
numbers. Split-K changes the summation order and would need the quality gate.

Evidence: `evidence/stream-prefill-tma-fp8-20261009/`.
