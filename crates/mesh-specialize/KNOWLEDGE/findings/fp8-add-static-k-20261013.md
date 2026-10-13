# Static-K FP8 linear-add decode GEMV

Status: Default (switch in 756c61def, default flipped in e735f7023). Output tokens are identical.
GPU: RTX 5090 (Carrack GPU0), sm_120a, driver 615.71.09. Model: Qwen3.8-27B NVFP4.
Evidence: `KNOWLEDGE/evidence/fp8-add-static-k-20261013/` (w74, plus the SASS dumps in `sass-add-20261013/`).

## Diagnosis (SASS)

Our `fp8_a16_linear_add_decode` and NInfer's `fp8_a16_gemv_kernel<Fp8A16GemvSchedule<8,2,8,4,...>, K>` split work the same way: grid 320 x 256 threads, 2 rows per warp, full K per warp, two 256-value phases per loop iteration, warp-only shuffle reduction. They use the same FFMA chains and 40 registers. The loop bodies differ by 4 instructions. The difference is issue order. Ours issued phase 0's three loads, consumed them, then issued phase 1's, so only 16 B per lane of weights were in flight at each stall. NInfer issues all 12 loads of the iteration before the first FFMA, from one weight base with immediate row offsets, because K is a compile-time constant. With only about 16 resident warps per SM, bytes in flight per warp set the bandwidth: about 1.36 TB/s for ours against 1.70 TB/s.

## Change

`fp8_a16_linear_add_decode_k6144` and `_k17408` keep a rolled loop with an opaque trip count. Each iteration issues four weight loads (`w`, `w+K`, `w+256`, `w+K+256`, `ld.global.nc.v2`, no L1::no_allocate) and both activation loads before the unchanged `accumulate_rows` calls. The reduction and epilogue are the same code. SASS shows six LDGs before the first FFMA, immediate row offsets, and a uniform `BRA.U` loop. 38 registers, no spills. K=6144 covers the GDN and attention out-projections; K=17408 covers MLP down. Other shapes fall back to the dynamic kernel.

## Result (w74; order dyn / st / st2 / dyn2)

| Metric | Dynamic | Static-K | NInfer |
| --- | --- | --- | --- |
| Per launch, K=6144 (eager profile) | 27.85 µs (mixed) | 22.46 µs | 22.2 µs |
| Per launch, K=17408 | — | 57.32 µs | — |
| Linear-add per token | 16.0 ms per 8 tokens (576 launches) | 15.2 ms | — |
| Plain decode pg19-512 | 73.51 tok/s | 74.04 | 76.81 (w56) |
| Plain decode story-128 | 73.67 tok/s | 74.20 | 76.85 |
| Plain decode wiki-32k | 61.06 tok/s | 61.43 | 69.74 |

Tokens match the default references: 9969b648, 075581b5, and 50e9d6cd at 32K. The K=6144 entry now runs at NInfer's per-launch time. The K=17408 entry (8 launches per token) runs at about 1.55 TB/s and is the next linear-add candidate. The remaining plain-decode gap is about 3.6% at short context and 12% at 32K.
