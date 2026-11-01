# 9..24-row prefill: FP8 projections fall back to the slow A16 exact path (2026-11-01)

Found while sweeping the t128ldm SwiGLU route: a 9-token prefill takes 73.3 ms (3 repetitions: 73.26, 73.38,
73.30), against 24.9 ms at 64 tokens. Matched nsys of the same 9-token prompt (`inputs/prefill9-nsys.sh`, evidence
`/data/parity4-evidence-20261025/prefill9-nsys-7eb7110985`, bundle final-bundle-7eb7110985, BF16 KV, MTP off):

| Ours (one forward, 958 launches) | Grid | Launches | Per launch | Total |
|---|---|---|---|---|
| `fp8_linear_exact4` | 1280 | 72 | 233.8 us | 20.1 ms |
| `fp8_linear_exact4` | 2560 | 48 | 361.6 us | 17.5 ms |
| `fp8_linear_exact4` | 1536 | 48 | 226.4 us | 10.9 ms |
| `fp8_linear_exact4` | 3072 | 16 | 429.2 us | 6.9 ms |
| `nvfp4_a4_linear_add_prefill_t32` | 40 | 56 | 107.9 us | 6.1 ms |
| `nvfp4_a4_swiglu_prefill_t32` | 272 | 56 | 94.9 us | 5.4 ms |

`fp8_linear_exact4` is ~55 ms of the 73 ms. NInfer's trace window covered four forwards (224 launches each of
`nvfp4_a4_mma_kernel`), so about 27 ms per forward; its FP8 projections at this size run
`fp8_a16_sliced_k_mma_kernel` (grid 1024 at 52.8 us, grid 320 at 22.8 us), roughly 4 ms per forward.

Cause: `fp8_prefill_schedule.rs` admits the A8 prefill kernels only from 11..25 rows depending on shape
(`(14336|12288|1024, 5120) => m >= 12`, `(16384|10240|6144, 5120) => m >= 11`, `(5120, 17408|6144) => m >= 25`);
smaller prefills use the A16 exact path, which is ~10x slower than NInfer's sliced-K A16 MMA at 9 rows.

Status: open gap for ~9..24-token prompts (~2.7x prefill). Not in the 35-cell matrix (smallest input 106 tokens), so
it does not block the parity gate, but it is an inferior technique for short prompts. Candidate fix: a sliced-K
A16 MMA kernel (NInfer `fp8_a16_sliced_k_mma`) for the small-row FP8 projections, or lowering the A8 thresholds
if the A8 path is faster at these sizes (that route changes arithmetic and needs the CHANGED-candidate gates).

## NInfer's small-token FP8 dispatch, and what we already have (2026-11-02)

NInfer `src/ops/linear/projection/fp8/shapes/n14336_k5120.cu` `launch_a16`: tokens == 1 GEMV; 2..16
`fp8_linear_a16_sliced_k<Fp8SlicedInstance<16,4,1>>`; 17..24 `<32,4,2>`; 25..32 `<32,4,1>`; 33..64 and 65..128
`Fp8A16MmaSchedule`. `uses_a8` returns `max_tokens >= 17`, so A8 starts at 17 tokens; 9..16 rows stay on sliced-K.

We already port `fp8_a16_sliced_k_mma_kernel` (`kernels/nvptx/a16_verify/fp8.rs`), but only in the verify path
(`stream_forward/verify_schedule.rs`, `MIN_ROWS = 2`, `MAX_ROWS = 5`) and only the 8-token-per-warp instances
(`Fp8W16S1`, `Fp8W8S2`), although the module notes the kernels serve 1..=8. Prefill forwards of 6..A8-threshold rows
fall to `fp8_linear_exact4` (the 9-token cost above).

Plan, queued behind the matrix work (no matrix cell is this short): extend the sliced-K port with the 16- and
32-token instances and route 6..32-row FP8 prefill projections to it per shape, as NInfer does. The sliced-K kernels
sum in a different order than the exact path (the verify-schedule module doc says so), so this is a CHANGED candidate
needing the NLL <= +0.1% gate and determinism checks, not only token identity.

Implementation design: [fp8-prefill-sliced-design-20261102](fp8-prefill-sliced-design-20261102.md).
