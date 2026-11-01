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
