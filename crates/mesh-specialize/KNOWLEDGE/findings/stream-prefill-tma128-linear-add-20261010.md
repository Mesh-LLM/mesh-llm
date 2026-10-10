# 128-token TMA linear+add prefill (2026-10-10)

NInfer d44ab584 has a 128-token TMA schedule for linear projections. Our
256-token TMA linear+add was 3.8% slower at 512 rows, so it only runs from
1024 rows. `nvfp4_a4_linear_add_prefill_tma128` (grid `[n/128, ceil(m/128)]`,
256 threads, 83,008 bytes dynamic shared, 128-row activation boxes) now covers
256..=1023 rows.

Switch: `MESH_SPECIALIZE_NVFP4_LINEAR_ADD_TMA128=on` (default) | `off`.

| pg19-512 prefill | tok/s (2 reps) |
|---|---|
| off (cooperative t128) | 8231, 8236, 8234, 8234 |
| on (TMA 128) | 8371, 8370, 8369, 8368 |

+1.7%. Tokens identical in every arm (md5 fc866aa3). memcheck, synccheck and
racecheck clean on `nvfp4_a4_linear_add_prefill_tma128`.

Evidence: `evidence/stream-prefill-tma128-linear-add-20261010/`.
