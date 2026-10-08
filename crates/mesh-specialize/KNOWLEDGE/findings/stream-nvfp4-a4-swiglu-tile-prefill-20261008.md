# NVFP4 A4 SwiGLU 128-token tile for prefill (2026-10-08)

The 128-token A4 tile ([stream-nvfp4-a4-tile-prefill-20261008](stream-nvfp4-a4-tile-prefill-20261008.md))
covered the plain projection and the down-projection linear-add. The fused gate/up SwiGLU
kernel stayed on the 256-token tile and was the largest prefill kernel (21.0 ms of 76.0 ms on
pg19-512). This change adds `nvfp4_a4_swiglu_prefill_t128`, the same generic mainloop,
staging and epilogue instantiated for 128 tokens. The `MESH_SPECIALIZE_NVFP4_A4_TILE` switch
now selects it too: `auto` uses it up to 1024 rows, `t256` restores the old kernel.
Arithmetic is unchanged.

xtask e58759a76274c44c040e85e3a3426ce4126c2c2d220f5159dd048928c1c80da0, PTX
78c7b52d0a2e75c1af2e46bac098d5662cbfe60908ba80e1df099836ccd012c1. Carrack GPU0 (RTX 5090).
Evidence: [stream-nvfp4-a4-swiglu-tile-20261008](../evidence/stream-nvfp4-a4-swiglu-tile-20261008/).

## What changed

Grid [n/64, ceil(m/128)], 256 threads, 55,296 B dynamic shared memory. ptxas: 168 registers,
no stack frame, no spills (the 256-token entry stays at 255 registers). The unused 256-only
`activation`/`accumulate` wrappers in `nvfp4_a4_prefill.rs` were removed.

## Correctness

Generated tokens match the `t256` control exactly on story-128 and pg19-512 with 256 outputs,
forward and reverse order. The output is bit-identical, so no quality-gate score run was
needed. 2048-row chunks use the 256-token tile under `auto`, so no chunk bench was run.

compute-sanitizer with kernel filter `nvfp4_a4_swiglu_prefill_t128` on story-128: memcheck 0
errors, synccheck 0 errors, racecheck 0 hazards (0 errors, 0 warnings).

## Performance

Prefill tok/s across repetitions and both orders.

| Prompt | `t256` | Previous default | `auto` (this change) |
| --- | --- | --- | --- |
| story-128 (106 tokens) | 2246-2248 | ~2641 | 2902-2928 |
| pg19-512 | 6221-6235 | ~6950 | 7067-7076 |

Decode is unchanged (62.2-62.4 tok/s).

## Profile after the change

pg19-512 prefill: 1230 launches, 75.1 ms (76.0 before); story-128 38.3 ms (42.3 before). The
SwiGLU kernel went from 21.0 ms (grid [272, 2]) to 20.2 ms (grid [272, 4]). At 512 rows the
256-token grid already had 544 CTAs, so the gain is small there; most of it shows on short
prompts. The FP8 A8 projections (grids 320/640/384/768, about 24 ms) and
`fp8_quantize_bf16` (4.4 ms) are now the largest remaining non-SwiGLU costs.
