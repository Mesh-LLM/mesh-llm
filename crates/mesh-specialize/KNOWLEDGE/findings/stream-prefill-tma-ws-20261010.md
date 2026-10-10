# Warp-specialized A4 TMA prefill (P-1/P-2), 2026-10-10

Opt-in `MESH_SPECIALIZE_NVFP4_TMA_WS=on` (default `off`). Adds `_ws` forms of
`nvfp4_a4_swiglu_prefill_tma` and `nvfp4_a4_linear_add_prefill_tma` with NInfer's
producer warpgroup, `setmaxnreg.dec 40` / `inc 232`, and `ldmatrix` operand loads.

## Shape history

1. 288 threads (one producer warp), PTX capped at `.maxnreg 224`: every launch failed
   with CUDA 701 (out of resources). The register file is split across four SM
   sub-partitions of 16,384 registers; nine warps put three on one sub-partition, and
   3 x 224 x 32 = 21,504 > 16,384. The one-warp partial warpgroup also breaks the
   `setmaxnreg.sync.aligned` rule.
2. 384 threads (warpgroup 2 produces, thread 256 issues TMA), `.maxnreg 168` injected
   by `just specialize-ptx`: launches. ptxas: 168 registers, ~300 B spills per entry.
   `.maxntid 384` instead makes ptxas pick 40 registers for one entry (2.8 KB spills).

## Result (pg19-512, evidence/stream-prefill-tma-ws-20261010/p1b)

| Arm | Prefill tok/s | Tokens |
|---|---|---|
| off (256-thread `_tma`) | 8,370-8,375 | fc866aa3 |
| ws (384-thread `_ws`) | 6,759-6,761 | fc866aa3 |

Bit-identical, 19% slower. The entry cap of 168 registers forces consumer spills that
`setmaxnreg.inc 232` cannot undo, because ptxas allocates for the entry cap. NInfer
compiles the consumer path for 232 registers; matching that needs per-role register
allocation that the Rust/PTX build does not give us. Kept opt-in, not routed.
