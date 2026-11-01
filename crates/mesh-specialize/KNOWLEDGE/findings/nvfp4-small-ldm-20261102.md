# ldmatrix forms of the M32/M64 NVFP4 small tiles: promoted default (2026-11-02)

`MESH_SPECIALIZE_NVFP4_SMALL_LDM` (default on; `off` restores the scalar `_t32`/`_t64` entries as the control)
loads `nvfp4_a4_{linear_add,swiglu}_prefill_t{32,64}ldm` (commit b9c5643ffb): the column-outer `ldmatrix.x4/x2`
operands, branch-free scales and 64B-swizzled code staging of the promoted t128ldm SwiGLU tile
([nvfp4-swiglu-t128-w16-20261101](nvfp4-swiglu-t128-w16-20261101.md)), applied to the small tiles. The linear-add
staging gains `issue_sw64` (one body with `issue`, only the chunk XOR differs). K order, MMAs and epilogues are
unchanged. ptxas 13.4: 64/92/64/92 registers, 0 spill.

Why: at 106 rows the t32 down kernel ran 102.9 us per launch against NInfer's 42.7 us (nsys, prefill106-nsys-
e5948b51d4). ncu (`inputs/down106-ncu.sh`, `down106-ncu-e5948b51d4`): 141.8 us, 43.9 M instructions and 5.22 M bank
conflicts per launch; SASS 87.8 M warp instructions of which only 2.79 M OMMA (IADD 19.0 M, LDS 15.8 M, MOV 11.2 M,
BRA 4.7 M). The NInfer row of that ncu run selected a mix of `nvfp4_a4_mma_kernel` instances (grid filter matched
the per-axis value, not total CTAs) and is not used.

All comparisons use 3 repetitions per run with the last compared, alternating arm order.

| Check | Script / evidence | Result |
|---|---|---|
| BF16 32/64/106/192 rows, 3 pairs | `inputs/small-ldm-ab.sh`, `small-ldm-b9c5643ffb` | 0.9532, 0.9431, 0.9576, 0.9499; IDs 12/12 |
| FP8 KV 32/106 rows, 5 pairs | `inputs/small-ldm-fp8.sh`, `small-ldm-fp8-b9c5643ffb` | 0.9507 (0.9492..0.9514), 0.9540 (0.9416..0.9548); IDs 10/10 |
| Sanitizers 32 + 106 rows | `inputs/small-ldm-san2.sh`, `small-ldm-san2-b9c5643ffb` | memcheck 0, synccheck 0, racecheck 0; t32ldm linear-add 112+112, SwiGLU 112 |
| Sanitizers 64 rows | `inputs/small-ldm-san64.sh`, `small-ldm-san64-b9c5643ffb` | memcheck 0, synccheck 0, racecheck 0; t64ldm linear-add 112, SwiGLU 112 |

Every on run beat its paired off run. At 32/64 rows both MLP GEMMs use the small tiles; at 106/192 only the down
route does (gate/up is t128ldm in both arms).

Negative evidence kept: the first sanitizer run (`small-ldm-san-b9c5643ffb`, `INVALID-FILTER.txt`) checked nothing:
compute-sanitizer rejects ncu's `regex:` kernel filter ("Filter ill-formed", rc=1 before launch). Use additive
`--kernel-name kns=<substring>` filters.
