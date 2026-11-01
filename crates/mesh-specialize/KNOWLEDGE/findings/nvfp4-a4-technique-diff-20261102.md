# Technique diff: our NVFP4 A4 prefill tiles vs NInfer `nvfp4_a4_mma_kernel` (2026-11-02)

Source read: NInfer 2c94555b `src/ops/linear/kernels/nvfp4/nvfp4_a4_mma.cuh` (344 lines) and `nvfp4_schedule.cuh:94-127`.
NInfer's down (`M32N128 = Nvfp4A4MmaSchedule<32,128,256,2,4,2,1>`) and gate/up (`M128N128 = <128,128,256,4,4,2,1>`)
at short prompts are the same template, so this diff covers both remaining MLP gaps at 106 tokens (down +2.2 ms,
gate/up +1.7 ms; [nvfp4-small-ldm-20261102](nvfp4-small-ldm-20261102.md)). MMA instruction is identical
(`mma.sync...kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64...ue4m3`, scale thread/block ids 0), so every
difference below is technique, not numerics.

| Aspect | NInfer (file:line) | Ours | Consequence |
|---|---|---|---|
| Code row layout | `kCodeRowBytes = BlockK/2` = 128 B; chunk XOR `row & (kSegmentsPerRow-1)` = `row & 7` (`nvfp4_a4_swizzled_byte`, :31-38) | 64 B rows (K128), XOR `(row>>1)&3` (t128ldm/small ldm) or `row&3` (scalar); K256 = two 64 B sub-stages | NInfer is conflict-free by construction for 8-row `ldmatrix`; one stage holds contiguous K256 per row |
| Weight-scale staging | contiguous rows: one 16-byte `cp.async` per (row_tile, k64, row_mod32) task, copied verbatim from the persistent M128x4 layout (:141-161); 128 tasks per K256 stage for M32N128 | `copy_weight_scales`: two 4-byte copies per W row per K128, de-swizzled to row-major | 4x the cp.async count for weight scales |
| Activation-scale staging | `a_scale4[token][k64]` words; one 16-byte copy per token row per stage when K64PerStage <= 4 (:66-79) | one 8-byte copy per row per K128 | 2x the copies |
| Scale operand reads | every lane loads unconditionally: `a_scales = a_scale4[(warp_m*WT + mma_m*16 + sfa_row)*K64 + k64]`, `sfa_row = ((lane&1)<<3)|(lane>>2)` (:217-226); `b_scales = load_vec<unsigned>(...)`, `sfb_row = lane>>2` (:229-255) | load then select by `lane & 3` (zero for unused lanes) | extra SEL/branch per fragment; the MMA ignores the unused lanes anyway |
| Inner order | per K64: all A fragments (`ldmatrix_x4`) and A scales, all B fragments (`ldmatrix_x2`) and B scales, then the full mma_m x mma_n product (:205-268) | same column-outer order since t128ldm v2 | matched |
| Per K64 per warp, M32N128 | WarpsTokens 2 x WarpsRows 4: 1 x4 + 4 x2 ldmatrix, 1 + 4 scale words, 4 MMAs; indices compile-time except the lane terms | same counts | matched in count; address arithmetic differs |
| Pipeline | `kStages` slots, `cp_wait<kStages-1>` + `__syncthreads` per K tile, refill the consumed slot, empty commit at the tail (:183-283) | same scheme (K128 x 3, or K256 x 2 opt-in) | matched |

Ordered deltas to implement (each EXACT: placement and load form only):
1. Weight-scale staging as NInfer: 16-byte copies preserving the M128x4 quartile layout, readers index
   `((row_tile*K64 + k64)*32 + row_mod32)*16 + quartile*4`.
2. Unconditional scale loads (drop the `lane & 3` selects).
3. 128-byte code rows with `row & 7` XOR for K256 stages (replaces the two-sub-stage K256 and the `(row>>1)&3` swizzle).
4. ~~16-byte activation-scale copies per row per stage~~: not separable. A K128 stage holds exactly 8 bytes of
   activation scale per row (two K64 words) and we already copy them with one 8-byte `cp.async`; NInfer's 16-byte
   copy is per K256 stage (four K64 words), so it comes with delta 3.

Status (2026-11-02): delta 2 committed as dc05fc93fa (bit-identical; cross-bundle A/B against 2e31bfc05b neutral so
far: 32 rows 1.0001..1.0013, 106 rows 0.9992); delta 1 committed as 8879bf63d6, A/B against dc05fc93fa pending.

Delta 1 result (8879bf63d6 vs dc05fc93fa, cross-bundle, `inputs/qscale-ab.sh`, `qscale-ab-8879bf63d6`, 3 pairs, last
of 3 repetitions): prefill 0.9936 / 0.9907 / 0.9915 at 32 / 106 / 192 rows, IDs 9/9, every new run faster than its
pair. One control run at 106 rows read 36.49 ms on its last repetition (the others 22.53), so the first-request
explanation does not cover every outlier; median and the other pairs are unaffected. Delta 2 final: 1.0006 / 1.0004
/ 0.9994, IDs 9/9 (neutral). Sanitizers for 8879bf63d6: `inputs/qscale-san.sh`.
Delta 1 sanitizers (8879bf63d6 defaults, `inputs/qscale-san.sh`, `qscale-san-8879bf63d6`): memcheck 0, synccheck 0,
racecheck 0 hazards at 32 / 64 / 106 rows; 112 launches each of t32ldm (32 and 106 rows) and t64ldm (64 rows) under
`kns=` filters. Delta 1 is complete: bit-identical, ~0.8% faster, sanitizer-clean, and on by default (it changes the
default ldm linear-add staging).
