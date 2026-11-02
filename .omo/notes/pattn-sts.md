# pattn-sts: conflict-free Q-code shared store in the FP8 prompt producer

Status: patch built and CPU-gated on Carrack. Nothing was run on the GPU. No commits.
Base: 577b99011e. Patch: `.omo/notes/pattn-sts.patch` (vs 577b99011e). Bundle:
`RT/helper-pattn-sts-gates` (RT = `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025`).
Arithmetic class: **EXACT**. The bytes, addresses and shared layout are the same; only the store width changes.

## Finding

ncu (8K FP8, `ours-fp8-sass.csv` in `/data/parity4-evidence-20261025/prefill-attn-ncu-20261031b/`)
attributes all of the producer's excess shared wavefronts to two stores. Rows 359 and 426:
`STS [R15], R2` and `STS [R15+0x4], R0`, each with 196,608 executed, 393,216 wavefronts against
196,608 ideal, and "L1 Conflicts Shared N-Way" 2.

Source at 577b99011e. Both entries have their own copy of the same loop:

- v3 (`attention_prompt_fp8_mma_v3_k_rotated`, `attention_prompt_fp8_mma_v3.rs:44` calls
  `fp::stage_q`): `kernels/nvptx/attention_prompt_fp8_mma_ops.rs:142-147`, which does
  `for pair in 0..2 { ... store(shared + swizzle(r, lane * 8 + i), packed) }`, with `store` =
  `st.shared.b32` (`:19-24`).
- vio (`attention_prompt_fp8_mma_v3_k_rotated_vio`, the auto default): the private
  `stage_q` in `kernels/nvptx/attention_prompt_fp8_mma_vio.rs:59-64` at 577b99011e. It is the same
  loop calling `fp::store`. The vio commit changed only the Q load (`load8`) and the partials
  (`store2`).

Why it conflicts: `swizzle(r, b) = r*256 + (((b>>4) ^ (r&7))<<4) + (b&15)`. For `b = lane*8 + i`, a
warp writes one 256-byte Q row. Each lane's word is 8 bytes from its neighbour's, so 32 words land
on banks 0,2,...,30 twice, a 2-way conflict on each of the two stores. Bits 0-3 pass through the
swizzle, so `swizzle(r, lane*8+4) = swizzle(r, lane*8) + 4` and the lane's two words form one
8-byte-aligned pair. As an 8-byte store, the warp issues in two half-warp phases. Lanes 0-15 cover
16-byte chunks `{0..7} ^ (r&7)` = bytes 0-127 = 32 distinct banks. Lanes 16-31 cover chunks 8-15 =
bytes 128-255. Both phases are conflict-free, so the request needs 2 wavefronts, the same as the
ideal.

NInfer 2c94555b (`softmax_attention/kernels/causal/mxfp8_tiled_mma.cuh:105-111`,
`causal/tile_io.cuh:53-58`) stores the codes byte-wise with `causal_store_query_code`, as
`d = lane + 32r`. Its SASS (`/tmp/pattn-sass/nf_fp8.sass`) has 9 `STS.U8` in the prologue. Those
are conflict-free because lanes hit consecutive bytes, but there are 8 per row. Mirroring NInfer's
width would mean 8 byte stores instead of our 2 word stores. The layouts also differ: ours is 8
contiguous codes per lane. So I kept our layout and widened the store to 8 bytes, which gives
1 instruction per lane-row and no conflicts. A 16-byte store is not possible without changing which
lane owns which codes, and that would change the layout.

## Change (vio only; v3 untouched as the `off` control)

`attention_prompt_fp8_mma_vio.rs`: a new `store_shared2` (`st.shared.v2.b32`). In `stage_q`, the
two packed words (same `quantize` calls, same order) are now stored together at
`swizzle(r, lane*8)`. `KNOWLEDGE/asm-inventory.md` gets a row for the new PTX site.
v3, `fp::stage_q`, the selector, the ABI, the shared arena (99,072 B) and the launch bounds are
unchanged.

## SASS (ptxas 13.x sm_120a -O3, loader bounds `.maxntid 256 / .maxnreg 255`, cuobjdump)

Before (577b99011e vio, also v3 at /*1640*/ and /*1a70*/):
```
/*1560*/ F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R2, R3, R2, RZ
/*15c0*/ STS [R15], R2
/*19b0*/ F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R0, R0, R5, RZ
/*19f0*/ STS [R15+0x4], R0
```
After (patched vio):
```
/*1980*/ F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R2, R3, R2, RZ
/*19a0*/ IMAD.U32 R2, R2, 0x10000, RZ
/*19b0*/ LOP3.LUT R5, R2, R5, RZ, 0xfc, !PT
/*19c0*/ STS.64 [R15], R4
```
Shared opcode histogram, vio: before `STS 3, STS.128 17, STS.U16 4, LDS 35, LDS.64 1, LDSM 104`.
After: `STS 1, STS.64 1`, everything else identical (delta exactly `STS -2, STS.64 +1`). v3 SASS
is byte-identical before and after. Global memops are unchanged: vio has 1 LDG.E.128 and
66 STG.E.64. Resources for both entries: 255 registers, 0 stack, 0 spill stores/loads.

Expected ncu effect (prediction, not measured): the vio row for this store goes to 196,608
wavefronts, the same as ideal. That removes 393,216 excess wavefronts per launch, all of the
producer's measured excess.

## Gates (Carrack, `/tmp/mesh-specialize-build.lock`, target `RT/tmp/target-pattn-sts`)

Script: `.omo/notes/pattn-sts-gates.sh` (= `RT/helper-pattn-sts/gates.sh`). Logs:
`.omo/notes/pattn-sts-gate-logs/` (gates.out, gates/*.log, before/after SASS, sass-gate.txt).

| Gate | Result |
| --- | --- |
| nvptx build base / patched | rc 0 / rc 0 |
| ptxas base / patched, both entries | rc 0; 255 regs, 0 stack, 0 spill |
| SASS gate (cuobjdump; vio delta `STS -2, STS.64 +1`; v3 delta empty) | PASS |
| `cargo fmt --all --check` | rc 0 |
| `just with-lld cargo test -p mesh-specialize --lib` | rc 0, 1872 passed, 0 failed, 1 ignored |
| `cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | rc 0 |
| release xtask + bundle publish | rc 0; `GATES_END fail=0`; maxnreg caps 3; `sha256sum -c` OK; SOURCE_REVISION `577b99011e+pattn-sts.patch sha256=a995b18b...6d60` (matches local patch) |

## Parent-run scripts (not executed by the helper)

- `.omo/notes/pattn-sts-run.sh`: bundle-vs-bundle A/B. `helper-pattn-auto-gates` (base) vs
  `helper-pattn-sts-gates` (new), selector unset in both arms. Each run must report
  `kernel=..._vio`, `vector_io_selected=auto` and `vector_io_applied=true`. 7 FP8 pg19-8k pairs plus
  2 FP8 wiki-32k pairs, alternating order. Every pair needs identical IDs, rounds and accepted
  counts, plus per-arm determinism. There are no BF16 arms. It refuses to run if the two bundles
  carry identical PTX.
- `.omo/notes/pattn-sts-san.sh`: memcheck/racecheck/synccheck on the new bundle. Rows:
  `prefill-attn-vector-io-check`, which is byte-exact vio vs v3, and the FP8 4097-token
  boundary model case. Both use `--kernel-name`, and racecheck adds `--launch-count 120`. BF16 rows
  are omitted because the BF16 path never launches the changed entry.
Both are copied to `RT/inputs/` to match the `$RT/inputs/...` paths in their headers.

kb: `KNOWLEDGE/asm-inventory.md` row `attention_prompt_fp8_mma_vio::store_shared2`.
