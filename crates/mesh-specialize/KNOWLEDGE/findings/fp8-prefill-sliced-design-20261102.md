# FP8 sliced-K T16/T32 prefill instances: design (2026-11-02)

Design by read-only worker st_01a196ad (claude-fable-5-1) for delta 4 of
[fp8-technique-diff-20261102](fp8-technique-diff-20261102.md) and the gap in
[prefill-small-rows-fp8-20261102](prefill-small-rows-fp8-20261102.md). NInfer shape `.cu` and `fp8_instances.cuh` line
numbers are exact; `~`-prefixed `.cuh` kernel lines came from raw pinned text and must be re-anchored on Carrack
before code cites them. CHANGED candidate (BF16 activations and MMA summation order): NLL gate with
`MESH_SPECIALIZE_SCORE_FORWARD_ROWS` at 9/16/24. Not implemented yet.

## 1. NInfer instance table (pin 2c94555b)

`Fp8SlicedInstance<T,W,S> = Fp8A16SlicedKMmaSchedule<W, T, (S*(16*W*64 + W*T*128) > 48K ? 1 : 2), ca, cg, PaddedZero, S>` - `src/ops/linear/kernels/fp8/fp8_instances.cuh:30-33`. Schedule: `kBlockRows=16`, `kTileKPerWarp=64`, `kBlockK=W*64`, `kStagingBytes = S*(16*BlockK + W*T*128)`, `kPartialBytes = W*(T/8)*512`, `kSharedBytes = max` (`fp8_schedule.cuh` ~`struct Fp8A16SlicedKMmaSchedule`, last template in the file). Dispatch: `fp8_dispatch.cpp:38-40` runs `shape.a16` unless `allows_a8(policy) && uses_a8(T,T)`.

| Shape (N,K) | Our split matrices | tokens | `<T,W,S>` | threads | shared B | file:line | A8 from (`uses_a8`) |
|---|---|---|---|---|---|---|---|
| 14336,5120 | 12288 / 1024 (attn q+gate, k, v) | 2..16 | `<16,4,1>` | 128 | 12288 | `shapes/n14336_k5120.cu:16-18` | 17 (`:51`) |
| | | 17..24 | `<32,4,2>` | 128 | 40960 | `:19-21` | |
| | | 25..32 | `<32,4,1>` | 128 | 20480 | `:22-24` | |
| 16384,5120 | 10240 / 6144 (GDN qkv, z) | 2..16 | `Sliced16 = <4,16,7,ca,cg,PaddedZero,1>` (= our `fp8_a16_gdn_t16_w4s7`) | 128 | 86016 | `shapes/n16384_k5120.cu:10-11, 20` | 17 (`:53`); GDN path `input_conv/plan.cpp:8` `columns >= 17` |
| | | 17..24 | `<32,8,2>` | 256 | 81920 (dynamic) | `:21-23` | |
| | | 25..32 | `<32,4,1>` | 128 | 20480 | `:24-26` | |
| 34816,5120 | 17408 (gate, up) | <=4 SIMT; 5..8 | `<8,4,1>` | 128 | 8192 | `shapes/n34816_k5120.cu:16-19` | **5** (`:52`) |
| | | 9..16 | `<16,2,2>` | 64 | 12288 | `:20-22` | |
| | | 17..24 | `<32,4,2>` | 128 | 40960 | `:23-25` | |
| | | 25..32 | `<32,4,1>` | 128 | 20480 | `:26-28` | |
| 5120,6144 | GDN out, attn out | 2..16 | `<16,8,2>` | 256 | 49152 | `shapes/n5120_k6144.cu:16-18` | 17 (`:46`) |
| | | 17..32 | `<16,4,2>` (two token slices at T>16: `for_each_token_slice`, `fp8_template_launch.cuh` ~`launch_fp8_a16_sliced_k_mma`) | 128 | 24576 | `:19-21` | |
| | | 33..64 | `<32,4,1>` | 128 | 20480 | `:22-24` | |
| 5120,17408 | MLP down | 2..8 | `<8,8,2>` (= our `fp8_a16_small_t_w8s2`) | 256 | 32768 | `shapes/n5120_k17408.cu:17-19` | 17 (`:51`) |
| | | 9..16 | `<16,8,2>` | 256 | 49152 | `:20-22` | |
| | | 17..32 | `<32,8,1>` | 256 | 40960 | `:23-25` | |
| | | 33..64 | `<64,2,2>` | 64 | 2*(2048+16384)=36864 | `:26-28` | |
| 248320,5120 | head | <42 `launch_ksplit` tiles 8/16/24/32/40/48 | `<W=16|8|4, T, S=1|2>` | | | `shapes/n248320_k5120.cu:9-30` | never (`:96`) |

Same-K instances the GDN input matrix uses for 17..32: `launch_small_mma<24>` = `<8 warps, 24, 2>` and `<32>` = `<4 warps, 32, 2>` (`input_conv/fp8/projection_a16.cu:16-25, 66-68`) - i.e. a T=24 instance exists in NInfer there.

Our A8 thresholds differ from NInfer's 17: 12 / 11 / 9 / 25 / 25 (`src/kernels/cuda/stream_forward/fp8_prefill_schedule.rs:31, 41-44`; rationale `KNOWLEDGE/findings/fp8-a8-prefill-port.md:37-44`). So the rows this task must cover under *our* thresholds are: 12288/1024: 6..11; 10240/6144: 6..10; 17408: 6..8; 5120xK6144: 6..24; 5120xK17408: 6..24.

## 2. What is fixed to T=8 in our port, and how each generalizes

NInfer's kernel derives everything from `kBlockTokens` and `kTokenMmas = kBlockTokens/8` (`fp8_a16_sliced_k_mma.cuh` ~41-42).

| Item | Ours (T=8) | NInfer form | T=16 / T=32 |
|---|---|---|---|
| Activation slot bytes | `ACTIVATION_WARP_BYTES = 8 * TILE_K * 2` `kernels/nvptx/a16_verify/common.rs:12`; used by `activation_slot` `fp8.rs:26-28` | `activations[S][W][kBlockTokens*kTileK]` BF16 (~50) | `T*64*2`: 2048 / 4096 per warp slot. Make it `const fn activation_warp_bytes(T)`; keep the T=8 const for `nvfp4.rs`/`fp8_swiglu.rs`/`fp8_w4v16.rs` callers |
| Activation staging | `stage_activation` `common.rs:47-64`: `for pass in 0..2` (8 tokens x 8 K8 chunks / 32 lanes), `token = item / 8` | `kItems = kStageTokens*(kTileK/8)`, `for (item = lane; item < kItems; item += 32)` (~76-77) | passes = `T/4`: 4 / 8. `fp8_t16.rs:52-62` already does `0..4` for T=16. Zero-fill of `token >= live` unchanged (~87-92) |
| Live range | `Warp.live` doc "1..=8" `common.rs:19`; entry contract `1 <= tokens <= 8` `fp8.rs:202` | `live_columns = min(ActiveTokens, tokens - token_begin)` (~69-70) | doc/contract to `1..=T` |
| kTokenMmas / accumulators | one `[f32; 4]`, one `ptx::mma` per k_step: `consume` `fp8.rs:72-95` (`:92`), `acc = [0.0; 4]` `:100` | `float accumulators[kTokenMmas][4]` (~117), inner `for token_mma` ldmatrix+mma (~152-163) | `[[f32;4]; F]`, F = 2 / 4 (use a const `F` = fragments, not `T/8`, since stable Rust can't do generic const expressions). `fp8_t16.rs:67-94` is the F=2 form |
| B operand | `b_operand(w, slot, k_step)`: `b_row = lane & 7` `common.rs:70-75` | `row = token_mma*8 + b_row` (~155) | add `token_mma` parameter: `row = token_mma*8 + (lane&7)`; `shared_col(row, ..)` uses `row & 7` so the swizzle is unchanged (`fp8_t16.rs:89-91`) |
| Reduce | `reduce<W>` `common.rs:82-108`: slot `(warp*32+lane)*16`; `store_odd_partial_barrier` single fragment (`fp8_a16_head_mma/ptx.rs:146-158`) | slot `((warp*kTokenMmas + token_mma)*32 + lane)*4` floats (~181, ~192, ~200, ~229) | `reduce_fragments<W, F>`: slot `((warp*F + f)*32 + lane)*16`, loop `f` inside each phase; `fp8_t16.rs:124-152` is the F=2 version. Partial plane = `W*F*512` B, always <= staging for every instance in the table |
| Token columns | `token_pair` `common.rs:111-114`: `2*lid` | `local_token = token_mma*8 + 2*lid` (~236) | `token_pair(w, f)` |
| Epilogue | `run_block` `fp8.rs:159-190`: scale shuffle (`:164-172`, matches NInfer ~211-221), one pair of stores (`:180-189`) | `for token_mma` { sum partials, store 2 tokens } (~224-262) | loop over F fragments as `fp8_t16.rs:155-181`; scale shuffle hoisted once |
| Shared tiles | static `a16_verify_fp8_w16s1_tile[32768]`, `w8s2[32768]` `extra_ptx.rs:24-33` | `kSharedBytes`, `prepare_shared` sets the >48K attribute | one static tile per instance (sizes in table above); `<32,8,2>` (81920) needs the dynamic `.extern .shared` form of `fp8_t16.rs:17-28` plus `set_max_dynamic_shared` (`verify_schedule/gdn_projection.rs:32-33`) and `launch_shared` (`ops.rs:160-166`). `<16,8,2>` is exactly 49152 - still static-legal |
| Pipeline | `mainloop` `fp8.rs:98-121`: runtime-K `while`, `wait_one` only for S=2 (`extra_ptx.rs:57-62`) | `cp_wait<S-1>` (~130-131) | S<=2 for every generic instance; S=7 only for Sliced16 (already `cp.async.wait_group 6`, `fp8_t16.rs:104`) |
| K constraint | `k % (W*64) == 0` (`fp8.rs:202`) | `p.k % kBlockK` (`fp8_template_launch.cuh` ~`launch_fp8_a16_sliced_k_mma`) | W=2:128, W=4:256, W=8:512, W=16:1024; 5120/6144/17408 all divide for W<=8; W=16 only K=5120 |

Note for reviewers: our A-operand widen is 4 cvts through FP16 (`fp8_a16_head_mma/ptx.rs:98-112`) vs NInfer's single `cvt.rn.bf16x2.e4m3x2` - delta 6 of the technique diff, orthogonal to this task.

## 3. Host routing

Decision chain for an FP8 projection: `Enqueue::fp8_projection_with_input` `src/kernels/cuda/stream_forward/ops.rs:457-475`:
1. `canonical_projection` (`canonical_target.rs:191`)
2. `verify_fp8` (`verify_schedule.rs:437-470`) - admits only `MIN_ROWS..=MAX_ROWS` = 2..=5 via `rows_admitted` (`verify_schedule.rs:40-41, 219-221`); `admit_fp8` picks `Fp8W16S1` for width 5120, `Fp8W8S2` for 6144/17408 (`:228-250`); `verify_gdn_projection` only at `rows == 5` (`src/kernels/verify_gdn_projection.rs:36-42`)
3. `fp8_a16_projection` (`fp8_a16.rs:120`) - decode A16 select
4. quantize (`ops.rs:476-487`) then `fp8_a8_prefill` (`functions.rs:470-480` -> `fp8_prefill_schedule::admits` `:29-46`, rows `9..=2048` and the per-shape thresholds `:41-44`)
5. else `fp8_schedule(rows, channels)` `ops.rs:83-93`: `rows >= 4 && channels < 16384` -> `Exact4` -> `fp8_linear_exact4` (`:497`). This is the 55 ms path.

Insert the new admission at `ops.rs:471`, after `verify_fp8` and before `fp8_a16_projection`, as `if self.fp8_prefill_sliced(w, input, s, rows)? { return Ok(()); }`. It must run before the quantize launch (it reads BF16 `input` directly, like `verify_fp8`). Per-shape selection (rows 6..threshold-1, NInfer's instance for that token count):

| `(width K, channels N)` | rows | entry | NInfer source |
|---|---|---|---|
| (5120, 12288 \| 1024) | 6..=11 | new `fp8_a16_small_t16_w4s1` `<16,4,1>` | `n14336_k5120.cu:16-18` |
| (5120, 10240 \| 6144) | 6..=10 | existing `fp8_a16_gdn_t16_w4s7` (`fp8_t16.rs:197`, 128 threads, 86016 dynamic) | `n16384_k5120.cu:20`; `projection_a16.cu:52-60` |
| (5120, 17408) | 6..=8 | new `fp8_a16_small_t_w4s1` `<8,4,1>` (T=8: existing code, just `run::<4,1>`) | `n34816_k5120.cu:17-19`; NInfer itself goes A8 at 5, so lowering our A8 floor (`fp8_prefill_schedule.rs:31`, kernel lower bound per `fp8-a8-prefill-port.md:43`) is the closer match |
| (6144, 5120) | 6..=16 / 17..=24 | new `fp8_a16_small_t16_w8s2` `<16,8,2>` / new `fp8_a16_small_t16_w4s2` `<16,4,2>` (two 16-token slices, grid.y=2 or a `token_offset` arg) | `n5120_k6144.cu:16-21` |
| (17408, 5120) | 6..=8 / 9..=16 / 17..=24 | existing `fp8_a16_small_t_w8s2` / new `t16_w8s2` / new `fp8_a16_small_t32_w8s1` `<32,8,1>` | `n5120_k17408.cu:17-25` |

If the A8 thresholds are later raised to NInfer's 17 for the K=5120 shapes, the remaining instances become live: `<16,2,2>` (17408, 9..16), `<32,4,2>` (12288/1024 and 17408, 17..24), `<32,8,2>` (10240/6144, 17..24, dynamic shared), `<32,4,1>` (25..32). Build them in the same generic module but do not route them in this change.

Rows-only gating (as `verify_fp8` does) is sufficient; verify forwards never exceed 5 rows (`verify_schedule.rs:40-41`), so 6..24 is prefill by construction. Keep it env-gated (`MESH_SPECIALIZE_FP8_PREFILL_SLICED=on|off`, default off until the gate passes), with a report block like `fp8_prefill_report` (`functions.rs:483-495`) exposing per-kernel selection counters - the gate requires the counters to be non-zero (`quality-gates.md:44-47`).

## 4. EXACT vs CHANGED, and the harness

**CHANGED.** `fp8_linear_exact4` is the integer-expanded control path, bit-reproduced by the CPU oracle (`KNOWLEDGE/findings/quality-gates.md:12-14`), fed by FP8-quantized activations (`ops.rs:476-487`). Sliced-K reads BF16 activations directly (no quantize), accumulates m16n8k16 BF16 MMA into FP32, then does a pairwise split-K reduce (`verify_schedule.rs:10-13` says so for the 2..5 path; `prefill-small-rows-fp8-20261102.md:38-41` already classifies this as CHANGED). Two sources of difference: activation precision and summation order. So the bit-identity gate does not apply; the gate is `quality-gates.md:50-60`: NLL <= +0.5% vs control overall, <= +1.0% per domain, <= +0.1% vs NInfer same KV dtype, identical full-logit hashes on repeat, no degeneration.

Harness: there is no `fp8-quality.sh` anywhere in the repo (find returned nothing). The existing pieces are:
- Scorer: `xtask specialize qwen-model-score` (`tools/xtask/src/specialize.rs:90`, usage `tools/xtask/src/specialize/model_score.rs:15`).
- Comparator: `crates/mesh-specialize/validation/scripts/compare_scores.py` (`--control/--candidate/--repeat/--ninfer`).
- Template run script: `KNOWLEDGE/evidence/parity4-20261025/run-verify-fusion-quality.sh` (three arms off/on/repeat, `MESH_SPECIALIZE_SCORE_LOGITS_HASH=on`, compare against `KNOWLEDGE/evidence/stage3-20261024/ninfer-ppl/ppl-fp8-c512-s256/report.json`, `jq` asserts `nll_relative_increase <= 0.001`). The NInfer reference generator is `run-reference-quality.sh` (same dir) and the BF16-KV reference is `ppl-bf16-c512-s256`.
- Critical knob: scoring forwards default to 512-row chunks (`src/kernels/cuda/resident_model_score.rs:34`), which never reaches 6..24-row projections. Set `MESH_SPECIALIZE_SCORE_FORWARD_ROWS` (`:32, 97-111`) to 9, 16 and 24 for candidate and control arms so the window is forwarded in chunks of those sizes; the control arm then exercises `fp8_linear_exact4` at the same chunking. Use `MESH_SPECIALIZE_SCORE_MODE=prefill` (`:652`).
- Performance evidence: the 9-token nsys recipe referenced at `prefill-small-rows-fp8-20261102.md:5-6` (`inputs/prefill9-nsys.sh`, evidence `/data/parity4-evidence-20261025/prefill9-nsys-*` on Carrack).

## 5. Ordered edit list with anchors and register expectations

Measured today: `fp8_a16_small_t_w16s1` 40 regs, `w8s2` 48 regs, 0 spill (`KNOWLEDGE/evidence/batched-flags-20261021/ptxas.txt:816-829`); T=16 `fp8_a16_gdn_t16_w4s7` 64 regs (`asm-inventory.md:1576`). Expect: T=8 W4 ~40; T=16 instances 56-72 (8 acc + 4 B regs + addresses); T=32 instances 88-110 (16 acc, 4 ldmatrix pairs). NInfer's `kMinBlocksPerSm` is 2 for every instance here except `<32,8,2>` (1), so at 256 threads the cap is 128 regs - no pressure; a `.maxntid` directive via the `ptx_launch_bounds` transform (`src/kernels/ptx_launch_bounds/fp8_mainloop.rs:42`) is optional.

1. `kernels/nvptx/a16_verify/common.rs:12` - `const fn activation_warp_bytes(tokens) = tokens*TILE_K*2`; keep `ACTIVATION_WARP_BYTES` for the NVFP4/SwiGLU callers. `:19` doc.
2. `common.rs:47-64` - `stage_activation<const T: u32>`: `for pass in 0..T/4`.
3. `common.rs:70-75` - `b_operand(w, slot, k_step, token_mma)`.
4. `common.rs:82-108` - add `reduce_fragments<const W, const F>` modeled on `fp8_t16.rs:124-152`; keep `reduce<W>` as the F=1 wrapper (used by `fp8_w4v16.rs`, `nvfp4.rs`).
5. `common.rs:111-114` - `token_pair(w, token_mma)`.
6. `fp8.rs:11-17, 26-28, 59-67, 72-95, 98-121, 147-190` - add const `F` (fragments) to `Tile` helpers, `consume` returns `[[f32;4];F]`, epilogue loops F as `fp8_t16.rs:155-181`. `fp8.rs` is ~320 lines; put the new entries in a new `a16_verify/fp8_t16_t32.rs` (register in `a16_verify.rs:21-30`) to stay under the 1,000-line rule.
7. `extra_ptx.rs:24-33` - static tiles: `fp8_w4s1_t8[8192]`, `fp8_w4s1_t16[12288]`, `fp8_w8s2_t16[49152]`, `fp8_w4s2_t16[24576]`, `fp8_w8s1_t32[40960]`; (optional, unrouted) `fp8_w2s2_t16[12288]`, `fp8_w4s2_t32[40960]`, `fp8_w4s1_t32[20480]`, and a dynamic `.extern .shared` for `<32,8,2>` 81920.
8. New entries (names, block, grid `[n/16]`, args unchanged `(input, weight, scale, out, unrounded, n, k, tokens)`): `fp8_a16_small_t_w4s1` (128), `fp8_a16_small_t16_w4s1` (128), `fp8_a16_small_t16_w8s2` (256), `fp8_a16_small_t16_w4s2` (128, plus a `token_offset`/grid.y for the 17..24 second slice or a T=24-capable F=3 variant as NInfer's GDN `launch_small_mma<24>` `projection_a16.cu:16-25`), `fp8_a16_small_t32_w8s1` (256). Each wrapped in `grid_dependency::wait/launch_dependents` like `fp8.rs:222, 232`.
9. `src/kernels/pdl.rs:136-138` - add the names to the PDL entry list that covers prefill forwards (the verify list is `VERIFY_ENTRIES`; confirm which list the prefill scope uses at `pdl.rs:120-135`).
10. `src/kernels/cuda/verify_small_t_trial.rs:88-100` - add `Entry` rows with per-entry token lists up to 16/32 (replace the shared `SLICED_TOKENS` `:75`), reusing `relative_bound(k, warps)` (`src/kernels/verify_gdn_projection.rs:13-18`) for the FP64 oracle tolerance.
11. New `src/kernels/cuda/stream_forward/fp8_prefill_sliced.rs`: env parse (pattern `fp8_prefill_schedule.rs:109-121`), `Kernel` enum with `name/threads/rows_per_cta/shared`, `admit(rows, [width, channels], &Pointers)` implementing the section-3 table, `Pointers::aligned(2)` reuse (`verify_schedule.rs:191-208`), handle resolution in `Functions::new` (`functions.rs:579` area) incl. `set_max_dynamic_shared(86016)` for the T16 W4S7 handle, `Enqueue::fp8_prefill_sliced` launching via `launch`/`launch_shared` (`ops.rs:149-166`), report JSON.
12. `ops.rs:471` - insert the call. Leave `fp8_schedule` (`:83-93`) untouched.
13. `verify_gdn_projection.rs:36-42` - either leave (rows==5 verify override) or let the new module own the 6..10 GDN rows; do not widen the verify override.
14. KNOWLEDGE: `asm-inventory.md:1281-1286` rows for each entry; new finding under `KNOWLEDGE/findings/` with ptxas counts, oracle trial, score runs at forward rows 9/16/24, nsys 9-token comparison; update `prefill-small-rows-fp8-20261102.md` status and `fp8-technique-diff-20261102.md` delta 4.

## Implementation (2026-11-02)

Device `kernels/nvptx/a16_verify/fp8_sliced.rs`: one generic `run::<W, S, F>` (warps, stages 1|2, token fragments) and
five entries `fp8_a16_sliced_t8_w4s1`, `_t16_w4s1`, `_t16_w8s2`, `_t16_w4s2`, `_t32_w8s1`; one dynamic shared window
sized to NInfer `kStagingBytes`. ptxas 13.4: 48 / 64 / 56 / 56 / 84 registers, 0 spill; NVPTX warnings unchanged.
Host `stream_forward/fp8_prefill_sliced.rs`: opt-in `MESH_SPECIALIZE_FP8_PREFILL_SLICED=on`; `select` routes
12288|1024 x 5120 at 6..11 rows, 17408 x 5120 at 6..8, 5120 x 6144 at 6..16, 5120 x 17408 at 9..16 / 17..24;
called in `fp8_projection_with_input` after `verify_fp8` (reads BF16 input; no quantization); per-kernel selection
counters in the execution report. Deviation: the 17..24-row 5120 x 6144 case (NInfer `<16,4,2>` over two 16-token
slices) is not routed; `_t16_w4s2` is built but unused until a token-offset argument exists. Gates: fmt, clippy
-D warnings, 1890 tests. Pending: operator oracle check, NLL gate at forward rows 9/16/24, 9-token timing.

## Operator oracle (51e2c7e123, `inputs/sliced-oracle.sh`, `sliced-oracle-51e2c7e123/check.json`)

`xtask specialize verify-small-t-check`: all 17 FP8 sliced-K cases pass (FP64 bound, poisoned outputs, guard words,
BF16 == RNE(raw), two bitwise-identical launches): `t8_w4s1` at 1/6/8 tokens, `t16_w4s1` at 6/9/11/16, `t16_w8s2` at
6/13/16 (K 6144) and 9/16 (K 17408), `t16_w4s2` at 1/16, `t32_w8s1` at 17/24/32. The existing FP8 verify and SIMT
cases also pass.

Pre-existing, unrelated failure found by the same run: the eight NVFP4 verify cases (`nvfp4_a16_small_t_w4s2`,
`nvfp4_swiglu_small_t_w8s2`, 2..5 tokens) fail the bound by ~115x. Cause: since b4736da12a (2026-10-10) those kernels
read weight scales in NInfer's M128x4 swizzled layout, but the oracle fixture (`verify_small_t_trial/fixture.rs`
`nvfp4_matrix`) still uploads row-major scales, at n = 48 (not a whole 128-row scale tile). The reference consumes the
row-major scales; the kernel reads them swizzled. Fix: swizzle the uploaded scales (`swizzled_scale_offset`) and use a
multiple of 128 rows.

Oracle rerun after the fixture fix (9f3741a9e0, `inputs/sliced-oracle2.sh`, `sliced-oracle-9f3741a9e0`): rc 0, 49/49
cases pass, including the eight NVFP4 verify cases. NLL gate: `inputs/sliced-nll.sh` (forward rows 9/16/24).

## NLL gate 1 (9f3741a9e0): FAIL, cause found

`inputs/sliced-nll.sh` (decode score mode; prefill mode is not admitted under stream execution, the first launch
failed on that), forward rows 9: control NLL 1.6142, sliced 2.4517 (+51.9 %, max KL 12.5;
`sliced-nll2-9f3741a9e0/r9-comparison-early.json`). Gate stopped. Cause: `MESH_SPECIALIZE_PREFILL_FUSED_QUANT`
(default on, 9..=2048 rows) publishes FP8 codes for attention Q/K/V and the fused SwiGLU without writing their BF16
rows ("attention (all-FP8 Q/K/V) and admitted fused SwiGLU omit BF16", prefill_fused_quant.rs:90). Sliced-K reads
BF16, so it consumed stale activations; the operator oracle could not see this (it supplies BF16 directly). Fix:
route sliced-K only when no codes were handed in (`quantized.is_none()`). Consequence: the gated projections reachable
are those quantized locally (GDN QKV/Z keep BF16 and the down projection); NInfer's sliced kernels read BF16 because
NInfer does not pre-quantize there. A full match needs fused quant to keep BF16 rows on the sliced shapes.

## NLL gate 2 (guarded, d88ee568db, `inputs/sliced-nll3.sh`): 9-row early comparison PASS

`sliced-nll3-d88ee568db/r9-comparison-early.json` (control vs sliced; repeat arm pending, so determinism not yet
judged): NLL +0.0099 % overall (gate 0.5 %; project gate 0.1 %), per suite +0.012..+0.020 % and -0.033 % on
ninfer_code, no target losing more than 2 nats, and NLL vs NInfer -0.40 % (better). Max coarse KL 9.57 is reported
only (compare_scores.py: "Top-1 agreement and KL are reported, never gated"); the failed run had 12.47 with +51.9 %
NLL, so the KL figure is a single-position outlier, not a systematic shift. Remaining: repeat arm (determinism) and
the 16 / 24-row chunk sizes.

Two-slice routing (765998ddf4): (6144, 5120) at 17..24 rows now runs `<16,4,2>` as 16-token slices with row-offset
planes, NInfer's n5120_k6144.cu:16-21 schedule. Timing (`inputs/sliced-time-ab.sh`) and sanitizers
(`inputs/sliced-san.sh`) retargeted to this bundle before either started (their d88ee568db directories held only
prompt files and were removed). The NLL gate in flight (d88ee568db) does not exercise the new route; it needs a 24-row
NLL check on 765998ddf4 before promotion.

NLL gate 2 complete (`sliced-nll3-d88ee568db/r{9,16,24}-comparison.json`, decode score mode, FP8 KV, context 512 /
stride 256, 49 148 scored tokens): PASS at every chunk size.

| Forward rows | NLL vs control | NLL vs NInfer | Repeat bit-identical |
|---|---|---|---|
| 9 | +0.0099 % | -0.40 % | yes |
| 16 | -0.049 % | -0.42 % | yes |
| 24 | -0.028 % | -0.41 % | yes |

Quality and determinism are qualified for the d88ee568db routes. Still owed before promotion: the 24-row NLL on the
two-slice route (765998ddf4, `inputs/sliced-nll4.sh`), timing (`inputs/sliced-time-ab.sh`) and sanitizers
(`inputs/sliced-san.sh`).

## Timing (765998ddf4, `inputs/sliced-time-ab.sh`, `sliced-time-765998ddf4`, BF16 KV, same bundle on/off, 3 pairs)

| Prompt | off (settled) | on (settled) | on/off | Outputs identical |
|---|---|---|---|---|
| 9 tokens | 69.5-69.9 ms | 51.1-51.9 ms | 0.738 | diverge at output 3 of 32 |
| 16 tokens | 25.97 ms | 18.02 ms | 0.694 | 32/32 |
| 24 tokens | 26.21 ms | 19.27 ms | 0.735 | diverge at output 24 of 32 |

Every pair faster. The divergences are expected for CHANGED arithmetic (BF16 activations instead of FP8 codes); the NLL
gate is the quality criterion and passed at 9/16/24-row forwards. Sliced-K brings 16- and 24-token prefill to the
~18-19 ms floor seen at 32-106 tokens.

Anomaly: a 9-token prompt costs 69.5 ms without sliced-K and still 51.1 ms with it, 2.7x the 16-token time. Something
else on the 9-row path is pathological (9 is also the A8 prefill admission threshold and the
`MESH_SPECIALIZE_FUSED_NORM_FP8` PREFILL_MIN_ROWS). Next: nsys the 9-token prefill (`prefill9-nsys.sh` plan) to name
the slow launches. Remaining before promotion: two-slice 24-row NLL (`inputs/sliced-nll4.sh`), sanitizers
(`inputs/sliced-san.sh`).

9-row admission map (host routing, for reading `inputs/prefill9-nsys.sh`): at exactly 9 rows every prefill-specialised
path switches on together: FP8 A8 prefill (`fp8_prefill_schedule.rs:31`, `fp8_prefill_pair.rs:19`,
`fp8_prefill_triple.rs:50`), prompt attention (`prompt_attention_schedule.rs:9`, `kv_fp8_prompt_direct.rs:54`), GDN gating
MMA and causal conv (`gdn_gating_ninfer.rs:31`, `conv_prefill.rs:15`), fused quant and fused norm/FP8
(`prefill_fused_quant.rs:23`, `fused_norm_fp8.rs:21`), gated norm (`gated_norm_prefill.rs:26`), NVFP4 SwiGLU and
linear-add prefill (`nvfp4_swiglu_prefill.rs:27`, `nvfp4_linear_add_prefill.rs:21`). Below 9 the verify/decode
kernels run. A 9-token prompt is the smallest size each prefill kernel admits, so a kernel with a large fixed cost or
a tile sized for many rows is the likely culprit.

## Sanitizers: synccheck failure and fix

`inputs/sliced-san.sh` on 765998ddf4 (`sliced-san-765998ddf4`, FP8 KV, sliced on): memcheck and racecheck clean at 9
and 16 tokens; **synccheck rc 3** (11 708 errors at 9 tokens, 26 748 at 16), first at `fp8_a16_sliced_t16_w8s2+0x1960`,
"Barrier error detected. Divergent thread(s) in block", thread (96,0,0). SASS: `reduce`'s single `bar.sync` after the
odd/even-warp branch was tail-duplicated by LLVM, so odd warps waited at 0x1960 and even warps at 0x1980; `bar.sync`
(= `barrier.sync.aligned`) requires one PC per barrier. The run was stopped after 16 tokens (superseded); coverage at
9 tokens showed `fp8_a16_sliced_t16_w8s2=144`. The oracle and NLL gates passed because the GPU tolerated it, but it is
undefined behaviour and blocked promotion.

Fix 8a5fe4dc3f: `reduce`'s four barriers use non-aligned `barrier.sync 0` (`barrier_any_pc`); main-loop barriers stay
aligned. Registers unchanged (48 / 64 / 56 / 56 / 84), 0 spill. Rerun: `inputs/sliced-san2.sh` (`sliced-san2-8a5fe4dc3f`).

Cross-kernel audit for the same bug (static SASS, 8a5fe4dc3f build): flag an aligned `BAR.SYNC` that sits inside a
predicated forward branch's range. Validated on the known-bad parent (765998ddf4 `fp8_a16_sliced_t16_w8s2`: flags
0x1770 and 0x1960, the synccheck site). Every other a16 verify entry is clean: `fp8_a16_small_t_w16s1`,
`fp8_a16_small_t_w8s2`, `nvfp4_a16_small_t_w4s2`, `nvfp4_swiglu_small_t_w8s2` (5 barriers each) and the eight
`fp8_a16_simt_*` entries (0 or 2). Their shared `common::reduce` uses `store_odd_partial_barrier`, which keeps one
barrier PC; only the sliced kernel's hand-written `reduce` let LLVM duplicate it.

Two-slice route NLL (765998ddf4, `inputs/sliced-nll4.sh`, `sliced-nll4-765998ddf4/r24-comparison.json`, 24-row
forwards): PASS, NLL -0.012 % vs control, -0.40 % vs NInfer, no target losing >2 nats, repeat scores bit-identical. The
barrier fix (8a5fe4dc3f) changes only synchronisation, so this and the d88ee568db NLL results carry over. Last gate:
sanitizers on 8a5fe4dc3f (`inputs/sliced-san2.sh`).

Sanitizers on the fix (8a5fe4dc3f, `inputs/sliced-san2.sh`, `sliced-san2-8a5fe4dc3f`, FP8 KV, sliced on): memcheck,
synccheck and racecheck 0 errors / 0 hazards at 9, 16 and 24 tokens. Coverage: 9 and 16 tokens
`fp8_a16_sliced_t16_w8s2`=144; 24 tokens `fp8_a16_sliced_t16_w4s2`=256 (the two-slice 6144 route) and
`fp8_a16_sliced_t32_w8s1`=16. All promotion gates passed: oracle, NLL at 9/16/24 rows plus the two-slice route,
determinism, timing, sanitizers.

## 9-token prefill diagnosis (`inputs/prefill9-nsys.sh`, `prefill9-nsys-765998ddf4`)

Forward span 69.67 ms (sliced off) / 51.30 ms (on), GPU busy 69.38 / 51.03 ms: no host gaps. `fp8_linear_exact4` (4 x 4
tiles, 128 threads, the pre-A8 fallback) dominates. With sliced on it still costs 37.5 ms of 51:

| exact4 grid | channels (grid x 4) | projection | n | median | total |
|---|---|---|---|---|---|
| 2560 | 10240 | GDN qkv | 48 | 358.5 us | 17.31 ms |
| 1536 | 6144 | GDN z | 48 | 226.0 us | 10.93 ms |
| 3072 | 12288 | attention q | 16 | 425.5 us | 6.81 ms |
| 256 | 1024 | attention k/v | 32 | 77.2 us | 2.47 ms |

(sliced replaced the grid-1280 / 5120-channel group: 72 x 233 us = 20.0 ms -> `fp8_a16_sliced_t16_w8s2` 72 x 21.1 us =
1.8 ms.) exact4 reaches ~146 GB/s on the 52 MB GDN qkv weight, under 10 % of peak. Cause: at 9-10 rows these shapes sit
below the A8 crossovers (`fp8_prefill_schedule.rs:41-42`: m >= 11 for 10240/6144, m >= 12 for 12288/1024), and
sliced-K does not take them: `select` has no (5120, 10240 | 6144) entries, and attention Q/K/V arrive with fused-quant
codes and no BF16 rows (guard d88ee568db).

Candidates, in NInfer order: (1) sliced-K for the GDN qkv/z shapes (NInfer n16384_k5120.cu A16 instances below its
crossover); GDN keeps BF16 under fused quant (`prefill_fused_quant.rs:90`), so the guard must distinguish "codes handed in
but BF16 written" from "codes only". (2) attention q/k/v at 9..11 rows: either write their BF16 rows when sliced will
read them, or lower the A8 crossover. Both are CHANGED (NLL gate). Expected: ~35 ms off a 9-10-token prefill.
