# Producer-warp FP8 t64r128 prefill tiles: design (2026-11-02)

Design by read-only worker st_01a1964b (claude-fable-5-1); implementation and results are appended below as they land.

Pattern sources: `kernels/nvptx/fp8_gemm_tail_producer.rs` (entry `fp8_gemm_tail_partial_producer`, roles :20 and :205-216, loop :217-231) and `src/kernels/ptx_launch_bounds/fp8_mainloop.rs` (:5-10 constants, :12-45 transform). Measured precedent: bit-identical, 7/7 IDs, ~0.6% faster on 128x256 (`KNOWLEDGE/findings/fp8-prefill-mainloop-20261030.md`, "Result" table).

## 1. Roles, barrier protocol, prologue, tail

**Block = 288 threads, 9 warps.** Warps 0..7 (threads 0..255) are consumers with the unchanged 2x4 layout `warp_token = warp/4, warp_row = warp%4` (`fp8_a8_prefill_tma.rs:93`, :219-221). Warp 8 is the producer; only thread 256 issues (as `fp8_gemm_tail_producer.rs:205-206`); lanes 257..287 return immediately after the init barrier. Sub-partition assignment is `warp % 4`, so warp 8 shares a scheduler with warps 0 and 4; that is the 3-warps-per-partition case the 168 cap is sized for (`fp8_mainloop.rs:8-10`).

**Barriers (layout unchanged, see section 3).** `full[s]` initialised with count 1 (`fp8_a8_prefill_tma.rs:201`), `empty[s]` with count 8 (`:202`). STAGES = 3, tile count `tiles = k/128` (`:94`), K tail impossible because `k % 128 == 0` is an entry precondition (`:186`).

Producer loop (thread 256), one iteration per K128 tile `kt`:
```
for kt in 0..tiles:
    s = kt % 3
    wait_barrier(empty(base, s), ((kt / 3) & 1) ^ 1)   // phase accounting below
    issue::<3>(maps, work, kt)                          // expect_tx(STAGE_BYTES) + 2 load_tile, fp8_a8_prefill_tma.rs:67-81
return
```
Phase accounting: stage `s` is consumed by tiles `kt-3, kt-6, ...`; tile `kt-3` completes empty phase number `kt/3 - 1`, whose parity is `(kt/3 - 1) & 1 == ((kt/3) & 1) ^ 1`. For `kt < 3` that is parity 1 on a fresh barrier, which the hardware treats as the already-complete preceding phase (same trick, `fp8_gemm_tail_producer.rs:209-210`). So there is no separate prologue: the first three `issue`s pass the wait immediately and the producer runs ahead by up to 3 stages, then blocks on the slowest consumer warp without any consumer stalling on it.

Consumer loop (threads 0..255), per tile:
```
wait_barrier(full(base, s), (kt / 3) & 1)     // unchanged, fp8_a8_prefill_tma.rs:106
f0..f3 ping-pong loads + compute!             // verbatim :108-133
sync_warp()                                    // :135
if lane == 0: arrive(empty(base, s))           // :136-138
```
Removed relative to today: the thread-0 prologue issue (`:95-100`), the thread-0 `wait_barrier(empty)` + refill inside the K loop (`:139-145`), and the trailing `sync_warp` (`:146`) that only existed to reconverge warp 0. Full-barrier parity is unchanged, so the consumer sees the same tiles in the same order.

Epilogue: unchanged. `sync_consumers()` (`bar.sync 1, 256`, `ptx.rs:85-89`) at `:150`, the eight `store!` calls `:151-164`, `sync_consumers()` `:165`, `output.finish(thread)` `:167` (`epilogue.rs:81-100`, task stride 256 at :97 matches 256 consumer threads). The aliasing of the 64x136 BF16 tile onto stage 0 (`:24-25, :32`) stays safe: every tile the producer issued was waited on by every consumer before the first `sync_consumers`, so no TMA write is in flight, and the producer cannot issue beyond `tiles`. The producer never reaches a `bar.sync 0` after the init barrier (`:206`), and the named barrier 1 counts exactly 256, so the exited warp 8 is never awaited.

M tail (106 tokens -> token tile 1 holds 42 rows): TMA zero-fill on the activation box and the `token < m` guards in `epilogue.rs:39` and `:88` are untouched; the producer form changes only who issues.

EXACT argument: each accumulator receives the same `ldmatrix` fragments (`Layout::load`, `instructions.rs:60-98`) and the same `mma_mxf8` sequence in tile-then-K32-ascending order, scaled and rounded by the same `epilogue::Output` code; only the issuing thread and the empty-barrier waiter change.

## 2. Functions to add or change

### Device: new file `kernels/nvptx/fp8_a8_prefill_tma_producer.rs` (~220 lines)
Attach as a child of the existing module so private items stay reachable: add after `fp8_a8_prefill_tma.rs:16` (`mod epilogue;`):
```rust
#[path = "fp8_a8_prefill_tma_producer.rs"]
mod producer;
```
(the same mechanism `fp8_a8_prefill_tma_tiles.rs:29-30` uses for `gemm_tail_producer`; `probes.rs:42` already lists the parent, no change there). Imports: `use super::{Maps, Work, STAGE_A, STAGE_BYTES, full, empty, issue, epilogue};` plus `crate::fp8_a8_prefill::instructions::{Layout, mma_mxf8}` and `crate::nvfp4_a4_swiglu_tma::ptx`. `epilogue::Output` and its `stage`/`finish` are `pub(super)` (`epilogue.rs:5, :69, :81`), visible to a child of `fp8_a8_prefill_tma`.

Contents:
- `const STAGES: u32 = 3; const CONSUMERS: u32 = 256;`
- `#[derive(Clone, Copy)] struct Matrix { weight_scales: *const u16, out: *mut u16, unrounded: *mut f32, n: u32, map_w: *const u8 }` and `struct Input { row_scales: *const f32, m: u32, k: u32, map_a: *const u8 }` (keeps `run` under clippy's argument limit; the same split `fp8_gemm_tail.rs:27-42` uses).
- `fn select(global_block: u32, token_tiles: u32, matrices: &[Matrix]) -> Option<(u32, Matrix)>`: walks `matrices`, subtracting `token_tiles * (n/128)` per matrix exactly as `fp8_a8_prefill_tma.rs:312-321` (pair) and `:391-403` (triple); `None` when the block is off-grid. One helper serves single (slice of 1), pair and triple.
- `unsafe fn produce(maps: Maps, work: Work)`: the producer loop above, calling `super::issue::<3>` (`:67-81`). Its doc says "thread 0 only"; the contract is "one issuing thread after the empty wait", which thread 256 satisfies; no code change there.
- `unsafe fn consume(work: Work, output: &epilogue::Output, thread: u32)`: copy of `fp8_a8_prefill_tma.rs:88-168` with `MXF8` fixed to `mma_mxf8`, STAGES = 3, and lines :95-101 and :139-146 deleted.
- `unsafe fn run(thread: u32, block: u32, input: Input, matrix: Matrix)`: raster (`:193-195`), barrier init by thread 0 with counts 1/8 and `fence_barrier_init` (`:197-205`), `sync_all` (`:206`), then `if thread >= CONSUMERS { if thread == CONSUMERS { produce(..) } return; }` (`fp8_gemm_tail_producer.rs:205-216`), then build `epilogue::Output` (`:208-221`) and call `consume`.
- Three entries, flat ABIs byte-for-byte equal to the existing ones so host `Args` need no change:
  - `fp8_a8_prefill_tma_mxf8_producer(_a,_w,row_scales,weight_scales,out,unrounded,m,n,k,map_a,map_w)` = ABI of `:174-186`.
  - `fp8_a8_prefill_tma_mxf8_pair_producer(row_scales,m,k,map_a, ws0,out0,unr0,n0,map_w0, ws1,...)` = ABI of `:291-305`.
  - `fp8_a8_prefill_tma_mxf8_triple_producer(...)` = ABI of `:365-384`.
  Each keeps the uniform early returns (`:186-191`, `:307-309`, `:386-388`), then `select` and `run`. Doc `# Safety`: as the mirrored entry, except block `[288,1,1]` with `.maxntid 288 / .maxnreg 168` from the loader transform.

`fp8_a8_prefill_tma.rs` itself: only the two-line `mod producer;` addition; every existing entry (:230-276, :291, :365) is untouched.

### Launch bounds: `src/kernels/ptx_launch_bounds/fp8_mainloop.rs`
Replace `KERNEL` (:5) with `pub(crate) const KERNELS: [&str; 4] = ["fp8_gemm_tail_partial_producer", "fp8_a8_prefill_tma_mxf8_producer", "fp8_a8_prefill_tma_mxf8_pair_producer", "fp8_a8_prefill_tma_mxf8_triple_producer"];`, keep `THREADS = 288` (:7) and `MAX_REGISTERS = 168` (:10), and make `launch_bounds` (:12) fold over `KERNELS`, applying the existing per-entry body (:13-44) to each; `fp8_gemm_tail_trial/mainloop.rs:8` imports `KERNEL`, so keep `pub(crate) const KERNEL: &str = KERNELS[0];`. Extend the test (:48-66) with one producer t64 entry. Bump `TRANSFORM_VERSION` in `ptx_diagnostics.rs:6-7` (`...-fp8mainloop-v2-...`); the call site `:19` is unchanged. Result: each entry gets `.maxntid 288, 1, 1` and `.maxnreg 168` inserted between the parameter list and the body before the module is loaded, as the 128x256 entry does today.

### Host switch and loader: `src/kernels/cuda/stream_forward/fp8_prefill_tma.rs`
- Constants next to `PAIR_KERNEL` (:55-60): `T64_MAINLOOP_ENV = "MESH_SPECIALIZE_FP8_PREFILL_T64_MAINLOOP"`, `PRODUCER_KERNEL`, `PRODUCER_PAIR_KERNEL`, `PRODUCER_TRIPLE_KERNEL`, `PRODUCER_THREADS: u32 = 288`.
- `fn parse_t64_mainloop(Option<&str>) -> Result<bool>`: `None | "off" => false`, `"on" => true`, else bail (same shape as `parse_pair` :140-146; default off, opt-in per the brief). Unit test beside `pair_defaults_on_and_rejects_junk` (:553).
- In `Fp8Tma::new`, after `pair_supported` (:366) and before `let function = module.function(name)?` (:363, reorder so the name is chosen first): `let producer = parse_t64_mainloop(env)?; if producer && !pair_supported { bail!("{T64_MAINLOOP_ENV}=on needs the mxf8f6f4 MMA, the t64r128 tile and 3 stages") }`. Then `let (name, pair_name, triple_name, threads) = if producer { (PRODUCER_KERNEL, PRODUCER_PAIR_KERNEL, PRODUCER_TRIPLE_KERNEL, PRODUCER_THREADS) } else { (name, PAIR_KERNEL, TRIPLE_KERNEL, threads) }`, and use those names at :363, :371, :382 and `threads` in the struct init (:406). `shared` stays 74,816 (:45).
- Add `producer: bool` to `Fp8Tma` (:314) for the report.
- Dispatch needs no further change: `default_tile` (:452-459) copies `self.threads` into `Tile.threads` (:303); `ops.rs:563-564` launches `[tile.threads,1,1]` for singles and `fp8_prefill_pair.rs:121-125` for pair/triple, so single, pair and triple all pick up 288 and the producer function handles through `tile()` (:480), `pair_tile()` (:493) and `triple_tile()` (:508). The 128x256 large tile keeps `LARGE_THREADS = 256` (:68, :472) and its own `fp8_tail` path (`fp8_gemm_tail.rs:103` rejects `tile.tokens != 128`), so the two producer switches are independent.
- Report: in `execution_report.rs` after :108 add `report["fp8_prefill_t64_mainloop"] = json!({ "env": T64_MAINLOOP_ENV, "mode": on/off, "threads": tma.threads, "kernel": name })`; `fp8_prefill_tma_resources` (:103-108) already prints `[registers, local_bytes]` for `tma.function` and `tma.pair`, which becomes the register-verification surface. Add `tma.triple` to that list.

### Check: `src/kernels/cuda/fp8_gemm_tail_trial/` sibling `t64_mainloop.rs` + `fp8_gemm_tail_check.rs`-style wrapper
Clone `fp8_gemm_tail_trial/mainloop.rs` (:17-66 harness, cases :72-119): rows `[1, 9, 64, 65, 106, 2047, 2048]`, K in `{5120, 6144, 17408}` (tile counts 40/48/136 cover both empty parities after the prologue), single vs `fp8_a8_prefill_tma_mxf8`, pair vs `_pair`, triple vs `_triple`. Pass = zero bit mismatches, FP64 oracle within `tolerance` (`fp8_gemm_tail.rs:93-102`), `local_bytes == 0`, registers <= 168, max threads >= 288. Expose as `xtask specialize fp8-prefill-t64-mainloop-check`.

### Knowledge
Three inventory lines after `asm-inventory.md:1502`, and a finding `fp8-prefill-t64-mainloop-<date>.md` (AGENTS.md requires both).

## 3. Shared-memory and barrier layout

No change. Dynamic shared stays `shared_bytes(3) = 74,816` (`fp8_a8_prefill_tma.rs:26-29`): 1,024 alignment slack + 3 x 24,576 stage bytes + 64 for barriers. `full[s] = base + 73,728 + 8s`, `empty[s] = base + 73,752 + 8s` (`:52-59`); counts 1 and 8 (`:201-202`). The 64x136 BF16 epilogue tile still aliases stage 0 (`:24-25, :32`). Host `set_max_dynamic_shared(74_816)` calls at :364, :372, :383 apply unchanged to the producer entries. The s2 (49,216, `:33-35`) and s4 variants are excluded by the `stages == 3` gate; s2 is structurally incompatible (see risk 2).

## 4. Risks and verification

1. **Register cap at 168 forces spills.** Consumer live set is 32 accumulator registers (8 x 4) plus two in-flight fragment sets of 16 (ping-pong, `:108-133`) plus addresses, far below the 128x256 consumer that fits in 168 with 0 B spill (`fp8-prefill-mainloop-20261030.md`, static results table). The current t64r128 count is unverified (`fp8-technique-diff-20261102.md`, "Launch bounds" row). Verify: `fp8_prefill_tma_resources` in the execution report (`execution_report.rs:103-108`) and the check's `local_bytes == 0` gate; ptxas `-v` on the exported PTX.
2. **Occupancy.** With 74,816 + 1,024 reserved bytes per CTA, the SM's 102,400 bytes already hold one CTA (`fp8_a8_prefill_tma.rs:33-35` shows two fit only for s2), so moving from 256 to 288 threads changes nothing per SM: 9 warps, 288 x 168 = 48,384 of 65,536 registers. The s2 layout would put 18 warps on an SM (5 per sub-partition, cap 102 registers), which is why the switch bails unless stages == 3. Verify: `ncu --section Occupancy` (Block Limit Registers / Shared Mem both 1) on one 106-token launch.
3. **Barrier protocol error (producer parity, exited warp 8 vs `bar.sync 1, 256`).** Verify: compute-sanitizer synccheck + racecheck + memcheck as in `fp8ml-san-20261030`, and bit-identity at K = 5120/6144/17408 in the check.
4. **Producer spin steals issue slots from warps 0 and 4.** `wait_barrier` is a tight `try_wait` loop with no suspend hint (`ptx.rs:97-115`; delta 8 in the technique diff). The 128x256 form has the same property and still gained 0.6%. Verify: ncu `smsp__issue_active` and warp-stall breakdown on warp 8; if visible, add a hinted `wait_barrier` for the producer only (delta 8, separate change).
5. **No measurable gain at 106 tokens.** These launches are 40 K tiles long and 63 us total; the gap may be wave quantisation and launch overhead rather than the refill stall. Verify: `fp8ml-run.sh`-style A/B, `MESH_SPECIALIZE_FP8_PREFILL_T64_MAINLOOP=on` vs `off`, 7 alternating pairs at a 106-token prompt, per-launch nsys for the qkv+z pair (target 63.1 -> ~58 us) and the 192-CTA projections (60.1 -> ~52 us); IDs 7/7.
6. **M-tail correctness for the 42-row second token tile.** Unchanged code, but the check must include m = 106, 65 and 1 explicitly.
7. **File and clippy limits.** `fp8_a8_prefill_tma.rs` is 434 lines; the new file keeps it under 1,000 and `run` under the argument limit via `Input`/`Matrix` structs. `fp8_prefill_tma.rs` is 683 lines; the switch adds ~40.

## Implementation (2026-11-02)

`kernels/nvptx/fp8_a8_prefill_tma_producer.rs` (child of `fp8_a8_prefill_tma`): entries `fp8_a8_prefill_tma_mxf8_producer`,
`_pair_producer`, `_triple_producer`; host switch `MESH_SPECIALIZE_FP8_PREFILL_T64_MAINLOOP=on` (default off) in
`stream_forward/fp8_prefill_tma.rs`; launch bounds via `ptx_launch_bounds/fp8_mainloop.rs::KERNELS` (transform version
`fp8mainloop2`). Deviation from the design: matrix selection is branch-only (`owns` chained with `or_else`) instead of
a slice walk, because the slice form put a 3-entry array in local memory (triple entry: 120-byte stack frame).

ptxas 13.4 (`inputs/ptx-regs.sh`): single 79, pair 79, triple 79 registers uncapped (96 at the 168 cap), 0 stack,
0 spill; the 256-thread entries are 78-80. NVPTX warnings unchanged (7). Gates on Carrack: clippy -D warnings,
1884 tests; fmt fixed per its diff (one assert line). Operator check, sanitizers and A/B pending.

## A/B (9f7b712d60)

`inputs/fp8-t64p-ab.sh` (REV=9f7b712d60), evidence `/data/parity4-evidence-20261025/fp8-t64p-9f7b712d60`; BF16 KV,
FP8 projections in both arms; 3 alternating pairs, 3 repetitions per run, last compared.

| Rows | Prefill on/off median | Range | IDs |
|---|---|---|---|
| 106 | 0.9930 | 0.9916-1.0080 | 3/3 |
| 192 | 0.9942 | 0.9939-0.9945 | 3/3 |
| 512 (large tile, control) | 1.0006 | 1.0003-1.0010 | 3/3 |

Bit-identical; ~0.6% faster at 192 rows (every pair), but one of three 106-row pairs is 0.8% slower, so it misses
the every-pair bar at the matrix's short-prompt cell. Kept opt-in, not promoted, with sanitizers not run. The refill
stall is therefore not where most of the t64r128 FP8 gap (63.1 vs 58.1 us paired, 60.1 vs 52.0 us) goes; the next
FP8 deltas are the epilogue scale reloads and the sub-512-row split-K for N=5120
([fp8-technique-diff-20261102](fp8-technique-diff-20261102.md) deltas 2 and 5).
