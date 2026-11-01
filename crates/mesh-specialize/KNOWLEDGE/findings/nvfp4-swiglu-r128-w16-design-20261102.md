# 16-warp (4 x 4) r128 gate/up SwiGLU tile: design (2026-11-02)

Design by read-only worker st_01a196e9 (claude-fable-5-1). Not implemented yet. Note: E1 assumes the original task-loop
`issue_r128` (stride literal 256). The staging restructure being gated in parallel replaces that loop with per-thread
invariants derived from 256 threads (`thread % 8`, `thread / 8`, row step 32, scale row step 64); E1 must instead make
those derivations generic in `THREADS` (row step `THREADS / 8`, scale row step `THREADS / 4`, activation scales for
`thread < tokens`).

## Findings that fix the design

**1. Warp grid and pairing.** NInfer indexes `warp_m = warp / kWarpsRows`, `warp_n = warp % kWarpsRows` (`/tmp/ninfer-ref/nvfp4_a4_mma.cuh:194-195`), token rows `warp_m*32 + mma_m*16` (:219), W rows `warp_n*32 + mma_n*8` (:234). With our paired staging (rows `64w+0..32` gate, `64w+32..64` up, `nvfp4_a4_swiglu/staging.rs:33-36`) NInfer's *contiguous* 32-row warp slice would give warp_n=0 only gate and warp_n=1 only up; NInfer tolerates that because its paired path forces the collective shared-memory epilogue (`static_assert(RowPolicy::kContiguous || collective)`, :293). To keep in-register pairing, use instead the small-tile PAIRED mapping `nvfp4_a4_small.rs:137-141`: for column group `wc` (0..4), groups 0..2 are gate rows `(wc/2)*64 + (wc%2)*16 + g*8`, groups 2..4 the up rows `+32`. That is exactly "16 gate + 16 matching up rows = 16 channels per warp": wc=0 → rows 0..16 & 32..48 = channels 0..16; wc=1 → 16..32 & 48..64 = channels 16..32; wc=2 → 64..80 & 96..112 = 32..48; wc=3 → 80..96 & 112..128 = 48..64. `staging.rs:33-36` `weight_row` already produces these rows (`within >= 32` = up, channel `base + (local/64)*32 + within%32`), so staging layout is unchanged. The small-tile epilogue channel formula `channel = (wc/2)*32 + (wc%2)*16 + (thread&3)*2` (`nvfp4_a4_small.rs:414`) and its `gate_up` pairing `acc[r][c]` with `acc[r][c+2]` (:113-120) carry over verbatim. `weight_row::<true>` in small.rs is private (`fn`, :137), so replicate the 3-term expression inline rather than import.

**2. Staging.** `issue_r128` strides by the literal 256 at `staging_r128.rs:43` and `:70`. Task-to-destination mapping does not depend on the stride, so a 512-stride publishes the same bytes to the same slots and all readers (`activation_ldm_r128_for` `nvfp4_a4_prefill.rs:162-171`, `weight_ldm_r128_layout_for::<_, false>` :186-201) are untouched. Code tasks: 1024 A + 1024 W chunks = 4 per thread at 512 (`:23-44`); scale tasks 128 + 512 = 640 (`:46-71`), threads 0..128 take two.

**3. Epilogue thread assumptions.** `Epilogue::stage` (`epilogue.rs:86-100`) and `put` (:72-82) are per-lane, no thread count; contract is `token + 8 < TOKENS`, `channel + 8 <= 64`, channel even (:87) — satisfied (max token 32*3+16+7=119, max channel 48+6+8=62, same as today's r128). `finish::<TOKENS>` hardcodes 256 (`epilogue.rs:107-110`, comment :108 "256 threads cover the tile at stride 256"); `finish_by::<TOKENS, THREADS>` (:117-141) loops `TOKENS*8` tasks at stride `THREADS` (:119, :139), already used at 512 by `run_w16` (`nvfp4_a4_swiglu.rs:393`). `bar.sync 0` (`nvfp4_a4_prefill/staging.rs:92-96`) is CTA-wide despite the "All 256 threads" comment; `run_w16` already relies on it at 512. The 8-column `stage!` macro pairs `c` with `c+4` (`nvfp4_a4_swiglu.rs:125-131`) and `channels!` expands 0..4 (:54-61); w16 needs a `c`/`c+2` twin over 0..2. `token_row::<TOKENS>` (`nvfp4_a4_prefill.rs:211-213`) assumes `warp/2` along tokens — do not use it; compute `rm` directly.

**4. Bit identity.** In `run_r128` acc `[r][c]` owns tokens `(warp/2)*32 + r*16 + ..` and W rows `(warp%2)*64 + c*8 + ..` (:242-244, :99-124). In w16 acc `[r][c]` owns tokens `(warp/4)*32 + r*16` and W rows `(wn/2)*64 + (wn%2)*16 + (c%2)*8 + (c/2)*32`. Both are bijections from (16-token fragment, 8-row W group) to one accumulator; each accumulator receives exactly one `mma_nvfp4` per global K64 `4*tile + k64`, ascending (`:253-257`), with operands from the same `activation_ldm_r128_for::<128>(base, [rb, lane, k64])` and `weight_ldm_r128_layout_for::<128,false>(base, [row_base, lane, k64])` calls for the same `rb`/`row_base`. Column order inside a K64 only reorders MMAs feeding *different* accumulators. The epilogue then applies the same `swiglu(gate, up, factor)` (`epilogue.rs:57-62`) per element. So outputs are bit-identical to `_t128ldm_r128`, the same argument as `nvfp4-swiglu-r128-design-20261102.md` K64-order paragraph.

**5. Registers.** The 512-thread hard cap at 1 CTA/SM is 65,536/512 = 128. Without a `.maxntid 512` directive ptxas does not know the block size and would allocate freely (today's r128 body hits 184, finding "Implementation" section); the launch would then fail with too-many-resources. The old `t128w16` (94 regs) never tripped this. The loader applies entry-local bounds via `ptx_launch_bounds/*` chained in `prepare_ptx` (`ptx_diagnostics.rs:13-22`); `nvfp4_down_ws2.rs:5-42` is the template (`.maxntid`, `.maxnreg`). Estimate for the body: 32 acc + 22 fragment regs per K64 if all four W fragments hoist as NInfer does (`nvfp4_a4_mma.cuh:212-215`) + ~20-40 hoisted K64 addresses (the r128 184 comes mostly from 8 columns x 4 K64 x 2 hoisted W addresses + 64 acc; w16 halves both) + ~30 pointer/scalar (Inputs 6 pointers, Epilogue 8 words, loop state) = ~105-125. NInfer lands at 124 with the same shape. Treat `.maxntid 512` + ptxas `-v` 0 spill as the gate; if it spills, apply the lever already named in the finding (compute the per-K64 B swizzle term `((2*k64+m) ^ (lane&7))*16` once per K64 outside the column loop; it is column-independent because `cb + c_off` is a multiple of 8).

## Ordered edit list

**E1. `kernels/nvptx/nvfp4_a4_swiglu/staging_r128.rs:21`** — make the stride a const generic; keep the 256 entry as a wrapper.
```rust
#[inline(always)]
pub(super) unsafe fn issue_r128(p: Inputs, tokens: u32, args: [u32; 3]) {
    // SAFETY: Forwarded contract; a 256-thread CTA covers every task at stride 256.
    unsafe { issue_r128_by::<256>(p, tokens, args) }
}

/// `issue_r128` for a `THREADS`-thread CTA (same chunks, slots and commit; stride `THREADS`).
///
/// # Safety
/// As `issue_r128`, called uniformly by all `THREADS` threads (`thread < THREADS`).
#[inline(always)]
pub(super) unsafe fn issue_r128_by<const THREADS: u32>(p: Inputs, tokens: u32, [tile, thread, base]: [u32; 3]) {
    ... existing body ...
```
and replace `task += 256;` at `:43` and `:70` with `task += THREADS;`.

**E2. `kernels/nvptx/nvfp4_a4_swiglu.rs:131` (after `stage!`)** — 4x4 macros. `TOKENS` is a const in the calling fn.
```rust
// 4 x 4 warp grid (NInfer `kWarpsTokens = kWarpsRows = 4`): per warp 32 tokens x 32 W rows as
// the small tile's PAIRED groups (nvfp4_a4_small.rs `weight_row::<true>`): columns 0..2 gate
// rows `(wn/2)*64 + (wn%2)*16 + c*8`, columns 2..4 the up rows 32 further on.
macro_rules! column_w16 {
    ($acc:ident, $a:ident, $base:ident, $cb:ident, $lane:ident, $k64:ident, $c:literal) => {
        let w = weight_ldm_r128_layout_for::<TOKENS, false>(
            $base, [$cb + ($c % 2) * 8 + ($c / 2) * 32, $lane, $k64]);
        $acc[0][$c] = accumulate_loaded_for($a[0], w, $acc[0][$c]);
        $acc[1][$c] = accumulate_loaded_for($a[1], w, $acc[1][$c]);
    };
}
macro_rules! k64_w16 {
    ($acc:ident, $base:ident, $rb:ident, $cb:ident, $lane:ident, $k64:ident) => {
        let a = [activation_ldm_r128_for::<TOKENS>($base, [$rb, $lane, $k64]),
            activation_ldm_r128_for::<TOKENS>($base, [$rb + 16, $lane, $k64])];
        channels!(column_w16, $acc, a, $base, $cb, $lane, $k64);
    };
}
// Fragment c (columns 0..2) is gate, c + 2 the up rows of the same channels.
macro_rules! stage_w16 {
    ($acc:ident, $epilogue:ident, $rm:ident, $cn:ident, $r:literal, $c:literal) => {
        // SAFETY: The MMA loop ended with a barrier; each lane owns four distinct elements.
        unsafe {
            $epilogue.stage([$rm + $r * 16, $cn + $c * 8], [$acc[$r][$c], $acc[$r][$c + 2]])
        };
    };
}
macro_rules! pairs {
    ($action:ident, $($args:tt),*) => {
        $action!($($args),*, 0);
        $action!($($args),*, 1);
    };
}
```
`channels!` (:54-61) gives the 0..4 column expansion.

**E3. `nvfp4_a4_swiglu.rs:280` (after `run_r128`)** — the 512-thread mainloop, a copy of `run_r128` (:228-280) with these substitutions.
```rust
/// `run_r128::<128, 2>` on NInfer's 4 x 4 warp grid (`Nvfp4A4MmaSchedule<128,128,256,4,4,2,1>`,
/// 512 threads): each warp owns 32 tokens x 32 W rows (16 gate + the 16 matching up rows, 32
/// accumulators). Same stage layout, operands, per-accumulator K64 order and `swiglu`, so every
/// output is bit-identical; only the warp partition and thread strides differ.
///
/// # Safety
/// As `run_r128::<128, 2>`, called uniformly by all 512 threads of the CTA.
#[inline(always)]
unsafe fn run_r128_w16(
    inputs: staging::Inputs, epilogue: epilogue::Epilogue, [thread, shared]: [u32; 2],
) {
    const TOKENS: u32 = 128;
    let stage_bytes = base::r128_stage_bytes(TOKENS);
    let tiles = inputs.k / 256;
    let lane = thread & 31;
    let warp = thread / 32;
    let (wm, wn) = (warp / 4, warp % 4);          // nvfp4_a4_mma.cuh:194-195
    let rb = wm * 32;                              // :219 (kWarpTokens = 32)
    let rm = rb + lane / 4;
    let cb = (wn / 2) * 64 + (wn % 2) * 16;        // nvfp4_a4_small.rs:139 (gate base)
    let mut acc = [[ZERO; 4]; 2];
    // SAFETY: k >= 512 gives at least two K256 tiles; slots have no readers.
    unsafe {
        staging_r128::issue_r128_by::<512>(inputs, TOKENS, [0, thread, shared]);
        staging_r128::issue_r128_by::<512>(inputs, TOKENS, [1, thread, shared + stage_bytes]);
    }
    for tile in 0..tiles {
        base::wait_by::<1>();
        let stage_base = shared + (tile % 2) * stage_bytes;
        for k64 in 0..4 {
            k64_w16!(acc, stage_base, rb, cb, lane, k64);
        }
        base::barrier();
        if tile + 2 < tiles {
            // SAFETY: All readers retired; refill only the just-consumed slot.
            unsafe { staging_r128::issue_r128_by::<512>(inputs, TOKENS, [tile + 2, thread, stage_base]) };
        } else {
            base::commit();
        }
    }
    base::drain();
    let channel = (wn / 2) * 32 + (wn % 2) * 16 + (lane & 3) * 2;   // nvfp4_a4_small.rs:414
    pairs!(stage_w16, acc, epilogue, rm, channel, 0);
    pairs!(stage_w16, acc, epilogue, rm, channel, 1);
    base::barrier();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish_by::<TOKENS, 512>(thread) };
}
```

**E4. `nvfp4_a4_swiglu.rs:473` (append)** — entry, copy of `:455-473` (`_t128ldm_r128`) with name `nvfp4_a4_swiglu_prefill_t128ldm_r128_w16`, doc "block `[512,1,1]`, otherwise as `_t128ldm_r128`", same guards (`k < 512`), and `run_r128_w16(inputs, epilogue, [thread, shared])`.

**E5. Launch bounds (new file `src/kernels/ptx_launch_bounds/nvfp4_swiglu_w16.rs`)** — clone `nvfp4_down_ws2.rs:1-42` with `KERNEL = "nvfp4_a4_swiglu_prefill_t128ldm_r128_w16"`, `THREADS = 512`, `MAX_REGISTERS = 128` (doc: "one 512-thread CTA per SM: 512 * 128 = 65,536"). Register it in `src/kernels/ptx_launch_bounds.rs` (mod list), chain after `nvfp4_down_ws2` in `prepare_ptx` (`ptx_diagnostics.rs:21`), bump `TRANSFORM_VERSION` (:6-7, e.g. `...-nvfp4ws2-swigluw16-v1`), and extend the tests' `ENTRIES: [&str; 10]` (:29) and expected-directive list (:79-90) with the 11th entry `.maxntid 512, 1, 1\n.maxnreg 128`. Also add a matching perl line to `just/specialize.just:18-20` so offline `ptxas -v` (the 0-spill gate) sees the same cap. The `.entry NAME(` anchor with the paren means the new transform cannot match `_t128ldm_r128(` and vice versa.

**E6. `src/kernels/cuda/stream_forward/nvfp4_a4_tile.rs`**
- after `:59`:
```rust
/// Opt-in (`off` default, requires `SWIGLU_LDM_ENV` and `SWIGLU_R128_ENV`): load the t128 gate/up
/// slot as `nvfp4_a4_swiglu_prefill_t128ldm_r128_w16`, the r128 layout on NInfer's 4 x 4 warp
/// grid (512 threads, 73,728 B). Same grid and per-element arithmetic.
const SWIGLU_R128_W16_ENV: &str = "MESH_SPECIALIZE_NVFP4_SWIGLU_T128_R128_W16";
const SWIGLU_T128_LDM_R128_W16: &str = "nvfp4_a4_swiglu_prefill_t128ldm_r128_w16";
```
- after `:289` / `:297`: `swiglu_r128_w16_enabled()` / `parse_swiglu_r128_w16()` cloned from `swiglu_w16_enabled` (:184-196) and `parse_swiglu_w16` (:308-314, default off).
- `:369`: add `pub(super) swiglu_ldm_threads: u32,` beside `swiglu_ldm_shared` (doc: "512 for the r128 w16 form, else 256").
- `:387-392`:
```rust
let swiglu_r128 = swiglu && swiglu_ldm_enabled()? && swiglu_r128_enabled()?;
let (swiglu_ldm_name, swiglu_ldm_shared, swiglu_ldm_threads) = if swiglu_r128 && swiglu_r128_w16_enabled()? {
    (SWIGLU_T128_LDM_R128_W16, SHARED_T128_R128, SWIGLU_W16_THREADS)
} else if swiglu_r128 {
    (SWIGLU_T128_LDM_R128, SHARED_T128_R128, 256)
} else {
    (SWIGLU_T128_LDM, SHARED_BYTES_T128, 256)
};
```
and `swiglu_ldm_threads,` in the `Kernels { .. }` literal after `:443`. `SWIGLU_W16_THREADS` (`:43`, `pub(super) const = 512`) is reusable as-is.
- tests after `:564`: `swiglu_r128_w16_defaults_off` cloned from `:559-564`.

**E7. `src/kernels/cuda/stream_forward/nvfp4_swiglu_prefill.rs:159`** — `(Some(ldm), _) => { threads = tile.swiglu_ldm_threads; (ldm, tile.swiglu_ldm_shared) }`. `launch_shared(function, [grid, [threads,1,1]], shared_bytes, args)` at `:179` then launches 512.

**E8. Knowledge.** `KNOWLEDGE/asm-inventory.md:482` area: new row (no new PTX opcodes; `.maxntid 512, 1, 1` / `.maxnreg 128` entry bounds via `prepare_ptx`; reference NInfer `nvfp4_a4_mma.cuh:191-257` warp indexing and `nvfp4_schedule.cuh:110-123` `<128,128,256,4,4,2,1>`). Append a section to `nvfp4-swiglu-r128-design-20261102.md` (or a new `nvfp4-swiglu-r128-w16-<date>.md`): ptxas registers/spill at the 128 cap, 106-row ncu vs the saved NInfer report (`gateup106-ncu-1f82282559/ninfer-raw.csv`), A/B at 106/192 rows, sanitizers (`inputs/swiglu-r128-san.sh` pattern, `kns=swiglu_prefill_t128ldm_r128_w16`).

Validation order for the parent: `just specialize-ptx` + `ptxas -v` (regs <= 128, 0 spill, 0 local bytes) before any GPU run; then IDs-identical A/B; then ncu to confirm warps active ~33 % and instructions nearer 20 M.

## Implementation (2026-11-02)

Implemented as E1-E7 on top of the staging restructure (2b88f11a87): `issue_r128_by::<THREADS>` with row steps
`THREADS / 8` and `THREADS / 4`; `run_r128_w16` and entry `nvfp4_a4_swiglu_prefill_t128ldm_r128_w16`;
`ptx_launch_bounds/nvfp4_swiglu_w16.rs` (`.maxntid 512`, `.maxnreg 128`, transform `swigluw16`); host switch
`MESH_SPECIALIZE_NVFP4_SWIGLU_T128_R128_W16` (default off) and `Kernels::swiglu_ldm_threads`. ptxas 13.4: 128
registers uncapped and capped, 0 spill, 0 stack (NInfer M128N128: 124); NVPTX warnings unchanged.

## A/B (1cfb6ab621)

`inputs/swiglu-r128w16-ab.sh` (REV=1cfb6ab621), evidence `/data/parity4-evidence-20261025/swiglu-r128w16-1cfb6ab621`,
BF16 KV, 3 alternating pairs, last of 3 repetitions, `MESH_SPECIALIZE_NVFP4_SWIGLU_T128_R128_W16=on` vs `off` (off =
promoted r128 with restructured staging): prefill 0.9873 (0.9869-0.9877) at 106 rows, 0.9814 (0.9812-0.9815) at 192
rows, IDs 6/6, every pair faster. 106-token prefill 19.80 -> 19.55 ms.

Sanitizers (`inputs/swiglu-r128w16-san.sh`, `swiglu-r128w16-san-1cfb6ab621`, `kns=swiglu_prefill_t128ldm_r128_w16`, 106
rows): memcheck 0, synccheck 0, racecheck 0 hazards, 112 launches. FP8 KV A/B (`inputs/swiglu-r128w16-fp8.sh`,
`swiglu-r128w16-fp8-1cfb6ab621`, 5 alternating pairs, 256 outputs, last of 3 repetitions): prefill 0.9854
(0.9843-0.9859) at 106 rows and 0.9814 (0.9807-0.9919) at 192 rows, IDs 10/10, every pair faster.

## Promotion

`MESH_SPECIALIZE_NVFP4_SWIGLU_T128_R128_W16` defaults to `on` (`off` is the explicit control, which keeps the 8-warp
r128 entry). Gates: fmt, clippy -D warnings, 1887 tests.

## Gate/up opcode mix vs NInfer M128N128 (saved SASS, 2026-11-02)

From `gateup106-ncu-r128-2b88f11a87` (the 8-warp r128 tile, before the 16-warp default) against the NInfer gate/up
instance (equal OMMA 2.79 M): totals 20.25 M vs 19.77 M, but ours has +2.23 M IADD, +0.61 M LEA, +0.41 M LDC,
+0.21 M FMUL, +0.20 M FSETP, +0.09 M SEL, +0.07 M SGXT, while NInfer has +0.64 M IMAD, +0.35 M FFMA, +0.35 M UIADD3,
+0.35 M LDSM (NInfer issues 2.09 M ldmatrix vs our 1.74 M at equal MMAs) and +0.27 M LOP3. FSETP/FMUL/LDC with no
NInfer counterpart point at the SwiGLU epilogue (per-element compares, multiplies and constant-bank loads), and the
IADD/LEA excess at address arithmetic outside the MMA loop. Stalls (grid 272): ours wait 2.63, math throttle 2.27,
long scoreboard 2.03 at 256 threads / 184 registers; NInfer mio 4.59, math 4.51, barrier 3.88 at 512 threads / 124
registers; tensor pipe 38.2 % vs 44.6 %. Next: profile the 16-warp default (d8cabd381f+) the same way before
changing the epilogue, since its register and thread shape now match NInfer's.

SiLU epilogue detail (same SASS): both kernels issue one MUFU.EX2, one MUFU.RCP and one FCHK per element (69.6 K
each), so the division is the same IEEE `div.rn` path. NInfer's `expf` (src/ops/common/numeric/math.cuh:35, no fast
math) compiles to FFMA.SAT + FFMA.RM range reduction then EX2; ours (`epilogue.rs::silu`) is `mul.rn` +
non-FTZ `ex2.approx`, which adds a denormal guard (FSETP.GEU + two predicated FMULs) and NaN/compare predicates
(FSETP.NAN/NEU/GTU, 135 K). Together that is ~0.35 M of the 20.25 M instructions (~1.7 %), not the main excess; the
+2.2 M IADD and +0.6 M LEA (address arithmetic) remain the larger lead. The two `expf` forms are not the same
arithmetic, so matching NInfer's here would be a CHANGED candidate (NLL gate), not an EXACT one.

## Lane-keyed ldmatrix swizzle (b56e2dc5db): SASS-identical, reverted

Taking the r128 chunk-XOR key from `lane & 7` instead of `row & 7` (equal for every caller) produced the same
main-loop SASS as its parent 765998ddf4, compiled the same way (`inputs/ptx-regs.sh`, ptxas 13.4, then
`cuobjdump -sass`): w16 gate/up 32 OMMA / 24 LDSM / 27 IADD / 9 LEA, 130 registers; t32 down 16 / 20 / 14 / 3, 64
registers. ptxas already canonicalises the key. Reverted; its A/B was cancelled before measuring anything. The w16
main loop's 27 IADD + 9 LEA (NInfer 0 + 1) therefore come from something other than the swizzle key, most likely the
per-fragment row offsets (`rb + 16`, `cb + 8c + 32k`) materialised as separate address registers instead of being
folded into `ldmatrix` immediates. Correction: the earlier "t32 72 -> 64 registers" for this change compared against an
older tree; the parent is already 64.

This duplicated an idea already tested and rejected: 1709df81c2 "take the r128 chunk XOR from the lane" (A/B neutral,
reverted 5bdc8052da). The SASS comparison explains that earlier neutral result too. Check the negative-evidence list
(`nvfp4-small-r128-20261102.md`, c548707835 / 34649bdc1c) before proposing an addressing change.

## Regrouped ldmatrix addressing (e432507c87): static SASS

Main-loop IADD+LEA per K256 tile against the parent (765998ddf4), same build method: w16 gate/up 36 -> 16, 8-warp
gate/up 53 -> 12, t32 down 17 -> 15, t64 down 16; registers w16 130 -> 128 (fits `.maxnreg 128`, 0 spill), 8-warp 184 ->
162, t64 96 -> 94. In the w16 loop every fragment row offset now rides in the ldmatrix immediate (`[R61+0x400]`,
`[R50+0x800]`, `+0x1000`, `+0x1400`). What remains is one IADD per (K64 step, fragment group) to form the base: the
lane term's chunk is `(2 * k64 + m) ^ (lane & 7)`, a different XOR per K64 step, so it cannot be an immediate. NInfer's
`[R+UR+imm]` form puts the stage base in a uniform register and keeps the per-step chunk XOR in a small set of
precomputed per-thread registers (its loop has 5 address ops). A further step would precompute the four per-k64 lane
terms once per thread outside the K256 loop (4 registers; the w16 tile is at its 128 cap, so this needs a register
check first). A/B pending (`inputs/regroup-ab.sh`).

Regroup A/B (e432507c87 vs 765998ddf4, `inputs/regroup-ab.sh`, `regroup-ab-e432507c87`, 3 pairs, last of 3
repetitions): 1.0003 (1.0002-1.0167) at 32 rows, 0.9992 (0.9839-0.9993) at 64, 0.9987 (0.9985-0.9989) at 106; IDs
9/9. Neutral within noise, and every 32-row pair is >= 1.0, so it was **reverted** under the stated rule (faster in
every pair to keep). Cutting 20 of 36 main-loop address instructions in the w16 tile moved prefill by about 0.1 %.

Observation from the same receipts: settled prefill is about 19.0 ms at 32 rows, 19.7 ms at 64 and 19.5 ms at 106
(last two repetitions). The 106-token prefill costs about the same as a 32-token one, so at these sizes the forward is
bound by per-launch fixed cost and weight streaming, not by per-tile instruction count. Instruction-level tile
tuning is therefore unlikely to close the short-prompt gap; the levers are bytes moved per launch, launch count and
tail effects. (First repetitions of 29-32 ms are the usual cold run and are excluded by last-of-3.)

## The per-kernel gap is bandwidth utilisation at equal traffic (saved ncu, 106 rows)

| Kernel | DRAM read | L2 hit | Waves | Ours | NInfer |
|---|---|---|---|---|---|
| gate/up (8-warp r128 vs M128N128) | 100.6 MB both | 49.9 / 47.9 % | 1.6 both | 121.4 us | 105.8 us |
| down (t32 r128 vs M32N128) | 52.3 MB both | 78.5 / 78.6 % | 0.47 both | 75.9 us | 62.1 us |

Against the nsys per-launch times (84.4 / 73.6 us gate/up, 51.2 / 42.7 us down) and the 1.79 TB/s peak, ours
reaches 66 % / 55 % of peak bandwidth and NInfer 76 % / 66 %, moving identical bytes over identical grids. With
instruction count, occupancy, traffic and wave count equal and instruction trimming neutral (operand hoist, lane XOR,
regrouped addressing), the remaining lever is bytes in flight per SM while the weights stream: stage depth, copy issue
timing relative to the barrier, and how early each stage's copies are issued. The gate/up row predates the w16 tile;
`inputs/gateup106-ncu-w16.sh` (queued) re-measures the default.

## Copy cache policy audit (2026-11-02)

NInfer's A4 and A8 schedules default both operand copies to `Cache::cg` (`nvfp4_schedule.cuh` template defaults;
`fp8_schedule.cuh:177`), compiled to `cp.async.cg` (L2 only) for 16-byte copies (`pipeline.cuh:13-40`); scale copies are
4/16-byte `.ca`. Ours: the FP8 A8 prefill staging already uses `.cg` (`fp8_a8_prefill/staging.rs:41`); the NVFP4 r128
staging used `.ca` for every code chunk. a124d96902 switches the r128 activation and weight code chunks to `.cg`
(SASS `LDGSTS.E.BYPASS.128`), scales unchanged. Cross-bundle A/B: `inputs/cg-ab.sh`.

cp.async.cg A/B (a124d96902 vs 765998ddf4, `inputs/cg-ab.sh`, `cg-ab-a124d96902`, 3 pairs, last of 3 repetitions):
**0.9684 (0.9668-0.9689) at 32 rows, 0.9984 (0.9980-0.9985) at 64, 0.9581 (0.9580-0.9590) at 106**; IDs 9/9; every
pair faster. Settled prefill 19.00 -> 18.40 ms (32), 19.69 -> 19.65 (64), 19.49 -> 18.67 ms (106). Kept (default path,
EXACT). The 64-row case uses the t64 down tile and t64/w16 routes differently, hence the smaller gain. This confirms
the bandwidth framing: the first change aimed at bytes in flight rather than instructions moved prefill 4 %. Sanitizers
pending.

Remaining `cp.async.ca` sites (audit after a124d96902): none stream a weight operand on a default path.
- `fp8_a16_head_mma.rs:88` (`copy_ca_fill`): BF16 activation rows, reused across every vocabulary tile, so L1
  allocation is useful; weights there are not staged through cp.async.
- `native_mtp_q8_projection/staging.rs`: weights and scales already `.cg` (`copy::<false>`); `.ca` only for the reused
  activation (`copy::<true>`) and size-0 zero fill.
- `a16_verify/extra_ptx.rs` `copy_ca4`, `nvfp4_prefill_{tiled,wide}.rs`, `nvfp4_a4_prefill/staging.rs` `copy::<4>`:
  4-byte scale copies; `cp.async.cg` requires 16-byte copies, and NInfer keeps these `.ca` too.
- `memory.rs`: probe kernel selecting `.ca` / `.cg` by mode.
So the cache-policy lever is used up; a124d96902 was the only operand-streaming site on `.ca`.

cp.async.cg sanitizers (04661dc7a7 = a124d96902 with the staging revert, `inputs/cg-san.sh`, `cg-san-04661dc7a7`):
memcheck, synccheck and racecheck 0 errors / 0 hazards at 32, 64 and 106 rows. Coverage (instrumented launches):
t32 down 112 (32 rows), t64 down 112 (64 rows), t32 down 112 + w16 gate/up 112 (106 rows). The 32 / 64-row gate/up uses
the small t32/t64 tiles (no r128 staging), so the w16 kernel first appears at 106 rows as routed. The change is fully
qualified: EXACT (IDs 9/9), every pair faster, gates, sanitizers.

## w16 gate/up under ncu (765998ddf4, `inputs/gateup106-ncu-w16.sh`, `gateup106-ncu-w16-765998ddf4`, 106 rows)

Isolating NInfer's gate/up instance by grid/block (272 x 512; the CSV also holds its 160 x 256 down launches):

| Kernel | ncu us | DRAM read | Registers | Instructions | Tensor pipe | L2 hit |
|---|---|---|---|---|---|---|
| ours w16 | 114.5 | 100.6 MB | 128 | 22.0 M | 41.0 % | 49.9 % |
| NInfer M128N128 | 105.8 | 100.6 MB | 124 | 20.15 M | 44.6 % | 47.9 % |

The 8-warp tile measured 121.4 us here, so w16 closed 7 of the 15.6 us; 8.7 us (8 %) remains at equal bytes and
nearly equal registers and threads. This bundle predates cp.async.cg (a124d96902), which moved 106-token prefill a
further 4.2 %, so the current gap is smaller still; re-measure on the final bundle. (The script's SASS summary failed on
a header parse; the raw SASS export is saved.)
