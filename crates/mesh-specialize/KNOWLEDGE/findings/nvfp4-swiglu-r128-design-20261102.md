# r128 layout for the t128ldm SwiGLU gate/up: design (2026-11-02)

Design by read-only worker st_01a1965b (claude-fable-5-1). Not implemented yet.

## Design B: `nvfp4_a4_swiglu_prefill_t128ldm_r128`

NInfer M128N128 `<128,128,256,4,4,2,1>`: 16 warps (kWarps = 4x4, nvfp4_schedule.cuh:112-113), each 32 tokens x 32 rows; `kStagingBytes = 2 * 256 * 144 = 73,728`, under 101,376. Ours keeps 8 warps / 256 threads (4 along tokens x 2 along columns, 32 tokens x 64 W rows each, swiglu.rs:148-152): the w16 experiment showed warp count is not the limiter (nvfp4-swiglu-t128-w16-20261101.md:19-22); the limiter is instruction count, 33.7 M vs 20.2 M (:51-56), which is what K256 stages (20 iterations at K=5120 instead of 40) and the r128 addressing attack.

Paired-row mapping (nvfp4_a4_mma.cuh):
- `PairRows = RowPolicy::kPaired` (:169), `kRowsPerBlock = BlockRows / 2 = 64` (:175), `row_begin = blockIdx.x * 64` (:176) <-> our `channel: tile_n * 64` with grid `n/64` (swiglu.rs:355-356; host nvfp4_swiglu_prefill.rs:167-171).
- `row_policy.weight_row(row_begin, row, rows)` for codes (:104) and scales (:146) <-> `swiglu_staging::weight_row(local, channel_base)` (swiglu/staging.rs:33-36): rows `64w + 0..32` gate channels `channel + 32w + 0..32`, `64w + 32..64` the up rows.
- Code swizzle uses the CTA-local `row` (:107-108), not the weight row, so `(segment ^ (row & 7))` applies unchanged to paired rows.
- Weight scales take the non-contiguous branch (:140-160): `kContiguous` is false for the paired policy, so NInfer issues one 4-byte `cp_async<4>` per `(row, local_k64)` task (512 per K256 stage, :141-144), source `persistent_tile*(k/64)+global_k64)*512 + row_mod32*16 + row_quartile*4` (:150-156), destination row-major `(row * 4 + local_k64) * 4` (:148-149). The reader takes the matching else branch, `(scale_row * 4 + local_k64) * 4` (:257-260). The 16-byte quartile copies of the t32 r128 do not apply here: each 16-byte M128x4 line holds one row_mod32 of all four quartiles, and a 32-row gate/up run needs one quartile per line, so 16-byte copies would move 4x the bytes for the same copy count. Our current `copy_weight_scales` (staging.rs:147-156) is already 4 bytes per row per K64; r128 keeps that count (512 per stage) and only changes the destination layout.
- `static_assert(RowPolicy::kContiguous || collective)` (:293): our epilogue is already the shared-staged (collective) form (swiglu/epilogue.rs).
- Activation scales: `kK64PerStage = 4 <= 4` takes the 16-byte-per-row branch (:61-72), as the t32 r128 does.

Per-stage copy counts, K256: codes 2,048 x 16 B (8 per thread, same as two K128 stages); scales 128 x 16 B + 512 x 4 B = 640 (vs 768 for two K128 stages). Waits/barriers halve.

K64 order: every `acc[r][c]` receives exactly one MMA per global K64 index, `g = 4 * tile + k64` in r128 against `g = 2 * tile + half` today, both ascending 0..k/64, with the same operand words for each `g` (code bytes `g*32..+32` of the same rows, scale word `g` of the same rows). Column order inside a K64 stays `columns!` 0..8 (:34-44). Other accumulators' MMAs do not feed into a given accumulator, so results are bit-identical, the same argument as the t32 r128 (nvfp4-small-r128-20261102.md:7-8).

Edit list:

1. `kernels/nvptx/nvfp4_a4_swiglu/staging.rs:10-13`: extend the import to `activation_scale_offset, commit, copy, copy_weight_scales, r128_activation_scale_offset, r128_weight_code_offset, r128_weight_scale_offset, weight_code_offset, weight_scale_offset` and add `use crate::nvfp4_linear::swizzled_scale_offset;`.
2. `staging.rs:113` (append after `issue_by`):
```rust
/// Publish K256 tile `tile` into the r128 stage at `base`: NInfer `nvfp4_a4_mma.cuh`
/// `stage_nvfp4_a4_activation` plus `stage_nvfp4_a4_weight` for a paired `RowPolicy`
/// (`kContiguous == false`, :140-160): 128-byte code rows with chunk XOR `row & 7`, one
/// 16-byte activation-scale copy per row, and one 4-byte weight-scale copy per (row, k64)
/// into row-major `[row][k64]` words; then one commit group.
///
/// # Safety
/// As `issue_by::<256, true>` for one K256 tile (`tile < k / 256`), with `sa` and its row
/// stride 16-byte aligned and an `r128_stage_bytes(tokens)` window at `base`.
pub(super) unsafe fn issue_r128(p: Inputs, tokens: u32, [tile, thread, base]: [u32; 3]) {
    let activation_chunks = tokens * 8;
    let mut task = thread;
    while task < activation_chunks + 1024 {
        let activation = task < activation_chunks;
        let local = if activation { task } else { task - activation_chunks };
        let row = local / 8;
        let segment = local % 8;
        let (up, channel) = weight_row(row, p.channel);
        let global_row = if activation { p.row + row } else { channel };
        let valid = !activation || global_row < p.m;
        let source_base = if activation { p.a } else if up { p.w[1] } else { p.w[0] };
        let source = if valid {
            // SAFETY: Admitted full N/K tiles and the M guard bound this 16B chunk.
            unsafe { source_base.add((global_row * (p.k / 2) + tile * 128 + segment * 16) as usize) }
        } else { source_base };
        let destination = base + if activation { 0 } else { r128_weight_code_offset(tokens) }
            + row * 128 + (segment ^ (row & 7)) * 16;
        // SAFETY: The XOR permutes each row's eight aligned, uniquely owned chunks.
        unsafe { copy::<16>(destination, source, valid) };
        task += 256;
    }
    let mut task = thread;
    while task < tokens + 512 {
        if task < tokens {
            let global_row = p.row + task;
            let valid = global_row < p.m;
            let source = if valid {
                // SAFETY: A 16-byte-aligned row stride (k % 256 == 0) and tile give an aligned span.
                unsafe { p.sa.add((global_row * (p.k / 16) + tile * 16) as usize) }
            } else { p.sa };
            // SAFETY: Each producer owns one disjoint aligned 16-byte slot.
            unsafe { copy::<16>(base + r128_activation_scale_offset(tokens) + task * 16, source, valid) };
        } else {
            // NInfer's task order: row-outer, K64-inner (nvfp4_a4_mma.cuh:143-144).
            let t = task - tokens;
            let (row, k64) = (t / 4, t % 4);
            let (up, channel) = weight_row(row, p.channel);
            let scales = if up { p.sw[1] } else { p.sw[0] };
            let source = swizzled_scale_offset(channel as usize, (tile * 4 + k64) as usize * 4, p.k as usize);
            let destination = base + r128_weight_scale_offset(tokens) + row * 16 + k64 * 4;
            // SAFETY: `channel + 64 <= channels` bounds the swizzled word; each task owns its slot.
            unsafe { copy::<4>(destination, scales.add(source), true) };
        }
        task += 256;
    }
    commit();
}
```
   `swizzled_scale_offset(row, group, k)` (nvfp4_linear.rs:75-80) with `group = (tile*4 + k64) * 4` gives exactly NInfer's `(persistent_tile * (k/64) + global_k64) * 512 + row_mod32 * 16 + row_quartile * 4`. The W-scale region stays 128 x 16 = 2,048 B, so `r128_stage_bytes` is unchanged.
3. `kernels/nvptx/nvfp4_a4_prefill.rs:176-186`: rename the body to `weight_ldm_r128_layout_for<const TOKENS: u32, const QUARTILES: bool>` with
```rust
    let slot = if QUARTILES {
        staging::weight_scale_quartile_offset(column, k64)
    } else {
        column * 16 + k64 * 4
    };
    let scale = word(address + staging::r128_weight_scale_offset(TOKENS) + slot);
```
   and keep `weight_ldm_r128_for::<TOKENS>` as the `true` wrapper, the same shape as `weight_ldm_for`/`weight_ldm_layout_for` (:132-156). Doc the false arm as NInfer :257-260 (`kK64PerStage = 4`). `activation_ldm_r128_for` (:162-171) and `code_address_r128` (:51-53) are reused as is.
4. `kernels/nvptx/nvfp4_a4_swiglu.rs:11-15`: add `activation_ldm_r128_for, weight_ldm_r128_layout_for` to the import.
5. `nvfp4_a4_swiglu.rs:30` (after the T128 assert):
```rust
/// Dynamic shared bytes of the 128-token r128 entry: two NInfer-layout K256 stages
/// (`Nvfp4A4MmaSchedule<128, 128, 256, ..>` `kStagingBytes`, two stages).
pub const SHARED_BYTES_T128_R128: u32 = 2 * base::r128_stage_bytes(128);
const _: () = assert!(SHARED_BYTES_T128_R128 == 73_728
    && 128 * 72 * 2 <= SHARED_BYTES_T128_R128 && SHARED_BYTES_T128_R128 <= 99 * 1024);
```
6. `nvfp4_a4_swiglu.rs:91` (after `half_ldm`): r128 twins of `column_ldm`/`half_ldm` (:69-91), K64 index in place of half:
```rust
macro_rules! column_r128 {
    ($acc:ident, $a:ident, $base:ident, $cb:ident, $lane:ident, $k64:ident, $c:literal) => {
        let w = weight_ldm_r128_layout_for::<TOKENS, false>($base, [$cb + $c * 8, $lane, $k64]);
        $acc[0][$c] = accumulate_loaded_for($a[0], w, $acc[0][$c]);
        $acc[1][$c] = accumulate_loaded_for($a[1], w, $acc[1][$c]);
        if ROWS > 2 {
            $acc[2][$c] = accumulate_loaded_for($a[2], w, $acc[2][$c]);
            $acc[3][$c] = accumulate_loaded_for($a[3], w, $acc[3][$c]);
        }
    };
}
macro_rules! k64_r128 {
    ($acc:ident, $base:ident, $rb:ident, $cb:ident, $lane:ident, $k64:ident) => {
        let a0 = activation_ldm_r128_for::<TOKENS>($base, [$rb, $lane, $k64]);
        let a1 = activation_ldm_r128_for::<TOKENS>($base, [$rb + 16, $lane, $k64]);
        let (a2, a3) = if ROWS > 2 {
            (activation_ldm_r128_for::<TOKENS>($base, [$rb + 32, $lane, $k64]),
                activation_ldm_r128_for::<TOKENS>($base, [$rb + 48, $lane, $k64]))
        } else { (a0, a1) };
        let a = [a0, a1, a2, a3];
        columns!(column_r128, $acc, a, $base, $cb, $lane, $k64);
    };
}
```
7. `nvfp4_a4_swiglu.rs:193` (after `run_with`): `run_r128<const TOKENS: u32, const ROWS: usize>` copying `run_with` (:141-193) with these substitutions: `let stage = base::r128_stage_bytes(TOKENS);` for :145; `staging::issue_r128(inputs, TOKENS, [0, thread, shared])` and `[1, thread, shared + stage]` for :154-158 (two stages, k >= 512); `for tile in 0..inputs.k / 256 { base::wait_by::<1>(); let b = shared + (tile % 2) * stage; for k64 in 0..4 { k64_r128!(acc, b, rb, cb, lane, k64); } base::barrier(); if tile + 2 < inputs.k / 256 { unsafe { staging::issue_r128(inputs, TOKENS, [tile + 2, thread, b]) }; } else { base::commit(); } }` for :159-182; `base::drain()` and the epilogue :183-192 verbatim. `rb`, `cb`, `rm` (:148-151) unchanged. Mirror of `mainloop_r128` (nvfp4_a4_small.rs:221-250).
8. `nvfp4_a4_swiglu.rs:360` (append): entry `nvfp4_a4_swiglu_prefill_t128ldm_r128`, copy of :343-360 with guard `k < 512` in place of `k < 384` (:350), doc "dynamic shared 73,728 bytes (`SHARED_BYTES_T128_R128`), `k % 256 == 0 && k >= 512`, `sa` 16-byte aligned", and `run_r128::<128, 2>(inputs, epilogue, [thread, shared])` for :359.
9. Host `src/kernels/cuda/stream_forward/nvfp4_a4_tile.rs`: new env, separate from `SMALL_R128` so a 106-row A/B isolates gate/up from the down-route t32 r128 (both run at 106 rows):
   - after :52: `const SWIGLU_R128_ENV: &str = "MESH_SPECIALIZE_NVFP4_SWIGLU_T128_R128"; const SWIGLU_T128_LDM_R128: &str = "nvfp4_a4_swiglu_prefill_t128ldm_r128"; const SHARED_T128_R128: u32 = 73_728;` with a doc "opt-in, requires `SWIGLU_LDM_ENV`".
   - after :271: `swiglu_r128_enabled()` / `parse_swiglu_r128()` cloned from :186-205 (default off).
   - :333: add `pub(super) swiglu_ldm_shared: u32,` beside `swiglu_ldm`.
   - :341-348: give the `load` closure a `shared: u32` parameter (callers at :385-387, :394-395 pass `SHARED_BYTES_T128`), or add a sibling `load_with`.
   - :394: `swiglu_ldm: if swiglu_r128_enabled()? { load(swiglu && swiglu_ldm_enabled()?, SWIGLU_T128_LDM_R128, SHARED_T128_R128)? } else { load(swiglu && swiglu_ldm_enabled()?, SWIGLU_T128_LDM, SHARED_BYTES_T128)? }`, plus `swiglu_ldm_shared: if r128 { SHARED_T128_R128 } else { SHARED_BYTES_T128 }`.
   - tests :470-475 pattern: add `swiglu_r128_defaults_off`.
10. `src/kernels/cuda/stream_forward/nvfp4_swiglu_prefill.rs:156-166`: the t128 arm returns `(function, 128, SHARED_BYTES_T128)` for every variant; change the `(Some(ldm), _)` arm to yield `tile.swiglu_ldm_shared` (restructure the inner match to produce `(function, shared)`), leaving w16 and plain t128 on `SHARED_BYTES_T128`. `ops.rs:641` is the prefill kernel and is unaffected.
11. `KNOWLEDGE/asm-inventory.md:477` area: new row (no new PTX opcodes: `cp.async` 16/4 B, `ldmatrix.x4/x2`, `ld.shared.b32`, `mma_nvfp4`, `cp.async.wait_group 1`; reference NInfer 2c94555b `nvfp4_a4_mma.cuh` :140-160 and :257-260 for the paired scale path). New finding `nvfp4-swiglu-r128-<date>.md` with the 106-row ncu (`inputs/gateup106-ncu-*.sh` pattern) and A/B at 106/192/512 rows.

Registers (B): t128ldm is 136 (nvfp4-swiglu-t128-w16-20261101.md:51-56). Live set per K64 is unchanged (2 A fragments, 1 W fragment, 64 accumulators), so expect ~136, must stay <= 168 (0 spill). Anything above 128 is already 1 CTA/SM by registers (256 x 136 = 34,816 of 65,536), and 73,728 B shared also gives 1 CTA/SM, so occupancy is unchanged either way.

## Implementation (2026-11-02)

Implemented as designed with one change: `issue_r128` lives in `nvfp4_a4_swiglu/staging_r128.rs` (a gate/up-only
module) because `nvfp4_a4_small` also includes `nvfp4_a4_swiglu/staging.rs` and would warn about dead code. Host
switch `MESH_SPECIALIZE_NVFP4_SWIGLU_T128_R128=on` (default off); `Kernels::swiglu_ldm_shared` carries 73,728 B to the
launch. ptxas 13.4: 184 registers uncapped (t128ldm: 130), 168 at the cap with 0 spill; at >= 130 registers the
tile already runs one CTA per SM, so the cap does not change occupancy. If the A/B is short of the target, the first
register lever is computing the per-K64 B swizzle term once outside the column loop.

## A/B (e0919db8a6)

`inputs/swiglu-r128-ab.sh` (REV=e0919db8a6), evidence `/data/parity4-evidence-20261025/swiglu-r128-e0919db8a6`, BF16
KV, 3 alternating pairs, last of 3 repetitions, `MESH_SPECIALIZE_NVFP4_SWIGLU_T128_R128=on` vs `off` (down-tile r128
off in both arms at that revision): prefill 0.9752 (0.9745-0.9767) at 106 rows, 0.9838 (0.9824-0.9839) at 192 rows,
IDs 6/6, every pair faster. Smaller than the down-tile gain; the 184-register body (capped at 168) is the first
suspect. Sanitizers: `inputs/swiglu-r128-san.sh` (106 rows, `kns=swiglu_prefill_t128ldm_r128`).
Sanitizers (`inputs/swiglu-r128-san.sh`, `swiglu-r128-san-e0919db8a6`, `kns=swiglu_prefill_t128ldm_r128`, 106 rows):
memcheck 0, synccheck 0, racecheck 0 hazards, 112 launches. FP8 KV A/B: `inputs/swiglu-r128-fp8.sh`.
FP8 KV A/B (`inputs/swiglu-r128-fp8.sh`, `swiglu-r128-fp8-e0919db8a6`, 5 alternating pairs, 256 outputs, last of 3
repetitions): prefill 0.9787 (0.9782-0.9790) at 106 rows and 0.9865 (0.9856-0.9874) at 192 rows, IDs 10/10, every
pair faster.

## Promotion

`MESH_SPECIALIZE_NVFP4_SWIGLU_T128_R128` defaults to `on` (`off` is the explicit control). Gates: fmt, clippy
-D warnings, 1885 tests.

## ncu at 106 rows (f93374cf2b, `inputs/gateup106-ncu-r128.sh`, `gateup106-ncu-r128-f93374cf2b`)

Matched against the saved NInfer M128N128 report (`gateup106-ncu-1f82282559/ninfer-raw.csv`), 8 launches each, ncu clocks:

| Metric | Ours t128ldm_r128 | NInfer M128N128 |
|---|---|---|
| Duration | 122.5 us | 105.8 us |
| Instructions | 28.84 M | 20.15 M |
| Shared bank conflicts | 0.55 M | 0.72 M |
| Registers / threads | 184 / 256 | 124 / 512 |
| Warps active | 16.7 % | 33.4 % |
| Issue active | 24.5 % | 20.1 % |
| DRAM read | 100.6 MB | 100.6 MB |

Bank conflicts are now below NInfer's. The remaining differences are 1.43x the instructions and half the resident warps
(8 warps of 32 tokens x 64 W rows, 64 accumulators each, against NInfer's 16 warps of 32 x 32). The earlier 16-warp
experiment (nvfp4-swiglu-t128-w16-20261101) was on the pre-r128 layout and was neutral; the r128 layout plus NInfer's
4 x 4 warp grid is untested. The SASS opcode export failed (column name), so the instruction excess is not yet split.

SASS opcode mix per launch (same reports; ours 16 kernel blocks / 2, NInfer 32 / 2; NInfer's SASS exported from the
saved `ninfer.ncu-rep`):

| Opcode | Ours | NInfer |
|---|---|---|
| total | 28.84 M | 18.05 M |
| IADD | 4.36 M | 2.24 M |
| OMMA | 2.79 M | 2.09 M |
| IMAD | 2.77 M | 1.28 M |
| LOP3 | 2.76 M | 1.01 M |
| LDS | 1.81 M | 2.42 M |
| LDSM | 1.74 M | 1.91 M |
| MOV | 1.71 M | 0.82 M |
| LDC | 1.58 M | (not in top 14) |
| ISETP | 1.43 M | 0.67 M |
| SHF | 1.29 M | - |
| BRA | 1.03 M | 0.69 M |

OMMA differs (2.79 vs 2.09 M) only because ncu counts warp-level MMAs: our 8 warps each issue twice NInfer's per-warp
count over the same work; per CTA it is equal. The excess is integer address arithmetic (IADD/IMAD/LOP3/SHF/ISETP/SEL,
~+6 M) and constant-bank parameter reloads: 68 LDC sites execute 1.75 M per launch, the hottest four (313,344 each:
`c[0x0][0x380]`, `0x390`, `0x3a0`, `0x3b8`, i.e. the weight/scale pointer and K parameters) sit inside the staging
loop, so `issue_r128` reloads its kernel parameters on every task iteration. Next levers, independent of the 16-warp
question: hoist the `Inputs` pointers and per-thread task constants out of the staging loops (copy them to locals the
compiler keeps in registers), and strength-reduce the per-task `/ 8`, `% 8`, `weight_row` arithmetic.

## Staging restructure (2026-11-02)

`staging_r128::issue_r128`: each of the 256 threads keeps one chunk column (`thread % 8`) and walks rows
`thread / 8 + 32 i`, so segment, chunk XOR and K-tile byte column are per-thread constants; weight scales walk rows
`thread / 4 + 64 i` with a per-thread K64 index. Same chunks and destinations, so bit-identical. ptxas 184 registers,
0 spill; NVPTX warnings unchanged; gates fmt, clippy -D warnings, 1885 tests. A/B and ncu pending.

Staging restructure result (2b88f11a87 vs f93374cf2b, `inputs/stg-ab.sh`, `stg-ab-2b88f11a87`, 3 pairs, last of 3
repetitions): prefill 0.9987 (0.9822-0.9999) at 106 rows, 0.9957 (0.9945-0.9960) at 192 rows, IDs 6/6, no pair slower.
ncu at 106 rows (`inputs/gateup106-ncu-r128b.sh`, `gateup106-ncu-r128-2b88f11a87`): 121.4 us (was 122.5),
**20.25 M instructions (was 28.84 M; NInfer 20.15 M)**, 184 registers, 16.7 % warps active. The instruction excess is
gone but the duration barely moved: the remaining 15 % is occupancy (8 warps vs 16), which the w16 candidate
(1cfb6ab621) addresses. The restructure is kept as the default (it is the default code path; not slower anywhere).
