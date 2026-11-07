# NVFP4 gate/up SwiGLU: static-K NInfer schedule candidate (2026-11-07)

Status: **Qualified for correctness, neutral on speed; stays default off.** In flag-batch-galaxy-20261107-v5 (Carrack RTX 5090)
ptxas uses 130 registers uncapped and 128 at runtime, with 0 spill. `nvfp4-swiglu-ninfer-check` is bit-identical to the default and
clean under memcheck, synccheck and racecheck. In 7 alternating pairs per cell, all token-identical, the prefill median against base is
about 1.000 at 106 rows and 0.998 at 192: no measurable gain.

Target: the 106-token prefill gate/up. Ours `nvfp4_a4_swiglu_prefill_t128ldm_r128_w16` runs 78.0 us per launch (x56 = 4,367 us).
NInfer 2c94555b's `nvfp4_a4_mma_kernel<Nvfp4ScheduleInstance<Nvfp4A4MmaSchedule<128,128,256,4,4,2,1,cg,cg>,5120,0,false>,
false, SwiGluTokenMajorMmaEpilogue, ..>` runs 73.7 us (4,126 us). Same grid (272) and the same 512 threads in both.

## Schedule diff (NInfer `nvfp4_schedule.cuh`, `nvfp4_a4_mma.cuh`, `swiglu/nvfp4/shapes/n34816_k5120/a4.cu`)

| Dimension | NInfer M128N128 (gate/up, <256 tokens) | Ours `t128ldm_r128_w16` | Same? |
|---|---|---|---|
| Tile tokens x W rows x K | 128 x 128 (64 channels, paired) x 256 | 128 x 128 (64 channels) x 256 | yes |
| Warps, threads | 4 x 4 = 16, 512; warp tile 32 tok x 32 rows | 4 x 4, 512; 32 x 32 (16 gate + 16 up) | yes |
| Stages, wait | 2, `cp_wait<1>` + `__syncthreads`, refill after the 2nd barrier | 2, `wait_group 1` + `bar.sync`, refill after barrier | yes |
| Min blocks / regs | `__launch_bounds__(512, 1)`; 124 regs | `.maxntid 512` + `.maxnreg 128`; 128 regs | ~yes |
| **K** | **compile-time 5120** (`kStaticK`, `kKTiles = 20`, constant `k/2`, `k/64` strides) | runtime `k` | **no** |
| Load path at 106 tokens | cp.async (TMA only at >= 256 tokens) | cp.async (TMA >= 256 rows) | yes |
| Code copies | 16 B `cp.async.cg` (`ActivationCache = WeightCache = cg`), zfill for tail tokens | 16 B `.cg`, zfill | yes (since a124d96902) |
| Scale copies | A: 16 B `.ca` per token; W: 4 B `.ca` per (row, k64) from M128x4 | same | yes |
| Copy order within a stage | A codes, A scales, W codes, W scales | A codes, W codes, A scales, W scales | order only |
| Swizzle | 16 B chunk XOR `row & 7`, 128 B rows | same | yes |
| Shared | 2 x 256 x 144 = 73,728 B | 73,728 B | yes |
| Fragment order per K64 | all A (2) and W (4) fragments, then 8 MMAs | A (2), then per W group load + 2 MMAs | interleave only |
| Epilogue | `acc *= alpha`, `silu` via `expf`, BF16 RN, smem stride 72, 16 B stores | `mul.rn` factor, `silu` via `ex2.approx`, BF16 RNE, stride 72, 16 B stores | silu differs |

The likely explanations for the remaining 5.8% are three:
1. Static K. It is the only schedule parameter that differs, and the nsys instance name shows it (`..,5120,0,false>`).
2. The A-scales-before-W-codes copy order.
3. The `silu` arithmetic.

Two of these are excluded or already measured:
- The fragment hoist was rejected on the down tile (`nvfp4-small-r128-20261102.md`, r128h slower at 32 and 106 rows).
- NInfer's `expf` is different arithmetic (CHANGED, not EXACT), about 1.7% of instructions (`nvfp4-swiglu-r128-w16-design-20261102.md`).

Instruction-trimming changes have moved prefill by about 0.1% (regroup, lane XOR, branch-free staging), so the expected gain from static K alone is small, about 0-2% per launch.

## Candidate

`MESH_SPECIALIZE_NVFP4_SWIGLU_NINFER=on` (default `off`) loads the 16-warp r128 slot as
`nvfp4_a4_swiglu_prefill_t128ldm_r128_w16_k5120` (`kernels/nvptx/nvfp4_a4_swiglu/ninfer.rs`). It differs from the default in two ways:
- K is the constant 5,120.
- The K256 loop is unrolled by its two stages, so each half reads a fixed slot.

Everything else is the default's: `issue_r128_by::<512>`, the `k64_w16!` macro, the commit/wait/barrier sequence (empty tail groups included) and the epilogue. It is selected only where the default w16 slot is (`nvfp4_a4_tile::resolve`, requires `..._T128_R128{,_W16}` on). It launches only where `Schedule::admits` holds (width 5,120, 9..=2048 rows). The entry returns without writing for any other K. Launch bounds are the w16 budget (`ptx_launch_bounds/nvfp4_swiglu_w16.rs`).

Bit identity: each accumulator receives one MMA per K64 block `4 * tile + k64`, tiles 0..20 ascending, with the same operand words, scale words and MMA instruction as the default. Unrolling changes only which code holds `tile % 2`.

## Local evidence

- NVPTX: `RUSTFLAGS=-Ctarget-cpu=sm_120a cargo +nightly-2026-09-25 build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml
  --target nvptx64-nvidia-cuda -Zbuild-std=core --release`, exit 0, the same 7 pre-existing warnings. Base and candidate PTX were split per entry.
  Once crate-hash symbol names, basic-block label numbers and local-depot numbers are normalized, all 340 existing entries are identical, including the default `..._t128ldm_r128_w16`. The only addition is the `_k5120` entry, which has 64 MMAs and 48 ldmatrix (two tiles per loop iteration), 0 `div`/`rem` and no `.local`.
- No ptxas locally, so registers and spills are unmeasured.

## Gate on Carrack

1. ptxas registers <= 128 and 0 spill.
2. `xtask specialize nvfp4-swiglu-ninfer-check` all_passed. It covers rows 1, 64, 65, 106, 128, 129, 192, 512 and 2048, bitwise against the default, with distinct poisons, guard bands, a foreign-K no-write case and launch bounds.
3. Sanitizers at 106 rows.
4. Alternating A/B at 106 and 192 rows.
