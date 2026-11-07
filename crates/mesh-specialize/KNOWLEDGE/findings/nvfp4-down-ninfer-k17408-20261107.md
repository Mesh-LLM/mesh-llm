# Static-K NVFP4 down tile (`t32ldm_r128_k17408`), 2026-11-07

Status: **Qualified for correctness, neutral on speed; stays default off.** Bit-identical and sanitizer-clean on Carrack
(flag-batch-galaxy-20261107-v5 and -v8). The prefill median against base is 0.999-1.000 at every measured length (GPU results
below).

Target: MLP down linear-add at short prompts, N = 5120, K = 17,408. At 106 tokens (Carrack RTX 5090, Qwen3.6-27B NVFP4,
nsys) ours is `nvfp4_a4_linear_add_prefill_t32ldm_r128`, grid 40x4, 256 threads, 48.3 us x 56 = 2704 us. NInfer 2c94555b
is `nvfp4_a4_mma_kernel<Nvfp4ScheduleInstance<Nvfp4A4MmaSchedule<32,128,256,2,4,2,1,cg,cg>,17408>>`, same grid and block,
42.7 us x 56 = 2393 us. The gap is about 311 us per forward (13% per launch), the largest single per-launch gap.

## Diff, ours vs NInfer

NInfer source: `src/ops/linear/kernels/nvfp4/{nvfp4_schedule.cuh:94-127,nvfp4_a4_mma.cuh}`; dispatch
`src/ops/linear/add/nvfp4/shapes/n5120_k17408.cu` (65..128 tokens -> M32N128).

| Dimension | NInfer | Ours (`t32ldm_r128`) | Same? |
|---|---|---|---|
| Tile tokens x rows x K | 32 x 128 x 256 | 32 x 128 x 256 | yes |
| Warps | WarpsTokens 2 x WarpsRows 4 = 8, 16 tokens x 32 rows per warp | `position`: warp/4 token group, warp%4 column group | yes |
| Stages | 2, `cp_wait<1>` + `__syncthreads`, refill the consumed slot, empty tail commit | `wait_by::<1>`, same refill and commit | yes |
| Min blocks per SM | 1 (`__launch_bounds__(256, 1)`) | no bounds; 72 registers (ptxas 13.4) | about the same (one CTA per SM at grid 160) |
| Cache operators | `Cache::cg` weight and activation (16-byte codes); scales `.ca` | `copy_cg16` codes, `.ca` scales | yes |
| grid.y = 4 | `div_up(count, 32)` token tiles; no K split | `ceil(rows / 32)` | yes; one accumulator per output over all of K |
| Shared layout | 128-byte code rows, chunk XOR `row & 7`, 16-byte activation/weight scale copies | `issue_r128` | yes |
| Operand loads | `ldmatrix_x4` A, `ldmatrix_x2` B, unconditional scale words | r128 readers | yes |
| Epilogue | `acc * alpha`, `+ residual`, BF16 RN, staged through shared, 16-byte stores | `mul.rn`, `add.rn`, one BF16 RNE, stride-136 staging | yes |
| **K** | **compile-time 17,408** (`kStaticK`, `kKTiles = 68`) | **runtime `k`** (`tiles = k / 256`, `row_bytes = k / 2`) | **no** |
| **Tile loop** | constant trip count, `#pragma unroll` prologue | runtime loop, runtime `tile % 2` slot | **no** |

Already matched before this change (findings/nvfp4-small-r128-20261102.md): instruction count (16.39 M vs 16.33 M),
occupancy, DRAM bytes. The remaining measured difference is stalls: short_scoreboard 1.82 vs 0.28 and barrier 1.11 vs
0.50 per issue-active. Compile-time K is the one structural difference left in source.

## Candidate

Entry `nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408` (`kernels/nvptx/nvfp4_a4_down_ninfer.rs`): K is the constant
17,408 (68 K256 tiles), and the tile loop is unrolled by its two stages, so even tiles read slot 0 and odd tiles slot 1
as fixed addresses. It reuses `staging::issue_r128`, `activation_ldm_r128_for`, `weight_ldm_r128_for`,
`accumulate_loaded_for` and `nvfp4_a4_linear_add/epilogue.rs` unchanged. Accumulators are passed by value and the
epilogue uses literal indices (a first version passed `&mut [Acc; 4]` and iterated with `enumerate`, which spilled the
four accumulators to a 64-byte `.local` depot). A launch with `k != 17408` returns without writing. Grid, block and
shared memory (46,080 B) are those of `t32ldm_r128`.

Bit identity: each accumulator receives K64 blocks `4 * tile + k64` ascending (tile 0..68, then k64 0..4, then W groups
0..4 in `group_r128!` order); MMA instruction, operand words, scale words and lane mappings are unchanged; the
issue/commit/wait/barrier sequence is unchanged, and only the computation of the slot address differs, not its
contents; the epilogue is shared source. NInfer has no K split here, so there is no summation-order difference to
reconcile.

## Selector

`MESH_SPECIALIZE_NVFP4_DOWN_NINFER` (`src/kernels/cuda/stream_forward/nvfp4_linear_add_prefill.rs`, applied in
`nvfp4_a4_tile.rs::resolve`): unset or `off` (default), `on`, anything else is an error. With `on`, it replaces the t32 r128
linear-add slot only, so it applies where `t32ldm_r128` would run (small ldm and r128 on): prefill of 32 rows or fewer
and the 65..255-row down route. The t64 slot and every other route are unchanged. It errors with
`MESH_SPECIALIZE_NVFP4_SMALL_R128_HOIST=on`. Every launch on this path has K = 17,408 and N = 5120 (`Schedule::admits`).

## Check

`xtask specialize nvfp4-down-ninfer-check --ptx P --device D --output F`
(`src/kernels/cuda/nvfp4_down_ninfer_trial.rs`): candidate vs default `t32ldm_r128`, BF16 bitwise on every output word
at N = 5120, K = 17,408, with rows {1, 31, 32, 33, 64, 106, 128, 129, 192, 512, 2048} as distinct residual/output
buffers (production: `post_sum` -> `hidden`), plus in-place `residual == out` at 33, 106 and 2048. It requires
256-byte poisoned guard bands on output and residual to stay intact, a distinct residual to stay untouched, every word
to be written and finite, and 0 candidate local bytes; it reports both entries' resources. Not run.

## Local evidence (macOS, 2026-11-07)

- `cargo check -p mesh-specialize --all-targets` and `cargo check -p xtask`: exit 0. The Linux-gated `cuda/` modules
  (selector, trial) are not compiled on macOS; their type-check and tests are unverified.
- NVPTX: `env RUSTFLAGS=-Ctarget-cpu=sm_120a CARGO_TARGET_DIR=<tmp>/nvptx-down-ninfer cargo +nightly-2026-09-25 build
  --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml --target nvptx64-nvidia-cuda -Zbuild-std=core
  --release`: exit 0. Emitted PTX of the entry: 0 `.local`, 32 `mma.sync`, 40 `ldmatrix`, 22 `cp.async`, 5 `bar.sync`,
  `%r<594>` virtual registers (default `t32ldm_r128`: 0 `.local`, 16, 20, 16, 3, `%r<484>`). The doubled counts are
  the two-slot unroll.
- No ptxas (not installed locally): registers and spills are unmeasured. Gate on Carrack:
  `bash inputs/ptx-regs.sh nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408 255`; reject any local bytes.

## Expected gain

Upper bound about 5.6 us per launch (48.3 -> 42.7), about 311 us per 106-token prefill, if compile-time K is the
whole remaining difference; that is unproven. Earlier source-level changes to this tile measured 0.99-1.00, so a few
percent per launch is the realistic expectation.

## Prior losers (not repeated)

| Candidate | Result | Finding |
|---|---|---|
| K256 two-sub-stage | 0.9865 at 106, not promoted | nvfp4-small-k256-20261102.md |
| Hoisted operands `r128h` | 1.0131 / 1.0015, rejected | nvfp4-small-r128-20261102.md |
| Lane-constant chunk XOR | 1.0010, reverted | nvfp4-small-r128-20261102.md |
| Branch-free staging | 0.9995, neutral | nvfp4-small-r128-20261102.md |
| ws2 producer warp (TMA down) | 1.0004 / 1.0068 | nvfp4-down-ws2-20261101.md |
| Fragment prefetch `_pf` | 0.9985-0.9995, token-identical, too small | nvfp4-r128-prefetch-qualification-20261107.md |

The three-stage r128 (`.omo/notes/nvfp4-short-down-pipeline-analysis-20261106.md`) is designed but not built; it is the
other unmeasured lever.

## Next gates

ptxas registers and spills on Carrack; `nvfp4-down-ninfer-check` (all cases bitwise); compute-sanitizer memcheck,
synccheck and racecheck at 32 and 106 rows with `--kernel-name kns=t32ldm_r128_k17408`; ncu at 106 rows against
`down106-ncu-r128-65600fd3ec`; seven-pair prefill A/B at 106, 192 and 512 (control) tokens, BF16 and FP8 KV.


## Launch bounds and `_ua` operand pipeline (2026-11-07, later)

Status: **Qualified for correctness, neutral on speed.** In flag-batch-galaxy-20261107-v8, `nvfp4-down-ninfer-check` (the bounded
`_k17408` and `_ua`) passed 10 of 10 plain runs and was clean under memcheck, synccheck and racecheck. The `downlb` arm in 7
alternating, token-identical pairs per cell gave prefill medians of 0.9996 at bf16/106, 0.9996 at bf16/512, 1.0001 at fp8/106 and 1.0003 at fp8/512.
The NInfer load distance that the launch bounds restore does not shorten end-to-end prefill.

Why the earlier candidate measured 0.9994: according to an outside SASS analysis of `_k17408`, it already gets
NInfer's addressing (no vector integer ops between the two barriers, `[Rlane + imm]` LDSM forms). Its fault is
scheduling: ptxas placed each load right before its MMA (median LDSM-to-OMMA distance 1, against 12 for NInfer and 6 for
the default; highest loop register R52). With only `.maxntid 256, 1, 1` and `.minnctapersm 1` injected by hand into
its PTX header, ptxas gave a median distance of 11 (min 5, mean 10.8) at 77 registers and 0 spill. Those numbers come
from the operator's run, not from this host.

### (A) Launch bounds for `_k17408` (the deliverable)

`src/kernels/ptx_launch_bounds/nvfp4_down_ninfer.rs` gives `nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408` (and
`_ua`) NInfer's `__launch_bounds__(256, 1)` as `.maxntid 256, 1, 1` / `.minnctapersm 1`. It is chained last in
`ptx_diagnostics::prepare_ptx` (`TRANSFORM_VERSION` `...-swigluw16-downua-v1`), so `Module::load` applies it at runtime.
The default `t32ldm_r128` is not bounded. A conflicting existing header is an error, and reapplying the transform
changes nothing. Device code is unchanged, so output bits are unchanged.
`nvfp4-down-ninfer-check` now reports, for each candidate, `launch_bounds.{applied,expected,matches}`, and reports the
default's header, as the SwiGLU check does. A candidate fails the check unless its applied header matches.

### (B) `_ua` entry (kept, not expanded)

`kernels/nvptx/nvfp4_a4_down_ninfer/uniform_address.rs::nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408_ua`, selector
`MESH_SPECIALIZE_NVFP4_DOWN_NINFER=ua` (`on` = `_k17408`, `off`/unset = default). Per-thread bases are formed once:
four A-code and four W-code registers (one per K64), one A-scale and one W-scale register. Every operand load is
`[base + const]`, with the constant a `const` asm operand (slot `* 23040`, region, `1024 * group`, `512 * k64 + 128 *
group`, `4 * k64`). The chunk XOR does not fold into one register: `(2k + h) ^ r = 2(k ^ (r >> 1)) + (h ^ (r & 1))`,
and `k ^ q` has a per-lane sign, so it stays as a per-K64 register table. The W group term is additive because `row & 7`
does not depend on the group. In-tile pipeline: the operands of step `k + 1` are loaded before step `k`'s four MMAs,
and loads never cross the stage barrier. MMA order, operand words, K64 order, staging (`issue_r128`, unchanged; the
refill rework was dropped), wait/barrier/commit and epilogue are unchanged. A Python model checked all 256 threads x
2 slots x 4 K64 x 4 groups: the shared addresses match the default formulas exactly (0 mismatches).

Emitted PTX (`nightly-2026-09-25`, sm_120a, same build command as above):

| Entry | `.local` | mma | ldmatrix | ld.shared | cp.async | bar | `%r` | shared loads `[reg+nonzero imm]` |
|---|---|---|---|---|---|---|---|---|
| `t32ldm_r128` (default) | 0 | 16 | 20 | 21 | 16 | 3 | 484 | 0 / 41 |
| `_k17408` | 0 | 32 | 40 | 41 | 22 | 5 | 594 | 0 / 81 |
| `_ua` | 0 | 32 | 40 | 41 | 22 | 5 | 500 | 76 / 81 |

The 5 loads left over: the four slot-0 K64 A loads (`[%rN+0]`; each is a distinct per-K64 base) and the epilogue
`ld.shared.v4`. PTX order per tile in `_ua`: `B (L S){10} MMMM (L S){5} MMMM (L S){5} MMMM MMMM B` (L = ldmatrix,
S = ld.shared, M = mma), so step `k + 1`'s operands come before step `k`'s MMAs. ptxas may reorder this. SASS distance,
registers and spills are unmeasured here.

Local gates: `cargo check -p mesh-specialize --all-targets`, `cargo clippy -p mesh-specialize --all-targets --target
x86_64-unknown-linux-gnu -- -D warnings`, `cargo test -p mesh-specialize --lib -- ptx_launch_bounds ptx_diagnostics
nvfp4_down_ninfer nvfp4_linear_add_prefill` (16 passed), and the NVPTX release build: all exit 0.

Next gates: on Carrack, `nvfp4-down-ninfer-check` (both candidates bitwise, headers matching); ptxas registers and
LDSM-to-OMMA distance for `_k17408` with the bounds; A/B of `on` vs default at 106, 192 and 512 rows; `ua` only if `on`
leaves a gap.


## Folded-address entry `_k17408_fold` (2026-11-07, later)

Status: **Correct, neutral on speed; stays default off.** `flag-batch-galaxy-20261107-v10` (Carrack RTX 5090): ptxas 78
registers, 0 local; `nvfp4-down-ninfer-check` 10/10 plain runs bit-identical, memcheck/synccheck/racecheck clean. A/B (MTP4,
raw-ids-v2), all pairs token-identical: `fold` 0.9996 at bf16/106, 0.9998 at fp8/106, 1.0000 at bf16/512; `ua` 0.9998 /
1.0000 / 0.9999. Folding the shared addresses removes 94 PTX instructions but does not move prefill, so the remaining
per-launch gap to NInfer on this kernel is not integer address work. The short-prompt prefill gap was instead traced to
GPU clock ramp after idle (`bench-clock-lead-20261107.md`).

Purpose: the v8 GPU result showed that the restored load-to-MMA distance does not shorten prefill, so the remaining
per-launch gap (44.8 us vs NInfer's 42.7 us in steady state, `prefill106-nsys-lbcombo-galaxy-20261107-v2`) was
attributed to integer address work in the K loop. `_fold` reuses `uniform_address.rs` (lane-dependent chunk XORs
computed once before the loop; slot, K64, group and scale offsets as literal `[reg + imm]` asm operands) but keeps
the static-K entry's load/MMA order: per K64 step, A codes and A scale, then for each group W codes, W scale and
its MMA. It does not use `_ua`'s next-K64 operand prefetch. Accumulation order and epilogue are unchanged, so it is
bit-identical by construction. Wiring: `MESH_SPECIALIZE_NVFP4_DOWN_NINFER=fold` (strict), NInfer's
`(256, 1)` launch bounds, and `nvfp4-down-ninfer-check` now covers `_k17408`, `_ua` and `_fold`.

Local PTX (macOS, `nightly-2026-09-25`), whole-entry static counts:

| Entry | Instr | add | or | and | shl | ld.shared/ldmatrix with `+imm` | without | MMA | LDSM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `_k17408` | 815 | 265 | 53 | 31 | 57 | 0 | 81 | 32 | 40 |
| `_k17408_fold` | 721 | 183 | 37 | 28 | 63 | 80 | 1 | 32 | 40 |
| `_k17408_ua` | 721 | 183 | 37 | 28 | 63 | 80 | 1 | 32 | 40 |

`_fold` drops 94 PTX instructions (82 adds, 16 ors) and moves 80 of 81 shared loads to immediate-offset forms. Its
counts equal `_ua`'s: the PTX differs only in load/MMA interleave (`_fold` interleaves L/M per group, `_ua` batches
loads before MMAs). `_ua` measured neutral in v8, which already carries the same address folding, so the most
likely outcome is also neutral; the GPU A/B decides. PTX counts are not SASS, and ptxas may fold some of the
`_k17408` adds itself.
