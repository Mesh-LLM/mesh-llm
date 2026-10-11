# Prefill GEMM register pressure and FP8 `mxf8f6f4` MMA (candidate), 2026-10-11

Status: Default. NVFP4_TMA_LDM=on + FP8_MMA=mxf8f6f4, all token-identical (fc866aa3/f85b8435/eb383a56/dc620de6): pg19-512 8,372 -> 10,431 tok/s (+24.6%), story-128 3,378 -> 3,610 (+6.9%), wiki-2k 9,498 -> 11,650 (+22.6%), pg19-8k 8,686 -> 10,376 (+19.5%). LDM alone +13.3% at 512, mxf8 alone +8.7%. Sanitizers not yet run on the new kernels.

Evidence: KNOWLEDGE/evidence/wave-defaults-20261011/ (Carrack RTX 5090, OUT=256 decode/MTP4, 2 reps prefill/chunked, commit 5bb1bad95).

Targets (Carrack GPU0 vs NInfer d44ab584): A4 TMA SwiGLU 266 vs 168 us at T512, A4
linear+add ~150 vs 106 us at 512 rows, FP8 A8 TMA n=5120 ~114 vs 53 us (~26 of ~61 ms at
512 tokens).

Not repeated (see [ninfer-gap-summary-20261010](ninfer-gap-summary-20261010.md) and
[stream-prefill-tma-ws-20261010](stream-prefill-tma-ws-20261010.md)): 384-thread
warp-specialized A4 (-19%, 168-register cap spills), 288 threads (cannot launch), FP8
tile table, FP8 split-K, A4 M96, 256-token linear+add TMA at 512 rows.

## 1. Register pressure inside the 256-thread design

### Where the registers go (A4 SwiGLU `consume`, 64 tokens x (32 gate + 32 up) per warp)

* Accumulators: `[[ (f32,f32,f32,f32); 8 ]; 4]` = 32 MMA tiles x 4 = 128 registers. Same
  for linear+add (4 token rows x 8 column fragments). The 128-token linear+add keeps 2 x 8
  x 4 = 64.
* Operands live across one `row!`: activation fragment 4 codes + 1 scale, plus per column
  one `ld.shared.b32` pair + scale (3 words) loaded immediately before its MMA.
* Addresses: `accumulate` / `activation` rebuild `swizzled(base, row, byte)` and
  `weight_scale(...)` per MMA (`tile.b`, `tile.sb`, `row_bias`, `region_shift`, `lane`,
  `warp_n`, `who.token` all stay live across the K loop), and the K loop carries `work`
  (4), `maps` (5 x 64-bit = 10), `thread`, `lane`, `k_tile`, `tiles`, barrier
  addresses. ptxas reports 250-255 registers (gap summary), i.e. it hoists address
  chains and fragments into registers up to the cap.

### Changes (opt-in `MESH_SPECIALIZE_NVFP4_TMA_LDM=on|split`, default `off`)

New 256-thread entries, same TMA producer (thread 0), same barriers, same 3-stage layout,
same `SHARED_BYTES`, **no** `.maxnreg` cap and **no** `setmaxnreg`:

| Entry | File | Replaces |
| --- | --- | --- |
| `nvfp4_a4_swiglu_prefill_tma_ldm` | `nvfp4_a4_swiglu_tma.rs` | `..._tma` |
| `nvfp4_a4_swiglu_prefill_tma_ldm_split` | `nvfp4_a4_swiglu_tma.rs` | `..._tma` |
| `nvfp4_a4_linear_add_prefill_tma_ldm` | `nvfp4_a4_linear_add_tma.rs` | `..._tma` (>= 1024 rows) |
| `nvfp4_a4_linear_add_prefill_tma128_ldm` | `nvfp4_a4_linear_add_tma128.rs` | `..._tma128` (256..1023 rows, the 512-row case) |

Host: `nvfp4_swiglu_tma.rs` parses `MESH_SPECIALIZE_NVFP4_TMA_LDM` (`off` default, `on`,
`split`; mutually exclusive with `MESH_SPECIALIZE_NVFP4_TMA_WS=on`) and appends the
suffix to the kernel names; launch geometry, maps, shared bytes and threads are unchanged.
`split` changes only the SwiGLU entry; the linear+add entries use `_ldm` for both.

Mechanisms (`fragment.rs::Lanes`):

1. **Hoisted per-thread offsets.** `Lanes::new` computes once per CTA: the two
   `ldmatrix.x4` source offsets (per K64 half) for the activation fragment, the two
   `ldmatrix.x2` offsets for the weight fragment, the activation-scale word offset and
   the weight-scale word offset, plus `lane & 3`. Every fragment then adds only literals
   (`row * 64`, `half * 4`, region/block/row scale terms), which ptxas folds into the
   `[reg + imm]` shared-memory address form. This removes the per-MMA `swizzled` XOR and
   `weight_scale` division chains and the long-lived `who.*` / `row_bias` / `region_shift`
   values. Live address state in the K loop: `tile.{a,b,sa,sb}` (derived from `stage`),
   `lanes.{a[2], b[2], sa, sb, quad}`; the swizzle phase `((lane & 7) >> 1)` is folded
   into `a[]` / `b[]` because every fragment origin is a multiple of 8 rows, so
   `(row >> 1) & 3` depends on the lane only.
2. **Weight fragment reuse across token rows.** `ldm_half!` loads all eight weight
   fragments of a K64 half with `ldmatrix.x2` once and reuses them for the four token
   rows (as the `_ws` kernels did), instead of reloading each weight word per (row, column)
   `accumulate` call (the `_tma` kernels issue 32 `ld.shared.b32` pairs per K64 half for
   weights; `_ldm` issues 8 `ldmatrix.x2`). Activations: one `ldmatrix.x4` per row.
3. **`split` (SwiGLU only).** Gate fragments 0..3 against all four token rows, then up
   fragments 4..7, per K64 half. Live weight state falls from 8 x 3 = 24 to 4 x 3 = 12
   registers (-12) at the price of 4 extra `ldmatrix.x4` (activations loaded twice) per
   half. Accumulator indices and per-accumulator K order are unchanged.
4. **Rejected in this pass (kept as notes):** ping-pong fragment prefetch across K64
   halves (+24 live registers, the opposite of the goal); accumulator-layout change
   (the 16x8 fragment layout is fixed by the MMA and the epilogue stage map); keeping
   activation fragments across columns for FP8 (already 1 x4 per 16-token row).

### Bit-identity argument (why the switch could in principle default on)

For fragment row/col, lane, half, the `_ldm` entries issue `ldmatrix` and `ld.shared.b32`
with the same shared addresses as `activation_ldmatrix` / `weight_ldmatrix`, which were
already shown equal to `activation` / `accumulate`'s words by their doc comments:

* Activation: source row `token_row + r*16 + (lane & 7) + 8 * ((lane >> 3) & 1)`, 64B
  chunk `2*half + (lane >> 4)` XOR `((row >> 1) & 3)`. `Lanes::a` builds
  `(token_row + (lane & 7) + ((lane >> 3 & 1) << 3)) * 64 + ((2*half + (lane >> 4)) ^
  ((lane & 7) >> 1)) << 4`; adding `r*16*64` is exact because `r*16` and `token_row`
  (0, 64, 128, 192 or 0, 32, 64, 96) are multiples of 8 and do not change bits 1..2 of the
  row. Scale: lanes with `lane & 3 < 2` read `(row + 8 * (lane & 3)) * 16 + half * 4`,
  `Lanes::sa` = `(token_row + lane/4 + 8 * quad) * 16`, plus `r*16*16`; other lanes pass 0.
* Weight codes: row `(c/4)*64 + warp_n*32 + (c%4)*8 + (lane & 7)` (SwiGLU), `warp_n*64 +
  c*8 + (lane & 7)` (linear+add), chunk `2*half + ((lane >> 3) & 1)` XOR the same phase.
* Weight scales: `weight_scale()` gives `sb + region*2048 + half*512 + (local % 32)*16 +
  (local / 32)*4`. SwiGLU: `region = c/4`, `local = bias + warp_n*32 + (c%4)*8 + lane/4`,
  so `local % 32 = (c%4)*8 + lane/4` and `local / 32 = bias/32 + warp_n`, i.e.
  `Lanes::sb + (c/4)*2048 + (c%4)*128` with `origin.scale_block = (channel % 128)/32 +
  warp_n`. Linear+add: `region = 0`, `local = warp_n*64 + c*8 + lane/4`, `local % 32 =
  (c%4)*8 + lane/4`, `local / 32 = warp_n*2 + c/4`, i.e. `Lanes::sb + (c%4)*128 + (c/4)*4`
  with `scale_block = 2*warp_n`.

K order per accumulator (tile, half) and the `mma_nvfp4` call are untouched, so the
accumulator chains are the same operation sequences on the same words. Defaults stay `off`
until the parent's md5 gate passes; then flipping to default is a one-line parse change.

### Expected ptxas registers and spills (ESTIMATE, to be replaced by `ptxas -v`)

| Entry | Current `_tma` | `_ldm` | `_ldm_split` |
| --- | --- | --- | --- |
| SwiGLU, 256 threads | 250-255 regs, unknown small spills | ~200-225, 0 spill | ~190-215, 0 spill |
| linear+add 256-token | 250-255 | ~200-225, 0 spill | n/a |
| linear+add 128-token (acc 64) | n/a (lower) | ~120-140, 0 spill | n/a |

Basis: 128 accumulators + 24 (8 weight fragments) + 5 (activation) + 7 (`Lanes`) + 4
(`tile`) + about 30 for loop state, maps, TMA issue on thread 0 and temporaries ~ 200;
`split` subtracts 12. If `ptxas -v` shows more than 232 or any spill the variant is a
loss and should be dropped, not tuned.

## 2. Producer warpgroup + 232-register consumers: does it fit 64K?

SM120: 65,536 registers per SM, four sub-partitions of 16,384, warp `w` on sub-partition
`w % 4`, per-warp allocation = 32 x (registers per thread, multiple of 8).

* **Post-`setmaxnreg` steady state fits.** 8 consumer warps (2 per sub-partition) at 232:
  2 x 232 x 32 = 14,848; one producer warp per sub-partition at 40: 1 x 40 x 32 = 1,280;
  total 16,128 <= 16,384 per sub-partition, and 8 x 32 x 232 + 4 x 32 x 40 = 64,512 <=
  65,536 for the SM. The compile-time assert in `ptx.rs` (`128*40 + 256*232 <= 65,536`)
  states the same.
* **Launch does not fit above 168.** The CTA is admitted with every warp at the entry
  allocation: 3 warps per sub-partition (12 warps) need 3 x R x 32 <= 16,384, so R <=
  170, i.e. 168 (multiples of 8). `setmaxnreg` can only redistribute after launch.
  A 288-thread block (9 warps, 3 on sub-partition 0) hits the same R <= 168 bound, and
  a single producer warp is not a full warpgroup, which `setmaxnreg.sync.aligned`
  requires (observed CUDA 701).
* **The compile side is the blocker, not the register file.** ptxas allocates the whole
  entry at its cap (168), so consumer code compiled for 232 spills (~300 B per entry,
  measured: -19%). A 232-register consumer path needs per-region allocation after
  `setmaxnreg.inc` that this Rust-to-PTX-to-driver-JIT build does not provide.

Conclusion: arithmetic fits post-`setmaxnreg` (64,512 of 65,536), launch caps entry at 168,
and the existing `_ws` kernels already implement exactly this shape. Not re-implemented; the
`_ldm` variants above pursue the same pressure relief inside 256 threads (255-register
launch: 2 warps per sub-partition x 255 x 32 = 16,320 <= 16,384).

## 3. FP8 `kind::mxf8f6f4` A8 MMA (opt-in `MESH_SPECIALIZE_FP8_MMA=mxf8f6f4`)

Files: `fp8_a8_prefill/instructions.rs::mma_mxf8`, `fp8_a8_prefill_tma.rs`
(`consume::<MXF8>`, entries generated by `tma_entry!`), host `fp8_prefill_schedule.rs`
(`Mma`, `current_mma`) and `fp8_prefill_tma.rs` (kernel-name selection, `t64r128` only).

Instruction:

```
mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X
    .f32.e4m3.e4m3.f32.ue8m0 {d0..d3}, {a0..a3}, {b0,b1}, {c0..c3},
    unit, {0, 0}, unit, {0, 0};          // unit = 0x7f7f7f7f
```

* The A/B fragment registers and the `ldmatrix` mapping are the legacy `kind::f8f6f4`
  m16n8k32 ones, so the tile, K order and epilogue are untouched.
* **Numerics.** UE8M0 encodes 2^(byte - 127); byte 0x7F is exactly 1.0. Every `unit`
  byte is 0x7F, so whatever byte and thread selector the hardware reads the scale
  factor is exactly 1.0. The multiply by 1 is exact in the real-number semantics:
  D = C + sum_k (a_k * b_k) with `a_k * b_k` exact (E4M3 x E4M3 fits FP32). So the
  *mathematical* products are the same as legacy.
* **What this does not prove.** The sum is accumulated by the tensor core; its internal
  alignment/truncation and the order of the 32-term reduction relative to `c` are
  hardware behavior that this file cannot show to be identical between `kind::f8f6f4` and
  the block-scaled `kind::mxf8f6f4` datapath. Treat bit-identity as unproven: the parent
  must compare outputs. If the datapath is shared (likely on SM120, where the legacy FP8
  MMA is the same unit), outputs match; if it differs, token md5s may change and the
  variant needs the quality score before any default.
* Scale operand cost: `mov.b32 unit, 0x7f7f7f7f` per MMA site inside a braced block; ptxas
  is expected to CSE the constant; check SASS for per-MMA `MOV`/`UMOV`. Expected
  registers: +1 versus legacy, same 8 accumulators of 4.
* Constraints: needs PTX 8.7 / `sm_120a` (already required by `mxf4nvf4`); other TMA
  tiles reject the switch at construction; split-K partials stay on the legacy MMA.

Also expected from the switch (hypothesis for the parent to test, not a measurement):
NInfer's newer FP8 kernel uses this instruction family; whether it lowers per-MMA
latency or issue rate on 5090 is exactly what the `n=5120` A/B measures (target
114 -> 53 us is too large to come from the MMA form alone; the likely larger lever is
the 64x128 tile's 128-row weight reload per token tile).

## Parent check plan

Build serially, then per switch:

1. `ptxas -v` on the PTX for: `nvfp4_a4_swiglu_prefill_tma{,_ldm,_ldm_split}`,
   `nvfp4_a4_linear_add_prefill_tma{,_ldm}`, `nvfp4_a4_linear_add_prefill_tma128{,_ldm}`,
   `fp8_a8_prefill_tma{,_mxf8}`. Record registers/spills; compare with the estimate table.
   Reject a variant at > 232 registers or any spill.
2. Bit identity (switch on vs default): prefill pg19-512 md5 `fc866aa3`, story-128
   `f85b8435`; chunked wiki-2k `eb383a56`, pg19-8k `dc620de6`. For each of
   `MESH_SPECIALIZE_NVFP4_TMA_LDM=on`, `=split`, `MESH_SPECIALIZE_FP8_MMA=mxf8f6f4`
   (the last may legitimately differ; if it does, report the first differing token and
   run the quality score before any default).
3. Kernel timing at T512 (op bench or the stream profile): SwiGLU vs 266 us, linear+add
   vs ~150 us (128-token entry is the one used at 512 rows), FP8 n=5120 vs ~114 us.
   Then prefill tok/s at pg19-512 (baseline 8,370-8,375) and wiki-2k (9,503).
4. Compute-sanitizer memcheck/racecheck/synccheck on `_ldm`, `_ldm_split`, `_mxf8`
   (ldmatrix needs a converged warp; the `_ldm` loops call `sync_warp` after the full
   barrier wait).
5. Host unit tests: `parse_ldm`, `parse_mma` (added).
6. If `_ldm` is bit-identical and faster, flip `Ldm` default in `parse_ldm`; otherwise
   record the numbers here and leave opt-in. Never delete failed evidence.

## Limits

No compilation was possible, so macro expansion, trait/type errors and PTX acceptance of
the `.reg` block in `mma_mxf8` are unchecked. `lane_weight!` scale offsets and swizzle
phases are derived by hand above and should be re-verified by the first bit-identity run
(a wrong offset would show as garbage, not a subtle difference).
