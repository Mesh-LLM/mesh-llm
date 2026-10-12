# FP8 A8 SwiGLU prefill, TMA form (2026-10-12)

Status: Negative (w20, 2026-10-12). Token-identical but slower; default stays `off`.

| Cell | non-TMA | TMA | md5 (both) |
| --- | --- | --- | --- |
| prefill pg19-512 | 10,669 | 10,523 (-1.4%) | e5ae2afa |
| prefill story-128 | 3,786 | 3,753 (-0.9%) | 83ec6843 |
| chunked wiki-2k | 11,942 | 11,749 (-1.6%) | f5bed0c4 |
| chunked pg19-8k | 10,594 | 10,458 (-1.3%) | 81a4a05a |

Evidence: KNOWLEDGE/evidence/fp8-swiglu-tma-20261012/. Rule: the 8-box-per-stage TMA weight load
(16-row boxes to keep the gate/up interleave) costs more than cp.async staging saves.

## Why

`fp8_a8_swiglu_prefill` (cp.async, two stages) costs 1.78 ms per launch at 2048 rows:
about 14 ms per 2K prefill and 57 ms at 8K. The other FP8 A8 projections already use the
three-stage TMA kernel `fp8_a8_prefill_tma` (t64r128).

## Switch

`MESH_SPECIALIZE_FP8_SWIGLU_TMA=off|on`, default `off`. Junk values are rejected. It only
takes effect where the `ninfer` SwiGLU schedule is selected and admits the shape (9..=2048
rows, 17408 channels, width 5120). The prefill report (`fp8_swiglu_prefill.tma`) shows the
env name, the mode and the kernel.

## Design

- Kernel `fp8_a8_swiglu_prefill_tma` in `kernels/nvptx/fp8_a8_swiglu_tma.rs`. Same tile
  (64 tokens x 64 channels, 128 weight rows), 256 threads, TokenFast raster, grid
  `[n/64 * ceil(m/64)]`.
- Three TMA stages. Per stage: one activation box `[128 B, 64]` at `(k, token_begin)` and
  eight weight boxes `[128 B, 16]`. For warp block `w` in 0..4, the gate box of channels
  `channel_begin + 16w..+16` lands at local rows `32w..32w+16` and the up box of the same
  channels at `32w+16..32w+32`. Stage = 8,192 + 16,384 = 24,576 B; `expect_tx` = 24,576.
- Reuses `Layout` fragment loads, the legacy `mma`, and `fp8_a8_swiglu/epilogue.rs`
  unchanged (included via `#[path]`). Consumers sync before the epilogue aliases stage 0;
  the 64 x 72 BF16 tile is 9,216 B and fits ahead of the barriers.
- Dynamic shared 74,816 B = 1,024 alignment slack + 3 x 24,576 + 64 barrier bytes; no
  static shared. Host raises the max-dynamic-shared limit like `fp8_prefill_tma`.
- Host: `stream_forward/fp8_swiglu_prefill_tma.rs` encodes the three maps lazily and
  caches them per (address, rows, width, box rows); launch args are the old ten plus
  `map_a`, `map_gate`, `map_up`.

## Expected numerics

Bit-identical to `fp8_a8_swiglu_prefill`: same MMA order and operands, same epilogue.
Only the movement of bytes into shared memory changes. Row positions rely on
SWIZZLE_128B matching `instructions::swizzle(row, byte)` (chunk XOR `row & 7`), which
needs every box 1,024-aligned. Stage bases are multiples of 24,576 and weight boxes sit
at multiples of 2,048 above the 8,192 B activation box.

## Open risks

- Swizzle alignment of the 16-row boxes is argued from the layout, not observed.
- `expect_tx` counts the full activation box even for out-of-bounds tail rows, as in
  `fp8_a8_prefill_tma`.
- A tensor map per weight tensor means two extra map uploads per layer on first use.

## Measurement plan

1. Token identity with the switch on: prefill pg19-512 md5 `fc866aa3`, story-128
   `a67406c0`, chunked wiki-2k `f5bed0c4`, pg19-8k `2a66aca1`.
2. Per-launch time of `fp8_a8_swiglu_prefill_tma` at 2048 rows against 1.78 ms; prefill
   totals at 2K and 8K.
3. compute-sanitizer memcheck, synccheck and racecheck on `fp8_a8_swiglu_prefill_tma`.
4. Register and spill report from ptxas.

## Recheck after the CTA-shared TMA fix (w53)

Evidence: `KNOWLEDGE/evidence/tma-recheck-20261012/`. stma pg19-512 11,426 vs default 11,437; story-128 3,959 vs 3,970; chunked wiki-2k/pg19-8k unchanged (~12,490/~11,107). Still neutral to negative; stays off.
