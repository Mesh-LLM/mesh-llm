# Producer-warp FP8 128x256 prefill mainloop (2026-10-30)

Status: opt-in `MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP=off|on` (default off; needs
`MESH_SPECIALIZE_FP8_GEMM_TAIL=on`, which is the default). Arithmetic class **EXACT**.
Local gates pass. **GPU NOT RUN**: the operator check and the A/B run belong to the parent
(`.omo/notes/fp8ml-run.sh`).

## Gap being closed

At the same 1036-CTA grid and the same split plan, GDN qkv+z takes 516.5 us per launch in our
build and 465.4 us in NInfer (+11%). That is 99.17 against 89.35 ms per 8K prefill
(`ours-prefill-nsys-20261029`, `ninfer-nsys-mtp4-8192-20261029`, BF16; FP8 KV agrees).
The N=5120 grid (320 CTAs) is +1.4 ms. The gap holds in chunks 1..3 of every request
(525-531 us against 465-475 us). Chunk 0 is faster in both engines (468 against 445 us).
No other kernel or copy overlaps any 1036-grid launch.

## Instruction-level comparison (2c94555b vs HEAD 2094d80696)

| | NInfer `Fp8A8TmaMmaSchedule<128,256,128,2,4,2,1>` + split | ours `fp8_gemm_tail_partial` |
| --- | --- | --- |
| Threads | 288: one producer warp plus 8 consumer warps (2x4, 64x64 each) | 256: 8 warps, thread 0 also issues the TMA tiles |
| Registers (CUPTI) | 166 (`__launch_bounds__(288,1)` caps at 224, ptxas picks 166) | 206 |
| Dynamic smem | 98,336 B | 99,392 B (1 KiB alignment slack) |
| Stages, box, swizzle | 2 x (16 KiB A + 32 KiB W), boxes [128,128]/[128,256], 128B swizzle | same |
| CTAs/SM | 1 | 1 |
| MMA | `mma.sync m16n8k32 kind::mxf8f6f4.block_scale` E4M3, unit UE8M0 (SASS `QMMA.SF.16832`) | same instruction, same operands |
| Fragments per K32 | 4 x `ldmatrix.x4` (A) + 8 x `ldmatrix.x2` (B), ping-pong over K32 | same |
| MMA order per K32 | column-outer: one B fragment feeds 4 MMAs | row-outer: one A fragment feeds 8 MMAs |
| Hot loop (K128 tile) | 245 SASS instructions: 128 QMMA, 48 LDSM, 26 LOP3, 14 IADD, 8 IMAD; LDSM addresses are one base plus immediates | 284: 128 QMMA, 48 LDSM, **48 LOP3**, 11 IADD, 6 PLOP3, 2 ELECT, 2 UTMALDG, refill |
| Empty-barrier wait | producer warp only | thread 0 waits for the slowest warp, then issues the refill **inside** warp 0's K loop (`SYNCS.PHASECHK` + 2 `UTMALDG` in the loop body) |
| Epilogue | scales once per token pair (`LDG` 16 total, `ldg` u32 weight-scale pairs) | 192 `LDG` (activation scale reloaded for every fragment pair, u16 weight scales) |

SASS dumps and census: `RT/helper-fp8ml-analysis/` (`ninfer-sass.txt` from
`build/rtx5090-dev/.../input_conv/fp8/projection_a8.cu.o`, `ours-tail-partial-sass.txt`,
`*-hotloop.sass`, `sass-census.py`).

Cause, as far as static evidence goes: warp 0 is both a consumer and the producer. It waits
on the empty barrier for the slowest of the eight warps, and only then issues the next
stage. With two stages that serializes the refill behind the slowest warp and stalls warp
0's own MMA stream. NInfer moves this to a ninth warp. Our 48 extra per-lane `LOP3`
swizzle computations and the 12x reloaded epilogue scales are secondary costs. The
attribution is not measured per instruction; that needs `ncu` on GPU0.

Earlier negative result: the A4 `_ws` producer variant
([stream-prefill-tma-ws-20261010](stream-prefill-tma-ws-20261010.md)) was 19% slower. Its
consumers needed about 224 registers, so the 168 entry cap made them spill. This 128x256
consumer needs fewer registers (128 accumulators, 18 live fragment registers in the
column-outer order), so 168 holds without spills, as NInfer's 166 shows.

## Candidate

Device `kernels/nvptx/fp8_gemm_tail_producer.rs`, entry `fp8_gemm_tail_partial_producer`.
Same flat ABI and grid as `fp8_gemm_tail_partial`. With `tail == partials == 0` it runs an
unsplit grid with no reduce, so it also replaces `fp8_a8_prefill_tma_mxf8_t128r256[_pair]`
for every 128x256 launch when on (N=5120 outputs, Q|gate, K+V).

- 288 threads. Warp 8 is the producer (thread 256 issues every tile after its empty wait).
  Consumers never wait on the empty barriers. The consumer-only `bar.sync 1, 256` replaces
  the whole-block barrier.
- Per lane, the A and B base addresses including the 128-byte swizzle are computed once.
  Each K32 step is `base ^ (step * 32)`, and the MMA tiles are `ldmatrix` immediates
  (`[addr + 2048*mt]`, `[addr + 1024*mr]`).
- Column-outer MMA order, as in NInfer's SASS.
- Epilogue: two activation scales per 16-token MMA row and two weight scales per column
  pair. Same `(acc * row_scale) * weight_scale` RN order, same BF16 RNE shared staging and
  vector stores. Split CTAs write the same FP32 partials, and the unchanged
  `fp8_gemm_tail_reduce` reduces them.
- Launch bounds: `.maxntid 288, 1, 1` / `.maxnreg 168` from the loader transform
  `src/kernels/ptx_launch_bounds/fp8_mainloop.rs`, run by `prepare_ptx`
  (`TRANSFORM_VERSION` `...-fp8mainloop-v1`). Nine warps put three warps on one SM
  sub-partition: 3 x 32 x 168 = 16,128 <= 16,384 registers.

EXACT argument: every accumulator receives the same MMAs (same fragments, same K32 steps
ascending over the CTA's K range). Only the interleaving across different accumulators
changes. Partials, the reduce, the scale order and the rounding are unchanged.

Host: `stream_forward/fp8_gemm_tail.rs` routes every `fp8_tail` call to the producer when
on, including unsplit grids. Off leaves every launch, argument, grid and kernel name
unchanged. The execution report key `stream_forward.fp8_prefill_mainloop` reports mode,
kernel, threads, resources, unsplit and split launch counts, and `arithmetic_class`.
Junk flag values fail startup. `on` without the tail flag fails startup.

## Static results (ptxas sm_120a, gates in `RT/helper-fp8ml-gates/`)

| Entry | Registers | Spill | Consumer hot loop |
| --- | --- | --- | --- |
| `fp8_gemm_tail_partial_producer` (new) | 168 | 0 B | 206 instructions: 128 QMMA, 48 LDSM, no TMA and no empty-barrier wait in the loop |
| `fp8_gemm_tail_partial` | 206 | 0 B | 284 |
| `fp8_a8_prefill_tma_mxf8_t128r256` | 210 | 0 B | 287 |

## Checks

`xtask specialize fp8-prefill-mainloop-check --ptx P --device 0 --output F` (GPU NOT RUN).
Rows 1/2047/2048/2049 are run for the qkv+z pair and for qkv alone, each split (production
plan when admitted, otherwise a forced two-part tail) and unsplit. Pass requires:

- zero bit mismatches against the current entry that production would launch for that plan
  (tail partial+reduce, or the Bulk tile / pair);
- every output within the host FP64 oracle at the established tail tolerance,
  max(1 BF16 ulp, 2e-3 relative);
- intact guards and finite outputs;
- producer `local_bytes == 0`, registers <= 168 and max threads >= 288.

## Not done

GPU operator check, A/B timing and identity (`fp8ml-run.sh`), `ncu` attribution, and the
N=5120 effect, which is unknown.

## Result (recovered 2026-11-02 from Carrack; the A/B ran on 2026-10-30 but was never recorded here)

`inputs/fp8ml-run.sh`, evidence `/data/parity4-evidence-20261025/fp8ml-20261030`, 7 alternating pairs per cell,
`MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP=on` vs `off` (tail on in both):

| KV / prompt | Prefill on/off median | Range | IDs |
|---|---|---|---|
| BF16 2048 | 0.9944 | 0.9887-1.0040 | 7/7 |
| BF16 8192 | 0.9934 | 0.9912-0.9942 | 7/7 |
| FP8 2048 | 0.9940 | 0.9896-1.0043 | 7/7 |
| FP8 8192 | 0.9937 | 0.9910-0.9942 | 7/7 |

Sanitizers (`fp8ml-san-20261030`): memcheck, synccheck, racecheck all pass. Bit-identical and ~0.6% faster; every
8192 pair is faster, one 2048 pair per KV mode is slower (1.004), so it misses the every-pair bar at 2048. The
producer form covers only the 128x256 tile (>= 512 rows); the t64r128 tiles that serve 106-row prefill still lack
it ([fp8-technique-diff-20261102](fp8-technique-diff-20261102.md) delta 1).
