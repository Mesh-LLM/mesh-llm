# NVFP4 A4 prefill source port

Status: default since 2026-10-05. Built (PTX 5ab84735, 0 spills), Carrack native tests
791+27 pass, token-identical to the previous default kernel in every timing run; see
[portssplit qualification](portssplit-qualification-20261003.md) for timings. No
standalone oracle check or sanitizer run yet. The worker notes below describe the source.

## Entry and dispatch contract

One new entry, `nvfp4_a4_prefill`, has the exact existing projection ABI:

```text
(a: *const u8, w: *const u8, sa: *const u8, sw: *const u8,
 out: *mut u16, raw: *mut f32, m: u32, n: u32, k: u32,
 global_factor: f32)
```

Pointers are six 64-bit device addresses in that order, followed by three u32
dimensions and one f32. Codes are low-nibble-first E2M1; scales are unsigned finite
E4M3 bytes, row-major per K16 group. Output is row-major BF16 plus scaled raw FP32.
Codes require 16-byte alignment; scales require 8-byte alignment. Existing arena
and resident tensor allocations provide these alignments.

CTA tile is 256x128x128, eight warps in a 4x2 arrangement, warp output 64x64,
32 m16n8k64 fragments per warp, 128 FP32 accumulator registers per lane before
other live values. Block is `[256,1,1]`; grid is `[N/128,ceil(M/256),1]`.
Three stages require exactly 82,944 bytes of dynamic shared memory and zero static
shared bytes from this kernel. Resolution raises the dynamic shared limit once.
Each 27,648-byte stage contains A codes 0..16384, W codes 16384..24576,
A scales 24576..26624, and W scales 26624..27648. Fragment and accumulator
subscripts are literal macro expansions. No runtime-indexed accumulator or
fragment is used. Absence of emitted/JIT local storage is NOT verified.

`MESH_SPECIALIZE_NVFP4_PREFILL_SCHEDULE=wide` is the default and retains existing
`MESH_SPECIALIZE_NVFP4_PROFILE` dispatch, including explicit baseline/tiled
settings. `ninfer` overrides only admitted stream NVFP4 GEMMs: M 9..2048 inclusive,
and (N,K) equal to (17408,5120) or (5120,17408). Unsupported shapes fall back to
the pre-existing profile. One-row decode, rows 2..8, legacy paths, FP8 paths,
quantization, SwiGLU, residuals, and weight loading are unchanged. Invalid selector
values error at executor construction. Explicit `ninfer` requires its PTX symbol;
resolution errors propagate rather than silently treating stale PTX as fallback.
The stream report includes the requested `nvfp4_prefill_schedule` name.

For admitted gate/up/down projections, the new GEMM replaces the currently
selected `nvfp4_prefill_wide`, tiled kernel, or `nvfp4_linear` launch only. No
extra quantizer or repack launch is introduced. Gate and up remain separate,
unlike NInfer's fused N34816 geometry.

## Transport and stage lifetime

TMA is replaced by cooperative cp.async. The driver does not load
`cuTensorMapEncodeTiled`; tensor descriptors would also require tiled/padded
activation scales and swizzled persistent weight scales. Keeping the existing
pointer ABI and row-major quantizer/weight bindings avoids driver ABI additions,
descriptor ownership, and load-time repacking. No driver entry point was added.
All eight compute warps are producers too; NInfer's four producer warps and
`setmaxnreg.dec40/inc232` warp specialization are not retained. Shared code
swizzle uses the cp.async schedule's segment XOR `row & 3`, not TMA's
`(row >> 1) & 3`. Direct shared-word reads produce the existing runtime's
qualified MMA register ordering in place of ldmatrix.

The prologue issues three groups. `wait_group 2` plus a CTA barrier publishes the
oldest stage. Two K64 halves execute in ascending K order. A terminal CTA barrier
retires readers before that slot is refilled at K tile +3. Every thread issues
one group each iteration; during the last three iterations it commits empty
groups, keeping wait2 correct throughout drain. Final wait0 retires those groups.
Missing M rows use source-size zero and the live allocation base, so neither
codes nor scales form an out-of-bounds source pointer. Output stores guard M.
Both admitted geometries have full N128/K128 tiles, so no N/K tail is read.

NInfer's persistent M128 scale layout is addressed by
`((row/128)*(K/64)+group/4)*512 + (row&31)*16 + ((row&127)>>5)*4 + (group&3)`.
This port receives already-unswizzled runtime scale planes. It stages each row's
eight K16 bytes unchanged and uses row-major shared scale addressing; no loader
repack is required. Activation scales likewise remain unpadded row-major.

## Numerical contract and open gates

On identical quantized inputs, every output sees the same ascending K64 MMA
sequence as `nvfp4_prefill_wide`, with the same scale selectors `{0,0}`, FP32
accumulation, explicit rounded global-factor multiplication, and BF16 RNE helper.
Source review therefore expects raw FP32 and BF16 bit identity with wide. This
expectation is not GPU evidence or a guarantee about compiler/JIT lowering.

The existing activation quantizer is deliberately retained. It evaluates
`(amax/6)*input_scale`, substitutes 0x20 for an encoded-zero group scale, and
quantizes by dividing by `decoded_scale/input_scale`. NInfer evaluates
`(input_scale*amax)/6`, returns zero codes when the group scale encodes to zero,
and quantizes `input*input_scale/decoded_scale`. Rounding, tiny groups, and signed
zero can differ. This is an A4 GEMM schedule port, not full NInfer quantizer or
model numerical parity. The existing global factor and weight-scale contract
are preserved.

Parent gates: selector tests; Rust/PTX builds; entry ABI inspection; actual
register/shared/local resource inspection with zero-spill admission; signed,
nonuniform scales and poisoned raw/BF16 outputs compared to wide and independent
logical FP64 reference; M9,17,255,256,257,513,2047,2048 and both real geometries;
memcheck/racecheck/synccheck including pipeline drain; real-weight layer audits,
whole-model scoring, and paired prefill timings. Existing integer-decode versus
native-MMA arithmetic differences are not resolved here.

Risks: 128 accumulator registers plus addresses/fragments can spill; removing
warp specialization can reduce overlap and occupancy; 82,944 shared bytes
restrict residency; 256-row tiles waste work at small M; raw FP32 scalar stores
add bandwidth compared with NInfer's vector BF16-only epilogue. No speedup or
quality claim is made. Default behavior remains unchanged.
