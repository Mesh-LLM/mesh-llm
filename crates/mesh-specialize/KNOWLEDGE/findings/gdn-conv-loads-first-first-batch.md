# Private GDN convolution loads-first first batch

Status: private source implementation, uncompiled and unqualified. No default,
selector, registry, dispatch, Cargo, probe, shared helper, or knowledge index changed.
Continuation item 12 remains open. Parent owns serial integration and GPU validation.

## Baseline and arithmetic

The control is the actual `fp8_a16_gdn_conv_decode_ninfer_silu` entry in
`kernels/nvptx/fp8_a16_gdn_conv.rs`, not its historical top-of-file description
and not `fp8_a16_gdn_conv_decode_v2`. The latter calls FP64-stable SiLU through
`convolve_preloaded` and is not an arithmetic-equivalent replacement for this control.
The old aggregate v2 negative result remains intact.

Candidate entry: `fp8_a16_gdn_conv_decode_ninfer_silu_loads_first` in
`kernels/nvptx/gdn_conv_loads_first.rs`. ABI, in exact order:

```text
input: *const u16, weight: *const u8, weight_scale: *const u16,
conv_weight: *const u16, history: *mut u16, out: *mut u16,
z_weight: *const u8, z_scale: *const u16, z_out: *mut u16,
n: u32, k: u32, z_rows: u32
grid = [ceil((n + z_rows) / 16), 1, 1], block = [256, 1, 1]
```

Positive even QKV N, positive Z rows, positive K divisible by 256; combined rows
fit u32. Input alignment 16 bytes, weights alignment 8 bytes, other pointers
element-aligned. Finite inputs, immutable input/weights/scales/taps, disjoint
outputs and history, lifetime through completion. History is oldest-first `[3,N]`
and taps are oldest-first `[4,N]`. The even boundary keeps every two-row warp
within one matrix, including when both matrices occupy the same CTA.

Each lane keeps the four baseline RN FMA chains, phase order and chain assignments.
Chain sums start at +0 and add chains 0,1,2,3. Each row retains its serial
16,8,4,2,1 shuffle/add reduction, without `warp_reduce_pair`. Projection remains
RN FP32 `total * scale`, unrounded into the oldest-first four-tap RN FMA chain.
The activation calls the existing `silu_ninfer` unchanged, with FP32 RN multiply
by `0xbfb8aa3b`, `ex2.approx.f32`, RN add one and RN division. Output is BF16 RNE.
History shifts raw BF16 bits `(s1,s2,RNE(projected))`, never activated output.
Z is a plain projection-to-BF16 RNE and never accesses convolution/history memory.

## Isolated codegen change and resources

Private `mainloop.rs` uses default-cache `ld.global.nc.v2.u32` weight loads and
coherent `ld.global.v4.u32` activation loads without `pure`. Every two-phase batch
loads row0/row1 codes for phase0/phase1, then both activation packs, before math.
The odd final phase loads both code packs and its activations before math.
Pointers advance by 512 using wrapping arithmetic so a final unused lane-relative
pointer beyond one-past does not assert Rust allocation bounds. No static K,
no no-allocate cache hint, no four-phase batch, no interleaved reductions.

Private `epilogue.rs` preloads per-row scales plus three coherent history values
and four read-only taps through existing predicated lane0 load helpers. Invalid
tail rows suppress epilogue loads; mainloop code loads clamp to the selected
matrix's last row. Convolution pointers use wrapping arithmetic for Z/tail lanes
and are never dereferenced there.

Source-level storage: eight FP32 accumulator chains, eight u32 scale/history/tap
operands per row across the mainloop, and two phases' code/activation packs.
No shared memory, barrier, allocation, workspace or host buffer is added.
Actual register count, spills, occupancy, PTX load placement and SASS are NOT
MEASURED. Source order is the intended codegen constraint, not evidence of emitted
instruction placement or faster execution.

## PTX sites for parent inventory integration

| Owner | Instructions | Independent check |
| --- | --- | --- |
| `gdn_conv_loads_first/mainloop.rs::codes` | `ld.global.nc.v2.u32` | Matrix extent and boundary/tail fixtures; GPU memcheck pending |
| `mainloop.rs::activations` | `ld.global.v4.u32` | K phase fixtures; GPU memcheck pending |
| `mainloop.rs::decode_codes` | u16 extraction, E4M3x2 to FP16x2, FP16 to FP32 | Logical sign/exponent/fraction decode in reference arithmetic |
| `epilogue.rs::mul_rn` | `mul.rn.f32` | Signed-scale and unrounded projection fixtures |
| Existing helpers, unchanged | `fma.rn.f32`, `add.rn.f32`, serial full-mask shuffle, predicated u16 loads, BF16 RNE, NInfer SiLU | CPU schedule/history checks plus exact control-device comparison still required |

`KNOWLEDGE/asm-inventory.md` is parent-owned and was not edited.

## Independent reference and tests

`reference/gdn_conv_loads_first.rs` exposes `run(&Inputs)` with separate `Matrix`
code/scale slices for QKV and Z. Results expose projected FP32, convolution FP32,
QKV BF16, Z BF16 and next history. `arithmetic.rs` independently decodes E4M3FN
fields, evaluates four lane chains with CPU f32 fused `mul_add`, then the exact
chain and reduction topology. It uses no kernel imports or copied PTX arithmetic.
Its CPU FP32 `exp2` is a logical SiLU comparison, not bit-exact `ex2.approx`
emulation. Exact GPU BF16 identity must compare candidate with the actual control,
not claim the CPU exponential certifies device approximation.

Nine private tests in `reference/gdn_conv_loads_first/tests.rs` cover unrounded
projection versus even BF16 history tie, nonzero oldest-first history/taps,
signed scales and negative-zero history/Z, three-phase cancellation, oldest-first
convolution cancellation, QKV/Z boundary and odd Z tails with shapes
`(N,Z,K)=(2,1,256),(14,3,512),(18,17,768),(30,5,1280)`, nonfinite E4M3FN,
odd QKV rejection, partial K rejection, and odd BF16 tie rounding.
These are CPU arithmetic fixtures, not execution of the device row predicates.

## Validation and parent handoff

Read baseline kernels in full, independent FP8 decode and causal convolution
references/tests, SiLU implementation, stream launch ABI, crate instructions,
knowledge README, current plan checkpoint and continuation item 12.
LSP diagnostics were requested for all new Rust files. Private modules are not
registered in any crate, so unlinked-file diagnostics cannot certify compilation.
Cargo, test execution, NVPTX build, Miri, SSH, GPU, sanitizers, SASS and timings
were NOT RUN under the worker's explicit restrictions. No device-proof mock exists.
Revision identity and toolchain/device/driver/clocks are not measured in this worker.

Parent integration adds the private kernel module beside `fp8_a16_decode` and
`silu`, and the private reference module in the host reference registry. Then run
the nine CPU tests and warning-denying checks in the serial Cargo slot. Compile
the exact candidate entry, retain PTX/SASS and register/spill receipts, compare all
BF16 outputs and all history bits with the current FP32-SiLU control using fresh
state and two output poisons, including boundary/tail and cancellation fixtures.
Run memcheck/racecheck/synccheck on the actual device. Only after that should the
parent add the independent default-off selector and pursue seven paired requests.
No model identity, quality, speedup, throughput parity or promotion claim follows
from this source handoff.
