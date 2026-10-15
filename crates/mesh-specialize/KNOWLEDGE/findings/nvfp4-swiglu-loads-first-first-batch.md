# Isolated NVFP4 SwiGLU loads-first first batch

Status: candidate, independent oracle, and CPU fixtures authored; unregistered
and uncompiled. No GPU correctness, sanitizer, resource, timing, quality, or
model-throughput claim. Date: 2026-10-13. Worktree: ninfer-direct-runtime.
Commit identity not queried in this worker. PLAN's checkpoint identity is
20315d79ba8bc74f1f7d35049638247335ff9e03, not an attestation of this overlay.
Device, driver, clocks, model artifact, and recipe: not measured/not used.

## Actual baseline and ABI

Full `kernels/nvptx/nvfp4_swiglu_a16.rs` and
`reference/nvfp4_swiglu_a16.rs`, including inline tests, were read.
Continuation item 12 requires private isolated codegen candidates.
The actual current symbol is `nvfp4_swiglu_a16_act_ninfer_silu`, confirmed
both in device source and `src/kernels/decode_codegen.rs`. The candidate is
`nvfp4_swiglu_a16_act_ninfer_silu_loads_first`.

Parameter order is input `*const u16`, gate codes/scales `*const u8`, up
codes/scales `*const u8`, activation `*mut u16`, channels/width `u32`, then
gate/up inverse divisors `f32`. Launch geometry remains eight warps per CTA,
one channel per warp, ceil(channels/8) CTAs, no dynamic shared memory.
K is divisible by 64 in 64..=32768; channels are 1..=32768.

## Candidate schedule

Private loads, arithmetic, and schedule modules have no dependency on existing
kernel helpers. A full phase's six load instructions occupy one non-pure
readonly assembly block. Both full phases load before either is computed.
Arithmetic assembly is deliberately non-pure too, preventing compiler motion
ahead of the second ordered load block. Emitted PTX/SASS must still establish
the realized scheduling, not this source description.

Baseline cache modifiers are retained: noncoherent scale/code loads and ordinary
activation loads. There is no aggregate-v2 no-allocate or activation-cache change.
Four constant-indexed FMA chains consume ascending pairs and ascending phases.
The scale coefficient and decoded weight each use RN multiplication. Chain sum
starts at positive zero and adds all four chains. Gate's down-shuffle/add levels
16,8,4,2,1 finish before up's levels. The FP32 SiLU sequence retains multiplier
0xBFB8AA3B, approximate exp2, RN add, RN division, RN product, and BF16 RNE.
It does not call the FP64 stable SiLU from aggregate v2.

K5120 uses five explicit pairs covering phases 0..9. Dynamic K handles full pairs,
an odd full phase, and a lane-guarded K16 partial phase. Out-of-range channels
exit warp-uniformly. Lane-relative pointers use wrapping arithmetic, so inactive
lanes for small K never claim an in-bounds pointer and never dereference it.

## Independent reference and fixtures

The reference accepts native swizzled planes and explicit FP32 inverses, not
canonical scales or divisors that it would invert differently. It has independent
bit/table E2M1 and signed E4M3 decoding, scalar FP32 fused dot scheduling, and a
separate serial FP64 dot/absolute-sum/SiLU accuracy calculation. It imports no
device helper. The FP64 path evaluates scale * inverse without intermediate
FP32 rounding. CPU exp is not a bit oracle for GPU approximate exp2.

Fixtures cover signed codes and scales, rows129, distinct scale bytes across
rows0/31/32/127/128, K64/448/512/576/960/1024/1088/1536/5120/5184/32768,
last-position partial-phase contributions, and cancellation across three phases.
The cancellation case distinguishes FP32 chain result zero from FP64 result one.
E4M3 cases include signed subnormal and maximum finite codes. Invalid K80 is rejected.

## PTX site inventory for parent integration

This inventory is local because the shared asm inventory is parent-owned.
All locations are in `kernels/nvptx/nvfp4_swiglu_loads_first/`.

| Site | Instructions | Reference/obligation |
| --- | --- | --- |
| loads::coordinates | mov.u32 tid.x/ctaid.x | Geometry and warp-uniform channel guard |
| loads::phase | 2 ld.global.nc.u8; 2 ld.global.nc.v2.u32; 2 ld.global.v4.u32 | oracle::dot native planes; readable K16, code8/input16-byte alignment |
| arithmetic::scale | cvt.u16.u32; cvt.rn.f16x2.e4m3x2; mov.b32; cvt.f32.f16 | oracle::scale signed finite E4M3 |
| arithmetic::code_pair | mov.b32; cvt.rn.f16x2.e2m1x2; mov.b32; 2 cvt.f32.f16 | oracle::weight low nibble first |
| arithmetic::mul | mul.rn.f32 | Rounded coefficient, rounded weight, final product |
| arithmetic::fma | fma.rn.f32 | oracle::dot four chains |
| arithmetic::add | add.rn.f32 | Zero-start chain sum and shuffle additions |
| arithmetic::total | shfl.sync.down.b32 full mask | oracle::dot snapshot reduction, reconverged warp |
| arithmetic::silu_ninfer | mul.rn.f32; ex2.approx.f32; add.rn.f32; div.rn.f32 | Current baseline SiLU; hardware exact-control comparison required |
| arithmetic::bf16 | cvt.rn.bf16.f32 | Hardware RNE final-store comparison required |

## Verification and handoff

Allowed searches confirmed baseline names, scale indexing, and continuation scope.
`lsp_diagnostics` was requested for every new Rust file. Rust-analyzer returned
`unlinked-file` for all of them; this is not a compiler/type-check pass.
Cargo, standalone builds, registration, SSH, and GPU execution were prohibited.
Tests have NOT RUN. Inline assembly cannot be validated with Miri.

Parent owns module/entry registration, selectors, serial build slot, and all GPU
qualification. Add the root device module and reference path declaration without
altering defaults. First run the six reference tests, compile the exact entry,
and retain emitted PTX, ptxas resource output, cubin, and exact-entry SASS.
Check paired-phase load ordering before conversion/FMA, local-memory/spill traffic,
register count, stack, shared memory, instruction changes, and occupancy against
the actual FP32-SiLU control. None of these quantities has been measured here.
Compare every BF16 output bit against that control on signed/cancellation/tail
fixtures and real weights, including K5120 and partial phases. Use two distinct
output poisons and guard spans. Run memcheck/synccheck/racecheck before model
comparisons or seven-pair request timing. Keep aggregate-v2's historical -4.6%
result separate; it changed more than load scheduling.

Durable rule: isolated load scheduling must preserve the active epilogue and
reduction sequence, and source ordering alone is not resource or performance evidence.
