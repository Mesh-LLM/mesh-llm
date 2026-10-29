# Inactive canonical NVFP4 token rows, 2026-10-25

Status: authored, source-audited, NOT compiled or GPU tested. Parent owns the
Cargo slot, PTX registration/build, CLI, asm inventory and GPU qualification.
No production dispatch, model identity, speedup or sanitizer claim.

## Arithmetic and ordinary controls

`nvfp4_swiglu_a16_token_rows_k5120` rebases input/output by `%ctaid.y`, then
calls `nvfp4_swiglu_a16::paired_totals_v2` at K5120. Ten phases in five ordered
pairs, four FP32 accumulator chains, chain sum starting at zero, native M128x4
scale addressing, E2M1/E4M3 conversion and coefficient multiplication remain
owned by the existing helper. The epilogue is ninfer FP32 SiLU, explicit RN
multiply by up, then BF16 once. The actual separately invoked control is
`nvfp4_swiglu_a16_act_ninfer_silu_loads_first`, NOT the repo-SiLU v2 entry.
Its isolated schedule has the same phase/chain math but different source and
load/reduction code generation. The trial must establish device bit equality;
source agreement is not sufficient.

`nvfp4_a16_linear_add_token_rows_k17408` copies ordinary static-K down-add's
seventeen paired phases and two-channel-per-warp reduction. It offsets only
input/residual/output by token. Epilogue is `add_rn(total, residual)` followed
by one BF16 conversion. Exact residual/output alias is allowed, partial overlap
and input/output overlap are not. No rounded intermediate projection is added.

Only `mul_rn` and `paired_totals_v2` visibility changed in existing
`nvfp4_swiglu_a16.rs`. No ordinary entrypoint body changed. Existing
`nvfp4_a16_linear_add.rs` is untouched. Generated PTX preservation remains a
parent-owned compiled comparison, not a source-only claim.

## Standalone check

`kernels::canonical_nvfp4_rows::check(ptx: &str, device: i32)` returns
`anyhow::Result<serde_json::Value>`. It requires Linux CUDA SM120 and both
ordinary entries plus both new entries in the supplied PTX. Real down T2..5
timings additionally require `nvfp4_verify_down_add_v2` in that PTX.

Fifty base cases cover T1..5, both operators, random signed BF16/packed codes,
positive finite native-swizzled scales, cancellation, BF16 boundary inputs,
one-CTA geometry, a second swizzle tile and real N17408 SwiGLU/N5120 down.
Each case runs two poison bytes, reversing activation and residual rows on
the second variant. Every active BF16 bit is compared to T actual ordinary
launches. Permutation equality, finite results, unwritten poison, immutable
inputs/weights, 256-byte guards and all unused rows through allocated row six
are mandatory gates. Extra x/y CTAs exercise early exits. Down repeats both
control and candidate with exact residual alias in fresh buffers.

Neither selected ordinary entry exports raw planes. There is no claim of raw
gate/up/product equality, and no substituted legacy raw entry as authority.

The independent sampled oracle reuses `nvfp4_swiglu_a16_reference` and logical
`nvfp4_linear_reference::Matrix`, plus existing BF16 and scale codecs/swizzler.
At most 17 channels per token include ends and the second CTA. SwiGLU uses
FP64 gate/up dots and stable FP64 logistic/product. Its absolute-product
derivative bound is the established 1e-4 scaled error plus BF16 half spacing.
Down uses the existing 1/256 relative and 2e-5 absolute-term tolerances,
including the residual. Bounds do not replace the zero-mismatch bit gate.

Five pure tests are authored: valid geometry T1..5, invalid geometry rejection,
FP64 cancellation, joint input/residual permutation and bounded sampling.
No tests were run because this lane has no Cargo slot.

## Timing and remaining gates

Ten real-channel synthetic timing cases cover both operators at T1..5.
Seven alternating orders, 32 repetitions/event, report candidate versus T
ordinary launches. Down T2..5 also times current verify-down-v2 using its
published 128-thread n/8 ABI, zero shared bytes. That arithmetic differs and
is never an identity authority. SwiGLU verify MMA timing is not included.
All timing excludes allocation/upload/reference checks. No measured numbers
exist yet. Resource JSON records driver register/shared/local data for both
ordinary/candidate entries and the verify comparator when used.

The parent must register modules/CLI, compile, run pure tests and the operator,
audit original-entry PTX, and run device sanitizers before qualification.
Layer-major live routing and the original 8192/256/MTP4 identity request remain
outside this lane. The integration receipt is
`/tmp/ninfer-parity-ulw.eusdSw/canonical-nvfp4-receipt.md`.
