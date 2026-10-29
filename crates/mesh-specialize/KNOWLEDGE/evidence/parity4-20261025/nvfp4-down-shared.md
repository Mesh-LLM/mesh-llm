# NVFP4 ordinary-down shared token decode

Parent checkpoint, 2026-10-25: registered inactive device/operator diagnostic,
PTX compilation, cross/native Clippy, native tests, and release diagnostic build
passed. T1..5 generated PTX has no local-memory sites. Ordinary down, token-row
down, and FP8 decode entry bodies remain identical after label normalization.
PTX SHA256 is `f23732765b35a129384a3d421bd0fc40343492c4d3e8b01d8d84f4522722a8a7`.
The real 75-case operator/alias/poison/oracle check and seven-pair event timing
are queued. Exactness below is still a source dependency argument, not a
hardware PASS; no inference selector or promotion was added.

The latest host checker also overlaunches shared-token candidates in Y and Z,
in addition to the extra X CTA, to exercise their explicit coordinate guards.
The first queued immutable producer predates this extra coverage. It must not
be reported as testing those Y/Z guards.

## Files and arithmetic authority

The candidate is `kernels/nvptx/nvfp4_down_shared_tokens.rs`. This document and
that new module are the only authored paths. `nvfp4_token_rows.rs` ordinary
K17408 down, `nvfp4_a16_linear_add.rs` static ordinary down (the actual filename
for the requested linear-add reference), and `nvfp4_swiglu_a16.rs` phase loads,
`phase_pair_v2`, coefficient/chain order, and rounding were inspected unchanged.

Attribution follows those ports: NInfer contributors,
`e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d`,
`src/ops/linear/nvfp4/{nvfp4_a16_gemv.cuh,nvfp4_codec.cuh}`; residual epilogue
from `d44ab584`, `src/ops/linear/common/{epilogue.cuh,output.cuh}`. The new
source retains Apache-2.0 SPDX and a modification notice. No NInfer source
was imported or changed in this task.

Existing `pub(super)` helpers supply rounded add/multiply, BF16 RN, coordinates,
native scale addressing, lane-zero plain residual loads, chain sum, and paired
warp reduction. Private vector loads, FP4/FP8 decode, and FMA are copied locally
with the same instruction semantics. **Visibility requests: none.** No parent
helper extraction, broader visibility, or `sharedPhaseDecoded` is required.

## Exact ABI and 14-point source contract

All five exports have the same argument order, with no hidden buffer or raw
output parameter:

```rust
unsafe extern "ptx-kernel" fn nvfp4_down_shared_t1(
    input: *const u16,
    codes: *const u8,
    scales: *const u8,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    tokens: u32,
    inverse_divisor: f32,
);
```

`nvfp4_down_shared_t2`, `t3`, `t4`, and `t5` differ only in const capacity T.
The entry macro creates actual callable exported kernels, not forwarding stubs.

1. Target is the existing NVPTX64 SM100a/SM120a instruction environment.
2. K is fixed at 17408. N5120 is the intended shape; general N is admitted in
   `16..=32768`, divisible by 16, matching ordinary static down.
3. Natural grid is `[n/16,1,1]`, block `[256,1,1]`, zero dynamic shared bytes.
4. Eight warps own two consecutive channels each: `16*cta_x + 2*warp + {0,1}`.
5. `1 <= tokens <= T <= 5`. Runtime active width can be less than capacity.
6. Input is immutable dense BF16 `[tokens,17408]`, 16-byte aligned, with no
   padding assumed. Every token loads its complete own row.
7. Codes are immutable, 8-byte aligned `[n,8704]` bytes, low nibble first.
8. Scales are immutable finite E4M3 in native M128x4 layout, covering
   `ceil(n/128)*128*1088` bytes, not a dense unswizzled plane.
9. Residual and out are element-aligned dense BF16 `[tokens,n]`; residual must
   already be initialized. Out need not be initialized.
10. Out may equal residual exactly. Otherwise all planes are disjoint. Partial
    residual/output overlap and all input/output aliasing are forbidden.
11. Buffers remain allocated, resident, and live through completion, with no
    external mutation or competing output writer.
12. Inverse divisor is positive finite. BF16 operands and all arithmetic
    intermediates/results are finite, as required by the ordinary contract.
13. Each inactive token guard precedes formation of its input, residual, and
    output row pointer. No inaccessible inactive suffix allocation is needed.
14. Extra X/Y/Z CTAs exit before buffer access. X compares `block >= n/16`
    before multiplying by 16, so even a very large extra CTA cannot wrap into
    a valid row. Y/Z must be zero; no thread-block overlaunch is supported.

Shape validity and allocation sizes are caller obligations, not a new host
validation interface. The capacity and zero-token exits do not relax them.

## Mechanism and source exactness argument

Each lane retains four positive-zero FP32 chains for each of two output channels
and each named token field `t1` through `t5`. Const capacity removes unused fields
and branches after specialization if the compiler scalarizes as intended; that
is not an observed register-allocation result.

Lane L processes values `phase*512 + L*16 .. +15`. Codes advance 256 bytes per
phase from `row*8704 + L*8`. Scales start at the unchanged
`swizzled_scale_offset(row,L,17408)` and advance 4096 bytes per phase. Phase 33,
lane 31 ends at activation index 17407 and code byte 8703. No tail phase exists.

There are 17 ascending pairs `(0,1)..(32,33)`. Both phases' scale/code loads and
every active token's activation loads issue in source before either phase's
arithmetic, retaining the ordinary loads-first pair schedule. Cross-token loads
are interleaved, but no token depends on another token. Within each phase the
coefficient is exactly `mul.rn.f32(decode_e4m3(scale), inverse_divisor)` and
each weight is exactly `mul.rn.f32(decode_e2m1(code), coefficient)`. Those
token-independent rounded results are decoded/computed once per channel/lane/
phase, then reused by the independent token FMA chains. There is no coefficient
reassociation, no BF16 weight/product conversion, and no activation quantization.

For pairs 0..7 the chain destinations are `(0,1),(2,3),(0,1),(2,3),
(0,1),(2,3),(0,1),(2,3)`, low nibble before high nibble. Each destination
receives the identical `fma.rn.f32(weight, BF16_to_FP32(activation), prior)`
sequence as `accumulate_row` in the ordinary source. The only removed repeated
operations are identical token-independent weight/scale decode and rounded
weight multiplication; all operations along each token's arithmetic dependency
chain retain operands, rounding mode, and order. Sharing their values does not
replace repeated FMA operations or combine accumulators.

Induct on ascending phase then pair: all chains begin at identical +0; each
corresponding FMA has identical arguments and therefore identical FP32 bits.
Consequently each finished chain matches ordinary. Reused `chain_sum` adds
positive zero, chain0, chain1, chain2, chain3 in that order. Reused
`warp_reduce_pair` adds shuffle-down partners at 16,8,4,2,1, with all 32 lanes
taking each active-token branch uniformly. It does not change the reduction
tree or split K. Lane zero finishes each channel with ordinary
`bf16_rn(add_rn(total, f32::from_bits(old_bf16 << 16)))`. In particular there is
no intermediate projection BF16 rounding before the residual add.

Both old residual values are loaded through plain `ld.global.u16` before either
channel is written. Moving these immutable, non-arithmetic reads from before the
mainloop to the epilogue changes no operands. Exact residual alias remains safe:
each `(token,channel)` has one writer and no other channel reads that element.
No `&mut` reference to an aliased device plane is constructed.

## Prior negative result and resource limits

Read `canonical-fp8-shared.md` and `canonical-shared-checkpoint.md` for the
earlier FP8 candidate. Named token fields alone did not prevent a 96-byte local
depot: generated PTX traced it to the ordinary iterator store helper. Its
constant-index replacement removed local traffic, but did not close the speed
gap. Retain that negative result; it is not evidence that this NVFP4 kernel is
fast or spill-free.

This candidate has literal token/channel/chain indices, including its epilogue,
and no token loop or addressable iterator array. Two phases of named activation
loads, decoded weight temporaries, and up to 40 FP32 accumulators still impose
register pressure. Compiler spills, rematerialized decode, occupancy loss, and
slower T5 execution remain possible. Weight loads are non-pure asm, but pure
decode/multiply can still be scheduled or duplicated by code generation.

The parent brief supplies the prior down comparison, approximately 62.7 us for
T5 independent row-lift versus 27.9 us verify. These are context, not a new
measurement or this candidate's result. The material change here is phase
weight-decode amortization across tokens, not merely grouping launches. Source
weight traffic/decode work is independent of active token count; activation
loads and FMA work still scale with tokens. No timing or performance claim is
made from those counts.

## Unsafe taxonomy disposition

Bracketed categories in source refer to this 14-category audit, not test passes.

| Category | Source obligation or disposition |
| --- | --- |
| 1. Aliasing | Raw pointers only; exact residual/out alias has read-before-own-write; other overlap forbidden. |
| 2. Data races | Unique lane-zero token/channel writers; immutable other planes; full-warp branches uniform. |
| 3. Dangling pointers | Caller keeps all active allocations live through stream completion. |
| 4. Uninitialized memory | Loads require initialized input/codes/scales/residual; accumulators and inactive loads start initialized. |
| 5. Invalid values | Integer bit patterns and f32/u16 values have valid Rust representations; finite arithmetic is contractual. |
| 6. Alignment | Input vector spans aligned to 16, codes to 8, scalar residual/out to 2; strides preserve each. |
| 7. Pin invariants | No Pin or self-referential object. |
| 8. FFI boundary | Exact eight-argument PTX ABI; matching pointer widths and launch contract are parent responsibilities. |
| 9. Send/Sync | No manual trait implementations or host sharing abstraction. |
| 10. Bounds | CTA guard before row multiplication, active guard before token pointers, 34 complete phases, two valid channels. |
| 11. Provenance | Pointer arithmetic preserves original allocations; integer pointer casts only supply GPU asm operands, never reconstruct Rust pointers. |
| 12. Free | No allocation, deallocation, or ownership transfer. |
| 13. Unsafe contracts | Inline asm target/instruction requirements and reused helper alignment/convergence contracts apply at each call. |
| 14. Unwinding | No explicit panic, allocation, runtime-indexed array, or fallible call; compile-time capacity assertion only. Generated code remains uninspected. |

Miri cannot execute this NVPTX inline assembly and was not run. Parent must use
real device checks and sanitizers rather than label this source argument Miri
clean or memory safe on hardware.

## Candidate asm records for parent inventory

The shared asm inventory was deliberately not edited under the two-file scope.
These records are ready for parent integration; all are inactive/uncompiled.

| Site | Instructions and memory effect | Authority / target |
| --- | --- | --- |
| `load_codes` | `ld.global.nc.L1::no_allocate.v2.u32`, aligned readonly 8 bytes | Ordinary `load_codes_stream`, NVPTX64 SM100a/SM120a |
| `load_scale` | `ld.global.nc.u8`, readonly 1 byte | Ordinary `load_scale_ordered`, same target |
| `load_pairs` | Two `ld.global.nc.v4.u32`, readonly 32 bytes | Ordinary `load_activation_pairs_nc`, same target |
| `decode_scale` | `cvt.u16.u32`, E4M3x2-to-FP16x2, mov halves, FP16-to-FP32 | Ordinary `e4m3_to_f32`, same target |
| `decode_word` | Four E2M1x2-to-FP16x2 conversions, unpack, eight FP16-to-FP32 | Ordinary `e2m1x8_to_f32`, requires FP4 target support |
| `fma_rn` | `fma.rn.f32`, registers only | Ordinary `fma_rn`, same target |
| `project` | `mov.u32 %ctaid.y/z`, registers only | Extra-CTA exclusion as in shared FP8 candidate |
| Reused helpers | X/thread coordinates; `mul.rn.f32`; `add.rn.f32`; plain lane-zero `ld.global.u16`; paired full-mask shuffles; `cvt.rn.bf16.f32`; raw u16 stores | Existing ordinary down and shared primitives, unchanged |

## Parent integration and disproof gates

No registration has been made. Parent can add the module beside the ordinary
NVFP4 modules and include it in existing device-source build inputs, without
changing ordinary exports or selectors. No helper visibility change is needed.
Parent should preserve normalized ordinary PTX, resolve all five new exports,
and inspect actual PTX/SASS for scalarization, loads/decode reuse, FMA/reduction
order, and local memory. Record actual registers/local bytes separately for
each capacity; do not infer zero spills from source.

The parent-owned operator must compare each active row against unchanged
ordinary K17408 down (not sliced verify as a bit oracle), all BF16 output bits,
distinct signed/nonuniform scales, every capacity and smaller active width,
N5120 plus multiple-of-16 boundary shapes, disjoint and exact residual alias,
two poisons, permuted tokens, inaccessible inactive suffixes, guards, and large
extra X plus extra Y/Z CTAs. Include cancellation-sensitive inputs that would
detect premature projection BF16 rounding. Run real memcheck, synccheck, and
racecheck before qualification. Any raw-total diagnostic belongs to the parent
and must not change this requested ABI. Only after exact comparison should the
parent measure alternating paired CUDA events against independent row-lift and
verify, retaining negative results and actual resources. Native/request quality
and performance remain separate gates.

Validation performed here: source comparison and structural audit only. No
compiler, PTX, GPU, sanitizer, identity, latency, or throughput result is implied.
The formatted module is 431 lines, below the requested 950-line ceiling;
each function is below 200 lines. All five entry invocations are present.
Arithmetic arrays are accessed only with literal indices; no executable
iterator, runtime token loop, or token-indexed accumulator array was found.
The file owns one responsibility, shared-token ordinary NVFP4 down. Its raw
pointer ABI and argument count are the requested device boundary, not a new
host API. No enum discrimination, heap allocation, or warning suppression was
introduced. Compiler diagnostics were not invoked because compilation/Cargo
belongs to the parent and was explicitly excluded from this slice.
# Inactive model application hook

`MESH_SPECIALIZE_CANONICAL_SHARED_DOWN=on` now has an explicit model hook under
`MESH_SPECIALIZE_CANONICAL_TARGET=on`. Both remain default off. Selecting the
child without its parent or using an unknown value fails admission. The hook
resolves the five existing token-capacity entries only when requested and
dispatches one CTA per 16 output channels, not one CTA per token. It preserves
the input/residual/output ABI and reports actual shared-down enqueue counts.
Ordinary M1 and prompt forwards are outside the canonical verify role.

The canonical MLP enqueues now live in `canonical_target/mlp.rs`, separating
their launch contracts from projection/convolution handle ownership. Host tests
and Linux check/Clippy pass, including the extraction. Native tests pass all
56 nearest canonical cases and warning-denying Clippy for both crates. The
immutable release build passed with unchanged source hashes. No operator, model, sanitizer, or performance pass is
claimed for this selector. The queued standalone guard/operator result must
pass before any model trial; no default promotion is made.

The checked follow-on script is staged under the owned remote inputs root as
`run-shared-down-model-proof.sh`, but has not been launched. It requires all 75
independent guard/oracle cases and a T5 kernel median below 0.99 of the actual
one-launch canonical token-row kernel before taking the GPU lock. The older
comparison against five ordinary launches is retained as attribution, not the
model-trial admission control. The new timing report includes all four arms:
serial ordinary, shared candidate, current optimized verify, and canonical
token rows. It then requires three focused
operator sanitizer completions, exact off/on retained-fused continuation checks
for both KV formats and graph modes, and two AB/BA 8192/256-output request
pairs per KV. Requests must preserve every ID and accepted-round count. The
script records request times without treating changed acceptance as a kernel
speedup. This is a planned gated experiment, not a result or promotion.

Focused sanitizer runs now use the existing explicit diagnostic safety scope.
For shared down this retains all five entry capacities, every active prefix,
random/cancellation/rounding-boundary patterns, alias, poison, and extra XYZ
guards in 45 one-channel-CTA cases. It omits the 144/5120-channel repetitions
and all timed loops. The default/full scope still runs all 75 cases and every
paired control measurement. This bounded safety evidence cannot replace the
full operator or affected-stack checks. The selector is not read by inference.
Linux check/Clippy and the native 56-test canonical suite pass. Both native
warning-denying Clippy runs and the immutable safety tool release build pass.

