# Small-row FP8 MLP fusion, first private batch

2026-10-13. Item 16 source delivery only. No host registration or dispatch changes.
GPU compilation, operator correctness, model quality, state equivalence, sanitizer
safety, occupancy, memory footprint, and speed are NOT qualified. GPU, driver,
clocks, and device toolchain are not measured. No new revision was committed;
the parent must pin the source revision and immutable trial overlay before testing.

## Frozen arithmetic

The candidate calls the original `fp8_a16_decode::mainloop` separately for gate
and up. This is genuine projection-plus-activation fusion, without shared-input
load reuse between projections. Every token uses the T1 four-chain schedule:
eight elements per lane, ascending 256-element phases, two-phase loop unroll,
chains initialized to zero, chain total initialized to zero and adding chains
0,1,2,3 in order, full-warp down shuffles 16,8,4,2,1 with RN additions.
Each total multiplies its represented signed BF16 scale with `mul.rn.f32`,
then rounds to BF16 RNE before activation.

Rounded gate goes through unchanged `silu::silu`, the stable FP64 polynomial
logistic implementation, then FP32 conversion, BF16 activated rounding, and
`mul.rn.f32` against rounded BF16 up. The entry writes FP32 SiLU, BF16 activated,
raw FP32 product, and BF16 RNE product. The bit-rounding helper follows
`mlp_activation::encode_bf16_rne`, including canonical NaN. It does not call
`silu_ninfer` or its FP32 approximate exponential.

Current `layers.rs::mlp` projects gate/up and calls `mlp_silu_product`.
For N=17408,K=5120, `verify_schedule.rs` selects SimtR2V16ST2/ST3 for rows2/3,
SimtR2V8PT4 for rows4, and sliced Fp8W16S1 for rows5. The candidate's reduction
differs from these. It is NOT an unchanged-arithmetic codegen-only candidate;
bit identity, general dot errors, and quality are not assumed. Final T1 and
every existing entry remain untouched.

## Exact parent integration manifest

Only new sources exist under `kernels/nvptx/fp8_mlp_verify_fused.rs` and its
`arithmetic.rs` child, `reference/fp8_mlp_verify_fused.rs` and its `projection.rs`
and `tests.rs` children, plus this finding. Ownership returns to parent now.

Parent device registration is a sibling `mod fp8_mlp_verify_fused;` beside
`fp8_a16_decode` and `silu` in `kernels/nvptx/probes.rs`. The source depends on
those existing sibling modules; it is not a standalone NVPTX compilation unit.
Parent host-reference registration is:

```rust
#[path = "../reference/fp8_mlp_verify_fused.rs"]
pub mod fp8_mlp_verify_fused_reference;
```

The reference additionally requires existing `entry_reference` and
`mlp_activation_reference`. No dependency or manifest change is needed.
The oracle independently decodes E4M3 and BF16 fields, accumulates a logical
FP64 dot, rounds that dot to FP32, multiplies the represented scale in FP32,
and rounds projections to BF16. This intentionally differs from the old
`fp8_a16_decode_reference`, which applies scale in FP64 before conversion.
Independent `mlp_activation_reference::run` uses stable host `f64::exp`, not
the device polynomial or a copied GPU reduction. It rejects projection and
activation overflow, not merely nonfinite inputs. No general GPU tolerance
has been chosen or relaxed.

Entry symbol and CUDA driver argument order are exactly:

```text
fp8_mlp_verify_fused(
 input:*const u16, gate_codes:*const u8, gate_scales:*const u16,
 up_codes:*const u8, up_scales:*const u16, output:*mut u16,
 silu_output:*mut f32, activated_output:*mut u16, unrounded_output:*mut f32,
 n:u32, k:u32, rows:u32)
```

Nine device addresses followed by three u32 scalars. No null diagnostic pointers.
Freeze grid `[ceil(N/16), rows, 1]`, block `[256,1,1]`, dynamic shared bytes 0.
Eight warps own two consecutive channels each; CTA y selects the token.
Device fixtures permit all positive N <=32768, including tails, and positive
K <=32768 divisible by256, rows2..=5. Parent model admission initially requires
FP8 gate/up, matching full row-major shapes N17408,K5120, rows2..=5, and a
separate explicit opt-in/default-off selector. Do not inherit decode-codegen-v2,
loads-first, paired GDN/attention, or large-row A8 SwiGLU admission.
Off/unset must preserve the current schedule; unknown selector values must fail.
Selector name and implementation remain parent-owned.

| Argument | Exact logical span | Required base alignment | Access |
| --- | --- | --- | --- |
| input | rows*K u16, 2*rows*K bytes, token-major | 16 bytes | immutable initialized finite BF16 |
| gate_codes, up_codes | each N*K u8, row-major | 8 bytes | immutable initialized finite E4M3FN |
| gate_scales, up_scales | each N u16, 2*N bytes | 2 bytes | immutable initialized finite signed BF16 |
| output, activated_output | each rows*N u16, 2*rows*N bytes | 2 bytes | write-only |
| silu_output, unrounded_output | each rows*N f32, 4*rows*N bytes | 4 bytes | write-only |

All four outputs are token-major, pairwise disjoint, and disjoint from every
input. Input read spans may alias each other only if both logical representations
and immutable lifetime contracts hold. All spans must be nonnull and allocated
through completion and every captured graph replay; no rebinding, reuse, free,
or mutation in flight. Parent validates extents/alignment before launch and
rejects nonfinite projection/SiLU/product or BF16 overflow before acceptance.
There is no status output. Finite inputs alone do not guarantee finite results.

Map output addresses to `m.activation[0..4]` in order
`[values,silu,activated,raw]`. No gate/up BF16 or raw projection arrays are written.
Independent operator diagnostics must compare both projections via separate
baseline launches plus all four fused outputs, with poisoned output buffers.
No intermediate launch may be omitted until arena lifetimes are repaired:
extend `post.x` and all actual gate/up read spans through the fused activation
write operation. Keep `mlp8.act.values` live through down projection/fused
linear-add consumption. Keep all four activation allocations mutually
disjoint and disjoint from `post.x`, read spans, and concurrent consumers;
retain diagnostics until checks finish. `program.rs::mlp_section` currently
ends `post.x` reads at gate/up projections, before activation writes, so merely
skipping those launches can make arena aliasing invalid. Parent must recompute
selected-plan uses and check eager/capture/replay addresses before dispatch.
Do not edit this planner from a private candidate worker.

## PTX and unsafe-site inventory for parent merge

New PTX sites are `arithmetic.rs::token_index` and `multiply_rn`. No new PTX
family beyond coordinate reads and RN multiply is introduced.

| Source site | PTX family | Invariants and independent evidence |
| --- | --- | --- |
| new arithmetic::token_index | mov.u32 %ctaid.y | register-only, no convergence requirement; token-distinguishing fixtures |
| new arithmetic::multiply_rn | mul.rn.f32 | register-only RN scale/product, no FTZ modifier; signed scale/subnormal/product fixtures |
| reused fp8_a16_decode::coordinates via warp_rows/warp_rows_at | mov.u32 %tid.x,%ctaid.x | 256 threads, 8 complete warps; channel-tail fixtures |
| reused load_codes via mainloop/phase | ld.global.nc.v2.u32 | immutable 8-byte aligned 8-byte packs within full N*K; tail row clamps to N-1 |
| reused load_activation_pairs via mainloop/phase | ld.global.v4.u32 | 16-byte aligned 16-byte packs within token K; K multiple256 preserves strides |
| reused load_scale | ld.global.nc.u16 | lane0 in-range N only, 2-byte aligned live immutable scales |
| reused e4m3x2_to_f32x2 | cvt.u16.u32; cvt.rn.f16x2.e4m3x2; mov.b32; cvt.f32.f16 | finite E4M3FN, exact FP16/FP32 representation, SM89+ requirement inherited |
| reused fma_rn via accumulate_pair/row/rows | fma.rn.f32 | four original independent chains, register-only; bounded dyadic fixtures, general errors pending |
| reused add_rn via chain_total/warp_reduce_sum | add.rn.f32 | ordered zero+chains0..3 and reduction adds; logical oracle does not emulate reduction |
| reused warp_reduce_sum | shfl.sync.down.b32 full mask | all 32 lanes execute each shuffle for both slots; exits warp-uniform, lane0 predicate after reductions |
| reused bf16_rn | cvt.rn.bf16.f32 | register-only RNE gate/up boundary; even/odd tie fixtures |

Stable `silu::silu`/`exp_negative_magnitude` contain no inline PTX on this
path; compiler-emitted FP64 arithmetic and conversions still need inspection.
`silu_ninfer`, baseline mul_rn, v2/stream/nc-lane0/static/loads-first helpers,
MMA, cp.async, TMA, barriers, and atomics are NOT used.
BF16 unpack and activated/product encode are Rust bit operations.
Raw stores emit compiler-generated scalar global writes, not inline PTX.

New entry unsafe sites: token input offset has token<rows and aligned K stride;
gate/up mainloop calls use full live matrices and uniform warps; scale pointer
offsets are channel<N with element alignment; four stores use unique lane0
ownership of token*N+channel. Reused mainloop source pointer construction and
phase calls retain original clamping, phase bounds, and pointer provenance.
Outputs never read uninitialized memory. There is no block barrier, so fully
masked warps may return while valid warps continue. The second channel's loads
clamp to N-1 but its stores mask independently. Parent should transfer this
complete inventory to the shared asm inventory when integrating.

Source-declared static shared memory is 0; dynamic shared is 0; scratch workspace
is 0; no dynamic allocation occurs on device. Per-thread source holds two
2x4 FP32 accumulator arrays, reductions, and scalar activation temporaries.
This is NOT a register-count/stack/spill claim: compiler allocation, constant
table placement, occupancy, local memory, and generated resources are unmeasured.
Output payload is 12*rows*N bytes. No memory-saving or launch-speed claim follows.

## Checks and remaining gates

Reference test sources were written before device source. Fixtures cover all
rows2..5 x N15/16/17/31/32/33, token-distinguishing signed inputs, signed scales,
FP64 cancellation, E4M3 and BF16 subnormals, signed zeros, BF16 even/odd ties,
last K elements for K256/512/768/32768, and invalid dimensions/extents/nonfinite
input/code/scale. Sparse dyadic expected projections and rounded products are
hand-checked. The cancellation fixture is an oracle test, not a claim that T1
matches it for arbitrary inputs. General FP64 sums are not exact real arithmetic.

Only scoped Rust 2024 rustfmt and LSP requests are permitted in this delivery.
Rustfmt parsing/formatting succeeded. LSP provides no linked-crate type proof:
all five Rust files report unlinked-file hints on the final check; initial
reference requests returned no diagnostics. Markdown has no configured LSP.
Tests, Cargo, Miri, PTX build,
and GPU execution were NOT run. NVPTX inline assembly cannot be certified by
host Miri. Parent owns serial host tests, NVPTX compilation, generated PTX/SASS
and resources, independent GPU operators, and all trial evidence.

Before promotion require unfiltered graph/eager memcheck, synccheck, and racecheck;
operator comparisons without post-hoc relaxed budgets; real N17408/K5120 cases;
verify logits/state, forced acceptance/rejection, rollback, EOS and cursor checks;
long quality/NLL and determinism at matched KV dtype; peak-memory checks; and
seven alternating full-request control/candidate pairs including combined MTP.
Token identity does not close state, NLL, safety, or performance gates.
Preserve all historical failures and every new failed receipt.

Source removed in this change (refactor(mesh-specialize): drop unregistered device candidate sources); see git history.
