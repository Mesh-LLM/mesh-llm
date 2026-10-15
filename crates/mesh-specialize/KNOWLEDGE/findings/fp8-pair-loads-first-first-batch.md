# Private FP8 pair loads-first candidate

Status: source and independent reference/tests ready for parent integration.
No host build, PTX build, test execution, GPU, sanitizer, SASS, quality, or timing
qualification was run by this worker. No quality or speed claim. Date: 2026-10-13.
Revision: uncommitted private files in the parent-owned worktree; exact revision
and owned-overlay hashes must be bound by the parent before qualification.
Model/recipe, GPU architecture, driver, toolchain, and clocks: not measured.

## Exact change

`kernels/nvptx/fp8_pair_loads_first.rs` exports only
`fp8_a16_decode_pair_loads_first`, with the baseline twelve arguments in order:
`input, weight0, scale0, out0, unrounded0, n0, weight1, scale1, out1,
unrounded1, n1, k`. Pointer types and integer types match the baseline pair.
Grid is `ceil(n0/16) + ceil(n1/16)`, block is 256. Matrix selection and local
block rebasing match the baseline. Inactive warps exit uniformly, odd final rows
clamp weight loads to the final valid row, and only valid rows store.

The private `fp8_pair_loads_first/mainloop.rs` implements genuine four-phase
loads-first batches, then two- and one-phase remainders. Every phase loads row 0
codes, row 1 codes, then activation pairs. All batch loads precede batch math in
source. Loads omit `pure`, as in the existing `mainloop_v2`; weights use
`ld.global.nc.L1::no_allocate.v2.u32`, activations use `ld.global.nc.v4.u32`.
This candidate changes cache policy and activation load form as well as batching.
It is not a cache-policy-neutral experiment and is not a wrapper around baseline.
Emitted PTX/SASS must confirm the actual instruction schedule before any claim.

Each row retains four FP32 RN FMA chains, element-to-chain mapping `element % 4`,
increasing phase order, and two updates per chain per phase. The entry reuses
unchanged `chain_total`, `warp_reduce_sum`, `load_scale`, and `bf16_rn`. Row 0's
reduction precedes row 1's, with shuffle distances 16, 8, 4, 2, 1. Scaling is
explicit `mul.rn.f32`, followed by optional raw FP32 and BF16 RNE stores. Either
raw pointer may independently be null. Scales are not eagerly loaded.
Aggregate CODEGEN v2, SiLU, dispatch, registries, and shared helpers are unchanged.

Unlike existing `mainloop_v2`, the private loop retains base lane pointers and
forms phase-offset pointers only for valid loads. Advancing an input pointer by
four phases after the final batch would leave nonzero lanes beyond one-past K;
the candidate avoids that pointer-arithmetic obligation without editing helpers.

## Independent arithmetic and tests

`reference/fp8_pair_loads_first.rs` accepts a shared BF16 input and two `Matrix`
views. Scale counts determine independent N values. It validates finite input,
codes, scales, and exact extents; K must be a nonzero multiple of 256.
`arithmetic.rs` decodes logical E4M3 fields, emulates each lane's FP32 FMA chains,
chain summation, and snapshot-based shuffle-down levels. It also computes an
independent FP64 dot with represented BF16 scales. Neither path calls device
helpers or reads device source. FP64 is a mathematical comparison, not an
exact-bit target for cancellation-sensitive baseline arithmetic.

Tests cover signed activations/weights, positive/negative nonzero scales, both
matrices with distinct odd tails N=17/19, positive/negative zero scales, K phase
counts 1..8, cancellation across phases at K=1792, BF16 even/odd midpoint ties,
and rejection of NaN in the second matrix. The cancellation fixture expects
baseline FP32 outputs 1/2 while the independent FP64 values are 2/4.
CPU tests do not validate device tail loads, launch rebasing, raw-null stores,
or generated scheduling; those require the parent's operator trial.

## Parent integration and inventory

Add a sibling device module declaration for `fp8_pair_loads_first`; retain the
existing `fp8_a16_decode` module so unchanged arithmetic helpers resolve. Add a
host reference path module for `reference/fp8_pair_loads_first.rs` to include its
tests. The worker intentionally changed neither registry.

New direct PTX sites for the parent inventory:

| File and function | Instructions | Independent reference |
| --- | --- | --- |
| `fp8_pair_loads_first.rs::fp8_a16_decode_pair_loads_first` | CTA register read; `mul.rn.f32` | scheduled FP32 reference and scaled FP64 dot |
| `fp8_pair_loads_first/mainloop.rs::load_codes` | ordered streaming `ld.global.nc.L1::no_allocate.v2.u32` | logical E4M3 row indexing |
| `fp8_pair_loads_first/mainloop.rs::load_pairs` | ordered `ld.global.nc.v4.u32` | BF16 activation indexing |
| `fp8_pair_loads_first/mainloop.rs::decode_codes` | E4M3x2 to FP16x2 to FP32 conversion | logical sign/exponent/fraction decode |

LSP diagnostics were requested for every Rust file. Each returned only an
`unlinked-file` hint, which does not certify compilation or type correctness.
Parent owns build/test commands, exact-entry PTX/SASS/register/spill receipts,
two-poison operator trials with raw-null combinations and both tails, all three
device sanitizers, real-weight identity, and seven alternating paired requests.
Miri cannot execute NVPTX inline assembly; device sanitizers remain required.

Durable rule: isolate one pair entry without changing aggregate codegen or
arithmetic, and qualify its emitted schedule independently of source intent.
