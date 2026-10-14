# Private K17408 four-phase loads-first candidate

Status: source and independent reference/tests prepared, not compiled or executed.
Continuation item 11. No selector, dispatch, registry, shared helper, K6144,
teacher, norm, PLAN, or index changes. Parent owns integration and all builds/runs.
Working tree: `/Users/ndizazzo/dev/worktrees/ninfer-direct-runtime`.
Source inspection date: 2026-10-13. Current revision not queried in this worker;
parent must record immutable baseline revision and owned overlay hashes.
Historical checkpoint `20315d79ba8bc74f1f7d35049638247335ff9e03` is not asserted
to be the current revision. Device, driver, toolchain, clocks: not measured.

## Actual baseline and distinct change

Read `fp8_a16_linear_add.rs`, `fp8_a16_decode.rs`, stream host `fp8_a16.rs`,
`reference/fp8_a16_decode.rs`, static-K findings, assembly inventory, and the
continuation item 11. Baseline `mainloop_static::<17408>` already has ordered
two-phase loads, a rolled 34-iteration loop, and the original arithmetic order.
It is not a load-then-FMA-per-phase baseline. Historical static-K findings report
38 registers/no spills and 57.32 us for K17408; these are not new measurements.
The retained historical SASS can name the dynamic entry, so refresh exact entries.

New entry `fp8_a16_linear_add_decode_k17408_loads_first` uses 17 iterations of
four 256-column phases. Eight code-vector loads and four coherent activation
vector loads appear before the first accumulation call in each source iteration.
Cache policy stays `ld.global.nc.v2.u32` for codes and `ld.global.v4.u32` for
activations. Loads omit `pure`. The opaque trip count retains the existing
rolled-loop technique. LLVM/ptxas may still schedule register arithmetic between
loads: source order alone is not proof of twelve consecutive LDGs in SASS.
The parent must reject a compiled candidate indistinguishable from baseline.

Private accumulation helpers use the same FP8-pair conversion and four FMA
chains. Each chain sees phase 0 through 67 in order and element 0/4, 1/5, 2/6,
or 3/7 within each phase. Existing `chain_total` and `warp_reduce_sum` are reused
without alteration. Rows finish sequentially, without paired reductions or early
scale loads. Epilogue is `bf16_rn(fma_rn(total, scale, residual_bf16_as_f32))`.

## Frozen launch and memory contract

Seven arguments, in order: `input: *const u16`, `weight: *const u8`,
`weight_scale: *const u16`, `residual: *const u16`, `out: *mut u16`, `n: u32`,
`k: u32`. Host must validate K=17408; device accepts and ignores the last argument.
Grid `[ceil(n/16),1,1]`, block `[256,1,1]`, shared memory zero, scratch zero.
Nonzero N, input 16-byte aligned, codes 8-byte aligned, other pointers 2-byte
aligned. Finite immutable input/codes/scales; residual/output allocation lives
through completion. Other pointer pairs disjoint; exact `out == residual` allowed,
partial overlap forbidden. Coherent residual read precedes its same-thread store.

Unlike existing static entry, candidate permits N tails. Whole out-of-range warps
exit uniformly before shuffles. Odd second-row code loads clamp to N-1, but no
out-of-range scale/residual load or store occurs. Clamping only reads immutable
weights, never another warp's aliased residual. All 32 lanes of an active warp
execute all five shuffle levels. Pointers advance only if another batch remains;
no final lane-relative activation pointer is formed past the allocation.

## Reference and prepared checks

`reference/fp8_add_k17408_loads_first.rs` has safe slice boundary validation,
an exact schedule model `exact(Inputs)`, and sequential FP64 `oracle(Inputs)`.
Neither imports device code or calls baseline helpers. Logical E4M3 field decoding
and integer BF16 RNE are independent of hardware conversion instructions.
Exact model yields totals, fused FP32 values, and BF16 output for diagnostic checks.
FP64-dot results can differ under cancellation; never substitute a tolerance for
exact baseline/candidate output-bit equality.

Prepared tests cover signed/zero scales and final K phase at N=1/2/3/15/16/17/
31/32/33/65, same-chain four-phase cancellation, residual RNE ties, premature
projection BF16 rounding, genuine fused-versus-unfused FP32 product cancellation,
signed zeros/subnormal/extreme codes, wrong K, and NaN code rejection.
Fixture functions `signed_tail`, `cancellation`, `residual_rounding`, and `patterned`
return owned CPU data usable by a parent device checker. Cancellation intentionally
expects exact FP32 1 versus FP64 2, proving these are separate checks.

Tests are not registered because the worker cannot edit `src/lib.rs`. Parent can
include the reference via `#[path]` in its test driver before any device tests.
The file uses only std/core and can also be compiled directly with
`rustc --edition=2024 --test crates/mesh-specialize/reference/fp8_add_k17408_loads_first.rs -o <private-test-binary>`.
Run that binary first. These commands are prepared, NOT RUN by this worker.
Device main module must include the candidate as a sibling of `fp8_a16_decode`.
No shared export changes are needed.

## Inventory rows ready for parent merge

| Private site | Instruction | Independent check |
| --- | --- | --- |
| `loads.rs::codes` | ordered `ld.global.nc.v2.u32`, default L1 policy | final-phase/signed/tail and patterned fixtures |
| `loads.rs::activations` | ordered coherent `ld.global.v4.u32` | eight BF16 columns/lane, exact schedule |
| `loads.rs::iterations` | opaque `mov.u32` of 17 | 17*1024=17408; final-column fixture |
| `accumulation.rs::weights` | `cvt.u16.u32`, `cvt.rn.f16x2.e4m3x2`, `mov.b32`, `cvt.f32.f16` | logical signed/subnormal/extreme codec test |
| reused `fp8_a16_decode` sites | coordinates, FMA/add, chain sum, DOWN shuffle, scale load, coherent residual load, BF16 RNE | independent exact model, FP64 oracle, cancellation/tie/FMA fixtures |

SM89+ FP8 conversion required, intended qualification on parent's SM120a device.
No barrier, tensor core, shared-memory, async-copy, or new reduction sites.
Inventory is staged here only; parent owns `KNOWLEDGE/asm-inventory.md`.

## Resource and qualification handoff

Four phases keep 32 packed u32 load results live before consumption, versus
16 for two phases, plus eight accumulators and addresses. This may raise register
pressure or spill; there is no source-level register-count guarantee. Local-memory
use, registers, occupancy, instruction count, actual issue order and SASS: NOT RUN.
Capture ptxas resources and exact-entry SASS for baseline K17408, candidate, and
unchanged K6144; hash source/PTX/cubin/binary with immutable model/environment IDs.

Before timing: execute reference tests, then exact BF16 comparisons against
dynamic baseline for tails and static baseline for full CTAs, both out-of-place
and in-place residual, with two output poisons plus guard canaries. Use all
prepared fixtures and actual final-eight-layer down projections. Compare mixed
patterned data to the exact model, with FP64 discrepancies reported separately.
Wrong K must fail in the parent's host admission, not by reading device buffers.
Run unfiltered memcheck/racecheck/synccheck, eager and graph where integrated.
Miri cannot execute NVPTX inline asm; CPU reference can run under Miri, actual
device pointers and aliasing require the real device sanitizer gates.

Then parent runs unchanged-default versus isolated K17408 candidate, seven
alternating independent request pairs, including final-eight layers and fixed
capacity40960. K6144 stays baseline. Record full logits/IDs/quality and resources
before considering promotion. Prior aggregate decode-codegen v2 regression
of -4.6% is retained evidence, not a result for this isolated candidate.

Worker validation: source inspection and LSP requests only. Device files returned
`unlinked-file`, not semantic validation. Cargo, rustc tests, GPU, SSH, performance,
sanitizers, and Git operations were not run. No speed, bit-identity execution,
spill-free, or safety PASS claim.

## Qualification 2026-10-14

Evidence is retained in [K17408 loads-first qualification](../evidence/k17408-loads-first-20261014/).
The xtask SHA-256 is `3b13643ada2d9292f8cd7f31e71017d77b7e77111a6a813a891416cdc52f90b0`;
`probes.ptx` SHA-256 is `08010b9033568d97007670079f54004d74c0f842e8970ddab6a9ce64d49378eb`.

- Safety: normal 128/128 PASS; operator-a memcheck reports 0 errors. Operator-b
  synccheck reports 0 errors and racecheck 0 hazards. Operator-a exited 1 because
  its runner ended with `rg ... && return 4` under `set -e`; the -b script fixes it.
- Token identity flag OFF versus ON: 12/12 cases (prompts 512/2048 x bf16/fp8 x
  off/mtp1/mtp4), with all 3072 IDs identical.
- qwen-model-score 512/256: logits hashes are bit-identical on four streams and
  mean_nll is 1.6211713195 on both sides. Long-window 4096/2048 and 8192/4096
  was NOT RUN: `MAX_CONTEXT=512` in `tools/xtask/src/specialize/model_score.rs`.
  Receipts are in quality-a. Because arithmetic is bit-identical, the long-window
  gate is moot for this candidate.
- Timing used seven AB/BA pairs, OFF baseline versus ON. pairs-a: mtp1@512 PASS
  (decode about +0.08%, CI-supported), mtp1@2048 PASS, mtp4@2048 PASS with no
  gain, mtp4@512 FAIL. Its mtp0 cells were invalid because the harness read
  `speculation_mode` from the wrong field; pairs-b fixes this. pairs-b: mtp0@512
  FAIL (decode 74.0198->73.9779, 0.99943; full_request 1.00075), mtp0@2048 FAIL
  (decode 73.5652->73.5113, 0.99927; full_request 1.00065), and mtp4@512 parity
  (the prior failure did not reproduce). `report_gate` exited 1 in both runs.
- Decision: REJECTED as default. `MESH_SPECIALIZE_FP8_ADD_K17408_CODEGEN` stays
  opt-in with the baseline as default. No gain is claimed; all effects are under
  0.1%, and plain decode (mtp0) regresses reproducibly.
