# Canonical FP8 token-row projection, source checkpoint

Status: inactive candidate, operator and sanitizer PASS, 2026-10-25. Parent
installed standalone host/device/CLI registration; no target dispatch changed.
This is the first projection slice of `/tmp/ninfer-parity-ulw.eusdSw/canonical-verify-design.md`,
not a repair or qualification of complete MTP identity or throughput.

## Mechanism

`kernels/nvptx/fp8_a16_token_rows.rs::fp8_a16_token_rows` uses grid.y as the
token coordinate and rebases dense BF16 input by token*K, BF16 output and raw
FP32 output by token*N. Weights/scales are shared immutable inputs. Block size
is exactly 256, eight warps and two channels per warp. The existing dynamic-K
`fp8_a16_decode::mainloop` is reused directly. The only semantic edit to ordinary
decode extracts its existing reduction/store loop into inline `store_projection`.
Chain summation, five shuffle levels, BF16 scale multiplication, FP32 store,
and final BF16 RN store retain their order. Channel tail reads remain clamped
and stores remain guarded. Inactive token CTAs return before pointer arithmetic.
Parent found that extracting the ordinary epilogue changed predicate codegen.
The ordinary entry's original inline loop was restored. Its PTX and the paired
ordinary entry now match the retained originals after local-label normalization.
The candidate still reuses the exact mainloop and identical store helper.

## Operator contract and coverage

`src/kernels/canonical_fp8_rows.rs::check(ptx: &str, device: i32)` calls the
Linux CUDA trial, with an explicit error elsewhere. `geometry(N,K,T)` rejects
unsupported shapes; it does not choose a fallback. T is 1..=5, K is a positive
multiple of 256, and N is positive. This is a standalone operator call, never
an automatic runtime path.

The trial calls actual `fp8_a16_decode` separately for EVERY supplied token and
compares EVERY channel's raw FP32 bits and BF16 bits against the single lifted
launch. Diagnostic ordinary launches are the only host token loop; no target
forward loop or production dispatch is added.

There are 535 cases: K=256/512/5120/6144/17408 crossed with
N=1/2/15/16/17/31/33, T=1..5 and random-finite/cancellation/BF16-boundary
patterns, plus N=6144/10240, K=5120, T=1..5 random-finite cases.
Each runs twice with fresh allocations, poison 0xff then 0xa5, reversed token
order, and changed unused input suffix. The second result must equal the reversed
first result bitwise, as well as its own separately launched ordinary control.
256-byte guards surround each allocation; six output rows are allocated, only
T may change. One excess X CTA and one excess Y CTA exercise early exits.
Input/weight/scale bytes must remain unchanged, all output words must be written,
finite, and BF16 RN of their raw value. Both output planes and all unused rows
are checked. Poison sentinel collision is excluded by these bounded fixtures.

`reference/canonical_fp8_rows.rs` independently decodes E4M3FN, multiplies BF16
operands in FP64, accumulates value and absolute term sum, and applies represented
BF16 scales. All channels at N<=17 and at most 17 sampled channels otherwise
are checked for EACH token against both GPU implementations. This avoids a
full model-sized CPU matrix product while retaining full GPU bit comparisons.
The largest weight payload is 52,428,800 bytes, released before the next case.
Tolerance is the existing `verify_small_t_trial/bound.rs` SIMT formula,
`[gamma(K/32+7)+K*2^-52]*sum(abs(terms))*abs(scale)`, epsilon=2^-23.
No extra margin or BF16-bit waiver is added to GPU identity.

Pure tests next to the sources cover launch rejection and geometry, signed
even/odd BF16 ties, FP64 cancellation residuals, E4M3 finite/NaN decoding,
bounded channel sampling, the exact existing tolerance, and comparison failure
on a single raw-bit or BF16-bit corruption. CUDA-trial pure tests compile only
on the Linux CUDA module path. None of these tests was run in this worker.

## Standalone integration

1. Register device sibling `mod fp8_a16_token_rows;` beside `fp8_a16_decode`
   in the generated NVPTX crate/module loader and include the source in its
   dependency inventory. Export PTX symbol `fp8_a16_token_rows`.
2. Add `pub mod canonical_fp8_rows;` to `src/kernels.rs` and
   `pub(super) mod canonical_fp8_rows_trial;` to `src/kernels/cuda/mod.rs`.
   The host module already includes the independent reference using its own
   `#[path = "../../reference/canonical_fp8_rows.rs"]`; no lib.rs edit is needed.
3. Add CLI branch `canonical-fp8-rows-check` in `tools/xtask/src/specialize.rs`
   using `probe::run_probe(rest, mesh_specialize::kernels::canonical_fp8_rows::check)`.
   Existing `tools/xtask/src/specialize/probe.rs::run_probe` supplies PTX hashing,
   create-new report output, and failure exit when `all_passed` is not true.
4. Add asm inventory entry for `%ctaid.y` token addressing, citing the device
   file and `reference/canonical_fp8_rows.rs`; all arithmetic PTX is reused from
   the ordinary kernel. Keep candidate absent from default runtime dispatch.
5. Build/register on the pinned Linux SM120 stack, then invoke the new probe
   with `--ptx PATH --device ORDINAL --output NEW_FILE`, in precisely that order.
   No shape/environment selector is required. The command is unavailable until
   the parent performs registration.

Device ABI, in order: five pointers `input:u16*, weight:u8*, scale:u16*,
out:u16*, raw:f32*`, then `n:u32, k:u32, tokens:u32`. Natural grid is
`[ceil(N/16),T,1]`, block `[256,1,1]`, dynamic shared bytes zero. The operator
deliberately overlaunches only for guard checks. Ordinary control ABI omits T.

Reports return actual CUDA `ordinary_resources` and `candidate_resources`
with registers, static_shared_bytes, local_bytes, max_threads_per_block, plus
device, jit_log, geometry, case_count and all_passed. Cases include two variants,
launch/CTA counts, unwritten_words, guard and input checks, and per-token raw/BF16
bit mismatches, finite/RN/permutation checks, sampled oracle channels, checked
value counts, over-bound counts, max error and worst error/bound. These are
software comparison/launch counters, not hardware performance counters.

## Verification and remaining gates

Parent registered and built host and pinned NVPTX. Seven host tests passed;
native Linux ran all nine including raw-only and BF16-only corruption checks.
Cross-Linux and native warning-denying Clippy passed. The first Clippy attempt
caught a manual divisibility expression; it was corrected without suppression.

The actual operator passed all 535 cases, 1,070 variants and 3,210 token rows.
There were zero raw-bit or BF16-bit mismatches, zero independent-oracle failures,
and intact guards and unused rows. Worst error/bound was 0.023803. Both ordinary
and candidate used 40 registers, zero local bytes, and zero static shared bytes.

All 535 cases also passed under memcheck and synccheck with zero errors, and
racecheck with zero hazards, errors, or warnings. Actual summaries were read.
These safety checks apply to the standalone projection, not the model stack.
The original multi-megabyte operator JSON is retained outside tracked evidence;
the final evidence pack still needs bounded chunks.

Seven alternating event batches now measured four real projection shapes at
T1..5. At T5 the canonical row lift costs 0.686-0.791 of five separate M1
launches, but 2.54-2.86 times the sliced-W16 projection. For N10240/K5120,
canonical is 40.896 us versus 15.912 us sliced; N6144/K5120 is 26.817 us
versus 10.569 us. These are synthetic GPU projection events, not request
timings. Exact row independence alone does not preserve current verify speed.
No default or runtime dispatch is changed; a shared-weight exact multi-token
implementation needs its own proof and measurement.

No model throughput is established. Broader canonical operators
and unchanged 8192/256/MTP4 and BF16/eager 2047 identity gates remain outside
this slice. Tie/output selection is untouched; no candidate default is enabled.
