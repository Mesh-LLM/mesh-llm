# Shared-token ordinary NVFP4 SwiGLU candidate

Status: inactive operator diagnostic. No model selector or promotion exists.
`nvfp4_swiglu_shared_t1..t5` share decoded gate/up phase weights across named
independent ordinary accumulator chains. K is 5120, the model output width is
17408, and the natural grid is `[n/8,1,1]` with 256 threads. Runtime active
tokens must fit the selected capacity. Extra XYZ CTAs and invalid active counts
return before memory access. All input/weight/output planes are disjoint.

The candidate retains separate rounded scale-times-inverse and weight products,
the ordinary four FMA chains, ten-phase traversal, gate-then-up reductions,
FP32 SiLU, and final BF16 rounding. Each matrix keeps its own inverse divisor.
Parent read the complete candidate and compared these operations against the
actual loads-first ordinary source. Source invariants are not hardware proof.

`nvfp4-swiglu-shared-check` reuses the existing independent FP64 Fixture oracle
and unchanged numerical limits. Full scope checks 75 cases over all entry
capacities and active prefixes, three adversarial patterns, channel-tail shapes,
token reversal, output poison, immutable inputs, and extra XYZ grids. Random
SwiGLU fixtures use different gate/up divisors. Seven alternating event pairs
compare serial ordinary, the candidate, and the actual one-launch token-row
control. Safety scope keeps 45 small cases and omits timings. Model inference
does not read that diagnostic scope.

The inline assembly sites are packed immutable code/scale loads, aligned
activation vectors, FP4/FP8 conversion, rounded FP32 multiply/add/FMA, full-warp
shuffle reduction, ordinary SiLU, BF16 conversion, and CTA-coordinate reads.
Every device unsafe block documents alignment, extent, lifetime, and exclusive
output ownership. There is no shared memory, barrier, inter-token reduction,
host allocation, or new FFI. Miri cannot execute this device inline assembly;
real operator comparisons and Compute Sanitizer remain required.

Rust PTX compilation passed. All five emitted entries have zero textual local
memory sites. PTX SHA-256 is
`ae29ce507e1bd93a8af0f0680482a3928b5147c0a5f160e07f621ca9a277811d`.
Ordinary loads-first SwiGLU, lifted SwiGLU, ordinary down, shared-down T5, and
ordinary FP8 decode entry bodies are exactly unchanged against the previous
immutable PTX. These are PTX observations, not final JIT register/spill results.
Host tests, Linux check/Clippy, and host xtask Clippy pass. Native tests pass all
56 nearest canonical cases. Both native Clippy runs and the release tool build
pass, with source hashes unchanged across compilation. All 220 Rust device
source files and the exact build/PTX receipt are preserved beside the immutable
bundle. The full 75-case operator and actual-control timing run is queued.

The checker now also records rejected zero and over-capacity token counts for
each entry, requiring every guarded input, weight, residual, and output buffer
to remain unchanged. `nvfp4-shared-token-guards-check` exposes just these checks
for all five down and five SwiGLU capacities. The already queued operator tool
predates this added guard coverage and must not be reported as covering it.
Native build and hardware execution of this guard-only command remain pending.

Actual resources, operator/sanitizer execution, real model identity, quality,
and performance are not yet established. The scoped worker
handoff is retained in the owned temporary evidence root. Existing ordinary and
shared-down entries remain controls; no negative result is discarded.
