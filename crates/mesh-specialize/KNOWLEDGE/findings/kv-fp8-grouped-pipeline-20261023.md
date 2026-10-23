# Grouped FP8 attention pipeline, 2026-10-23

Lane F1, base 1b7948d4c. `MESH_SPECIALIZE_KV_FP8_GROUPED=off|on` stays
default off and CHANGED relative to the software attention path. The OFF dispatch,
append, split rule, launch ABI, and independent operator check are untouched.

## Design

The grouped kernel now copies 32-key K/V code tiles through the existing 16-byte
`cp.async.cg` helper into XOR-swizzled shared memory. It gathers FP16 scales once
per key into exact FP32 shared words. Invalid tail rows get zero codes and scales
without forming out-of-range global pointers. QK reads shared code words instead
of issuing global code loads in each MMA step.

Warps 0/1 own QK and online softmax for the two 16-row fragments. Warps 2/3
convert shared V codes with the existing hardware E4M3-to-F16 conversion and
FP32 scaling while QK runs. Producers publish both high and low F16 probability
fragments and the two row rescaling factors. The P exchange is component-major,
so a warp's shared word accesses are contiguous rather than 64-byte strided.
All four warps perform PV with the original channel-half ownership. Only producer
warps write maximum and denominator metadata, as before.

The first tile is committed, waited, and published before the loop. A CTA barrier
after QK/softmax and V conversion ends all reads of current codes and scales.
All threads then issue the next tile into those same code buffers before current
PV, whose only shared operands are P and FP16 V. The loop-end wait and CTA barrier
publish the next codes and finish current PV reads before the next V conversion.
The last tile issues no extra load. No double-buffered code arena is needed.

This follows NInfer 64d10fbf, read-only reference paths under `src/`:

- `ops/softmax_attention/kernels/causal/fp8/grouped_mma.cuh:276-298`,
  code staging; `:433-445`, loader warps; `:451-457,496`, prefetch and wait.
- `ops/softmax_attention/kernels/causal/fp8/schedule.cuh` and
  `ops/softmax_attention/dense/causal_cache/fp8/instances.h:8-16`, producer/consumer
  ownership. We retain 128 threads and 32 keys rather than copy its larger schedule.

The numerical sequence is unchanged: per-row query quantization, FP8 QK,
scale products, causal online softmax, high/low probability split, accumulator
rescale, then the same ordered F16 PV MMAs. Metadata stays lane-local until the
original quad reduction in store. Warp specialization removes duplicate QK work;
it does not adopt NInfer's single-half P representation.

## Resources and validation limits

Named static shared allocation grows from 25,728 to 46,592 bytes. Dynamic shared
memory remains zero. Even adding the existing 1,024-byte Hadamard scratch is
47,616 bytes, below 49,152; no launch attribute or host dispatch change is needed.
PTX assembler allocation, physical register count, and spills require Carrack.
Baseline ptxas reported 165 registers, no spills. Expected effect: fewer global
address temporaries and shorter P lifetimes across prefetch; the 64 accumulator
registers per thread remain. Warp specialization does not by itself reduce the
CTA-wide allocated register count, and a lower count is not yet measured.

The unchanged `xtask specialize kv-fp8-grouped-check` compares append/partial/reduce
against independent host FP64 attention over inverse-rotated K and decoded V,
rows 1..5, past 0/2047/8191/32767, eager and device-position entries. Maximum absolute
error stays 2e-2; mean absolute error stays 2e-3. GPU execution, compute-sanitizer,
ptxas, model quality, and paired performance are NOTRUN on the Mac lane host.
Miri cannot execute NVPTX inline assembly. The lane handoff records local check
exit codes and the emitted PTX inspection.

Expect shorter grouped decode/verify tile time, especially where the unpipelined
M3 regressed at 512/8K. Do not claim a speedup before paired GPU measurements.
Larger shared usage may reduce CTA residency, and serial query preparation is
unchanged. The 128/256-key split budget and cap of 85 remain unchanged.

## Local receipt

All six lane gates exited 0 through the foreground Cargo slot: package formatting,
native and x86_64 Linux mesh-specialize Clippy with warnings denied, 926 library
tests, native xtask Clippy with warnings denied, and the nightly-2026-09-25
SM120a NVPTX release build. Workspace formatting and standalone device rustfmt
checks also exited 0. PTX contains one module-scope grouped shared declaration,
both grouped entry points, and four cp.async copy sites plus two commit/wait sites
per entry. Neither grouped entry declares local memory; this does not establish
ptxas spill behavior. The code swizzle covers all 8,192 bytes exactly once and the
P exchange covers all 1,024 words without overlap.

The NVPTX build emitted seven existing warnings in untouched
`fp8_a8_prefill_tma_tiles.rs` and `native_mtp_q8_projection/instructions.rs`.
Rust-analyzer reported array-index errors in the separately built device crate;
the required target-specific build passed, including those sites.

The additional repository no-console gate exited 1 on pre-existing, tracked
`KNOWLEDGE/evidence/selected-recurrence-reference-20261017/originals/main.rs`
lines 78, 266, and 284. No lane source contains console output. Those evidence
files are untouched. Building that gate also reported existing aws-lc archive
macOS deployment-target linker warnings. These are not failures of the six
required lane gates.
