# Prompt attention next batch, 2026-10-26

## Decision

Run one bounded, shape-matched producer/merge attribution experiment on the
current default FP8 prompt path against pinned NInfer. There is no justified
new kernel or selector change yet. Packed V expansion, next-tile copy overlap,
full/fringe softmax, eight query warps, and the 255-register ceiling already
exist on both sides. The retained 32K producer difference is a reason to measure
the remaining instruction and memory costs, not evidence for removing a barrier
or changing V storage.

This note is a read-only source assessment apart from this new file. No Cargo,
build, test, GPU, SSH, service, or git command was run. The parent owns execution
and validation. References below use the current local Rust source and the
supplied checkout `/tmp/ninfer-parity-ulw.eusdSw/ninfer-pinned-interface`, denoted
`N/`. The reference contract identifies NInfer as
`2c94555b8a74c3feff25df8a50b767c22961e559`; no new git identity check was made.
Rust paths are relative to `crates/mesh-specialize/`.

## Actual path and selection

- `src/kernels/cuda/stream_forward/layers.rs:391-453` chooses the small-row
  direct reader first. Otherwise an admitted FP8 prompt reader follows Q/K
  preparation and KV encode, then calls `PromptAttention::enqueue_fp8` on the
  same stream. The encoded prompt path skips full-prefix decode-to-scratch.
- `src/kernels/kv_fp8_prompt_direct.rs:53-55` admits 9..2048 rows.
  `src/kernels/cuda/stream_forward/prompt_attention.rs:130-204` requires
  24 query heads, four KV heads, D256, the NInfer tiled schedule, FP8 storage,
  grouped rotated-K readers, and no conflicting direct-prompt alternative.
  `src/kernels/kv_fp8_prompt_mma.rs:35-86` resolves the parent default;
  `src/kernels/kv_fp8_prompt_mma_v3.rs:21-34,55-65` follows that parent and
  replaces the selected producer and merge. V3 supersedes v2 even when the v2
  environment variable is unset. The dated v3 finding's default-off description
  predates the stage-3 promotion and is not current execution policy.
- `prompt_attention.rs:260-315` chooses v2's split policy for v3 and launches
  `[ceil(rows/128),24,splits]`, 256 threads, 99,072 shared bytes, followed by the
  eight-rows-per-CTA merge. `src/kernels/kv_fp8_prompt_mma_v2.rs:45-58` minimizes
  waves per partition on 170 SMs, retaining fewer splits on a tie and capping
  splits at `ceil(keys/512)`. A 2048-row first chunk uses four splits; later
  full chunks use seven. This is Carrack-specific policy, not generic hardware
  parity.
- `N/src/ops/softmax_attention/dense/causal_cache/fp8/plan.cpp:20-43,77-100`
  selects grouped attention for small widths, parallel-grouped through width
  80, and tiled above 80. Its tiled split optimization uses the actual SM count.
  `N/.../fp8/instances.h:19` selects `<128,64>`;
  `N/src/ops/softmax_attention/kernels/causal/fp8/schedule.cuh:21-41` makes this
  eight warps, 256 threads, 99,072 shared bytes, and a 255-register maximum.
  Rust prompt widths 9..80 therefore do not select the same family as NInfer.
  A short-window result cannot be assumed to compare the tiled kernels.

## Mechanism trace

### Packed V and overlapping copies

`kernels/nvptx/attention_prompt_fp8_mma_v3_ops.rs:10-60` loads eight V code
bytes with `ld.shared.v2.b32`, converts E4M3 pairs to FP16x2, multiplies by a
duplicated FP16 scale, and publishes sixteen bytes with `st.shared.v4.b32`.
`N/src/ops/common/quant/fp8.cuh:89-110` does the corresponding half2 expansion
and multiplication. `N/.../causal/mxfp8_tiled_mma.cuh:226-237` calls that
expansion and vector store. NInfer's V code arena is unswizzled; Rust retains
the v2 code swizzle. Both expand into a separate swizzled FP16 V arena. Neither
stores session V as FP16 in this FP8 path.

Rust v3 calls `v2::stage_kv` in
`kernels/nvptx/attention_prompt_fp8_mma_v3.rs:73-89`. That helper,
`attention_prompt_fp8_mma_v2_ops.rs:37-75`, issues guarded 16-byte K/V copies
and native FP16 scale stores, then commits the async group. The v3 loop converts
V and computes QK before releasing the code/scale buffers. It issues the next
tile before softmax and PV, so those operations overlap the pending copies.
The inherited QK helper at `attention_prompt_fp8_mma_v2_ops.rs:100-144` alternates
fragment banks and loads the next contraction step before its MMA consumption.
The inherited PV helper at `attention_prompt_fp8_mma.rs:91-108` likewise
alternates transposed V fragments before paired FP16 MMAs.

NInfer follows the same order in `N/.../causal/mxfp8_tiled_mma.cuh:239-306`
and `:397-439`: alternating QK fragment banks, release barrier, next-tile
issue, softmax, alternating PV fragment banks, wait, final barrier. Its initial
issue/wait/publication is at `:205-212`. Source establishes the intended overlap;
it does not establish identical generated scheduling or achieved overlap.

### Both per-key-tile barriers

| Purpose | Rust v3 | Pinned CUDA |
| --- | --- | --- |
| Publish expanded V and finish old K/code/scale readers before next-tile overwrite | `attention_prompt_fp8_mma_v3.rs:82-89` | `mxfp8_tiled_mma.cuh:304-306` |
| Finish PV readers before expanded-V overwrite; publish awaited next tile | `attention_prompt_fp8_mma_v3.rs:107-113` | `mxfp8_tiled_mma.cuh:437-438` |

Both also have Q-publication and initial-KV-publication barriers outside the
key loop. A three-versus-one or other barrier-count advantage is false for these
sources. Barrier latency or imbalance could still differ, but needs measurements.

### Full/fringe softmax and partitions

Rust `attention_prompt_fp8_mma_v3.rs:55-58,99-105` partitions the global visible
key tiles proportionally, clips each partition at the CTA frontier, and chooses
the full specialization only when all 128 query rows exist and the entire key
tile is visible to the earliest query. `attention_prompt_fp8_mma_v3_ops.rs:65-126`
omits masks in full tiles, masks fringe entries to negative infinity, computes
scaled-max FMA/exp2 probabilities, packs FP16 P in consumed score storage, defers
quad sum reduction, and rescales output once per tile.

NInfer `mxfp8_tiled_mma.cuh:79-89,310-398,440-446` has the same global partition
and full/fringe eligibility. It hoists the full-block count and runs separate
full/fringe loops; Rust tests a uniform predicate inside one loop. This is a
source difference, not proof that a branch remains costly in generated code.
Rust rescales output earlier within softmax; NInfer does so after packing P.
Their temporary lifetimes and exact instruction schedule need assembly evidence.

The merge is also not identical. Rust v3 at `:121-187` retains interleaved
258-float partial records, unscaled maxima, exp2 weights, serial denominator
accumulation, and output division. NInfer
`N/.../causal/tiled_merge.cuh:23-53` uses separate arrays, scaled maxima,
`expf`, a warp-summed denominator, and reciprocal multiplication. These are
distinct arithmetic/layout choices. Changing them together would confound an
isolated producer experiment and require independent numerical qualification.

## Existing measurements and their limits

- `../stage3-20261024/prefill-attribution-allflags.md:3-7,23,33-37` reports
  producer sums of 809.9 ms for Rust v3 versus 770.2 ms for NInfer at 32K,
  a 39.7 ms difference, about 5.2% of the NInfer producer sum. Merge sums are
  59.0 versus 54.2 ms. Earlier Rust v2 was 865.0 + 58.2 ms. These are historical
  profiler sums across the request, not one final-chunk operator latency or
  current paired request cost. Rust synchronized each launch; NInfer used nsys
  on its prefill spans. The all-flags Rust bundle was `0d01e3fde`, while NInfer
  was the retained phase-0 capture. Launch gaps are excluded. The raw baseline
  `prefill-kernels-fp8-32k.txt` lists 256 producer launches per engine, not a
  per-shape residual breakdown. The all-flags table says 8K attention is close
  to parity, so the 32K residual should not be generalized to every shape.
- `../../findings/ninfer-stage3-20261024.md`, Qualification, records pass-2
  operator success and zero v3 local bytes at the 255-register cap. The old
  249 cap spilled 24 bytes. The current pure owner
  `src/kernels/ptx_launch_bounds/prompt_v3.rs:5-9` sets 255. NInfer also has a
  255 ceiling. A ceiling is not an observed physical allocation, and neither
  virtual PTX register counts nor source arrays establish a register advantage.
- The existing operator quality/check path is explicit in
  `src/kernels/cuda/kv_fp8_prompt_mma_v3_trial.rs:64-107,162-181`: rows
  9/64/2048, past 0/2047/8191/30719, several split counts, all-output v1/v2
  comparisons, sampled independent host FP64 rows, poisoned outputs and guards.
  Its event time includes producer plus merge. It does not isolate either one,
  compare against actual pinned NInfer outputs, or reproduce all real operands.
  Raw stage-3 result/quality archives are retained under
  `../stage3-20261024/packed/`; this assessment read the findings and qualification
  logic, not decompressed raw operator results. No separate artifact literally
  named `promptkernelquality` was located in the focused file searches.
- Current `quality-fp8-context4096-{decode,verify}-summary.json` and matching
  Markdown notes record 49,148 targets each, repeat-identical score files,
  all comparison gates and the explicit +0.1% NLL ceiling passing. Mean NLLs
  are 1.4584053084703024 and 1.4587967462777158 against control
  1.4644260935445703. These are combined default-stack quality results, not
  isolated prompt arithmetic, long-window qualification, complete sanitizers,
  or kernel/request performance evidence.
- `../../findings/prompt-v-operator-20261014.md` retains the negative FP16-V
  storage trial: ratios 0.999260267 at 8K and 0.999646068 at 32K. Its 64x64
  BF16 kernels also differed in scheduling, so it cannot assign a causal V-format
  fraction to today's FP8 gap. It provides no reason to reopen session-wide
  FP16 V or alter its roughly 18 readers.

## One bounded next experiment for the parent

Keep kernels, arithmetic, selectors, and V format unchanged. Reproduce only
the current FP8 32,767-token target prefill with 2048-row chunks, 24/4 heads,
D256, capacity 40,960, concurrency one, and the pinned model/reference from
`reference-contract.json`. Use the same prepared token IDs and fixed stack on
both engines. Establish the actual selected entries, chunk widths, past/key
frontiers, grid/splits, metadata mode, shared bytes, and physical register/local
resources from the running artifacts before interpreting timings. Record the
2047-row final chunk separately rather than averaging it with full chunks.

For this one cell, retain per-launch producer and merge durations over seven
alternating pairs with identical profiling semantics. Report bins for first
chunk, middle full chunk, last full chunk, and final fringe chunk. On the
dominant residual bin, inspect matching generated instruction sequences and
one targeted hardware profile for address/swizzle and load issue, eligible
warps/stalls, and async-wait/barrier stalls. Bind the capture to binary/PTX/source
hashes. This is a profiling experiment, not an admitted call-return benchmark;
the reference raw-ID/call-return contract remains separately incomplete.

The decision from that batch should be narrow:

1. First establish whether the historical producer residual survives matched
   selection and per-shape measurement. If it does not, there is no code target
   justified by the old 39.7 ms sum.
2. If it survives, localize an emitted instruction or memory mechanism. Check
   whether Rust's per-tile full/fringe predicate and address calculations remain
   extra dynamic work relative to the pinned specialization. This is the first
   bounded code hypothesis to inspect, not an implementation recommendation or
   a claimed speedup. Equal barrier counts and register ceilings cannot answer it.
3. Only after that evidence should the parent nominate one isolated change.
   Keep the merge unchanged when testing producer work. Require independent
   operator quality, affected-path memcheck/synccheck/racecheck, required KV/window
   quality, and unprofiled paired request cost before any promotion. Existing
   combined quality passes and historical stage-3 qualification do not close
   those obligations for a future candidate.

Stop at the measurement/localization result. No new kernel is justified by
source resemblance alone, and no session-wide FP16-V experiment is proposed.
