# FP8 A8 128x256 prefill mainloop: producer-warp candidate (2026-10-30)

Deliverables:
- `.omo/notes/fp8ml.patch`, against HEAD `2094d80696`, 16 files.
- `fp8ml-run.sh`, parent-only, GPU0.
- `fp8ml-gates.sh`, CPU-only, run on Carrack.
- `fp8ml-iter.sh`, CPU-only NVPTX/ptxas iteration helper.

The gate logs are in `RT/helper-fp8ml-gates/`. The gate source tree is `RT/helper-fp8ml`, a fresh
`git archive` of HEAD plus the patch (`SOURCE_REVISION`). The SASS analysis is in
`RT/helper-fp8ml-analysis/`. The finding is
`crates/mesh-specialize/KNOWLEDGE/findings/fp8-prefill-mainloop-20261030.md`, inside the patch.

Arithmetic class: **EXACT**. Every accumulator gets the same MMAs: the same fragments and
the same K32 steps, ascending over the CTA's K range. Only the interleaving across different
accumulators changes. The FP32 split partials, `fp8_gemm_tail_reduce`, the
`(acc*row_scale)*weight_scale` RN order and the BF16 RNE are unchanged. `fp8ml-run.sh`
therefore requires identical IDs in every off/on pair and has no NLL gate.

## 1. Instruction-level comparison

The attribution splitk.md left open: GDN qkv+z runs on the same 1036 grid with the same plan
in both engines. Ours takes 516.5 us per launch, NInfer 465.4 us. The gap is in chunks 1..3 of
both requests (525-531 against 465-475 us). Chunk 0 is faster in both engines (468 against
445 us). In both traces, nothing overlaps any 1036-grid launch: no kernel, no memcpy, no
memset.

| | NInfer `Fp8A8TmaMmaSchedule<128,256,128,2,4,2,1>`, split 170/4/8 | ours `fp8_gemm_tail_partial` |
| --- | --- | --- |
| Block | 288 = producer warp + 8 consumer warps (2x4 of 64x64) | 256; thread 0 is consumer **and** producer |
| Registers (CUPTI and cuobjdump) | 166 | 206 (`t128r256`: 210) |
| Dynamic smem | 98,336 B | 99,392 B |
| CTAs/SM | 1 | 1 |
| Stages and TMA | 2 x (A 128x128 + W 256x128 boxes), SWIZZLE_128B, 48 KiB/stage | identical |
| MMA | `QMMA.SF.16832.F32.E4M3.E4M3.E8` (mxf8f6f4 block_scale, unit UE8M0) | identical |
| ldmatrix per K32 | 4 x `LDSM.x4` + 8 x `LDSM.x2` | identical |
| MMA order | column-outer (one B fragment, four MMAs) | row-outer (one A fragment, eight MMAs) |
| Hot loop per K128 tile | **245** instructions: 128 QMMA, 48 LDSM, 26 LOP3, 14 IADD, 8 IMAD; LDSM `[base + imm]` | **284**: 128 QMMA, 48 LDSM, **48 LOP3**, 11 IADD, 6 PLOP3; in-loop `SYNCS.TRYWAIT` (empty) + 2 `UTMALDG` refill on warp 0 |
| Epilogue scales | 16 `LDG` (u32 weight-scale pairs, activation scales per token) | 192 `LDG` (reloaded for each fragment pair) |

Most likely cause (static evidence; `ncu` attribution not run): warp 0 is both a
consumer and the TMA producer. After its own compute, thread 0 waits on the empty barrier
for the slowest of the eight warps, then issues the refill. With only two stages, that puts
the next stage's issue behind the slowest warp every K tile and stalls warp 0's MMA stream.
NInfer gives this job to a ninth warp. The secondary costs are the 48 per-lane swizzle
`LOP3`s per K128 against NInfer's 26, and 12x more epilogue scale loads.

Prior negative: the A4 `_ws` producer variant was 19% slower. Those consumers needed about
224 registers, so the 168 cap made them spill. This 128x256 consumer fits in 168 without
spills (NInfer's 166 confirms this), so that negative does not transfer here.

## 2. Candidate: `MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP=off|on` (default off)

- Device: `kernels/nvptx/fp8_gemm_tail_producer.rs`, entry
  `fp8_gemm_tail_partial_producer`, with the same flat ABI as `fp8_gemm_tail_partial`.
  - 288 threads. Warp 8 issues every TMA tile. Consumers never wait on the empty barriers
    and use `bar.sync 1, 256`.
  - Each lane computes its A/B base address and swizzle once; K32 step `s` is
    `base ^ (32*s)`, and the MMA tiles are ldmatrix immediates.
  - MMA order is column-outer, as in NInfer.
  - The epilogue loads activation scales per token row and weight scales per column pair.
  - With `tail == partials == 0` the entry runs an unsplit grid with no reduce, so `on`
    covers every 128x256 launch: GDN qkv+z, the N=5120 outputs, Q|gate and K+V.
- Launch bounds: `src/kernels/ptx_launch_bounds/fp8_mainloop.rs` injects
  `.maxntid 288, 1, 1` / `.maxnreg 168`. It runs from `prepare_ptx`, which the loader and
  `parity-ptx` share; `TRANSFORM_VERSION` is now `...-fp8mainloop-v1`. Nine warps put three
  on one sub-partition: 3 x 32 x 168 = 16,128 <= 16,384.
- Host: `stream_forward/fp8_gemm_tail.rs` sends every `fp8_tail` call to the producer when
  the flag is on. With it off, every launch is unchanged.
  - The flag parse rejects junk values. `on` with `MESH_SPECIALIZE_FP8_GEMM_TAIL=off`
    fails startup.
  - The execution report adds `stream_forward.fp8_prefill_mainloop`: mode, kernel,
    threads, `[registers, local_bytes]`, unsplit and split launch counts, and
    `arithmetic_class: EXACT`.
- Operator check: `xtask specialize fp8-prefill-mainloop-check`
  (`src/kernels/cuda/fp8_gemm_tail_trial/mainloop.rs`).
  - Shapes: 16 cases. Rows 1/2047/2048/2049 are each run for the qkv+z pair and for qkv
    alone, split and unsplit. A split case uses the production plan when admitted,
    otherwise a forced two-part tail.
  - Bitwise check: zero byte mismatches against the current entry that production uses
    for that plan (tail partial + reduce, or `t128r256[_pair]`).
  - FP64 check: every output is compared with the established host FP64 oracle at
    max(1 BF16 ulp, 2e-3 relative).
  - Also required: intact guards, finite outputs, producer `local_bytes == 0`,
    registers <= 168, and max threads >= 288.

## 3. Gates (CPU, Carrack, own tree and target, under the build lock)

The results are in section 5 (filled from `RT/helper-fp8ml-gates/status.txt`).

Static results from ptxas sm_120a (also checked in `fp8ml-iter.sh` builds):

| Entry | Registers | Spill | Hot loop per K128 |
| --- | --- | --- | --- |
| `fp8_gemm_tail_partial_producer` (new) | 168 | 0 B | 206 SASS: 128 QMMA, 48 LDSM, ~13 integer ops, no TMA or empty wait |
| `fp8_gemm_tail_partial` (unchanged) | 206 | 0 B | 284 |
| `fp8_a8_prefill_tma_mxf8_t128r256` (unchanged) | 210 | 0 B | 287 |

Iteration history (all CPU-only):
- First build: 88 B spill at 168 registers, from per-step swizzle recomputation.
- Precomputing the swizzled bases with an XOR step brought it to 8 B.
- A per-token-row scale epilogue that holds 4 scales live instead of 16 brought it to 0 B.

## 4. GPU (not run; the parent queues it)

`EVIDENCE_ROOT=/data/parity4-evidence-20261025/fp8ml-<date> bash .omo/notes/fp8ml-run.sh`
runs under flock `/tmp/mesh-specialize-gpu0.lock` with `BUNDLE=RT/helper-fp8ml-gates`.

1. The operator check plus the existing `fp8-gemm-tail-check`.
2. Seven alternating off/on pairs: pg19-8k at 8192 tokens and at its first 2048 tokens,
   BF16 and FP8 KV, 2 output tokens, `prefill_seconds`.
   - The FP8 arms export `MESH_SPECIALIZE_VERIFY_ATTENTION_MMA=off` in both arms, to work
     around the HEAD startup regression.
   - In on mode the report must show 288 threads, 0 local bytes, at least 48 split
     launches per 2048-row chunk, and some unsplit launches. Off must show zero producer
     launches.
   - Generated IDs must be identical in every pair (EXACT).

Expected upside: at most the measured qkv+z gap (9.8 ms per 8K) plus up to 1.4 ms on
N=5120, out of about 660 ms of prefill. It could also come out neutral or negative. In
particular, a 168-register cap with 9 warps differs from the default 206-register 8-warp
schedule, and only the GPU run decides.

## 5. Gate status: PASS

Gate source: `RT/helper-fp8ml`, a fresh archive of `2094d80696` plus `fp8ml.patch` (sha256
`efa43e47...`, byte-identical to `.omo/notes/fp8ml.patch`). Logs:
`RT/helper-fp8ml-gates/`, copied to `.omo/notes/fp8ml-gate-logs/`.

| Gate | Result |
| --- | --- |
| `cargo fmt --all --check` | pass (`fmt.log` empty) |
| `just with-lld cargo test -p mesh-specialize --lib` | pass, 1834 passed / 0 failed / 1 ignored, including the 2 new tests |
| `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | pass (only pre-existing manifest warnings) |
| `just with-lld cargo build --release -p xtask` | pass |
| NVPTX build per `RT/inputs/headbundle2.sh` (+ its maxnreg caps) | pass |
| `xtask specialize parity-ptx` (`prepare_ptx`, injects `.maxntid 288` / `.maxnreg 168`) | pass (`producer-directives.txt`) |
| `ptxas -arch=sm_120a -v` | pass. All 5 changed/related entries have 0 B stack and spill (`candidate-resources.txt`). Whole-module spill list identical to the HEAD control (`CONTROL_SPILLS_IDENTICAL`) |
| SASS hot-loop census (`hotloop-census.txt`) | producer 206 / tail_partial 284 / t128r256 287 instructions per K128; NInfer 245 |

The gate run went through three attempts:
1. `fmt` failed on the report-key formatting in `stream_forward.rs`. Fixed.
2. `ptx-export` failed with "unexpected launch bounds". The transform rejected the
   compiler's `// @name` comment after the parameter list. It now strips comments the same
   way `verify_v2` does, and the unit test covers the comment.
3. The full run passed every gate through `ptxas`. The script's directive grep used the
   wrong anchor (`^.entry` against `.visible .entry`), so it stopped before writing the
   post-ptxas outputs. The fixed checks were run on the same outputs as
   `fp8ml-gates-post.sh` (`post.log`: `FP8ML_GATES_PASS`). `fp8ml-gates.sh` now carries
   the fixed check.

Bundle (`SHA256SUMS`):

| File | sha256 |
| --- | --- |
| xtask | `df023bdc...` |
| probes.ptx | `6513ca68...` |
| transformed.ptx | `94e1ad25...` |
| probes.cubin | `c9b76229...` |
