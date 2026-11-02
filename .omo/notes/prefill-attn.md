# Prefill (prompt) attention gap vs NInfer: analysis and candidate

Status: analysis done, candidate built and CPU-gated. Nothing was run on the GPU.
Analysis base: 11cb929f5c (all O: line refs). Patch base: **a8f0018ee2**, a descendant of
11cb929f5c whose three intervening commits do not touch any O: file cited below; the patch
applies cleanly to it. Scratch worktrees: /tmp/zpattn (11cb), /tmp/zpattn-a8 (a8f0). No commits.
NInfer pin: 2c94555b8a74c3feff25df8a50b767c22961e559 (Carrack
/home/ndizazzo/dev/oss/ninfer-dev-2c94555b). "N:" paths are relative to its `src/ops/`.
"O:" paths are relative to `crates/mesh-specialize/` at 11cb929f5c.

## Evidence used

- The 2026-10-29 nsys traces, re-read per launch. Ours:
  `/data/parity4-evidence-20261025/ours-prefill-nsys-20261029/{fp8,bf16}.sqlite`. NInfer:
  `/data/parity4-evidence-20261025/ninfer-nsys-mtp4-8192-20261029/{fp8,bf16}.sqlite`.
  The query was an inline python sqlite read of `CUPTI_ACTIVITY_KIND_KERNEL`, using the last 64
  launches, which are the measured request.
- SASS, built on Carrack with CUDA 13.4 ptxas, in `/tmp/pattn-sass/`:
  - Ours: `final-bundle-42800f6278/probes.ptx`, plus the loader's `.maxntid 256/.maxnreg 255` bound
    on the v3 entry (`probes-bounded.ptx`). Then `ptxas -arch=sm_120a -O3 -v` and `cuobjdump -sass`.
  - NInfer: `build/rtx5090-dev/.../causal_cache/fp8/tiled_launch.cu.o` and `bf16/launch.cu.o`,
    using the DirectMetadata H24 instances.
  - Per-loop opcode counts came from `sass_loops.py` / `sass_region.py`, copied to
    `/tmp/pattn-scratch/`.

## Resources (measured, ptxas / cuobjdump)

| Kernel | Regs | Spill | Smem (dyn) | Threads | CTAs/SM |
| --- | --- | --- | --- | --- | --- |
| ours `attention_prompt_fp8_mma_v3_k_rotated` | 255 | 0 | 99,072 | 256 | 1 |
| NInfer `mxfp8_kv_tiled_mma_kernel<H24,<128,64,255>,Fp8,Direct>` | 244 (243 in trace) | 0 | 99,072 | 256 | 1 |
| ours `attention_prompt_bf16_tiled` | 255 | 4 B store/4 B load, 8 B stack | 98,304 | 128 | 1 |
| NInfer `bf16_kv_tiled_mma_kernel<H24,<64,64,1>,Direct>` | 255 | 0 | 98,304 | 128 | 1 |
| ours `attention_prompt_fp8_mma_v3_merge` | 39 | 0 | 0 | 256 | - |

The "40 registers" in the technique matrix refers to a different kernel, the canonical FP8 projection.
The prompt kernels use 243-255 registers. Occupancy is the same on both sides: 1 CTA/SM.

## Side by side: FP8 KV

| Aspect | Ours (O:) | NInfer (N:) | Same? |
| --- | --- | --- | --- |
| Tile | BLOCK_M 128, BLOCK_N 64, D 256 unsplit (`kernels/nvptx/attention_prompt_fp8_mma_v3.rs:39,51`) | `Fp8KvTiledMmaSchedule<128,64>` (`softmax_attention/dense/causal_cache/fp8/instances.h:19`) | yes |
| Warps/CTA | 8, 16 q rows/warp (`v3.rs:12,41`) | `kWarps = QueryTile/16` = 8 (`softmax_attention/kernels/causal/fp8/schedule.cuh:28-30`) | yes |
| Pipeline | one code/scale buffer. Next tile issued after QK, waited at loop end (`v3.rs:62-97`) | same (`softmax_attention/kernels/causal/mxfp8_tiled_mma.cuh:210-212,296-297,437-438`) | yes |
| Smem | Q 32K, K 16K, VC 16K, V(f16) 32K, scales: 99,072 B (`src/kernels/kv_fp8_prompt_mma_v2.rs:12`) | same sum (`fp8/schedule.cuh:32-39`) | yes |
| FP8 V dequant | once per tile per element, packed `cvt.rn.f16x2.e4m3x2` + `mul.rn.f16x2` into the V arena (`attention_prompt_fp8_mma_v3_ops.rs:11-51`) | `fp8_dequant_f16x8` per tile (`mxfp8_tiled_mma.cuh:229-237`, `common/quant/fp8.cuh:95-111`) | yes. SASS: identical 4x F2FP.UNPACK_B + 4x HMUL2 + STS.128 inner loop |
| K dequant | none. MXFP8 QK with unit block scale, K scale after QK (`attention_prompt_fp8_mma_v2_ops.rs:99-128`) | same (`mxfp8_tiled_mma.cuh:243-294`) | yes. SASS: 64 QMMA + 40 LDSM per tile on both sides |
| Softmax | full/fringe split, exp2(fma), rescale once per tile, deferred quad sum (`v3_ops.rs:55-110`, `v3.rs:87-91`) | same (`mxfp8_tiled_mma.cuh:305-400,440-444`) | yes. Full-tile softmax region is 273 SASS vs NInfer 285 |
| Causal skip | tiles beyond the CTA frontier are never visited (`v3.rs:53`). Fully masked CTAs are empty partitions | same (`mxfp8_tiled_mma.cuh:89`) | yes |
| Split-KV | 170-SM wave selector, proportional global partition clipped per CTA (`src/kernels/kv_fp8_prompt_mma_v2.rs:41-53`, `v3.rs:51-53`) | same selector and clip (`dense/causal_cache/fp8/plan.cpp:23-41`, `mxfp8_tiled_mma.cuh:82-89`) | yes. Trace grids are identical: chunk 0 `(16,24,4)`, chunks 1-3 `(16,24,7)` |
| Q prologue load | 8 scalar `LDG.E.U16` per lane per row, at **8 contiguous elements per lane**. Each warp instruction spans 512 B / 16 sectors (`attention_prompt_fp8_mma_ops.rs:126-133`) | 8 scalar loads at `d = lane + 32r` (`mxfp8_tiled_mma.cuh:95-99`), so each warp instruction is 64 B contiguous / 2 sectors | **no** |
| Q quantize | `x / scale` gives 8 IEEE divisions per row per lane, plus `max/448` (`attention_prompt_fp8_mma_ops.rs:138,144-145`). SASS: 9 FCHK plus slow-path CALLs in the prologue | one reciprocal per row, then multiplies (`mxfp8_tiled_mma.cuh:105-110`, `common/quant/fp8.cuh:78-81`). SASS: 1 FCHK | **no** (changing it is CHANGED arithmetic) |
| Partial store | scalar `STG.E`, two per channel pair: 132 STG.E in SASS (`attention_prompt_fp8_mma.rs:131-139`) | `float2` store (`softmax_attention/kernels/causal/epilogue.cuh:8-10`, `mxfp8_tiled_mma.cuh:461-472`): 64 STG.E.64 in SASS | **no** |
| Partial layout | interleaved `[split,row,24,258]` with max/sum in slots 256/257 | separate acc / max / sum arrays (`causal/tile_io.cuh:23-36`) | differs, same bytes |

The barrier counts also match (2 in the key loop, 2 outside), as the matrix already records.

### Where the 7.79 ms goes (measured, 8K FP8, 16 layers x 4 chunks)

Per-chunk producer sums, in ms over the 16 layers:

| Chunk | 0 | 1 | 2 | 3 | Total |
| --- | --- | --- | --- | --- | --- |
| Ours | 6.336 | 14.409 | 19.993 | 25.672 | 66.41 |
| NInfer | 5.276 | 12.394 | 17.763 | 23.187 | 58.62 |

The per-layer CTA counts (grid including empty partitions) and visited-tile counts follow exactly from the shared partition rule:

| Chunk | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| CTAs | 1536 | 2688 | 2688 | 2688 |
| Tiles | 6528 | 18816 | 31104 | 43392 |

A two-parameter least-squares fit, per-launch time = (CTAs·a + tiles·b) / 170 SMs, reproduces all
four chunks within 1% on both sides:

| | per-CTA fixed (us SM-time) | per visited tile (us SM-time) |
| --- | --- | --- |
| ours | 22.97 | 4.857 |
| NInfer | 16.48 | 4.652 |
| delta | **+6.49 (+39%)** | **+0.205 (+4.4%)** |

At 8K, the fixed per-CTA term explains 5.86 ms of the 7.79 ms gap and the per-tile term 1.93 ms.

Extrapolated to 32K (16 chunks; 41,856 CTAs and 1,579,008 tiles per layer), the producer comes out
at 812 vs 756 ms, +56 ms: 25.6 ms per-CTA and 30.5 ms per-tile. This is an extrapolation, not a
measurement. The older measured v2 figure at 32K was 864 vs 763 ms.

**Conclusion so far:** the dominant difference is **not the key loop**. The SASS loop bodies are
near-identical: same QMMA/HMMA/LDSM counts, same dequant, same softmax size. The difference is the
**per-CTA prologue and epilogue**, in the three "no" rows above:

1. **The Q load is not coalesced across the warp.** Each scalar load touches 16 sectors against
   NInfer's 2, so Q staging (128 rows x 512 B per CTA) costs about 8x the L1 wavefronts.
   O:`kernels/nvptx/attention_prompt_fp8_mma_ops.rs:126-133` vs
   N:`softmax_attention/kernels/causal/mxfp8_tiled_mma.cuh:95-99`.
2. **The partial store is scalar.** Each warp store half-fills 8 sectors with 4 B at an 8 B stride,
   so the 128 KB per-CTA FP32 partial issues 2x the store instructions and requests of NInfer's
   `float2` stores. O:`kernels/nvptx/attention_prompt_fp8_mma.rs:131-139` vs
   N:`softmax_attention/kernels/causal/epilogue.cuh:8-10`.
3. **The Q quantize uses IEEE division:** 8 per row per lane, against a single reciprocal in NInfer.
   O:`attention_prompt_fp8_mma_ops.rs:144-145` vs N:`mxfp8_tiled_mma.cuh:105-106`. Removing it
   changes the Q codes (CHANGED), so it is not in the EXACT candidate.

Not yet established: how the +6.49 us per CTA splits among items 1-3, and why the per-tile cost is
+4.4%. The ours loop has 87 MOV vs 22 and 41 IADD vs 22, from address and predicate bookkeeping;
the issue counts alone do not prove that is the cause. Both questions need the ncu run below. The
per-tile term is small at 8K, but it is about half of the 32K extrapolation.

## Side by side: BF16 KV (+3.52 ms, +4.7%)

| Aspect | Ours | NInfer | Same? |
| --- | --- | --- | --- |
| Tile/warps/smem | 64x64, 4 warps, 98,304 B (O:`kernels/nvptx/attention_prompt_tiled.rs:1-15`) | `Tiled64 = <64,64,1>` (N:`softmax_attention/dense/causal_cache/bf16/instances.h:26`, `bf16/plan.cpp:69-74`) | yes |
| Split-KV | none, grid `[rows/64,24,1]` | none (N:`softmax_attention/kernels/causal/bf16/template_launch.cuh:564`) | yes. Trace grids are identical `(32,24,1)` |
| V dtype | **BF16 cache, converted BF16 to FP16 in shared every tile** (O:`attention_prompt_tiled.rs:155-161,240-241`) | **FP16 V cache**, `const __half* cache_v` (N:`softmax_attention/kernels/causal/bf16/tiled_mma.cuh:17`), staged directly | **no** |
| Spill | 4 B spill, 8 B stack (ptxas above), outside the loop | 0 | **no** |

Measured per-tile SM-time per chunk:

| Chunk | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| Ours (us) | 4.82 | 4.36 | 4.18 | 4.11 |
| NInfer (us) | 4.74 | 4.15 | 3.99 | 3.91 |

The cost is per tile and grows with context. The SASS loop delta matches the in-shared V conversion
exactly. Per tile per thread, ours has LDS 118 vs 102 (+16 LDS.128), STS 48 vs 32 (+16) and F2FP 80
vs 16 (+64). This matches the existing `MESH_SPECIALIZE_PROMPT_V_STORAGE=fp16` line of work
(`KNOWLEDGE/findings/append-fp16-v-first-batch.md`). Making V FP16 at append time is a cache-format
change that split decode and verify also read, so it does not fit under a single prompt-attention
selector. It is the recorded BF16 follow-up, not part of this candidate.

## Candidate

`MESH_SPECIALIZE_PREFILL_ATTN_VECTOR_IO=off|on`, default off, read once, **EXACT** relative to
v3. It is one selector. `on` requires `MESH_SPECIALIZE_KV_FP8_PROMPT_MMA_V3`, the default FP8
prompt path, and rejects any other value. It swaps only the producer, to the new entry
`attention_prompt_fp8_mma_v3_k_rotated_vio`. The ABI, grid, block, 99,072 B shared arena, split
policy and v3 merge are unchanged.

| Change | Source | Effect in SASS (gate log `sass-memops.txt`) |
| --- | --- | --- |
| Each lane's 8 contiguous Q BF16 values are loaded with one `ld.global.v4.u32` (16 B aligned; host test covers every shape) | `kernels/nvptx/attention_prompt_fp8_mma_vio.rs` `stage_q`/`load8` | 8x `LDG.E.U16` per row becomes 1x `LDG.E.128` |
| Partial pairs and max/sum pairs are stored with `st.global.v2.f32` (8 B aligned: 258 and d are even) | same file, `partials`/`store2` | 132 `STG.E` become 66 `STG.E.64` |

Values, Hadamard, max, the division, quantize, the loop and the store addresses are byte-for-byte
the same as v3. The halves loop is compile-time unrolled. A first build used a runtime loop index
into `acc`, which spilled 80 B and needed a 600 B stack; ptxas rejected it, and this was fixed
before the final gates. The Q-quantize division (item 3) is deliberately left in place to keep
the candidate EXACT. Replacing it with NInfer's reciprocal is a separate CHANGED follow-up, worth
doing only if ncu shows the prologue is still ALU-heavy.

The remaining four `LDG.E.U16` in the vio SASS are v3's K/V scale loads in `stage_kv`, which is
unchanged.

**Wiring.** `src/kernels/prefill_attn_vector_io.rs` holds the selector, prerequisite, entry swap
and report. `prompt_attention.rs` gets about 10 added lines, and the report carries
`kv_fp8_prompt_mma.vector_io_selected` plus the producer `kernel` name. The launch bounds are a new
entry-local `.maxntid 256 / .maxnreg 255` (`ptx_launch_bounds/prompt_v3.rs`), added to the loader
transform chain, with `TRANSFORM_VERSION` bumped to `...-promptvio-...`. The operator check is
`xtask specialize prefill-attn-vector-io-check`. It compares work, output and raw planes byte for
byte against v3 at splits 1, the selected count and 8, across rows 9/64/513/2048 and past
0/2047/8191/30719. It also checks the existing FP64 oracle limits and requires zero CUDA local
bytes.

**Expected gain.** The candidate targets the per-CTA term: 5.86 ms of the 7.79 ms gap at 8K, and
about 25.6 ms at 32K (extrapolated). Only items 1 and 2 of that term are addressed. I am not
putting a number on the gain: how the term splits between LSU traffic, which this fixes, and
prologue latency or division, which it does not, is exactly what the ncu run measures. The
per-tile term (+4.4%, about half of the 32K extrapolation) is not addressed.

**Risks.**
- The gain may be small if the 16 serial prologue row iterations are latency-bound. Both kernels
  share that cost.
- The register count is at the 255 cap with 0 spill. A future edit to the shared v3 helpers could
  tip it over; the operator check's local-bytes gate catches that.
- Default off. Promoting it needs the A/B, the sanitizers and the operator check.

## CPU gates (Carrack, CUDA 13.4 ptxas, nightly-2026-09-25, own target dir, build lock held)

Tree: `RT/helper-pattn/tree` = `git archive a8f0018ee2` + `prefill-attn.patch`. Logs:
`.omo/notes/prefill-attn-gates/` (copied from `RT/helper-pattn/gates/`).

| Gate | Result | Log |
| --- | --- | --- |
| NVPTX build (sm_120a, `-Zbuild-std=core`) | rc 0 | `nvptx.log` |
| ptxas, new entry `attention_prompt_fp8_mma_v3_k_rotated_vio` | **255 regs, 0 B stack, 0 B spill stores/loads**, 1 barrier | `resource-...vio.txt`, `ptxas.log` |
| ptxas, v3 control (same module) | 255 regs, 0/0/0 (unchanged) | `resource-...k_rotated.txt` |
| SASS global memory ops | v3: 12 `LDG.E.U16`, 132 `STG.E`. vio: 1 `LDG.E.128` + 4 `LDG.E.U16` (scales), 66 `STG.E.64` | `sass-memops.txt` |
| `cargo fmt --all --check` | rc 0 | `fmt.log` |
| `cargo test -p mesh-specialize --lib` | rc 0, 1859 passed / 0 failed / 1 ignored; includes the 5 new tests (4 selector/bounds/alignment, 1 byte-exact comparator) and the extended ptx_diagnostics composition tests | `test.log` |
| `cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | rc 0 | `clippy.log` |
| `cargo build --release -p xtask` | rc 0 | `xtask.log` |

The first gate run spilled 80 B and needed a 600 B stack, caused by a runtime half-index into
`acc` in `partials`. That run failed and is kept in `prefill-attn-gates/run1-spill-fail/`. It was
fixed by unrolling the halves at compile time.

**Bundle** `RT/helper-pattn-gates`. `sha256sum -c SHA256SUMS` reports OK for all three files.

| File | sha256 |
| --- | --- |
| `xtask` | `62b9fff487e275ba47651574d44bc73a8e2e93e6ed9654a13dbdf51de710da11` |
| `probes.ptx` | `85f4ee7e270dde3610328f86bc55affda49152b5e8276763f829085605407f7a` |
| `SOURCE_REVISION` | `c92b1f568b7069f8db492b2d957a54400d27c0309a732aa51cf8e5c2e62323bd` |

`SOURCE_REVISION` reads `a8f0018ee2+prefill-attn.patch sha256=7430c07c…faef`; it matches
`.omo/notes/prefill-attn.patch`. `probes.ptx` gets the same post-processing as
`final-bundle-build.sh`: 3 `.maxnreg` lines. The prompt v3/vio bounds are applied by the loader.
The new probe `prefill-attn-vector-io-check` is dispatched by this xtask; with no arguments it
prints the standard probe usage.

Gate script: `.omo/notes/prefill-attn-gates.sh` (also `RT/inputs/`).

## Parent-run scripts (not run by the helper)

| Script | Purpose |
| --- | --- |
| `.omo/notes/prefill-attn-ncu.sh` (also `RT/inputs/`) | `ncu --set full`, ours vs NInfer, 8K, BF16 and FP8. Optional candidate arm via `CANDIDATE_BUNDLE`. Fails closed on name, count or grid mismatch |
| `.omo/notes/prefill-attn-run.sh` | 7 alternating off/on pairs: FP8 8K, BF16 8K (control), and FP8 32K x2. Requires identical IDs per pair (EXACT) and within-arm determinism. Reports prefill-ms medians and paired ratios |
| `.omo/notes/prefill-attn-san.sh` | memcheck, racecheck and synccheck on the operator check and on a 4097-token FP8 model case, `--kernel-name`-limited to the candidate producer and v3 merge |

All three refuse to run without a cgroup MemoryMax and take a blocking `flock 9` on
`/tmp/mesh-specialize-gpu0.lock`. Recommended order: ncu (about 0.5 h), san (about 0.5 h),
A/B (about 1.5 h).

## Follow-ups (not in this patch)

1. CHANGED: Q quantize via a reciprocal, matching NInfer `mxfp8_tiled_mma.cuh:105-110`. Needs
   NLL at 512/4096/8192.
2. The per-tile +4.4% FP8 loop cost. It needs ncu stall reasons: the ours loop has 87 MOV vs 22
   and 41 IADD vs 22.
3. BF16: an FP16 V cache at append time, to remove the per-tile V conversion. This is a
   cache-format change and reuses `MESH_SPECIALIZE_PROMPT_V_STORAGE`. It also needs the 4 B spill
   in `attention_prompt_bf16_tiled` removed.
4. Merge: +0.98 ms at 8K, 14.5 vs 13.6 us per CTA. Ours issues 8 `STG.E` for the raw plane plus
   12 `STG.E.U16` against NInfer's 16 `STG.E.U16`; small.

## Default (auto) follow-up, 2026-10-31

**Measured** on the parent run `/data/parity4-evidence-20261025/prefill-attn-ab-20261031`, bundle
`helper-pattn-gates`:

| Case | Pairs | Prefill off -> on (ms) | Paired ratio median | Identity |
| --- | --- | --- | --- | --- |
| FP8 8K | 7 | 596.96 -> 593.26 | 0.9940 (0.9919-0.9958) | IDs identical 7/7 |
| FP8 32K | 2 | 2931.1 -> 2914.1 | 0.9942 (0.9946, 0.9938) | IDs, rounds and acceptance identical |

The run's overall FAIL comes only from the strict BF16 `on` refusal, so the BF16 rows are not
evidence. The gain (-3.7 ms at 8K, -17 ms at 32K) is small next to the per-CTA term. That
fits the analysis risk that the fixed cost is mostly prologue latency or the Q division, not
LSU traffic. The ncu run is still the way to settle it.

**Change.** Patch `prefill-attn-auto.patch`, against **a774762e87**, includes
`prefill-attn-on-a774.patch`. The selector is now tri-state, following `MESH_SPECIALIZE_DEVICE_PROPOSAL`:

- Unset means `auto`. It runs vio exactly where `on` is valid, which is the resolved FP8 prompt
  MMA v3 path.
- Everywhere else, including BF16 KV, auto quietly keeps the existing entry.
- `on` is strict and `off` is the control.
- The report gains `vector_io_selected` (`auto|on|off`) and `vector_io_applied`.

**Gates** (logs in `prefill-attn-auto-gates/`):

| Gate | Result |
| --- | --- |
| fmt | pass |
| lib tests | pass, 1872, including 9 vector_io tests (parse, non-Unicode, caching, auto/on/off predicate, BF16 not applied, report fields) |
| clippy `-D warnings` | pass |
| ptxas vio entry | 255 regs, 0 stack, 0 spill |
| release xtask | pass |

**Bundle** `RT/helper-pattn-auto-gates` (`SHA256SUMS` OK; patch sha `6a16599d…d5ef`):

| File | sha256 |
| --- | --- |
| `xtask` | `df4ab9f6…649e` |
| `probes.ptx` | `6a34dfdb…37` |

**Sanitizer script:** `RT/inputs/prefill-attn-san-auto.sh` (also in `.omo/notes`); not run.

- The selector is unset.
- It runs the operator check, an FP8 model case that must report `auto`, applied and the vio
  kernel, and a BF16 model case that must report `auto` and not applied.
- Each tool is limited with `--kernel-name`; racecheck also gets `--launch-count 120`.

Commit message draft: `prefill-attn-auto-commit-msg.txt`. Its sanitizer verdicts and evidence root are placeholders.
