# NInfer 64d10fbf gap assessment, 2026-10-22

Status: read-only code assessment, no runtime change. It explains the measured gaps in
[batched-flags-qualification-20261021](batched-flags-qualification-20261021.md), section
"Matched NInfer comparison" (7 pairs, `evidence/batched-flags-20261021/matched-64d/`). The NInfer
tree is commit `64d10fbf`. Paths prefixed `N:` are relative to its `src/`; paths prefixed `O:` are
relative to `crates/mesh-specialize/src/` at `99a5f57cb`. Every file:line below was read; claims
that rest on inference are marked.

## Gaps, ranked by measured cost

| # | Symptom (ours vs NInfer) | Cause | Close by |
| --- | --- | --- | --- |
| 1 | FP8 prefill 32K 3440 vs 2791 ms; FP8 8K 641 vs 577 | FP8 prefix decoded to BF16 scratch every chunk, then a BF16 MMA. NInfer runs FP8 tensor-core QK directly on the cache | FP8 tiled prompt attention with FP8 MMA (below) |
| 2 | Fastest MTP round 17.9 to 23.8 ms over 512 to 32K vs 16.0 to 16.9 | Split-KV plans with a fixed 85-split cap over 16-key slots, so per-CTA work grows linearly with context. Draft runs outside any graph. Full 248K-row FP8 head plus a host logits download on every draft step | SM-budgeted partitioning, proposal head on device, draft inside the round graph |
| 3 | About 100-130 ms fixed per request (MTP4 without reuse) | Per-request target and draft session construction zero-fills 805 MB of arena with 769 synchronous 1 MiB uploads | Persistent sessions by default, or a device memset |
| 4 | BF16 prefill 1.10-1.11x at 8K and 32K | GEMM side (FP8 A8 projections +91 ms at 8K), not the attention tile shape | Remaining prefill GEMM schedule deviations |
| 5 | BF16 32K acceptance 3.62 vs 4.18 tokens per round | Not established from code. The draft arithmetic differs (wide Q8 prefill, BF16 draft projections) | Measure first (below) |
| 6 | MTP0 decode 0.98-0.99x | Known M=1 kernel deltas (FP8 linear+add, GDN input, NVFP4 SwiGLU layout) plus the same 85-slot attention split | Kernel ports already scoped |

## 1. FP8 prefill attention (largest single gap, +649 ms at 32K)

- **NInfer.** FP8 KV with width > 80 uses the tiled family (`N:ops/softmax_attention/dense/causal_cache/fp8/plan.cpp:76-87`) with `Fp8KvTiledMmaSchedule<128, 64>` (`.../fp8/instances.h:19`).
  - Each CTA rotates its 128 query rows with a normalized Hadamard and quantizes them to FP8 in shared memory (`N:ops/softmax_attention/kernels/causal/mxfp8_tiled_mma.cuh:91-112`).
  - It computes QK with block-scaled FP8 tensor-core MMA (`kind::mxf8f6f4`, `N:ops/common/cuda/mma.cuh:62-68`) directly on the cached K codes.
  - It dequantizes only the current 64-key V tile into F16 shared memory for PV (`mxfp8_tiled_mma.cuh:229-237`).
  - K is Hadamard-rotated when written (`N:ops/kv_cache/kernels/write/fp8.cuh:29`), so QK in the rotated basis is exact.
  - The split-KV count of 1-8 minimizes waves (`plan.cpp:24-43`).
  - Net effect: half the KV bytes, twice the MMA rate of BF16, and no prefix materialization. This is why NInfer's FP8 32K prefill (2791 ms) beats its own BF16 (3061 ms).
- **Ours.**
  - The FP8 stream path decodes the whole visible prefix into a BF16 scratch for every chunk of every attention layer (`O:kernels/cuda/stream_forward/kv_fp8.rs:1-9`; `O:kernels/kv_dtype.rs:1-8`).
  - It then runs the BF16 tiled kernel: 64-row Q tiles, grid `[ceil(rows/64), 24, 1]`, no KV split (`O:kernels/cuda/stream_forward/prompt_attention.rs:17-28`).
  - L6 tried direct FP8 consumption but re-decoded K/V per 64-row query tile with BF16 MMA, and was 2.7-4x slower ([kv-fp8-prompt-direct-20261022](kv-fp8-prompt-direct-20261022.md)).
- **Close.** Port the NInfer design as one kernel:
  - a 128-row Q tile quantized to FP8 after a Hadamard;
  - K Hadamard-rotated at append (ours writes plain E4M3: `O:kernels/cuda/stream_forward/kv_fp8.rs:285`, "no Hadamard rotation");
  - FP8 MMA (`mxf8f6f4`, which our A8 GEMMs already use) on cached K codes;
  - a per-tile V dequantized to F16;
  - SM-budgeted split-KV plus a merge.

  This changes FP8 KV arithmetic, so it needs an NLL gate like the other CHANGED flags.

## 2. MTP round scaling with context (fastest: +1.9 ms at 512, +6.9 ms at 32K)

The round is about 15 ms verify, 4 draft steps and teacher rows. Three deviations:

- **2a. Per-key cost of FP8 attention, not split count.** (Corrected 2026-10-22. The first version blamed our 85-split cap. NInfer's M=1 budget also yields 85 splits: `kMaxSplits = 256`, budget 2 × 170 SMs / 4 KV groups, `N:ops/softmax_attention/kernels/causal/partition.h:12-26`, `.../fp8/plan.cpp:93-101`.)
  - **Ours.** Every FP8 attention reader decodes K and V codes in software, then computes on BF16:
    - `decode_e4m3fn` does exponent/fraction bit manipulation, an FP32 multiply by the row scale and a BF16 round per element (`kernels/nvptx/kv_fp8.rs:177-185,367-374`).
    - This happens in the M=1/verify partials (`kernels/nvptx/attention_split_fp8.rs:35`, `attention_split_fp8_v2/staging.rs:19`), in the verify MMA staging (`attention_split_fp8_mma.rs:79-82`) and in the prefill scratch decode.
    - The partials then run BF16 (MMA for verify rows 2-5, scalar for M=1).
    - Verify uses 16-key fine slots up to 85 (`O:kernels/cuda/stream_forward/split_attention.rs:83,129-135`).
  - **NInfer.**
    - Grouped FP8 attention quantizes Hadamard-rotated Q to FP8 and runs `mma_fp8_e4m3` on the cached K codes directly (`N:.../kernels/causal/fp8/grouped_mma.cuh:204-213,336`).
    - It dequantizes V with the hardware `fp8_dequant_f16x8` (`cvt` to half2, `N:ops/common/quant/fp8.cuh:100-110`) into F16 shared memory for an F16 PV MMA (`grouped_mma.cuh:443,491`).
    - For verify widths it uses a lower split budget with `key_shift` 8, i.e. at least 256 keys per split (`.../fp8/plan.cpp:93-101`).
  - **Measured.**
    - FP8 round growth from 512 to 32K: ours +5.9 ms, NInfer +0.9 ms.
    - BF16 round growth: ours +3.3 ms, NInfer +1.8 ms.
    - The FP8-specific excess, about 5 ms at 32K, is the software decode plus BF16 compute on FP8 data.
  - **Close.**
    1. Hardware FP8 decode in every FP8 reader. Exact: E4M3 to F16 is exact, then the existing FP32 scale multiply and BF16 round are kept bit for bit.
    2. Grouped FP8 tensor-core QK on the codes, with a per-row FP8-quantized Q and verify split sizing like NInfer's. This changes arithmetic.
- **2b. Proposal head: already matched.** (Corrected. The first version described the legacy `resident_mtp` head.)
  - The bench draft is `Draft::Native` (`O:kernels/cuda/stream_forward/speculation.rs:71`). It projects through the 131,072-row Q4 proposal head (`O:kernels/cuda/resident_native_mtp_forward.rs:50`; `.../execution/proposal.rs:23-29`) with device selection and the device token chain on by default (`.../device_tokens.rs:46-51`). That is the same head NInfer selects with `--lm-head-draft` (`N:models/qwen3_5/execution/text.cpp:579-600`).
  - NInfer's FP8 round without `--lm-head-draft` (18.17 ms at 512) equals its BF16 round. The drop to 16.0 ms comes from the head, which we already use.
  - Our 1.9 ms deficit at 512 is therefore round structure: draft steps outside the graph (2c) and per-op allocation/syncs in the native draft (`O:kernels/cuda/resident_native_mtp_forward/activation.rs:43,116,194,250`; `O:kernels/cuda/native_mtp_q8_projection/launch.rs:26,384`).
- **2c. Draft not inside the round graph.**
  - **NInfer.** A round is two graph replays (`N:models/qwen3_5/program/decode.cpp:425-442,489-522`). The 4 autoregressive draft steps sit inside the captured finish graph (`N:models/qwen3_5/program/speculative/mtp.cpp:151-209`).
  - **Ours.** The verify is a separate graph or eager forward (`O:kernels/cuda/stream_forward/verify.rs:1-8`). Draft steps are host-sequenced resident forwards (`O:kernels/cuda/stream_forward/speculation/decode.rs:519-590`) with BF16 draft KV in a separate state (`O:kernels/cuda/resident_mtp.rs:74-86`). With the host logits download in 2b, each step synchronizes.
  - **Close.** Capture proposal steps 2-4 and the device argmax into the verify/finish graph (round = graph replays only).

## 2d. Separate draft prefill (+113 ms at 32K, +29 ms at 8K)

- **NInfer.** Fills the MTP KV inside each target prefill chunk: stem plus K/V projection for every row, attention only for the final row (`N:models/qwen3_5/execution/text.cpp:431-555`). It reports no separate draft prefill phase.
- **Ours.** Runs a separate draft prefill after target prefill, 2.4 / 7.8 / 29 / 113 ms at 512 / 2K / 8K / 32K. Its wide chunks use "Q8 projections in 5-row windows" (`O:kernels/cuda/stream_forward/speculation/decode/draft_prefill.rs:14-19`), so a 32K prompt issues on the order of 6,500 projection windows.
- **Close.** A wide Q8 GEMM for the draft-prefill FC and K/V projections (the `native_mtp_q8_fc_r64t128` kernel family is a starting point). Later, run it inside target prefill chunks as NInfer does. Target tokens are unaffected; only acceptance can move.

## 3. Per-request fixed cost (+99 ms at MTP4 BF16 512)

- **Measured.** Residual = full request − target prefill − draft prefill − 255 / decode rate. Ours `mtp4-bf16` is 132 / 125 / 107 / 21 ms at 512 / 2K / 8K / 32K. NInfer is 3-15 ms everywhere. Our fastest config (session reuse on) is 4.4 ms at 512, which is parity. The decode rate excludes some per-round work, so long-context residuals are approximate.
- **Ours.** Without reuse, each request builds a target session (`O:kernels/cuda/stream_forward/speculation/decode.rs:200`) and a draft session (`:286`). `ResidentState::new_with_format` zero-fills the new arena (`O:kernels/cuda/resident_state.rs:27-37,254-265`) with synchronous 1 MiB host uploads (`:12`). The target arena is 643,850,496 B and the draft arena 160,962,816 B (sample `info.arena_bytes`), which is 769 synchronous copies, or about 70-130 ms at pageable-copy rates.
- **NInfer.** Persistent program storage, round buffers and graphs are allocated and captured once at startup (`N:models/qwen3_5/program/program_impl.cpp:250-256`, per lane D also `round_buffers.cpp:125-151,350-405`). There is no per-request arena.
- **Close.**
  1. Make persistent sessions the default (`MTP_SESSION_REUSE` already proves it: residual 4.4 ms).
  2. Independently, replace the host-upload zero-fill with `cuMemsetD8Async`. Only regions that are read before they are written need zeroing (`reset_regions` already enumerates them).

## 4. BF16 prefill at 8K and 32K (+57 ms, +335 ms)

- The attention tile is not the difference. NInfer BF16 prefill uses `Tiled64` (64×64) unless it is a 16-head model (`N:ops/softmax_attention/dense/causal_cache/bf16/plan.cpp:23-27`), which matches our 64-row tile. Only NInfer's grouped (narrow-width) BF16 path launches a partition plus a merge (`N:ops/softmax_attention/dense/causal_cache/bf16/launch.cu:13-16`). Neither side splits KV for 2048-row prefill chunks (ours: `O:.../prompt_attention.rs:28`), and 32 × 24 = 768 CTAs already fill the GPU.
- The attributed remainder is GEMMs. FP8 A8 projections are +5 / +22 / +91 ms at 512 / 2K / 8K vs NInfer op benches, and RMSNorm +4 ms at 8K ([gap-budget-20261013](gap-budget-20261013.md)). The large 128×256 A8 tile has since shipped ([fp8-prefill-large-20261013](fp8-prefill-large-20261013.md)); per-shape re-measurement against NInfer's current tile table is open.
- **Close.** Re-run the per-kernel prefill budget at 8K and 32K against NInfer 64d op benches, then port the remaining A8/A4 schedule deviations: producer-warp specialization, the Tiled256 activation-scale layout, and fused-parent grouped projections (open items in [ninfer-gap-summary-20261010](ninfer-gap-summary-20261010.md)).

## 5. Draft acceptance at 32K (BF16 3.62 vs 4.18 tokens per round)

- The structure matches:
  - **Alignment:** `N:.../program/speculative/mtp_alignment.h:15-35` vs `O:.../speculation/decode.rs:315-321`.
  - **KV-only draft prefill with a final-row proposal:** `N:.../execution/text.cpp:431-555` vs `O:.../speculation/decode/draft_prefill.rs:14-19`.
  - **Greedy-prefix-plus-bonus rule:** `N:.../speculative/target_verification.cpp:22-38` vs `O:.../speculation/decode.rs:458-503`.
- The arithmetic differs:
  - our wide draft prefill uses Q8 projections in 5-row windows and "may round differently" (`O:.../draft_prefill.rs:11,14-17`);
  - our draft attention and FC are BF16 (`O:kernels/cuda/resident_mtp.rs:81-111`);
  - NInfer binds the MTP layer with its recipe format (`N:models/qwen3_5/load/mtp.cpp:5-16`, Q8_G32 by inference).

  None of these is shown to grow worse with position.
- **Close (measure first).** At 32K, run acceptance with `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_ROWS=5` and with `MTP_DRAFT_PREFILL=serial` against the default, and diff per-position proposals. If narrow prefill recovers acceptance, fix wide-prefill arithmetic. If not, compare draft logits against NInfer's MTP forward on identical hidden inputs.

## 6. Plain decode (MTP0, 0.98-0.99x)

- Per-token kernel deltas from [gap-budget-20261013](gap-budget-20261013.md): FP8 linear+add +0.40 ms, GDN input projection +0.12 ms, 0.30 ms unattributed. From [ninfer-gap-summary-20261010](ninfer-gap-summary-20261010.md): NVFP4 SwiGLU 79 vs 65 µs × 56 launches, which needs NInfer's interleaved gate/up weight layout.
- **SwiGLU, code evidence.**
  - **NInfer** runs the joined gate/up NVFP4 matrix `[34816, 5120]` as one A16 SIMT launch with a paired SwiGLU epilogue. Each output channel's gate and up rows come from one joined weight with a row-pair access pattern (`N:ops/linear/swiglu/nvfp4/shapes/n34816_k5120/a16.cu:15-24`, the paired epilogue in `N:ops/linear/swiglu/paired_output.cuh`).
  - **Ours** takes separate gate and up code/scale planes per call, one channel pair per warp (`O:kernels/cuda/stream_forward/nvfp4_swiglu_a16.rs:14,25-26`).
- **FP8 linear+add.** Ours mirrors NInfer's e31bc99 decode linear-add with the residual in the GEMV epilogue (`O:kernels/cuda/stream_forward/fp8_a16.rs:5-7`). NInfer 64d now routes per shape (`N:ops/linear/add/fp8/shapes/n5120_k6144.cu`, `n5120_k17408.cu`), so its current schedule should be re-diffed against ours.
- The ratio slips from 0.993 at 512 to 0.985 at 32K. That is the same capped 85-split M=1 attention plan as gap 2a (`O:kernels/decode_attention_plan.rs:103-106`) against NInfer's SM-budgeted M=1 partition (`N:ops/softmax_attention/dense/causal_cache/fp8/plan.cpp:93-101`).
- **Close.** The 2a partitioning, then the SwiGLU weight repack and FP8 linear+add schedule work already scoped in those findings.

## Order of work (corrected)

1. Persistent sessions by default plus a device memset zero-fill. Removes about 100 ms per request.
2. Hardware FP8 decode in every FP8 reader. Exact.
3. Wide draft-prefill projections (gap 2d).
4. FP8 tensor-core attention: grouped verify/decode (2a), then 128-row tiled prefill (gap 1). CHANGED arithmetic.
5. Draft steps inside the round graph, with persistent native-draft buffers (2b/2c).
6. The 32K acceptance measurement, then a fix by result.
7. The prefill attention and GEMM re-budget at 32K against NInfer op benches; the MTP0 kernel ports.
