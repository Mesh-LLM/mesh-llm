# NInfer gap summary, 2026-10-10

Qwen3.8-27B NVFP4 on the RTX 5090 (Carrack GPU0), current defaults at
f85dead15, compared with the NInfer d44ab584 reference
([reference bench](ninfer-reference-bench-20261009.md)). Evidence:
[final-comparison-20261010](../evidence/final-comparison-20261010/).

## Whole model

| Measure | Start of session | Now | NInfer | Gap |
| --- | --- | --- | --- | --- |
| Prefill story-128 (106 tok) | ~2,910 | 3,138 | 3,455-3,556 | -10% |
| Prefill pg19-512 | ~7,070 | 8,235 | 10,588 | -22% |
| Prefill wiki-2k (2048 chunks) | ~7,800 | 9,217 | 15,218 | -39% |
| Prefill pg19-8k (2048 chunks) | ~7,250 | 8,430 | 14,421 | -42% |
| Plain decode, BF16 KV | 62.2 | 62.5-63.0 | 76.8 | -18% |
| MTP4 pg19-512, 256 tok | ~90.0 | 113.7 | 195.9 | -42% |
| MTP4 story-128, 256 tok | ~68.5 | 88.3 | 150.0 | -41% |

Units are tokens per second. Plain decode tokens are bit-identical to the
session-start reference (story-128 e3266aa9, pg19-512 44ce928a). MTP4
acceptance is 0.545 (pg19) and 0.365 (story), equal to NInfer on the same
prompts, and `verify_argmax_chain_equal` is true. NInfer MTP4 runs with FP8 KV;
ours runs with BF16 KV.

## Why each gap remains

**MTP4.** The acceptance rate matches, so the whole gap is round cost. NInfer
spends about 16 ms per round. Ours spends about 19.2 ms on the five-row verify
forward (down from 30.3 ms) plus about 7 ms of host-synchronized draft and
teacher forwards. Moving drafts into the stream graph (V4) was not done. The
verify forward is now dominated by NVFP4 small-T kernels that are already
within 5% of NInfer's T=5 op bench, FP8 small-T projections, per-row norms and
942 launches.

**Plain decode.** Per-launch, cold-cache comparisons against NInfer op benches:

| Kernel | Ours | NInfer | Launches/token |
| --- | --- | --- | --- |
| NVFP4 SwiGLU A16 | 79 us | 65 us | 56 |
| FP8 GDN input + conv | 65 us | 53 us | 48 |
| FP8 linear+add A16 | 27.8 us | 22.5 us | 72 |
| NVFP4 linear+add A16 | 34.8 us | 36.5 us | 56 |

These four account for about 2.3 ms of the 3.0 ms per-token difference. The
FP8 kernels use the same schedule and arithmetic as NInfer; static-K unrolling,
plain code loads and software prefetch were measured and did not help. The
SwiGLU gap needs NInfer's weight layout (interleaved gate/up rows, swizzled
scales), which is a weight repack.

**Prefill.** The SwiGLU, linear+add and FP8 A8 tiles now use TMA and are
bit-identical, but they still run about 1.6x NInfer per launch (SwiGLU 266 us
vs 168 us at T512). Missing pieces: a dedicated producer warp with
`setmaxnreg` (our kernels sit at 250-255 registers, so the register file
cannot hold the extra warp), swizzled weight scales with `ldmatrix`, FP8 split-K
schedules for long prompts, and fused RMSNorm + FP8 quantize
(`fp8_quantize_bf16` is 4.4 ms over 224 launches at pg19-512).

## Incident

The Carrack mirror missed the Batch A default flip (30e036c58) until
2026-10-10, so a first final MTP4 run read 97.9/74.9 tok/s. After syncing all
changed files and rebuilding, the numbers match Batch A. The stale files
affected only verify rows 2..=8, so prefill and plain-decode trials in between
stay valid.

Update 2026-10-10: device proposal selection and the teacher head skip raised
MTP4 to 113.7 / 88.3 tok/s (table above); see
[device proposal](stream-mtp-device-proposal-20261010.md) and
[teacher head skip](stream-mtp-teacher-head-skip-20261010.md).

Still open after Batch D:

- Draft and teacher forwards cost about 6.5 ms per round (pg19-512: draft
  0.267 s, teacher 0.252 s over 81 rounds). Each native draft forward runs on
  the default stream, allocates fresh buffers per op and synchronizes after
  nearly every launch: `resident_native_mtp_forward/activation.rs` (gate and
  SiLU), `resident_norm/norm.rs`, `native_mtp_q4_operator/resident/launch.rs`,
  `native_mtp_q8_fc_operator/launch.rs`, `resident_attention_core.rs`,
  `resident_attention_prepare.rs` and `resident_attention_gate.rs`. Those
  modules are shared with the resident trials, so removing the syncs, or moving
  the draft into the stream graph as NInfer does, is a separate change. Even a
  free draft and teacher would leave the round at the ~21 ms verify forward,
  above NInfer's whole ~16 ms round.
- Fused RMSNorm and FP8 quantize was not ported. The quantize itself now uses
  the hardware E4M3 conversion
  ([stream-prefill-fp8-quantize-cvt-20261010](stream-prefill-fp8-quantize-cvt-20261010.md)):
  4.4 -> 1.66 ms per pg19-512 prefill, wiki-2k 9218 -> 9500 and pg19-8k
  8430 -> 8664 tok/s. Fusion could save at most ~1.7 ms more (~2%).
- Skipping the success-path syncs in the draft forward was measured and was
  noise ([stream-mtp-draft-async-20261010](stream-mtp-draft-async-20261010.md));
  per-op `cuMemAlloc`/`cuMemFree` still drains the device, so the real fix is
  persistent per-session buffers across those shared modules.

Update 2026-10-10 (native layout): NVFP4 weight scales now load in NInfer's
M128x4 layout without conversion and all kernels index it
([native-nvfp4-layout-20261010.md](native-nvfp4-layout-20261010.md)).
pg19-512 prefill rose to 8,235 tok/s; decode SwiGLU stayed at ~80 us, so the
remaining decode gap is not the scale layout.

Update 2026-10-10 (prefill batch P-1..P-8): the M32/M64 A4 tiles (default,
+9.6% at 32 rows) and the 128-token TMA linear+add for 256..1023 rows
(default, pg19-512 8,234 -> 8,370 tok/s) shipped token-identical and
sanitizer-clean. Every other NInfer prefill feature ported in the batch measured
slower on this model and stays opt-in: FP8 A8 tile table (all tiles slower than
64x128), fused RMSNorm + FP8 quantize (-0.4%), 384-thread warp-specialized A4
TMA (-19%, 168-register cap spills ~300 B), FP8 split-K (-5.6% to -12%,
arithmetic changes). Prefill now: story-128 ~3,380, pg19-512 ~8,372,
wiki-2k ~9,503, pg19-8k ~8,666 tok/s. Not ported: Tiled256 activation scales
(our TMA kernels already fetch row-major activation scales with one 2D box per
two K tiles) and fused-parent grouped projection launches.

## Combined sweep after native layout (2026-10-10)

Same-day run on Carrack GPU0 at HEAD 0c2805006, which loads every NInfer
tensor as a byte range (native M128x4 NVFP4 scales, tap-major GDN conv,
`[query | gate]` q_proj). NInfer d44ab584 rerun the same evening
([evidence](../evidence/combined-sweep-20261010/)).

| Workload | Ours | NInfer | Gap |
| --- | ---: | ---: | ---: |
| Prefill story-128 (106 tokens) | 3,375 | 3,506-3,555 | -4% |
| Prefill pg19-512 | 8,372 | 10,593-10,605 | -21% |
| Prefill wiki-2k (2048 chunks) | 9,504-9,509 | 15,147-15,198 | -37% |
| Prefill pg19-8k (2048 chunks) | 8,670-8,672 | 14,394-14,400 | -40% |
| Decode, BF16 KV (story-128 / pg19-512) | 63.06 / 62.93 | 77.1 / 77.1 | -18% |
| MTP4 pg19-512 | 115.8 (acc 0.545) | 196.9 (FP8 KV) | -41% |
| MTP4 story-128 | 90.1 (acc 0.365) | 150.8 (FP8 KV) | -40% |

Our tokens match the earlier references on every workload (chunk wiki-2k
`eb383a56`, pg19-8k `dc620de6`). NInfer numbers match its 2026-10-04 run
within 1%. The causes listed above still hold: MTP round cost (verify ~21 ms
plus ~6.5 ms of synchronous draft work against NInfer's ~16 ms round),
per-launch decode kernel gaps, and prefill kernels that remain ~1.6x slower
per launch at 2K-8K chunks.
