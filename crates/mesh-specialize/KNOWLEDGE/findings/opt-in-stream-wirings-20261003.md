# Opt-in stream wirings, first GPU timings (2026-10-03)

Status: four opt-in schedules wired into the stream path and timed. None is
promoted. None has been scored under the 2026-10-02 quality gate.

## What was wired

All default off. Each selector errors on unknown values at `Functions::new`.

- `MESH_SPECIALIZE_FP8_DECODE_SCHEDULE=a16`: rows==1 FP8 projections, including
  the head, read BF16 activations directly through `fp8_a16_decode`. Rejects
  `FP8_QUANTIZE_SCHEDULE=reuse-input`.
- `MESH_SPECIALIZE_NVFP4_SWIGLU_SCHEDULE=a16`: fused NVFP4 gate/up with SwiGLU
  epilogue for 1-row forwards (`nvfp4_swiglu_a16`). Not bit-identical to
  `separate`. Unlike the legacy fused path, it also fuses past==0.
- `MESH_SPECIALIZE_KV_DTYPE=fp8`: stage 1 of the FP8 KV codec. K/V state holds
  E4M3 codes plus FP16 scale and u32 status per row. Each layer encodes the
  appended rows, then decodes the whole prefix into BF16 scratch for the
  unchanged attention kernels. No Hadamard rotation. Decode status is not read.
  Graph capture, the legacy model, resident MTP and native MTP reject it.
- `MESH_SPECIALIZE_GDN_PREFILL_SCHEDULE=chunked`: rows>1 GDN recurrence via
  `gdn_chunk_prepare/solve/finish`, 16 rows per chunk, state ping-pong through
  arena scratch. Not bit-identical (F04 bound 2e-4).

Bug found on GPU: the arena planner modeled the FP8 projection input as dead
after the quantize op, so A16 could read an input aliased with its own outputs
("nonfinite logit at 8217"). `program.rs` `projection()` now lists `input` as a
read of the second FP8 op. Failed runs are retained in `perf-decode-20261003-a`.

## Timings

Recipe: `evidence/perf-wiring-20261003/perf-bench-20261003.sh` (copy of
`reassess-20260927/run-exact-candidates.sh` structure). GPU0 RTX 5090 exclusive
via `gpu-exclusive.sh`, both authorized units restored and Ninfer health ok
after every trial. `qwen-model-bench`, 256 outputs, 2 repetitions, forward then
reverse order, pinned token files story-128 (106 tokens) and pg19-512 (512).
Control is the qualified combined path (stream, vector16, reuse-input,
paired-fp64, prmt, staged-fp64, prefix-parallel-v2).

xtask `c437e4947f3ba91e27c13c261380d932f8833f9af7d0c922084d0b56319c5018`
(trials b, c; trial a used pre-fix `e09fbfa4...`), PTX
`87e6f16e4096c1a2e130b75a07af25fc1e0ab1cd3bf23cfdd44d08fffab5c848`, artifact
`74d2c571...`.

| Candidate | 106 prefill | 106 decode | 512 prefill | 512 decode | First token divergence (106/512) |
|---|---|---|---|---|---|
| control | 306.9 | 45.08 | 327.9 | 40.51 | n/a |
| fp8 a16 | ~306 | 45.47 | ~328 | 40.83 | 26 / 202 |
| nvfp4 swiglu a16 | ~307 | 29.2-29.8 | ~328 | 27.9 | none (256 equal) |
| kv fp8 | 306.5 | 45.11 | 326.7 | 41.46 | 8 / 8 |
| gdn chunked | 327.8 | 45.07 | 351.4 | 40.51 | 26 / 14 |

Tok/s, medians. Control reproduces the historical 45.10/40.53. Repetitions
were token-equal within every candidate.

## Reading

- A16 FP8 decode buys under 1%. Activation quantize is not where decode time
  goes; the FP8 weight kernels themselves run near half of peak bandwidth.
- NVFP4 SwiGLU A16 is a 35% regression and grows the arena (32.8 to 47.5 MB at
  106 inputs). It needs a schedule rewrite before it is worth scoring.
- FP8 KV stage 1 is +2.3% decode at 512 despite whole-prefix re-decode per
  layer. Its value is capacity; speed needs the fused FP8 split-KV kernel.
- Chunked GDN prefill is +7%. The stream bench runs one-shot prefill, so this
  is far from Ninfer's 3,378/8,563 prefill.
- Wide NVFP4 prefill (`NVFP4_PROFILE=wide-prefill`) is not wired into the
  stream path, which requires `NVFP4_PROFILE=baseline`. All four runs exit 1.

Not run: decode-mode `qwen-model-score`, sanitizers on the new paths, long
context via `qwen-chunked-bench`. The current gap to Ninfer (76.3 decode at
MTP0) is not closed by any of these wirings. The remaining decode gap needs
faster weight kernels (FP8 vector16 and NVFP4 prmt at ~51% of bandwidth),
fused epilogues and fewer launches, not activation-format changes alone.
