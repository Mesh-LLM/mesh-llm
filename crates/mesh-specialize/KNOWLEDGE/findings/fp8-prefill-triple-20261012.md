# Three-way attention Q/K/V TMA FP8 prefill (2026-10-12)

Status: Blocked, opt-in (`MESH_SPECIALIZE_FP8_PREFILL_TRIPLE=on`, default off).
Commits: d47bdc43f (entry + host), 8dd123bd7 (gate on live Q codes).
GPU: RTX 5090 (Carrack GPU0), driver 615.71.09.
Evidence: `KNOWLEDGE/evidence/fp8-prefill-triple-20261012/` (w58, w59 runs and scripts).

## What it does

`fp8_a8_prefill_tma_mxf8_triple` launches the attention q|gate, k and v
projections as one grid over a shared quantized input, extending the paired
qkv+z / k+v launch to three matrices.

## Results

- w58 (triple on, default quantize schedule): 5 of 6 runs failed with
  `nonfinite logit at 0`. story-128 finished at 4,034 tok/s against 3,970
  default, but the tokens were wrong (c52f7c34 vs 83ec6843). The default
  schedule lets K/V outputs reuse Q's FP8 codes slot after the Q op, while
  the fused kernel still reads it.
- 8dd123bd7 runs the triple only when the quantized input stays live
  (`MESH_SPECIALIZE_FP8_QUANTIZE_SCHEDULE=reuse-input`).
- w59: every reuse-input arm exits 1 with `reuse-input does not support
  MESH_SPECIALIZE_VERIFY_SCHEDULE=ninfer` (`stream_forward/functions.rs`
  L466-471, which also rejects `FP8_DECODE_SCHEDULE=a16`). Both are defaults,
  so the triple cannot run at defaults. Default arms matched all references.

## Rule

The upper bound from the broken run is about +1.6% at 106 tokens. Unblocking
it needs a program liveness extension that keeps Q's codes live through the
K/V outputs; not worth it before the larger long-prefill and MTP items.

## Qualification 2026-10-14

See [the retained qualification evidence](../evidence/optimization-qkv-20261014/README.md).
The 21/21 identity pairs passed, but timing supported improvement only at input
512; inputs 8192 and 32767 failed the timing gate. Racecheck remains
unqualified after OOM kills (not race evidence). The candidate is rejected as a
default and remains opt-in (`MESH_SPECIALIZE_FP8_PREFILL_TRIPLE`, default off).
No gain is claimed; a 512-only win does not justify a length-dependent default
without a length-gated design.
