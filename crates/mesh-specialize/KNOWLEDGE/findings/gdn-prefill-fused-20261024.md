# Fused GDN prefill prepare, 2026-10-24

Opt-in `MESH_SPECIALIZE_GDN_PREFILL_FUSED=off|on`, read once (OnceLock). Unset or `off` leaves
every launch, argument, kernel name, grid and ordering unchanged; other values fail startup.
Class: EXACT (bit-identical workspaces by construction; check below proves it on a GPU). GPU NOT RUN.

## What NInfer does (references at e31bc99, newest head 2c94555)

| Stage | NInfer | Where |
| --- | --- | --- |
| Gated RMS norm | A dedicated kernel, not an output-projection epilogue: `silu_gated_rmsnorm` is called, then `linear_add` consumes the normalized tensor | `src/models/qwen3_5/execution/text.cpp:273-275` |
| Norm kernel | `rmsnorm_d128_bf16x2_kernel`, one warp per 128-wide row, instance by row count: Block128 for rows <= 384 or (> 16*SMs and <= 6144), Block512 for <= 16*SMs, else Block256 | `ops/normalization/rmsnorm/kernel/warp.cuh:76-117`, `dispatch.cpp:16-18` |
| Conv | `causal_conv1d_prefill_pairs_kernel`, one thread per channel pair and row, block 256; a second state kernel | `ops/linear_attention/causal_conv/kernel.cuh:38-70`, `launch.cu:39-66,347-353` |
| Q/K L2 norm | Folded into chunk prepare (`prepare_kernel<true>`, `Normalize` branch); no separate norm kernel or FP32 Q/K | `recurrence/chunked/prepare.cu:19,44-62,158-164`, `gated_delta_net.cpp:220` |

Our gated norm (`gdn_gated_rms_norm_ninfer`: warp per row, 4 warps per 128-thread CTA, FP32 SiLU with
`ex2.approx`) and conv (`causal_conv4_ninfer_prefill`: thread per channel pair and row, block 256,
state folded into the last row) already have NInfer's geometry. Only the Q/K norm differs structurally.

## Measure-by-reasoning (32K prompt = 16 chunks of 2048 rows; 16 key heads, 48 value heads, width 128)

Per GDN layer and chunk: Q/K elements = rows x 16 heads x 128 = 4.19 M each.

| Kernel | Measured ms | Bytes / CTAs | Candidate | Expected |
| --- | ---: | --- | --- | --- |
| `gdn_gated_rms_norm_ninfer` | 16.0 | reads x and z, writes out: 3 x 2 B x rows x 48 x 128 = 75.5 MB per layer-chunk, 24576 CTAs of 128 threads; about 13-14 ms at 1.5 TB/s effective | none: same traffic and warp-per-row shape as NInfer's `rmsnorm_d128_bf16x2`; the CTA-width variant lives in `gated_rms_norm_rows.rs` (lane r1-gate) | below 3 ms, not implemented |
| `causal_conv4_ninfer_prefill` | 39.6 + 2.6 | 2 B in + 2 B out per element (DRAM floor), 4 window reads served by L1/L2; 40960 CTAs of 256 threads, one pair x one row each | an 8-row register window would cut L1/L2 requests, not DRAM bytes | unproven, not implemented (a drafted variant was reverted: no GPU to bound the gain) |
| `gdn_qk_norm` + `gdn_chunk_ninfer_prepare` | 48.8 + 25.1 | norm: reads Q,K BF16 (2 x 2 B x 4.19 M = 16.8 MB), writes FP32 Q,K (33.6 MB); prepare re-reads those FP32 (33.6 MB) and writes the same workspaces. 32768 norm CTAs of 256 threads | fuse the norm into prepare: removes the FP32 write+read (67 MB per layer-chunk) and the norm launch; prepare reads BF16 (16.8 MB) instead of FP32 | about 20-30 ms of the 48.8 ms (r1-gate's row variant reaches 11.8 ms, so the fused path should land at or below that plus a small prepare increase) |

## Implemented

| Entry | Launch | Notes |
| --- | --- | --- |
| `gdn_chunk_ninfer_prepare_fused` | grid `value_heads * ceil(rows/16)`, block 256, static shared 11648 B (the existing prepare tile) | Reads BF16 Q/K from the conv-output row (`g.conv[1]`), normalizes in registers, then the unchanged `prepare` body |

The Q/K sum of squares reproduces `gdn_qk_norm`'s 256-thread shared halving tree bit for bit: thread
`j` of a row's 16 threads holds columns `8j..8j+8`; strides 64/32/16/8 add element `e` of thread `j`
and `j+8/4/2/1` (butterfly deltas 8/4/2/1; FP32 addition is commutative), strides 4/2/1 fold the eight
partials of the surviving thread as `((d0+d4)+(d2+d6)) + ((d1+d5)+(d3+d7))`, and the stride-128 step adds
zeros (exact). Then `sqrt.rn`, `div.rn(1, root)`, `mul.rn`, and for Q `div.rn(.., sqrt.rn(128))`.
The host test `butterfly_reduction_matches_halving_tree_bit_for_bit` checks this on five seeds.

The prepare body was refactored (not duplicated): `prepare_with` takes the Q/K tile loader; the
original entry passes the FP32 loader. Its default-off PTX differs from baseline only in register names and
one branch polarity (`setp.ge` + `@%p bra` instead of `setp.lt` + `@!%p bra`); arithmetic is untouched.

## Host wiring

`layers.rs`: when flag on, prefill is the NInfer chunked schedule, and no GDN recording is active, the
`gdn_qk_norm` launch is skipped and `gdn_chunked_ninfer::enqueue` launches the fused entry with
`[conv_out, g, beta, qk, control, rows, key_heads, value_heads]`. The `g.q`/`g.k` slots stay planned (unused);
recorded verify forwards, rows < 16 and the other schedules keep the old path. Prefill-small row
variants (`MESH_SPECIALIZE_PREFILL_SMALL_KERNELS`) only replace `gdn_qk_norm`, so they are bypassed
when this flag is on and the chunked schedule applies.

## Operator check

`xtask specialize gdn-prefill-fused-check --ptx PATH --device 0 --output NEW_FILE` runs rows 1, 7, 2048:
`gdn_qk_norm` + `gdn_chunk_ninfer_prepare` (reference) versus `gdn_chunk_ninfer_prepare_fused`, random
BF16 QKV in [-3, 3), random gates and beta, poisoned 64-byte guards, and compares both workspaces (QkChunk
BF16, ControlChunk FP32): max abs diff, bit-mismatch count, finiteness, guards, and CUDA resources
(registers, static shared, local bytes) per entry. Zero mismatches are required.

## Not done

* Conv and gated norm: no change with expected gain >= 3 ms and a safe exactness argument (above). Conv
  needs a Carrack profile of the L1/L2 hit rate before an 8-row register window is justified; gated norm
  belongs to lane r1-gate.
* `gdn_gating` / record paths untouched.

GPU NOT RUN. Expected effect is reasoning only; no model prefill claim.
