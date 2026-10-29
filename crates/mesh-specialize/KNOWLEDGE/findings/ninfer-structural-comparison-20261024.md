# Structural comparison with NInfer dev 2c94555b (2026-10-24)

## Source recheck, 2026-10-25

The measurements below retain their historical scope, but several causal claims
and estimates are superseded by the [focused follow-up](../optimization-followup-20261025.md).
Both attention tile loops have two CTA barriers and next-tile copy overlap, not
three versus one. NInfer's N5120/K10240 draft FC selects R64T128 above 48 tokens;
ours already has a negative opt-in candidate for that tile. The final all-flags
profile puts aggregate FP8 GEMMs ahead and NVFP4 near parity, so the old 85 ms
producer/register estimate is not a current measured gap. The TMA register split
also must not be generalized to NInfer's A16 sliced-K verify kernels.

Question: where exactly do we differ from NInfer, by how much, and why? Basis: the stage-3 Phase 0 nsys
profiles on Carrack GPU0 (RTX 5090), fp8 KV, 256 output tokens: `profile/{ours,ninfer}-round-{pg19-8k,wiki-32k}`
(full MTP4 requests, graphs on, back to back), the matched run (`evidence/stage3-20261024/matched/samples.jsonl`,
7 pairs), and both source trees (ours at 9e80ad982, NInfer `~/dev/oss/ninfer-dev-2c94555b`). The numbers are the
Phase 0 baseline before the ten stage-3 lanes. Lane savings are listed separately.

## 1. Where a request's time goes (fastest stack, medians of 7)

| Phase | 8K ours | 8K NInfer | 8K delta | 32K ours | 32K NInfer | 32K delta |
|---|---|---|---|---|---|---|
| Target prefill | 634 | 576 | +58 | 3121 | 2795 | **+326** |
| Separate draft prefill | 30 | 0 | +30 | 116 | 0 | **+116** |
| Rounds (rounds x ms/round) | 88.5 x 18.47 = 1634 | 95.5 x 16.70 = 1595 | +39 | 64.8 x 20.09 = 1301 | 64.5 x 16.96 = 1094 | **+207** |
| Rest | 9 | 12 | -3 | 5 | 22 | -17 |
| Full request | 2308 | 2183 | +125 | 4543 | 3912 | **+631** |

- **Acceptance is not a gap.** We accept as many or more draft tokens at every length (8K: 2.89 vs 2.68 tokens per
  round, 32K: 3.95 vs 3.97), so the 8K round count favours us.
- **Launch counts are equal.** Both engines run about 815-918 kernels per round, flat with context, and prefill
  wall time equals kernel time on both sides (gaps 3-11 ms). The gap is kernel duration, not launches or host time.
- At 32K the 631 ms splits into **prefill 326 (52%), draft prefill 116 (18%), rounds 207 (33%)**.

## 2. Prefill, per family (target prefill window inside the MTP4 request)

GEMMs are matched by grid shape (NInfer uses one kernel name per format: `nvfp4_a4_tma_kernel` grid 272x8 is the
gate/up+SwiGLU and 40x8 the down projection; `fp8_a8_tma_mma_kernel` grid 2176 is the MTP-off SwiGLU). Raw tables:
`families-mtp4.txt` in the run root.

| Family | 32K ours | 32K NInfer | 32K delta | 8K delta |
|---|---|---|---|---|
| Prompt attention main | 864.5 | 770.1 | **+94.5** | +8.8 |
| Attention prep (Q/K prepare, gate, KV encode) | 71.8 | 7.9 | **+63.9** | +16.0 |
| FP8 projections (QKV/O/GDN in/out) | 807.6 | 754.3 | **+53.3** | +13.3 |
| GDN prepare / gating / Q/K norm / gated norm | 112.2 | 60.0 | **+52.2** | +13.1 |
| FP8 activation quantize | 48.5 | 18.2 | **+30.3** | +7.5 |
| NVFP4 down + residual | 289.2 | 263.8 | **+25.4** | +6.1 |
| Residual / embedding norms | 51.9 | 27.4 | **+24.5** | +6.3 |
| NVFP4 activation quantize | 42.4 | 30.3 | +12.1 | +3.0 |
| LM head + greedy per chunk (ours only) | 12.9 | 1.3 | +11.6 | +2.0 |
| FP8 SwiGLU (MTP-off layers) | 145.6 | 136.8 | +8.8 | +2.3 |
| NVFP4 gate/up + SwiGLU | 523.2 | 516.6 | +6.6 | +1.3 |
| Attention merge | 57.7 | 54.2 | +3.5 | +0.8 |
| GDN recurrence | 135.8 | 138.0 | -2.2 | -0.2 |
| GDN conv | 41.3 | 51.1 | -9.8 | -2.3 |
| Draft K/V inside prefill (NInfer only) | 0.0 | 24.2 | -24.2 | -6.0 |
| **Total** | 3204.6 | 2854.1 | **+350.5** | +72.0 |

Why, from the source:

1. **The GEMMs lack NInfer's producer warp (+53 FP8, +25 NVFP4 down, plus a share of SwiGLU).** NInfer's TMA GEMMs
   run a dedicated producer warp (FP8: 288 threads = 32 producer + 256 consumers, `fp8_schedule.cuh:183`; NVFP4:
   384 = 128 producer + 256 consumers with `setmaxnreg.dec 40` / `inc 232`, `nvfp4_schedule.cuh:154`,
   `nvfp4_a4_tma.cuh:160-221`). The consumers never issue loads and run at 166-168 registers. Our ports use 256
   threads where thread 0 issues TMA between its own MMAs (`fp8_a8_prefill_tma.rs:8`,
   `nvfp4_a4_linear_add_tma.rs:6`) and run at 210-229 registers. Per launch at 32K: FP8 1024-row tile 565 vs 496 us
   (+14%), FP8 1020/768-row tile 412 vs 446 us (we win), NVFP4 down 325 vs 296 us (+10%), NVFP4 SwiGLU 588 vs 579 us
   (+1.5%). We tried the producer warp (`_ws`, `stream-prefill-tma-ws-20261010.md`): 19% slower, because ptxas
   allocates the whole entry at the 168-register launch cap, so the consumer path spills. NInfer gets 232-register
   consumers because nvcc allocates per region after `setmaxnreg`. **This is a toolchain gap, not a design gap.**
   The fix is a consumer body compiled for 232 registers: a separate PTX function called after `setmaxnreg.inc`,
   or a hand-scheduled consumer.
2. **Prompt attention main kernel (+94.5): same instruction, different loop.** Both kernels use the same grid
   (16x24x7), 256 threads, the same `kind::mxf8f6f4` m16n8k32 MMA and the same ldmatrix k+1 pipelining for QK
   (`mxfp8_tiled_mma.cuh:300-335` vs `attention_prompt_fp8_mma_v2_ops.rs::scores`). The difference is where the
   barriers fall. NInfer converts V in place while the query warps keep their row state in registers. It runs
   one `__syncthreads` after QK, issues the next tile's cp.async straight away, and does the softmax and PV with
   no further CTA barrier. Ours, in v2 and in v3 (`attention_prompt_fp8_mma_v3.rs:62-99`), runs three barriers
   per key tile (after convert+QK, after PV, plus the prefetch wait), so the next tile's loads overlap less of
   the compute. The per-launch medians: v2 3580 us, NInfer 3204 us (+11.7%). R2 v3 at 255 registers recovers
   about 1.5% of prefill (0.985 at 32K), roughly 47 ms. About 47 ms remain.
3. **Attention prep (+63.9) and the GDN small kernels (+52.2), compared with NInfer's fused 128-wide RMSNorm.**
   NInfer does the Q/K norm, RoPE, gate sigmoid and FP8 KV write in a few fused kernels (`rmsnorm_d128_bf16x2`
   13.8 ms for both attention and GDN Q/K, `sigmoid_mul_bf16x8` 5.0, `rope_fixed` 1.5, `write_fp8` 1.4). We run
   separate `attention_qk_prepare` 33.7, `attention_gate_bf16` 30.0, `gdn_qk_norm` 52.1, `gdn_gated_rms_norm`
   15.9 and `gdn_gating_*` 20.2. R1, R3 and R5 removed part of this: 0.986 / 0.987 / 0.988 of prefill, about 40 ms
   each at 32K. Several lanes overlap here, so the remaining gap is uncertain. The final all-flags profile
   measures it.
4. **FP8 activation quantize (+30.3).** NInfer's `fp8_a8_quantize_kernel` takes 6 us per launch, ours 15 us at the
   same grid (2048 CTAs x 256). We also launch it as a separate kernel 2560 times against NInfer's 2304. Both
   engines quantize before every A8 GEMM; neither fuses it into the producer's epilogue.
5. **Residual/embedding norms (+24.5).** Covered by R7 (256-thread CTA); the remaining part is the EXACT div/sqrt
   epilogue versus NInfer's `rsqrtf`.
6. **We run the LM head and greedy on every prefill chunk (+11.6 at 32K).** NInfer runs the head only on the last
   chunk. We run `fp8_a16_head_mma` + `greedy_bf16_*` 16 times at 32K (once per 2048-row chunk), about 0.8 ms per
   chunk. This is a pure waste item.
7. **NInfer builds the draft K/V inside the prefill chunk loop (24 ms at 32K).** We do it in a separate pass after
   the prefill (section 3).

## 3. Separate draft prefill (+116 ms at 32K, +30 at 8K)

NInfer runs the MTP draft layer's prompt pass (FC + K/V projection) inside the target prefill's chunk loop as
`prefill.mtp_chunk`, using `q8_a16_mma` (18.5 ms) + `q8_pair_gemm` (4.9 ms) = **24.2 ms at 32K**. We run a separate
pass after the target prefill: `native_mtp_q8_sliced_k_fc_c8` 94.5 ms + `native_mtp_q8_projection_kv_c8` 18.6 ms +
norms 3.7 = **about 117 ms at 32K**.

- The FC is **5.1x slower** at the same work (5120 x 10240 over 32K rows). Ours is a port of NInfer's sliced-K
  *decode* kernel (T1/T5 tiles, `native_mtp_q8_sliced_k_fc.rs:1-5`) widened to 8 rows per tile. It re-reads the
  weights once per 8 rows. NInfer's prompt path uses its tiled Q8 MMA GEMM instead (`q8_a16_mma_r128_t64` etc.,
  `q8_launch.h:14-23`), which reuses weights across 64-128 tokens.
- `MTP_DRAFT_PREFILL_FUSED` (F3, fix wave) already matches NInfer's placement, inside the chunk loop, and measured
  neutral, because the moved work is just as slow (`fix-wave-qualification-20261023.md:116-125`). **The fix is the
  kernel, not the placement.**
- **Size: about 92 ms at 32K (2.0% of the request), about 24 ms at 8K.** No other single kernel gap is this big.

## 4. MTP rounds (busy ms/round, baseline profile)

| Role | 8K delta | 32K delta | Why | Stage-3 lane |
|---|---|---|---|---|
| Target verify attention | +0.48 | **+1.15** | F1b grouped kernel 2.1x NInfer at 32K, 255 regs / 248 B spill, plus a BF16 split-reduce where NInfer uses a light natural merge | R6a (round 0.942 at 32K) |
| Draft-layer attention | +0.27 | +0.61 | our draft K/V stays BF16 through split-decode; NInfer runs it through the FP8 grouped kernel | R6d (0.978) |
| NVFP4 verify down | +0.45 | +0.51 | `nvfp4_verify_down_add` vs NInfer `nvfp4_a16_simt` | R6b (0.980) |
| GDN verify | +0.26 | +0.13 | 5 copies + conv + record per layer vs record + projected conv | R6c (0.985) |
| LM head | +0.76 | +0.76 | not a gap: NInfer's head is one of its FP8 sliced-K launches; projections + head 5.84 vs 5.95 | - |
| FP8 projections | -0.87 | -0.77 | we are faster | - |
| Launch/host gap | +0.01 | +0.22 | equal launches (about 900/round); our gap at 32K comes from extra copies between kernels | after R6 |
| **Busy + gap** | +1.75 | **+3.15** | | |

With the stage-3 round lanes, the per-flag 7-pair ratios multiply to about **0.89 at 32K**, which would take the
32K round from 1.184x to about 1.05x NInfer. The remaining round gap at 32K is about 0.85 ms. Most of it is the
two grouped FP8 kernels' spill: `fp8_kv_grouped_mma_kernel` 248 B at 255 registers, and `fp8_kv_grouped_mma_decode`
88 B. Both have been there since 6c36f1518 and are not touched by any lane.

## 5. Ranked by remaining size at 32K (after the stage-3 lanes, ms per request)

| Rank | Difference | Remaining at 32K | Fix (why it works) | Risk |
|---|---|---|---|---|
| 1 | GEMM consumer register split (no producer warp) | about 85 (FP8 +53, NVFP4 down +25, SwiGLU +7, plus attention-free tiles in rounds) | 232-register consumer path after `setmaxnreg.inc` via a separately compiled consumer function, or a hand-register-scheduled consumer; earlier `_ws` failed only on ptxas whole-entry allocation | High: toolchain work |
| 2 | Draft-layer FC prompt GEMM | about 92 (draft 117 vs 24 when fused) | replace the sliced-K FC c8 with a tiled Q8 MMA prompt GEMM (NInfer `q8_a16_mma_r128_t64`), then keep F3 placement | Medium: new kernel, EXACT not required |
| 3 | Prompt attention loop structure | about 47 (after R2) | NInfer's one-barrier tile loop: convert V in place with row state resident, issue next tile right after QK | Medium |
| 4 | Small-kernel prep (attention + GDN) | about 40-60 (after R1/R3/R5) | fused 128-wide Q/K RMSNorm + RoPE + FP8 write, as NInfer's `rmsnorm_d128` + `rope_fixed` + `write_fp8` | Low-medium |
| 5 | FP8 quantize per launch | about 20-30 (R1 cut part) | match `fp8_a8_quantize_kernel` (6 us/launch); fewer launches | Low |
| 6 | LM head + greedy on every prefill chunk | about 12 | only the last chunk needs logits | Low, pure waste |
| 7 | Grouped FP8 attention spills (rounds) | about 0.5 ms/round = 32 ms at 32K | remove the 248 B and 88 B spills (same method as R6a: opaque loop bound, register budget) | Medium |
| 8 | Residual/embedding norm epilogue | about 15 | NInfer's `rsqrtf`; CHANGED class | Low |

Items 1-3 come to about **225 ms at 32K, roughly 5% of the request**: the size of what is left after the stage-3
lanes. Items 4-8 add another 120-150 ms.
