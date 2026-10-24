# Prefill lanes P1-P3: qualification against NInfer 64d10fbf (2026-10-23)

Status: COMPLETE (2026-10-23). P1 and P3 qualified; P2 negative as dispatched, neutral after P2b, with a named fix.

## Scope

Three default-off flags closing the target-prefill gaps attributed in
`../evidence/rematch-20261023/prefill-attribution.md` (32K FP8 gap +508 ms: attention +379, FP8 GEMM +79,
GDN +61, small kernels +9).

| Lane | Flag | Class | Kernels | Lane finding |
|---|---|---|---|---|
| P1 | `MESH_SPECIALIZE_KV_FP8_PROMPT_MMA_V2=on` (needs `KV_FP8_PROMPT_MMA=on`) | CHANGED | `attention_prompt_fp8_mma_v2_k_rotated`, `attention_prompt_fp8_mma_v2_merge` | `prompt-mma-v2-20261023.md` |
| P2 | `MESH_SPECIALIZE_PREFILL_SMALL_KERNELS=on` | EXACT | `fp8_quantize_bf16_rows`, `gdn_qk_norm_rows`, `attention_qk_prepare_rows`, `attention_gate_bf16_rows`, `gdn_gated_rms_norm_ninfer_rows` | `prefill-small-kernels-20261023.md` |
| P3 | `MESH_SPECIALIZE_FP8_SWIGLU_TMA=bulk` (`on` keeps the old 64x128 TMA kernel) | CHANGED by class, bit-identical in the op check | `fp8_a8_swiglu_prefill_tma_t128r256` | `fp8-swiglu-bulk-20261023.md` |

Branches `prefill/p1-attn` (11689a395), `prefill/p2-small` (ce1ef0d83), `prefill/p3-swiglu` (473e06db3,
f0263b328), integrated on `prefill/integ` (7cd51ddbf). Lead review notes:
- P1: `launch_bounds` rewrites only the exact v2 entry (`.maxntid 256,1,1`, `.maxnreg 249`); host unit test pins
  v1 text. Split rule = NInfer's (minimum waves per split, cap ceil(keys/512)): 2048-row chunks pick 4 splits for the
  first chunk and 7 after, matching the [16,24,4]/[16,24,7] grids measured on NInfer.
- P2: `forward_prefill` delegates to the original `forward` when the flag is off; candidates are reachable only via
  `Enqueue::small()`, which requires both the prefill head marker and the loaded kernels. Decode, verify and graph
  capture never select them.
- P3: first revision repurposed the existing `FP8_SWIGLU_TMA=on` (the old negative 64x128 kernel became unreachable);
  sent back, now `on` is byte-for-byte the old behaviour and `bulk` selects the new kernel for rows 193..=2048.
  Split-K for the fused SwiGLU tail is not implemented (NInfer uses it on the last partial wave).

## Criterion 1: local checks at the integrated head

`../evidence/prefill-lanes-20261023/local/integ-checks.log` at 7cd51ddbf: fmt, clippy host and
x86_64-unknown-linux-gnu, xtask clippy, 938 lib tests, NVPTX build all exit 0; no duplicate `.shared` names.

## Criterion 2: ptxas and op checks (Carrack, sm_120a)

ptxas: 0 errors.

| Kernel | Registers | Spill (store/load) |
|---|---|---|
| `attention_prompt_fp8_mma_v2_k_rotated` | 254 offline (JIT cap 249 applied at load) | 0 / 0 |
| `attention_prompt_fp8_mma_k_rotated` (v1, reference) | 255 | 64 / 56 |
| `attention_prompt_fp8_mma_v2_merge` | 39 | 0 / 0 |
| `fp8_a8_swiglu_prefill_tma_t128r256` | 210 | 0 / 0 |
| P2 row kernels | 26 to 48 | 0 / 0 |

Op checks, all `all_passed=true`:
- `prefill-small-kernels-check`: all five kernels at rows 1/7/2048, 0 bit mismatches, max abs 0.0. Note
  `fp8_quantize_bf16_rows` reports 136 B CUDA local memory (no ptxas spill; a per-thread array placed in local).
- `fp8-swiglu-tma-check`: rows 193/512/2048, 0 mismatches, 0 outside one BF16 ulp, 210 registers, 0 local bytes.
- `kv-fp8-prompt-mma-v2-check`: rows {9,64,2048} x past {0,2047,8191,30719}; identical to v1 at matched splits;
  where v2 picks fewer splits, BF16 max abs 2.4e-4, mean 2.0e-6 (limits 2e-2 / 2e-3); host FP64 reference passes;
  producer 0 local bytes, merge 39 registers.

## Carrack incident

Attempt 1 (15:01) lost every model run after the op phase to "insufficient CUDA free memory": Docker container
`comfyui-mcp` (restart policy unless-stopped) started at 14:48 and held 14.5 GB of GPU0. Our processes were stopped by
PID; outputs kept in `attempt1-gpu-busy/`. With the user's approval the container was stopped at 15:24 and left
stopped (`container-before.txt`, `container-after.txt`). `chain.sh` now refuses to start with less than 30 GB free on
GPU0. Attempt 2 started 15:25.

## Criterion 3: identity, quality, timing

Base for every arm is today's fastest stack (`base_env` in `flags.json`): `SPECULATION=mtp4 MTP_SESSION_REUSE=on
VERIFY_DOWN_ADD=on VERIFY_FP8_SWIGLU=on SESSION_ZERO=device`, plus `KV_FP8_VERIFY_MMA=on KV_FP8_GROUPED=on
KV_FP8_PROMPT_MMA=on` for FP8. `batch-full.py` result: op, selection, identity, quality all true.

Selection: 10/10 (every flag runs on and off on both KV types).

Identity (256 tokens, two repetitions per arm):
- Exact set (P2 alone): token-identical in 12/12 cells (BF16 and FP8, MTP1 and MTP4, 512/8K/32K).
- All flags: identical in all 6 BF16 cells (P3's bulk kernel is end-to-end identical, as its op check showed). FP8
  diverges at tokens 10/13/138 for 512/8K/32K, identical at MTP1 and MTP4 and in both repetitions. These are the
  same prompts and nearly the same indices as the earlier FP8 CHANGED flags (8/13/138), i.e. near-tied tokens
  flipped by P1's different split count; quality below covers them.

Quality (`qwen-model-score`, context 512, stride 256, 49,148 scored tokens; NInfer comparison computed offline
from the same score directories against the 64d10fbf `ninfer-perplexity` reports):

| KV | Flags on vs off | Top-1 | Ours (on) vs NInfer 64d | Full-logit determinism | Verdict |
|---|---|---|---|---|---|
| BF16 | +0.000% | 1.000 | 1.61415 vs 1.62057 (-0.396%) | true | PASS |
| FP8 | +0.011% | 0.981 | 1.61478 vs 1.62086 (-0.375%) | true | PASS |

Every FP8 per-domain gate is within +0.06% (english_long_form +0.058% is the largest).

Timing: 7 AB/BA pairs per arm on the base stack above, 256 output tokens (`iso.py`, `run/iso-*/isolation.json`).
Ratios are arm/off medians with log-ratio t 95% CIs.

| Cell | Arm | Target prefill | MTP round | Full request | Rounds (off) |
|---|---|---|---|---|---|
| FP8 8K | P1 | 0.974 [0.973, 0.974] | 1.001 | 1.087 | 89 (78) |
| FP8 8K | P2 | 1.012 [1.011, 1.013] | 1.000 | 1.004 | 78 |
| FP8 8K | P3 | 0.978 [0.978, 0.979] | 1.000 | 0.993 | 78 |
| FP8 8K | all | 0.962 [0.962, 0.963] | 1.001 | 1.084 | 89 |
| BF16 8K | P2 | 1.011 [1.010, 1.012] | 1.000 | 1.003 | 90 (90) |
| BF16 8K | P3 | 0.977 [0.976, 0.977] | 1.000 | 0.994 [0.993, 0.994] | 90 |
| BF16 8K | P2+P3 | 0.988 | 1.000 | 0.997 | 90 |

P1's full-request increase at FP8 8K is acceptance only: P1 flips a near-tied token on this prompt (identity
divergence at token 13) and the continuation needs 89 rounds instead of 78; MTP round time is unchanged (1.001).
This is the same prompt where the re-match measured acceptance 0.571 (ours) against 0.414 (NInfer).

P2 is a regression on both KV types (+1.1 to +1.2% prefill). Cause found in source: `fp8_quantize_bf16_rows` keeps
`values: [u32; PAIRS]` indexed by runtime loop counters, so the JIT places it in local memory (136 B per thread,
matching the op check's `local_bytes`); every input pair round-trips through local memory. Follow-up lane P2b
(`prefill/p2b`) keeps the arrays in registers with constant indices and audits the other four row kernels.

| Cell | Arm | Target prefill (ms, off 3374.9) | MTP round | Full request | Rounds |
|---|---|---|---|---|---|
| FP8 32K | P1 | 0.943 [0.942, 0.944] (3181.8) | 1.003 | 0.961 [0.960, 0.961] | 65 (65) |
| FP8 32K | P2 | 1.010 [1.009, 1.010] (3405.9) | 1.000 | 1.007 | 65 |
| FP8 32K | P3 | 0.983 [0.983, 0.984] (3316.1) | 1.000 | 0.988 [0.988, 0.989] | 65 |
| FP8 32K | all | 0.934 [0.934, 0.935] (3153.4) | 1.003 | 0.955 [0.954, 0.955] | 65 |

At 32K acceptance is identical in every arm (65 rounds), so these are pure speed ratios. P1 removes 193 ms of
32K prefill and P3 another 59 ms; all three together remove 222 ms despite P2's 31 ms penalty. Against the re-match's
32K FP8 prefill gap to NInfer (+587 ms on today's fastest stack) that closes about 38%. P1 adds 0.3% to MTP round
time (the verify path is unchanged; the small shift is consistent with the different split count's cache footprint).

| Cell | Arm | Target prefill (ms, off 3398.4) | MTP round | Full request | Rounds |
|---|---|---|---|---|---|
| BF16 32K | P2 | 1.011 [1.009, 1.012] (3433.6) | 1.000 | 1.007 | 65 (65) |
| BF16 32K | P3 | 0.983 [0.982, 0.984] (3338.4) | 1.000 | 0.988 [0.987, 0.989] | 65 |
| BF16 32K | P2+P3 | 0.994 [0.992, 0.995] (3376.8) | 1.000 | 0.996 | 65 |

Per-flag verdict across the four timing cells (target prefill, the metric each lane targets):
- P1: FP8 8K 0.974, FP8 32K 0.943 (193 ms). Accepted for FP8 long-context prefill.
- P3: 0.978 / 0.977 / 0.983 / 0.983 at FP8 8K / BF16 8K / FP8 32K / BF16 32K, tokens identical. Accepted.
- P2 as dispatched: 1.012 / 1.011 / 1.010 / 1.011, a regression in every cell. Root cause and fix in P2b below.

### P2b follow-up (prefill/p2b 275d7f8a1, main 9f1b14e47)

Separate small Carrack run (root `prefill-p2b-20261023`, bundle from 275d7f8a1), queued behind the main batch's GPU
lock. ptxas: `fp8_quantize_bf16_rows` 125 registers, no spill, no stack frame; other row kernels 26 to 48 registers.
`prefill-small-kernels-check`: all five kernels 0 bit mismatches, max abs 0.0, CUDA local bytes 0 (was 136 for the
quantizer). Local criterion-1 sequence at 275d7f8a1: all six commands exit 0, 938 tests
(`../evidence/prefill-lanes-20261023/local/integ-checks-p2b.log`).

| Cell | P2b target prefill | MTP round | Full request | Rounds |
|---|---|---|---|---|
| FP8 8K | 1.002 [1.001, 1.003] | 1.000 | 1.001 | 78 (78) |
| BF16 8K | 1.000 [1.000, 1.002] | 1.000 | 1.000 | same |
| FP8 32K | 1.001 [1.001, 1.002] | 1.000 | 1.001 | same |
| BF16 32K | 1.002 [1.001, 1.003] | 1.000 | 1.002 | same |

P2b removes P2's regression but does not make it a win. Per-kernel FP8 32K profile, P2b off vs on
(`../evidence/prefill-lanes-20261023/p2b/run/profile-p2b-*-fp8-wiki-32k.json`, totals 3351.1 vs 3350.2 ms):

| Original kernel | ms | P2b row kernel | ms | Change |
|---|---|---|---|---|
| `fp8_quantize_bf16` | 52.1 | `fp8_quantize_bf16_rows` | 37.4 | -14.6 |
| `gdn_qk_norm` | 52.0 | `gdn_qk_norm_rows` | 12.5 | -39.4 |
| `attention_qk_prepare` | 34.0 | `attention_qk_prepare_rows` | 34.8 | +0.8 |
| `attention_gate_bf16` | 27.3 | `attention_gate_bf16_rows` | 96.0 | +68.7 |
| `gdn_gated_rms_norm_ninfer` | 17.1 | `gdn_gated_rms_norm_ninfer_rows` | 20.2 | +3.1 |

The local-memory fix worked for the quantizer (-15 ms), and the GDN Q/K norm is a large win (-39 ms), but
`attention_gate_bf16_rows` is still 3.5x slower than the original with no local memory left. Its grid is
`ceil(count/2048)` CTAs (one CTA per 2048 elements, bf16x8 per thread), which leaves too few CTAs to fill the GPU;
NInfer's `sigmoid_mul_bf16x8` launches far more blocks. Routing the gate back to the original kernel while keeping
the other four would make P2 about 54 ms faster at FP8 32K. Recorded as the next follow-up, not done here.

## Comparison with NInfer: matched end-to-end

Same matched runner, prompts and 7 AB/BA pairs as the re-match, fastest cells at 8K and 32K. Ratios are ours/NInfer
64d10fbf (lower is better except decode tok/s). Table: `../evidence/prefill-lanes-20261023/ninfer-comparison.md`.

| Cell | Metric | Oct 21 | Re-match | + P1, P2, P3 | + P1, P2b, P3 | Ours / NInfer ms (final) |
|---|---|---|---|---|---|---|
| 8K | target prefill | 1.1205 | 1.1603 | 1.1162 | 1.1058 | 636.0 / 575.2 |
| 8K | MTP round | 1.1872 | 1.1252 | 1.1263 | 1.1264 | 18.47 / 16.40 |
| 8K | full request | 1.0390 | 0.9919 | 1.0753 | 1.0726 | 2309 / 2153 |
| 32K | target prefill | 1.2332 | 1.2112 | 1.1309 | 1.1225 | 3129.3 / 2788.1 |
| 32K | MTP round | 1.4092 | 1.1876 | 1.1905 | 1.1908 | 20.09 / 16.87 |
| 32K | full request | 1.3221 | 1.2306 | 1.1737 | 1.1676 | 4551 / 3897 |

Both runs 28/28 valid, gate `complete=true`, verdict FAIL (not parity in every cell, expected). The 32K prefill gap
falls from 21% to 12%, full request from 23% to 17%. At 8K full request moved from 0.992 to 1.073 because P1 flips
a near-tied token on this prompt (re-match acceptance 0.571 against NInfer's 0.414 was prompt luck that P1 loses);
8K prefill still improves (1.160 -> 1.106). Round time is unchanged by these prefill flags.

## Comparison with NInfer: prefill kernel attribution after the lanes

Same method as `../evidence/rematch-20261023/prefill-attribution.md` (speculation off, per-launch CUDA events on
ours, nsys on NInfer 64d10fbf). Before = today's fastest stack; after = all three flags on (P2 as dispatched, i.e.
with the local-memory defect). Script `../evidence/prefill-lanes-20261023/attribute_after.py`.

| KV | Prompt | Family | Before ms | After ms | NInfer ms | Gap before | Gap after |
|---|---|---|---|---|---|---|---|
| FP8 | 8K | attention | 117.7 | 116.1 | 72.1 | +45.7 | +44.1 |
| FP8 | 8K | FP8 GEMM | 253.0 | 239.6 | 234.9 | +18.1 | +4.8 |
| FP8 | 8K | GDN | 74.0 | 65.0 | 58.8 | +15.2 | +6.2 |
| FP8 | 8K | total | 661.0 | 635.0 | 585.8 | +75.2 | +49.2 |
| FP8 | 32K | attention | 1198.5 | 1062.9 | 819.8 | +378.8 | +243.1 |
| FP8 | 32K | FP8 GEMM | 997.5 | 951.2 | 918.6 | +78.9 | +32.6 |
| FP8 | 32K | GDN | 296.6 | 261.1 | 235.5 | +61.0 | +25.5 |
| FP8 | 32K | total | 3346.7 | 3122.8 | 2839.0 | +507.8 | +283.8 |
| BF16 | 8K | total | 636.1 | 629.1 | 588.4 | +47.7 | +40.8 |
| BF16 | 32K | attention | 1259.9 | 1317.6 | 1128.4 | +131.5 | +189.2 |
| BF16 | 32K | FP8 GEMM | 986.2 | 940.3 | 907.2 | +79.1 | +33.2 |
| BF16 | 32K | GDN | 296.2 | 259.6 | 234.1 | +62.1 | +25.5 |
| BF16 | 32K | total | 3385.9 | 3353.8 | 3127.3 | +258.6 | +226.5 |

The FP8 32K gap to NInfer drops from +508 ms to +284 ms (44% closed). Kernel by kernel at FP8 32K:
- P1: prompt attention 1055.4 -> 864.2 ms, merge 72.5 -> 58.3 ms (-205 ms). NInfer's kernel is 763.4 ms and its
  merge 54.2 ms, so about 105 ms of attention gap remains; it is now the largest single item.
- P3: FP8 SwiGLU 189.3 -> 133.1 ms, NInfer 137.0 ms. Closed.
- P2 as dispatched: `gdn_qk_norm` 52.1 -> 12.5 ms (a win), but `attention_gate` 27.3 -> 95.8 ms and `fp8_quantize`
  52.0 -> 67.2 ms (losses). Those two are exactly the kernels P2b found with local-memory arrays; that loss also
  explains why BF16 32K attention rose (+58 ms), since P1 does not apply to BF16.

## Verdicts and follow-ups

- P1 `KV_FP8_PROMPT_MMA_V2`: qualified (CHANGED, FP8 NLL +0.011%). Prefill -2.6% at 8K, -5.7% at 32K. Default-on
  candidate for long-context FP8. Remaining: its main kernel is 864 vs NInfer's 763 ms at 32K.
- P3 `FP8_SWIGLU_TMA=bulk`: qualified (bit-identical in op check and identity). Prefill -1.7 to -2.3% in every cell;
  closes the FP8 SwiGLU gap (133 vs 137 ms). Default-on candidate.
- P2 `PREFILL_SMALL_KERNELS`: negative as dispatched (+1.0 to +1.2%); neutral after P2b (local-memory fix). Next:
  keep `fp8_quantize_bf16_rows`, `gdn_qk_norm_rows`, `attention_qk_prepare_rows`, `gdn_gated_rms_norm_ninfer_rows`,
  route the gate to the original kernel (expected about -54 ms at FP8 32K).
- Still open against NInfer at FP8 32K (+284 ms in the profile): prompt attention about +100 ms, attention merge and
  small attention kernels, FP8 activation quantize, GDN gated norm; and MTP round time (+19% at 32K, +13% at 8K).
