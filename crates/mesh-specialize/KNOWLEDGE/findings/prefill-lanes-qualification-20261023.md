# Prefill lanes P1-P3: qualification against NInfer 64d10fbf (2026-10-23)

Status: IN PROGRESS (batch running on Carrack).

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

32K: pending.

## Comparison with NInfer

Pending.
