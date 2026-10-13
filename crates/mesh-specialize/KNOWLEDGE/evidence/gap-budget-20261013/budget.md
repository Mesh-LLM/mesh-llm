# Gap budget vs NInfer d44ab584

Qwen3.8-27B NVFP4, RTX 5090 (Carrack GPU0). Mode: `trial`.
Diff = ours - NInfer; rows sorted by diff within each section.

Trial `/private/tmp/claude-501/-Users-ndizazzo--codex-worktrees-issue-1393-feasibility/643067f6-0e1f-4173-952e-28b8b41c67f5/scratchpad/w64-budget`, NInfer op-bench pass `warm`, serve evidence `/Users/ndizazzo/dev/worktrees/ninfer-direct-runtime/crates/mesh-specialize/KNOWLEDGE/evidence/combined-sweep-20261010/sweep-ninfer-20261010`.

## Plain decode token (pg19-512, BF16 KV) (ms/token)

| Row | Ours ms | NInfer ms | Diff ms | Cause | Source |
| --- | ---: | ---: | ---: | --- | --- |
| **Whole token (timed, graph on)** | 13.597 | 13.022 | 0.575 | unexplained | ours/timed-pg19-512.json decode_tokens_per_second; KNOWLEDGE/evidence/combined-sweep-20261010/sweep-ninfer-20261010/mtp0-bf16/trial-pg19-512-r1.json predicted_per_token_ms |
| FP8 linear+add | 1.998 | 1.599 | 0.399 | unexplained | ours/prof-decode-pg19-512.json |
| FP8 GDN input proj (+conv) | 2.677 | 2.556 | 0.121 | unexplained | ours/prof-decode-pg19-512.json |
| GDN gating | 0.194 | 0.197 | -0.003 | unexplained | ours/prof-decode-pg19-512.json |
| RMSNorm | 0.326 | 0.336 | -0.010 | unexplained | ours/prof-decode-pg19-512.json |
| NVFP4 SwiGLU | 3.640 | 3.654 | -0.014 | unexplained | ours/prof-decode-pg19-512.json |
| LM head | 0.753 | 0.770 | -0.017 | unexplained | ours/prof-decode-pg19-512.json |
| FP8 attention input proj | 0.658 | 0.754 | -0.096 | unexplained | ours/prof-decode-pg19-512.json |
| NVFP4 linear+add (MLP down) | 1.942 | 2.046 | -0.105 | unexplained | ours/prof-decode-pg19-512.json |
| Unclassified kernels | 1.085 | n/a | n/a | unexplained | ours/prof-decode-pg19-512.json |
| Attention core | 0.747 | n/a | n/a | unexplained | ours/prof-decode-pg19-512.json |
| GDN conv/norm/other | 0.374 | n/a | n/a | unexplained | ours/prof-decode-pg19-512.json |
| GDN recurrence/chunk | 0.357 | n/a | n/a | unexplained | ours/prof-decode-pg19-512.json |
| Misc (residual, gather, greedy, BF16) | 0.232 | n/a | n/a | unexplained | ours/prof-decode-pg19-512.json |
| Activation quantize | 0.222 | n/a | n/a | unexplained | ours/prof-decode-pg19-512.json |
| Remainder (total diff - class diffs with both sides) | n/a | n/a | 0.299 | unexplained | computed |

## Verify forward, 5 rows (pg19-512, eager) (ms/forward)

| Row | Ours ms | NInfer ms | Diff ms | Cause | Source |
| --- | ---: | ---: | ---: | --- | --- |
| FP8 small-T projections (all; ours may include FP8 MLP) | 6.316 | 5.210 | 1.105 | unexplained | ours/prof-verify-pg19-512.json rows5 |
| NVFP4 linear+add (MLP down) | 2.305 | 2.179 | 0.126 | unexplained | ours/prof-verify-pg19-512.json rows5 |
| NVFP4 SwiGLU | 3.770 | 3.670 | 0.100 | unexplained | ours/prof-verify-pg19-512.json rows5 |
| GDN gating | 0.391 | 0.295 | 0.096 | unexplained | ours/prof-verify-pg19-512.json rows5 |
| LM head | 0.760 | 0.770 | -0.010 | unexplained | ours/prof-verify-pg19-512.json rows5 |
| RMSNorm | 0.508 | 0.532 | -0.024 | unexplained | ours/prof-verify-pg19-512.json rows5 |
| Attention core | 0.601 | n/a | n/a | unexplained | ours/prof-verify-pg19-512.json rows5 |
| GDN conv/norm/other | 0.558 | n/a | n/a | unexplained | ours/prof-verify-pg19-512.json rows5 |
| GDN recurrence/chunk | 0.481 | n/a | n/a | unexplained | ours/prof-verify-pg19-512.json rows5 |
| Misc (residual, gather, greedy, BF16) | 0.327 | n/a | n/a | unexplained | ours/prof-verify-pg19-512.json rows5 |

## MTP4 round split (pg19-512; NInfer FP8 KV, ours BF16 KV) (ms/round)

| Row | Ours ms | NInfer ms | Diff ms | Cause | Source |
| --- | ---: | ---: | ---: | --- | --- |
| **Round total** | 18.730 | 16.044 | 2.687 | unexplained | ours/mtp4-pg19-512.json repetitions[].speculation.phase_seconds decode_total_seconds/rounds; KNOWLEDGE/evidence/combined-sweep-20261010/sweep-ninfer-20261010/mtp4-fp8-requests.jsonl timings_seconds.decode/rounds |
| Host / unattributed | 0.000 | 0.067 | -0.066 | unexplained | ours/mtp4-pg19-512.json repetitions[].speculation.phase_seconds decode_total - phases; NInfer engine_timing.host_exposed_seconds.total/rounds |
| Verify | 14.688 | n/a | n/a | unexplained | ours/mtp4-pg19-512.json repetitions[].speculation.phase_seconds |
| Draft | 2.048 | n/a | n/a | unexplained | ours/mtp4-pg19-512.json repetitions[].speculation.phase_seconds |
| Teacher | 1.879 | n/a | n/a | unexplained | ours/mtp4-pg19-512.json repetitions[].speculation.phase_seconds |
| Fold | 0.115 | n/a | n/a | unexplained | ours/mtp4-pg19-512.json repetitions[].speculation.phase_seconds |
| Remainder (total diff - class diffs with both sides) | n/a | n/a | 2.753 | unexplained | computed |

- our acceptance 0.602

## Prefill pg19-512 (512-row chunks x1) (ms/prompt)

| Row | Ours ms | NInfer ms | Diff ms | Cause | Source |
| --- | ---: | ---: | ---: | --- | --- |
| **Whole prefill (timed)** | 44.751 | 48.295 | -3.543 | unexplained | ours/timed-pg19-512.json prefill_input_tokens_per_second; KNOWLEDGE/evidence/combined-sweep-20261010/sweep-ninfer-20261010/mtp0-bf16/trial-pg19-512-r1.json prompt_ms |
| FP8 A8 prefill projections (all; ours may include FP8 MLP) | 17.172 | 12.169 | 5.003 | unexplained | ours/prof-prefill-pg19-512.json |
| RMSNorm | 1.275 | 0.799 | 0.476 | unexplained | ours/prof-prefill-pg19-512.json |
| LM head | 0.768 | 0.770 | -0.002 | unexplained | ours/prof-prefill-pg19-512.json |
| GDN gating | 0.674 | 0.786 | -0.113 | unexplained | ours/prof-prefill-pg19-512.json |
| NVFP4 SwiGLU | 9.096 | 9.290 | -0.193 | unexplained | ours/prof-prefill-pg19-512.json |
| NVFP4 linear+add (MLP down) | 5.147 | 5.946 | -0.799 | unexplained | ours/prof-prefill-pg19-512.json |
| FP8 MLP gate/up (no NInfer bench) | 3.669 | n/a | n/a | unexplained | ours/prof-prefill-pg19-512.json |
| GDN recurrence/chunk | 2.941 | n/a | n/a | unexplained | ours/prof-prefill-pg19-512.json |
| Activation quantize | 2.118 | n/a | n/a | unexplained | ours/prof-prefill-pg19-512.json |
| GDN conv/norm/other | 1.879 | n/a | n/a | unexplained | ours/prof-prefill-pg19-512.json |
| Attention core | 1.583 | n/a | n/a | unexplained | ours/prof-prefill-pg19-512.json |
| Misc (residual, gather, greedy, BF16) | 0.102 | n/a | n/a | unexplained | ours/prof-prefill-pg19-512.json |
| Remainder (total diff - class diffs with both sides) | n/a | n/a | -7.916 | unexplained | computed |

## Prefill wiki-2k (2048-row chunks x1) (ms/prompt)

| Row | Ours ms | NInfer ms | Diff ms | Cause | Source |
| --- | ---: | ---: | ---: | --- | --- |
| **Whole prefill (timed)** | 163.748 | 134.907 | 28.841 | unexplained | ours/chunk-wiki-2k.json prefill_sum_seconds; KNOWLEDGE/evidence/combined-sweep-20261010/sweep-ninfer-20261010/mtp0-bf16/trial-wiki-2k-r1.json prompt_ms |
| FP8 A8 prefill projections (all; ours may include FP8 MLP) | 64.564 | 42.561 | 22.004 | unexplained | ours/prof-prefill-wiki-2k.json |
| RMSNorm | 3.150 | 2.126 | 1.024 | unexplained | ours/prof-prefill-wiki-2k.json |
| LM head | 0.775 | 0.770 | 0.005 | unexplained | ours/prof-prefill-wiki-2k.json |
| GDN gating | 1.453 | 2.064 | -0.612 | unexplained | ours/prof-prefill-wiki-2k.json |
| NVFP4 linear+add (MLP down) | 16.112 | 17.071 | -0.958 | unexplained | ours/prof-prefill-wiki-2k.json |
| NVFP4 SwiGLU | 29.390 | 30.622 | -1.231 | unexplained | ours/prof-prefill-wiki-2k.json |
| FP8 MLP gate/up (no NInfer bench) | 14.306 | n/a | n/a | unexplained | ours/prof-prefill-wiki-2k.json |
| Attention core | 11.649 | n/a | n/a | unexplained | ours/prof-prefill-wiki-2k.json |
| GDN recurrence/chunk | 10.059 | n/a | n/a | unexplained | ours/prof-prefill-wiki-2k.json |
| GDN conv/norm/other | 6.906 | n/a | n/a | unexplained | ours/prof-prefill-wiki-2k.json |
| Activation quantize | 5.919 | n/a | n/a | unexplained | ours/prof-prefill-wiki-2k.json |
| Misc (residual, gather, greedy, BF16) | 0.332 | n/a | n/a | unexplained | ours/prof-prefill-wiki-2k.json |
| Remainder (total diff - class diffs with both sides) | n/a | n/a | 8.609 | unexplained | computed |

## Prefill pg19-8k (2048-row chunks x4) (ms/prompt)

| Row | Ours ms | NInfer ms | Diff ms | Cause | Source |
| --- | ---: | ---: | ---: | --- | --- |
| **Whole prefill (timed)** | 736.849 | 568.654 | 168.195 | unexplained | ours/chunk-pg19-8k.json prefill_sum_seconds; KNOWLEDGE/evidence/combined-sweep-20261010/sweep-ninfer-20261010/mtp0-bf16/trial-pg19-8k-r1.json prompt_ms |
| FP8 A8 prefill projections (all; ours may include FP8 MLP) | 261.505 | 170.242 | 91.263 | unexplained | ours/prof-prefill-pg19-8k.json |
| RMSNorm | 12.636 | 8.454 | 4.182 | unexplained | ours/prof-prefill-pg19-8k.json |
| NVFP4 linear+add (MLP down) | 66.401 | 68.282 | -1.881 | unexplained | ours/prof-prefill-pg19-8k.json |
| NVFP4 SwiGLU | 120.258 | 122.487 | -2.229 | unexplained | ours/prof-prefill-pg19-8k.json |
| LM head | 0.775 | 3.079 | -2.304 | unexplained | ours/prof-prefill-pg19-8k.json |
| GDN gating | 5.778 | 8.258 | -2.479 | unexplained | ours/prof-prefill-pg19-8k.json |
| Attention core | 118.659 | n/a | n/a | unexplained | ours/prof-prefill-pg19-8k.json |
| FP8 MLP gate/up (no NInfer bench) | 57.272 | n/a | n/a | unexplained | ours/prof-prefill-pg19-8k.json |
| GDN recurrence/chunk | 40.224 | n/a | n/a | unexplained | ours/prof-prefill-pg19-8k.json |
| GDN conv/norm/other | 27.849 | n/a | n/a | unexplained | ours/prof-prefill-pg19-8k.json |
| Activation quantize | 24.051 | n/a | n/a | unexplained | ours/prof-prefill-pg19-8k.json |
| Misc (residual, gather, greedy, BF16) | 1.275 | n/a | n/a | unexplained | ours/prof-prefill-pg19-8k.json |
| Remainder (total diff - class diffs with both sides) | n/a | n/a | 81.644 | unexplained | computed |

