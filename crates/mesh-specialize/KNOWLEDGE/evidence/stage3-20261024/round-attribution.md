# MTP4 round attribution vs NInfer dev 2c94555b (FP8 KV, fastest stack, 256 tokens)

Ours: qwen-model-bench under nsys --cuda-graph-trace=node, graphs on, env = matched-run fastest stack (+P1 +P3 +F1b +F2).
NInfer: ninfer-serve --kv-dtype fp8 --spec mtp --draft-tokens 4 --proposal-head optimized under nsys --cuda-graph-trace=node.

Windows (rounds only, same basis both sides):
- NInfer dev emits no decode.mtp_round ranges in serve mode. Window = end of the timed request's last
  prefill.{gdn,attention,post_mixer} range to the end of its generate range (prefill.mtp_chunk also fires at request end).
  Rounds = request_done.speculative.rounds. NInfer builds the draft K/V inside the target prefill, so its window has no draft prefill.
- Ours: window starts after the native MTP draft prefill (bench draft_prefill_seconds; a single native_mtp_q8_sliced_k_fc_c8
  pass over the prompt, 5.9 ms at 8K and about 116 ms at 32K), at the first fp8_embedding_gather of round 1. An earlier
  version of this table started at the end of the target prefill and charged that pass to the draft family (+1.7 ms/round at 32K);
  that was wrong and is corrected here. The draft prefill is reported in the matched runner as draft_prefill_ms, not in rounds.
- Busy = union of kernel intervals in the window; gap = window - busy (host and launch gaps). Script: attribute_round.py.

## 8K (pg19-8k): ours window 1661.6 ms / 89 rounds = 18.669; NInfer 1624.7 / 96 = 16.924
| Role | Ours ms/round | NInfer ms/round | Delta | Share of busy gap |
|---|---|---|---|---|
| draft (MTP head + layer) | 1.983 | 2.015 | -0.032 | -2% |
| verify attention | 1.219 | 0.468 | +0.751 | +43% |
| LM head | 0.759 | 0.000 | +0.759 | +44% |
| NVFP4 MLP down | 2.579 | 2.126 | +0.454 | +26% |
| NVFP4 MLP gate/up | 3.671 | 3.640 | +0.031 | +2% |
| FP8 verify swiglu | 0.905 | 0.913 | -0.008 | -0% |
| FP8 projections | 5.076 | 5.945 | -0.869 | -50% |
| GDN | 0.873 | 0.616 | +0.257 | +15% |
| norms/elementwise | 0.579 | 0.464 | +0.115 | +7% |
| sampling | 0.000 | 0.017 | -0.017 | -1% |
| other | 0.000 | 0.010 | -0.010 | -1% |
| **kernel busy (union)** | 17.960 | 16.223 | +1.737 | |
| launch/host gap | 0.710 | 0.702 | +0.008 | |

## 32K (wiki-32k): ours window 1326.2 ms / 65 rounds = 20.402; NInfer 1121.6 / 65 = 17.256
| Role | Ours ms/round | NInfer ms/round | Delta | Share of busy gap |
|---|---|---|---|---|
| draft (MTP head + layer) | 2.101 | 2.023 | +0.078 | +3% |
| verify attention | 2.858 | 1.105 | +1.753 | +60% |
| LM head | 0.759 | 0.000 | +0.759 | +26% |
| NVFP4 MLP down | 2.580 | 2.067 | +0.513 | +18% |
| NVFP4 MLP gate/up | 3.671 | 3.644 | +0.027 | +1% |
| FP8 verify swiglu | 0.905 | 0.915 | -0.010 | -0% |
| FP8 projections | 5.115 | 5.887 | -0.771 | -26% |
| GDN | 0.747 | 0.620 | +0.126 | +4% |
| norms/elementwise | 0.529 | 0.466 | +0.063 | +2% |
| sampling | 0.000 | 0.022 | -0.022 | -1% |
| other | 0.000 | 0.013 | -0.013 | -0% |
| **kernel busy (union)** | 19.687 | 16.763 | +2.924 | |
| launch/host gap | 0.715 | 0.492 | +0.223 | |


Kernel detail (ours / NInfer):
- Verify attention: fp8_kv_grouped_mma_kernel_position 0.72 (8K) / 1.77 (32K), plus attention_split_decode_bf16, attention_split_reduce_bf16,
  attention_split_fine_bf16_v2 (0.44 / 1.09), against NInfer fp8_kv_grouped_mma_kernel 0.39 / 1.02 + causal_natural_merge 0.08 / 0.09.
  Ours runs 16 grouped launches + 3-4 BF16 split-decode/reduce launches per round; NInfer runs 20 grouped launches and a light merge.
  F1b verify kernel: 255 registers, about 250 B spill (stage 2).
- LM head: our fp8_a16_head_mma_rows 0.759 ms is a separate launch; NInfer's head is one of its 137 fp8_a16_sliced_k_mma launches,
  so it sits inside "FP8 projections". Folded together, our projections + head (5.84 / 5.87) are equal to or below NInfer's (5.95 / 5.89).
- NVFP4 MLP down: nvfp4_verify_down_add 2.58 / NInfer nvfp4_a16_simt 2.07 + gemv 0.06 (+0.45 / +0.51).
- GDN verify: gdn_recurrent_ninfer_record + fold + conv 0.87 / 0.75 vs recurrent_record + fold + projected_conv 0.62.

## Reading
- 8K: busy +1.74 ms/round, launch gaps equal. Verify attention +0.75, NVFP4 down +0.45, GDN +0.26, norms +0.12;
  projections + head together -0.11; draft equal.
- 32K: busy +2.92 ms/round plus +0.22 launch gap. Verify attention +1.75 (60%, grows with context: the grouped kernel itself is
  +0.75 and our BF16 split decode/reduce adds +1.0), NVFP4 down +0.51, GDN +0.13; draft +0.08; projections + head about 0.
- R6 lanes, by size: R6a verify attention at long context (F1b spill + BF16 split path vs NInfer's grouped + natural merge);
  R6b NVFP4 verify down projection vs nvfp4_a16_simt; R6c GDN verify record/fold (8K 0.26). Launch gap at 32K (+0.22) is a
  candidate for a follow-up once R6a lands (fewer launches per round).

## Verify attention split: target layers vs MTP draft layer (ms/round)

Assigned by neighbouring kernels (native_mtp_* on our side, q8_a16/q4_a16 on NInfer's).

| Path | 8K ours | 32K ours | 32K NInfer | 32K delta |
|---|---|---|---|---|
| Target verify (16 FP8 layers) | fp8_kv_grouped_mma_kernel_position 0.722 + split_reduce_bf16 0.189 + kv append 0.020 = 0.931 | 1.766 + 0.300 + 0.020 = 2.086 | fp8_kv_grouped_mma_kernel 0.847 + causal_natural_merge (share) | about +1.15 |
| MTP draft layer attention | BF16 split_decode 0.176 + fine 0.041 + reduce 0.075 = 0.296 | 0.564 + 0.151 + 0.076 = 0.796 | fp8_kv_grouped_mma_kernel 0.184 (draft K/V in FP8, grouped kernel) | about +0.61 |

- Target: our grouped FP8 verify kernel is 2.1x NInfer's at 32K (1.77 vs 0.85 ms/round) and adds a BF16 split-reduce
  (0.30) where NInfer merges in a light natural merge. F1b kernel: 255 registers, ~250 B spill.
- Draft: our MTP draft layer attends with the BF16 split-decode path (draft K/V stored BF16) while NInfer runs its draft
  attention through the same FP8 grouped kernel. That costs +0.6 ms/round at 32K and grows with context.
