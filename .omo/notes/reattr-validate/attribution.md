# Verify-round attribution: ours vs NInfer

Positive delta means ours is slower. One profiled run per engine and KV mode. Gap rows partition `span minus kernel UNION`; copy/memset-covered portions are reported beside them, not subtracted. Fused kernels are indivisible.

## BF16 KV

- ours: 98 rounds, window [74998054677, 76773584655] (after seed-proposal greedy_bf16_finish following last prompt K/V projection; through last greedy_bf16_finish), 80257 kernels, accepted=157, drafted=388, executed Q4=388, unmapped=0.
- ninfer: 90 rounds, window [8217388036, 9728574903] (last generate; after final initial sampling_group_finalize; through generate end), 72410 kernels, accepted=165, drafted=354, executed Q4=360, unmapped=0.

### Top gaps (operator groups and gap kinds)

| Rank | Group | Ours ms/round | NInfer ms/round | Delta |
| --- | --- | --- | --- | --- |
| 1 | Verify attention (QK/RoPE/KV write, partial, merge, gate) | 1.407348 | 0.659456 | +0.747892 |
| 2 | MTP draft norms / residual / SwiGLU / embedding | 0.311894 | 0.064924 | +0.246970 |
| 3 | MTP draft attention | 0.312760 | 0.152356 | +0.160404 |
| 4 | Projections: MLP NVFP4 gate/up + down | 5.802055 | 5.701809 | +0.100246 |
| 5 | Target norms / residual | 0.205980 | 0.123845 | +0.082135 |
| 6 | Gap: eager launch gap | 0.040184 | 0.000000 | +0.040184 |
| 7 | Gap: graph launch boundary gap | 0.172284 | 0.134333 | +0.037951 |
| 8 | MTP draft Q8 projections | 1.204847 | 1.170743 | +0.034104 |
| 9 | Gap: intra-graph node gap | 0.130925 | 0.111621 | +0.019304 |
| 10 | Sampling / greedy / verify control | 0.045752 | 0.027828 | +0.017924 |
| 11 | GDN recurrence / prepare / control / fold | 0.900306 | 0.887245 | +0.013060 |
| 12 | MTP draft Q4 proposal head | 0.859460 | 0.853942 | +0.005518 |
| 13 | Target LM head | 0.756447 | 0.752130 | +0.004317 |
| 14 | UNMAPPED | 0.000000 | 0.000000 | +0.000000 |
| 15 | Gap: window edge | 0.000212 | 0.003423 | -0.003211 |
| 16 | Projections: attention QKV + output | 1.099965 | 1.104179 | -0.004214 |
| 17 | Projections: MLP FP8 gate/up + down | 1.355313 | 1.360063 | -0.004750 |
| 18 | Projections: GDN QKV/Z + output | 3.564433 | 3.598842 | -0.034410 |
| 19 | Activation quantize | 0.000000 | 0.098177 | -0.098177 |

### Accounting

| ms/round | Ours | NInfer | Delta |
| --- | --- | --- | --- |
| Kernel SUM | 17.826558 | 16.555540 | +1.271018 |
| Kernel UNION | 17.774048 | 16.541587 | +1.232461 |
| Matched GPU-window span | 18.117653 | 16.790965 | +1.326688 |
| Span minus kernel UNION | 0.343605 | 0.249378 | +0.094227 |
| Kernel + copy + memset UNION | 17.782334 | 16.561907 | +1.220427 |
| Span minus all GPU activity UNION | 0.335319 | 0.229058 | +0.106260 |
| Report decode wall | 18.117612 | 16.768562 | +1.349050 |
| Report wall minus kernel UNION | 0.343564 | 0.226975 | +0.116589 |

### Gap ledger

| Kind | Ours count | Ours ms/round (copy-covered) | Ours mean us | NInfer count | NInfer ms/round (copy-covered) | NInfer mean us |
| --- | --- | --- | --- | --- | --- | --- |
| intra-graph node gap | 69602 | 0.130925 (0.000000) | 0.184 | 59876 | 0.111621 (0.009023) | 0.168 |
| graph launch boundary gap | 196 | 0.172284 (0.006186) | 86.142 | 519 | 0.134333 (0.011224) | 23.295 |
| eager launch gap | 10039 | 0.040184 (0.002075) | 0.392 | 0 | 0.000000 (0.000000) | 0.000 |
| window edge | 1 | 0.000212 (0.000025) | 20.768 | 2 | 0.003423 (0.000073) | 154.043 |

ours largest non-intra-graph gap transitions (after -> before role):

- Verify input / proposal control -> Target embedding / entry norm: 97 gaps, 0.126974 ms/round
- MTP sampling / remap -> Target embedding / entry norm: 1 gaps, 0.026942 ms/round
- Target sampling / accept -> GDN accepted-state fold: 81 gaps, 0.014729 ms/round
- MTP sampling / remap -> MTP embedding / concat / split: 96 gaps, 0.013076 ms/round
- Target sampling / accept -> MTP norms / residual / SwiGLU: 17 gaps, 0.003639 ms/round
- MTP embedding / concat / split -> MTP attention preparation/gate: 776 gaps, 0.002023 ms/round
- MTP norms / residual / SwiGLU -> MTP norms / residual / SwiGLU: 696 gaps, 0.001777 ms/round
- MTP norms / residual / SwiGLU -> MTP embedding / concat / split: 347 gaps, 0.001759 ms/round
- MTP norms / residual / SwiGLU -> MTP proposal head: 388 gaps, 0.001734 ms/round
- MTP sampling / remap -> MTP sampling / remap: 388 gaps, 0.001025 ms/round
- MTP proposal head -> MTP sampling / remap: 388 gaps, 0.001009 ms/round
- MTP attention preparation/gate -> MTP attention partial: 388 gaps, 0.001000 ms/round

ours copies (count / ms/round SUM): DtoD 728 / 0.005946, DtoH 293 / 0.001676, HtoD 392 / 0.001378; memsets 0 / 0.000000.

ninfer largest non-intra-graph gap transitions (after -> before role):

- MTP attention preparation/gate -> MTP embedding / concat / split: 69 gaps, 0.055160 ms/round
- Target sampling / accept -> GDN accepted-state fold: 90 gaps, 0.041059 ms/round
- GDN accepted-state fold -> MTP embedding / concat / split: 90 gaps, 0.026287 ms/round
- Verify input / proposal control -> Target embedding / entry norm: 90 gaps, 0.006642 ms/round
- MTP sampling / remap -> Verify input / proposal control: 90 gaps, 0.002652 ms/round
- Target sampling / accept -> Target sampling / accept: 90 gaps, 0.002533 ms/round

ninfer copies (count / ms/round SUM): DtoD 1320 / 0.011791, DtoH 91 / 0.000600, HtoD 1435 / 0.006152; memsets 541 / 0.001776.

### Roles

| Role | Ours calls / round | Ours ms/round | NInfer calls / round | NInfer ms/round | Delta |
| --- | --- | --- | --- | --- | --- |
| Attention partial / fused append | 1568 / 16.000 | 1.028208 | 1440 / 16.000 | 0.477799 | +0.550410 |
| MTP norms / residual / SwiGLU | 2814 / 28.714 | 0.263018 | 3090 / 34.333 | 0.049336 | +0.213683 |
| Attention merge | 1568 / 16.000 | 0.299265 | 1440 / 16.000 | 0.089608 | +0.209657 |
| MTP attention partial | 388 / 3.959 | 0.216640 | 360 / 4.000 | 0.103878 | +0.112762 |
| MLP norm | 6272 / 64.000 | 0.168628 | 5760 / 64.000 | 0.096818 | +0.071810 |
| MLP NVFP4 gate/up/SwiGLU | 5488 / 56.000 | 3.669504 | 5040 / 56.000 | 3.603882 | +0.065622 |
| MTP attention merge | 388 / 3.959 | 0.074876 | 360 / 4.000 | 0.021628 | +0.053248 |
| GDN QK prepare | 4704 / 48.000 | 0.052129 | 0 / 0.000 | 0.000000 | +0.052129 |
| GDN recurrence | 4704 / 48.000 | 0.394560 | 4320 / 48.000 | 0.344140 | +0.050421 |
| GDN QKV/Z projections | 4800 / 48.980 | 2.582568 | 4320 / 48.000 | 2.533995 | +0.048573 |
| MLP NVFP4 down/residual | 5488 / 56.000 | 2.132551 | 5040 / 56.000 | 2.097927 | +0.034624 |
| MTP embedding / concat / split | 1940 / 19.796 | 0.048875 | 1220 / 13.556 | 0.015588 | +0.033287 |
| Attention QKV projections | 3168 / 32.327 | 0.773401 | 1440 / 16.000 | 0.747526 | +0.025874 |
| MTP projections down | 388 / 3.959 | 0.252375 | 360 / 4.000 | 0.236522 | +0.015854 |
| MTP projections QKV / teacher KV | 388 / 3.959 | 0.221811 | 500 / 5.556 | 0.207114 | +0.014697 |
| Target sampling / accept | 972 / 9.918 | 0.022535 | 270 / 3.000 | 0.011768 | +0.010767 |
| Target embedding / entry norm | 196 / 2.000 | 0.011193 | 90 / 1.000 | 0.001486 | +0.009707 |
| MTP projections gate/up | 388 / 3.959 | 0.474610 | 360 / 4.000 | 0.465847 | +0.008764 |
| GDN accepted-state fold | 81 / 0.827 | 0.172557 | 90 / 1.000 | 0.166410 | +0.006147 |
| MTP proposal head | 388 / 3.959 | 0.859460 | 360 / 4.000 | 0.853942 | +0.005518 |
| MTP sampling / remap | 776 / 7.918 | 0.019597 | 720 / 8.000 | 0.014674 | +0.004923 |
| Target LM head | 98 / 1.000 | 0.756447 | 90 / 1.000 | 0.752130 | +0.004317 |
| MTP projections output | 388 / 3.959 | 0.094589 | 360 / 4.000 | 0.090611 | +0.003978 |
| Verify input / proposal control | 290 / 2.959 | 0.003620 | 90 / 1.000 | 0.001386 | +0.002234 |
| Attention input norm | 1568 / 16.000 | 0.024684 | 1440 / 16.000 | 0.024046 | +0.000639 |
| GDN quantize | 0 / 0.000 | 0.000000 | 0 / 0.000 | 0.000000 | +0.000000 |
| Attention quantize | 0 / 0.000 | 0.000000 | 0 / 0.000 | 0.000000 | +0.000000 |
| UNMAPPED | 0 / 0.000 | 0.000000 | 0 / 0.000 | 0.000000 | +0.000000 |
| Target final norm | 98 / 1.000 | 0.001475 | 90 / 1.000 | 0.001496 | -0.000021 |
| Attention QK norm / RoPE / KV write | 4704 / 48.000 | 0.067914 | 4320 / 48.000 | 0.068986 | -0.001071 |
| MLP FP8 down/residual | 1568 / 16.000 | 0.450548 | 720 / 8.000 | 0.452534 | -0.001986 |
| MLP FP8 gate/up/SwiGLU | 784 / 8.000 | 0.904764 | 720 / 8.000 | 0.907529 | -0.002764 |
| MTP attention preparation/gate | 1552 / 15.837 | 0.021244 | 1650 / 18.333 | 0.026850 | -0.005607 |
| MTP projections FC | 388 / 3.959 | 0.161462 | 430 / 4.778 | 0.170650 | -0.009188 |
| Attention output gate | 1568 / 16.000 | 0.011960 | 1440 / 16.000 | 0.023063 | -0.011103 |
| GDN norm + A/B projection + control | 4704 / 48.000 | 0.171220 | 4320 / 48.000 | 0.183298 | -0.012078 |
| GDN output gating/norm | 4704 / 48.000 | 0.045768 | 4320 / 48.000 | 0.061445 | -0.015676 |
| Attention output projection/residual | 1568 / 16.000 | 0.326564 | 1440 / 16.000 | 0.356652 | -0.030089 |
| GDN convolution | 4704 / 48.000 | 0.064071 | 4320 / 48.000 | 0.131953 | -0.067882 |
| GDN output projection/residual | 4704 / 48.000 | 0.981865 | 4320 / 48.000 | 1.064847 | -0.082983 |
| MLP quantize | 0 / 0.000 | 0.000000 | 5760 / 64.000 | 0.098177 | -0.098177 |

#### ours kernel inventory

- Attention QK norm / RoPE / KV write; grid [8, 1, 1]; calls 16; 0.000114 ms/round; `attention_kv_append_position`
- Attention QK norm / RoPE / KV write; grid [16, 1, 1]; calls 16; 0.000117 ms/round; `attention_kv_append_position`
- Attention QK norm / RoPE / KV write; grid [20, 1, 1]; calls 1536; 0.011288 ms/round; `attention_kv_append_position`
- Attention QK norm / RoPE / KV write; grid [8, 1, 1]; calls 16; 0.000255 ms/round; `attention_qk_prepare_position`
- Attention QK norm / RoPE / KV write; grid [16, 1, 1]; calls 16; 0.000258 ms/round; `attention_qk_prepare_position`
- Attention QK norm / RoPE / KV write; grid [20, 1, 1]; calls 1536; 0.024833 ms/round; `attention_qk_prepare_position`
- Attention QK norm / RoPE / KV write; grid [48, 1, 1]; calls 16; 0.000312 ms/round; `attention_qk_prepare_position`
- Attention QK norm / RoPE / KV write; grid [96, 1, 1]; calls 16; 0.000314 ms/round; `attention_qk_prepare_position`
- Attention QK norm / RoPE / KV write; grid [120, 1, 1]; calls 1536; 0.030423 ms/round; `attention_qk_prepare_position`
- Attention QKV projections; grid [64, 1, 1]; calls 32; 0.001963 ms/round; `fp8_a16_simt_r2v16p_t2`
- Attention QKV projections; grid [768, 1, 1]; calls 16; 0.006334 ms/round; `fp8_a16_simt_r2v16p_t2`
- Attention QKV projections; grid [64, 1, 1]; calls 32; 0.003049 ms/round; `fp8_a16_simt_r2v16s_t4`
- Attention QKV projections; grid [768, 1, 1]; calls 16; 0.007312 ms/round; `fp8_a16_simt_r2v16s_t4`
- Attention QKV projections; grid [768, 1, 1]; calls 1536; 0.616180 ms/round; `fp8_a16_small_t_w16s1`
- Attention QKV projections; grid [128, 1, 1]; calls 1536; 0.138562 ms/round; `fp8_a16_small_t_w16s1_pair`
- Attention input norm; grid [2, 1, 1]; calls 16; 0.000245 ms/round; `embedding_norm_bf16_v2`
- Attention input norm; grid [4, 1, 1]; calls 16; 0.000247 ms/round; `embedding_norm_bf16_v2`
- Attention input norm; grid [5, 1, 1]; calls 1536; 0.024192 ms/round; `embedding_norm_bf16_v2`
- Attention merge; grid [48, 1, 1]; calls 16; 0.003078 ms/round; `attention_split_reduce_bf16`
- Attention merge; grid [96, 1, 1]; calls 16; 0.003078 ms/round; `attention_split_reduce_bf16`
- Attention merge; grid [120, 1, 1]; calls 1536; 0.293109 ms/round; `attention_split_reduce_bf16`
- Attention output gate; grid [48, 1, 1]; calls 16; 0.000121 ms/round; `attention_gate_bf16`
- Attention output gate; grid [96, 1, 1]; calls 16; 0.000123 ms/round; `attention_gate_bf16`
- Attention output gate; grid [120, 1, 1]; calls 1536; 0.011717 ms/round; `attention_gate_bf16`
- Attention output projection/residual; grid [640, 1, 1]; calls 16; 0.003329 ms/round; `fp8_a16_simt_r1v16p_t2`
- Attention output projection/residual; grid [640, 1, 1]; calls 16; 0.003437 ms/round; `fp8_a16_simt_r1v16p_t4`
- Attention output projection/residual; grid [320, 1, 1]; calls 1536; 0.319798 ms/round; `fp8_a16_small_t_w8s2`
- Attention partial / fused append; grid [4, 85, 1]; calls 1568; 1.028208 ms/round; `attention_split_fine_bf16_v2_position`
- GDN QK prepare; grid [32, 1, 1]; calls 48; 0.000527 ms/round; `gdn_qk_norm`
- GDN QK prepare; grid [64, 1, 1]; calls 48; 0.000524 ms/round; `gdn_qk_norm`
- GDN QK prepare; grid [80, 1, 1]; calls 4608; 0.051077 ms/round; `gdn_qk_norm`
- GDN QKV/Z projections; grid [384, 1, 1]; calls 48; 0.010059 ms/round; `fp8_a16_simt_r2v16s_t2`
- GDN QKV/Z projections; grid [640, 1, 1]; calls 48; 0.016085 ms/round; `fp8_a16_simt_r2v16s_t2`
- GDN QKV/Z projections; grid [384, 1, 1]; calls 48; 0.010576 ms/round; `fp8_a16_simt_r2v16s_t4`
- GDN QKV/Z projections; grid [640, 1, 1]; calls 48; 0.016624 ms/round; `fp8_a16_simt_r2v16s_t4`
- GDN QKV/Z projections; grid [1024, 1, 1]; calls 4608; 2.529225 ms/round; `fp8_a16_small_t_w16s1_pair`
- GDN accepted-state fold; grid [48, 48, 1]; calls 81; 0.172557 ms/round; `gdn_fold_batched_fma`
- GDN convolution; grid [160, 1, 1]; calls 4704; 0.064071 ms/round; `gdn_verify_conv_v2`
- GDN norm + A/B projection + control; grid [48, 2, 1]; calls 48; 0.001240 ms/round; `gdn_norm_gating_ninfer`
- GDN norm + A/B projection + control; grid [48, 4, 1]; calls 48; 0.001645 ms/round; `gdn_norm_gating_ninfer`
- GDN norm + A/B projection + control; grid [48, 5, 1]; calls 4608; 0.168334 ms/round; `gdn_norm_gating_ninfer`
- GDN output gating/norm; grid [24, 1, 1]; calls 48; 0.000440 ms/round; `gdn_gated_rms_norm_ninfer`
- GDN output gating/norm; grid [48, 1, 1]; calls 48; 0.000460 ms/round; `gdn_gated_rms_norm_ninfer`
- GDN output gating/norm; grid [60, 1, 1]; calls 4608; 0.044869 ms/round; `gdn_gated_rms_norm_ninfer`
- GDN output projection/residual; grid [640, 1, 1]; calls 48; 0.009981 ms/round; `fp8_a16_simt_r1v16p_t2`
- GDN output projection/residual; grid [640, 1, 1]; calls 48; 0.010261 ms/round; `fp8_a16_simt_r1v16p_t4`
- GDN output projection/residual; grid [320, 1, 1]; calls 4608; 0.961623 ms/round; `fp8_a16_small_t_w8s2`
- GDN recurrence; grid [48, 1, 8]; calls 4704; 0.394560 ms/round; `gdn_recurrent_ninfer_record_v2`
- MLP FP8 down/residual; grid [640, 1, 1]; calls 8; 0.004545 ms/round; `fp8_a16_simt_r1v16p_t2`
- MLP FP8 down/residual; grid [640, 1, 1]; calls 8; 0.004665 ms/round; `fp8_a16_simt_r1v16p_t4`
- MLP FP8 down/residual; grid [320, 1, 1]; calls 768; 0.434554 ms/round; `fp8_a16_small_t_w8s2`
- MLP FP8 down/residual; grid [40, 1, 1]; calls 8; 0.000068 ms/round; `residual_add_bf16`
- MLP FP8 down/residual; grid [80, 1, 1]; calls 8; 0.000068 ms/round; `residual_add_bf16`
- MLP FP8 down/residual; grid [100, 1, 1]; calls 768; 0.006648 ms/round; `residual_add_bf16`
- MLP FP8 gate/up/SwiGLU; grid [2176, 1, 1]; calls 784; 0.904764 ms/round; `fp8_verify_swiglu_w4s1`
- MLP NVFP4 down/residual; grid [640, 1, 1]; calls 5488; 2.132551 ms/round; `nvfp4_verify_down_add_v2`
- MLP NVFP4 gate/up/SwiGLU; grid [2176, 1, 1]; calls 5488; 3.669504 ms/round; `nvfp4_swiglu_small_t_w8s2_ninfer_silu`
- MLP norm; grid [2, 1, 1]; calls 64; 0.001699 ms/round; `residual_norm_bf16_v2`
- MLP norm; grid [4, 1, 1]; calls 64; 0.001709 ms/round; `residual_norm_bf16_v2`
- MLP norm; grid [5, 1, 1]; calls 6144; 0.165220 ms/round; `residual_norm_bf16_v2`
- MTP attention merge; grid [24, 1, 1]; calls 316; 0.060837 ms/round; `attention_split_reduce_bf16`
- MTP attention merge; grid [48, 1, 1]; calls 25; 0.004885 ms/round; `attention_split_reduce_bf16`
- MTP attention merge; grid [72, 1, 1]; calls 25; 0.004868 ms/round; `attention_split_reduce_bf16`
- MTP attention merge; grid [96, 1, 1]; calls 6; 0.001168 ms/round; `attention_split_reduce_bf16`
- MTP attention merge; grid [120, 1, 1]; calls 16; 0.003118 ms/round; `attention_split_reduce_bf16`
- MTP attention partial; grid [4, 85, 1]; calls 316; 0.181240 ms/round; `attention_split_decode_bf16`
- MTP attention partial; grid [4, 85, 1]; calls 72; 0.035400 ms/round; `attention_split_fine_bf16_v2`
- MTP attention preparation/gate; grid [4, 1, 1]; calls 316; 0.002486 ms/round; `attention_kv_append`
- MTP attention preparation/gate; grid [8, 1, 1]; calls 25; 0.000207 ms/round; `attention_kv_append`
- MTP attention preparation/gate; grid [12, 1, 1]; calls 25; 0.000206 ms/round; `attention_kv_append`
- MTP attention preparation/gate; grid [16, 1, 1]; calls 6; 0.000050 ms/round; `attention_kv_append`
- MTP attention preparation/gate; grid [20, 1, 1]; calls 16; 0.000138 ms/round; `attention_kv_append`
- MTP attention preparation/gate; grid [4, 1, 1]; calls 316; 0.005563 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [8, 1, 1]; calls 25; 0.000448 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [12, 1, 1]; calls 25; 0.000450 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [16, 1, 1]; calls 6; 0.000109 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [20, 1, 1]; calls 16; 0.000299 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [24, 1, 1]; calls 316; 0.006818 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [48, 1, 1]; calls 25; 0.000542 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [72, 1, 1]; calls 25; 0.000539 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [96, 1, 1]; calls 6; 0.000128 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [120, 1, 1]; calls 16; 0.000355 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [24, 1, 1]; calls 316; 0.002250 ms/round; `native_mtp_attention_gate`
- MTP attention preparation/gate; grid [48, 1, 1]; calls 25; 0.000228 ms/round; `native_mtp_attention_gate`
- MTP attention preparation/gate; grid [72, 1, 1]; calls 25; 0.000227 ms/round; `native_mtp_attention_gate`
- MTP attention preparation/gate; grid [96, 1, 1]; calls 6; 0.000055 ms/round; `native_mtp_attention_gate`
- MTP attention preparation/gate; grid [120, 1, 1]; calls 16; 0.000147 ms/round; `native_mtp_attention_gate`
- MTP embedding / concat / split; grid [1, 1, 1]; calls 316; 0.030125 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [2, 1, 1]; calls 25; 0.002724 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [3, 1, 1]; calls 25; 0.002776 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [4, 1, 1]; calls 6; 0.000670 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [5, 1, 1]; calls 16; 0.001548 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [40, 1, 1]; calls 316; 0.002598 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [80, 1, 1]; calls 25; 0.000229 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [120, 1, 1]; calls 25; 0.000225 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [160, 1, 1]; calls 6; 0.000055 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [200, 1, 1]; calls 16; 0.000146 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [4, 1, 1]; calls 632; 0.003844 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [8, 1, 1]; calls 50; 0.000313 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [12, 1, 1]; calls 50; 0.000313 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [16, 1, 1]; calls 12; 0.000077 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [20, 1, 1]; calls 32; 0.000245 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [48, 1, 1]; calls 316; 0.002317 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [96, 1, 1]; calls 25; 0.000234 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [144, 1, 1]; calls 25; 0.000236 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [192, 1, 1]; calls 6; 0.000059 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [240, 1, 1]; calls 16; 0.000141 ms/round; `native_mtp_gather_columns`
- MTP norms / residual / SwiGLU; grid [1, 1, 1]; calls 1290; 0.148269 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [2, 1, 1]; calls 125; 0.018311 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [3, 1, 1]; calls 125; 0.018156 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [4, 1, 1]; calls 30; 0.004330 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [5, 1, 1]; calls 80; 0.008847 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [68, 1, 1]; calls 316; 0.002654 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [136, 1, 1]; calls 25; 0.000230 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [204, 1, 1]; calls 25; 0.000232 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [272, 1, 1]; calls 6; 0.000058 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [340, 1, 1]; calls 16; 0.000160 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [20, 1, 1]; calls 316; 0.003298 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [40, 1, 1]; calls 25; 0.000266 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [60, 1, 1]; calls 25; 0.000269 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [80, 1, 1]; calls 6; 0.000065 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [100, 1, 1]; calls 16; 0.000173 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [1, 1, 1]; calls 316; 0.048484 ms/round; `residual_norm_bf16`
- MTP norms / residual / SwiGLU; grid [2, 1, 1]; calls 25; 0.002980 ms/round; `residual_norm_bf16`
- MTP norms / residual / SwiGLU; grid [3, 1, 1]; calls 25; 0.003037 ms/round; `residual_norm_bf16`
- MTP norms / residual / SwiGLU; grid [4, 1, 1]; calls 6; 0.000767 ms/round; `residual_norm_bf16`
- MTP norms / residual / SwiGLU; grid [5, 1, 1]; calls 16; 0.002432 ms/round; `residual_norm_bf16`
- MTP projections FC; grid [320, 1, 1]; calls 316; 0.132626 ms/round; `native_mtp_q8_sliced_k_fc_c4`
- MTP projections FC; grid [320, 1, 1]; calls 72; 0.028836 ms/round; `native_mtp_q8_sliced_k_fc_c8`
- MTP projections QKV / teacher KV; grid [896, 1, 1]; calls 316; 0.184005 ms/round; `native_mtp_q8_projection_qkv_c4`
- MTP projections QKV / teacher KV; grid [896, 1, 1]; calls 72; 0.037806 ms/round; `native_mtp_q8_projection_qkv_c8`
- MTP projections down; grid [320, 1, 1]; calls 316; 0.208872 ms/round; `native_mtp_q8_projection_mlp_down_c4`
- MTP projections down; grid [320, 1, 1]; calls 72; 0.043503 ms/round; `native_mtp_q8_projection_mlp_down_c8`
- MTP projections gate/up; grid [2176, 1, 1]; calls 316; 0.383818 ms/round; `native_mtp_q8_projection_mlp_c4`
- MTP projections gate/up; grid [2176, 1, 1]; calls 72; 0.090792 ms/round; `native_mtp_q8_projection_mlp_c8`
- MTP projections output; grid [320, 1, 1]; calls 316; 0.077507 ms/round; `native_mtp_q8_projection_attention_output_c4`
- MTP projections output; grid [320, 1, 1]; calls 72; 0.017082 ms/round; `native_mtp_q8_projection_attention_output_c8`
- MTP proposal head; grid [32768, 1, 1]; calls 388; 0.859460 ms/round; `native_mtp_q4_head_gemv`
- MTP sampling / remap; grid [1, 1, 1]; calls 388; 0.003623 ms/round; `greedy_bf16_finish`
- MTP sampling / remap; grid [128, 1, 1]; calls 388; 0.015975 ms/round; `greedy_bf16_tiles`
- Target LM head; grid [15520, 1, 1]; calls 98; 0.756447 ms/round; `fp8_a16_head_mma_rows`
- Target embedding / entry norm; grid [2, 1, 1]; calls 1; 0.000015 ms/round; `embedding_norm_bf16_v2`
- Target embedding / entry norm; grid [4, 1, 1]; calls 1; 0.000015 ms/round; `embedding_norm_bf16_v2`
- Target embedding / entry norm; grid [5, 1, 1]; calls 96; 0.001710 ms/round; `embedding_norm_bf16_v2`
- Target embedding / entry norm; grid [2, 1, 1]; calls 1; 0.000095 ms/round; `fp8_embedding_gather`
- Target embedding / entry norm; grid [4, 1, 1]; calls 1; 0.000095 ms/round; `fp8_embedding_gather`
- Target embedding / entry norm; grid [5, 1, 1]; calls 96; 0.009262 ms/round; `fp8_embedding_gather`
- Target final norm; grid [2, 1, 1]; calls 1; 0.000015 ms/round; `embedding_norm_bf16_v2`
- Target final norm; grid [4, 1, 1]; calls 1; 0.000015 ms/round; `embedding_norm_bf16_v2`
- Target final norm; grid [5, 1, 1]; calls 96; 0.001445 ms/round; `embedding_norm_bf16_v2`
- Target sampling / accept; grid [1, 1, 1]; calls 486; 0.004180 ms/round; `greedy_bf16_finish`
- Target sampling / accept; grid [243, 1, 1]; calls 486; 0.018355 ms/round; `greedy_bf16_tiles`
- Verify input / proposal control; grid [1, 1, 1]; calls 290; 0.003620 ms/round; `native_mtp_proposal_token`

#### ninfer kernel inventory

- Attention QK norm / RoPE / KV write; grid [5, 1, 1]; calls 1440; 0.019292 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- Attention QK norm / RoPE / KV write; grid [30, 1, 1]; calls 1440; 0.020428 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- Attention QK norm / RoPE / KV write; grid [5, 1, 1]; calls 1440; 0.029265 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)24, (int)4>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- Attention QKV projections; grid [896, 1, 1]; calls 1440; 0.747526 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)4, (int)16, (int)2, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)1>, (int)5120, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16SegmentedOutput<(int)6144, (int)1024, (int)6144, (int)1024>, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- Attention input norm; grid [5, 1, 1]; calls 1440; 0.024046 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- Attention merge; grid [24, 1, 5]; calls 1440; 0.089608 ms/round; `void ninfer::ops::detail::bf16_kv_merge_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Bf16KvMergeSchedule<(int)256, (int)256>, (bool)0, (bool)1>(const float *, const float *, const float *, const int *, const int *, int, int, ninfer::ops::detail::Bf16KvPartition, __nv_bfloat16 *)`
- Attention output gate; grid [15, 1, 1]; calls 1440; 0.023063 ms/round; `ninfer::ops::<unnamed>::sigmoid_mul_bf16x8_kernel(const ninfer::ops::common::Bf16PairPack<(int)4> *, ninfer::ops::common::Bf16PairPack<(int)4> *, long)`
- Attention output projection/residual; grid [320, 1, 1]; calls 1440; 0.356652 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)8, (int)16, (int)2, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)2>, (int)6144, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- Attention partial / fused append; grid [4, 85, 1]; calls 1440; 0.477799 ms/round; `void ninfer::ops::detail::bf16_kv_grouped_mma_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Bf16KvGroupedMmaSchedule<(int)32, (int)32, (int)1, (int)2, (int)0>, (bool)0, (bool)1, ninfer::ops::detail::CausalAppendInput>(const __nv_bfloat16 *, T5, const int *, ninfer::ops::detail::Bf16KvCacheView<T5::writes_cache>::Key *, ninfer::ops::detail::Bf16KvCacheView<T5::writes_cache>::Value *, const long *, const int *, const int *, int, int, float, ninfer::ops::detail::Bf16KvPartition, ninfer::ops::detail::CausalPartialView)`
- GDN QKV/Z projections; grid [1024, 1, 1]; calls 4320; 2.533995 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)4, (int)16, (int)7, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)1>, (int)5120, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16SegmentedOutput<(int)10240, (int)6144>, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- GDN accepted-state fold; grid [48, 1, 384]; calls 90; 0.166410 ms/round; `void ninfer::ops::detail::gated_delta_net::recurrent_fold_kernel<ninfer::ops::detail::gated_delta_net::FoldGeometry<(int)48, (int)16, (int)48, (int)10240>, ninfer::ops::detail::gated_delta_net::GdnReplayFoldKernelRows>(ninfer::ops::detail::gated_delta_net::FoldAccess<T1, T2>)`
- GDN convolution; grid [40, 1, 1]; calls 4320; 0.131953 ms/round; `void ninfer::ops::detail::<unnamed>::gdn_projected_conv_kernel<(int)10240, (int)2048, (int)2048, (int)6144, (int)0, ninfer::ops::detail::NoHistoryPublish>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, const long *, __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, int, T6)`
- GDN norm + A/B projection + control; grid [48, 3, 1]; calls 4320; 0.183298 ms/round; `void ninfer::ops::detail::gdn_control::norm_simt_kernel<(int)2, (int)512>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const float *, const float *, __nv_bfloat16 *, float *, float *, int, float)`
- GDN output gating/norm; grid [60, 1, 1]; calls 4320; 0.061445 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_d128_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)2, (int)128>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, long, float)`
- GDN output projection/residual; grid [320, 1, 1]; calls 4320; 1.064847 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)8, (int)16, (int)2, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)2>, (int)6144, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- GDN recurrence; grid [48, 1, 8]; calls 4320; 0.344140 ms/round; `void ninfer::ops::detail::gated_delta_net::recurrent_record_kernel<(bool)1>(ninfer::ops::detail::gated_delta_net::RecordAccess<T1>)`
- MLP FP8 down/residual; grid [320, 1, 1]; calls 720; 0.452534 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)8, (int)8, (int)2, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)2>, (int)17408, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- MLP FP8 gate/up/SwiGLU; grid [544, 1, 1]; calls 720; 0.907529 ms/round; `void ninfer::ops::detail::fp8_a8_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A8MmaSchedule<(int)16, (int)64, (int)128, (int)1, (int)2, (int)2, (int)4, (ninfer::ops::Cache)1, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8MmaFragmentPipeline)1, (ninfer::ops::detail::Fp8MmaRaster)1, (int)1>, (int)5120, (int)0, (bool)0>, (bool)0, ninfer::ops::detail::SwiGluTokenMajorMmaEpilogue, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::SwiGluTokenMajorMmaRows<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A8MmaSchedule<(int)16, (int)64, (int)128, (int)1, (int)2, (int)2, (int)4, (ninfer::ops::Cache)1, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8MmaFragmentPipeline)1, (ninfer::ops::detail::Fp8MmaRaster)1, (int)1>, (int)5120, (int)0, (bool)0>>>(ninfer::ops::detail::Fp8A8Operands, T4, T3, T5, int, int)`
- MLP NVFP4 down/residual; grid [640, 1, 1]; calls 5040; 2.097927 ms/round; `void ninfer::ops::detail::nvfp4_a16_simt_kernel<ninfer::ops::detail::Nvfp4ScheduleInstance<ninfer::ops::detail::Nvfp4A16SimtSchedule<(int)4, (int)1, (int)2, (int)16, (int)5, (int)1, (ninfer::ops::detail::Nvfp4SimtActivationAccess)1, (ninfer::ops::detail::Nvfp4ScaleAccess)1, (ninfer::ops::detail::Nvfp4CodeCache)0, (int)1, (ninfer::ops::detail::Nvfp4SimtBlockOrder)0, (int)1>, (int)17408, (int)5, (bool)1>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::Nvfp4IdentityRows>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, float, T2, T3, T4, int, int)`
- MLP NVFP4 gate/up/SwiGLU; grid [272, 1, 1]; calls 5040; 3.603882 ms/round; `void ninfer::ops::detail::nvfp4_a4_mma_kernel<ninfer::ops::detail::Nvfp4ScheduleInstance<ninfer::ops::detail::Nvfp4A4MmaSchedule<(int)32, (int)128, (int)256, (int)2, (int)4, (int)2, (int)1, (ninfer::ops::Cache)1, (ninfer::ops::Cache)1>, (int)5120, (int)0, (bool)0>, (bool)0, ninfer::ops::detail::SwiGluTokenMajorMmaEpilogue, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::SwiGluTokenMajorMmaRows<ninfer::ops::detail::Nvfp4ScheduleInstance<ninfer::ops::detail::Nvfp4A4MmaSchedule<(int)32, (int)128, (int)256, (int)2, (int)4, (int)2, (int)1, (ninfer::ops::Cache)1, (ninfer::ops::Cache)1>, (int)5120, (int)0, (bool)0>>>(const unsigned char *, const unsigned char *, const unsigned char *, const unsigned char *, int, int, float, T4, T3, T5, int, int)`
- MLP norm; grid [5, 1, 1]; calls 5760; 0.096818 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MLP quantize; grid [5, 1, 1]; calls 720; 0.011030 ms/round; `void ninfer::ops::detail::<unnamed>::fp8_a8_quantize_kernel<ninfer::ops::detail::Fp8ActivationGeometry<(int)5120>, (int)256>(const __nv_bfloat16 *, unsigned char *, float *)`
- MLP quantize; grid [7, 1, 1]; calls 5040; 0.087147 ms/round; `void ninfer::ops::detail::nvfp4_a4_quantize_kernel<ninfer::ops::detail::Nvfp4ActivationGeometry<(int)5120>, (int)256, (ninfer::ops::detail::Nvfp4ScaleLayout)0, __nv_bfloat16>(const T4 *, unsigned char *, unsigned char *, int, int, float)`
- MTP attention merge; grid [24, 1, 1]; calls 360; 0.021628 ms/round; `void ninfer::ops::detail::bf16_kv_merge_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Bf16KvMergeSchedule<(int)256, (int)256>, (bool)0, (bool)1>(const float *, const float *, const float *, const int *, const int *, int, int, ninfer::ops::detail::Bf16KvPartition, __nv_bfloat16 *)`
- MTP attention partial; grid [4, 85, 1]; calls 360; 0.103878 ms/round; `void ninfer::ops::detail::bf16_kv_grouped_mma_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Bf16KvGroupedMmaSchedule<(int)16, (int)32, (int)2, (int)2, (int)1>, (bool)0, (bool)1, ninfer::ops::detail::CausalAppendInput>(const __nv_bfloat16 *, T5, const int *, ninfer::ops::detail::Bf16KvCacheView<T5::writes_cache>::Key *, ninfer::ops::detail::Bf16KvCacheView<T5::writes_cache>::Value *, const long *, const int *, const int *, int, int, float, ninfer::ops::detail::Bf16KvPartition, ninfer::ops::detail::CausalPartialView)`
- MTP attention preparation/gate; grid [3, 1, 1]; calls 360; 0.005659 ms/round; `ninfer::ops::<unnamed>::sigmoid_mul_bf16x8_kernel(const ninfer::ops::common::Bf16PairPack<(int)4> *, ninfer::ops::common::Bf16PairPack<(int)4> *, long)`
- MTP attention preparation/gate; grid [1, 1, 1]; calls 21; 0.000447 ms/round; `void ninfer::ops::detail::kv::write_bf16_kernel<ninfer::ops::detail::kv::D256Geometry<(int)4>, ninfer::ops::detail::kv::BatchMetadata<(bool)1>, (bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, T2, __nv_bfloat16 *, __half *, int)`
- MTP attention preparation/gate; grid [2, 1, 1]; calls 20; 0.000419 ms/round; `void ninfer::ops::detail::kv::write_bf16_kernel<ninfer::ops::detail::kv::D256Geometry<(int)4>, ninfer::ops::detail::kv::BatchMetadata<(bool)1>, (bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, T2, __nv_bfloat16 *, __half *, int)`
- MTP attention preparation/gate; grid [3, 1, 1]; calls 12; 0.000260 ms/round; `void ninfer::ops::detail::kv::write_bf16_kernel<ninfer::ops::detail::kv::D256Geometry<(int)4>, ninfer::ops::detail::kv::BatchMetadata<(bool)1>, (bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, T2, __nv_bfloat16 *, __half *, int)`
- MTP attention preparation/gate; grid [4, 1, 1]; calls 17; 0.000358 ms/round; `void ninfer::ops::detail::kv::write_bf16_kernel<ninfer::ops::detail::kv::D256Geometry<(int)4>, ninfer::ops::detail::kv::BatchMetadata<(bool)1>, (bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, T2, __nv_bfloat16 *, __half *, int)`
- MTP attention preparation/gate; grid [1, 1, 1]; calls 381; 0.005275 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [2, 1, 1]; calls 20; 0.000276 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [3, 1, 1]; calls 12; 0.000163 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [4, 1, 1]; calls 17; 0.000254 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [6, 1, 1]; calls 360; 0.005105 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [1, 1, 1]; calls 360; 0.007368 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)24, (int)4>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP attention preparation/gate; grid [1, 1, 1]; calls 21; 0.000381 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)4, (int)0>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP attention preparation/gate; grid [2, 1, 1]; calls 20; 0.000360 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)4, (int)0>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP attention preparation/gate; grid [3, 1, 1]; calls 12; 0.000217 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)4, (int)0>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP attention preparation/gate; grid [4, 1, 1]; calls 17; 0.000309 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)4, (int)0>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP embedding / concat / split; grid [20, 1, 1]; calls 381; 0.004582 ms/round; `ninfer::ops::<unnamed>::concat_bf16_features_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [20, 2, 1]; calls 20; 0.000235 ms/round; `ninfer::ops::<unnamed>::concat_bf16_features_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [20, 3, 1]; calls 12; 0.000147 ms/round; `ninfer::ops::<unnamed>::concat_bf16_features_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [20, 4, 1]; calls 17; 0.000201 ms/round; `ninfer::ops::<unnamed>::concat_bf16_features_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [56, 1, 1]; calls 360; 0.003942 ms/round; `ninfer::ops::<unnamed>::split_bf16_features_kernel(const __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [10, 1, 1]; calls 381; 0.005657 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- MTP embedding / concat / split; grid [20, 1, 1]; calls 20; 0.000332 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- MTP embedding / concat / split; grid [30, 1, 1]; calls 12; 0.000202 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- MTP embedding / concat / split; grid [40, 1, 1]; calls 17; 0.000290 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- MTP norms / residual / SwiGLU; grid [3, 1, 1]; calls 720; 0.011410 ms/round; `ninfer::ops::<unnamed>::residual_add_bf16x8_kernel(const ninfer::ops::common::Bf16PairPack<(int)4> *, ninfer::ops::common::Bf16PairPack<(int)4> *, long)`
- MTP norms / residual / SwiGLU; grid [17, 1, 1]; calls 360; 0.006250 ms/round; `ninfer::ops::<unnamed>::silu_mul_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, long)`
- MTP norms / residual / SwiGLU; grid [1, 1, 1]; calls 1863; 0.029218 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP norms / residual / SwiGLU; grid [2, 1, 1]; calls 60; 0.001000 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP norms / residual / SwiGLU; grid [3, 1, 1]; calls 36; 0.000596 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP norms / residual / SwiGLU; grid [4, 1, 1]; calls 51; 0.000862 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP projections FC; grid [320, 1, 1]; calls 430; 0.170650 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)8, (int)1, (int)2, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)2, (int)10240, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP projections QKV / teacher KV; grid [128, 1, 1]; calls 106; 0.008270 ms/round; `void ninfer::ops::detail::q8_a16_simt_kernel<ninfer::ops::detail::Q8A16SimtSchedule<(int)8, (int)4, (int)1, (int)32, (int)2, (ninfer::ops::Cache)1, (int)1, (bool)0>, (bool)0, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, (bool)0, (bool)0>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, T4, T5, int, int, int, int, int)`
- MTP projections QKV / teacher KV; grid [128, 1, 1]; calls 34; 0.002782 ms/round; `void ninfer::ops::detail::q8_a16_simt_kernel<ninfer::ops::detail::Q8A16SimtSchedule<(int)8, (int)4, (int)1, (int)32, (int)2, (ninfer::ops::Cache)1, (int)1, (bool)0>, (bool)1, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, (bool)0, (bool)0>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, T4, T5, int, int, int, int, int)`
- MTP projections QKV / teacher KV; grid [896, 1, 1]; calls 360; 0.196063 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)8, (int)1, (int)3, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)2, (int)5120, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP projections down; grid [320, 1, 1]; calls 360; 0.236522 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)8, (int)1, (int)2, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)2, (int)17408, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP projections gate/up; grid [2176, 1, 1]; calls 360; 0.465847 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)4, (int)1, (int)2, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)1, (int)5120, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP projections output; grid [320, 1, 1]; calls 360; 0.090611 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)8, (int)1, (int)2, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)2, (int)6144, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP proposal head; grid [32768, 1, 1]; calls 360; 0.853942 ms/round; `void ninfer::ops::detail::q4_a16_gemv_kernel<ninfer::ops::detail::Q4A16GemvSchedule<(int)4, (int)1, (int)16, (int)1, (ninfer::ops::detail::Q4GemvActivationAccess)0, (ninfer::ops::detail::Q4GemvLaneMapping)1, (ninfer::ops::detail::Q4GemvDecodeMode)1, (ninfer::ops::detail::Q4GemvCodeTransfer)1, (ninfer::ops::detail::Q4GemvScaleAccess)1, (ninfer::ops::Cache)0, (int)0, (int)1>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, (bool)0, (bool)0>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, T2, T3, int, int, int)`
- MTP sampling / remap; grid [1, 1, 1]; calls 360; 0.004958 ms/round; `ninfer::ops::<unnamed>::remap_ids_inplace_kernel(int *, int, const int *, int)`
- MTP sampling / remap; grid [256, 1, 1]; calls 360; 0.009716 ms/round; `void ninfer::ops::<unnamed>::argmax_tiled_atomic_kernel<(int)512, (int)1>(const __nv_bfloat16 *, int *, int, int)`
- Target LM head; grid [15520, 1, 1]; calls 90; 0.752130 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)16, (int)8, (int)1, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)0, (int)1>, (int)5120, (int)8, (bool)0>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- Target embedding / entry norm; grid [50, 1, 1]; calls 90; 0.001486 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- Target final norm; grid [5, 1, 1]; calls 90; 0.001496 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- Target sampling / accept; grid [485, 5, 1]; calls 90; 0.007391 ms/round; `void ninfer::ops::<unnamed>::argmax_tiled_atomic_kernel<(int)512, (int)1>(const __nv_bfloat16 *, int *, int, int)`
- Target sampling / accept; grid [20, 5, 1]; calls 90; 0.002154 ms/round; `void ninfer::ops::sampling_detail::speculative_sampling_group_finalize_kernel<ninfer::ops::sampling_detail::TopKSchedule<(int)256, (int)2, (int)256, (int)2, (int)25>, (bool)0>(const int *, const int *, const int *, const float *, const int *, int *, int *, int *, int *, int *, const ninfer::ops::SamplingConfig *, int, int, int, int, ninfer::ops::sampling_detail::Workspace, unsigned long)`
- Target sampling / accept; grid [485, 5, 1]; calls 90; 0.002223 ms/round; `void ninfer::ops::sampling_detail::speculative_sampling_partial_topk_kernel<ninfer::ops::sampling_detail::TopKSchedule<(int)256, (int)2, (int)256, (int)2, (int)25>>(const __nv_bfloat16 *, const int *, const int *, const ninfer::ops::SamplingConfig *, int, int, int, int, ninfer::ops::sampling_detail::Workspace, unsigned long)`
- Verify input / proposal control; grid [1, 1, 1]; calls 90; 0.001386 ms/round; `ninfer::ops::<unnamed>::prepare_verify_inputs_kernel(const int *, const int *, const int *, const int *, int *, int *, int)`

## FP8 KV

- ours: 89 rounds, window [62892669629, 64417107500] (after seed-proposal greedy_bf16_finish following last prompt K/V projection; through last greedy_bf16_finish), 72906 kernels, accepted=166, drafted=355, executed Q4=355, unmapped=0.
- ninfer: 82 rounds, window [7324610769, 8683036836] (last generate; after final initial sampling_group_finalize; through generate end), 66009 kernels, accepted=173, drafted=325, executed Q4=328, unmapped=0.

### Top gaps (operator groups and gap kinds)

| Rank | Group | Ours ms/round | NInfer ms/round | Delta |
| --- | --- | --- | --- | --- |
| 1 | MTP draft norms / residual / SwiGLU / embedding | 0.312102 | 0.065603 | +0.246499 |
| 2 | Gap: graph launch boundary gap | 0.236747 | 0.143118 | +0.093629 |
| 3 | Target norms / residual | 0.205568 | 0.123914 | +0.081654 |
| 4 | Projections: MLP NVFP4 gate/up + down | 5.755985 | 5.678112 | +0.077873 |
| 5 | MTP draft attention | 0.184673 | 0.108090 | +0.076583 |
| 6 | MTP draft Q8 projections | 1.222053 | 1.172470 | +0.049583 |
| 7 | Gap: eager launch gap | 0.042918 | 0.000000 | +0.042918 |
| 8 | Verify attention (QK/RoPE/KV write, partial, merge, gate) | 0.521465 | 0.489820 | +0.031646 |
| 9 | Gap: intra-graph node gap | 0.130646 | 0.109733 | +0.020913 |
| 10 | Sampling / greedy / verify control | 0.046130 | 0.027883 | +0.018247 |
| 11 | MTP draft Q4 proposal head | 0.866630 | 0.858386 | +0.008243 |
| 12 | Target LM head | 0.756421 | 0.752231 | +0.004190 |
| 13 | UNMAPPED | 0.000000 | 0.000000 | +0.000000 |
| 14 | Projections: attention QKV + output | 1.101120 | 1.101745 | -0.000625 |
| 15 | Gap: window edge | 0.000276 | 0.003353 | -0.003077 |
| 16 | Projections: MLP FP8 gate/up + down | 1.348254 | 1.354643 | -0.006389 |
| 17 | GDN recurrence / prepare / control / fold | 0.881227 | 0.889619 | -0.008392 |
| 18 | Projections: GDN QKV/Z + output | 3.565837 | 3.603536 | -0.037699 |
| 19 | Activation quantize | 0.000000 | 0.098065 | -0.098065 |

### Accounting

| ms/round | Ours | NInfer | Delta |
| --- | --- | --- | --- |
| Kernel SUM | 16.767466 | 16.324117 | +0.443349 |
| Kernel UNION | 16.717928 | 16.309967 | +0.407961 |
| Matched GPU-window span | 17.128515 | 16.566172 | +0.562344 |
| Span minus kernel UNION | 0.410588 | 0.256204 | +0.154383 |
| Kernel + copy + memset UNION | 16.749940 | 16.330470 | +0.419471 |
| Span minus all GPU activity UNION | 0.378575 | 0.235702 | +0.142873 |
| Report decode wall | 17.128479 | 16.539885 | +0.588594 |
| Report wall minus kernel UNION | 0.410551 | 0.229918 | +0.180633 |

### Gap ledger

| Kind | Ours count | Ours ms/round (copy-covered) | Ours mean us | NInfer count | NInfer ms/round (copy-covered) | NInfer mean us |
| --- | --- | --- | --- | --- | --- | --- |
| intra-graph node gap | 63163 | 0.130646 (0.000000) | 0.184 | 54680 | 0.109733 (0.009032) | 0.165 |
| graph launch boundary gap | 178 | 0.236747 (0.029714) | 118.374 | 476 | 0.143118 (0.011392) | 24.655 |
| eager launch gap | 9174 | 0.042918 (0.002272) | 0.416 | 0 | 0.000000 (0.000000) | 0.000 |
| window edge | 1 | 0.000276 (0.000027) | 24.576 | 2 | 0.003353 (0.000078) | 137.486 |

ours largest non-intra-graph gap transitions (after -> before role):

- Verify input / proposal control -> Target embedding / entry norm: 89 gaps, 0.140278 ms/round
- Target sampling / accept -> GDN accepted-state fold: 69 gaps, 0.074447 ms/round
- Target sampling / accept -> MTP norms / residual / SwiGLU: 20 gaps, 0.022022 ms/round
- MTP sampling / remap -> MTP embedding / concat / split: 88 gaps, 0.015483 ms/round
- MTP embedding / concat / split -> MTP attention preparation/gate: 710 gaps, 0.002008 ms/round
- MTP norms / residual / SwiGLU -> MTP embedding / concat / split: 311 gaps, 0.001870 ms/round
- MTP norms / residual / SwiGLU -> MTP proposal head: 355 gaps, 0.001837 ms/round
- MTP norms / residual / SwiGLU -> MTP norms / residual / SwiGLU: 641 gaps, 0.001813 ms/round
- MTP sampling / remap -> MTP sampling / remap: 355 gaps, 0.001037 ms/round
- MTP proposal head -> MTP sampling / remap: 355 gaps, 0.001021 ms/round
- MTP norms / residual / SwiGLU -> MTP projections gate/up: 355 gaps, 0.001009 ms/round
- MTP attention preparation/gate -> MTP attention preparation/gate: 355 gaps, 0.001001 ms/round

ours copies (count / ms/round SUM): DtoD 3529 / 0.029236, DtoH 356 / 0.002086, HtoD 357 / 0.001645; memsets 0 / 0.000000.

ninfer largest non-intra-graph gap transitions (after -> before role):

- MTP attention preparation/gate -> MTP embedding / concat / split: 66 gaps, 0.062266 ms/round
- Target sampling / accept -> GDN accepted-state fold: 82 gaps, 0.043873 ms/round
- GDN accepted-state fold -> MTP embedding / concat / split: 82 gaps, 0.024833 ms/round
- Verify input / proposal control -> Target embedding / entry norm: 82 gaps, 0.007002 ms/round
- MTP sampling / remap -> Verify input / proposal control: 82 gaps, 0.002675 ms/round
- Target sampling / accept -> Target sampling / accept: 82 gaps, 0.002469 ms/round

ninfer copies (count / ms/round SUM): DtoD 1222 / 0.012009, DtoH 83 / 0.000599, HtoD 1307 / 0.006085; memsets 493 / 0.001810.

### Roles

| Role | Ours calls / round | Ours ms/round | NInfer calls / round | NInfer ms/round | Delta |
| --- | --- | --- | --- | --- | --- |
| MTP norms / residual / SwiGLU | 2574 / 28.921 | 0.262671 | 2825 / 34.451 | 0.049936 | +0.212735 |
| MLP norm | 5696 / 64.000 | 0.167703 | 5248 / 64.000 | 0.096878 | +0.070826 |
| MLP NVFP4 gate/up/SwiGLU | 4984 / 56.000 | 3.660195 | 4592 / 56.000 | 3.592041 | +0.068154 |
| Attention partial / fused append | 1424 / 16.000 | 0.388896 | 1312 / 16.000 | 0.333366 | +0.055530 |
| GDN QK prepare | 4272 / 48.000 | 0.054498 | 0 / 0.000 | 0.000000 | +0.054498 |
| GDN QKV/Z projections | 4320 / 48.539 | 2.585666 | 3936 / 48.000 | 2.538721 | +0.046945 |
| MTP attention partial | 355 / 3.989 | 0.099026 | 328 / 4.000 | 0.058879 | +0.040146 |
| MTP attention merge | 355 / 3.989 | 0.061616 | 328 / 4.000 | 0.021555 | +0.040061 |
| GDN recurrence | 4272 / 48.000 | 0.383211 | 3936 / 48.000 | 0.345577 | +0.037634 |
| MTP embedding / concat / split | 1775 / 19.944 | 0.049431 | 1118 / 13.634 | 0.015667 | +0.033764 |
| Attention QKV projections | 2864 / 32.180 | 0.773525 | 1312 / 16.000 | 0.747274 | +0.026251 |
| MTP projections gate/up | 355 / 3.989 | 0.486315 | 328 / 4.000 | 0.465797 | +0.020518 |
| MTP projections down | 355 / 3.989 | 0.254851 | 328 / 4.000 | 0.236540 | +0.018310 |
| MTP projections QKV / teacher KV | 355 / 3.989 | 0.223183 | 462 / 5.634 | 0.207713 | +0.015469 |
| Target sampling / accept | 888 / 9.978 | 0.022785 | 246 / 3.000 | 0.011836 | +0.010949 |
| Target embedding / entry norm | 178 / 2.000 | 0.011237 | 82 / 1.000 | 0.001495 | +0.009742 |
| MLP NVFP4 down/residual | 4984 / 56.000 | 2.095789 | 4592 / 56.000 | 2.086070 | +0.009719 |
| MTP proposal head | 355 / 3.989 | 0.866630 | 328 / 4.000 | 0.858386 | +0.008243 |
| Attention QK norm / RoPE / KV write | 4272 / 48.000 | 0.076663 | 3936 / 48.000 | 0.068942 | +0.007721 |
| MTP sampling / remap | 710 / 7.978 | 0.019681 | 656 / 8.000 | 0.014644 | +0.005038 |
| MTP projections output | 355 / 3.989 | 0.095475 | 328 / 4.000 | 0.090758 | +0.004717 |
| Target LM head | 89 / 1.000 | 0.756421 | 82 / 1.000 | 0.752231 | +0.004190 |
| Verify input / proposal control | 266 / 2.989 | 0.003663 | 82 / 1.000 | 0.001404 | +0.002260 |
| Attention input norm | 1424 / 16.000 | 0.025096 | 1312 / 16.000 | 0.024043 | +0.001053 |
| Target final norm | 89 / 1.000 | 0.001532 | 82 / 1.000 | 0.001498 | +0.000034 |
| GDN quantize | 0 / 0.000 | 0.000000 | 0 / 0.000 | 0.000000 | +0.000000 |
| Attention quantize | 0 / 0.000 | 0.000000 | 0 / 0.000 | 0.000000 | +0.000000 |
| UNMAPPED | 0 / 0.000 | 0.000000 | 0 / 0.000 | 0.000000 | +0.000000 |
| MLP FP8 down/residual | 1424 / 16.000 | 0.448254 | 656 / 8.000 | 0.450940 | -0.002685 |
| MTP attention preparation/gate | 1420 / 15.955 | 0.024031 | 1513 / 18.451 | 0.027656 | -0.003625 |
| MLP FP8 gate/up/SwiGLU | 712 / 8.000 | 0.900000 | 656 / 8.000 | 0.903703 | -0.003703 |
| GDN accepted-state fold | 69 / 0.775 | 0.162158 | 82 / 1.000 | 0.167214 | -0.005057 |
| MTP projections FC | 355 / 3.989 | 0.162230 | 395 / 4.817 | 0.171662 | -0.009432 |
| Attention output gate | 1424 / 16.000 | 0.011899 | 1312 / 16.000 | 0.023111 | -0.011212 |
| GDN norm + A/B projection + control | 4272 / 48.000 | 0.171640 | 3936 / 48.000 | 0.182909 | -0.011270 |
| GDN output gating/norm | 4272 / 48.000 | 0.045011 | 3936 / 48.000 | 0.061512 | -0.016500 |
| Attention merge | 1424 / 16.000 | 0.044007 | 1312 / 16.000 | 0.064401 | -0.020394 |
| Attention output projection/residual | 1424 / 16.000 | 0.327595 | 1312 / 16.000 | 0.354471 | -0.026876 |
| GDN convolution | 4272 / 48.000 | 0.064710 | 3936 / 48.000 | 0.132407 | -0.067697 |
| GDN output projection/residual | 4272 / 48.000 | 0.980171 | 3936 / 48.000 | 1.064814 | -0.084644 |
| MLP quantize | 0 / 0.000 | 0.000000 | 5248 / 64.000 | 0.098065 | -0.098065 |

#### ours kernel inventory

- Attention QK norm / RoPE / KV write; grid [32, 1, 1]; calls 16; 0.000223 ms/round; `attention_kv_append_fp8_hadamard_position`
- Attention QK norm / RoPE / KV write; grid [40, 1, 1]; calls 1408; 0.019794 ms/round; `attention_kv_append_fp8_hadamard_position`
- Attention QK norm / RoPE / KV write; grid [16, 1, 1]; calls 16; 0.000288 ms/round; `attention_qk_prepare_position`
- Attention QK norm / RoPE / KV write; grid [20, 1, 1]; calls 1408; 0.025276 ms/round; `attention_qk_prepare_position`
- Attention QK norm / RoPE / KV write; grid [96, 1, 1]; calls 16; 0.000353 ms/round; `attention_qk_prepare_position`
- Attention QK norm / RoPE / KV write; grid [120, 1, 1]; calls 1408; 0.030730 ms/round; `attention_qk_prepare_position`
- Attention QKV projections; grid [64, 1, 1]; calls 32; 0.003362 ms/round; `fp8_a16_simt_r2v16s_t4`
- Attention QKV projections; grid [768, 1, 1]; calls 16; 0.008027 ms/round; `fp8_a16_simt_r2v16s_t4`
- Attention QKV projections; grid [768, 1, 1]; calls 1408; 0.622198 ms/round; `fp8_a16_small_t_w16s1`
- Attention QKV projections; grid [128, 1, 1]; calls 1408; 0.139937 ms/round; `fp8_a16_small_t_w16s1_pair`
- Attention input norm; grid [4, 1, 1]; calls 16; 0.000273 ms/round; `embedding_norm_bf16_v2`
- Attention input norm; grid [5, 1, 1]; calls 1408; 0.024823 ms/round; `embedding_norm_bf16_v2`
- Attention merge; grid [96, 1, 1]; calls 16; 0.000484 ms/round; `fp8_kv_verify_v2_merge`
- Attention merge; grid [120, 1, 1]; calls 1408; 0.043523 ms/round; `fp8_kv_verify_v2_merge`
- Attention output gate; grid [96, 1, 1]; calls 16; 0.000134 ms/round; `attention_gate_bf16`
- Attention output gate; grid [120, 1, 1]; calls 1408; 0.011766 ms/round; `attention_gate_bf16`
- Attention output projection/residual; grid [640, 1, 1]; calls 16; 0.003781 ms/round; `fp8_a16_simt_r1v16p_t4`
- Attention output projection/residual; grid [320, 1, 1]; calls 1408; 0.323814 ms/round; `fp8_a16_small_t_w8s2`
- Attention partial / fused append; grid [4, 42, 1]; calls 1424; 0.388896 ms/round; `fp8_kv_verify_v2_kernel_position`
- GDN QK prepare; grid [64, 1, 1]; calls 48; 0.000611 ms/round; `gdn_qk_norm`
- GDN QK prepare; grid [80, 1, 1]; calls 4224; 0.053887 ms/round; `gdn_qk_norm`
- GDN QKV/Z projections; grid [384, 1, 1]; calls 48; 0.011650 ms/round; `fp8_a16_simt_r2v16s_t4`
- GDN QKV/Z projections; grid [640, 1, 1]; calls 48; 0.018283 ms/round; `fp8_a16_simt_r2v16s_t4`
- GDN QKV/Z projections; grid [1024, 1, 1]; calls 4224; 2.555734 ms/round; `fp8_a16_small_t_w16s1_pair`
- GDN accepted-state fold; grid [48, 48, 1]; calls 69; 0.162158 ms/round; `gdn_fold_batched_fma`
- GDN convolution; grid [160, 1, 1]; calls 4272; 0.064710 ms/round; `gdn_verify_conv_v2`
- GDN norm + A/B projection + control; grid [48, 4, 1]; calls 48; 0.001801 ms/round; `gdn_norm_gating_ninfer`
- GDN norm + A/B projection + control; grid [48, 5, 1]; calls 4224; 0.169838 ms/round; `gdn_norm_gating_ninfer`
- GDN output gating/norm; grid [48, 1, 1]; calls 48; 0.000502 ms/round; `gdn_gated_rms_norm_ninfer`
- GDN output gating/norm; grid [60, 1, 1]; calls 4224; 0.044509 ms/round; `gdn_gated_rms_norm_ninfer`
- GDN output projection/residual; grid [640, 1, 1]; calls 48; 0.011343 ms/round; `fp8_a16_simt_r1v16p_t4`
- GDN output projection/residual; grid [320, 1, 1]; calls 4224; 0.968828 ms/round; `fp8_a16_small_t_w8s2`
- GDN recurrence; grid [48, 1, 8]; calls 4272; 0.383211 ms/round; `gdn_recurrent_ninfer_record_v2`
- MLP FP8 down/residual; grid [640, 1, 1]; calls 8; 0.005157 ms/round; `fp8_a16_simt_r1v16p_t4`
- MLP FP8 down/residual; grid [320, 1, 1]; calls 704; 0.436269 ms/round; `fp8_a16_small_t_w8s2`
- MLP FP8 down/residual; grid [80, 1, 1]; calls 8; 0.000076 ms/round; `residual_add_bf16`
- MLP FP8 down/residual; grid [100, 1, 1]; calls 704; 0.006752 ms/round; `residual_add_bf16`
- MLP FP8 gate/up/SwiGLU; grid [2176, 1, 1]; calls 712; 0.900000 ms/round; `fp8_verify_swiglu_w4s1`
- MLP NVFP4 down/residual; grid [640, 1, 1]; calls 4984; 2.095789 ms/round; `nvfp4_verify_down_add_v2`
- MLP NVFP4 gate/up/SwiGLU; grid [2176, 1, 1]; calls 4984; 3.660195 ms/round; `nvfp4_swiglu_small_t_w8s2_ninfer_silu`
- MLP norm; grid [4, 1, 1]; calls 64; 0.001890 ms/round; `residual_norm_bf16_v2`
- MLP norm; grid [5, 1, 1]; calls 5632; 0.165813 ms/round; `residual_norm_bf16_v2`
- MTP attention merge; grid [24, 1, 1]; calls 281; 0.051577 ms/round; `attention_split_reduce_bf16`
- MTP attention merge; grid [48, 1, 1]; calls 27; 0.003668 ms/round; `attention_split_reduce_bf16`
- MTP attention merge; grid [72, 1, 1]; calls 21; 0.002858 ms/round; `attention_split_reduce_bf16`
- MTP attention merge; grid [96, 1, 1]; calls 7; 0.000947 ms/round; `attention_split_reduce_bf16`
- MTP attention merge; grid [120, 1, 1]; calls 19; 0.002564 ms/round; `attention_split_reduce_bf16`
- MTP attention partial; grid [4, 85, 1]; calls 281; 0.067142 ms/round; `fp8_kv_grouped_mma_decode`
- MTP attention partial; grid [4, 85, 1]; calls 74; 0.031883 ms/round; `fp8_kv_grouped_mma_kernel`
- MTP attention preparation/gate; grid [8, 1, 1]; calls 281; 0.004092 ms/round; `attention_kv_append_fp8_hadamard`
- MTP attention preparation/gate; grid [16, 1, 1]; calls 27; 0.000419 ms/round; `attention_kv_append_fp8_hadamard`
- MTP attention preparation/gate; grid [24, 1, 1]; calls 21; 0.000324 ms/round; `attention_kv_append_fp8_hadamard`
- MTP attention preparation/gate; grid [32, 1, 1]; calls 7; 0.000109 ms/round; `attention_kv_append_fp8_hadamard`
- MTP attention preparation/gate; grid [40, 1, 1]; calls 19; 0.000296 ms/round; `attention_kv_append_fp8_hadamard`
- MTP attention preparation/gate; grid [4, 1, 1]; calls 281; 0.005472 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [8, 1, 1]; calls 27; 0.000538 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [12, 1, 1]; calls 21; 0.000420 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [16, 1, 1]; calls 7; 0.000140 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [20, 1, 1]; calls 19; 0.000392 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [24, 1, 1]; calls 281; 0.006704 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [48, 1, 1]; calls 27; 0.000648 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [72, 1, 1]; calls 21; 0.000499 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [96, 1, 1]; calls 7; 0.000174 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [120, 1, 1]; calls 19; 0.000460 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [24, 1, 1]; calls 281; 0.002635 ms/round; `native_mtp_attention_gate`
- MTP attention preparation/gate; grid [48, 1, 1]; calls 27; 0.000259 ms/round; `native_mtp_attention_gate`
- MTP attention preparation/gate; grid [72, 1, 1]; calls 21; 0.000204 ms/round; `native_mtp_attention_gate`
- MTP attention preparation/gate; grid [96, 1, 1]; calls 7; 0.000066 ms/round; `native_mtp_attention_gate`
- MTP attention preparation/gate; grid [120, 1, 1]; calls 19; 0.000180 ms/round; `native_mtp_attention_gate`
- MTP embedding / concat / split; grid [1, 1, 1]; calls 281; 0.029325 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [2, 1, 1]; calls 27; 0.003281 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [3, 1, 1]; calls 21; 0.002557 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [4, 1, 1]; calls 7; 0.000842 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [5, 1, 1]; calls 19; 0.002040 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [40, 1, 1]; calls 281; 0.002667 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [80, 1, 1]; calls 27; 0.000259 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [120, 1, 1]; calls 21; 0.000203 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [160, 1, 1]; calls 7; 0.000068 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [200, 1, 1]; calls 19; 0.000188 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [4, 1, 1]; calls 562; 0.003683 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [8, 1, 1]; calls 54; 0.000370 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [12, 1, 1]; calls 42; 0.000285 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [16, 1, 1]; calls 14; 0.000101 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [20, 1, 1]; calls 38; 0.000326 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [48, 1, 1]; calls 281; 0.002533 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [96, 1, 1]; calls 27; 0.000252 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [144, 1, 1]; calls 21; 0.000201 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [192, 1, 1]; calls 7; 0.000070 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [240, 1, 1]; calls 19; 0.000182 ms/round; `native_mtp_gather_columns`
- MTP norms / residual / SwiGLU; grid [1, 1, 1]; calls 1139; 0.141974 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [2, 1, 1]; calls 135; 0.021518 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [3, 1, 1]; calls 105; 0.016832 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [4, 1, 1]; calls 35; 0.005393 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [5, 1, 1]; calls 95; 0.011518 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [68, 1, 1]; calls 281; 0.002769 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [136, 1, 1]; calls 27; 0.000271 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [204, 1, 1]; calls 21; 0.000210 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [272, 1, 1]; calls 7; 0.000072 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [340, 1, 1]; calls 19; 0.000201 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [20, 1, 1]; calls 281; 0.003217 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [40, 1, 1]; calls 27; 0.000316 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [60, 1, 1]; calls 21; 0.000248 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [80, 1, 1]; calls 7; 0.000081 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [100, 1, 1]; calls 19; 0.000224 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [1, 1, 1]; calls 281; 0.047159 ms/round; `residual_norm_bf16`
- MTP norms / residual / SwiGLU; grid [2, 1, 1]; calls 27; 0.003581 ms/round; `residual_norm_bf16`
- MTP norms / residual / SwiGLU; grid [3, 1, 1]; calls 21; 0.002860 ms/round; `residual_norm_bf16`
- MTP norms / residual / SwiGLU; grid [4, 1, 1]; calls 7; 0.001032 ms/round; `residual_norm_bf16`
- MTP norms / residual / SwiGLU; grid [5, 1, 1]; calls 19; 0.003197 ms/round; `residual_norm_bf16`
- MTP projections FC; grid [320, 1, 1]; calls 281; 0.129707 ms/round; `native_mtp_q8_sliced_k_fc_c4`
- MTP projections FC; grid [320, 1, 1]; calls 74; 0.032523 ms/round; `native_mtp_q8_sliced_k_fc_c8`
- MTP projections QKV / teacher KV; grid [896, 1, 1]; calls 281; 0.180474 ms/round; `native_mtp_q8_projection_qkv_c4`
- MTP projections QKV / teacher KV; grid [896, 1, 1]; calls 74; 0.042708 ms/round; `native_mtp_q8_projection_qkv_c8`
- MTP projections down; grid [320, 1, 1]; calls 281; 0.203621 ms/round; `native_mtp_q8_projection_mlp_down_c4`
- MTP projections down; grid [320, 1, 1]; calls 74; 0.051229 ms/round; `native_mtp_q8_projection_mlp_down_c8`
- MTP projections gate/up; grid [2176, 1, 1]; calls 281; 0.383031 ms/round; `native_mtp_q8_projection_mlp_c4`
- MTP projections gate/up; grid [2176, 1, 1]; calls 74; 0.103284 ms/round; `native_mtp_q8_projection_mlp_c8`
- MTP projections output; grid [320, 1, 1]; calls 281; 0.076113 ms/round; `native_mtp_q8_projection_attention_output_c4`
- MTP projections output; grid [320, 1, 1]; calls 74; 0.019362 ms/round; `native_mtp_q8_projection_attention_output_c8`
- MTP proposal head; grid [32768, 1, 1]; calls 355; 0.866630 ms/round; `native_mtp_q4_head_gemv`
- MTP sampling / remap; grid [1, 1, 1]; calls 355; 0.003444 ms/round; `greedy_bf16_finish`
- MTP sampling / remap; grid [128, 1, 1]; calls 355; 0.016237 ms/round; `greedy_bf16_tiles`
- Target LM head; grid [15520, 1, 1]; calls 89; 0.756421 ms/round; `fp8_a16_head_mma_rows`
- Target embedding / entry norm; grid [4, 1, 1]; calls 1; 0.000018 ms/round; `embedding_norm_bf16_v2`
- Target embedding / entry norm; grid [5, 1, 1]; calls 88; 0.001763 ms/round; `embedding_norm_bf16_v2`
- Target embedding / entry norm; grid [4, 1, 1]; calls 1; 0.000103 ms/round; `fp8_embedding_gather`
- Target embedding / entry norm; grid [5, 1, 1]; calls 88; 0.009354 ms/round; `fp8_embedding_gather`
- Target final norm; grid [4, 1, 1]; calls 1; 0.000019 ms/round; `embedding_norm_bf16_v2`
- Target final norm; grid [5, 1, 1]; calls 88; 0.001513 ms/round; `embedding_norm_bf16_v2`
- Target sampling / accept; grid [1, 1, 1]; calls 444; 0.004159 ms/round; `greedy_bf16_finish`
- Target sampling / accept; grid [243, 1, 1]; calls 444; 0.018626 ms/round; `greedy_bf16_tiles`
- Verify input / proposal control; grid [1, 1, 1]; calls 266; 0.003663 ms/round; `native_mtp_proposal_token`

#### ninfer kernel inventory

- Attention QK norm / RoPE / KV write; grid [5, 1, 1]; calls 1312; 0.019263 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- Attention QK norm / RoPE / KV write; grid [30, 1, 1]; calls 1312; 0.020397 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- Attention QK norm / RoPE / KV write; grid [5, 1, 1]; calls 1312; 0.029282 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)24, (int)4>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- Attention QKV projections; grid [896, 1, 1]; calls 1312; 0.747274 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)4, (int)16, (int)2, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)1>, (int)5120, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16SegmentedOutput<(int)6144, (int)1024, (int)6144, (int)1024>, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- Attention input norm; grid [5, 1, 1]; calls 1312; 0.024043 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- Attention merge; grid [24, 1, 5]; calls 1312; 0.064401 ms/round; `void ninfer::ops::detail::causal_natural_merge_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, (int)256, (bool)0, (bool)1, (bool)0>(const float *, const float *, const float *, const int *, const int *, int, int, ninfer::ops::detail::CausalKvPartition, __nv_bfloat16 *)`
- Attention output gate; grid [15, 1, 1]; calls 1312; 0.023111 ms/round; `ninfer::ops::<unnamed>::sigmoid_mul_bf16x8_kernel(const ninfer::ops::common::Bf16PairPack<(int)4> *, ninfer::ops::common::Bf16PairPack<(int)4> *, long)`
- Attention output projection/residual; grid [320, 1, 1]; calls 1312; 0.354471 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)8, (int)16, (int)2, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)2>, (int)6144, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- Attention partial / fused append; grid [4, 42, 1]; calls 1312; 0.333366 ms/round; `void ninfer::ops::detail::fp8_kv_grouped_mma_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Fp8KvGroupedMmaSchedule<(int)5, (int)8, (int)64, (int)1, (bool)1>, (bool)0, (bool)1, ninfer::ops::detail::CausalAppendInput, (bool)0>(const __nv_bfloat16 *, T5, const int *, ninfer::ops::detail::QuantizedCausalCacheView<unsigned char, __half, __half, T5::writes_cache>::Code *, ninfer::ops::detail::QuantizedCausalCacheView<unsigned char, __half, __half, T5::writes_cache>::Code *, ninfer::ops::detail::QuantizedCausalCacheView<unsigned char, __half, __half, T5::writes_cache>::KeyScale *, ninfer::ops::detail::QuantizedCausalCacheView<unsigned char, __half, __half, T5::writes_cache>::ValueScale *, const long *, const int *, const int *, int, int, int, ninfer::ops::detail::CausalKvPartition, float, float *, float *, float *)`
- GDN QKV/Z projections; grid [1024, 1, 1]; calls 3936; 2.538721 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)4, (int)16, (int)7, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)1>, (int)5120, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16SegmentedOutput<(int)10240, (int)6144>, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- GDN accepted-state fold; grid [48, 1, 384]; calls 82; 0.167214 ms/round; `void ninfer::ops::detail::gated_delta_net::recurrent_fold_kernel<ninfer::ops::detail::gated_delta_net::FoldGeometry<(int)48, (int)16, (int)48, (int)10240>, ninfer::ops::detail::gated_delta_net::GdnReplayFoldKernelRows>(ninfer::ops::detail::gated_delta_net::FoldAccess<T1, T2>)`
- GDN convolution; grid [40, 1, 1]; calls 3936; 0.132407 ms/round; `void ninfer::ops::detail::<unnamed>::gdn_projected_conv_kernel<(int)10240, (int)2048, (int)2048, (int)6144, (int)0, ninfer::ops::detail::NoHistoryPublish>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, const long *, __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, int, T6)`
- GDN norm + A/B projection + control; grid [48, 3, 1]; calls 3936; 0.182909 ms/round; `void ninfer::ops::detail::gdn_control::norm_simt_kernel<(int)2, (int)512>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const float *, const float *, __nv_bfloat16 *, float *, float *, int, float)`
- GDN output gating/norm; grid [60, 1, 1]; calls 3936; 0.061512 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_d128_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)2, (int)128>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, long, float)`
- GDN output projection/residual; grid [320, 1, 1]; calls 3936; 1.064814 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)8, (int)16, (int)2, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)2>, (int)6144, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- GDN recurrence; grid [48, 1, 8]; calls 3936; 0.345577 ms/round; `void ninfer::ops::detail::gated_delta_net::recurrent_record_kernel<(bool)1>(ninfer::ops::detail::gated_delta_net::RecordAccess<T1>)`
- MLP FP8 down/residual; grid [320, 1, 1]; calls 656; 0.450940 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)8, (int)8, (int)2, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)2>, (int)17408, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- MLP FP8 gate/up/SwiGLU; grid [544, 1, 1]; calls 656; 0.903703 ms/round; `void ninfer::ops::detail::fp8_a8_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A8MmaSchedule<(int)16, (int)64, (int)128, (int)1, (int)2, (int)2, (int)4, (ninfer::ops::Cache)1, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8MmaFragmentPipeline)1, (ninfer::ops::detail::Fp8MmaRaster)1, (int)1>, (int)5120, (int)0, (bool)0>, (bool)0, ninfer::ops::detail::SwiGluTokenMajorMmaEpilogue, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::SwiGluTokenMajorMmaRows<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A8MmaSchedule<(int)16, (int)64, (int)128, (int)1, (int)2, (int)2, (int)4, (ninfer::ops::Cache)1, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8MmaFragmentPipeline)1, (ninfer::ops::detail::Fp8MmaRaster)1, (int)1>, (int)5120, (int)0, (bool)0>>>(ninfer::ops::detail::Fp8A8Operands, T4, T3, T5, int, int)`
- MLP NVFP4 down/residual; grid [640, 1, 1]; calls 4592; 2.086070 ms/round; `void ninfer::ops::detail::nvfp4_a16_simt_kernel<ninfer::ops::detail::Nvfp4ScheduleInstance<ninfer::ops::detail::Nvfp4A16SimtSchedule<(int)4, (int)1, (int)2, (int)16, (int)5, (int)1, (ninfer::ops::detail::Nvfp4SimtActivationAccess)1, (ninfer::ops::detail::Nvfp4ScaleAccess)1, (ninfer::ops::detail::Nvfp4CodeCache)0, (int)1, (ninfer::ops::detail::Nvfp4SimtBlockOrder)0, (int)1>, (int)17408, (int)5, (bool)1>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::Nvfp4IdentityRows>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, float, T2, T3, T4, int, int)`
- MLP NVFP4 gate/up/SwiGLU; grid [272, 1, 1]; calls 4592; 3.592041 ms/round; `void ninfer::ops::detail::nvfp4_a4_mma_kernel<ninfer::ops::detail::Nvfp4ScheduleInstance<ninfer::ops::detail::Nvfp4A4MmaSchedule<(int)32, (int)128, (int)256, (int)2, (int)4, (int)2, (int)1, (ninfer::ops::Cache)1, (ninfer::ops::Cache)1>, (int)5120, (int)0, (bool)0>, (bool)0, ninfer::ops::detail::SwiGluTokenMajorMmaEpilogue, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::SwiGluTokenMajorMmaRows<ninfer::ops::detail::Nvfp4ScheduleInstance<ninfer::ops::detail::Nvfp4A4MmaSchedule<(int)32, (int)128, (int)256, (int)2, (int)4, (int)2, (int)1, (ninfer::ops::Cache)1, (ninfer::ops::Cache)1>, (int)5120, (int)0, (bool)0>>>(const unsigned char *, const unsigned char *, const unsigned char *, const unsigned char *, int, int, float, T4, T3, T5, int, int)`
- MLP norm; grid [5, 1, 1]; calls 5248; 0.096878 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MLP quantize; grid [5, 1, 1]; calls 656; 0.011020 ms/round; `void ninfer::ops::detail::<unnamed>::fp8_a8_quantize_kernel<ninfer::ops::detail::Fp8ActivationGeometry<(int)5120>, (int)256>(const __nv_bfloat16 *, unsigned char *, float *)`
- MLP quantize; grid [7, 1, 1]; calls 4592; 0.087045 ms/round; `void ninfer::ops::detail::nvfp4_a4_quantize_kernel<ninfer::ops::detail::Nvfp4ActivationGeometry<(int)5120>, (int)256, (ninfer::ops::detail::Nvfp4ScaleLayout)0, __nv_bfloat16>(const T4 *, unsigned char *, unsigned char *, int, int, float)`
- MTP attention merge; grid [24, 1, 1]; calls 328; 0.021555 ms/round; `void ninfer::ops::detail::causal_natural_merge_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, (int)256, (bool)0, (bool)1, (bool)0>(const float *, const float *, const float *, const int *, const int *, int, int, ninfer::ops::detail::CausalKvPartition, __nv_bfloat16 *)`
- MTP attention partial; grid [4, 85, 1]; calls 328; 0.058879 ms/round; `void ninfer::ops::detail::fp8_kv_grouped_mma_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Fp8KvGroupedMmaSchedule<(int)1, (int)8, (int)32, (int)2, (bool)1>, (bool)0, (bool)1, ninfer::ops::detail::CausalAppendInput, (bool)0>(const __nv_bfloat16 *, T5, const int *, ninfer::ops::detail::QuantizedCausalCacheView<unsigned char, __half, __half, T5::writes_cache>::Code *, ninfer::ops::detail::QuantizedCausalCacheView<unsigned char, __half, __half, T5::writes_cache>::Code *, ninfer::ops::detail::QuantizedCausalCacheView<unsigned char, __half, __half, T5::writes_cache>::KeyScale *, ninfer::ops::detail::QuantizedCausalCacheView<unsigned char, __half, __half, T5::writes_cache>::ValueScale *, const long *, const int *, const int *, int, int, int, ninfer::ops::detail::CausalKvPartition, float, float *, float *, float *)`
- MTP attention preparation/gate; grid [3, 1, 1]; calls 328; 0.005660 ms/round; `ninfer::ops::<unnamed>::sigmoid_mul_bf16x8_kernel(const ninfer::ops::common::Bf16PairPack<(int)4> *, ninfer::ops::common::Bf16PairPack<(int)4> *, long)`
- MTP attention preparation/gate; grid [1, 1, 1]; calls 35; 0.001145 ms/round; `void ninfer::ops::detail::kv::write_fp8_batch_kernel<ninfer::ops::detail::kv::D256Geometry<(int)4>, (bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, ninfer::ops::detail::kv::BatchMetadata<T2>, unsigned char *, unsigned char *, __half *, __half *, int)`
- MTP attention preparation/gate; grid [2, 1, 1]; calls 32; 0.001056 ms/round; `void ninfer::ops::detail::kv::write_fp8_batch_kernel<ninfer::ops::detail::kv::D256Geometry<(int)4>, (bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, ninfer::ops::detail::kv::BatchMetadata<T2>, unsigned char *, unsigned char *, __half *, __half *, int)`
- MTP attention preparation/gate; grid [1, 1, 1]; calls 342; 0.005159 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [2, 1, 1]; calls 21; 0.000323 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [3, 1, 1]; calls 11; 0.000165 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [4, 1, 1]; calls 21; 0.000342 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [6, 1, 1]; calls 328; 0.005095 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [1, 1, 1]; calls 328; 0.007384 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)24, (int)4>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP attention preparation/gate; grid [1, 1, 1]; calls 14; 0.000278 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)4, (int)0>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP attention preparation/gate; grid [2, 1, 1]; calls 21; 0.000413 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)4, (int)0>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP attention preparation/gate; grid [3, 1, 1]; calls 11; 0.000214 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)4, (int)0>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP attention preparation/gate; grid [4, 1, 1]; calls 21; 0.000421 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)4, (int)0>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP embedding / concat / split; grid [20, 1, 1]; calls 342; 0.004496 ms/round; `ninfer::ops::<unnamed>::concat_bf16_features_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [20, 2, 1]; calls 21; 0.000270 ms/round; `ninfer::ops::<unnamed>::concat_bf16_features_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [20, 3, 1]; calls 11; 0.000146 ms/round; `ninfer::ops::<unnamed>::concat_bf16_features_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [20, 4, 1]; calls 21; 0.000270 ms/round; `ninfer::ops::<unnamed>::concat_bf16_features_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [56, 1, 1]; calls 328; 0.003930 ms/round; `ninfer::ops::<unnamed>::split_bf16_features_kernel(const __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [10, 1, 1]; calls 342; 0.005567 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- MTP embedding / concat / split; grid [20, 1, 1]; calls 21; 0.000380 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- MTP embedding / concat / split; grid [30, 1, 1]; calls 11; 0.000204 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- MTP embedding / concat / split; grid [40, 1, 1]; calls 21; 0.000402 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- MTP norms / residual / SwiGLU; grid [3, 1, 1]; calls 656; 0.011631 ms/round; `ninfer::ops::<unnamed>::residual_add_bf16x8_kernel(const ninfer::ops::common::Bf16PairPack<(int)4> *, ninfer::ops::common::Bf16PairPack<(int)4> *, long)`
- MTP norms / residual / SwiGLU; grid [17, 1, 1]; calls 328; 0.006270 ms/round; `ninfer::ops::<unnamed>::silu_mul_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, long)`
- MTP norms / residual / SwiGLU; grid [1, 1, 1]; calls 1682; 0.029018 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP norms / residual / SwiGLU; grid [2, 1, 1]; calls 63; 0.001216 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP norms / residual / SwiGLU; grid [3, 1, 1]; calls 33; 0.000627 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP norms / residual / SwiGLU; grid [4, 1, 1]; calls 63; 0.001173 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP projections FC; grid [320, 1, 1]; calls 395; 0.171662 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)8, (int)1, (int)2, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)2, (int)10240, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP projections QKV / teacher KV; grid [128, 1, 1]; calls 92; 0.008013 ms/round; `void ninfer::ops::detail::q8_a16_simt_kernel<ninfer::ops::detail::Q8A16SimtSchedule<(int)8, (int)4, (int)1, (int)32, (int)2, (ninfer::ops::Cache)1, (int)1, (bool)0>, (bool)0, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, (bool)0, (bool)0>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, T4, T5, int, int, int, int, int)`
- MTP projections QKV / teacher KV; grid [128, 1, 1]; calls 42; 0.003724 ms/round; `void ninfer::ops::detail::q8_a16_simt_kernel<ninfer::ops::detail::Q8A16SimtSchedule<(int)8, (int)4, (int)1, (int)32, (int)2, (ninfer::ops::Cache)1, (int)1, (bool)0>, (bool)1, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, (bool)0, (bool)0>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, T4, T5, int, int, int, int, int)`
- MTP projections QKV / teacher KV; grid [896, 1, 1]; calls 328; 0.195977 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)8, (int)1, (int)3, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)2, (int)5120, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP projections down; grid [320, 1, 1]; calls 328; 0.236540 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)8, (int)1, (int)2, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)2, (int)17408, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP projections gate/up; grid [2176, 1, 1]; calls 328; 0.465797 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)4, (int)1, (int)2, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)1, (int)5120, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP projections output; grid [320, 1, 1]; calls 328; 0.090758 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)8, (int)1, (int)2, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)2, (int)6144, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP proposal head; grid [32768, 1, 1]; calls 328; 0.858386 ms/round; `void ninfer::ops::detail::q4_a16_gemv_kernel<ninfer::ops::detail::Q4A16GemvSchedule<(int)4, (int)1, (int)16, (int)1, (ninfer::ops::detail::Q4GemvActivationAccess)0, (ninfer::ops::detail::Q4GemvLaneMapping)1, (ninfer::ops::detail::Q4GemvDecodeMode)1, (ninfer::ops::detail::Q4GemvCodeTransfer)1, (ninfer::ops::detail::Q4GemvScaleAccess)1, (ninfer::ops::Cache)0, (int)0, (int)1>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, (bool)0, (bool)0>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, T2, T3, int, int, int)`
- MTP sampling / remap; grid [1, 1, 1]; calls 328; 0.004959 ms/round; `ninfer::ops::<unnamed>::remap_ids_inplace_kernel(int *, int, const int *, int)`
- MTP sampling / remap; grid [256, 1, 1]; calls 328; 0.009685 ms/round; `void ninfer::ops::<unnamed>::argmax_tiled_atomic_kernel<(int)512, (int)1>(const __nv_bfloat16 *, int *, int, int)`
- Target LM head; grid [15520, 1, 1]; calls 82; 0.752231 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)16, (int)8, (int)1, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)0, (int)1>, (int)5120, (int)8, (bool)0>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- Target embedding / entry norm; grid [50, 1, 1]; calls 82; 0.001495 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- Target final norm; grid [5, 1, 1]; calls 82; 0.001498 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- Target sampling / accept; grid [485, 5, 1]; calls 82; 0.007442 ms/round; `void ninfer::ops::<unnamed>::argmax_tiled_atomic_kernel<(int)512, (int)1>(const __nv_bfloat16 *, int *, int, int)`
- Target sampling / accept; grid [20, 5, 1]; calls 82; 0.002164 ms/round; `void ninfer::ops::sampling_detail::speculative_sampling_group_finalize_kernel<ninfer::ops::sampling_detail::TopKSchedule<(int)256, (int)2, (int)256, (int)2, (int)25>, (bool)0>(const int *, const int *, const int *, const float *, const int *, int *, int *, int *, int *, int *, const ninfer::ops::SamplingConfig *, int, int, int, int, ninfer::ops::sampling_detail::Workspace, unsigned long)`
- Target sampling / accept; grid [485, 5, 1]; calls 82; 0.002230 ms/round; `void ninfer::ops::sampling_detail::speculative_sampling_partial_topk_kernel<ninfer::ops::sampling_detail::TopKSchedule<(int)256, (int)2, (int)256, (int)2, (int)25>>(const __nv_bfloat16 *, const int *, const int *, const ninfer::ops::SamplingConfig *, int, int, int, int, ninfer::ops::sampling_detail::Workspace, unsigned long)`
- Verify input / proposal control; grid [1, 1, 1]; calls 82; 0.001404 ms/round; `ninfer::ops::<unnamed>::prepare_verify_inputs_kernel(const int *, const int *, const int *, const int *, int *, int *, int)`

