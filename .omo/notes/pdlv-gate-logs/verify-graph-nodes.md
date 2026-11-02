## bf16 graphs (id, nodes, launches): [(2, 710, 1), (5, 59640, 84), (8, 772, 1)]
graph 5: 84 launches; entries=23
| entry | nodes/launch | mean us |
| --- | --- | --- |
| fp8_a16_small_t_w8s2 | 72.00 | 24.33 |
| residual_norm_bf16_v2 | 64.00 | 2.62 |
| fp8_a16_small_t_w16s1_pair | 64.00 | 42.46 |
| nvfp4_verify_down_add_v2 | 56.00 | 38.00 |
| nvfp4_swiglu_small_t_w8s2_ninfer_silu | 56.00 | 65.61 |
| gdn_verify_conv_v2 | 48.00 | 1.33 |
| gdn_recurrent_ninfer_record_v2 | 48.00 | 8.22 |
| gdn_qk_norm | 48.00 | 1.14 |
| gdn_norm_gating_ninfer | 48.00 | 3.57 |
| gdn_gated_rms_norm_ninfer | 48.00 | 0.95 |
| attention_qk_prepare_position | 32.00 | 1.76 |
| embedding_norm_bf16_v2 | 18.00 | 1.55 |
| fp8_kv_verify_v2_merge | 16.00 | 3.79 |
| fp8_a16_small_t_w16s1 | 16.00 | 39.58 |
| attention_split_fine_bf16_mma_position | 16.00 | 31.06 |
| attention_kv_append_position | 16.00 | 0.72 |
| attention_gate_bf16 | 16.00 | 0.74 |
| residual_add_bf16 | 8.00 | 0.85 |
| fp8_verify_swiglu_w4s1 | 8.00 | 113.16 |
| greedy_bf16_tiles | 5.00 | 3.73 |
| greedy_bf16_finish | 5.00 | 0.84 |
| fp8_embedding_gather | 1.00 | 9.47 |
| fp8_a16_head_mma_rows | 1.00 | 756.51 |
## fp8 graphs (id, nodes, launches): [(2, 710, 1), (5, 62480, 88), (8, 772, 1)]
graph 5: 88 launches; entries=23
| entry | nodes/launch | mean us |
| --- | --- | --- |
| fp8_a16_small_t_w8s2 | 72.00 | 24.31 |
| residual_norm_bf16_v2 | 64.00 | 2.64 |
| fp8_a16_small_t_w16s1_pair | 64.00 | 42.46 |
| nvfp4_verify_down_add_v2 | 56.00 | 37.40 |
| nvfp4_swiglu_small_t_w8s2_ninfer_silu | 56.00 | 65.44 |
| gdn_verify_conv_v2 | 48.00 | 1.34 |
| gdn_recurrent_ninfer_record_v2 | 48.00 | 7.98 |
| gdn_qk_norm | 48.00 | 1.14 |
| gdn_norm_gating_ninfer | 48.00 | 3.59 |
| gdn_gated_rms_norm_ninfer | 48.00 | 0.94 |
| attention_qk_prepare_position | 32.00 | 1.77 |
| embedding_norm_bf16_v2 | 18.00 | 1.58 |
| fp8_kv_verify_v2_merge | 16.00 | 2.76 |
| fp8_kv_verify_v2_kernel_position | 16.00 | 24.40 |
| fp8_a16_small_t_w16s1 | 16.00 | 39.32 |
| attention_kv_append_fp8_hadamard_position | 16.00 | 1.25 |
| attention_gate_bf16 | 16.00 | 0.74 |
| residual_add_bf16 | 8.00 | 0.85 |
| fp8_verify_swiglu_w4s1 | 8.00 | 113.08 |
| greedy_bf16_tiles | 5.00 | 3.73 |
| greedy_bf16_finish | 5.00 | 0.84 |
| fp8_embedding_gather | 1.00 | 9.48 |
| fp8_a16_head_mma_rows | 1.00 | 756.52 |
