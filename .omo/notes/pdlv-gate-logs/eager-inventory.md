## bf16: rounds=85 kernels=69625 eager=9213 graph_ids=2
| Role | Entry | grid | calls | calls/round | kernel ms/round |
| --- | --- | --- | --- | --- | --- |
| MTP norms / residual / SwiGLU | embedding_norm_bf16 | [1,1] | 1106 | 13.01 | 0.145198 |
| MTP embedding / concat / split | native_mtp_gather_columns | [4,1] | 544 | 6.40 | 0.003792 |
| MTP proposal head | native_mtp_q4_head_gemv | [32768,1] | 339 | 3.99 | 0.865917 |
| MTP sampling / remap | greedy_bf16_tiles | [128,1] | 339 | 3.99 | 0.016444 |
| MTP sampling / remap | greedy_bf16_finish | [1,1] | 339 | 3.99 | 0.003669 |
| MTP embedding / concat / split | fp8_embedding_gather | [1,1] | 272 | 3.20 | 0.029889 |
| MTP embedding / concat / split | native_mtp_concat_rows | [40,1] | 272 | 3.20 | 0.002651 |
| MTP projections FC | native_mtp_q8_sliced_k_fc_c4 | [320,1] | 272 | 3.20 | 0.131654 |
| MTP projections QKV / teacher KV | native_mtp_q8_projection_qkv_c_11... | [896,1] | 272 | 3.20 | 0.182604 |
| MTP embedding / concat / split | native_mtp_gather_columns | [48,1] | 272 | 3.20 | 0.002286 |
| MTP attention preparation/gate | attention_qk_prepare | [24,1] | 272 | 3.20 | 0.006764 |
| MTP attention preparation/gate | attention_qk_prepare | [4,1] | 272 | 3.20 | 0.005545 |
| MTP attention preparation/gate | attention_kv_append | [4,1] | 272 | 3.20 | 0.002348 |
| MTP attention partial | attention_split_decode_bf16 | [4,85] | 272 | 3.20 | 0.179244 |
| MTP attention merge | attention_split_reduce_bf16 | [24,1] | 272 | 3.20 | 0.060677 |
| MTP attention preparation/gate | native_mtp_attention_gate | [24,1] | 272 | 3.20 | 0.002627 |
| MTP projections output | native_mtp_q8_projection_atten_12... | [320,1] | 272 | 3.20 | 0.076843 |
| MTP norms / residual / SwiGLU | residual_norm_bf16 | [1,1] | 272 | 3.20 | 0.047889 |
| MTP projections gate/up | native_mtp_q8_projection_mlp_c_13... | [2176,1] | 272 | 3.20 | 0.380891 |
| MTP norms / residual / SwiGLU | native_mtp_silu_mul_paired | [68,1] | 272 | 3.20 | 0.002687 |
| MTP projections down | native_mtp_q8_projection_mlp_d_14... | [320,1] | 272 | 3.20 | 0.206832 |
| MTP norms / residual / SwiGLU | residual_add_bf16 | [20,1] | 272 | 3.20 | 0.003300 |
| Verify input / proposal control | native_mtp_proposal_token | [1,1] | 254 | 2.99 | 0.003485 |
| MTP norms / residual / SwiGLU | embedding_norm_bf16 | [5,1] | 120 | 1.41 | 0.015304 |
| MTP norms / residual / SwiGLU | embedding_norm_bf16 | [2,1] | 100 | 1.18 | 0.016983 |
| MTP norms / residual / SwiGLU | embedding_norm_bf16 | [3,1] | 75 | 0.88 | 0.012350 |
| MTP projections FC | native_mtp_q8_sliced_k_fc_c8 | [320,1] | 67 | 0.79 | 0.030700 |
| MTP projections QKV / teacher KV | native_mtp_q8_projection_qkv_c_7... | [896,1] | 67 | 0.79 | 0.040241 |
| MTP attention partial | attention_split_fine_bf16_v2 | [4,85] | 67 | 0.79 | 0.040577 |
| MTP projections output | native_mtp_q8_projection_atten_8... | [320,1] | 67 | 0.79 | 0.018206 |
| MTP projections gate/up | native_mtp_q8_projection_mlp_c_9... | [2176,1] | 67 | 0.79 | 0.097429 |
| MTP projections down | native_mtp_q8_projection_mlp_d_10... | [320,1] | 67 | 0.79 | 0.046760 |
| GDN accepted-state fold | gdn_fold_batched_fma | [48,48] | 60 | 0.71 | 0.147517 |
| MTP embedding / concat / split | native_mtp_gather_columns | [20,1] | 48 | 0.56 | 0.000433 |
| MTP embedding / concat / split | native_mtp_gather_columns | [8,1] | 40 | 0.47 | 0.000287 |
| MTP norms / residual / SwiGLU | embedding_norm_bf16 | [4,1] | 40 | 0.47 | 0.006426 |
| MTP embedding / concat / split | native_mtp_gather_columns | [12,1] | 30 | 0.35 | 0.000214 |
| MTP embedding / concat / split | fp8_embedding_gather | [5,1] | 24 | 0.28 | 0.002685 |
| MTP embedding / concat / split | native_mtp_concat_rows | [200,1] | 24 | 0.28 | 0.000242 |
| MTP embedding / concat / split | native_mtp_gather_columns | [240,1] | 24 | 0.28 | 0.000239 |
| MTP attention preparation/gate | attention_qk_prepare | [120,1] | 24 | 0.28 | 0.000613 |
| MTP attention preparation/gate | attention_qk_prepare | [20,1] | 24 | 0.28 | 0.000515 |
| MTP attention preparation/gate | attention_kv_append | [20,1] | 24 | 0.28 | 0.000242 |
| MTP attention merge | attention_split_reduce_bf16 | [120,1] | 24 | 0.28 | 0.005387 |
| MTP attention preparation/gate | native_mtp_attention_gate | [120,1] | 24 | 0.28 | 0.000237 |
| MTP norms / residual / SwiGLU | residual_norm_bf16 | [5,1] | 24 | 0.28 | 0.004203 |
| MTP norms / residual / SwiGLU | native_mtp_silu_mul_paired | [340,1] | 24 | 0.28 | 0.000277 |
| MTP norms / residual / SwiGLU | residual_add_bf16 | [100,1] | 24 | 0.28 | 0.000302 |
| MTP embedding / concat / split | fp8_embedding_gather | [2,1] | 20 | 0.24 | 0.002543 |
| MTP embedding / concat / split | native_mtp_concat_rows | [80,1] | 20 | 0.24 | 0.000202 |
| MTP embedding / concat / split | native_mtp_gather_columns | [96,1] | 20 | 0.24 | 0.000203 |
| MTP attention preparation/gate | attention_qk_prepare | [48,1] | 20 | 0.24 | 0.000506 |
| MTP attention preparation/gate | attention_qk_prepare | [8,1] | 20 | 0.24 | 0.000419 |
| MTP attention preparation/gate | attention_kv_append | [8,1] | 20 | 0.24 | 0.000190 |
| MTP attention merge | attention_split_reduce_bf16 | [48,1] | 20 | 0.24 | 0.004501 |
| MTP attention preparation/gate | native_mtp_attention_gate | [48,1] | 20 | 0.24 | 0.000195 |
| MTP norms / residual / SwiGLU | residual_norm_bf16 | [2,1] | 20 | 0.24 | 0.002735 |
| MTP norms / residual / SwiGLU | native_mtp_silu_mul_paired | [136,1] | 20 | 0.24 | 0.000212 |
| MTP norms / residual / SwiGLU | residual_add_bf16 | [40,1] | 20 | 0.24 | 0.000242 |
| MTP embedding / concat / split | native_mtp_gather_columns | [16,1] | 16 | 0.19 | 0.000121 |
| MTP embedding / concat / split | fp8_embedding_gather | [3,1] | 15 | 0.18 | 0.001924 |
| MTP embedding / concat / split | native_mtp_concat_rows | [120,1] | 15 | 0.18 | 0.000155 |
| MTP embedding / concat / split | native_mtp_gather_columns | [144,1] | 15 | 0.18 | 0.000160 |
| MTP attention preparation/gate | attention_qk_prepare | [72,1] | 15 | 0.18 | 0.000378 |
| MTP attention preparation/gate | attention_qk_prepare | [12,1] | 15 | 0.18 | 0.000311 |
| MTP attention preparation/gate | attention_kv_append | [12,1] | 15 | 0.18 | 0.000144 |
| MTP attention merge | attention_split_reduce_bf16 | [72,1] | 15 | 0.18 | 0.003367 |
| MTP attention preparation/gate | native_mtp_attention_gate | [72,1] | 15 | 0.18 | 0.000146 |
| MTP norms / residual / SwiGLU | residual_norm_bf16 | [3,1] | 15 | 0.18 | 0.002123 |
| MTP norms / residual / SwiGLU | native_mtp_silu_mul_paired | [204,1] | 15 | 0.18 | 0.000164 |
| MTP norms / residual / SwiGLU | residual_add_bf16 | [60,1] | 15 | 0.18 | 0.000185 |
| MTP embedding / concat / split | fp8_embedding_gather | [4,1] | 8 | 0.09 | 0.001000 |
| MTP embedding / concat / split | native_mtp_concat_rows | [160,1] | 8 | 0.09 | 0.000086 |
| MTP embedding / concat / split | native_mtp_gather_columns | [192,1] | 8 | 0.09 | 0.000084 |
| MTP attention preparation/gate | attention_qk_prepare | [96,1] | 8 | 0.09 | 0.000201 |
| MTP attention preparation/gate | attention_qk_prepare | [16,1] | 8 | 0.09 | 0.000166 |
| MTP attention preparation/gate | attention_kv_append | [16,1] | 8 | 0.09 | 0.000077 |
| MTP attention merge | attention_split_reduce_bf16 | [96,1] | 8 | 0.09 | 0.001792 |
| MTP attention preparation/gate | native_mtp_attention_gate | [96,1] | 8 | 0.09 | 0.000079 |
| MTP norms / residual / SwiGLU | residual_norm_bf16 | [4,1] | 8 | 0.09 | 0.001328 |
| MTP norms / residual / SwiGLU | native_mtp_silu_mul_paired | [272,1] | 8 | 0.09 | 0.000088 |
| MTP norms / residual / SwiGLU | residual_add_bf16 | [80,1] | 8 | 0.09 | 0.000100 |
Eager gaps by following role (count, ms/round):
- MTP embedding / concat / split: 1594, 0.019750
- MTP norms / residual / SwiGLU: 2253, 0.006631
- MTP attention preparation/gate: 1356, 0.003992
- MTP sampling / remap: 678, 0.002053
- MTP proposal head: 339, 0.001792
- MTP projections gate/up: 339, 0.001004
- MTP attention merge: 339, 0.001001
- MTP projections QKV / teacher KV: 339, 0.001000
- MTP attention partial: 339, 0.000997
- MTP projections output: 339, 0.000993
- MTP projections down: 339, 0.000987
- MTP projections FC: 308, 0.000911
- Verify input / proposal control: 254, 0.000789
Graph ids -> node kernels in window: {5: 59640, 8: 772}

## fp8: rounds=89 kernels=72906 eager=9654 graph_ids=2
| Role | Entry | grid | calls | calls/round | kernel ms/round |
| --- | --- | --- | --- | --- | --- |
| MTP norms / residual / SwiGLU | embedding_norm_bf16 | [1,1] | 1139 | 12.80 | 0.141985 |
| MTP embedding / concat / split | native_mtp_gather_columns | [4,1] | 562 | 6.31 | 0.003680 |
| MTP proposal head | native_mtp_q4_head_gemv | [32768,1] | 355 | 3.99 | 0.866631 |
| MTP sampling / remap | greedy_bf16_tiles | [128,1] | 355 | 3.99 | 0.016321 |
| MTP sampling / remap | greedy_bf16_finish | [1,1] | 355 | 3.99 | 0.003528 |
| MTP embedding / concat / split | fp8_embedding_gather | [1,1] | 281 | 3.16 | 0.029443 |
| MTP embedding / concat / split | native_mtp_concat_rows | [40,1] | 281 | 3.16 | 0.002565 |
| MTP projections FC | native_mtp_q8_sliced_k_fc_c4 | [320,1] | 281 | 3.16 | 0.129810 |
| MTP projections QKV / teacher KV | native_mtp_q8_projection_qkv_c_15... | [896,1] | 281 | 3.16 | 0.180499 |
| MTP embedding / concat / split | native_mtp_gather_columns | [48,1] | 281 | 3.16 | 0.002310 |
| MTP attention preparation/gate | attention_qk_prepare | [24,1] | 281 | 3.16 | 0.006678 |
| MTP attention preparation/gate | attention_qk_prepare | [4,1] | 281 | 3.16 | 0.005507 |
| MTP attention preparation/gate | attention_kv_append_fp8_hadama_10... | [8,1] | 281 | 3.16 | 0.004291 |
| MTP attention partial | fp8_kv_grouped_mma_decode | [4,85] | 281 | 3.16 | 0.067152 |
| MTP attention merge | attention_split_reduce_bf16 | [24,1] | 281 | 3.16 | 0.051732 |
| MTP attention preparation/gate | native_mtp_attention_gate | [24,1] | 281 | 3.16 | 0.002489 |
| MTP projections output | native_mtp_q8_projection_atten_16... | [320,1] | 281 | 3.16 | 0.076047 |
| MTP norms / residual / SwiGLU | residual_norm_bf16 | [1,1] | 281 | 3.16 | 0.047197 |
| MTP projections gate/up | native_mtp_q8_projection_mlp_c_17... | [2176,1] | 281 | 3.16 | 0.383055 |
| MTP norms / residual / SwiGLU | native_mtp_silu_mul_paired | [68,1] | 281 | 3.16 | 0.002707 |
| MTP projections down | native_mtp_q8_projection_mlp_d_18... | [320,1] | 281 | 3.16 | 0.204057 |
| MTP norms / residual / SwiGLU | residual_add_bf16 | [20,1] | 281 | 3.16 | 0.003265 |
| Verify input / proposal control | native_mtp_proposal_token | [1,1] | 266 | 2.99 | 0.003497 |
| MTP norms / residual / SwiGLU | embedding_norm_bf16 | [2,1] | 135 | 1.52 | 0.021386 |
| MTP norms / residual / SwiGLU | embedding_norm_bf16 | [3,1] | 105 | 1.18 | 0.016721 |
| MTP norms / residual / SwiGLU | embedding_norm_bf16 | [5,1] | 95 | 1.07 | 0.011545 |
| MTP projections FC | native_mtp_q8_sliced_k_fc_c8 | [320,1] | 74 | 0.83 | 0.032560 |
| MTP projections QKV / teacher KV | native_mtp_q8_projection_qkv_c_11... | [896,1] | 74 | 0.83 | 0.042644 |
| MTP attention partial | fp8_kv_grouped_mma_kernel | [4,85] | 74 | 0.83 | 0.031846 |
| MTP projections output | native_mtp_q8_projection_atten_12... | [320,1] | 74 | 0.83 | 0.019336 |
| MTP projections gate/up | native_mtp_q8_projection_mlp_c_13... | [2176,1] | 74 | 0.83 | 0.103253 |
| MTP projections down | native_mtp_q8_projection_mlp_d_14... | [320,1] | 74 | 0.83 | 0.051228 |
| GDN accepted-state fold | gdn_fold_batched_fma | [48,48] | 69 | 0.78 | 0.161989 |
| MTP embedding / concat / split | native_mtp_gather_columns | [8,1] | 54 | 0.61 | 0.000367 |
| MTP embedding / concat / split | native_mtp_gather_columns | [12,1] | 42 | 0.47 | 0.000281 |
| MTP embedding / concat / split | native_mtp_gather_columns | [20,1] | 38 | 0.43 | 0.000325 |
| MTP norms / residual / SwiGLU | embedding_norm_bf16 | [4,1] | 35 | 0.39 | 0.005401 |
| MTP embedding / concat / split | fp8_embedding_gather | [2,1] | 27 | 0.30 | 0.003254 |
| MTP embedding / concat / split | native_mtp_concat_rows | [80,1] | 27 | 0.30 | 0.000261 |
| MTP embedding / concat / split | native_mtp_gather_columns | [96,1] | 27 | 0.30 | 0.000274 |
| MTP attention preparation/gate | attention_qk_prepare | [48,1] | 27 | 0.30 | 0.000647 |
| MTP attention preparation/gate | attention_qk_prepare | [8,1] | 27 | 0.30 | 0.000536 |
| MTP attention preparation/gate | attention_kv_append_fp8_hadama_10... | [16,1] | 27 | 0.30 | 0.000415 |
| MTP attention merge | attention_split_reduce_bf16 | [48,1] | 27 | 0.30 | 0.003647 |
| MTP attention preparation/gate | native_mtp_attention_gate | [48,1] | 27 | 0.30 | 0.000259 |
| MTP norms / residual / SwiGLU | residual_norm_bf16 | [2,1] | 27 | 0.30 | 0.003571 |
| MTP norms / residual / SwiGLU | native_mtp_silu_mul_paired | [136,1] | 27 | 0.30 | 0.000274 |
| MTP norms / residual / SwiGLU | residual_add_bf16 | [40,1] | 27 | 0.30 | 0.000308 |
| MTP embedding / concat / split | fp8_embedding_gather | [3,1] | 21 | 0.24 | 0.002579 |
| MTP embedding / concat / split | native_mtp_concat_rows | [120,1] | 21 | 0.24 | 0.000207 |
| MTP embedding / concat / split | native_mtp_gather_columns | [144,1] | 21 | 0.24 | 0.000212 |
| MTP attention preparation/gate | attention_qk_prepare | [72,1] | 21 | 0.24 | 0.000505 |
| MTP attention preparation/gate | attention_qk_prepare | [12,1] | 21 | 0.24 | 0.000417 |
| MTP attention preparation/gate | attention_kv_append_fp8_hadama_10... | [24,1] | 21 | 0.24 | 0.000329 |
| MTP attention merge | attention_split_reduce_bf16 | [72,1] | 21 | 0.24 | 0.002853 |
| MTP attention preparation/gate | native_mtp_attention_gate | [72,1] | 21 | 0.24 | 0.000197 |
| MTP norms / residual / SwiGLU | residual_norm_bf16 | [3,1] | 21 | 0.24 | 0.002882 |
| MTP norms / residual / SwiGLU | native_mtp_silu_mul_paired | [204,1] | 21 | 0.24 | 0.000211 |
| MTP norms / residual / SwiGLU | residual_add_bf16 | [60,1] | 21 | 0.24 | 0.000248 |
| MTP embedding / concat / split | fp8_embedding_gather | [5,1] | 19 | 0.21 | 0.002033 |
| MTP embedding / concat / split | native_mtp_concat_rows | [200,1] | 19 | 0.21 | 0.000189 |
| MTP embedding / concat / split | native_mtp_gather_columns | [240,1] | 19 | 0.21 | 0.000182 |
| MTP attention preparation/gate | attention_qk_prepare | [120,1] | 19 | 0.21 | 0.000462 |
| MTP attention preparation/gate | attention_qk_prepare | [20,1] | 19 | 0.21 | 0.000390 |
| MTP attention preparation/gate | attention_kv_append_fp8_hadama_10... | [40,1] | 19 | 0.21 | 0.000296 |
| MTP attention merge | attention_split_reduce_bf16 | [120,1] | 19 | 0.21 | 0.002575 |
| MTP attention preparation/gate | native_mtp_attention_gate | [120,1] | 19 | 0.21 | 0.000180 |
| MTP norms / residual / SwiGLU | residual_norm_bf16 | [5,1] | 19 | 0.21 | 0.003183 |
| MTP norms / residual / SwiGLU | native_mtp_silu_mul_paired | [340,1] | 19 | 0.21 | 0.000205 |
| MTP norms / residual / SwiGLU | residual_add_bf16 | [100,1] | 19 | 0.21 | 0.000231 |
| MTP embedding / concat / split | native_mtp_gather_columns | [16,1] | 14 | 0.16 | 0.000101 |
| MTP embedding / concat / split | fp8_embedding_gather | [4,1] | 7 | 0.08 | 0.000840 |
| MTP embedding / concat / split | native_mtp_concat_rows | [160,1] | 7 | 0.08 | 0.000068 |
| MTP embedding / concat / split | native_mtp_gather_columns | [192,1] | 7 | 0.08 | 0.000070 |
| MTP attention preparation/gate | attention_qk_prepare | [96,1] | 7 | 0.08 | 0.000168 |
| MTP attention preparation/gate | attention_qk_prepare | [16,1] | 7 | 0.08 | 0.000143 |
| MTP attention preparation/gate | attention_kv_append_fp8_hadama_10... | [32,1] | 7 | 0.08 | 0.000108 |
| MTP attention merge | attention_split_reduce_bf16 | [96,1] | 7 | 0.08 | 0.000946 |
| MTP attention preparation/gate | native_mtp_attention_gate | [96,1] | 7 | 0.08 | 0.000065 |
| MTP norms / residual / SwiGLU | residual_norm_bf16 | [4,1] | 7 | 0.08 | 0.001057 |
| MTP norms / residual / SwiGLU | native_mtp_silu_mul_paired | [272,1] | 7 | 0.08 | 0.000073 |
| MTP norms / residual / SwiGLU | residual_add_bf16 | [80,1] | 7 | 0.08 | 0.000081 |
Eager gaps by following role (count, ms/round):
- MTP embedding / concat / split: 1644, 0.021267
- MTP norms / residual / SwiGLU: 2348, 0.006701
- MTP attention preparation/gate: 1420, 0.004037
- MTP sampling / remap: 710, 0.002051
- MTP proposal head: 355, 0.001832
- MTP projections gate/up: 355, 0.001004
- MTP projections QKV / teacher KV: 355, 0.001000
- MTP projections output: 355, 0.000997
- MTP attention partial: 355, 0.000994
- MTP projections down: 355, 0.000989
- MTP attention merge: 355, 0.000982
- MTP projections FC: 311, 0.000855
- Verify input / proposal control: 266, 0.000788
Graph ids -> node kernels in window: {5: 62480, 8: 772}

