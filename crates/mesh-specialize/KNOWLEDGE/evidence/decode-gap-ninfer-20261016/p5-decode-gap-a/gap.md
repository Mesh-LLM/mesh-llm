# Plain-decode gap

Three fresh ours graph processes per prompt; NInfer one warm request then three measured requests per prompt, 255 decode intervals for 256 outputs. Attribution: mean of three ours eager event profiles, first eight decode steps; NInfer nsys first eight decode steps of second request. FP8 pair grid=2176 is MLP SwiGLU; grid=128 is attention K/V. FP8/NVFP4 down projections included in MLP down.

| Input | Ours tok/s | NInfer tok/s | Ours/NInfer |
|---:|---:|---:|---:|
| 512 | 75.361 | 76.872 | 0.98034 |
| 2048 | 74.331 | 76.338 | 0.97370 |
| 8192 | 72.686 | 74.797 | 0.97177 |
| 32767 | 67.880 | 69.705 | 0.97383 |

## 512 tokens, ms/token

| Family | Ours | NInfer | Gap |
|---|---:|---:|---:|
| SwiGLU | 4.546341 | 4.444224 | +0.102117 |
| GDN proj+conv | 2.676235 | 2.494886 | +0.181348 |
| MLP down | 2.658524 | 2.560272 | +0.098252 |
| FP8 linear+residual | 1.451321 | 1.331926 | +0.119395 |
| attention | 1.385041 | 0.947182 | +0.437859 |
| LM head | 0.753629 | 0.749520 | +0.004109 |
| other | 1.427577 | 0.555503 | +0.872074 |

### Top three gaps

- other: +0.872074 ms/token
  - Ours: `gdn_recurrent_ninfer` 0.343215; `embedding_norm_bf16_v2` 0.341145; `gdn_norm_gating_ninfer` 0.197951; `gdn_qk_norm` 0.192364; `gdn_gated_rms_norm_ninfer` 0.149399; `residual_add_bf16` 0.132567; `mlp_silu_product` 0.049748; `fp8_embedding_gather` 0.011468; `greedy_bf16_tiles` 0.005892; `greedy_bf16_finish` 0.003829
  - NInfer: `void ninfer::ops::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)` 0.001296; `void ninfer::ops::detail::<unnamed>::gdn_norm_gating_27_simt<(int)1, (int)512>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const float *, const float *, __nv_bfloat16 *, float *, float *, int, float)` 0.135616; `void ninfer::ops::detail::gated_delta_net::recurrent_batch_update_kernel<(bool)1>(ninfer::ops::detail::gated_delta_net::BatchUpdateAccess)` 0.181640; `void ninfer::ops::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::RmsEpilogue)2, (int)512, (bool)1, (int)0>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)` 0.073420; `void ninfer::ops::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::RmsEpilogue)0, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)` 0.117307; `void ninfer::ops::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::RmsEpilogue)0, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)` 0.038880; `ninfer::ops::scatter_bf16x8_kernel(const uint4 *, const int *, uint4 *, int)` 0.002104; `ninfer::ops::sampling_partial_topk_kernel(const __nv_bfloat16 *, const ninfer::ops::SamplingConfig *, int, int, ninfer::ops::SamplingWorkspace)` 0.002240; `ninfer::ops::sampling_group_finalize_sample_kernel(int *, const ninfer::ops::SamplingConfig *, const int *, int, int, int, int, ninfer::ops::SamplingWorkspace)` 0.003000

- attention: +0.437859 ms/token
  - Ours: `fp8_a16_decode` 0.658987; `attention_split_reduce_bf16` 0.197919; `fp8_a16_decode_pair_loads_first[grid=128]` 0.165716; `attention_split_fine_bf16_v2` 0.162849; `attention_qk_prepare` 0.130915; `attention_gate_bf16` 0.034451; `attention_kv_append` 0.034205
  - NInfer: `void ninfer::ops::detail::fp8_a16_gemv_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16GemvSchedule<(int)8, (int)2, (int)8, (int)4, (ninfer::ops::detail::Fp8CodeCache)0, (int)2, (int)6>, (int)5120, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16SegmentedOutput<(int)6144, (int)1024, (int)6144, (int)1024>, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Fp8IdentityRows>(const __nv_bfloat16 *, const unsigned char *, const __nv_bfloat16 *, T2, T3, T4, int, int)` 0.724426; `void ninfer::ops::rope_fixed_kernel<(ninfer::ops::RopeKernelMode)0, (int)24, (int)4>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)` 0.027988; `void ninfer::ops::detail::bf16_kv_grouped_mma_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Bf16KvGroupedMmaSchedule<(int)16, (int)32, (int)2, (int)2, (int)1>, (bool)0, (bool)0, ninfer::ops::detail::CausalAppendInput>(const __nv_bfloat16 *, T5, const int *, ninfer::ops::detail::Bf16KvCacheView<T5::writes_cache>::Key *, ninfer::ops::detail::Bf16KvCacheView<T5::writes_cache>::Value *, const int *, const int *, const int *, int, int, float, ninfer::ops::detail::Bf16KvPartition, ninfer::ops::detail::CausalPartialView)` 0.122260; `void ninfer::ops::detail::bf16_kv_merge_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Bf16KvMergeSchedule<(int)256, (int)256>, (bool)0, (bool)0>(const float *, const float *, const float *, const int *, const int *, int, int, ninfer::ops::detail::Bf16KvPartition, __nv_bfloat16 *)` 0.050080; `ninfer::ops::sigmoid_gate_mul_bf16x8_kernel(const ninfer::ops::Bf16PairPack<(int)4> *, ninfer::ops::Bf16PairPack<(int)4> *, long)` 0.022428

- GDN proj+conv: +0.181348 ms/token
  - Ours: `fp8_a16_gdn_conv_decode_ninfer_silu` 2.676235
  - NInfer: `void ninfer::ops::detail::fp8_a16_gemv_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16GemvSchedule<(int)8, (int)2, (int)8, (int)4, (ninfer::ops::detail::Fp8CodeCache)0, (int)2, (int)2>, (int)5120, (int)0, (bool)0>, ninfer::ops::detail::GdnConvOutput<(int)1, ninfer::ops::detail::SnapshotHistoryPublish>, ninfer::ops::detail::<unnamed>::Fp8GdnConvEpilogue<(int)1, ninfer::ops::detail::SnapshotHistoryPublish>, ninfer::ops::detail::Fp8IdentityRows>(const __nv_bfloat16 *, const unsigned char *, const __nv_bfloat16 *, T2, T3, T4, int, int)` 2.494886

## 32767 tokens, ms/token

| Family | Ours | NInfer | Gap |
|---|---:|---:|---:|
| SwiGLU | 4.542740 | 4.455842 | +0.086898 |
| GDN proj+conv | 2.673872 | 2.494767 | +0.179105 |
| MLP down | 2.656411 | 2.563436 | +0.092975 |
| FP8 linear+residual | 1.449108 | 1.334489 | +0.114619 |
| attention | 2.855653 | 2.253709 | +0.601945 |
| LM head | 0.753536 | 0.749016 | +0.004520 |
| other | 1.460803 | 0.554977 | +0.905825 |

### Top three gaps

- other: +0.905825 ms/token
  - Ours: `gdn_recurrent_ninfer` 0.351441; `embedding_norm_bf16_v2` 0.335235; `gdn_norm_gating_ninfer` 0.197305; `gdn_qk_norm` 0.191443; `gdn_gated_rms_norm_ninfer` 0.169312; `residual_add_bf16` 0.144676; `mlp_silu_product` 0.049768; `fp8_embedding_gather` 0.011739; `greedy_bf16_tiles` 0.006119; `greedy_bf16_finish` 0.003765
  - NInfer: `void ninfer::ops::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)` 0.001312; `void ninfer::ops::detail::<unnamed>::gdn_norm_gating_27_simt<(int)1, (int)512>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const float *, const float *, __nv_bfloat16 *, float *, float *, int, float)` 0.135320; `void ninfer::ops::detail::gated_delta_net::recurrent_batch_update_kernel<(bool)1>(ninfer::ops::detail::gated_delta_net::BatchUpdateAccess)` 0.181187; `void ninfer::ops::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::RmsEpilogue)2, (int)512, (bool)1, (int)0>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)` 0.073500; `void ninfer::ops::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::RmsEpilogue)0, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)` 0.117131; `void ninfer::ops::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::RmsEpilogue)0, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)` 0.039172; `ninfer::ops::scatter_bf16x8_kernel(const uint4 *, const int *, uint4 *, int)` 0.002104; `ninfer::ops::sampling_partial_topk_kernel(const __nv_bfloat16 *, const ninfer::ops::SamplingConfig *, int, int, ninfer::ops::SamplingWorkspace)` 0.002232; `ninfer::ops::sampling_group_finalize_sample_kernel(int *, const ninfer::ops::SamplingConfig *, const int *, int, int, int, int, ninfer::ops::SamplingWorkspace)` 0.003020

- attention: +0.601945 ms/token
  - Ours: `attention_split_fine_bf16_v2` 1.471280; `fp8_a16_decode` 0.659280; `attention_split_reduce_bf16` 0.331955; `fp8_a16_decode_pair_loads_first[grid=128]` 0.167187; `attention_qk_prepare` 0.129655; `attention_gate_bf16` 0.062303; `attention_kv_append` 0.033995
  - NInfer: `void ninfer::ops::detail::fp8_a16_gemv_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16GemvSchedule<(int)8, (int)2, (int)8, (int)4, (ninfer::ops::detail::Fp8CodeCache)0, (int)2, (int)6>, (int)5120, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16SegmentedOutput<(int)6144, (int)1024, (int)6144, (int)1024>, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Fp8IdentityRows>(const __nv_bfloat16 *, const unsigned char *, const __nv_bfloat16 *, T2, T3, T4, int, int)` 0.724545; `void ninfer::ops::rope_fixed_kernel<(ninfer::ops::RopeKernelMode)0, (int)24, (int)4>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)` 0.028016; `void ninfer::ops::detail::bf16_kv_grouped_mma_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Bf16KvGroupedMmaSchedule<(int)16, (int)32, (int)2, (int)2, (int)1>, (bool)0, (bool)0, ninfer::ops::detail::CausalAppendInput>(const __nv_bfloat16 *, T5, const int *, ninfer::ops::detail::Bf16KvCacheView<T5::writes_cache>::Key *, ninfer::ops::detail::Bf16KvCacheView<T5::writes_cache>::Value *, const int *, const int *, const int *, int, int, float, ninfer::ops::detail::Bf16KvPartition, ninfer::ops::detail::CausalPartialView)` 1.373377; `void ninfer::ops::detail::bf16_kv_merge_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Bf16KvMergeSchedule<(int)256, (int)256>, (bool)0, (bool)0>(const float *, const float *, const float *, const int *, const int *, int, int, ninfer::ops::detail::Bf16KvPartition, __nv_bfloat16 *)` 0.102036; `ninfer::ops::sigmoid_gate_mul_bf16x8_kernel(const ninfer::ops::Bf16PairPack<(int)4> *, ninfer::ops::Bf16PairPack<(int)4> *, long)` 0.025736

- GDN proj+conv: +0.179105 ms/token
  - Ours: `fp8_a16_gdn_conv_decode_ninfer_silu` 2.673872
  - NInfer: `void ninfer::ops::detail::fp8_a16_gemv_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16GemvSchedule<(int)8, (int)2, (int)8, (int)4, (ninfer::ops::detail::Fp8CodeCache)0, (int)2, (int)2>, (int)5120, (int)0, (bool)0>, ninfer::ops::detail::GdnConvOutput<(int)1, ninfer::ops::detail::SnapshotHistoryPublish>, ninfer::ops::detail::<unnamed>::Fp8GdnConvEpilogue<(int)1, ninfer::ops::detail::SnapshotHistoryPublish>, ninfer::ops::detail::Fp8IdentityRows>(const __nv_bfloat16 *, const unsigned char *, const __nv_bfloat16 *, T2, T3, T4, int, int)` 2.494767

## Limits
- Eager synchronized CUDA events and nsys graph activity have different instrumentation overhead. Family gaps are diagnostic, not additive graph wall savings.
- Ours graph wall includes graph setup and memory checkpoints; NInfer decode timer includes serving scheduler work.
- Profiles cover prompt+0..7, throughput prompt+0..254.
- NInfer HEAD read without git writes; binary hash recorded, no rebuild.
