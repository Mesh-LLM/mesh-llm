# Whole speculative verify-round GPU reattribution

## Method and boundary

CPU-only analysis on 2026-10-30. Inputs are immutable copies from Carrack,
under `/data/parity4-evidence-20261025/ours-nsys-verify-mtp4-8192-20261029-DxJYXx/`
and `/data/parity4-evidence-20261025/ninfer-nsys-node-mtp4-8192-20261029/`.
Each supplies `bf16.sqlite`, `fp8.sqlite`, and adjacent benchmark JSON.
The earlier `ninfer-nsys-mtp4-8192-20261029/` captures have opaque graph
envelopes rather than complete node kernels. They cannot support this ledger.

Reproduce with Python 3.10 or newer:

```sh
python3 .omo/notes/verify-reattribution.py /tmp/verify-reattribution
```

The root has `{ours,ninfer}/{bf16,fp8}.{sqlite,json}`. The script reuses
`verify-attribution.py`'s read-only reader, request selection, counter checks,
and interval union, replacing its family mapper and contaminated our-side bounds.
All selected kernels satisfy start >= lower bound and end <= upper bound.
No graph envelope is added to kernel time. Exact signatures and launch grids
below make each role assignment auditable; duplicate names are disambiguated
by graph membership, layer enqueue order, matrix geometry, and fused epilogue.

Both engines use the same logical cycle: recursive MTP proposals, target verify,
target LM head and selection/acceptance, accepted-state recovery, and teacher
cache update, ending ready for the next recursive proposal. Initial target and
MTP prompt prefill and the initial seed proposal are excluded. Our lower bounds
are the final `greedy_bf16_finish` after the two-row MTP seed forward. NInfer's
lower bounds are the last initial `sampling_group_finalize` before the first
`prepare_verify_inputs` in the last measured generate request. End at our final
teacher proposal/sample or NInfer's measured generate end. All reported target
rounds remain: 98/90 BF16 and 89/82 FP8. Every round contains 48 GDN and 16
attention layers. Our tail verifies two BF16 rows or four FP8 rows; NInfer
replays five-row verify graphs, so these are matched operator windows, not an
identical token trajectory or identical total row-work experiment.

The draft/teacher cycle is rotated across implementations. Ours executes
full multirow teacher blocks, including the next seed proposal; NInfer uses
FC plus K/V-only teacher cache updates and four proposal forwards per round.
Thus executed Q4 counts are 388/360 BF16 and 355/328 FP8, distinct from report
drafted counts. This is intentional retained work, not permission to compare
all draft time as equal-work microbenchmarks. Final unused proposals are not
silently deleted. Source ownership comes from our
`src/kernels/cuda/stream_forward/{layers.rs,gdn_fusion.rs,verify_schedule/fp8_pair.rs}`
under `crates/mesh-specialize/`, plus NInfer pin
`2c94555b8a74c3feff25df8a50b767c22961e559`,
`src/models/qwen3_5/execution/{gdn,attention,dense_mlp,mtp}.cpp`.
The two corrected helper notes are `.omo/notes/mtpdec.md` and
`.omo/notes/fp8vattn.md`.

Fusion accounting is explicit. GDN norm, A/B projections, and control are one
indivisible row. GDN QKV and Z are one row. Our separate QK prepare has no
standalone NInfer kernel because NInfer folds that work into projected conv.
No chunked prepare appears in decode. Attention QK norm/RoPE/KV write stays
bundled because our prepare fuses normalization and RoPE, while NInfer fuses
cache append into attention partial. MLP gate/up/SwiGLU stays bundled. NInfer
quantization is separate; ours reads A16 in the NVFP4 gate kernel. Output
residual fusion differs, so MLP norm cannot be interpreted without output
projection/residual rows. Zero rows explicitly indicate fused or absent
standalone launches, not missing kernels.

Kernel SUM is additive device execution time; UNION removes overlap. Window
span minus UNION is a non-kernel residual, not automatically CPU launch cost.
Copies/memsets are measured separately and included in the all-activity union.
The remaining residual includes launch/host scheduling/synchronization and
unobserved boundary overhead; no CPU-cause partition is claimed. Report decode
wall has a different host timer scope, so its difference from GPU-window span
is retained, not forced to zero. Missing activity tables mean no recorded events.

## Findings and actionable ranking

Positive delta means ours is slower. These are one profiled run per engine and
KV mode, not repeated speedup estimates. Full role ranking follows each table.

### BF16 top five investigation targets

1. Target attention partial plus merge: +0.760067 ms/round. Ours
   `attention_split_fine_bf16_v2_position` and `attention_split_reduce_bf16`;
   NInfer `bf16_kv_grouped_mma_kernel` with five-row
   `Bf16KvGroupedMmaSchedule<32,32,1,2,0>` and `bf16_kv_merge_kernel`.
   Partial +0.550410, merge +0.209657. This is the largest real arithmetic
   scheduling gap. Include the adjacent prepare/append and gate rows when
   evaluating a fused replacement, since append ownership differs.
2. MTP norms/residual/SwiGLU: +0.213683. Ours `embedding_norm_bf16`,
   `residual_norm_bf16`, `residual_add_bf16`, `native_mtp_silu_mul_paired`;
   NInfer `rmsnorm_cta_bf16x2_kernel`, `residual_add_bf16x8_kernel`,
   `silu_mul_kernel`. Aggregate mean is 9.160 versus 1.437 us/call despite
   fewer calls on our side. This is a real latency target, with full teacher
   forward versus K/V-only teacher work as a count/row confounder.
3. MTP attention partial plus merge: +0.166010. Ours
   `attention_split_decode_bf16` / `attention_split_fine_bf16_v2` and
   `attention_split_reduce_bf16`; NInfer `bf16_kv_grouped_mma_kernel` with
   `Bf16KvGroupedMmaSchedule<16,32,2,2,1>` and `bf16_kv_merge_kernel`.
   Partial means 54.718 versus 25.969 us/call; merge 18.912 versus 5.407.
   Real per-call gap, but our multirow teacher attention is extra work.
4. GDN recurrence: +0.050421. Ours `gdn_recurrent_ninfer_record_v2`;
   NInfer `gated_delta_net::recurrent_record_kernel<true>`.
   Both have 48 calls/round; mean 8.220 versus 7.170 us/call. Investigate
   the execution/record schedule, not a missing separate prepare family.
5. GDN QKV/Z projection: +0.048573. Ours
   `fp8_a16_small_t_w16s1_pair`, with tail `fp8_a16_simt_r2v16s_t2`;
   NInfer `fp8_a16_sliced_k_mma_kernel`, segmented output `<10240,6144>`.
   Means 52.727 versus 52.792 us/call show most aggregate difference is
   our tail's split projection launches, not slower dominant pair calls.
   Action is tail-shape dispatch/packing; do not predict a 0.049 ms steady
   five-row speedup from this number.

### FP8 top five investigation targets

1. MTP norms/residual/SwiGLU: +0.212735, same exact entries as BF16.
   Mean 9.082 versus 1.449 us/call. Teacher row-work caveat still applies.
2. MTP attention partial plus merge: +0.080207. Ours
   `fp8_kv_grouped_mma_decode` / `fp8_kv_grouped_mma_kernel` and
   `attention_split_reduce_bf16`; NInfer `fp8_kv_grouped_mma_kernel`
   with `Fp8KvGroupedMmaSchedule<1,8,32,2,true>` and
   `causal_natural_merge_kernel` on one-row draft grids. Partial means
   24.826 versus 14.720 us/call; merge 15.447 versus 5.389. Real per-call
   difference, partially unequal teacher work.
3. Matched MTP Q8 projections plus Q4 proposal head: +0.057826.
   Ours `native_mtp_q8_sliced_k_fc_c4/c8`,
   `native_mtp_q8_projection_{qkv,attention_out,mlp_cat,mlp_down}_c4/c8`,
   `native_mtp_q4_head_gemv`; NInfer `q8_a16_sliced_k_mma_kernel`
   at K10240/K5120/K6144/K17408, teacher `q8_a16_simt_kernel`, and
   `q4_a16_gemv_kernel`. Full exact names/grids are in the inventory.
   Q8 contributes +0.049584, proposal head +0.008243. Investigate live
   activation-column staging in QKV/down; FC is faster on our side.
   This is a modest mixed count/latency target, not the old 0.67 ms gap.
4. GDN QKV/Z: +0.046945. Ours pair plus four-row tail
   `fp8_a16_simt_r2v16s_t4`; NInfer segmented FP8 kernel as above.
   Means 53.270 versus 52.890 us/call; tail count inflation remains.
5. GDN recurrence: +0.037634, same exact entries as BF16.
   Mean 7.984 versus 7.200 us/call at 48 calls/round.

Target FP8 partial plus merge is +0.035136, just below those five targets:
0.432903 versus 0.397767 ms/round. Ours
`fp8_kv_verify_v2_kernel_position` / `fp8_kv_verify_v2_merge`;
NInfer `fp8_kv_grouped_mma_kernel` with
`Fp8KvGroupedMmaSchedule<5,8,64,1,true>` / `causal_natural_merge_kernel`.
Our merge is already faster, offsetting the partial gap. Argument type
`QuantizedCausalCacheView` does not make attention a quantization kernel.

### Bookkeeping corrections and candidate context

BF16 matched MTP Q8 plus Q4 is 2.064307 versus 2.024685 ms/round,
delta +0.039622. The former 1.52 versus 0.85 comparison mixed projection,
head, and prefill scopes. The old our window included four large prompt FC
launches and eight K/V projections, and the initial two-row proposal forward.
FP8 had the same boundary defect. Those kernels are absent here.

MLP norm's +0.071810 BF16 / +0.070826 FP8 is not an independent actionable
gap: our residual add belongs there while NInfer fuses it into output
projections. Combining MLP norm and GDN/attention output projections gives
-0.041262 / -0.040694. Similarly NVFP4 gate/up alone is +0.065622 /
+0.068154, but including its separate NInfer quantization gives -0.032555 /
-0.029911. Our GDN QK prepare + conv is 0.116200 versus 0.131953 BF16 and
0.119208 versus 0.132407 FP8. A standalone +QK prepare row is fusion
bookkeeping, not a missing 0.05 ms optimization opportunity.

The pending BF16 vattn candidate measured -0.77 ms/round wall, supplied by
the task, not measured again here. The baseline target partial+merge delta
of +0.760067 makes that result plausible and correctly locates its scope.
Do not subtract GPU SUM from wall as a proof or transplant the benefit to
FP8. After that candidate, BF16 draft norms/attention, residual host gaps,
and smaller projection/recurrence effects remain. The candidate does not
resolve FP8's whole-round gap.

Complete node captures have different profiled host walls from the earlier
graph-envelope captures: NInfer 16.768562 BF16 and 16.539885 FP8 ms/round,
not the earlier 16.54/16.31 quoted host comparison. Our corrected-window
kernel SUM is 17.826558/16.767466; NInfer 16.555540/16.324117. SUM deltas are
1.271018/0.443349. Window span deltas are 1.326688/0.562344. Host-report
wall deltas are 1.349050/0.588594. These are three different clocks/scopes.
The original 18.09/17.07 our kernel-family totals contained prompt work.
No current gap is assigned wholesale to draft projections or FP8 attention.

kb: none. This analysis changes no runtime or kernel; this report is its
evidence artifact. No GPU, index operation, or commit was used.


## BF16 KV

- ours: 98 rounds, window [74998054677, 76773584655], 80257 kernels, accepted=157, report drafted=388, executed Q4 proposals=388.
- ninfer: 90 rounds, window [8217388036, 9728574903], 72410 kernels, accepted=165, report drafted=354, executed Q4 proposals=360.

| Role | Ours calls total / per round | Ours ms/round | NInfer calls total / per round | NInfer ms/round | Delta ours - NInfer |
| --- | --- | --- | --- | --- | --- |
| Target embedding / entry norm | 196 / 2.000 | 0.011193 | 90 / 1.000 | 0.001486 | +0.009707 |
| GDN norm + A/B projection + control | 4704 / 48.000 | 0.171220 | 4320 / 48.000 | 0.183298 | -0.012078 |
| GDN quantize | 0 / 0.000 | 0.000000 | 0 / 0.000 | 0.000000 | +0.000000 |
| GDN QKV/Z projections | 4800 / 48.980 | 2.582568 | 4320 / 48.000 | 2.533995 | +0.048573 |
| GDN convolution | 4704 / 48.000 | 0.064071 | 4320 / 48.000 | 0.131953 | -0.067882 |
| GDN QK prepare | 4704 / 48.000 | 0.052129 | 0 / 0.000 | 0.000000 | +0.052129 |
| GDN recurrence | 4704 / 48.000 | 0.394560 | 4320 / 48.000 | 0.344140 | +0.050421 |
| GDN output gating/norm | 4704 / 48.000 | 0.045768 | 4320 / 48.000 | 0.061445 | -0.015676 |
| GDN output projection/residual | 4704 / 48.000 | 0.981865 | 4320 / 48.000 | 1.064847 | -0.082983 |
| Attention input norm | 1568 / 16.000 | 0.024684 | 1440 / 16.000 | 0.024046 | +0.000639 |
| Attention quantize | 0 / 0.000 | 0.000000 | 0 / 0.000 | 0.000000 | +0.000000 |
| Attention QKV projections | 3168 / 32.327 | 0.773401 | 1440 / 16.000 | 0.747526 | +0.025874 |
| Attention QK norm / RoPE / KV write | 4704 / 48.000 | 0.067914 | 4320 / 48.000 | 0.068986 | -0.001071 |
| Attention partial / fused append | 1568 / 16.000 | 1.028208 | 1440 / 16.000 | 0.477799 | +0.550410 |
| Attention merge | 1568 / 16.000 | 0.299265 | 1440 / 16.000 | 0.089608 | +0.209657 |
| Attention output gate | 1568 / 16.000 | 0.011960 | 1440 / 16.000 | 0.023063 | -0.011103 |
| Attention output projection/residual | 1568 / 16.000 | 0.326564 | 1440 / 16.000 | 0.356652 | -0.030089 |
| MLP norm | 6272 / 64.000 | 0.168628 | 5760 / 64.000 | 0.096818 | +0.071810 |
| MLP quantize | 0 / 0.000 | 0.000000 | 5760 / 64.000 | 0.098177 | -0.098177 |
| MLP NVFP4 gate/up/SwiGLU | 5488 / 56.000 | 3.669504 | 5040 / 56.000 | 3.603882 | +0.065622 |
| MLP NVFP4 down/residual | 5488 / 56.000 | 2.132551 | 5040 / 56.000 | 2.097927 | +0.034624 |
| MLP FP8 gate/up/SwiGLU | 784 / 8.000 | 0.904764 | 720 / 8.000 | 0.907529 | -0.002764 |
| MLP FP8 down/residual | 1568 / 16.000 | 0.450548 | 720 / 8.000 | 0.452534 | -0.001986 |
| Target final norm | 98 / 1.000 | 0.001475 | 90 / 1.000 | 0.001496 | -0.000021 |
| Target LM head | 98 / 1.000 | 0.756447 | 90 / 1.000 | 0.752130 | +0.004317 |
| Target sampling / accept | 972 / 9.918 | 0.022535 | 270 / 3.000 | 0.011768 | +0.010767 |
| GDN accepted-state fold | 81 / 0.827 | 0.172557 | 90 / 1.000 | 0.166410 | +0.006147 |
| MTP projections FC | 388 / 3.959 | 0.161462 | 430 / 4.778 | 0.170650 | -0.009188 |
| MTP projections QKV / teacher KV | 388 / 3.959 | 0.221811 | 500 / 5.556 | 0.207114 | +0.014697 |
| MTP projections output | 388 / 3.959 | 0.094589 | 360 / 4.000 | 0.090611 | +0.003978 |
| MTP projections gate/up | 388 / 3.959 | 0.474610 | 360 / 4.000 | 0.465847 | +0.008764 |
| MTP projections down | 388 / 3.959 | 0.252375 | 360 / 4.000 | 0.236522 | +0.015854 |
| MTP attention partial | 388 / 3.959 | 0.216640 | 360 / 4.000 | 0.103878 | +0.112762 |
| MTP attention merge | 388 / 3.959 | 0.074876 | 360 / 4.000 | 0.021628 | +0.053248 |
| MTP attention preparation/gate | 1552 / 15.837 | 0.021244 | 1650 / 18.333 | 0.026850 | -0.005607 |
| MTP proposal head | 388 / 3.959 | 0.859460 | 360 / 4.000 | 0.853942 | +0.005518 |
| MTP sampling / remap | 776 / 7.918 | 0.019597 | 720 / 8.000 | 0.014674 | +0.004923 |
| MTP norms / residual / SwiGLU | 2814 / 28.714 | 0.263018 | 3090 / 34.333 | 0.049336 | +0.213683 |
| MTP embedding / concat / split | 1940 / 19.796 | 0.048875 | 1220 / 13.556 | 0.015588 | +0.033287 |
| Verify input / proposal control | 290 / 2.959 | 0.003620 | 90 / 1.000 | 0.001386 | +0.002234 |
| UNMAPPED | 0 / 0.000 | 0.000000 | 0 / 0.000 | 0.000000 | +0.000000 |

| Accounting ms/round | Ours | NInfer | Delta |
| --- | --- | --- | --- |
| Kernel SUM | 17.826558 | 16.555540 | +1.271018 |
| Kernel UNION | 17.774048 | 16.541587 | +1.232461 |
| Matched GPU-window span | 18.117653 | 16.790965 | +1.326688 |
| Span minus kernel UNION | 0.343605 | 0.249378 | +0.094227 |
| Kernel + copy + memset UNION | 17.782334 | 16.561907 | +1.220427 |
| Span minus all GPU activity UNION | 0.335319 | 0.229058 | +0.106260 |
| Report decode wall | 18.117612 | 16.768562 | +1.349050 |
| Report wall minus kernel UNION | 0.343564 | 0.226975 | +0.116589 |

ours misc: 1413 copies, 0.009000 ms/round SUM; 0 memsets, 0.000000 ms/round SUM.

ninfer misc: 2846 copies, 0.018544 ms/round SUM; 541 memsets, 0.001776 ms/round SUM.

| Rank | Role | Delta ms/round |
| --- | --- | --- |
| 1 | Attention partial / fused append | +0.550410 |
| 2 | MTP norms / residual / SwiGLU | +0.213683 |
| 3 | Attention merge | +0.209657 |
| 4 | MTP attention partial | +0.112762 |
| 5 | MLP norm | +0.071810 |
| 6 | MLP NVFP4 gate/up/SwiGLU | +0.065622 |
| 7 | MTP attention merge | +0.053248 |
| 8 | GDN QK prepare | +0.052129 |
| 9 | GDN recurrence | +0.050421 |
| 10 | GDN QKV/Z projections | +0.048573 |
| 11 | MLP NVFP4 down/residual | +0.034624 |
| 12 | MTP embedding / concat / split | +0.033287 |
| 13 | Attention QKV projections | +0.025874 |
| 14 | MTP projections down | +0.015854 |
| 15 | MTP projections QKV / teacher KV | +0.014697 |
| 16 | Target sampling / accept | +0.010767 |
| 17 | Target embedding / entry norm | +0.009707 |
| 18 | MTP projections gate/up | +0.008764 |
| 19 | GDN accepted-state fold | +0.006147 |
| 20 | MTP proposal head | +0.005518 |
| 21 | MTP sampling / remap | +0.004923 |
| 22 | Target LM head | +0.004317 |
| 23 | MTP projections output | +0.003978 |
| 24 | Verify input / proposal control | +0.002234 |
| 25 | Attention input norm | +0.000639 |
| 26 | GDN quantize | +0.000000 |
| 27 | Attention quantize | +0.000000 |
| 28 | UNMAPPED | +0.000000 |
| 29 | Target final norm | -0.000021 |
| 30 | Attention QK norm / RoPE / KV write | -0.001071 |
| 31 | MLP FP8 down/residual | -0.001986 |
| 32 | MLP FP8 gate/up/SwiGLU | -0.002764 |
| 33 | MTP attention preparation/gate | -0.005607 |
| 34 | MTP projections FC | -0.009188 |
| 35 | Attention output gate | -0.011103 |
| 36 | GDN norm + A/B projection + control | -0.012078 |
| 37 | GDN output gating/norm | -0.015676 |
| 38 | Attention output projection/residual | -0.030089 |
| 39 | GDN convolution | -0.067882 |
| 40 | GDN output projection/residual | -0.082983 |
| 41 | MLP quantize | -0.098177 |

### Exact kernel inventory

Every selected kernel is counted once. Signatures below are untruncated; grids distinguish fused matrices and row counts.

#### ours

- Attention QK norm / RoPE / KV write; grid [8,1,1]; calls 16; 0.000114 ms/round; `attention_kv_append_position`
- Attention QK norm / RoPE / KV write; grid [16,1,1]; calls 16; 0.000117 ms/round; `attention_kv_append_position`
- Attention QK norm / RoPE / KV write; grid [20,1,1]; calls 1536; 0.011288 ms/round; `attention_kv_append_position`
- Attention QK norm / RoPE / KV write; grid [8,1,1]; calls 16; 0.000255 ms/round; `attention_qk_prepare_position`
- Attention QK norm / RoPE / KV write; grid [16,1,1]; calls 16; 0.000258 ms/round; `attention_qk_prepare_position`
- Attention QK norm / RoPE / KV write; grid [20,1,1]; calls 1536; 0.024833 ms/round; `attention_qk_prepare_position`
- Attention QK norm / RoPE / KV write; grid [48,1,1]; calls 16; 0.000312 ms/round; `attention_qk_prepare_position`
- Attention QK norm / RoPE / KV write; grid [96,1,1]; calls 16; 0.000314 ms/round; `attention_qk_prepare_position`
- Attention QK norm / RoPE / KV write; grid [120,1,1]; calls 1536; 0.030423 ms/round; `attention_qk_prepare_position`
- Attention QKV projections; grid [64,1,1]; calls 32; 0.001963 ms/round; `fp8_a16_simt_r2v16p_t2`
- Attention QKV projections; grid [768,1,1]; calls 16; 0.006334 ms/round; `fp8_a16_simt_r2v16p_t2`
- Attention QKV projections; grid [64,1,1]; calls 32; 0.003049 ms/round; `fp8_a16_simt_r2v16s_t4`
- Attention QKV projections; grid [768,1,1]; calls 16; 0.007312 ms/round; `fp8_a16_simt_r2v16s_t4`
- Attention QKV projections; grid [768,1,1]; calls 1536; 0.616180 ms/round; `fp8_a16_small_t_w16s1`
- Attention QKV projections; grid [128,1,1]; calls 1536; 0.138562 ms/round; `fp8_a16_small_t_w16s1_pair`
- Attention input norm; grid [2,1,1]; calls 16; 0.000245 ms/round; `embedding_norm_bf16_v2`
- Attention input norm; grid [4,1,1]; calls 16; 0.000247 ms/round; `embedding_norm_bf16_v2`
- Attention input norm; grid [5,1,1]; calls 1536; 0.024192 ms/round; `embedding_norm_bf16_v2`
- Attention merge; grid [48,1,1]; calls 16; 0.003078 ms/round; `attention_split_reduce_bf16`
- Attention merge; grid [96,1,1]; calls 16; 0.003078 ms/round; `attention_split_reduce_bf16`
- Attention merge; grid [120,1,1]; calls 1536; 0.293109 ms/round; `attention_split_reduce_bf16`
- Attention output gate; grid [48,1,1]; calls 16; 0.000121 ms/round; `attention_gate_bf16`
- Attention output gate; grid [96,1,1]; calls 16; 0.000123 ms/round; `attention_gate_bf16`
- Attention output gate; grid [120,1,1]; calls 1536; 0.011717 ms/round; `attention_gate_bf16`
- Attention output projection/residual; grid [640,1,1]; calls 16; 0.003329 ms/round; `fp8_a16_simt_r1v16p_t2`
- Attention output projection/residual; grid [640,1,1]; calls 16; 0.003437 ms/round; `fp8_a16_simt_r1v16p_t4`
- Attention output projection/residual; grid [320,1,1]; calls 1536; 0.319798 ms/round; `fp8_a16_small_t_w8s2`
- Attention partial / fused append; grid [4,85,1]; calls 1568; 1.028208 ms/round; `attention_split_fine_bf16_v2_position`
- GDN QK prepare; grid [32,1,1]; calls 48; 0.000527 ms/round; `gdn_qk_norm`
- GDN QK prepare; grid [64,1,1]; calls 48; 0.000524 ms/round; `gdn_qk_norm`
- GDN QK prepare; grid [80,1,1]; calls 4608; 0.051077 ms/round; `gdn_qk_norm`
- GDN QKV/Z projections; grid [384,1,1]; calls 48; 0.010059 ms/round; `fp8_a16_simt_r2v16s_t2`
- GDN QKV/Z projections; grid [640,1,1]; calls 48; 0.016085 ms/round; `fp8_a16_simt_r2v16s_t2`
- GDN QKV/Z projections; grid [384,1,1]; calls 48; 0.010576 ms/round; `fp8_a16_simt_r2v16s_t4`
- GDN QKV/Z projections; grid [640,1,1]; calls 48; 0.016624 ms/round; `fp8_a16_simt_r2v16s_t4`
- GDN QKV/Z projections; grid [1024,1,1]; calls 4608; 2.529225 ms/round; `fp8_a16_small_t_w16s1_pair`
- GDN accepted-state fold; grid [48,48,1]; calls 81; 0.172557 ms/round; `gdn_fold_batched_fma`
- GDN convolution; grid [160,1,1]; calls 4704; 0.064071 ms/round; `gdn_verify_conv_v2`
- GDN norm + A/B projection + control; grid [48,2,1]; calls 48; 0.001240 ms/round; `gdn_norm_gating_ninfer`
- GDN norm + A/B projection + control; grid [48,4,1]; calls 48; 0.001645 ms/round; `gdn_norm_gating_ninfer`
- GDN norm + A/B projection + control; grid [48,5,1]; calls 4608; 0.168334 ms/round; `gdn_norm_gating_ninfer`
- GDN output gating/norm; grid [24,1,1]; calls 48; 0.000440 ms/round; `gdn_gated_rms_norm_ninfer`
- GDN output gating/norm; grid [48,1,1]; calls 48; 0.000460 ms/round; `gdn_gated_rms_norm_ninfer`
- GDN output gating/norm; grid [60,1,1]; calls 4608; 0.044869 ms/round; `gdn_gated_rms_norm_ninfer`
- GDN output projection/residual; grid [640,1,1]; calls 48; 0.009981 ms/round; `fp8_a16_simt_r1v16p_t2`
- GDN output projection/residual; grid [640,1,1]; calls 48; 0.010261 ms/round; `fp8_a16_simt_r1v16p_t4`
- GDN output projection/residual; grid [320,1,1]; calls 4608; 0.961623 ms/round; `fp8_a16_small_t_w8s2`
- GDN recurrence; grid [48,1,8]; calls 4704; 0.394560 ms/round; `gdn_recurrent_ninfer_record_v2`
- MLP FP8 down/residual; grid [640,1,1]; calls 8; 0.004545 ms/round; `fp8_a16_simt_r1v16p_t2`
- MLP FP8 down/residual; grid [640,1,1]; calls 8; 0.004665 ms/round; `fp8_a16_simt_r1v16p_t4`
- MLP FP8 down/residual; grid [320,1,1]; calls 768; 0.434554 ms/round; `fp8_a16_small_t_w8s2`
- MLP FP8 down/residual; grid [40,1,1]; calls 8; 0.000068 ms/round; `residual_add_bf16`
- MLP FP8 down/residual; grid [80,1,1]; calls 8; 0.000068 ms/round; `residual_add_bf16`
- MLP FP8 down/residual; grid [100,1,1]; calls 768; 0.006648 ms/round; `residual_add_bf16`
- MLP FP8 gate/up/SwiGLU; grid [2176,1,1]; calls 784; 0.904764 ms/round; `fp8_verify_swiglu_w4s1`
- MLP NVFP4 down/residual; grid [640,1,1]; calls 5488; 2.132551 ms/round; `nvfp4_verify_down_add_v2`
- MLP NVFP4 gate/up/SwiGLU; grid [2176,1,1]; calls 5488; 3.669504 ms/round; `nvfp4_swiglu_small_t_w8s2_ninfer_silu`
- MLP norm; grid [2,1,1]; calls 64; 0.001699 ms/round; `residual_norm_bf16_v2`
- MLP norm; grid [4,1,1]; calls 64; 0.001709 ms/round; `residual_norm_bf16_v2`
- MLP norm; grid [5,1,1]; calls 6144; 0.165220 ms/round; `residual_norm_bf16_v2`
- MTP attention merge; grid [24,1,1]; calls 316; 0.060837 ms/round; `attention_split_reduce_bf16`
- MTP attention merge; grid [48,1,1]; calls 25; 0.004885 ms/round; `attention_split_reduce_bf16`
- MTP attention merge; grid [72,1,1]; calls 25; 0.004868 ms/round; `attention_split_reduce_bf16`
- MTP attention merge; grid [96,1,1]; calls 6; 0.001168 ms/round; `attention_split_reduce_bf16`
- MTP attention merge; grid [120,1,1]; calls 16; 0.003118 ms/round; `attention_split_reduce_bf16`
- MTP attention partial; grid [4,85,1]; calls 316; 0.181240 ms/round; `attention_split_decode_bf16`
- MTP attention partial; grid [4,85,1]; calls 72; 0.035400 ms/round; `attention_split_fine_bf16_v2`
- MTP attention preparation/gate; grid [4,1,1]; calls 316; 0.002486 ms/round; `attention_kv_append`
- MTP attention preparation/gate; grid [8,1,1]; calls 25; 0.000207 ms/round; `attention_kv_append`
- MTP attention preparation/gate; grid [12,1,1]; calls 25; 0.000206 ms/round; `attention_kv_append`
- MTP attention preparation/gate; grid [16,1,1]; calls 6; 0.000050 ms/round; `attention_kv_append`
- MTP attention preparation/gate; grid [20,1,1]; calls 16; 0.000138 ms/round; `attention_kv_append`
- MTP attention preparation/gate; grid [4,1,1]; calls 316; 0.005563 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [8,1,1]; calls 25; 0.000448 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [12,1,1]; calls 25; 0.000450 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [16,1,1]; calls 6; 0.000109 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [20,1,1]; calls 16; 0.000299 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [24,1,1]; calls 316; 0.006818 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [48,1,1]; calls 25; 0.000542 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [72,1,1]; calls 25; 0.000539 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [96,1,1]; calls 6; 0.000128 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [120,1,1]; calls 16; 0.000355 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [24,1,1]; calls 316; 0.002250 ms/round; `native_mtp_attention_gate`
- MTP attention preparation/gate; grid [48,1,1]; calls 25; 0.000228 ms/round; `native_mtp_attention_gate`
- MTP attention preparation/gate; grid [72,1,1]; calls 25; 0.000227 ms/round; `native_mtp_attention_gate`
- MTP attention preparation/gate; grid [96,1,1]; calls 6; 0.000055 ms/round; `native_mtp_attention_gate`
- MTP attention preparation/gate; grid [120,1,1]; calls 16; 0.000147 ms/round; `native_mtp_attention_gate`
- MTP embedding / concat / split; grid [1,1,1]; calls 316; 0.030125 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [2,1,1]; calls 25; 0.002724 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [3,1,1]; calls 25; 0.002776 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [4,1,1]; calls 6; 0.000670 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [5,1,1]; calls 16; 0.001548 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [40,1,1]; calls 316; 0.002598 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [80,1,1]; calls 25; 0.000229 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [120,1,1]; calls 25; 0.000225 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [160,1,1]; calls 6; 0.000055 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [200,1,1]; calls 16; 0.000146 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [4,1,1]; calls 632; 0.003844 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [8,1,1]; calls 50; 0.000313 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [12,1,1]; calls 50; 0.000313 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [16,1,1]; calls 12; 0.000077 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [20,1,1]; calls 32; 0.000245 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [48,1,1]; calls 316; 0.002317 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [96,1,1]; calls 25; 0.000234 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [144,1,1]; calls 25; 0.000236 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [192,1,1]; calls 6; 0.000059 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [240,1,1]; calls 16; 0.000141 ms/round; `native_mtp_gather_columns`
- MTP norms / residual / SwiGLU; grid [1,1,1]; calls 1290; 0.148269 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [2,1,1]; calls 125; 0.018311 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [3,1,1]; calls 125; 0.018156 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [4,1,1]; calls 30; 0.004330 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [5,1,1]; calls 80; 0.008847 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [68,1,1]; calls 316; 0.002654 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [136,1,1]; calls 25; 0.000230 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [204,1,1]; calls 25; 0.000232 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [272,1,1]; calls 6; 0.000058 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [340,1,1]; calls 16; 0.000160 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [20,1,1]; calls 316; 0.003298 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [40,1,1]; calls 25; 0.000266 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [60,1,1]; calls 25; 0.000269 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [80,1,1]; calls 6; 0.000065 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [100,1,1]; calls 16; 0.000173 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [1,1,1]; calls 316; 0.048484 ms/round; `residual_norm_bf16`
- MTP norms / residual / SwiGLU; grid [2,1,1]; calls 25; 0.002980 ms/round; `residual_norm_bf16`
- MTP norms / residual / SwiGLU; grid [3,1,1]; calls 25; 0.003037 ms/round; `residual_norm_bf16`
- MTP norms / residual / SwiGLU; grid [4,1,1]; calls 6; 0.000767 ms/round; `residual_norm_bf16`
- MTP norms / residual / SwiGLU; grid [5,1,1]; calls 16; 0.002432 ms/round; `residual_norm_bf16`
- MTP projections FC; grid [320,1,1]; calls 316; 0.132626 ms/round; `native_mtp_q8_sliced_k_fc_c4`
- MTP projections FC; grid [320,1,1]; calls 72; 0.028836 ms/round; `native_mtp_q8_sliced_k_fc_c8`
- MTP projections QKV / teacher KV; grid [896,1,1]; calls 316; 0.184005 ms/round; `native_mtp_q8_projection_qkv_c4`
- MTP projections QKV / teacher KV; grid [896,1,1]; calls 72; 0.037806 ms/round; `native_mtp_q8_projection_qkv_c8`
- MTP projections down; grid [320,1,1]; calls 316; 0.208872 ms/round; `native_mtp_q8_projection_mlp_down_c4`
- MTP projections down; grid [320,1,1]; calls 72; 0.043503 ms/round; `native_mtp_q8_projection_mlp_down_c8`
- MTP projections gate/up; grid [2176,1,1]; calls 316; 0.383818 ms/round; `native_mtp_q8_projection_mlp_c4`
- MTP projections gate/up; grid [2176,1,1]; calls 72; 0.090792 ms/round; `native_mtp_q8_projection_mlp_c8`
- MTP projections output; grid [320,1,1]; calls 316; 0.077507 ms/round; `native_mtp_q8_projection_attention_output_c4`
- MTP projections output; grid [320,1,1]; calls 72; 0.017082 ms/round; `native_mtp_q8_projection_attention_output_c8`
- MTP proposal head; grid [32768,1,1]; calls 388; 0.859460 ms/round; `native_mtp_q4_head_gemv`
- MTP sampling / remap; grid [1,1,1]; calls 388; 0.003623 ms/round; `greedy_bf16_finish`
- MTP sampling / remap; grid [128,1,1]; calls 388; 0.015975 ms/round; `greedy_bf16_tiles`
- Target LM head; grid [15520,1,1]; calls 98; 0.756447 ms/round; `fp8_a16_head_mma_rows`
- Target embedding / entry norm; grid [2,1,1]; calls 1; 0.000015 ms/round; `embedding_norm_bf16_v2`
- Target embedding / entry norm; grid [4,1,1]; calls 1; 0.000015 ms/round; `embedding_norm_bf16_v2`
- Target embedding / entry norm; grid [5,1,1]; calls 96; 0.001710 ms/round; `embedding_norm_bf16_v2`
- Target embedding / entry norm; grid [2,1,1]; calls 1; 0.000095 ms/round; `fp8_embedding_gather`
- Target embedding / entry norm; grid [4,1,1]; calls 1; 0.000095 ms/round; `fp8_embedding_gather`
- Target embedding / entry norm; grid [5,1,1]; calls 96; 0.009262 ms/round; `fp8_embedding_gather`
- Target final norm; grid [2,1,1]; calls 1; 0.000015 ms/round; `embedding_norm_bf16_v2`
- Target final norm; grid [4,1,1]; calls 1; 0.000015 ms/round; `embedding_norm_bf16_v2`
- Target final norm; grid [5,1,1]; calls 96; 0.001445 ms/round; `embedding_norm_bf16_v2`
- Target sampling / accept; grid [1,1,1]; calls 486; 0.004180 ms/round; `greedy_bf16_finish`
- Target sampling / accept; grid [243,1,1]; calls 486; 0.018355 ms/round; `greedy_bf16_tiles`
- Verify input / proposal control; grid [1,1,1]; calls 290; 0.003620 ms/round; `native_mtp_proposal_token`

#### ninfer

- Attention QK norm / RoPE / KV write; grid [5,1,1]; calls 1440; 0.019292 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- Attention QK norm / RoPE / KV write; grid [30,1,1]; calls 1440; 0.020428 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- Attention QK norm / RoPE / KV write; grid [5,1,1]; calls 1440; 0.029265 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)24, (int)4>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- Attention QKV projections; grid [896,1,1]; calls 1440; 0.747526 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)4, (int)16, (int)2, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)1>, (int)5120, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16SegmentedOutput<(int)6144, (int)1024, (int)6144, (int)1024>, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- Attention input norm; grid [5,1,1]; calls 1440; 0.024046 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- Attention merge; grid [24,1,5]; calls 1440; 0.089608 ms/round; `void ninfer::ops::detail::bf16_kv_merge_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Bf16KvMergeSchedule<(int)256, (int)256>, (bool)0, (bool)1>(const float *, const float *, const float *, const int *, const int *, int, int, ninfer::ops::detail::Bf16KvPartition, __nv_bfloat16 *)`
- Attention output gate; grid [15,1,1]; calls 1440; 0.023063 ms/round; `ninfer::ops::<unnamed>::sigmoid_mul_bf16x8_kernel(const ninfer::ops::common::Bf16PairPack<(int)4> *, ninfer::ops::common::Bf16PairPack<(int)4> *, long)`
- Attention output projection/residual; grid [320,1,1]; calls 1440; 0.356652 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)8, (int)16, (int)2, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)2>, (int)6144, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- Attention partial / fused append; grid [4,85,1]; calls 1440; 0.477799 ms/round; `void ninfer::ops::detail::bf16_kv_grouped_mma_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Bf16KvGroupedMmaSchedule<(int)32, (int)32, (int)1, (int)2, (int)0>, (bool)0, (bool)1, ninfer::ops::detail::CausalAppendInput>(const __nv_bfloat16 *, T5, const int *, ninfer::ops::detail::Bf16KvCacheView<T5::writes_cache>::Key *, ninfer::ops::detail::Bf16KvCacheView<T5::writes_cache>::Value *, const long *, const int *, const int *, int, int, float, ninfer::ops::detail::Bf16KvPartition, ninfer::ops::detail::CausalPartialView)`
- GDN QKV/Z projections; grid [1024,1,1]; calls 4320; 2.533995 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)4, (int)16, (int)7, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)1>, (int)5120, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16SegmentedOutput<(int)10240, (int)6144>, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- GDN accepted-state fold; grid [48,1,384]; calls 90; 0.166410 ms/round; `void ninfer::ops::detail::gated_delta_net::recurrent_fold_kernel<ninfer::ops::detail::gated_delta_net::FoldGeometry<(int)48, (int)16, (int)48, (int)10240>, ninfer::ops::detail::gated_delta_net::GdnReplayFoldKernelRows>(ninfer::ops::detail::gated_delta_net::FoldAccess<T1, T2>)`
- GDN convolution; grid [40,1,1]; calls 4320; 0.131953 ms/round; `void ninfer::ops::detail::<unnamed>::gdn_projected_conv_kernel<(int)10240, (int)2048, (int)2048, (int)6144, (int)0, ninfer::ops::detail::NoHistoryPublish>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, const long *, __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, int, T6)`
- GDN norm + A/B projection + control; grid [48,3,1]; calls 4320; 0.183298 ms/round; `void ninfer::ops::detail::gdn_control::norm_simt_kernel<(int)2, (int)512>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const float *, const float *, __nv_bfloat16 *, float *, float *, int, float)`
- GDN output gating/norm; grid [60,1,1]; calls 4320; 0.061445 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_d128_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)2, (int)128>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, long, float)`
- GDN output projection/residual; grid [320,1,1]; calls 4320; 1.064847 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)8, (int)16, (int)2, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)2>, (int)6144, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- GDN recurrence; grid [48,1,8]; calls 4320; 0.344140 ms/round; `void ninfer::ops::detail::gated_delta_net::recurrent_record_kernel<(bool)1>(ninfer::ops::detail::gated_delta_net::RecordAccess<T1>)`
- MLP FP8 down/residual; grid [320,1,1]; calls 720; 0.452534 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)8, (int)8, (int)2, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)2>, (int)17408, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- MLP FP8 gate/up/SwiGLU; grid [544,1,1]; calls 720; 0.907529 ms/round; `void ninfer::ops::detail::fp8_a8_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A8MmaSchedule<(int)16, (int)64, (int)128, (int)1, (int)2, (int)2, (int)4, (ninfer::ops::Cache)1, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8MmaFragmentPipeline)1, (ninfer::ops::detail::Fp8MmaRaster)1, (int)1>, (int)5120, (int)0, (bool)0>, (bool)0, ninfer::ops::detail::SwiGluTokenMajorMmaEpilogue, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::SwiGluTokenMajorMmaRows<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A8MmaSchedule<(int)16, (int)64, (int)128, (int)1, (int)2, (int)2, (int)4, (ninfer::ops::Cache)1, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8MmaFragmentPipeline)1, (ninfer::ops::detail::Fp8MmaRaster)1, (int)1>, (int)5120, (int)0, (bool)0>>>(ninfer::ops::detail::Fp8A8Operands, T4, T3, T5, int, int)`
- MLP NVFP4 down/residual; grid [640,1,1]; calls 5040; 2.097927 ms/round; `void ninfer::ops::detail::nvfp4_a16_simt_kernel<ninfer::ops::detail::Nvfp4ScheduleInstance<ninfer::ops::detail::Nvfp4A16SimtSchedule<(int)4, (int)1, (int)2, (int)16, (int)5, (int)1, (ninfer::ops::detail::Nvfp4SimtActivationAccess)1, (ninfer::ops::detail::Nvfp4ScaleAccess)1, (ninfer::ops::detail::Nvfp4CodeCache)0, (int)1, (ninfer::ops::detail::Nvfp4SimtBlockOrder)0, (int)1>, (int)17408, (int)5, (bool)1>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::Nvfp4IdentityRows>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, float, T2, T3, T4, int, int)`
- MLP NVFP4 gate/up/SwiGLU; grid [272,1,1]; calls 5040; 3.603882 ms/round; `void ninfer::ops::detail::nvfp4_a4_mma_kernel<ninfer::ops::detail::Nvfp4ScheduleInstance<ninfer::ops::detail::Nvfp4A4MmaSchedule<(int)32, (int)128, (int)256, (int)2, (int)4, (int)2, (int)1, (ninfer::ops::Cache)1, (ninfer::ops::Cache)1>, (int)5120, (int)0, (bool)0>, (bool)0, ninfer::ops::detail::SwiGluTokenMajorMmaEpilogue, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::SwiGluTokenMajorMmaRows<ninfer::ops::detail::Nvfp4ScheduleInstance<ninfer::ops::detail::Nvfp4A4MmaSchedule<(int)32, (int)128, (int)256, (int)2, (int)4, (int)2, (int)1, (ninfer::ops::Cache)1, (ninfer::ops::Cache)1>, (int)5120, (int)0, (bool)0>>>(const unsigned char *, const unsigned char *, const unsigned char *, const unsigned char *, int, int, float, T4, T3, T5, int, int)`
- MLP norm; grid [5,1,1]; calls 5760; 0.096818 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MLP quantize; grid [5,1,1]; calls 720; 0.011030 ms/round; `void ninfer::ops::detail::<unnamed>::fp8_a8_quantize_kernel<ninfer::ops::detail::Fp8ActivationGeometry<(int)5120>, (int)256>(const __nv_bfloat16 *, unsigned char *, float *)`
- MLP quantize; grid [7,1,1]; calls 5040; 0.087147 ms/round; `void ninfer::ops::detail::nvfp4_a4_quantize_kernel<ninfer::ops::detail::Nvfp4ActivationGeometry<(int)5120>, (int)256, (ninfer::ops::detail::Nvfp4ScaleLayout)0, __nv_bfloat16>(const T4 *, unsigned char *, unsigned char *, int, int, float)`
- MTP attention merge; grid [24,1,1]; calls 360; 0.021628 ms/round; `void ninfer::ops::detail::bf16_kv_merge_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Bf16KvMergeSchedule<(int)256, (int)256>, (bool)0, (bool)1>(const float *, const float *, const float *, const int *, const int *, int, int, ninfer::ops::detail::Bf16KvPartition, __nv_bfloat16 *)`
- MTP attention partial; grid [4,85,1]; calls 360; 0.103878 ms/round; `void ninfer::ops::detail::bf16_kv_grouped_mma_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Bf16KvGroupedMmaSchedule<(int)16, (int)32, (int)2, (int)2, (int)1>, (bool)0, (bool)1, ninfer::ops::detail::CausalAppendInput>(const __nv_bfloat16 *, T5, const int *, ninfer::ops::detail::Bf16KvCacheView<T5::writes_cache>::Key *, ninfer::ops::detail::Bf16KvCacheView<T5::writes_cache>::Value *, const long *, const int *, const int *, int, int, float, ninfer::ops::detail::Bf16KvPartition, ninfer::ops::detail::CausalPartialView)`
- MTP attention preparation/gate; grid [3,1,1]; calls 360; 0.005659 ms/round; `ninfer::ops::<unnamed>::sigmoid_mul_bf16x8_kernel(const ninfer::ops::common::Bf16PairPack<(int)4> *, ninfer::ops::common::Bf16PairPack<(int)4> *, long)`
- MTP attention preparation/gate; grid [1,1,1]; calls 21; 0.000447 ms/round; `void ninfer::ops::detail::kv::write_bf16_kernel<ninfer::ops::detail::kv::D256Geometry<(int)4>, ninfer::ops::detail::kv::BatchMetadata<(bool)1>, (bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, T2, __nv_bfloat16 *, __half *, int)`
- MTP attention preparation/gate; grid [2,1,1]; calls 20; 0.000419 ms/round; `void ninfer::ops::detail::kv::write_bf16_kernel<ninfer::ops::detail::kv::D256Geometry<(int)4>, ninfer::ops::detail::kv::BatchMetadata<(bool)1>, (bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, T2, __nv_bfloat16 *, __half *, int)`
- MTP attention preparation/gate; grid [3,1,1]; calls 12; 0.000260 ms/round; `void ninfer::ops::detail::kv::write_bf16_kernel<ninfer::ops::detail::kv::D256Geometry<(int)4>, ninfer::ops::detail::kv::BatchMetadata<(bool)1>, (bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, T2, __nv_bfloat16 *, __half *, int)`
- MTP attention preparation/gate; grid [4,1,1]; calls 17; 0.000358 ms/round; `void ninfer::ops::detail::kv::write_bf16_kernel<ninfer::ops::detail::kv::D256Geometry<(int)4>, ninfer::ops::detail::kv::BatchMetadata<(bool)1>, (bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, T2, __nv_bfloat16 *, __half *, int)`
- MTP attention preparation/gate; grid [1,1,1]; calls 381; 0.005275 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [2,1,1]; calls 20; 0.000276 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [3,1,1]; calls 12; 0.000163 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [4,1,1]; calls 17; 0.000254 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [6,1,1]; calls 360; 0.005105 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [1,1,1]; calls 360; 0.007368 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)24, (int)4>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP attention preparation/gate; grid [1,1,1]; calls 21; 0.000381 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)4, (int)0>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP attention preparation/gate; grid [2,1,1]; calls 20; 0.000360 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)4, (int)0>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP attention preparation/gate; grid [3,1,1]; calls 12; 0.000217 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)4, (int)0>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP attention preparation/gate; grid [4,1,1]; calls 17; 0.000309 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)4, (int)0>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP embedding / concat / split; grid [20,1,1]; calls 381; 0.004582 ms/round; `ninfer::ops::<unnamed>::concat_bf16_features_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [20,2,1]; calls 20; 0.000235 ms/round; `ninfer::ops::<unnamed>::concat_bf16_features_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [20,3,1]; calls 12; 0.000147 ms/round; `ninfer::ops::<unnamed>::concat_bf16_features_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [20,4,1]; calls 17; 0.000201 ms/round; `ninfer::ops::<unnamed>::concat_bf16_features_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [56,1,1]; calls 360; 0.003942 ms/round; `ninfer::ops::<unnamed>::split_bf16_features_kernel(const __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [10,1,1]; calls 381; 0.005657 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- MTP embedding / concat / split; grid [20,1,1]; calls 20; 0.000332 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- MTP embedding / concat / split; grid [30,1,1]; calls 12; 0.000202 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- MTP embedding / concat / split; grid [40,1,1]; calls 17; 0.000290 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- MTP norms / residual / SwiGLU; grid [3,1,1]; calls 720; 0.011410 ms/round; `ninfer::ops::<unnamed>::residual_add_bf16x8_kernel(const ninfer::ops::common::Bf16PairPack<(int)4> *, ninfer::ops::common::Bf16PairPack<(int)4> *, long)`
- MTP norms / residual / SwiGLU; grid [17,1,1]; calls 360; 0.006250 ms/round; `ninfer::ops::<unnamed>::silu_mul_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, long)`
- MTP norms / residual / SwiGLU; grid [1,1,1]; calls 1863; 0.029218 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP norms / residual / SwiGLU; grid [2,1,1]; calls 60; 0.001000 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP norms / residual / SwiGLU; grid [3,1,1]; calls 36; 0.000596 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP norms / residual / SwiGLU; grid [4,1,1]; calls 51; 0.000862 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP projections FC; grid [320,1,1]; calls 430; 0.170650 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)8, (int)1, (int)2, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)2, (int)10240, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP projections QKV / teacher KV; grid [128,1,1]; calls 106; 0.008270 ms/round; `void ninfer::ops::detail::q8_a16_simt_kernel<ninfer::ops::detail::Q8A16SimtSchedule<(int)8, (int)4, (int)1, (int)32, (int)2, (ninfer::ops::Cache)1, (int)1, (bool)0>, (bool)0, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, (bool)0, (bool)0>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, T4, T5, int, int, int, int, int)`
- MTP projections QKV / teacher KV; grid [128,1,1]; calls 34; 0.002782 ms/round; `void ninfer::ops::detail::q8_a16_simt_kernel<ninfer::ops::detail::Q8A16SimtSchedule<(int)8, (int)4, (int)1, (int)32, (int)2, (ninfer::ops::Cache)1, (int)1, (bool)0>, (bool)1, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, (bool)0, (bool)0>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, T4, T5, int, int, int, int, int)`
- MTP projections QKV / teacher KV; grid [896,1,1]; calls 360; 0.196063 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)8, (int)1, (int)3, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)2, (int)5120, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP projections down; grid [320,1,1]; calls 360; 0.236522 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)8, (int)1, (int)2, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)2, (int)17408, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP projections gate/up; grid [2176,1,1]; calls 360; 0.465847 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)4, (int)1, (int)2, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)1, (int)5120, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP projections output; grid [320,1,1]; calls 360; 0.090611 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)8, (int)1, (int)2, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)2, (int)6144, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP proposal head; grid [32768,1,1]; calls 360; 0.853942 ms/round; `void ninfer::ops::detail::q4_a16_gemv_kernel<ninfer::ops::detail::Q4A16GemvSchedule<(int)4, (int)1, (int)16, (int)1, (ninfer::ops::detail::Q4GemvActivationAccess)0, (ninfer::ops::detail::Q4GemvLaneMapping)1, (ninfer::ops::detail::Q4GemvDecodeMode)1, (ninfer::ops::detail::Q4GemvCodeTransfer)1, (ninfer::ops::detail::Q4GemvScaleAccess)1, (ninfer::ops::Cache)0, (int)0, (int)1>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, (bool)0, (bool)0>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, T2, T3, int, int, int)`
- MTP sampling / remap; grid [1,1,1]; calls 360; 0.004958 ms/round; `ninfer::ops::<unnamed>::remap_ids_inplace_kernel(int *, int, const int *, int)`
- MTP sampling / remap; grid [256,1,1]; calls 360; 0.009716 ms/round; `void ninfer::ops::<unnamed>::argmax_tiled_atomic_kernel<(int)512, (int)1>(const __nv_bfloat16 *, int *, int, int)`
- Target LM head; grid [15520,1,1]; calls 90; 0.752130 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)16, (int)8, (int)1, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)0, (int)1>, (int)5120, (int)8, (bool)0>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- Target embedding / entry norm; grid [50,1,1]; calls 90; 0.001486 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- Target final norm; grid [5,1,1]; calls 90; 0.001496 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- Target sampling / accept; grid [485,5,1]; calls 90; 0.007391 ms/round; `void ninfer::ops::<unnamed>::argmax_tiled_atomic_kernel<(int)512, (int)1>(const __nv_bfloat16 *, int *, int, int)`
- Target sampling / accept; grid [20,5,1]; calls 90; 0.002154 ms/round; `void ninfer::ops::sampling_detail::speculative_sampling_group_finalize_kernel<ninfer::ops::sampling_detail::TopKSchedule<(int)256, (int)2, (int)256, (int)2, (int)25>, (bool)0>(const int *, const int *, const int *, const float *, const int *, int *, int *, int *, int *, int *, const ninfer::ops::SamplingConfig *, int, int, int, int, ninfer::ops::sampling_detail::Workspace, unsigned long)`
- Target sampling / accept; grid [485,5,1]; calls 90; 0.002223 ms/round; `void ninfer::ops::sampling_detail::speculative_sampling_partial_topk_kernel<ninfer::ops::sampling_detail::TopKSchedule<(int)256, (int)2, (int)256, (int)2, (int)25>>(const __nv_bfloat16 *, const int *, const int *, const ninfer::ops::SamplingConfig *, int, int, int, int, ninfer::ops::sampling_detail::Workspace, unsigned long)`
- Verify input / proposal control; grid [1,1,1]; calls 90; 0.001386 ms/round; `ninfer::ops::<unnamed>::prepare_verify_inputs_kernel(const int *, const int *, const int *, const int *, int *, int *, int)`

Unmapped kernels: none. Fusion prevents splitting elapsed time within a kernel; zero rows mean fused or absent work, not zero arithmetic cost.

## FP8 KV

- ours: 89 rounds, window [62892669629, 64417107500], 72906 kernels, accepted=166, report drafted=355, executed Q4 proposals=355.
- ninfer: 82 rounds, window [7324610769, 8683036836], 66009 kernels, accepted=173, report drafted=325, executed Q4 proposals=328.

| Role | Ours calls total / per round | Ours ms/round | NInfer calls total / per round | NInfer ms/round | Delta ours - NInfer |
| --- | --- | --- | --- | --- | --- |
| Target embedding / entry norm | 178 / 2.000 | 0.011237 | 82 / 1.000 | 0.001495 | +0.009742 |
| GDN norm + A/B projection + control | 4272 / 48.000 | 0.171640 | 3936 / 48.000 | 0.182909 | -0.011270 |
| GDN quantize | 0 / 0.000 | 0.000000 | 0 / 0.000 | 0.000000 | +0.000000 |
| GDN QKV/Z projections | 4320 / 48.539 | 2.585666 | 3936 / 48.000 | 2.538721 | +0.046945 |
| GDN convolution | 4272 / 48.000 | 0.064710 | 3936 / 48.000 | 0.132407 | -0.067697 |
| GDN QK prepare | 4272 / 48.000 | 0.054498 | 0 / 0.000 | 0.000000 | +0.054498 |
| GDN recurrence | 4272 / 48.000 | 0.383211 | 3936 / 48.000 | 0.345577 | +0.037634 |
| GDN output gating/norm | 4272 / 48.000 | 0.045011 | 3936 / 48.000 | 0.061512 | -0.016500 |
| GDN output projection/residual | 4272 / 48.000 | 0.980171 | 3936 / 48.000 | 1.064814 | -0.084644 |
| Attention input norm | 1424 / 16.000 | 0.025096 | 1312 / 16.000 | 0.024043 | +0.001053 |
| Attention quantize | 0 / 0.000 | 0.000000 | 0 / 0.000 | 0.000000 | +0.000000 |
| Attention QKV projections | 2864 / 32.180 | 0.773525 | 1312 / 16.000 | 0.747274 | +0.026251 |
| Attention QK norm / RoPE / KV write | 4272 / 48.000 | 0.076663 | 3936 / 48.000 | 0.068942 | +0.007721 |
| Attention partial / fused append | 1424 / 16.000 | 0.388896 | 1312 / 16.000 | 0.333366 | +0.055530 |
| Attention merge | 1424 / 16.000 | 0.044007 | 1312 / 16.000 | 0.064401 | -0.020394 |
| Attention output gate | 1424 / 16.000 | 0.011899 | 1312 / 16.000 | 0.023111 | -0.011212 |
| Attention output projection/residual | 1424 / 16.000 | 0.327595 | 1312 / 16.000 | 0.354471 | -0.026876 |
| MLP norm | 5696 / 64.000 | 0.167703 | 5248 / 64.000 | 0.096878 | +0.070826 |
| MLP quantize | 0 / 0.000 | 0.000000 | 5248 / 64.000 | 0.098065 | -0.098065 |
| MLP NVFP4 gate/up/SwiGLU | 4984 / 56.000 | 3.660195 | 4592 / 56.000 | 3.592041 | +0.068154 |
| MLP NVFP4 down/residual | 4984 / 56.000 | 2.095789 | 4592 / 56.000 | 2.086070 | +0.009719 |
| MLP FP8 gate/up/SwiGLU | 712 / 8.000 | 0.900000 | 656 / 8.000 | 0.903703 | -0.003703 |
| MLP FP8 down/residual | 1424 / 16.000 | 0.448254 | 656 / 8.000 | 0.450940 | -0.002685 |
| Target final norm | 89 / 1.000 | 0.001532 | 82 / 1.000 | 0.001498 | +0.000034 |
| Target LM head | 89 / 1.000 | 0.756421 | 82 / 1.000 | 0.752231 | +0.004190 |
| Target sampling / accept | 888 / 9.978 | 0.022785 | 246 / 3.000 | 0.011836 | +0.010949 |
| GDN accepted-state fold | 69 / 0.775 | 0.162158 | 82 / 1.000 | 0.167214 | -0.005057 |
| MTP projections FC | 355 / 3.989 | 0.162230 | 395 / 4.817 | 0.171662 | -0.009432 |
| MTP projections QKV / teacher KV | 355 / 3.989 | 0.223183 | 462 / 5.634 | 0.207713 | +0.015469 |
| MTP projections output | 355 / 3.989 | 0.095475 | 328 / 4.000 | 0.090758 | +0.004717 |
| MTP projections gate/up | 355 / 3.989 | 0.486315 | 328 / 4.000 | 0.465797 | +0.020518 |
| MTP projections down | 355 / 3.989 | 0.254851 | 328 / 4.000 | 0.236540 | +0.018310 |
| MTP attention partial | 355 / 3.989 | 0.099026 | 328 / 4.000 | 0.058879 | +0.040146 |
| MTP attention merge | 355 / 3.989 | 0.061616 | 328 / 4.000 | 0.021555 | +0.040061 |
| MTP attention preparation/gate | 1420 / 15.955 | 0.024031 | 1513 / 18.451 | 0.027656 | -0.003625 |
| MTP proposal head | 355 / 3.989 | 0.866630 | 328 / 4.000 | 0.858386 | +0.008243 |
| MTP sampling / remap | 710 / 7.978 | 0.019681 | 656 / 8.000 | 0.014644 | +0.005038 |
| MTP norms / residual / SwiGLU | 2574 / 28.921 | 0.262671 | 2825 / 34.451 | 0.049936 | +0.212735 |
| MTP embedding / concat / split | 1775 / 19.944 | 0.049431 | 1118 / 13.634 | 0.015667 | +0.033764 |
| Verify input / proposal control | 266 / 2.989 | 0.003663 | 82 / 1.000 | 0.001404 | +0.002260 |
| UNMAPPED | 0 / 0.000 | 0.000000 | 0 / 0.000 | 0.000000 | +0.000000 |

| Accounting ms/round | Ours | NInfer | Delta |
| --- | --- | --- | --- |
| Kernel SUM | 16.767466 | 16.324117 | +0.443349 |
| Kernel UNION | 16.717928 | 16.309967 | +0.407961 |
| Matched GPU-window span | 17.128515 | 16.566172 | +0.562344 |
| Span minus kernel UNION | 0.410588 | 0.256204 | +0.154383 |
| Kernel + copy + memset UNION | 16.749940 | 16.330470 | +0.419471 |
| Span minus all GPU activity UNION | 0.378575 | 0.235702 | +0.142873 |
| Report decode wall | 17.128479 | 16.539885 | +0.588594 |
| Report wall minus kernel UNION | 0.410551 | 0.229918 | +0.180633 |

ours misc: 4242 copies, 0.032968 ms/round SUM; 0 memsets, 0.000000 ms/round SUM.

ninfer misc: 2612 copies, 0.018693 ms/round SUM; 493 memsets, 0.001810 ms/round SUM.

| Rank | Role | Delta ms/round |
| --- | --- | --- |
| 1 | MTP norms / residual / SwiGLU | +0.212735 |
| 2 | MLP norm | +0.070826 |
| 3 | MLP NVFP4 gate/up/SwiGLU | +0.068154 |
| 4 | Attention partial / fused append | +0.055530 |
| 5 | GDN QK prepare | +0.054498 |
| 6 | GDN QKV/Z projections | +0.046945 |
| 7 | MTP attention partial | +0.040146 |
| 8 | MTP attention merge | +0.040061 |
| 9 | GDN recurrence | +0.037634 |
| 10 | MTP embedding / concat / split | +0.033764 |
| 11 | Attention QKV projections | +0.026251 |
| 12 | MTP projections gate/up | +0.020518 |
| 13 | MTP projections down | +0.018310 |
| 14 | MTP projections QKV / teacher KV | +0.015469 |
| 15 | Target sampling / accept | +0.010949 |
| 16 | Target embedding / entry norm | +0.009742 |
| 17 | MLP NVFP4 down/residual | +0.009719 |
| 18 | MTP proposal head | +0.008243 |
| 19 | Attention QK norm / RoPE / KV write | +0.007721 |
| 20 | MTP sampling / remap | +0.005038 |
| 21 | MTP projections output | +0.004717 |
| 22 | Target LM head | +0.004190 |
| 23 | Verify input / proposal control | +0.002260 |
| 24 | Attention input norm | +0.001053 |
| 25 | Target final norm | +0.000034 |
| 26 | GDN quantize | +0.000000 |
| 27 | Attention quantize | +0.000000 |
| 28 | UNMAPPED | +0.000000 |
| 29 | MLP FP8 down/residual | -0.002685 |
| 30 | MTP attention preparation/gate | -0.003625 |
| 31 | MLP FP8 gate/up/SwiGLU | -0.003703 |
| 32 | GDN accepted-state fold | -0.005057 |
| 33 | MTP projections FC | -0.009432 |
| 34 | Attention output gate | -0.011212 |
| 35 | GDN norm + A/B projection + control | -0.011270 |
| 36 | GDN output gating/norm | -0.016500 |
| 37 | Attention merge | -0.020394 |
| 38 | Attention output projection/residual | -0.026876 |
| 39 | GDN convolution | -0.067697 |
| 40 | GDN output projection/residual | -0.084644 |
| 41 | MLP quantize | -0.098065 |

### Exact kernel inventory

Every selected kernel is counted once. Signatures below are untruncated; grids distinguish fused matrices and row counts.

#### ours

- Attention QK norm / RoPE / KV write; grid [32,1,1]; calls 16; 0.000223 ms/round; `attention_kv_append_fp8_hadamard_position`
- Attention QK norm / RoPE / KV write; grid [40,1,1]; calls 1408; 0.019794 ms/round; `attention_kv_append_fp8_hadamard_position`
- Attention QK norm / RoPE / KV write; grid [16,1,1]; calls 16; 0.000288 ms/round; `attention_qk_prepare_position`
- Attention QK norm / RoPE / KV write; grid [20,1,1]; calls 1408; 0.025276 ms/round; `attention_qk_prepare_position`
- Attention QK norm / RoPE / KV write; grid [96,1,1]; calls 16; 0.000353 ms/round; `attention_qk_prepare_position`
- Attention QK norm / RoPE / KV write; grid [120,1,1]; calls 1408; 0.030730 ms/round; `attention_qk_prepare_position`
- Attention QKV projections; grid [64,1,1]; calls 32; 0.003362 ms/round; `fp8_a16_simt_r2v16s_t4`
- Attention QKV projections; grid [768,1,1]; calls 16; 0.008027 ms/round; `fp8_a16_simt_r2v16s_t4`
- Attention QKV projections; grid [768,1,1]; calls 1408; 0.622198 ms/round; `fp8_a16_small_t_w16s1`
- Attention QKV projections; grid [128,1,1]; calls 1408; 0.139937 ms/round; `fp8_a16_small_t_w16s1_pair`
- Attention input norm; grid [4,1,1]; calls 16; 0.000273 ms/round; `embedding_norm_bf16_v2`
- Attention input norm; grid [5,1,1]; calls 1408; 0.024823 ms/round; `embedding_norm_bf16_v2`
- Attention merge; grid [96,1,1]; calls 16; 0.000484 ms/round; `fp8_kv_verify_v2_merge`
- Attention merge; grid [120,1,1]; calls 1408; 0.043523 ms/round; `fp8_kv_verify_v2_merge`
- Attention output gate; grid [96,1,1]; calls 16; 0.000134 ms/round; `attention_gate_bf16`
- Attention output gate; grid [120,1,1]; calls 1408; 0.011766 ms/round; `attention_gate_bf16`
- Attention output projection/residual; grid [640,1,1]; calls 16; 0.003781 ms/round; `fp8_a16_simt_r1v16p_t4`
- Attention output projection/residual; grid [320,1,1]; calls 1408; 0.323814 ms/round; `fp8_a16_small_t_w8s2`
- Attention partial / fused append; grid [4,42,1]; calls 1424; 0.388896 ms/round; `fp8_kv_verify_v2_kernel_position`
- GDN QK prepare; grid [64,1,1]; calls 48; 0.000611 ms/round; `gdn_qk_norm`
- GDN QK prepare; grid [80,1,1]; calls 4224; 0.053887 ms/round; `gdn_qk_norm`
- GDN QKV/Z projections; grid [384,1,1]; calls 48; 0.011650 ms/round; `fp8_a16_simt_r2v16s_t4`
- GDN QKV/Z projections; grid [640,1,1]; calls 48; 0.018283 ms/round; `fp8_a16_simt_r2v16s_t4`
- GDN QKV/Z projections; grid [1024,1,1]; calls 4224; 2.555734 ms/round; `fp8_a16_small_t_w16s1_pair`
- GDN accepted-state fold; grid [48,48,1]; calls 69; 0.162158 ms/round; `gdn_fold_batched_fma`
- GDN convolution; grid [160,1,1]; calls 4272; 0.064710 ms/round; `gdn_verify_conv_v2`
- GDN norm + A/B projection + control; grid [48,4,1]; calls 48; 0.001801 ms/round; `gdn_norm_gating_ninfer`
- GDN norm + A/B projection + control; grid [48,5,1]; calls 4224; 0.169838 ms/round; `gdn_norm_gating_ninfer`
- GDN output gating/norm; grid [48,1,1]; calls 48; 0.000502 ms/round; `gdn_gated_rms_norm_ninfer`
- GDN output gating/norm; grid [60,1,1]; calls 4224; 0.044509 ms/round; `gdn_gated_rms_norm_ninfer`
- GDN output projection/residual; grid [640,1,1]; calls 48; 0.011343 ms/round; `fp8_a16_simt_r1v16p_t4`
- GDN output projection/residual; grid [320,1,1]; calls 4224; 0.968828 ms/round; `fp8_a16_small_t_w8s2`
- GDN recurrence; grid [48,1,8]; calls 4272; 0.383211 ms/round; `gdn_recurrent_ninfer_record_v2`
- MLP FP8 down/residual; grid [640,1,1]; calls 8; 0.005157 ms/round; `fp8_a16_simt_r1v16p_t4`
- MLP FP8 down/residual; grid [320,1,1]; calls 704; 0.436269 ms/round; `fp8_a16_small_t_w8s2`
- MLP FP8 down/residual; grid [80,1,1]; calls 8; 0.000076 ms/round; `residual_add_bf16`
- MLP FP8 down/residual; grid [100,1,1]; calls 704; 0.006752 ms/round; `residual_add_bf16`
- MLP FP8 gate/up/SwiGLU; grid [2176,1,1]; calls 712; 0.900000 ms/round; `fp8_verify_swiglu_w4s1`
- MLP NVFP4 down/residual; grid [640,1,1]; calls 4984; 2.095789 ms/round; `nvfp4_verify_down_add_v2`
- MLP NVFP4 gate/up/SwiGLU; grid [2176,1,1]; calls 4984; 3.660195 ms/round; `nvfp4_swiglu_small_t_w8s2_ninfer_silu`
- MLP norm; grid [4,1,1]; calls 64; 0.001890 ms/round; `residual_norm_bf16_v2`
- MLP norm; grid [5,1,1]; calls 5632; 0.165813 ms/round; `residual_norm_bf16_v2`
- MTP attention merge; grid [24,1,1]; calls 281; 0.051577 ms/round; `attention_split_reduce_bf16`
- MTP attention merge; grid [48,1,1]; calls 27; 0.003668 ms/round; `attention_split_reduce_bf16`
- MTP attention merge; grid [72,1,1]; calls 21; 0.002858 ms/round; `attention_split_reduce_bf16`
- MTP attention merge; grid [96,1,1]; calls 7; 0.000947 ms/round; `attention_split_reduce_bf16`
- MTP attention merge; grid [120,1,1]; calls 19; 0.002564 ms/round; `attention_split_reduce_bf16`
- MTP attention partial; grid [4,85,1]; calls 281; 0.067142 ms/round; `fp8_kv_grouped_mma_decode`
- MTP attention partial; grid [4,85,1]; calls 74; 0.031883 ms/round; `fp8_kv_grouped_mma_kernel`
- MTP attention preparation/gate; grid [8,1,1]; calls 281; 0.004092 ms/round; `attention_kv_append_fp8_hadamard`
- MTP attention preparation/gate; grid [16,1,1]; calls 27; 0.000419 ms/round; `attention_kv_append_fp8_hadamard`
- MTP attention preparation/gate; grid [24,1,1]; calls 21; 0.000324 ms/round; `attention_kv_append_fp8_hadamard`
- MTP attention preparation/gate; grid [32,1,1]; calls 7; 0.000109 ms/round; `attention_kv_append_fp8_hadamard`
- MTP attention preparation/gate; grid [40,1,1]; calls 19; 0.000296 ms/round; `attention_kv_append_fp8_hadamard`
- MTP attention preparation/gate; grid [4,1,1]; calls 281; 0.005472 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [8,1,1]; calls 27; 0.000538 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [12,1,1]; calls 21; 0.000420 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [16,1,1]; calls 7; 0.000140 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [20,1,1]; calls 19; 0.000392 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [24,1,1]; calls 281; 0.006704 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [48,1,1]; calls 27; 0.000648 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [72,1,1]; calls 21; 0.000499 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [96,1,1]; calls 7; 0.000174 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [120,1,1]; calls 19; 0.000460 ms/round; `attention_qk_prepare`
- MTP attention preparation/gate; grid [24,1,1]; calls 281; 0.002635 ms/round; `native_mtp_attention_gate`
- MTP attention preparation/gate; grid [48,1,1]; calls 27; 0.000259 ms/round; `native_mtp_attention_gate`
- MTP attention preparation/gate; grid [72,1,1]; calls 21; 0.000204 ms/round; `native_mtp_attention_gate`
- MTP attention preparation/gate; grid [96,1,1]; calls 7; 0.000066 ms/round; `native_mtp_attention_gate`
- MTP attention preparation/gate; grid [120,1,1]; calls 19; 0.000180 ms/round; `native_mtp_attention_gate`
- MTP embedding / concat / split; grid [1,1,1]; calls 281; 0.029325 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [2,1,1]; calls 27; 0.003281 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [3,1,1]; calls 21; 0.002557 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [4,1,1]; calls 7; 0.000842 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [5,1,1]; calls 19; 0.002040 ms/round; `fp8_embedding_gather`
- MTP embedding / concat / split; grid [40,1,1]; calls 281; 0.002667 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [80,1,1]; calls 27; 0.000259 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [120,1,1]; calls 21; 0.000203 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [160,1,1]; calls 7; 0.000068 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [200,1,1]; calls 19; 0.000188 ms/round; `native_mtp_concat_rows`
- MTP embedding / concat / split; grid [4,1,1]; calls 562; 0.003683 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [8,1,1]; calls 54; 0.000370 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [12,1,1]; calls 42; 0.000285 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [16,1,1]; calls 14; 0.000101 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [20,1,1]; calls 38; 0.000326 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [48,1,1]; calls 281; 0.002533 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [96,1,1]; calls 27; 0.000252 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [144,1,1]; calls 21; 0.000201 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [192,1,1]; calls 7; 0.000070 ms/round; `native_mtp_gather_columns`
- MTP embedding / concat / split; grid [240,1,1]; calls 19; 0.000182 ms/round; `native_mtp_gather_columns`
- MTP norms / residual / SwiGLU; grid [1,1,1]; calls 1139; 0.141974 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [2,1,1]; calls 135; 0.021518 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [3,1,1]; calls 105; 0.016832 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [4,1,1]; calls 35; 0.005393 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [5,1,1]; calls 95; 0.011518 ms/round; `embedding_norm_bf16`
- MTP norms / residual / SwiGLU; grid [68,1,1]; calls 281; 0.002769 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [136,1,1]; calls 27; 0.000271 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [204,1,1]; calls 21; 0.000210 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [272,1,1]; calls 7; 0.000072 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [340,1,1]; calls 19; 0.000201 ms/round; `native_mtp_silu_mul_paired`
- MTP norms / residual / SwiGLU; grid [20,1,1]; calls 281; 0.003217 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [40,1,1]; calls 27; 0.000316 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [60,1,1]; calls 21; 0.000248 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [80,1,1]; calls 7; 0.000081 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [100,1,1]; calls 19; 0.000224 ms/round; `residual_add_bf16`
- MTP norms / residual / SwiGLU; grid [1,1,1]; calls 281; 0.047159 ms/round; `residual_norm_bf16`
- MTP norms / residual / SwiGLU; grid [2,1,1]; calls 27; 0.003581 ms/round; `residual_norm_bf16`
- MTP norms / residual / SwiGLU; grid [3,1,1]; calls 21; 0.002860 ms/round; `residual_norm_bf16`
- MTP norms / residual / SwiGLU; grid [4,1,1]; calls 7; 0.001032 ms/round; `residual_norm_bf16`
- MTP norms / residual / SwiGLU; grid [5,1,1]; calls 19; 0.003197 ms/round; `residual_norm_bf16`
- MTP projections FC; grid [320,1,1]; calls 281; 0.129707 ms/round; `native_mtp_q8_sliced_k_fc_c4`
- MTP projections FC; grid [320,1,1]; calls 74; 0.032523 ms/round; `native_mtp_q8_sliced_k_fc_c8`
- MTP projections QKV / teacher KV; grid [896,1,1]; calls 281; 0.180474 ms/round; `native_mtp_q8_projection_qkv_c4`
- MTP projections QKV / teacher KV; grid [896,1,1]; calls 74; 0.042708 ms/round; `native_mtp_q8_projection_qkv_c8`
- MTP projections down; grid [320,1,1]; calls 281; 0.203621 ms/round; `native_mtp_q8_projection_mlp_down_c4`
- MTP projections down; grid [320,1,1]; calls 74; 0.051229 ms/round; `native_mtp_q8_projection_mlp_down_c8`
- MTP projections gate/up; grid [2176,1,1]; calls 281; 0.383031 ms/round; `native_mtp_q8_projection_mlp_c4`
- MTP projections gate/up; grid [2176,1,1]; calls 74; 0.103284 ms/round; `native_mtp_q8_projection_mlp_c8`
- MTP projections output; grid [320,1,1]; calls 281; 0.076113 ms/round; `native_mtp_q8_projection_attention_output_c4`
- MTP projections output; grid [320,1,1]; calls 74; 0.019362 ms/round; `native_mtp_q8_projection_attention_output_c8`
- MTP proposal head; grid [32768,1,1]; calls 355; 0.866630 ms/round; `native_mtp_q4_head_gemv`
- MTP sampling / remap; grid [1,1,1]; calls 355; 0.003444 ms/round; `greedy_bf16_finish`
- MTP sampling / remap; grid [128,1,1]; calls 355; 0.016237 ms/round; `greedy_bf16_tiles`
- Target LM head; grid [15520,1,1]; calls 89; 0.756421 ms/round; `fp8_a16_head_mma_rows`
- Target embedding / entry norm; grid [4,1,1]; calls 1; 0.000018 ms/round; `embedding_norm_bf16_v2`
- Target embedding / entry norm; grid [5,1,1]; calls 88; 0.001763 ms/round; `embedding_norm_bf16_v2`
- Target embedding / entry norm; grid [4,1,1]; calls 1; 0.000103 ms/round; `fp8_embedding_gather`
- Target embedding / entry norm; grid [5,1,1]; calls 88; 0.009354 ms/round; `fp8_embedding_gather`
- Target final norm; grid [4,1,1]; calls 1; 0.000019 ms/round; `embedding_norm_bf16_v2`
- Target final norm; grid [5,1,1]; calls 88; 0.001513 ms/round; `embedding_norm_bf16_v2`
- Target sampling / accept; grid [1,1,1]; calls 444; 0.004159 ms/round; `greedy_bf16_finish`
- Target sampling / accept; grid [243,1,1]; calls 444; 0.018626 ms/round; `greedy_bf16_tiles`
- Verify input / proposal control; grid [1,1,1]; calls 266; 0.003663 ms/round; `native_mtp_proposal_token`

#### ninfer

- Attention QK norm / RoPE / KV write; grid [5,1,1]; calls 1312; 0.019263 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- Attention QK norm / RoPE / KV write; grid [30,1,1]; calls 1312; 0.020397 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- Attention QK norm / RoPE / KV write; grid [5,1,1]; calls 1312; 0.029282 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)24, (int)4>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- Attention QKV projections; grid [896,1,1]; calls 1312; 0.747274 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)4, (int)16, (int)2, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)1>, (int)5120, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16SegmentedOutput<(int)6144, (int)1024, (int)6144, (int)1024>, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- Attention input norm; grid [5,1,1]; calls 1312; 0.024043 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- Attention merge; grid [24,1,5]; calls 1312; 0.064401 ms/round; `void ninfer::ops::detail::causal_natural_merge_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, (int)256, (bool)0, (bool)1, (bool)0>(const float *, const float *, const float *, const int *, const int *, int, int, ninfer::ops::detail::CausalKvPartition, __nv_bfloat16 *)`
- Attention output gate; grid [15,1,1]; calls 1312; 0.023111 ms/round; `ninfer::ops::<unnamed>::sigmoid_mul_bf16x8_kernel(const ninfer::ops::common::Bf16PairPack<(int)4> *, ninfer::ops::common::Bf16PairPack<(int)4> *, long)`
- Attention output projection/residual; grid [320,1,1]; calls 1312; 0.354471 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)8, (int)16, (int)2, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)2>, (int)6144, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- Attention partial / fused append; grid [4,42,1]; calls 1312; 0.333366 ms/round; `void ninfer::ops::detail::fp8_kv_grouped_mma_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Fp8KvGroupedMmaSchedule<(int)5, (int)8, (int)64, (int)1, (bool)1>, (bool)0, (bool)1, ninfer::ops::detail::CausalAppendInput, (bool)0>(const __nv_bfloat16 *, T5, const int *, ninfer::ops::detail::QuantizedCausalCacheView<unsigned char, __half, __half, T5::writes_cache>::Code *, ninfer::ops::detail::QuantizedCausalCacheView<unsigned char, __half, __half, T5::writes_cache>::Code *, ninfer::ops::detail::QuantizedCausalCacheView<unsigned char, __half, __half, T5::writes_cache>::KeyScale *, ninfer::ops::detail::QuantizedCausalCacheView<unsigned char, __half, __half, T5::writes_cache>::ValueScale *, const long *, const int *, const int *, int, int, int, ninfer::ops::detail::CausalKvPartition, float, float *, float *, float *)`
- GDN QKV/Z projections; grid [1024,1,1]; calls 3936; 2.538721 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)4, (int)16, (int)7, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)1>, (int)5120, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16SegmentedOutput<(int)10240, (int)6144>, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- GDN accepted-state fold; grid [48,1,384]; calls 82; 0.167214 ms/round; `void ninfer::ops::detail::gated_delta_net::recurrent_fold_kernel<ninfer::ops::detail::gated_delta_net::FoldGeometry<(int)48, (int)16, (int)48, (int)10240>, ninfer::ops::detail::gated_delta_net::GdnReplayFoldKernelRows>(ninfer::ops::detail::gated_delta_net::FoldAccess<T1, T2>)`
- GDN convolution; grid [40,1,1]; calls 3936; 0.132407 ms/round; `void ninfer::ops::detail::<unnamed>::gdn_projected_conv_kernel<(int)10240, (int)2048, (int)2048, (int)6144, (int)0, ninfer::ops::detail::NoHistoryPublish>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, const long *, __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, int, T6)`
- GDN norm + A/B projection + control; grid [48,3,1]; calls 3936; 0.182909 ms/round; `void ninfer::ops::detail::gdn_control::norm_simt_kernel<(int)2, (int)512>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const float *, const float *, __nv_bfloat16 *, float *, float *, int, float)`
- GDN output gating/norm; grid [60,1,1]; calls 3936; 0.061512 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_d128_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)2, (int)128>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, long, float)`
- GDN output projection/residual; grid [320,1,1]; calls 3936; 1.064814 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)8, (int)16, (int)2, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)2>, (int)6144, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- GDN recurrence; grid [48,1,8]; calls 3936; 0.345577 ms/round; `void ninfer::ops::detail::gated_delta_net::recurrent_record_kernel<(bool)1>(ninfer::ops::detail::gated_delta_net::RecordAccess<T1>)`
- MLP FP8 down/residual; grid [320,1,1]; calls 656; 0.450940 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)8, (int)8, (int)2, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)1, (int)2>, (int)17408, (int)0, (bool)0>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- MLP FP8 gate/up/SwiGLU; grid [544,1,1]; calls 656; 0.903703 ms/round; `void ninfer::ops::detail::fp8_a8_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A8MmaSchedule<(int)16, (int)64, (int)128, (int)1, (int)2, (int)2, (int)4, (ninfer::ops::Cache)1, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8MmaFragmentPipeline)1, (ninfer::ops::detail::Fp8MmaRaster)1, (int)1>, (int)5120, (int)0, (bool)0>, (bool)0, ninfer::ops::detail::SwiGluTokenMajorMmaEpilogue, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::SwiGluTokenMajorMmaRows<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A8MmaSchedule<(int)16, (int)64, (int)128, (int)1, (int)2, (int)2, (int)4, (ninfer::ops::Cache)1, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8MmaFragmentPipeline)1, (ninfer::ops::detail::Fp8MmaRaster)1, (int)1>, (int)5120, (int)0, (bool)0>>>(ninfer::ops::detail::Fp8A8Operands, T4, T3, T5, int, int)`
- MLP NVFP4 down/residual; grid [640,1,1]; calls 4592; 2.086070 ms/round; `void ninfer::ops::detail::nvfp4_a16_simt_kernel<ninfer::ops::detail::Nvfp4ScheduleInstance<ninfer::ops::detail::Nvfp4A16SimtSchedule<(int)4, (int)1, (int)2, (int)16, (int)5, (int)1, (ninfer::ops::detail::Nvfp4SimtActivationAccess)1, (ninfer::ops::detail::Nvfp4ScaleAccess)1, (ninfer::ops::detail::Nvfp4CodeCache)0, (int)1, (ninfer::ops::detail::Nvfp4SimtBlockOrder)0, (int)1>, (int)17408, (int)5, (bool)1>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearResidualAddEpilogue, ninfer::ops::detail::Nvfp4IdentityRows>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, float, T2, T3, T4, int, int)`
- MLP NVFP4 gate/up/SwiGLU; grid [272,1,1]; calls 4592; 3.592041 ms/round; `void ninfer::ops::detail::nvfp4_a4_mma_kernel<ninfer::ops::detail::Nvfp4ScheduleInstance<ninfer::ops::detail::Nvfp4A4MmaSchedule<(int)32, (int)128, (int)256, (int)2, (int)4, (int)2, (int)1, (ninfer::ops::Cache)1, (ninfer::ops::Cache)1>, (int)5120, (int)0, (bool)0>, (bool)0, ninfer::ops::detail::SwiGluTokenMajorMmaEpilogue, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::SwiGluTokenMajorMmaRows<ninfer::ops::detail::Nvfp4ScheduleInstance<ninfer::ops::detail::Nvfp4A4MmaSchedule<(int)32, (int)128, (int)256, (int)2, (int)4, (int)2, (int)1, (ninfer::ops::Cache)1, (ninfer::ops::Cache)1>, (int)5120, (int)0, (bool)0>>>(const unsigned char *, const unsigned char *, const unsigned char *, const unsigned char *, int, int, float, T4, T3, T5, int, int)`
- MLP norm; grid [5,1,1]; calls 5248; 0.096878 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MLP quantize; grid [5,1,1]; calls 656; 0.011020 ms/round; `void ninfer::ops::detail::<unnamed>::fp8_a8_quantize_kernel<ninfer::ops::detail::Fp8ActivationGeometry<(int)5120>, (int)256>(const __nv_bfloat16 *, unsigned char *, float *)`
- MLP quantize; grid [7,1,1]; calls 4592; 0.087045 ms/round; `void ninfer::ops::detail::nvfp4_a4_quantize_kernel<ninfer::ops::detail::Nvfp4ActivationGeometry<(int)5120>, (int)256, (ninfer::ops::detail::Nvfp4ScaleLayout)0, __nv_bfloat16>(const T4 *, unsigned char *, unsigned char *, int, int, float)`
- MTP attention merge; grid [24,1,1]; calls 328; 0.021555 ms/round; `void ninfer::ops::detail::causal_natural_merge_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, (int)256, (bool)0, (bool)1, (bool)0>(const float *, const float *, const float *, const int *, const int *, int, int, ninfer::ops::detail::CausalKvPartition, __nv_bfloat16 *)`
- MTP attention partial; grid [4,85,1]; calls 328; 0.058879 ms/round; `void ninfer::ops::detail::fp8_kv_grouped_mma_kernel<ninfer::ops::detail::CausalGeometry<(int)256, (int)24, (int)4>, ninfer::ops::detail::Fp8KvGroupedMmaSchedule<(int)1, (int)8, (int)32, (int)2, (bool)1>, (bool)0, (bool)1, ninfer::ops::detail::CausalAppendInput, (bool)0>(const __nv_bfloat16 *, T5, const int *, ninfer::ops::detail::QuantizedCausalCacheView<unsigned char, __half, __half, T5::writes_cache>::Code *, ninfer::ops::detail::QuantizedCausalCacheView<unsigned char, __half, __half, T5::writes_cache>::Code *, ninfer::ops::detail::QuantizedCausalCacheView<unsigned char, __half, __half, T5::writes_cache>::KeyScale *, ninfer::ops::detail::QuantizedCausalCacheView<unsigned char, __half, __half, T5::writes_cache>::ValueScale *, const long *, const int *, const int *, int, int, int, ninfer::ops::detail::CausalKvPartition, float, float *, float *, float *)`
- MTP attention preparation/gate; grid [3,1,1]; calls 328; 0.005660 ms/round; `ninfer::ops::<unnamed>::sigmoid_mul_bf16x8_kernel(const ninfer::ops::common::Bf16PairPack<(int)4> *, ninfer::ops::common::Bf16PairPack<(int)4> *, long)`
- MTP attention preparation/gate; grid [1,1,1]; calls 35; 0.001145 ms/round; `void ninfer::ops::detail::kv::write_fp8_batch_kernel<ninfer::ops::detail::kv::D256Geometry<(int)4>, (bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, ninfer::ops::detail::kv::BatchMetadata<T2>, unsigned char *, unsigned char *, __half *, __half *, int)`
- MTP attention preparation/gate; grid [2,1,1]; calls 32; 0.001056 ms/round; `void ninfer::ops::detail::kv::write_fp8_batch_kernel<ninfer::ops::detail::kv::D256Geometry<(int)4>, (bool)1>(const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, ninfer::ops::detail::kv::BatchMetadata<T2>, unsigned char *, unsigned char *, __half *, __half *, int)`
- MTP attention preparation/gate; grid [1,1,1]; calls 342; 0.005159 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [2,1,1]; calls 21; 0.000323 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [3,1,1]; calls 11; 0.000165 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [4,1,1]; calls 21; 0.000342 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [6,1,1]; calls 328; 0.005095 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_warp_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)128, (bool)1, (int)256>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP attention preparation/gate; grid [1,1,1]; calls 328; 0.007384 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)24, (int)4>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP attention preparation/gate; grid [1,1,1]; calls 14; 0.000278 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)4, (int)0>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP attention preparation/gate; grid [2,1,1]; calls 21; 0.000413 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)4, (int)0>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP attention preparation/gate; grid [3,1,1]; calls 11; 0.000214 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)4, (int)0>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP attention preparation/gate; grid [4,1,1]; calls 21; 0.000421 ms/round; `void ninfer::ops::detail::rope_fixed_kernel<(ninfer::ops::detail::RopeKernelMode)2, (int)4, (int)0>(const int *, __nv_bfloat16 *, __nv_bfloat16 *, int, long, long)`
- MTP embedding / concat / split; grid [20,1,1]; calls 342; 0.004496 ms/round; `ninfer::ops::<unnamed>::concat_bf16_features_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [20,2,1]; calls 21; 0.000270 ms/round; `ninfer::ops::<unnamed>::concat_bf16_features_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [20,3,1]; calls 11; 0.000146 ms/round; `ninfer::ops::<unnamed>::concat_bf16_features_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [20,4,1]; calls 21; 0.000270 ms/round; `ninfer::ops::<unnamed>::concat_bf16_features_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [56,1,1]; calls 328; 0.003930 ms/round; `ninfer::ops::<unnamed>::split_bf16_features_kernel(const __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, int)`
- MTP embedding / concat / split; grid [10,1,1]; calls 342; 0.005567 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- MTP embedding / concat / split; grid [20,1,1]; calls 21; 0.000380 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- MTP embedding / concat / split; grid [30,1,1]; calls 11; 0.000204 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- MTP embedding / concat / split; grid [40,1,1]; calls 21; 0.000402 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- MTP norms / residual / SwiGLU; grid [3,1,1]; calls 656; 0.011631 ms/round; `ninfer::ops::<unnamed>::residual_add_bf16x8_kernel(const ninfer::ops::common::Bf16PairPack<(int)4> *, ninfer::ops::common::Bf16PairPack<(int)4> *, long)`
- MTP norms / residual / SwiGLU; grid [17,1,1]; calls 328; 0.006270 ms/round; `ninfer::ops::<unnamed>::silu_mul_kernel(const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *, long)`
- MTP norms / residual / SwiGLU; grid [1,1,1]; calls 1682; 0.029018 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP norms / residual / SwiGLU; grid [2,1,1]; calls 63; 0.001216 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP norms / residual / SwiGLU; grid [3,1,1]; calls 33; 0.000627 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP norms / residual / SwiGLU; grid [4,1,1]; calls 63; 0.001173 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- MTP projections FC; grid [320,1,1]; calls 395; 0.171662 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)8, (int)1, (int)2, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)2, (int)10240, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP projections QKV / teacher KV; grid [128,1,1]; calls 92; 0.008013 ms/round; `void ninfer::ops::detail::q8_a16_simt_kernel<ninfer::ops::detail::Q8A16SimtSchedule<(int)8, (int)4, (int)1, (int)32, (int)2, (ninfer::ops::Cache)1, (int)1, (bool)0>, (bool)0, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, (bool)0, (bool)0>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, T4, T5, int, int, int, int, int)`
- MTP projections QKV / teacher KV; grid [128,1,1]; calls 42; 0.003724 ms/round; `void ninfer::ops::detail::q8_a16_simt_kernel<ninfer::ops::detail::Q8A16SimtSchedule<(int)8, (int)4, (int)1, (int)32, (int)2, (ninfer::ops::Cache)1, (int)1, (bool)0>, (bool)1, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, (bool)0, (bool)0>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, T4, T5, int, int, int, int, int)`
- MTP projections QKV / teacher KV; grid [896,1,1]; calls 328; 0.195977 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)8, (int)1, (int)3, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)2, (int)5120, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP projections down; grid [320,1,1]; calls 328; 0.236540 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)8, (int)1, (int)2, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)2, (int)17408, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP projections gate/up; grid [2176,1,1]; calls 328; 0.465797 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)4, (int)1, (int)2, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)1, (int)5120, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP projections output; grid [320,1,1]; calls 328; 0.090758 ms/round; `void ninfer::ops::detail::q8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Q8A16SlicedKMmaSchedule<(int)8, (int)8, (int)1, (int)2, (ninfer::ops::detail::Q8ScaleAccess)0, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Q8ActivationStage)2, (int)6144, (int)4, (bool)0>, (bool)1, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Q8SlicedKIdentityRows>(ninfer::ops::detail::Q8LinearOperands, T3, T4, T5, int)`
- MTP proposal head; grid [32768,1,1]; calls 328; 0.858386 ms/round; `void ninfer::ops::detail::q4_a16_gemv_kernel<ninfer::ops::detail::Q4A16GemvSchedule<(int)4, (int)1, (int)16, (int)1, (ninfer::ops::detail::Q4GemvActivationAccess)0, (ninfer::ops::detail::Q4GemvLaneMapping)1, (ninfer::ops::detail::Q4GemvDecodeMode)1, (ninfer::ops::detail::Q4GemvCodeTransfer)1, (ninfer::ops::detail::Q4GemvScaleAccess)1, (ninfer::ops::Cache)0, (int)0, (int)1>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, (bool)0, (bool)0>(const __nv_bfloat16 *, const unsigned char *, const unsigned char *, T2, T3, int, int, int)`
- MTP sampling / remap; grid [1,1,1]; calls 328; 0.004959 ms/round; `ninfer::ops::<unnamed>::remap_ids_inplace_kernel(int *, int, const int *, int)`
- MTP sampling / remap; grid [256,1,1]; calls 328; 0.009685 ms/round; `void ninfer::ops::<unnamed>::argmax_tiled_atomic_kernel<(int)512, (int)1>(const __nv_bfloat16 *, int *, int, int)`
- Target LM head; grid [15520,1,1]; calls 82; 0.752231 ms/round; `void ninfer::ops::detail::fp8_a16_sliced_k_mma_kernel<ninfer::ops::detail::Fp8ScheduleInstance<ninfer::ops::detail::Fp8A16SlicedKMmaSchedule<(int)16, (int)8, (int)1, (ninfer::ops::Cache)0, (ninfer::ops::Cache)1, (ninfer::ops::detail::Fp8ActivationStage)0, (int)1>, (int)5120, (int)8, (bool)0>, ninfer::ops::detail::LinearBf16Output, ninfer::ops::detail::LinearIdentityEpilogue, ninfer::ops::detail::Fp8IdentityRows>(ninfer::ops::detail::Fp8A16Operands, T2, T3, T4, int)`
- Target embedding / entry norm; grid [50,1,1]; calls 82; 0.001495 ms/round; `void ninfer::ops::detail::embedding::embed_gather_fp8_kernel<(int)10, (int)128>(const int *, const unsigned char *, const __nv_bfloat16 *, __nv_bfloat16 *)`
- Target final norm; grid [5,1,1]; calls 82; 0.001498 ms/round; `void ninfer::ops::detail::rmsnorm::rmsnorm_cta_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)1, (int)256, (int)10, (bool)1, (int)5120>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, int, long, float)`
- Target sampling / accept; grid [485,5,1]; calls 82; 0.007442 ms/round; `void ninfer::ops::<unnamed>::argmax_tiled_atomic_kernel<(int)512, (int)1>(const __nv_bfloat16 *, int *, int, int)`
- Target sampling / accept; grid [20,5,1]; calls 82; 0.002164 ms/round; `void ninfer::ops::sampling_detail::speculative_sampling_group_finalize_kernel<ninfer::ops::sampling_detail::TopKSchedule<(int)256, (int)2, (int)256, (int)2, (int)25>, (bool)0>(const int *, const int *, const int *, const float *, const int *, int *, int *, int *, int *, int *, const ninfer::ops::SamplingConfig *, int, int, int, int, ninfer::ops::sampling_detail::Workspace, unsigned long)`
- Target sampling / accept; grid [485,5,1]; calls 82; 0.002230 ms/round; `void ninfer::ops::sampling_detail::speculative_sampling_partial_topk_kernel<ninfer::ops::sampling_detail::TopKSchedule<(int)256, (int)2, (int)256, (int)2, (int)25>>(const __nv_bfloat16 *, const int *, const int *, const ninfer::ops::SamplingConfig *, int, int, int, int, ninfer::ops::sampling_detail::Workspace, unsigned long)`
- Verify input / proposal control; grid [1,1,1]; calls 82; 0.001404 ms/round; `ninfer::ops::<unnamed>::prepare_verify_inputs_kernel(const int *, const int *, const int *, const int *, int *, int *, int)`

Unmapped kernels: none. Fusion prevents splitting elapsed time within a kernel; zero rows mean fused or absent work, not zero arithmetic cost.


