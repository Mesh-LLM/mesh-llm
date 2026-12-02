# Assembly inventory

## Benchmark clock lead, 2026-11-07

`kernels/nvptx/bench_clock_lead.rs::globaltimer` reads `mov.u64 %0, %globaltimer;`
on every busy-loop iteration, without `pure`. The exported
`bench_clock_lead_spin(duration_ns: u64)` uses wrapping elapsed nanoseconds.
Reference: [PTX special register globaltimer](https://docs.nvidia.com/cuda/parallel-thread-execution/#special-registers-globaltimer).
Benchmark-only, default off; [finding](findings/bench-clock-lead-20261107.md).
GPU status UNMEASURED. No model data is accessed.

## NVFP4 static-K down `_fold`, 2026-11-07

`nvfp4_a4_down_ninfer/folded_address.rs::nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408_fold` adds no new
asm sites. It instantiates the existing `uniform_address.rs` loaders (`ldmatrix`/`ld.shared` with `[reg + imm]`)
and `nvfp4_linear::mma_nvfp4` with `FOLD = true`. Bitwise control: `t32ldm_r128` via `nvfp4-down-ninfer-check`.
Finding: [nvfp4-down-ninfer-k17408-20261107](findings/nvfp4-down-ninfer-k17408-20261107.md). GPU status UNMEASURED.

## NVFP4 down ws2, 2026-11-01

Default-off `MESH_SPECIALIZE_NVFP4_DOWN_TMA_WS2=on`, entry
`nvfp4_a4_linear_add_prefill_tma_ws2`, Rust device file
`kernels/nvptx/nvfp4_a4_linear_add_tma_ws2.rs`. **GPU NOT RUN**. No setmaxnreg.
Reference: [design and register budget](findings/nvfp4-down-ws2-20261101.md),
[existing A4 source port](findings/nvfp4-a4-prefill-port.md), NInfer quotations in
[operation dispatch](findings/ninfer-op-dispatch-e31bc99.md), and the
[PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/).

| Site | Instructions and contract |
| --- | --- |
| New `ws2::sync_consumers` | `bar.sync 1, 352`; all eleven complete consumer warps rejoin at the same two epilogue sites; warp 11 never participates. Count is a multiple of 32. |
| Reused `nvfp4_a4_swiglu_tma/ptx.rs` | Coordinates/shared address reads, CTA init `bar.sync 0`, `mbarrier.init`, init fence, expect-tx, parity wait, arrive, warp sync and `cp.async.bulk.tensor.2d.shared::cta...`; same three stages and paired scale slots, eleven empty-barrier arrivals instead of eight, thread 352 is the sole producer. |
| Reused `fragment.rs::Lanes` / `ptx.rs` | `ldmatrix.x4`, `ldmatrix.x2`, `ld.shared.b32`; hoisted 16x64 stripe origins, all lanes reconverged after the full wait, one B fragment at a time. No out-of-tile third stripe on warp 10. |
| Reused `nvfp4_linear.rs::mma_nvfp4` | Unchanged SM120a block-scaled m16n8k64 OMMA, E2M1/E2M1/UE4M3, scale selectors `{0,0}`, ascending tile/half order for each accumulator. |
| Reused `nvfp4_a4_linear_add/epilogue.rs` | Unchanged `mul.rn.f32`, `add.rn.f32`, BF16 RNE, shared pair stores and vector shared/global copy; only the first 256 consumers call the stride-256 copier after all 352 finish staging. |
| `src/kernels/ptx_launch_bounds/nvfp4_down_ws2.rs` | Entry-local `.maxntid 384,1,1` and `.maxnreg 168`, applied by prepared export and loader. Static budget, not per-role redistribution. Selection requires zero reported local bytes; parent ptxas/SASS gates remain open. |

## Programmatic target verify dependencies, 2026-10-30 (default `auto` 2026-10-31)

Same `grid_dependency.rs` wrappers as the draft section below (PTX 8.0, sm_90+, wait with
memory clobber). Selected inside the target verify forward only, by unset
`MESH_SPECIALIZE_PDL` (`auto`: applied when cc >= 9.0, driver >= 12.3, `cuLaunchKernelEx`
resolves and every verify entry in the loaded PTX has both instructions; otherwise the
launches stay ordinary) or by explicit `verify|all` (strict: load fails instead).
`off` is the control. `auto` never selects the draft rows below. See [verify PDL finding](findings/pdl-verify-20261030.md). In every row the
wait is the entry's first statement (before any global read, including device position and
token reads) and the trigger is its last (after every global store). Bodies are unchanged.

| Entry site | Wait boundary | Trigger boundary |
| --- | --- | --- |
| `embedding_norm_bf16_v2` (`norm_v2.rs`) | Before token/table/weight reads | After residual/normalized stores |
| `fp8_embedding_gather` | Draft row (shared entry) | Draft row |
| `residual_norm_bf16_v2` (`norm_v2.rs`) | Before residual/branch/weight reads | After sum/normalized stores |
| `residual_add_bf16` | Draft row (shared entry) | Draft row |
| `fp8_a16_small_t_w16s1`, `_w8s2`, `_w16s1_pair` (`a16_verify/fp8.rs`) | Before weight, scale and activation loads | After BF16/FP32 output stores |
| `fp8_a16_simt_{r2v16s_t2,t3,t4, r2v16p_t2, r2v8p_t4, r1v16p_t2,t3,t4}` (`a16_verify/simt.rs` `entry!`) | Before weight, scale and activation loads | After output stores |
| `nvfp4_verify_down_add_v2` | Before input/residual/code/scale reads | After residual-sum store |
| `nvfp4_swiglu_small_t_w8s2_ninfer_silu` | Before code/scale/activation reads | After activation store |
| `fp8_verify_swiglu_w4s1` | Before gate/up/activation staging | After activation store |
| `gdn_qk_norm` | Before QKV reads | After Q/K stores |
| `gdn_verify_conv_v2` | Before history/input/tap reads | After output, record and history stores |
| `gdn_recurrent_ninfer_record_v2` | Before state/Q/K/V/gate reads | After state, output and record stores |
| `gdn_norm_gating_ninfer` | Before activation/weight reads | After gate and normalized stores |
| `gdn_gated_rms_norm_ninfer` | Before x/z/weight reads | After output stores |
| `attention_qk_prepare`, `_position` | Before position/input reads | After prepared Q/K/gate stores |
| `attention_kv_append`, `_position` | Before position/K/V reads | After cache append |
| `attention_kv_append_fp8_hadamard`, `_position` | Before position/K/V reads | After code/scale/status stores |
| `attention_split_fine_bf16_mma`, `_position` | Before position/Q/cache reads | After partial stores |
| `fp8_kv_verify_v2_kernel`, `_position` | Before position/Q/cache reads | After partial stores |
| `fp8_kv_verify_vector_kernel`, `_position` (`kv_fp8_verify_v2/vector.rs`, default since 040104b47b) | Before position/Q/cache reads | After partial stores |
| `fp8_kv_verify_v2_merge` | Before partial reads | After BF16/FP32 stores |
| `attention_gate_bf16` | Before attention/gate reads | After four output stores |
| `fp8_a16_head_mma_rows` | Before weight/scale/activation loads | After logits stores |
| `greedy_bf16_tiles`, `greedy_bf16_finish` | Draft rows (shared entries) | Draft rows |

Early-return guards in these entries exit without the explicit trigger, and grid exit
triggers implicitly. Eager-only entries share bodies with their `_position` forms. The
PTX order audit and ptxas comparison versus HEAD are recorded in `.omo/notes/pdlv.md`.
No execution test or speedup is claimed here.

## Programmatic MTP dependencies, 2026-10-30 (opt-in `draft|all`; rejected as default)

All sites use `griddepcontrol.wait` and `griddepcontrol.launch_dependents` through
`grid_dependency.rs`, PTX 8.0, sm_90+. The wait has a compiler memory clobber;
the trigger follows the final store. See [PDL finding](findings/pdl-draft-20261030.md).
Reference: [NVIDIA PDL](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html).

| Entry site | Wait boundary | Trigger boundary |
| --- | --- | --- |
| `fp8_embedding_gather` | Before token and scale reads | After gathered BF16 stores |
| `embedding_norm_bf16` | Before token and source reads | After raw/normalized stores |
| `native_mtp_concat_rows` | Before left/right reads | After concat store |
| `native_mtp_q8_sliced_k_fc_c4` | First staging issue, after codes/scales, before activations | After reduced output stores |
| `native_mtp_q8_projection_qkv_c4` | First staging issue, after codes/scales, before activations | After reduced output stores |
| `native_mtp_gather_columns` | Before QKV reads | After gathered store |
| `attention_qk_prepare_position` | Before position/input reads | After prepare body |
| `attention_kv_append_position` | Before position/K/V reads | After cache append |
| `attention_split_decode_bf16_position` | Before position/query/cache reads | After partial stores |
| `attention_kv_append_fp8_hadamard_position` | Before position/K/V reads | After code/scale/status stores |
| `fp8_kv_grouped_mma_decode_position` | Before position/query/cache reads | After partial stores |
| `fp8_kv_grouped_mma_decode_warp_position` (opt-in `MESH_SPECIALIZE_MTP_FP8_WARP_QUERY`) | Before position/query/cache reads | After partial stores |
| `attention_split_reduce_bf16` | Before partial reads | After BF16/raw stores |
| `native_mtp_attention_gate` | Before attention/gate reads | After gated store |
| `native_mtp_q8_projection_attention_output_c4` | First staging issue, after codes/scales, before activations | After reduced output stores |
| `residual_norm_bf16` | Before residual/branch reads | After normalized/raw stores |
| `native_mtp_q8_projection_mlp_c4` | First staging issue, after codes/scales, before activations | After reduced output stores |
| `native_mtp_silu_mul_paired` | Before gate/up reads | After activation store |
| `native_mtp_q8_projection_mlp_down_c4` | First staging issue, after codes/scales, before activations | After reduced output stores |
| `residual_add_bf16` | Before residual/branch reads | After sum store |
| `native_mtp_q4_head_gemv` | First code/scale issue, before activation reads | After raw/BF16 logits stores |
| `greedy_bf16_tiles` | Before logits reads | After partial record stores |
| `greedy_bf16_finish` | Before partial reads | After result record stores |
| `native_mtp_proposal_token` | Before record reads | After ID/flag stores |
| `greedy_bf16_tiles_rows` | Before the grid-y row's logits reads | After the row's partial record stores |
| `greedy_bf16_finish_rows` | Before the grid-y row's partial reads | After the row's result record stores |
| `native_mtp_greedy_finish` | Before partial reads | After the result record and mapped ID/flag stores |
| `mtp_embedding_norm_wide` (default-on wide norm, rebase on 6aec9da837) | Before token and table reads | After residual/normalized/raw stores |
| `mtp_residual_norm_wide` (default-on wide norm, rebase on 6aec9da837) | Before residual/branch reads | After sum/normalized/raw stores |

Shared Q8 bodies also emit these instructions in C8/KV entries, but those entries
are not launch-attribute eligible; `native_mtp_q8_sliced_k_fc_c8_pipeline` has the
shared wait but no trigger. Without the launch attribute the wait returns at once.
Loaded-PTX order check on the gate build: every audited entry has one wait and one
trigger; the trigger follows the last global store; only immutable weight `cp.async`
(Q8) or row-map/code/scale reads (Q4) precede the wait. ptxas sm_120a versus HEAD:
no new stack or spill in any of 306 entries; register changes only
`attention_qk_prepare_position` 34->38 and `fp8_embedding_gather` 18->17.
No execution test or speedup is claimed here.

## FP8 verify vector V staging (default where v2 runs), 2026-10-30

| Entry | Sites and arithmetic ownership | Independent evidence |
| --- | --- | --- |
| `kv_fp8_verify_v2/tile.rs::stage_values_vector` | Eight-channel `ld.shared.v2.b32` and `st.shared.v4.b32`; unchanged E4M3x2 to FP16x2 conversion and FP16x2 multiply. Aligned disjoint chunks, existing CTA barrier before PV. Selected only by `fp8_kv_verify_vector_kernel[_position]`. | Existing dequantized-cache FP64 attention and F1b tolerances, plus bit-exact v2 BF16/FP32 check in `kv-fp8-verify-v2-check`; [scope](findings/fp8-verify-vector-20261030.md). GPU: operator pass, 7 pairs verify 0.9993 IDs identical, synccheck/racecheck/memcheck clean ([promotion](evidence/parity4-20261025/fp8-verify-vector-promotion-20261030.md)); default since 040104b47b. |

## Opt-in draft FC scaled-BF16 MMA, 2026-10-30

| Entry | Sites and arithmetic ownership | Independent evidence |
| --- | --- | --- |
| `native_mtp_q8_fc_r64t128/mma.rs::native_mtp_q8_fc_mma` | 64 channels x 128 tokens x K64, eight warps; reuses `instructions.rs` coordinates, barrier, BF16 MMA and output RNE. `mma_instructions.rs` owns 46080-byte static shared allocation, zero-fill cg cp.async, commit/wait, FP16 scale decode, signed-code FP32 multiply then BF16 RNE, shared pair stores, x4/x2 ldmatrix. | Existing independent logical FC FP64 reference, exact-dyadic checks at T2048/T1/T2047, guards, output poison/repeat, immutable planes. CHANGED; [contract and gate scope](findings/mtp-fc-mma-20261030.md). |
| `native_mtp_q8_kv_mma.rs::native_mtp_q8_kv_mma` | Uses the same FC MMA instructions and activation tile for 32 K and 32 V channels. The two panels read their distinct parent rows, accumulate in ascending K order, and write separate compact BF16 planes. | CHANGED relative to C8. The arithmetic contract is the pin's wide K/V dequantization and the exact scale-rounding counterexample in the draft K/V port report. Decode SIMT has a different contract. |
| `native_mtp_q8_fc_split_input.rs::native_mtp_q8_fc_mma_split_input` | Reuses the FC MMA. Selects the corresponding BF16 input plane at the K64 boundary between embedding and conditioning, avoiding the physical concat. | Same arithmetic as the contiguous FC entry. Compare split inputs against the logical concatenation. |

## Opt-in W4 attention input, 2026-10-29

| Entry | Sites and arithmetic ownership | Independent evidence |
| --- | --- | --- |
| `a16_verify/gap_attention.rs::fp8_gap_attn_t5_w4s1` (removed) | W4/S1 capacity8, ca activation/cg weight copies, BF16 m16n8k16 MMA, CTA split-K reduction, BF16 RNE and FP32 raw output; 128 threads, 8192 static shared bytes | T5/K5120 decoded FP64 oracle, finite/RNE/repeat/poison/guard checks; [measurement and scope](findings/fp8-attention-w4-20261029.md) |

The measured entry is retained verbatim from the kernel-gap patch. Runtime
selection is default off and limited to attention-input T5/K5120/N>=10240.
Removed: the request A/B rejected the selector, and `gap_attention.rs` plus
`MESH_SPECIALIZE_FP8_ATTN_W4` were deleted in refactor(mesh-specialize): remove
rejected FP8 W4 attention-input selector; see git history.

## Standalone canonical grouped FP8 attention, 2026-10-26

| Source symbol | Sites and arithmetic ownership | Independent evidence |
| --- | --- | --- |
| `kv_fp8_grouped_mma.rs` canonical value and position entries | Reused CTA z split-id read; ordinary grouped M1 decode partition/body, frozen slot stride and unchanged merge | Existing host FP64 encoded-cache oracle and 31 exact partial/BF16 GPU comparisons; [checkpoint](evidence/parity4-20261025/canonical-fp8-attention-operator-checkpoint.md) |

No barrier-count or throughput advantage is established. Entries are inactive
outside the standalone diagnostic and retain observed local-memory costs.

## Standalone canonical BF16 attention, 2026-10-26

| Source symbol | New sites and reused arithmetic | Independent evidence |
| --- | --- | --- |
| `attention_split_v2.rs` canonical value and position entries | `%ctaid.z` per-query coordinate; ordinary M1 v2 dispatch, frozen slot stride, causal split policy, and unchanged reduction | Existing complete-dot FP64 attention oracle plus 43 exact full-partial/raw/BF16 GPU comparisons; [checkpoint](evidence/parity4-20261025/canonical-bf16-operator-checkpoint.md) |

The entries are inactive outside the explicit standalone diagnostic. Shared
storage and arithmetic are inherited from ordinary v2, not a barrier advantage.

## Standalone ordinary NVFP4 token operators, 2026-10-26

| Source | Sites and arithmetic ownership | Independent evidence |
| --- | --- | --- |
| `nvfp4_token_rows.rs` | `%ctaid.y`; ordinary loads-first native FP4/FP8 decode, four-chain reductions, FP32 SiLU or residual add, BF16 RNE | Existing decoded FP64 NVFP4 owners, 50 full-channel ordinary GPU comparisons |
| `nvfp4_down_shared_tokens.rs` T1..T5 | Immutable packed loads, native FP4/FP8 conversion, separate named ordinary FMA chains, paired shuffle reduction and residual add | 75 exact cases, actual token-row timing control, all capacities/prefixes under three bounded sanitizers; T2/T5 issue the next phase pair's weight loads one pair early (const PREFETCH), same operands and order. 2026-11-13: routed by default-off `MESH_SPECIALIZE_VERIFY_SHARED_DOWN` under ordinary-exact; no new site; three-way `verify-shared-down-exact-check` ([finding](findings/ordinary-exact-shared-verify-20261113.md)). Batch 2: default on under binary-default ordinary-exact; body moved into `pair_tokens` (T1/T2/T4/T5 PTX identical after label normalization; T3 differs only in `cvta` order and register numbering, arithmetic lines identical) |
| `nvfp4_swiglu_shared_tokens.rs` T1..T5 | Immutable gate/up packed loads, native FP4/FP8 conversion, separate named gate/up FMA chains, full-warp reduction, FP32 SiLU and BF16 RNE | 75 exact cases, distinct gate/up coefficients, actual token-row control, three bounded sanitizers; T2/T4/T5 issue the next phase pair's weight loads one pair early (const PREFETCH), same operands and order. 2026-11-13: default under the ordinary-exact opt-in (all four GDN keys `on`; fast verify is the binary default) via `MESH_SPECIALIZE_VERIFY_SHARED_SWIGLU` (explicit `off` = token rows); no new site; three-way `verify-shared-swiglu-exact-check` ([finding](findings/ordinary-exact-shared-verify-20261113.md)). Batch 2: body moved into `channel_tokens` (T1/T2/T4/T5 PTX identical after label normalization; T3 differs only in `cvta` order and register numbering, arithmetic lines identical) |

No shared storage, barrier, atomics, or inter-token reduction is added by these
entries. Exact ABI/alias/lifetime contracts are beside each exported entry.
[Checkpoint](evidence/parity4-20261025/nvfp4-standalone-operator-checkpoint.md)
records observed resources, negative results, and remaining integration gates.

## Standalone canonical FP8 residual-add rows, 2026-10-26

| Source symbol | New sites and reused arithmetic | Target and independent evidence |
| --- | --- | --- |
| `fp8_a16_add_token_rows.rs` dynamic, K6144 and K17408 entries | `%ctaid.y`; ordinary dynamic/static mainloops, ordered reduction, residual FP32 FMA and BF16 RNE | SM120a; independent decoded FP64 dot-plus-residual and 297 actual ordinary-M1 comparisons with four variants; [checkpoint](evidence/parity4-20261025/canonical-fp8-add-operator-checkpoint.md) |

The entries are inactive outside the standalone diagnostic. Exact residual/output
alias is supported; no model performance improvement is claimed.

## Standalone canonical FP8 token rows, 2026-10-26

| Source symbol | New sites and reused arithmetic | Target and independent evidence |
| --- | --- | --- |
| `fp8_a16_token_rows.rs::fp8_a16_token_rows` | `%ctaid.y`; unchanged ordinary mainloop, ordered projection reduction, scale multiply, FP32 store and BF16 RNE | SM120a; decoded FP64 oracle, 535 full raw/BF16 ordinary-M1 comparisons and three clean standalone sanitizers; [checkpoint](evidence/parity4-20261025/canonical-fp8-operator-checkpoint.md) |

This inactive entry has negative T5 cost against sliced verify. It is not a
model performance improvement or a replacement enabled by default.

## Standalone canonical GDN convolution, 2026-10-26

| Source symbol | New sites and reused arithmetic | Target and independent evidence |
| --- | --- | --- |
| `gdn_canonical_conv.rs::gdn_canonical_conv` | `%ctaid.x` and `%tid.x`; existing ordinary explicit FP32 FMA, BF16 RNE, and NInfer SiLU helpers | SM120a; indexed host FMA/FP64 oracle, 90 GPU cases, five actual fused M1 controls, five accepted-prefix controls; [checkpoint](evidence/parity4-20261025/canonical-gdn-operator-checkpoint.md) |

The standalone entry is inactive in model execution. Operator checks passed;
complete affected-stack safety, quality, and performance remain separate.

## Shared-token ordinary NVFP4 SwiGLU, 2026-10-26

Inactive `nvfp4_swiglu_shared_t1..t5` in `nvfp4_swiglu_shared_tokens.rs` share
gate/up packed-weight decode across named independent token chains. Sites are
immutable global code/scale loads, aligned activation vector loads, register-only
FP4/FP8 conversion, rounded FP32 multiply/add/FMA, full-warp down shuffles,
ordinary FP32 SiLU, BF16 RNE, and CTA coordinates. No shared storage, barriers,
atomics, or inter-token reduction is added. The complete contracts and independent
operator controls are in `nvfp4-swiglu-shared.md`. Compilation and hardware
qualification are pending; no model dispatch or performance claim exists.

## Shared-token ordinary NVFP4 down, 2026-10-25

Inactive `nvfp4_down_shared_t1..t5` in `nvfp4_down_shared_tokens.rs` share decoded
native E2M1/E4M3 weights across named independent ordinary accumulator chains.
Sites are immutable packed weight/scale/activation loads, register-only FP4/FP8
conversion, explicit FP32 multiply/FMA, CTA-coordinate reads, and reused ordinary
warp reduction/add/BF16 conversion helpers. No shared storage, barriers, split-K,
or inter-token reduction is added. `nvfp4-down-shared.md` records the complete
unsafe contract and exact arithmetic argument. `nvfp4-down-shared-check` compares
actual unchanged ordinary down, independent FP64 bounds, guards, poison,
permutation, inactive slots, and exact residual alias. Device proof is pending;
there is no inference selector or performance claim.

## Two-slot current-C8 draft FC candidate, 2026-10-26

`native_mtp_q8_sliced_k_fc/pipeline.rs` adds one inline PTX allocation site:
`.shared .align 16 .b8 fc_pipeline_tile[33792]` and its shared-address move.
Two 16896-byte slots reuse the existing C8 staging, copy commit/wait, CTA barrier,
consume, and reduction owners. The new inactive entry is
`native_mtp_q8_sliced_k_fc_c8_pipeline`; current C4/C8 entry bodies are unchanged.
Independent reference remains `reference/native_mtp_q8_sliced_k_fc.rs`, with
direct exact current-C8 comparison required for every live output. Compiler,
device equivalence, sanitizers, resources and timing are pending; source order
alone does not establish actual overlap. No inference selector or default changed.

## Vector-staged exact draft FC, 2026-10-25

Inactive standalone `native_mtp_q8_fc_vector_k64` in
`native_mtp_q8_fc_vector.rs`, same R64T128 K64 two-G32 arithmetic. Its fourteen
sites include coordinate/widen reads, private `fc_vector_k64[20992]` shared
storage, uniform `bar.sync`, aligned `ld.global.v4.b32`/`st.shared.v4.b32`
and inactive-vector zero stores, scalar FP16 scale conversion/shared store,
shared word/scale loads, signed-i8 pair conversion, BF16 m16n8k16 MMA,
explicit scale FMA, and final BF16 RNE. Codes and inputs require 16-byte base
alignment. Full ABI/guards are in `fc-vector-candidate.md`; strict controls are
the old R64T128 GPU entry and independent exact dyadic FC fixtures exposed by
`native-mtp-q8-fc-vector-check`. No inference selector enables it. Generated
resources, safety, and performance remain unqualified.

## Reciprocal prefill FP8 quantizer, 2026-10-25

Default-off `PREFILL_FP8_QUANTIZE=reciprocal`, CHANGED. Device source:
`fp8_quantize_rows_reciprocal.rs`. New shared symbol is
`prefill_reciprocal_fp8_maxima[36]`: eight maxima plus one reciprocal.
Sites reuse `bar.sync`, shared FP32 load/store, `div.rn` and `mul.rn`; packed
`cvt.rn.satfinite.e4m3x2.f32` replaces per-value conversion. Reference is
the independent logical oracle in `prefill_fp8_quantize_oracle.rs`, checked
with zero code/scale mismatches by `prefill-fp8-quantize-check`. Tiny scales
use exact power-of-two rebasing. PTX resources and GPU qualification pending.

## Draft FC K64 staging, 2026-10-25

Default-off `MTP_Q8_FC_PREFILL=r64t128-k64` retains two ascending G32
groups per staging round. New PTX site:
`native_mtp_q8_fc_r64t128/instructions.rs::base_k64` declares aligned CTA-local
`fc_r64t128_k64[20992]` and returns its address with `mov.u64`. Existing MMA,
signed conversion, load/store, barrier and FMA sites are reused. Reference:
`reference/native_mtp_q8_fc_r64t128.rs` and the independent exact dyadic
fixture plus baseline bit comparison in `native-mtp-q8-fc-k64-check`.
Compilation, resources and GPU qualification pending.

## GDN verify v2, 2026-10-24

Default-off `MESH_SPECIALIZE_GDN_VERIFY_V2`. Reference: existing `causal_conv4_bf16_ninfer_silu`
and `gdn_recurrent_ninfer_record` in `gdn-verify-v2-check`; zero bit mismatches required. GPU NOT RUN.

| Source under kernels/nvptx | New sites | Target/reference |
| --- | --- | --- |
| `gdn_verify_v2.rs::conv_coordinates` | `mov.u32` of `%ctaid.x`, `%tid.x` | SM120a; old conv outputs and host-copied inputs |
| `gdn_verify_v2.rs::gdn_recurrent_ninfer_record_v2` | Reuses every `gdn_recurrent_ninfer.rs` PTX helper (shared by `pub(super)`); adds only global `st.global.v4.f32` through `store4` and a scalar f32 store | SM120a; old record kernel outputs plus host `k`/`decay` |
| `gdn_verify_v2.rs::gdn_verify_conv_v2` | Reuses `mul.rn`/`add.rn`, BF16 RNE and `silu_ninfer` PTX; no shared declaration | SM120a; old conv output, next history, host inputs |
## Draft-layer FP8 KV, 2026-10-24

`MESH_SPECIALIZE_MTP_DRAFT_FP8_KV` adds no PTX site. It launches the existing `attention_kv_append_fp8_hadamard[_position]`, `fp8_kv_grouped_mma_{kernel,decode}[_position]` and `attention_split_reduce_bf16` entries already inventoried above. Reference: `mtp-draft-fp8-kv-check` (host FP64). GPU NOTRUN.
## FP8 prompt MMA v3, 2026-10-24

Default-off MESH_SPECIALIZE_KV_FP8_PROMPT_MMA_V3; supersedes V2 when both are on.
Same 256-thread producer, 99,072-byte shared arena and interleaved FP32 partials.
No new shared declarations or module-wide register caps. GPU NOT RUN.

| Source symbol | Operation | Independent reference |
| --- | --- | --- |
| attention_prompt_fp8_mma_v3_ops::expand | cvt.u16.u32, cvt.rn.f16x2.e4m3x2, mul.rn.f16x2 | NInfer common/quant/fp8.cuh:95-110; v1/v2 and FP64 operator check |
| attention_prompt_fp8_mma_v3_ops::convert_v | ld.shared.v2.b32, st.shared.v4.b32; native FP16 scale duplication | NInfer mxfp8_tiled_mma.cuh:226-237; v1 FP32 multiply then FP16 rounding |
| attention_prompt_fp8_mma_v3_ops::softmax | Reused quad max, fma.rn.f32, ex2.approx, FP16 pair packing | NInfer mxfp8_tiled_mma.cuh:310-398; v1/v2 and sampled host FP64 |
| attention_prompt_fp8_mma_v3_k_rotated | Reused Q rotation, paired QK MMA, cp.async, barriers, PV and partial stores | New proportional-boundary tests and kv-fp8-prompt-mma-v3-check |
| kv_fp8_prompt_mma_v3::launch_bounds | Entry-only `.maxntid 256,1,1`, `.maxnreg 249` before JIT (v2's budget) | Host idempotence/isolation test; GPU check requires local bytes 0 |
| attention_prompt_fp8_mma_v3_merge | Copied v2 warp merge: max/shuffle, exp2, serial sum/divide, BF16 stores | Unchanged v1/v2 merges on every channel, sampled FP64 oracle |
| attention_prompt_fp8_mma_vio::load8 | ld.global.v4.u32 of eight Q BF16 (16-byte aligned lane slice) | Byte-exact v3 comparison in prefill-attn-vector-io-check |
| attention_prompt_fp8_mma_vio::store2 | st.global.v2.f32 partial pair (NInfer causal/epilogue.cuh:8-10) | Byte-exact v3 work plane in prefill-attn-vector-io-check |
| prompt_v3::vector_io_launch_bounds | Entry-only `.maxntid 256,1,1`, `.maxnreg 255` for `attention_prompt_fp8_mma_v3_k_rotated_vio` | Host idempotence/isolation test; ptxas 0 spill/0 stack gate |
| attention_prompt_fp8_mma_v3_k_rotated_vio_split | New entry, no new asm: reuses vio `stage_q`/`partials`, v2 `scores`/`stage_kv`, v3 `convert_v`/`softmax`, v1 PV and the same barriers/cp.async; full/fringe predicate hoisted into two loops (`MESH_SPECIALIZE_PREFILL_ATTN_SPLIT_LOOP`, 2026-11-04) | `prefill-attn-split-loop-check` byte-exact vs vio plus FP64 oracle; host `hoisted_boundary_reproduces_the_per_tile_predicate`. GPU NOT RUN |
| prompt_v3::split_loop_launch_bounds | Entry-only `.maxntid 256,1,1`, `.maxnreg 255` for `attention_prompt_fp8_mma_v3_k_rotated_vio_split` | Host idempotence/isolation test; ptxas 0 spill/0 stack gate (parent) |

The operation check reports CUDA registers/local bytes for every launched entry
and rejects any nonzero local allocation. PTX virtual registers are not ptxas
physical registers; offline assembler and GPU measurements remain required.

## FP8 prompt MMA v2, 2026-10-23

Default-off `MESH_SPECIALIZE_KV_FP8_PROMPT_MMA_V2`; same rotated K and
split-major FP32 partial ABI as v1. GPU checks and ptxas resources remain pending.

| Source symbol | Operation | Independent reference |
| --- | --- | --- |
| `attention_prompt_fp8_mma_v2_ops::store_half` | `st.shared.b16`, native FP16 K/V scales, one half per staging thread | v1 scale conversion and host FP64 attention |
| `attention_prompt_fp8_mma_v2_ops::shuffle` | `shfl.sync.idx.b32`, broadcast split weight/sum to a complete row warp | v1 serial merge, every output channel |
| `attention_prompt_fp8_mma_v2_ops::warp_max` | `shfl.sync.bfly.b32`, complete-warp max reduction | v1 serial split max |
| `attention_prompt_fp8_mma_v2_ops::{scores,convert_v,stage_kv}` | Reused x4 ldmatrix pairs, unit-scale FP8 MMA, shared word loads/stores, E4M3-to-FP16 conversion, cp.async and commit | `kv-fp8-prompt-mma-v2-check`, v1 and unchanged FP64 oracle |
| `attention_prompt_fp8_mma_v2_k_rotated` | Reused stage_q, barriers, wait, softmax/PV and partial epilogue; no new shared symbol | Matched splits 1/selected/8, masked tails and empty splits |
| `kv_fp8_prompt_mma_v2::launch_bounds` | Entry-only `.maxntid 256,1,1`, `.maxnreg 249` before JIT | Host idempotence/isolation test; GPU check requires <=249 registers and zero local bytes |

Both entries reuse the single module-scope `attention_prompt_shared` declaration.
Producer dynamic shared is 99,072 bytes; merge uses none. No global JIT register cap.
Raw rustc PTX needs the same entry directives before offline ptxas measurement.

## Bulk FP8 SwiGLU prefill, 2026-10-23

`fp8_a8_swiglu_bulk.rs::fp8_a8_swiglu_prefill_tma_t128r256` adds one inline
`cvt.rn.bf16.f32` site before a unique scalar BF16 output store. SM120a only.
It reuses the projection Bulk `ldmatrix`, unit-scaled mxf8 MMA, swizzle, and
TMA/mbarrier helpers, and the existing SwiGLU FP32 arithmetic. No new `.shared`
declaration. Independent reference is `fp8_a8_swiglu_prefill_mxf8` through
`xtask specialize fp8-swiglu-tma-check`. GPU comparison and sanitizer NOTRUN.

## Small prefill row variants, 2026-10-23

All entries are default off under `MESH_SPECIALIZE_PREFILL_SMALL_KERNELS`.
Reference: existing independently compiled kernels in `prefill-small-kernels-check`;
every output requires zero bit mismatches. GPU qualification is NOT RUN.
2026-10-24 R1: the flag selects only `fp8_quantize_rows.rs` and `gdn_qk_norm_rows.rs`; `attention_gate_rows.rs`, `gated_rms_norm_rows.rs` and `attention_prepare_rows.rs` remain compiled and checked but are unselected (no PTX change).

| Source under kernels/nvptx | New sites | Target/reference |
| --- | --- | --- |
| `prefill_small_ops.rs` | CTA/thread coordinates; explicit FP32 add/mul/div/sqrt/rsqrt; full-mask XOR and lane-zero indexed shuffles | SM120a; old normalization trees plus host packed-tree simulation |
| `fp8_quantize_rows.rs` | One module-scope 32-byte `prefill_small_fp8_maxima` declaration, address, shared FP32 load/store, CTA barrier | SM120a; old FP8 codes and scales; existing E4M3 conversion reused |
| `attention_gate_rows.rs` | Aligned global v4.u32 BF16x8 loads; FP32 approximate exponential | SM120a; old gate and all sigmoid/product diagnostics |
| `gated_rms_norm_rows.rs` | Explicit FP32 mul/ex2/add/div SiLU sequence | SM120a; old gated norm output bits |

`gdn_qk_norm_rows` and `attention_qk_prepare_rows` reuse register-only operations
above and add no shared declaration. All new shared names are declared once.

Rule: declare a named `.shared` variable once, either in a module-scope `global_asm!` or in the asm of a
non-inlined accessor called from one entry. A `.shared` declared inside the asm of an
`#[inline(always)]` helper is emitted at every inlined call site, and `ptxas` rejects the duplicates
(gap-wave 2026-10-22). The local NVPTX build does not run `ptxas`, so run `ptxas` on the PTX or
grep it for repeated `.shared` names before handing off an NVPTX change.

## Fused GDN prefill prepare, 2026-10-24

Flag `MESH_SPECIALIZE_GDN_PREFILL_FUSED=off|on` (default off); finding
[`gdn-prefill-fused-20261024.md`](findings/gdn-prefill-fused-20261024.md).

| Source symbol | Operation | Required target | Independent reference | Status |
| --- | --- | --- | --- | --- |
| `gdn_chunked_ninfer/prepare_fused.rs::gdn_chunk_ninfer_prepare_fused` | `ld.global.v4.u32` of eight BF16 Q and K values; `mul.rn/add.rn/div.rn/sqrt.rn.f32`; `shfl.sync.bfly.b32` deltas 8/4/2/1 and `shfl.sync.idx.b32` group-leader broadcast (full mask). Shared tile, barriers and MMA reuse `prepare.rs` through `prepare_with` | SM120a | `gdn_qk_norm` then `gdn_chunk_ninfer_prepare` workspaces, rows 1/7/2048, `gdn-prefill-fused-check` | Default off; GPU NOT RUN |

No new `.shared` declaration: the entry inlines the one `gdn_chunk_ninfer_prepare_tile` accessor, which
`shared-scan.py` reports as unique (`shared-dups: []`).

## FP8 KV hardware E4M3 decode, 2026-10-22

Flag `MESH_SPECIALIZE_KV_FP8_HW_DECODE=off|on` (default off); finding
[`kv-fp8-hw-decode-20261022.md`](findings/kv-fp8-hw-decode-20261022.md).

| Source symbol | Operation | Required target | Independent reference | Status |
| --- | --- | --- | --- | --- |
| `kv_fp8.rs::e4m3x2_to_f32x2` (via `dequant_pair::<true>`) | `cvt.rn.f16x2.e4m3x2` of a 16-bit code pair, `mov.b32 {lo, hi}` unpack, two `cvt.f32.f16` | SM89+, SM120a target | Software `decode_e4m3fn` bit decode (control) and host FP64 E4M3/FP16 decode over all 256 codes x 12 scales in `kv-fp8-hw-decode-check` | Default off; GPU NOTRUN |
| `kv_fp8.rs::kv_fp8_decode_bf16_width256_hw`, `kv_fp8_hw_decode_probe` | Reused `decode_row` validation reduction (`bar.sync`, `st/ld.shared`), `cvt.f32.f16`, `mul.rn.f32`, `cvt.rn.bf16.f32`; aligned `ld.global.u16` code pairs and `st.global.u32` BF16 pairs | SM120a | `kv_fp8_decode_bf16_width256` output and status bits, plus `reference/kv_fp8.rs` decode, rows 1/5/2048 | Default off; GPU NOTRUN |
| `attention_split_fp8.rs` `_hw` entries, `attention_split_fp8_v2.rs` `_hw` entries via `staging::stage::<true>`, `attention_split_fp8_mma.rs` `_hw` entries via `stage_tile::<true>` | Same shared-tile, MMA and softmax sites as the software entries; staging swaps the scalar bit decode for the hardware pair conversion above | SM120a | Same-name software entry, whole FP32 partial workspace compared bit for bit at past 0/2047/32767 | Default off; GPU NOTRUN |

## Grouped FP8 QK and FP16 PV candidate, 2026-10-22

| Source symbol | Operation | Required target | Independent reference | Status |
| --- | --- | --- | --- | --- |
| `kv_fp8_grouped_mma.rs::shared_base` and module-scope `global_asm!` | Single extern dynamic shared declaration: 40,320 decode / 83,712 verify bytes; Q codes/scales, 256-thread transform scratch, FP16 V, swizzled K/V codes, gathered scales, two-part P fragments and alpha | SM120a | `kv-fp8-grouped-check` host FP64 attention on inverse-rotated decoded cache | F1b eight-warp schedule; default off; GPU NOTRUN |
| `kv_fp8_grouped_mma/tile.rs::{issue_tile,scores,stage_values,prepare_queries}`, `State::{update,consume,accumulate}` | Reuses `attention_prompt_ops::{copy_16,commit,wait_all,store_zero_16}` for 16-byte cp.async staging; `kv_fp8_hadamard::{load,store,dequant_pair}` for shared code/scale/P exchange and hardware FP8-to-F16 conversion; CTA barriers separate overwrite/read phases | SM120a | Unchanged independent FP64 grouped operator check, both position forms, rows 1..5 and past 0/2047/8191/32767, max/mean 2e-2/2e-3 | F1b 32/64-key prefetch; one/two producers, all eight warps consume PV; GPU/sanitizers NOTRUN |
| `kv_fp8_grouped.rs::launch_bounds` | Entry post-processing before CUDA JIT: `.maxntid 256, 1, 1`, `.minnctapersm 2` for decode, `1` for verify; no instruction or other-entry changes | SM120a | Host entry-selection/idempotence tests; unchanged independent grouped operator check | Raw rustc PTX needs these same directives for offline ptxas comparison |
| `kv_fp8_hadamard.rs::load`, `store_byte`, `scratch` | Aligned shared word load, byte store and address of the 1024-byte CTA scratch (declared once by module-scope `global_asm!`, 5a53ef7bb) | SM120a | Independent host FP64 normalized Hadamard | GPU NOTRUN |
| `kv_fp8_hadamard.rs::quantize`, `half`, `dequant_pair` | `cvt.rn.satfinite.e4m3x2.f32`, `cvt.rn.f16.f32`, `cvt.rn.f16x2.e4m3x2` | SM120a | Logical E4M3/FP16 host decoding and independent FP64 output bounds | GPU NOTRUN |
| Grouped partial reused sites | Unit-scaled `mxf8f6f4.scale_vec::1X` m16n8k32 FP8 QK, FP16 m16n8k16 PV, ldmatrix transposed, shared stores, coordinates, barriers, quad reductions, exponentials and BF16 rounding | SM120a | Full append/partial/reduce operator pipeline, rows 1..5 and past 0/2047/8191/32767 | GPU and sanitizer qualification pending |

## FP8 rotated prompt MMA candidate, 2026-10-22

All entries are default off, CHANGED, SM120a, Carrack qualification pending.
Independent reference: `kv_fp8_prompt_mma_check::reference`, scalar host FP64
inverse-H256 cache, dot products, softmax and PV; guarded CUDA operator check.

| Source symbol | New inline PTX site | Reference |
| --- | --- | --- |
| `attention_prompt_fp8_mma_ops::store` | `st.shared.b32` | Guarded operator allocations |
| `attention_prompt_fp8_mma_ops::load` | `ld.shared.b32` | Independent FP64 attention |
| `attention_prompt_fp8_mma_ops::shuffle` | `shfl.sync.bfly.b32` | Scalar H256 and inverse identity test |
| `attention_prompt_fp8_mma_ops::quantize` | `cvt.rn.satfinite.e4m3x2.f32` | Independent dequantization and FP64 oracle |
| `attention_prompt_fp8_mma_ops::dequantize` | `cvt.u16.u32`, `cvt.rn.f16x2.e4m3x2`, `mov.b32`, `cvt.f32.f16` | Scalar E4M3/FP16 decoder |
| `attention_prompt_fp8_mma_ops::split_id` | `%ctaid.z` | All partitions 1, selected and 8 checked |
| `kv_fp8_hadamard_prompt::scale_bits` | `cvt.rn.f16.f32` | Represented FP16 scale host decoder |
| `attention_kv_append_fp8_hadamard_prompt` | `redux.sync.or.b32` | Append status checked before scoring |

Reused sites: `fp8_a8_prefill::instructions::mma_mxf8` (unit UE8M0
block-scaled E4M3 m16n8k32), prompt `ldmatrix.x4`, `cp.async`, barriers,
online softmax, FP16 m16n8k16 PV and BF16 packing. No K decode is performed.

F2 schedule revision (2026-10-23): no new instruction helper or shared symbol.

| Changed call site | Operation / ordering | Independent reference |
| --- | --- | --- |
| `stage_kv` in `attention_prompt_fp8_mma_ops` | Reuses `cp.async.cg.shared.global` and `cp.async.commit_group` for the prologue and next tile after all K/KS and VC/VS readers finish | Existing `kv-fp8-prompt-mma-check`, unchanged bounds |
| `attention_prompt_fp8_mma_k_rotated` | Reuses `cp.async.wait_group 0` at prologue/loop end and `bar.sync 0` before code reuse and before next V conversion; 99,328-byte dynamic arena unchanged | Independent FP64 attention with masked tails and empty partitions |
| `attention_prompt_fp8_mma::softmax` / `accumulate_values` | Reuses `cvt.rn.f16x2.f32` to compact P into consumed score slots, then `ldmatrix.x4.trans` and FP16 MMA in the original K/N order | Existing raw/BF16 maximum 2e-2, mean 2e-3 bounds; GPU qualification pending |

See [F2 pipeline finding](findings/fp8-prompt-prefetch-20261023.md) for the
single-buffer lifetime proof and pending ptxas resource measurement.

## FP8 direct tiled prompt candidate, 2026-10-22

| Source symbol | Operation | Required target | Independent reference | Status |
| --- | --- | --- | --- | --- |
| `attention_prompt_tiled_fp8.rs::to_global` | `cvta.to.global.u64` for Q staging | SM120a | Scratch-path tiled control and independent FP64 prompt oracle | Default off; GPU NOTRUN |
| `attention_prompt_tiled_fp8.rs::copy_16` | `cp.async.cg.shared.global` immediate-offset Q copies | SM120a | Same guarded operator check | Default off; GPU NOTRUN |
| `attention_prompt_tiled_fp8.rs::Staging::stage` reused codec and split math | E4M3FN decode, FP16 scale conversion, FP32 multiply RNE, BF16 RNE, shared word stores | SM120a | Independent host `kv_fp8_reference` decode; device scratch decode compared bitwise | GPU NOTRUN |
| `attention_prompt_tiled_fp8.rs` reused prompt ops/pipelined sites | Coordinates, dynamic shared address, zero stores, wait/commit/barrier, BF16 QK MMA, ldmatrix normal/transposed, online softmax, BF16-to-FP16 V conversion, FP16 PV MMA and epilogue | SM120a | `kv-fp8-prompt-direct-check`, all output bits versus scratch tiled, full independent FP64 oracle using existing tolerance | GPU and sanitizers NOTRUN |

## FP8 verify MMA candidate, 2026-10-21

| Source symbol | Operation | Required target | Reference | Status |
| --- | --- | --- | --- | --- |
| `attention_split_fp8_mma.rs::shared_base` | Static shared 49,152 B declaration and `mov.u32` address | SM120a | Independent host FP8 decode and FP64 attention in `kv_fp8_verify_mma_trial.rs` | Default off; GPU NOTRUN |
| `attention_split_fp8_mma.rs` reused `attention_prompt_ops` sites | BF16 m16n8k16 MMA, normal/transposed ldmatrix.x4, BF16 pair packing, quad shuffle/max/sum, exp2, CTA barrier | SM120a | Same oracle; private fragment mapping duplicated from BF16 grouped MMA | GPU correctness, sanitizer and NLL NOTRUN |
| `attention_split_fp8_mma.rs::stage_tile` reused codec/math sites | E4M3FN decode, FP16 conversion, explicit FP32 multiply RNE, BF16 RNE, shared word stores; coordinates via split math | SM120a | `reference/kv_fp8.rs` independent logical code-times-scale decode | Matches current BF16 staging contract; GPU NOTRUN |

## Verify epilogue candidates, 2026-10-21

| Source symbol | Operation | Required target | Independent reference | Status |
| --- | --- | --- | --- | --- |
| `a16_verify/down_add.rs::weights` | `ld.global.nc.v2.u32` codes, `ld.global.nc.u8` K16 scale | SM120a | `stream_verify_small_t_reference::nvfp4_projection` plus `verify_epilogues_reference::residual_bound` | Default off; GPU NOTRUN |
| `a16_verify/down_add.rs::decode_scale` | E4M3x2 to FP16x2 to FP32 conversions | SM120a | Same decoded FP64 oracle | Default off; GPU NOTRUN |
| `a16_verify/down_add.rs::activation` | Two aligned `ld.global.v4.u32` BF16 packs | SM120a | Same oracle, signed multi-token fixtures | Default off; GPU NOTRUN |
| `a16_verify/fp8_swiglu.rs::shared` | 8192-byte CTA-local shared allocation and address | SM120a | `stream_verify_small_t_reference::fp8_projection` plus `verify_epilogues_reference::swiglu_bound` | Default off; GPU NOTRUN |
| Both entries, reused wrappers | Coordinates, FP32 mul/FMA/add, BF16 RNE, shuffle reduction; FP8 also cp.async ca/cg, wait/commit/barrier, ldmatrix.x2, BF16 m16n8k16 MMA, E4M3 widening, FP32 SiLU ex2/div | SM120a | Independent decoded FP64 oracle, guarded poisoned/repeated operator checks | Reused asm sites unchanged; new compositions unqualified |

All paths above are relative to `kernels/nvptx/`. See
`findings/verify-epilogues-20261021.md`. PTX emission is not GPU qualification.

| Source symbol | Operation | Required target | Reference | Status |
| --- | --- | --- | --- | --- |
| `kernels/nvptx/probes.rs:probe_nvfp4_mma`, lane read | Thread identity | NVPTX | Lane-indexed input/output contract | Qualified within the 32-case probe |
| `kernels/nvptx/probes.rs:probe_nvfp4_mma`, MMA | 16x8x64 block-scaled FP4 multiply | SM120a, PTX8.7 | Independent scalar decoded matrices | 4,096 exact matches; see [evidence](findings/rust-nvfp4-probe.md) |
| `kernels/nvptx/probes.rs:panic` | Fail-fast trap | NVPTX | Unexpected panic must fail launch | Unqualified |
| `kernels/nvptx/memory.rs:probe_shared_load`, lane/address/copy/barrier | `cp.async.ca/cg`, commit and wait, shared synchronization | SM120a | Two seeded 256-halfword arrays | 16 cases pass; sanitizers clean |
| `kernels/nvptx/memory.rs:load_x2/load_x4` | Normal/transposed `ldmatrix` x2/x4 | SM120a | Logical 8x8 row/column mapping in `memory_fixtures.rs` | 2,048 exact outputs with copies |
| `kernels/nvptx/ordinary_mma.rs` | BF16/FP16 m16n8k16 and INT8 m16n8k32 MMA, lane read | SM120a | Twelve independent scalar matrix products in `ordinary_fixtures.rs` | 1,536 exact outputs; sanitizers clean |
| `kernels/nvptx/register_budget.rs` | `setmaxnreg` dec24/inc64, barriers, thread read | SM120a | 128 exact XOR outputs; launch requires reported allocation >=64 registers | 128 outputs pass; 64 registers reported; sanitizers clean |
| `kernels/nvptx/rms_norm.rs` | Shared reduction, barriers, explicit rounded FP32 arithmetic, thread/block coordinates | SM120a | Independent f64 RMSNorm | Qualified; see [representative kernels](findings/representative-kernels.md) and Qwen entry regression |
| `kernels/nvptx/nvfp4_gemm.rs` | Repeated NVFP4 MMA, lane/block coordinates | SM120a | Independent logical GEMM and separate cuBLAS reference | Qualified; see [representative kernels](findings/representative-kernels.md) and Qwen entry regression |
| `kernels/nvptx/native_mtp_q8.rs::native_mtp_q8_gemv` | Parent-row-mapped signed Q8 GEMV with FP16 group-32 scales and BF16 input | SM120a | Independent FP64 scalar oracle in `reference/native_mtp_q8_gemv.rs` | Synthetic operator test wired; parent build and GPU qualification pending |
| `kernels/nvptx/native_mtp_q8_sliced_k_fc.rs` and private instruction/staging modules | FC C4/C8 signed-code conversion, shared allocation, global address conversion, cp.async ca/cg16, commit/wait, CTA barriers, shared scalar/vector loads/stores, global.nc scale loads, indexed shuffle, ldmatrix.x2, BF16 m16n8k16 MMA, FP16 conversion, FP32 FMA/add and BF16 RNE | SM80+ | Pinned Ninfer e31bc99b sliced-K schedule and independent scalar FP32/FP64 reference in `reference/native_mtp_q8_sliced_k_fc.rs`; scalar summation does not certify internal MMA order | Synthetic-only Trial B PTX `850a8b0e8e939576...` passes six C4/T1 and C8/T5 cases with two repeats each in normal execution, memcheck, racecheck and synccheck; zero sanitizer errors/hazards. Trial A's 5,504 synccheck errors were fixed by a uniformly predicated store with an unconditional barrier. No real-weight, model, MTP runtime admission, or throughput claim; see [Q8 FC qualification](findings/native-mtp-q8-fc-qualification.md) |
| `kernels/nvptx/native_mtp_q4.rs::native_mtp_q4_head_gemv` | Experimental four-row/CTA, one-warp/row Q4 GEMV with 8-code packed-word lanes, FP16-mantissa decode, `cp.async.ca` vector16 code and pair32 scale staging, ordered FP32 FMA, five-step warp reduction, and BF16 logits | SM120a | Independent FP64 scalar projection plus separate exact FP32 lane/reduction schedule oracle in `reference/native_mtp_q4_gemv.rs` and `native_mtp_q4_operator/schedule_reference.rs` | Uncommitted Q4-only snapshot: seven synthetic cases pass normal execution and memcheck/racecheck/synccheck with zero issues; exact FP32/BF16 schedule, repeats and mapping pass; unchanged FP64 bound 2e-4; real-weight and complete native MTP qualification remain open; see [Q4 qualification](findings/native-q4-operator-qualification.md) |

Compiler emission alone is not qualification. Keep execution evidence and any
failed attempts in a findings/dead-ends entry before promoting these rows.

| Source symbol | Operation | Required target | Reference | Status |
| --- | --- | --- | --- | --- |
| `kernels/nvptx/nvfp4_a4_prefill.rs::nvfp4_a4_prefill` and `nvfp4_a4_prefill/staging.rs` | 256x128x128 three-stage cooperative GEMM; dynamic shared window, CTA/thread reads, XOR code staging, `cvta.to.global`, `cp.async.ca` 16B code, 8B activation-scale and 4B x2 swizzled weight-scale copies (weight scales read in NInfer's M128x4 layout via `nvfp4_linear::swizzled_scale_offset`; shared slot layout unchanged) with zero fill, commit/wait2/wait0, CTA barriers, `ld.shared.b32`; reused `nvfp4_linear::mma_nvfp4` m16n8k64 block-scaled FP4 and FP32-scale/BF16 epilogue | SM120a | NInfer Apache-2.0 e31bc99b `nvfp4_a4_mma.cuh`, `nvfp4_a4_tma.cuh`, `nvfp4_schedule.cuh`; independent logical `reference/nvfp4_linear.rs` and unchanged `nvfp4_prefill_wide` control | Unbuilt, unqualified; stream-only opt-in `MESH_SPECIALIZE_NVFP4_PREFILL_SCHEDULE=ninfer`; [source contract](findings/nvfp4-a4-prefill-port.md) |

| Source symbol | Operation | Required target | Reference | Status |
| --- | --- | --- | --- | --- |
| `kernels/nvptx/nvfp4_quantize_ninfer.rs::nvfp4_quantize_ninfer` | `mov.u32` `%ctaid.x`/`%ntid.x`/`%tid.x`; two `ld.global.nc.v4.u32` 16-value loads per thread; `div.rn.f32`/`mul.rn.f32` scale and value division; `cvt.rn.satfinite.e4m3x2.f32` scale encode with `cvt.u32.u16`; E2M1 by threshold compares (no asm) | SM120a | NInfer Apache-2.0 e31bc99b `src/ops/linear/nvfp4/nvfp4_a4_quantize.cuh` and `nvfp4_codec.cuh`; `nvfp4_quantize_bf16` as bit-identical control | Default since 2026-10-08; token-identical to `nvfp4_quantize_bf16`, sanitizers clean |
| `kernels/nvptx/silu.rs::silu_ninfer` (used by `nvfp4_swiglu_a16_act_ninfer_silu`, `fp8_a16_gdn_conv_decode_ninfer_silu`, `nvfp4_swiglu_small_t_w8s2_ninfer_silu`, `causal_conv4_bf16_ninfer_silu`) | FP32 silu `mul.rn.f32` by -log2(e), `ex2.approx.f32`, `add.rn.f32`, `div.rn.f32` (NInfer `x/(1+expf(-x))`) | SM120a | NInfer Apache-2.0 d44ab584 `src/ops/common/math.cuh` `silu`; control `silu::silu` (FP64 stable SiLU) | Opt-in `MESH_SPECIALIZE_DECODE_SILU=ninfer` (2026-10-12), changes arithmetic, quality gate not run |
| `kernels/nvptx/causal_conv4_ninfer.rs::causal_conv4_ninfer_prefill` | `mov.u32` `%ctaid.x`/`%tid.x`; `fma.rn.f32` per tap (ascending taps, FP32 accumulate over BF16 channel pairs); local FP32 silu `mul.rn.f32` by -log2(e), `ex2.approx.f32`, `add.rn.f32`, `div.rn.f32` | SM120a | NInfer Apache-2.0 e31bc99b `src/ops/kernel/causal_conv1d.cuh` prefill pairs and state kernels; `causal_conv4_bf16` as control (control rounds the conv to BF16 and uses FP64 silu) | Default prefill (>=9 rows); decode-mode gate PASS 2026-10-06; 30 regs, no spill |
| `kernels/nvptx/gated_rms_norm_ninfer.rs::gdn_gated_rms_norm_ninfer` | `mov.u32` `%ctaid.x`/`%tid.x`; `shfl.sync.bfly.b32` warp sum; `rsqrt.approx.f32`; local FP32 silu `mul.rn.f32` by -log2(e), `ex2.approx.f32`, `add.rn.f32`, `div.rn.f32` | SM120a | NInfer Apache-2.0 e31bc99b `src/ops/kernel/rmsnorm.cuh` `rmsnorm_d128_bf16x2_kernel` gated epilogue; `gdn_gated_rms_norm` as control | Default prefill (>=9 rows); decode-mode gate PASS 2026-10-06; 24 regs, no spill. Decode/verify rows 1..=8 opt-in `MESH_SPECIALIZE_GATED_RMSNORM=on` (2026-10-11), decode gate not run |
| `kernels/nvptx/nvfp4_a4_swiglu.rs::nvfp4_a4_swiglu_prefill` and `nvfp4_a4_swiglu/staging.rs` | Fused gate/up 256x128x128 three-stage GEMM, 64 channels/CTA; reuses `nvfp4_a4_prefill` staging asm (dynamic shared window, CTA/thread reads, `cvta.to.global`, `cp.async.ca` 16B code / 8B activation-scale / 4B x2 swizzled gate-up weight-scale zero fill, commit/wait/barrier) and `ld.shared.b32` + `mma_nvfp4` unchanged; W rows gathered from two tensors (gate rows then matching up rows per 64-row warp block). No new asm in the mainloop | SM120a | NInfer Apache-2.0 e31bc99b `token_major_mma_epilogue.cuh`, `nvfp4_linear_swiglu_{a4.cu,epilogue.cuh}`; two `nvfp4_a4_prefill` launches plus `mlp_silu_product` as control (control rounds gate/up to BF16 first; fused rounds once) | Unbuilt, unqualified; see [source contract](findings/nvfp4-a4-prefill-port.md) |
| `kernels/nvptx/nvfp4_a4_swiglu/epilogue.rs` | `mul.rn.f32` (global_factor on gate and up, then `silu(gate)*up`), `st.shared.b32` BF16 pair staging (row stride 72 elements), `ld.shared.v4.b32` + `st.global.v4.b32` 16B vector stores guarded by M; integer BF16 RNE; local FP32 silu `mul.rn.f32` by -log2(e), `ex2.approx.f32`, `add.rn.f32`, `div.rn.f32` (NInfer `x/(1+expf(-x))`, expf via ex2.approx) | SM120a | Same as above | Unbuilt, unqualified |
| `kernels/nvptx/nvfp4_a4_swiglu.rs::nvfp4_a4_swiglu_prefill_t128` (`run::<128, 2>`) | 128-token-tile form of `nvfp4_a4_swiglu_prefill` (grid `[n/64, ceil(m/128)]`, 55,296 B dynamic shared): the same generic mainloop/staging/epilogue instantiated for 128 tokens (four warps along tokens x two along columns, 32 tokens x 64 W rows per warp, acc `[[ZERO; 8]; 2]`). No new asm: reuses `nvfp4_a4_prefill` staging asm and `ld.shared.b32` + `mma_nvfp4` via `activation_for`/`accumulate_for::<128>`, and the swiglu epilogue asm (`mul.rn.f32`, silu `ex2.approx.f32`/`div.rn.f32`, `st.shared.b32`, `ld.shared.v4.b32` + `st.global.v4.b32`) unchanged; only the stage offsets and the 128x72 epilogue tile loop bound differ | SM120a | `nvfp4_a4_swiglu_prefill` (256-token entry) as control; per-element results identical | Default since 2026-10-08 (`NVFP4_A4_TILE=auto`, <=1024 rows); tokens bit-identical to the 256-token entry; sanitizers clean |
| `kernels/nvptx/nvfp4_a4_swiglu.rs::nvfp4_a4_swiglu_prefill_t128w16` (`run_w16`) | 512-thread form of `nvfp4_a4_swiglu_prefill_t128` (same grid and 55,296 B shared): eight warps along tokens x two along columns, one 16-token fragment row per warp (acc `[[ZERO; 8]; 1]`); staging and epilogue copies distributed at stride 512 via `issue_by::<512>` / `finish_by::<128, 512>`. No new asm: the same staging copies, `ld.shared.b32` + `mma_nvfp4`, and swiglu epilogue asm | SM120a | NInfer `swiglu/nvfp4/shapes/n34816_k5120/a4.cu` `M128N128 = Nvfp4A4MmaSchedule<128,128,256,4,4,2,1>` (16 warps); `nvfp4_a4_swiglu_prefill_t128` as bit-exact control | Opt-in `MESH_SPECIALIZE_NVFP4_SWIGLU_T128_W16=on` (default off); ptxas 13.4: 94 registers, 0 spill |
| `kernels/nvptx/nvfp4_a4_swiglu.rs::nvfp4_a4_swiglu_prefill_t128ldm` (`run_with::<128, 2, true>`; `nvfp4_a4_prefill::{activation_ldm_for, accumulate_ldm_for}`) | t128 gate/up with code operands from `ldmatrix.sync.aligned.m8n8.x4/x2.shared.b16` (reusing `nvfp4_a4_swiglu_tma::ptx::{ldmatrix_x4, ldmatrix_x2}`) at the cp.async-swizzled row addresses (`code_address`); scales stay `ld.shared.b32`, MMA and epilogue unchanged | SM120a | NInfer `nvfp4_a4_mma.cuh` (ldmatrix operand loads); `nvfp4_a4_swiglu_prefill_t128` as bit-exact control | Opt-in `MESH_SPECIALIZE_NVFP4_SWIGLU_T128_LDM=on` (default off); ptxas 13.4: 128 registers, 0 spill |
| `kernels/nvptx/nvfp4_a4_small.rs::{nvfp4_a4_linear_add_prefill_t32ldm, _t64ldm, nvfp4_a4_swiglu_prefill_t32ldm, _t64ldm}` (`mainloop::<_, _, _, true>`; `nvfp4_a4_prefill::staging::issue_sw64`) | `ldmatrix` forms of the M32/M64 small-tile entries: column-outer `ldmatrix.x4/x2` operands (`activation_ldm_for`, `weight_ldm_for`), branch-free scales, code rows staged with the 64B swizzle. No new asm beyond the reused `ldmatrix_x4/x2`, `ld.shared.b32`, `mma_nvfp4` and cp.async staging copies | SM120a | NInfer `nvfp4_a4_mma.cuh` (M32N128/M64N128); the scalar `_t32`/`_t64` entries as bit-exact controls | Opt-in `MESH_SPECIALIZE_NVFP4_SMALL_LDM=on` (default off); ptxas 13.4: 64/92/64/92 registers, 0 spill |
| `kernels/nvptx/nvfp4_a4_small.rs::nvfp4_a4_linear_add_prefill_t32ldm_k256` (`linear_add::<32, 1, true, 2, 2>`; `staging::{issue_sw64_tiles::<2>, wait_by::<1>}`) | t32ldm down with K256 stages (two consecutive K128 sub-stages) and 2 pipeline stages; only new PTX operand is `cp.async.wait_group 1` at the existing `wait` site (`wait_by::<PENDING>`, a `const` operand); all other asm reused | SM120a | NInfer `n5120_k17408.cu` M32N128 `Nvfp4A4MmaSchedule<32,128,256,2,4,2,1>` (BlockK 256, 2 stages); `nvfp4_a4_linear_add_prefill_t32ldm` as bit-exact control | Opt-in `MESH_SPECIALIZE_NVFP4_SMALL_K256=on` (default off; requires the ldm small tiles); ptxas 13.4: 64 registers, 0 spill; 46,080 B dynamic shared |
| `kernels/nvptx/nvfp4_a4_small.rs::nvfp4_a4_linear_add_prefill_t32ldm_r128` (`linear_add::<32, 1, true, 2, 2, true>`, `mainloop_r128`; `staging::issue_r128`; `nvfp4_a4_prefill::{code_address_r128, activation_ldm_r128_for, weight_ldm_r128_for}`) | t32 down in NInfer's `nvfp4_a4_mma` K256 layout: 128-byte code rows with chunk XOR `row & 7`, 16-byte activation- and quartile weight-scale `cp.async` copies, two stages (`cp.async.wait_group 1`). No new PTX opcodes: reused `cp.async` 16-byte, `ldmatrix.x4/x2`, `ld.shared.b32`, `mma_nvfp4` | SM120a | NInfer 2c94555b `src/ops/linear/kernels/nvfp4/nvfp4_a4_mma.cuh` (layout :19-38, staging :47-161, consumer :193-271), schedule `Nvfp4A4MmaSchedule<32,128,256,2,4,2,1>`; `nvfp4_a4_linear_add_prefill_t32ldm` as bit-exact control | Opt-in `MESH_SPECIALIZE_NVFP4_SMALL_R128=on` (default off; requires the ldm small tiles; precedence over K256); ptxas 13.4: 64 registers, 0 spill; 46,080 B dynamic shared |
| `kernels/nvptx/nvfp4_a4_small.rs::nvfp4_a4_linear_add_prefill_t64ldm_r128` (`linear_add::<64, 2, true, 2, 2, true>`) | t64 down in the same NInfer K256 layout as `_t32ldm_r128` (two row groups through `mainloop_r128`). No new PTX opcodes | SM120a | NInfer 2c94555b `shapes/n5120_k17408.cu:21` `T64R128 = Nvfp4A4MmaSchedule<64,128,256,4,2,2,1>` (two stages); `nvfp4_a4_linear_add_prefill_t64ldm` as bit-exact control | Same switch `MESH_SPECIALIZE_NVFP4_SMALL_R128=on` (t64 slot, 33..64 rows); ptxas 13.4: 96 registers, 0 spill; 55,296 B dynamic shared |
| `kernels/nvptx/nvfp4_a4_small.rs::nvfp4_a4_linear_add_prefill_t{32,64}ldm_r128h` (`linear_add::<_, _, true, 2, 2, true, true>`, `mainloop_r128_with::<_, _, true>`) | r128 down tiles with each K64 step's A and four W fragments loaded before its MMAs (NInfer `nvfp4_a4_mma.cuh:211-268` order). No new PTX opcodes | SM120a | NInfer 2c94555b `nvfp4_a4_mma.cuh`; the `_r128` entries as bit-exact control | Opt-in `MESH_SPECIALIZE_NVFP4_SMALL_R128_HOIST=on` (with R128 on); ptxas 13.4: 72 / 96 registers, 0 spill |
| `kernels/nvptx/nvfp4_a4_down_ninfer/uniform_address.rs::nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408_ua` (`a_codes`, `w_codes`, `a_scale`, `w_scale`; `staging::issue_r128`) | Static-K down tile with per-thread operand bases formed once and every operand load as `[base+imm]`: `ldmatrix.sync.aligned.m8n8.x4/.x2.shared.b16 ..., [{base}+{off}]` and `ld.shared.b32 ..., [{base}+{off}]`, `off` a `const` operand (slot, region, group, K64); K64 step `k + 1` loaded before step `k`'s four `mma_nvfp4`. Host bounds `.maxntid 256, 1, 1` / `.minnctapersm 1` (`ptx_launch_bounds/nvfp4_down_ninfer.rs`, also applied to `_k17408`) | SM120a | NInfer 2c94555b `nvfp4_a4_mma.cuh:192-268` (lane terms once, loads before MMAs), `__launch_bounds__(256, 1)`; `nvfp4_a4_linear_add_prefill_t32ldm_r128` as bit-exact control | Opt-in `MESH_SPECIALIZE_NVFP4_DOWN_NINFER=ua`; PTX 0 `.local`, `%r<500>`; no ptxas/GPU evidence |
| `kernels/nvptx/nvfp4_a4_swiglu.rs::nvfp4_a4_swiglu_prefill_t128ldm_r128` (`run_r128::<128, 2>`; `nvfp4_a4_swiglu/staging_r128.rs::issue_r128`; `nvfp4_a4_prefill::weight_ldm_r128_layout_for::<_, false>`) | t128 gate/up SwiGLU in NInfer's K256 layout for a paired `RowPolicy`: 128-byte code rows with chunk XOR `row & 7`, 16-byte activation-scale copies, 4-byte weight-scale copies per (row, K64) into row-major words, two stages. No new PTX opcodes | SM120a | NInfer 2c94555b `nvfp4_a4_mma.cuh` non-contiguous scale branches (:140-160, :257-260), `shapes/*` `T128R128Pipelined = <128,128,256,4,2,2,1>`; `nvfp4_a4_swiglu_prefill_t128ldm` as bit-exact control | Opt-in `MESH_SPECIALIZE_NVFP4_SWIGLU_T128_R128=on` (default off; requires the t128 ldm gate/up); ptxas 13.4: 184 registers uncapped, 168 at the cap with 0 spill; 73,728 B dynamic shared |
| `kernels/nvptx/nvfp4_a4_swiglu.rs::nvfp4_a4_swiglu_prefill_t128ldm_r128_w16` (`run_r128_w16`; `staging_r128::issue_r128_by::<512>`) | t128 gate/up SwiGLU r128 layout on NInfer's 4 x 4 warp grid: 512 threads, each warp 32 tokens x (16 gate + 16 matching up rows), in-register SwiGLU pairing, `finish_by::<128, 512>`. No new PTX opcodes | SM120a | NInfer 2c94555b `nvfp4_a4_mma.cuh` warp indexing (:194-195, :219, :234), `Nvfp4A4MmaSchedule<128,128,256,4,4,2,1>`; `nvfp4_a4_swiglu_prefill_t128ldm_r128` as bit-exact control | Opt-in `MESH_SPECIALIZE_NVFP4_SWIGLU_T128_R128_W16=on` (default off); loader applies `.maxntid 512` / `.maxnreg 128` (`ptx_launch_bounds/nvfp4_swiglu_w16.rs`); ptxas 13.4: 128 registers, 0 spill, 0 stack; 73,728 B dynamic shared |
| `kernels/nvptx/nvfp4_a4_linear_add.rs::nvfp4_a4_linear_add_prefill` | `nvfp4_a4_prefill` 256x128x128 three-stage mainloop reused unchanged (dynamic shared window, CTA/thread reads, `cvta.to.global`, `cp.async.ca` 16B code / 8B activation-scale / 4B x2 swizzled weight-scale zero fill, commit/wait/drain, CTA barriers, `ld.shared.b32`, `mma_nvfp4`); only the epilogue differs. No new asm in the mainloop; the one `bar.sync 0` before `finish` is the reused `staging::barrier` | SM120a | NInfer Apache-2.0 e31bc99b `nvfp4_linear_add_a4.cu` (LinearResidualAddEpilogue) plus `nvfp4_a4_prefill`; `nvfp4_a4_prefill` launch + host residual add as control (control rounds the product to BF16 first; fused rounds once) | Default since 2026-10-07; decode-mode gate PASS |
| `kernels/nvptx/nvfp4_a4_linear_add/epilogue.rs` | `mul.rn.f32` (accumulator by global_factor), `add.rn.f32` (+ BF16-decoded residual, FP32 sum rounded once), integer BF16 RNE, `st.shared.b32` BF16 pair staging (row stride 136 elements), `ld.shared.v4.b32` + `st.global.v4.b32` 16B vector stores guarded by M; residual read is a plain 4-byte global load (no asm) | SM120a | Same as above | Default since 2026-10-07; decode-mode gate PASS |
| `kernels/nvptx/nvfp4_a4_prefill.rs::nvfp4_a4_prefill_t128` and `nvfp4_a4_prefill/staging.rs` | 128x128x128 three-stage cooperative GEMM (NInfer T128R128: 4 warps along tokens x 2 along columns, 32 tokens x 64 columns per warp, grid `[n/128, ceil(m/128)]`, 55,296 B dynamic shared `SHARED_BYTES_T128`). Same `nvfp4_a4_prefill` asm reused through the const-generic `mainloop::<TOKENS, ROWS>` / `staging::issue(.., tokens, ..)` (dynamic shared window, `cvta.to.global`, `cp.async.ca` 16B/8B zero fill, commit/wait2/wait0, CTA barriers, `ld.shared.b32`, `mma_nvfp4`, FP32-scale/BF16 epilogue); stage offsets derive from the token tile. No new asm | SM120a | NInfer Apache-2.0 e31bc99b `nvfp4_a4_mma.cuh`, `nvfp4_schedule.cuh` (`Nvfp4A4MmaSchedule<128,128,256,WarpsTokens=4,WarpsRows=2>`); `nvfp4_a4_prefill` (256-token tile) as bit-exact control | Default since 2026-10-08 for prefill up to 1024 rows (`NVFP4_A4_TILE=auto`); tokens bit-identical to the 256-token tile, see findings/stream-nvfp4-a4-tile-prefill-20261008.md |
| `kernels/nvptx/nvfp4_a4_linear_add.rs::nvfp4_a4_linear_add_prefill_t128` | 128-token-tile form of `nvfp4_a4_linear_add_prefill` (grid `[n/128, ceil(m/128)]`, 55,296 B dynamic shared `SHARED_BYTES_T128`); shares `nvfp4_a4_prefill::mainloop::<128, 2>` and the residual-add epilogue (`Epilogue::finish::<TOKENS>`, 128 x 136 BF16 staging aliasing the stages). No new asm | SM120a | NInfer Apache-2.0 e31bc99b `nvfp4_linear_add_a4.cu` (LinearResidualAddEpilogue); `nvfp4_a4_linear_add_prefill` (256-token tile) as bit-exact control | Default since 2026-10-08 for prefill up to 1024 rows (`NVFP4_A4_TILE=auto`); tokens bit-identical to the 256-token tile, see findings/stream-nvfp4-a4-tile-prefill-20261008.md |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/ptx.rs::coordinates` | `mov.u32` from `%tid.x`, `%ctaid.x/y`, `%nctaid.x/y` (CTA re-raster with token tile fastest) | SM120a | NInfer Apache-2.0 d44ab584 `nvfp4_a4_tma.cuh` `nvfp4_tma_raster_blocks`; `nvfp4_a4_swiglu_prefill` as bit-exact control | Default for SwiGLU prefill 256..=max rows (token-identical, sanitizers clean 2026-10-09); also used by `nvfp4_a4_linear_add_prefill_tma` |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/ptx.rs` (`global_asm!`, `shared_base`) | `.extern .shared .align 16 .b8 nvfp4_a4_tma_shared[]` and `mov.u32` of its address; kernel rounds it up to 1,024 B (64B swizzle) and requests that slack | SM120a | Same as above; dynamic-shared pattern of `nvfp4_a4_prefill/staging.rs` | Default for SwiGLU prefill 256..=max rows (token-identical, sanitizers clean 2026-10-09); also used by `nvfp4_a4_linear_add_prefill_tma`; host must raise the dynamic shared limit to 91,200 B for SwiGLU (scale slots now 8,192 B each) and 87,104 B for linear+add |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/ptx.rs::init_barrier` | `mbarrier.init.shared::cta.b64` (full: 1 arrival, empty: 8 consumer-warp arrivals), thread 0 only | SM120a, PTX 8.0+ | NInfer d44ab584 `common/mbarrier.cuh` `cta_mbarrier_init` | Default for SwiGLU prefill 256..=max rows (token-identical, sanitizers clean 2026-10-09); also used by `nvfp4_a4_linear_add_prefill_tma` |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/ptx.rs::fence_barrier_init` | `fence.mbarrier_init.release.cluster` | SM120a | NInfer `cta_mbarrier_fence_init` | Default for SwiGLU prefill 256..=max rows (token-identical, sanitizers clean 2026-10-09); also used by `nvfp4_a4_linear_add_prefill_tma` |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/ptx.rs::sync_all` | `bar.sync 0` over all 256 threads after barrier init (before any early return) | SM120a | NInfer `__syncthreads()` after init | Default for SwiGLU prefill 256..=max rows (token-identical, sanitizers clean 2026-10-09); also used by `nvfp4_a4_linear_add_prefill_tma` |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/ptx.rs::sync_consumers` | `bar.sync 1, 256` across all eight warps (thread 0 also issues TMA tiles; no producer warp) before and after epilogue staging | SM120a | NInfer `bar.sync 1, kConsumerThreads` and `finish_tile` `synchronize` | Default for SwiGLU prefill 256..=max rows (token-identical, sanitizers clean 2026-10-09); also used by `nvfp4_a4_linear_add_prefill_tma` |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/ptx.rs::sync_warp` | `bar.warp.sync 0xffffffff` before the lane-0 empty arrival (deviation: NInfer arrives without it) | SM120a | Orders the warp's shared reads before lane 0 releases the stage | Default for SwiGLU prefill 256..=max rows (token-identical, sanitizers clean 2026-10-09); also used by `nvfp4_a4_linear_add_prefill_tma` |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/ptx.rs::wait_barrier` | `mbarrier.try_wait.parity.shared::cta.b64` with `selp.u32` result and a Rust retry loop (no suspend-time hint) | SM120a | NInfer `cta_mbarrier_wait`; phases `(tile / 3) & 1` (full) and `1 ^ ((tile / 3) & 1)` (empty) | Default for SwiGLU prefill 256..=max rows (token-identical, sanitizers clean 2026-10-09); also used by `nvfp4_a4_linear_add_prefill_tma` |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/ptx.rs::arrive` | `mbarrier.arrive.shared::cta.b64` (empty barrier, lane 0 of each consumer warp) | SM120a | NInfer `cta_mbarrier_arrive` | Default for SwiGLU prefill 256..=max rows (token-identical, sanitizers clean 2026-10-09); also used by `nvfp4_a4_linear_add_prefill_tma` |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/ptx.rs::expect_tx` | `mbarrier.arrive.expect_tx.shared::cta.b64` with 24,576 B (odd tiles) or 32,768 B (even tiles, +8,192 B scales) for SwiGLU, and 24,576 B / 30,720 B (+6,144 B scales) for linear+add | SM120a | NInfer `cta_mbarrier_arrive_expect_tx` and `kTransactionBytes` | Default for SwiGLU prefill 256..=max rows (token-identical, sanitizers clean 2026-10-09); also used by `nvfp4_a4_linear_add_prefill_tma` |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/ptx.rs::load_tile` | `cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes` from a generic-address `CUtensorMap` in global memory: A/gate/up codes (64B swizzle), activation scales (no swizzle) and weight scales as verbatim NInfer M128x4 512-byte tiles via a `[256, 2*ceil(n/128)*(k/64)]` byte map with `[256, 8]` box (four tiles, 2,048 B, no swizzle) | SM120a | NInfer `nvfp4_tma_load_2d` (deviation: `.shared::cluster`, map by pointer not `__grid_constant__`); host encoder contract in the kernel doc | Default for SwiGLU prefill 256..=max rows (token-identical, sanitizers clean 2026-10-09); also used by `nvfp4_a4_linear_add_prefill_tma` |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/fragment.rs`, `ptx.rs::word` | `ld.shared.b32` operand and scale words from the waited stage (64B-swizzle addressing); `mma_nvfp4` m16n8k64 block-scaled FP4 reused unchanged from `nvfp4_linear` | SM120a | `nvfp4_a4_prefill::activation_for/accumulate_for` operands, same lane mapping | Default for SwiGLU prefill 256..=max rows (token-identical, sanitizers clean 2026-10-09); also used by `nvfp4_a4_linear_add_prefill_tma` |
| `kernels/nvptx/nvfp4_a4_swiglu_tma.rs::nvfp4_a4_swiglu_prefill_tma` | Warp-specialized TMA form of the 256x128x128 fused gate/up SwiGLU (eight MMA warps, thread 0 also issues TMA tiles, three stages, 91,200 B dynamic shared since the swizzled weight-scale slots). Epilogue asm reused unchanged via `nvfp4_a4_swiglu/epilogue.rs` (`mul.rn.f32`, silu `ex2.approx.f32`/`div.rn.f32`, `st.shared.b32`, `ld.shared.v4.b32` + `st.global.v4.b32`) | SM120a | NInfer Apache-2.0 d44ab584 `nvfp4_a4_tma.cuh`, `nvfp4_linear_swiglu_a4_tma.cu` (`Nvfp4A4TmaMmaSchedule<256,3,1>`); `nvfp4_a4_swiglu_prefill_t128` as bit-exact control | Default for SwiGLU prefill 256..=max rows (token-identical, sanitizers clean 2026-10-09); also used by `nvfp4_a4_linear_add_prefill_tma`; no GPU run |
| `kernels/nvptx/nvfp4_a4_linear_add_tma.rs::nvfp4_a4_linear_add_prefill_tma` | TMA form of the 256x128x128 A4 linear+residual add (one 128-row weight code box, eight MMA warps, thread 0 issues tiles, three stages, 87,104 B dynamic shared). Reuses `nvfp4_a4_swiglu_tma/ptx.rs` and `fragment.rs` asm unchanged; epilogue asm reused via `nvfp4_a4_linear_add/epilogue.rs` (`mul.rn.f32`/`add.rn.f32`, shared staging, `st.global.v4.b32`) | SM120a | NInfer d44ab584 `nvfp4_a4_tma.cuh`; `nvfp4_a4_linear_add_prefill_t128` as bit-exact control | Default for linear+add prefill 1024..=max rows (token-identical on wiki-2k/pg19-8k 2026-10-09; `MESH_SPECIALIZE_NVFP4_LINEAR_ADD_TMA_SCHEDULE=cp-async` control) |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/ptx.rs::release_registers` | `setmaxnreg.dec.sync.aligned.u32 40` by the producer warpgroup (warpgroup 2, four warps converged) before thread 256 starts issuing; gated by `ptx::SETMAXNREG` | SM120a, PTX 8.0+ | NInfer d44ab584 `nvfp4_a4_tma.cuh:176` (`dec 40`); `register_budget.rs` probe for the instruction pair. Entry capped at 168 registers (`.maxnreg 168` injected by `just specialize-ptx`, checked via the function attribute) | Opt-in `MESH_SPECIALIZE_NVFP4_TMA_WS=on`; a 288-thread first form failed to launch (CUDA 701) |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/ptx.rs::acquire_registers` | `setmaxnreg.inc.sync.aligned.u32 232` by the eight consumer warps (warpgroups 0 and 1) after the CTA barrier; blocks until the producer's released registers cover it (`128 * (168 - 40) >= 256 * (232 - 168)`) | SM120a, PTX 8.0+ | NInfer `nvfp4_a4_tma.cuh:233` (`inc 232`); 128*40 + 256*232 = 64,512 <= 384*168 | Opt-in `MESH_SPECIALIZE_NVFP4_TMA_WS=on` |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/ptx.rs::ldmatrix_x4`, `fragment.rs::activation_ldmatrix` | `ldmatrix.sync.aligned.m8n8.x4.shared.b16` of the 16-token activation code fragment: lane `L` addresses row `row_base + (L & 7) + 8 * ((L >> 3) & 1)`, byte `half * 32 + 16 * (L >> 4)`, 64B-swizzled via `swizzled()`; register `i` equals `activation().codes[i]` word for word | SM120a | NInfer `nvfp4_a4_tma.cuh:242-272` (`a_matrix`, `a_row_offset`, `a_column_byte`); ld.shared `activation()` as the exact control; `memory.rs::load_x4` for the instruction | Unqualified: written, not compiled or run |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/ptx.rs::ldmatrix_x2`, `fragment.rs::weight_ldmatrix` | `ldmatrix.sync.aligned.m8n8.x2.shared.b16` of one 8-row weight fragment (B words `b0`, `b1`): lane `L` addresses row `row_base + (L & 7)`, byte `half * 32 + 16 * ((L >> 3) & 1)` (lanes 16..32 carry valid ignored addresses); scale word stays `ld.shared.b32` (M128x4) | SM120a | NInfer `nvfp4_a4_tma.cuh:245-292` (`b_row_offset`, `b_column_byte`); ld.shared `accumulate()` operands as the exact control; `memory.rs::load_x2` | Unqualified: written, not compiled or run |
| `kernels/nvptx/nvfp4_a4_swiglu_tma.rs::nvfp4_a4_swiglu_prefill_tma_ws` | Producer-warp form of `nvfp4_a4_swiglu_prefill_tma`: block 384 (warps 0..8 consume, warpgroup 2 produces, thread 256 issues all TMA loads and waits the empty barriers; consumers wait full and arrive empty, count 8), `setmaxnreg` 40/232, `ldmatrix` operands; same 91,200 B dynamic shared, grid, maps and epilogue asm. Reuses the mbarrier/TMA/`bar.sync` asm of the `_tma` entry unchanged | SM120a | NInfer d44ab584 `nvfp4_a4_tma.cuh`; `nvfp4_a4_swiglu_prefill_tma` as the bit-exact control | Unqualified: written, not compiled or run; not wired to the host |
| `kernels/nvptx/nvfp4_a4_linear_add_tma.rs::nvfp4_a4_linear_add_prefill_tma_ws` | Producer-warp form of `nvfp4_a4_linear_add_prefill_tma` (same structure as the SwiGLU `_ws` row; 87,104 B dynamic shared, 128-row weight box, residual epilogue asm reused unchanged) | SM120a | NInfer d44ab584 `nvfp4_a4_tma.cuh`; `nvfp4_a4_linear_add_prefill_tma` as the bit-exact control | Unqualified: written, not compiled or run; not wired to the host |
| `kernels/nvptx/embedding_norm.rs` | Thread/block coordinates, shared 256-thread reduction (strides 128..32) and barriers, full-mask `shfl.sync.down.b32` warp tail for strides 16..1 (shared with `fp8_a16_decode`), explicit rounded FP32 add/multiply/divide/square-root | SM120a | Independent scalar real-weight embedding and zero-centered RMSNorm in `reference/embedding_norm.rs` | 696,320 values pass; memory/race/sync checks clean; see [entry trial](findings/qwen-entry.md) |
| `kernels/nvptx/embedding_norm_fp8.rs::embedding_norm_fp8_bf16` | `.shared .align 4 .b8 embedding_norm_fp8_partials[1028]` declaration plus `mov.u32` base; reuses the `embedding_norm` reduction/rounded-arithmetic sites and the `fp8_quantize` abs-max/divide/`cvt.rn.satfinite.e4m3x2.f32` sites | SM120a | Same output as `embedding_norm_bf16` followed by `fp8_quantize_bf16` on the normalized rows | Opt-in `MESH_SPECIALIZE_FUSED_NORM_FP8=on` (2026-10-10) |
| `kernels/nvptx/embedding_norm_wide.rs::embedding_norm_bf16_wide` | `.shared .align 4 .b8 embedding_norm_wide_partials[1024]` declaration plus `mov.u32` base; reuses the `embedding_norm` coordinate, shared store/load, `bar.sync 0`, rounded add/multiply/divide/square-root sites and the `fp8_a16_decode` full-mask `shfl.sync.down.b32` tail | SM120a | `embedding_norm_bf16` outputs bit for bit (same column map, accumulation order and reduction tree); entry trial digests both kernels | Default for 1..=8-row forwards via `MESH_SPECIALIZE_DECODE_NORM=wide` (2026-10-11); unbuilt, unmeasured |
| `kernels/nvptx/norm_v2.rs::residual_norm_bf16_v2`, `embedding_norm_bf16_v2` | `.shared .align 4 .b8 residual_norm_v2_partials[64]` / `embedding_norm_v2_partials[64]` declarations plus `mov.u32` base; full-mask `shfl.sync.bfly.b32` warp butterfly with `add.rn.f32` per step; reuses the `embedding_norm` coordinate read, `st.shared.f32`/`ld.shared.f32`, `bar.sync 0` and rounded add/multiply/divide/square-root sites. bf16x2 global loads/stores are plain `u32` accesses (no asm) | SM120a | NInfer Apache-2.0 e31bc99b `src/ops/kernel/rmsnorm.cuh` `rmsnorm_cta_bf16x2_kernel` (structure only); `residual_norm_bf16` / `embedding_norm_bf16` as controls: `sum`/residual copy bit-identical, `normalized` differs only by sum-of-squares order, FP32 `unrounded` not written | Unbuilt, unmeasured. Opt-in `MESH_SPECIALIZE_NORM_KERNEL=v2` (default legacy, 2026-10-11); 512 threads, even width <= 6144, 4-byte aligned pointers; see findings/norm-single-pass-20261011.md |

| Source symbol | Operation | Required target | Reference | Status |
| --- | --- | --- | --- | --- |
| `kernels/nvptx/fp8_quantize.rs` | CTA coordinates, shared max reduction/barriers, rounded FP32 division, `cvt.rn.satfinite.e4m3x2.f32` encode (replaced the software nearest-value search 2026-10-10) | SM120a | Independent exhaustive nearest-value FP8 encoder; finite/tie/zero/tiny GPU fixtures | Exact codes/scales; all three sanitizers clean; see [projections](findings/qwen-projections.md) |
| `kernels/nvptx/fp8_linear.rs` | Warp/CTA coordinates, E4M3 m16n8k32 MMA, rounded FP32 scale multiplication | SM120a | Logical f64 dot products and NVIDIA fragment mapping | 294,912 real outputs meet tolerance; all three sanitizers clean; see [projections](findings/qwen-projections.md) |
| `kernels/nvptx/bf16_linear.rs` | Warp/CTA coordinates and zero-start BF16 m16n8k16 MMA tiles with FP64 accumulation and absolute-product bounds | SM120a | Logical f64 BF16 dot products, cancellation/tail fixtures and independent model reference | Original component results in [projections](findings/qwen-projections.md); full-model midpoint correction pending qualification in [resident model](findings/resident-model.md) |
| `kernels/nvptx/bf16_linear_rounding.rs` | Rounded FP64 multiply/add and FP64-to-FP32 RNE for BF16-ambiguous outputs | SM120a | Independent logical FP64 dot, cancellation/tail fixtures and layer-12 real gate regression | Pending qualification in [resident model](findings/resident-model.md); conservative empirical error interval, performance cost unmeasured |
| `kernels/nvptx/causal_conv4.rs` | CTA/thread coordinates, rounded FP32 multiply/add; SiLU now uses shared Rust FP64 polynomial | SM120a | Independent f64 convolution/SiLU and raw-state reference; whole/chunk/single-token equivalence | Prior activation passed component tolerances; full-model boundary diagnostic found rounding divergence; correction pending qualification in [resident model](findings/resident-model.md) |
| `kernels/nvptx/gdn_prepare.rs` | CTA/thread coordinates, two shared norm reductions/barriers, rounded arithmetic/sqrt, approximate exp2/log2 with subnormal support | SM120a | Independent f64 norm/exp/log1p reference; head/zero/extreme/underflow fixtures | 73,728 real Q/K and 2,592 gate values pass; all three sanitizers clean; see [preparation](findings/gdn-preparation.md) |
| `kernels/nvptx/gdn_recurrent.rs` | CTA/thread coordinates and explicit rounded FP32 multiply/add/subtract | SM120a | Independent logical scalar recurrence with hand-computed fixtures and separate f64 reduction diagnostics | 110,592 real outputs and state match scalar exactly; chunk state exact and sanitizers clean; see [recurrence](findings/gdn-recurrence.md) |
| `kernels/nvptx/gdn_recurrent_ninfer.rs` | CTA x/z and thread x/y coordinates, `ld.global.v4.f32` Q/K/state loads, `st.global.v4.f32` state stores, full-mask `shfl.sync.bfly.b32` warp sums and `shfl.sync.idx.b32` value broadcast, explicit FP32 `fma.rn`/`mul.rn`/`add.rn`, BF16 RNE | SM120a | Pinned Ninfer e31bc99b `recurrent_batch_update_kernel` schedule (register-resident 4x4 state tile, warp per 4 value columns); compare against `gdn_recurrent` and an independent scalar recurrence with tolerance, since warp reduction reassociates sums | Default via `MESH_SPECIALIZE_GDN_DECODE_SCHEDULE=ninfer` for rows 1..=15 at width 128 (decode, verify, short prefill); multi-row loop added 2026-10-08, see findings/stream-verify-gdn-recurrent-20261008.md |
| `kernels/nvptx/gdn_recurrent_ninfer.rs::gdn_recurrent_ninfer_record` | Same asm as `gdn_recurrent_ninfer` (CTA x/z and thread x/y reads, `ld.global.v4.f32`, `st.global.v4.f32`, `shfl.sync.bfly.b32`/`shfl.sync.idx.b32`, `fma.rn`/`mul.rn`/`add.rn.f32`); new sites: one extra `st.global.v4.f32` tile store of the loaded state to `pre_state` and one scalar FP32 store of the warp-uniform row delta per (row, head, column) | SM120a | `gdn_recurrent_ninfer` as bit-exact control for `state`/`out`/`unrounded`; `gdn_replay_state_fma` over the recorded deltas must equal the live state after `a` rows bit for bit | Unbuilt, not GPU-run. Opt-in `MESH_SPECIALIZE_GDN_FUSED_RECORD=on` (default off), recorded verify forwards on the ninfer decode schedule only; see findings/stream-gdn-fused-record-20261011.md |
| `kernels/nvptx/gdn_replay.rs::gdn_replay_state_fma` | CTA/thread reads (reused), `mul.rn.f32` (reused), new `fma.rn.f32` site for `fma(decay, state, delta * k)` | SM120a | Operand order of `gdn_recurrent_ninfer::apply_gdn_transition`; F09 `reference/gdn_replay.rs` covers the separate mul/add form only, so parent must compare against the live fused record state | Unbuilt, not GPU-run. Fold kernel for `MESH_SPECIALIZE_GDN_FUSED_RECORD=on` |
| `kernels/nvptx/gdn_replay.rs::gdn_fold_batched` and `::gdn_fold_batched_fma` | New `fold_coordinates` site: `mov.u32` reads of `%ctaid.x` (value head), `%ctaid.y` (layer) and `%tid.x` (column). Arithmetic reuses the existing sites unchanged: `mul.rn.f32`/`add.rn.f32` in `gdn_replay_state` order (`add(mul(state, decay), mul(k, delta))`) for `gdn_fold_batched`, `mul.rn.f32` + `fma.rn.f32` in `gdn_replay_state_fma` order (`fma(decay, state, mul(delta, k))`) for `_fma`. No shared memory, barriers or atomics; per-layer addresses come from a host-built `[layers, 8]` u64 table; the state is loaded once from `pre_state`, replayed over rows 1..=5 in registers and stored once into the persistent state; the `[3, channels]` BF16 history is rebuilt with plain u16 loads/stores | SM120a | Per-layer `gdn_replay_state`/`_fma` after a `pre_state` copy, plus `history_copies`, as bit-exact control for every accepted row count 1..=5 in both record modes (each state element's recurrence is independent, so the loop interchange keeps its rounded operation sequence) | Unbuilt, not GPU-run. Opt-in `MESH_SPECIALIZE_GDN_FOLD=batched` (default `per-layer`); launched from `src/kernels/cuda/stream_forward/gdn_record/fold.rs` with `grid=[value_heads, layers, 1]`, `block=[width, 1, 1]`, no dynamic shared |
| `kernels/nvptx/gated_rms_norm.rs` | CTA/thread coordinates, shared square reduction/barriers, rounded arithmetic/sqrt; shared Rust FP64 SiLU | SM120a | Independent f64 gated norm reference with explicit BF16 boundaries and shared direct gamma | Prior activation qualified in [GDN output](findings/gdn-output.md); shared SiLU correction pending qualification in [resident model](findings/resident-model.md) |
| `kernels/nvptx/residual_norm.rs` | CTA/thread coordinates, shared square reduction/barriers, rounded FP32 add/multiply/divide/sqrt | SM120a | Independent scalar BF16 residual sum and f64 RMSNorm with zero-centered gamma | 92,160 real values pass; sanitizers clean; see [post-attention](findings/post-attention.md) |
| `kernels/nvptx/nvfp4_quantize.rs` | CTA/lane coordinates, full-mask butterfly shuffles, rounded FP32 multiply/divide | SM120a | Independent logical per-group nearest-value encoders and hand-computed ties/packing | 184,320 quantized values and scales match exactly; sanitizers clean; see [post-attention](findings/post-attention.md) |
| `kernels/nvptx/nvfp4_linear.rs` | CTA/lane coordinates, block-scaled m16n8k64 NVFP4 MMA and rounded global-factor multiply | SM120a | Independent logical f64 packed-matrix reference | 718,848 real matrix outputs pass; sanitizers clean; see [MLP](findings/qwen-mlp.md) |
| `kernels/nvptx/mlp_activation.rs` | CTA/thread coordinates, rounded FP32 product and shared Rust FP64 SiLU | SM120a | Independent f64 SiLU with explicit BF16 activation/product boundaries | Prior activation qualified in [MLP](findings/qwen-mlp.md); shared SiLU correction pending qualification in [resident model](findings/resident-model.md) |
| `kernels/nvptx/silu_probe.rs` | CTA/thread coordinate reads; shared pure-Rust FP64 range reduction and polynomial | SM120a | Exhaustive finite BF16 domain versus independent libm-backed SiLU, plus negative 1/256 midpoint regression | Pending live qualification in [resident model](findings/resident-model.md); no host table or reference execution in device code |
| `kernels/nvptx/residual_add.rs` | CTA/thread coordinates and rounded FP32 addition | SM120a | Independent scalar BF16 residual addition | 92,160 real BF16 outputs exact; sanitizers clean; see [MLP](findings/qwen-mlp.md) |
| `kernels/nvptx/attention_prepare.rs` | CTA/thread coordinates, shared per-head reduction/barriers, rounded FP32 add/subtract/multiply/divide, approximate reciprocal square root and BF16 RNE | SM120a | Independent f64 head norm, explicit BF16 RoPE products and gate-layout fixtures in `reference/attention_prepare.rs` | 129,024 real and 10,566 fixture values pass; sanitizers clean; see [attention preparation](findings/attention-preparation.md) |
| `kernels/nvptx/causal_attention.rs:attention_kv_append` | CTA/thread coordinates and guarded BF16 cache copies | SM120a | Independent append helper and poisoned-tail cache comparisons in `reference/causal_attention.rs` | Real outputs and all chunk/cache checks pass; sanitizers clean; see [causal attention](findings/causal-attention.md) |
| `kernels/nvptx/causal_attention.rs:causal_attention_bf16` | CTA/thread coordinates, FP64 shared dot reduction/barriers, rounded FP64 arithmetic, FP64-to-FP32 RNE and BF16 RNE; Rust exponential polynomial | SM120a | Independent f64 logical GQA/softmax/value oracle and whole/chunk/token equivalence | Original FP32 component qualification in [causal attention](findings/causal-attention.md); FP64 model correction awaiting qualification in [resident model](findings/resident-model.md) |
| `kernels/nvptx/attention_gate.rs` | CTA/thread coordinates, rounded FP32 multiply/add/divide and non-FTZ approximate exp2 | SM120a | Independent f64 stable sigmoid with explicit BF16 activation/product boundaries in `reference/attention_gate.rs` | 110,592 real gates and signed/subnormal fixtures pass; all sanitizers clean; see [full attention layer](findings/full-attention-layer.md) |
| `kernels/nvptx/fp8_linear.rs:fp8_linear_wide` | Existing E4M3 MMA/layout with explicit FP32/FP64 conversions and FP64 sums between K32 tiles | SM120a | Unchanged logical f64 projection and independent whole attention-layer oracle | Refined projections pass fixed complete-layer budgets and cancellation/tail fixtures; all sanitizers clean; performance cost unmeasured; see [full attention layer](findings/full-attention-layer.md) |
| `kernels/nvptx/fp8_linear_rounding.rs` | FP64-to-FP32 RNE conversion and rounded FP32 scale multiplies after exact scalar FP64 recomputation of BF16-ambiguous projections | SM120a | Unchanged logical f64 reference; cancellation/midpoint fixture and whole-layer gates | Cancellation fixture and fixed complete-layer budgets pass; all sanitizers clean; see [full attention layer](findings/full-attention-layer.md) |

## Device-position exact graph entries

| Source symbol | Instructions / reused sites | Reference | Status |
| --- | --- | --- | --- |
| `graph_position.rs:attention_qk_prepare_position` | No new inline assembly; device u32 load and BF16 pointer offset, then `attention_prepare::prepare_body` reuses CTA/thread reads, shared reduction/barriers, rounded FP32 operations and BF16 RNE listed above | `reference/graph_position.rs` base/compact positional tables and independent `reference/attention_prepare.rs` norm/RoPE/gate oracle | Source only; PTX, device equivalence and sanitizers pending |
| `graph_position.rs:attention_kv_append_position` | No new inline assembly; device u32 load then `causal_attention::append_body` reuses CTA/thread reads and guarded BF16 copies | `reference/graph_position.rs` nonzero/final-position append and poison-tail checks; independent causal-attention append reference | Source only; qualification pending |
| `graph_position.rs:causal_attention_bf16_position` | No new inline assembly; device u32 load then `causal_attention::attention_body` reuses original FP64 arithmetic, shared/shuffle reduction, barriers and conversion sites | Independent logical FP64 GQA/softmax reference; full-model eager-stream versus graph token/logit/all-state comparison hook | Source only; qualification pending; see [stream graph scope](optimizations/stream-forward.md#whole-model-exact-graph-implementation-2026-09-28) |

The original entry symbols call these same extracted bodies, with their original
by-value position and sliced RoPE arguments. This is an arithmetic-preserving
source refactor, not a claim that compiler emission or runtime results are equal.
Required target remains SM120a. Parent must regenerate PTX and run both controls.

## Exact FP8 decode

| Source | Instructions | Reference | Status |
| --- | --- | --- | --- |
| `kernels/nvptx/fp8_linear_exact.rs` | Thread/CTA coordinates, wide signed integer product and sum, paired-word warp shuffle, rounded i64-to-FP32 conversion and scale products | Independent decoded FP64 dots; all finite code pairs, tails, width32768 and cancellation | Independent fixture/full-model checks and all three sanitizers pass; see [decode projections](optimizations/decode-projections.md) |

| `kernels/nvptx/bf16_linear_decode.rs` | Thread/CTA coordinates, rounded FP64 product/sum, paired-word warp shuffle, rounded FP64-to-FP32 conversion | Independent sequential BF16 FP64 dot, cancellation/tails and full-model gates | Fixtures/full-model checks and all three sanitizers pass; parallel reduction is not universally bit equal to sequential FP64 |

NVFP4 logical linear loads now use aligned complete `u32` words with the existing
byte fallback for tails/unaligned scale rows. MMA operands and order are unchanged;
K16/K80 independent fixtures and full-model tests qualify this load-only change.

`nvfp4_linear_warp4` shares the existing instructions and arithmetic, with a
thread-coordinate read to select four independent N tiles per CTA. Qualified
results are recorded in the decode projection optimization entry.


## Three-stage FP64 attention

| Source symbol | Instructions / reused sites | Reference | Status |
| --- | --- | --- | --- |
| `attention_staged_fp64.rs:coordinates` | `%ctaid.x`, `%ctaid.y`, `%tid.x`, `%ntid.x` reads; score grid[length,24], scan grid24, value grid[24,4] | Pure fixed-geometry/overflow/workspace-prefix tests in `attention_staged_plan` | Unqualified, SM120a; [contract](findings/attention-staged-fp64.md) |
| `attention_staged_scores_fp64` | Reuses warp local-tree and paired-word DOWN/IDX FP64 shuffles; rounded multiply and exact BF16 decode; no CTA barrier | Original attention raw FP32/BF16 bits, existing independent FP64 oracle, wide-exponent fixture | Unqualified; one score per head/key, no split/reassociated dot |
| `attention_staged_coefficients_fp64` | Lane-zero-only ascending scan, existing explicit rounded FP64 arithmetic and unrolled exponential; f64 global stores to disjoint alpha/beta/norm regions | Strict original-control output bits; initialized-prefix/suffix and long/short/poison reuse checks | Unqualified; normalizer never parallel-associated |
| `attention_staged_values_fp64` | Ascending-key FP64 accumulator, separate rounded mul/add/div and original output conversions; f64 coefficient loads | Same strict control/oracle gates; three stages on one stream, guards/repeats/readback | Unqualified; no per-key CTA barrier or duplicated exponentials |
| `attention_staged_max_prefix_fp64` | Per-head ascending FP64 maximum prefix using the serial comparison order; writes only the initialized capacity-strided prefix | Host serial/prefix bit recurrence plus independent FP64 attention oracle and strict GPU control when run | Prefix-parallel candidate unqualified; same-stream predecessor scores |
| `attention_staged_coefficients_parallel_fp64` | Per-key FP64 exponentials from adjacent running maxima; one thread owns each key's alpha/beta | Host serial/prefix bit recurrence plus independent FP64 attention oracle and strict GPU control when run | Prefix-parallel candidate unqualified; one writer per coefficient pair |
| `attention_staged_normalizer_fp64` | Ascending FP64 normalizer recurrence with explicit rounded multiply/add and serial-compatible alpha zero correction | Host serial/prefix bit recurrence plus independent FP64 attention oracle and strict GPU control when run | Prefix-parallel candidate unqualified; normalizer is not parallel-reduced |

## Isolated unrolled exponential

| Source symbol | Instructions / reused sites | Reference | Status |
| --- | --- | --- | --- |
| `exponential_unrolled.rs:exp_nonpositive/horner` | No new inline assembly; reuses explicit `mul.rn.f64`, `add.rn.f64`, `sub.rn.f64` with17 scalar literal-coefficient Horner stages and original range/factor order | Unchanged device exponential's raw FP64 bits, dense/cutoff/range-boundary/NaN fixtures, supplemental host order and coefficient-bit checks | Unqualified; [contract and observed control traffic](findings/attention-unrolled-fp64.md) |
| `exponential_probe.rs:index` | `%ctaid.x`/`%tid.x` reads for independent count-bounded raw-bit output entries | Explicit raw-u64 inputs and old/new output bits, guards, repeats and immutable input readback | Unqualified; SM120a |
| `attention_unrolled_fp64.rs:causal_attention_unrolled_fp64` | Reuses original CTA256 shared/shuffle reduction, barriers, rounded FP64 recurrence and conversions; true const specialization changes only exponential helper | Strict all-FP32/BF16 control bits plus unchanged independent FP64 attention oracle, M1/17/128 tests | Unqualified; original and graph entries explicitly retain false specialization |

## Exact-order FP64 warp attention

| Source symbol | Instructions / reused sites | Reference | Status |
| --- | --- | --- | --- |
| `attention_warp_fp64.rs:coordinates` | Reads `%ctaid.x`, `%tid.x`, `%ntid.x`; fixed grid96/block32 admission | `attention_warp_plan` geometry tests and exact source geometry checks | Unqualified; [contract](findings/attention-warp-fp64.md) |
| `attention_warp_fp64.rs:warp_dot` | Paired-word `shfl.sync.down.b32` offsets16/8/4/2/1, `add.rn.f64`, paired-word `shfl.sync.idx.b32` lane-zero broadcast, register moves/loop predicates; no shared memory or barriers | Separate host 256-slot tree and lane-stripe simulators, existing logical FP64 oracle, strict GPU control-bit comparison | Unqualified; no device measurements |
| `attention_warp_fp64.rs:local_tree/attend` | Reuses only existing rounded FP64 arithmetic, exact BF16 decode, FP64-to-FP32 and BF16 RNE helpers in `causal_attention.rs`; unchanged Rust exponential | Same strict control and independent oracle gates, ascending-key recurrence and signed/wide-exponent fixtures | Unqualified; larger rows and graph path retain baseline |

## Attention reduction and scalar broadcast

`attention_reduction.rs` uses paired `shfl.sync.down.b32` with full-warp clamp
0x1f after the first three exact-order shared reduction levels. It preserves the
old FP64 addition tree and reduces CTA barriers. Causal attention evaluates its
unchanged online softmax scalars on thread zero and broadcasts alpha, beta and
normalizer through disjoint shared slots. Full-model equivalence and sanitizer
qualification are required; status is recorded with the performance iterations.

The `nvfp4_linear_warp4` experiment was rejected after unchanged timings. Its
entrypoint is removed; the candidate commit and raw evidence preserve the trial.

`fp8_linear_exact4.rs` reuses the qualified signed-integer dot instructions and
paired-word warp reduction across four activation rows per weight load. Its only
new assembly site reads CTA/thread coordinates. Both variants run independent
finite-code/tail/cancellation fixtures; retained results are in the optimization log.

The reduction's final form keeps shared loads/stores, exact FP64 tree additions,
paired-word shuffles and both barriers in one opaque inline PTX block. This avoids
LLVM branch threading without a device function call. Existing logical attention
fixtures and the full-model comparison remain the independent oracle. The interim
out-of-line variant passed sanitizers but failed the profiler's global free-memory
gate. Stack allocation was suspected, not established; the final inline variant
passes both profiles and all sanitizers. See the preserved failed evidence.

## Dedicated NVFP4 decode

`nvfp4_decode.rs` reads lane/CTA coordinates and reuses the qualified NVFP4 MMA,
packed loaders and output conversion with weight/activation operands transposed.
Independent signed/tail and whole-model checks pass, but model gain was below 1%.
The resident path selects the grouped-dot candidate instead; see
[dedicated decode](optimizations/dedicated-decode.md).
Removed: `nvfp4_decode.rs` and its `nvfp4_decode` entry were deleted in
refactor(mesh-specialize): remove the dedicated NVFP4 decode entry; see git history.

`nvfp4_decode_exact.rs` adds packed signed-byte DP4A and coordinates, reusing the
qualified i64 warp reduction and conversion helpers. Reference: independent
logical NVFP4 oracle and [NVIDIA DP4A semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-dp4a).
Independent exact output fixtures, full-model state/logits and all three sanitizers
pass. The dedicated-decode record contains hashes and retained timings.

- `kernels/nvptx/fp8_prefill_exact.rs`: exact base-128 decomposition
  uses the already-qualified `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
  instruction from `ordinary_mma.rs`. Four signed64 output sums reconstruct nine
  digit-pair products per K32. Finite-code/tail/max-width independent probes cover
  the new tile. Exact full-model/512-token partition and all sanitizer checks pass; see
  [larger prefill](optimizations/larger-prefill.md).

The MTP verification candidate adds `kernels/nvptx/fp8_verify_exact.rs`: the same
nine exact signed INT8 MMA digit products as the 16x8 prefill tile, with weights in
operand A and activations in operand B. Its tile covers eight input rows and 16
output channels; stores transpose the accumulator mapping back to row-major
output. Independent FP8 fixtures cover every finite code pair, signed M/N/K tails,
maximum K and cancellation. GPU qualification and resource results are pending in
[the MTP continuation](optimizations/mtp.md).

F01 experimental `fp8_a16_decode.rs` is a Rust port of the NInfer FP8 A16
GEMV schedule `Fp8A16GemvSchedule<8, 2, 8, 4, Default, 2, 2>` (Apache-2.0,
pin e31bc99b, `src/ops/linear/fp8/fp8_a16_gemv.cuh`). Launch: 256 threads, 16
output rows per CTA (8 warps x 2 rows), `k % 256 == 0`, tail rows clamped for
loads and guarded for stores. ABI unchanged. PTX families:
- `mov.u32` from `%tid.x` and `%ctaid.x`: coordinates.
- `ld.global.nc.v2.u32`: 8-byte non-coherent E4M3 code pack per row per
  256-value phase (NInfer's `__ldg` `uint2` code load).
- `ld.global.v4.u32`: eight BF16 activations as four BF16x2 words.
- `ld.global.nc.u16`: BF16 row scale (NInfer `__ldg(row_scales + row)`).
- `cvt.u16.u32`, `cvt.rn.f16x2.e4m3x2`, `mov.b32 {lo, hi}`, `cvt.f32.f16`:
  exact FP8x2 to FP32x2 decode (NInfer `static_cast<float2>(__nv_fp8x2_e4m3)`).
  Requires SM89+ and PTX ISA 7.8+.
- `fma.rn.f32`: four chains per row; pair `p` feeds `(2p) & 3` and `(2p + 1) & 3`.
- `add.rn.f32`: chain sum 0..3 in order, then reduction adds.
- `shfl.sync.down.b32` with offsets 16, 8, 4, 2, 1 and a full mask: NInfer's
  `warp_reduce_sum` (lane 0 result).
- `mul.rn.f32`: one BF16 row-scale multiply after reduction.
- `cvt.rn.bf16.f32`: BF16 RN output. The FP32 product goes to `unrounded`.
Host launchers use grid `ceil(n / 16)`, block 256. Stream admission
(`select_a16`) requires `k % 256 == 0`. The stream launcher also requires a
16-byte-aligned activation and 8-byte-aligned codes before it takes this path.
The independent host oracle is in `optimizations/feature-f01-decode.md`. The
port needs GPU and model requalification. The earlier 4-warp results do not carry over.

Decode codegen v2 (2026-10-11, candidate, unmeasured; selector
`MESH_SPECIALIZE_DECODE_CODEGEN=v2`, default `v1`; see
[decode-codegen-20261011](findings/decode-codegen-20261011.md)). New entries
`fp8_a16_linear_add_decode_v2`, `fp8_a16_gdn_conv_decode_v2` and
`nvfp4_swiglu_a16_act_v2` share the arithmetic, chain order and reduction levels of
their v1 entries. Every new asm site below is a load-form or issue-order change only:

| Source symbol | Instructions | Reference | Status |
| --- | --- | --- | --- |
| `kernels/nvptx/fp8_a16_decode.rs::load_codes_stream` | `ld.global.nc.L1::no_allocate.v2.u32` (E4M3 code pack, not `pure`, so a batch of loads keeps source order) | `load_codes` (`ld.global.nc.v2.u32`); same bytes | Unbuilt, unqualified; opt-in v2 |
| `kernels/nvptx/fp8_a16_decode.rs::load_activation_pairs_nc` | `ld.global.nc.v4.u32` (BF16 activations, read-only path) | `load_activation_pairs` (`ld.global.v4.u32`); input is not written during the launch | Unbuilt, unqualified; opt-in v2 |
| `kernels/nvptx/fp8_a16_decode.rs::lane0_load_nc_u16`, `lane0_load_u16` | predicate `setp.eq.u32` on the lane, `mov.u32 0`, then `@p ld.global.nc.u16` / `@p ld.global.u16`: lane 0 loads the row scale, residual, conv taps and history ahead of the mainloop | `load_scale`, `load_bf16`, `Channel::convolve` loads after the reduction; same addresses and values | Unbuilt, unqualified; opt-in v2. Residual and history use the coherent form because the output may alias the residual and the launch writes history. |
| `kernels/nvptx/fp8_a16_decode.rs::warp_reduce_pair` | two `shfl.sync.down.b32` (offsets 16, 8, 4, 2, 1, full mask) interleaved per level, each followed by its own `add.rn.f32` | `warp_reduce_sum` twice; each value sees the identical shuffle and add sequence | Unbuilt, unqualified; opt-in v2 |
| `kernels/nvptx/nvfp4_swiglu_a16.rs::load_codes_stream`, `load_scale_ordered`, `load_activation_pairs_nc` | `ld.global.nc.L1::no_allocate.v2.u32` codes, `ld.global.nc.u8` K16 scale (non-`pure`), two `ld.global.nc.v4.u32` activations | `load_codes`, `load_scale`, `load_activation_pairs` | Unbuilt, unqualified; opt-in v2 |

Controls: `fp8_a16_linear_add_decode`, `fp8_a16_gdn_conv_decode` and
`nvfp4_swiglu_a16_act` (v1). Expected: bit-identical BF16 outputs and decode tokens.

Static-K FP8 linear-add (2026-10-13, candidate, unbuilt, unmeasured; selector
`MESH_SPECIALIZE_FP8_ADD_DECODE=static`, default `dynamic`). New entries
`fp8_a16_linear_add_decode_k6144` (GDN and attention out) and
`fp8_a16_linear_add_decode_k17408` (MLP down) run `fp8_a16_decode.rs::mainloop_static`
for N % 16 == 0: one code pointer (row 1 at `+K`), a rolled loop of K / 512 iterations,
and per iteration four code loads then two activation loads before the first FMA. The
FMA chains, phase order, reduction and epilogue match `fp8_a16_linear_add_decode`. The
host falls back to the dynamic entry for any other K or N.

| Source symbol | Instructions | Reference | Status |
| --- | --- | --- | --- |
| `kernels/nvptx/fp8_a16_decode.rs::load_codes_ordered` | `ld.global.nc.v2.u32` (E4M3 code pack, default L1 policy, not `pure`, so the iteration's loads keep source order) | `load_codes`; same bytes and instruction | Unbuilt, unqualified; opt-in static |
| `kernels/nvptx/fp8_a16_decode.rs::load_activation_pairs_ordered` | coherent `ld.global.v4.u32` (BF16 activations, not `pure`) | `load_activation_pairs`; same bytes and instruction | Unbuilt, unqualified; opt-in static |
| `kernels/nvptx/fp8_a16_decode.rs::opaque_u32` | `mov.u32` of the K / 512 trip count, so LLVM keeps the loop rolled while ptxas still sees the immediate | none (register move only) | Unbuilt, unqualified; opt-in static |

Control: `fp8_a16_linear_add_decode`. Expected: bit-identical BF16 outputs and decode
tokens.

F02 experimental `fp8_native_prefill.rs` adds native SM120a FP8 MMA, shared
loads/stores and `cp.async` staging with explicit waits/barriers. The independent
FP64 oracle and 32x64x64 launch contract are in `optimizations/feature-f02-prefill.md`.
This first tile uses one shared buffer; double-buffer overlap is not implemented.
No resident dispatch change or throughput claim follows from PTX compilation.

F03 experimental `fp8_swiglu_exact.rs` shares activation decoding across exact
gate/up dots and preserves every BF16 epilogue boundary. Coordinate reads and
existing exact integer arithmetic PTX are covered by the independent composed
reference in `optimizations/feature-f03-fusion.md`. GPU qualification is pending.

F04 experimental `gdn_chunked.rs` implements coefficient/RHS preparation,
triangular solve and output/final-state reconstruction using explicit FP32
arithmetic. Its independent sequential FP64 oracle and supported contracts are
in `optimizations/feature-f04-gdn.md`; GPU/model qualification remains pending.

F05 experimental `attention_online.rs` stages BF16 KV tiles in shared memory,
uses FP32 reductions and online softmax, and preserves causal/GQA addressing.
The independent FP64 oracle, fixed budgets and ABI are documented in
`optimizations/feature-f05-attention.md`. GPU/model qualification is pending.

F06 experimental `kv_fp8.rs` uses CTA shared reductions and explicit FP16,
BF16 and FP32 conversion/arithmetic instructions. The independent logical codec
reference and invalid-row status contract are in `optimizations/feature-f06-kv.md`.
GPU and cache-attention qualification remain pending.

Direct FP8 KV (2026-10-11, `findings/kv-fp8-direct-20261011.md`) adds no new asm
mnemonics. `kv_fp8.rs` exposes its existing `encode_row` body (same `bar.sync`,
`st/ld.shared`, `div.rn`, `cvt.rn.f16.f32`) and its `mul.rn.f32`, `cvt.f32.f16`,
`cvt.rn.bf16.f32` helpers as `pub(super)`. `kv_fp8_append.rs` calls `encode_row`
per CTA (reference: `reference/kv_fp8.rs` codec, plus stage-1 bit equality).
`attention_split_fp8.rs` reuses the `attention_split_math.rs` shared-tile, barrier,
`shfl.sync.bfly`, `ex2.approx` helpers unchanged and dequantizes with the codec
helpers above (reference: stage-1 decode then `attention_split_bf16`, bit equal by
construction). GPU qualification pending.

F02 K64 experiment adds explicit scalar `add.rn.f32` in
`fp8_native_prefill.rs::fp32_add_rn`, combining independent K64 native MMA
partials. Existing shared-copy/barrier/fragment instructions and epilogue remain
shared with the original entry. Independent reference is
`reference/fp8_native_prefill.rs`; both native entries run the same finite-code,
signed/tail/cancellation fixtures without relaxing budgets. NVIDIA PTX FP8 MMA
rounding/order is unspecified. Compilation passes; GPU/model qualification pending.

F09 `gdn_replay.rs` records GDN deltas with the existing explicit
`mul.rn.f32`/`sub.rn.f32`/`add.rn.f32` order, then replays accepted
rows from a retained base using rounded decay and key/update terms. Coordinate
reads and BF16 conversion have independent `reference/gdn_replay.rs` coverage,
anchored against the original ordered recurrence for each accepted prefix.
See `optimizations/feature-f09-mtp-recovery.md` for all pointer/shape contracts.
GPU/model integration and qualification remain pending.


F09 parent GPU qualification now passes exact record and accepted-prefix replay
for widths 1/2/128; all three sanitizer tools are clean. See
`evidence/iterate-20260927/features-f09-1/` for the pinned source/PTX and resources.
This supersedes the primitive's pending-device status above; whole-model recovery
is still pending.


F02 exact split-K experiment in `fp8_verify_exact.rs` factors the existing
nine-INT8-MMA/i64 dot reconstruction into a shared range function. New
`fp8_verify_splitk` reads CTA z to select disjoint K32 ranges and writes i64
partials. `fp8_verify_reduce` reads CTA/thread x, sums partials with existing
`add.s64`, and uses the unchanged i64-to-FP32/scale/BF16 epilogue. The unchanged
independent logical FP64 `projection_reference::linear` validates both raw FP32
and BF16 through `fp8_exact_trial`: all finite code pairs, tails, cancellation,
maximum K and empty split ranges at 2/4/8/16 splits. The full absolute dot bound
is below 2^51 for K<=32768, so partial ordering cannot overflow i64 or introduce
floating reassociation. PTX compilation passes; GPU/model qualification pending.

Split-K follow-up: `evidence/iterate-20260927/splitk-check-1` qualifies all 48
independent raw-FP32/BF16 cases under normal execution and memcheck/racecheck/
synccheck, with zero errors/hazards. `splitk-sweep-1` additionally verifies full
model output/state and forced acceptance/rejection for each 2/4/8/16-way split.
Source `a06b71bfa`; PTX SHA256
`e18df0fb02524af65d00e3b313183da18ce549fce93a65a6a22011ccfc3c6136`.


Exact GPU greedy reduction: `greedy_bf16.rs` has ten assembly sites, fully
listed by function in [GPU greedy inventory](optimizations/gpu-greedy.md#complete-per-assembly-site-inventory-for-parent-integration).
They cover thread/CTA coordinates, two-word warp shuffle for integer winner
keys, nonfinite-index shuffle, 64-byte shared storage declaration/address,
64-bit key and 32-bit invalid-index shared loads/stores, and CTA barrier.
Independent `reference/greedy_bf16.rs` uses direct FP32 comparison and first-index
ties; GPU `greedy-check` additionally compares existing CPU sampling and exact
nonfinite positions. This path changes only token selection, not model arithmetic.
Compilation and GPU qualification are pending; default model execution stays CPU
selection, with full-logit diagnostics retained even when experimenting.


Greedy follow-up: `evidence/iterate-20260927/greedy-check-1` passes77 independent
cases under normal execution and all three sanitizer tools (zero errors/hazards).
Source `11b84609f`; tile/finish24/20registers,64sharedbytes each,0localbytes.
Whole-model selected-token execution and throughput remain under qualification.


## Deep-dive follow-up candidates (not resident dispatch)

`fp8_a16_head.rs` adds eight assembly sites: coordinates, partial_base,
store_partial, load_partial, add_rn, scale_rn, BF16m16n8k16mma, and a CTAbarrier.
Complete site contracts and independent tests are in
[the A16 head inventory](optimizations/a16-head-schedule.md#ptx-inventory-handoff).
`reference/fp8_a16_head.rs` uses logical FP64 products, not fragment execution.
Parent checked A/B/C mappings against NVIDIA PTX ISA9.4 section9.7.16.5.8;
GPU asymmetric fixtures, resource inspection and sanitizers remain required.

`nvfp4_prefill_tiled.rs` adds six sites: coordinate/shared declaration,
cvta+cp.async four-byte/zero-fill copies, commit_group, wait_group0, CTAbarrier,
and shared word load. Complete bounds and publication/reuse contracts are in
[the NVFP4 pipeline inventory](optimizations/nvfp4-prefill-pipeline.md#ptx-inventory-for-parent-integration).
It reuses the previously inventoried native NVFP4 MMA and output-scale sites.
`reference/nvfp4_prefill_tiled.rs` invokes the independent logical decoded-product
reference with bounded candidate shapes. Neither source nor emitted PTX is GPU
qualification, and neither candidate changes current resident dispatch.

## NVFP4 wide prefill experiment

`nvfp4_prefill_wide.rs` adds six assembly sites: shared declaration and coordinates,
CTA barrier, async wait, four-byte zero-filling async copy with global conversion,
async commit, and shared word load. Native block-scaled MMA and BF16 rounding/store
reuse the inventoried `nvfp4_linear.rs` helpers. Two 5760-byte stages are disjoint;
eight warps reuse each A fragment for four adjacent output fragments.
`reference/nvfp4_prefill_tiled.rs` supplies the independent decoded-product FP64
oracle under identical admission bounds. `nvfp4_pipeline_trial.rs` compares both
CTA schedules against that oracle and requires raw/BF16 bit identity with native
`nvfp4_linear`, including N120/128/136 tails. Compilation, GPU resources and
sanitisers remain pending for this new symbol; prior tiled evidence does not qualify it.

Wide follow-up: `evidence/iterate-20260927/nvfp4-pipeline-check-3` at
`475c1b35f` passes33 cases and all three sanitizers with zero errors/hazards.
JIT:62 registers,11520 shared bytes,0 local bytes. Raw/BF16 native-baseline
identity holds for tested fixtures; this does not establish model throughput.

## Teacher-forced row log-prob/top-64 (`kernels/nvptx/row_logprob_topk.rs`)

Entry `row_logprob_topk_bf16`: one 256-thread CTA per logits row. Inline sites are
`mov.u32 %tid.x`/`%ctaid.x` reads, one `.shared` scratch declaration with
`cvta.shared.u64`, `bar.sync 0`, and generic `atom.add.u32` into that shared
scratch. No tensor-core, async-copy or global atomic site. `logprob_math.rs` is
pure Rust (FP32 exp, FP64 ln). Independent oracle: `reference/row_logprob_topk.rs`
(FP64 over the same BF16 logits). The scorer also checks the first four rows of
the first chunk against that oracle on GPU. GPU execution, JIT resources and
sanitizers are pending.

## BF16 split attention v2 (unqualified)

`kernels/nvptx/attention_split_math.rs` adds nine sites: coordinates, static
16KiB shared declaration/address, CTA barrier, shared word store/halfword load,
full-warp butterfly shuffle, approximate exp2, BF16 RNE conversion and FP32
division. Partial/reduce sources only call these helpers. Complete ABI, ownership,
reference and per-site contracts: [attention v2](optimizations/attention-v2.md#complete-assembly-inventory).
Independent FP64 oracle semantics are unchanged. No PTX/GPU evidence yet.

## NInfer BF16 prompt attention (unqualified)

Port of NInfer e31bc99 `prompt_bf16.cuh` (Apache-2.0). Kernel
`attention_prompt_bf16`; launch grid `[ceil(rows/64),24,1]`, block 128, dynamic
shared 98,304 B. All sites are in `kernels/nvptx/attention_prompt_ops.rs`;
`attention_prompt.rs` only calls them. PTX families:
- `global_asm!` `.extern .shared .align 16 .b8 attention_prompt_shared[]` and
  `mov.u32` of its address. This is the crate's first dynamic shared declaration;
  the host must raise the max dynamic shared attribute before launch.
- `mov.u32` from `%ctaid.x/%ctaid.y/%tid.x`.
- `cvta.to.global.u64` + `cp.async.cg.shared.global ... 16`,
  `cp.async.commit_group`, `cp.async.wait_group 0`: Q/K/V staging.
- `st.shared.v4.b32` zero chunk for masked keys and padded Q rows.
- `ld.shared.v4.b32`/`st.shared.v4.b32` plus `cvt.rn.f16x2.f32`: in-place
  BF16->FP16 V rounding of a thread's own chunk (deviation: NInfer does this at append).
- `bar.sync 0`.
- `ldmatrix.sync.aligned.m8n8.x4.shared.b16` (Q A and K B fragments) and
  `.x4.trans` (V B fragments), XOR-swizzled 16-byte chunks.
- `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (QK) and
  `.f32.f16.f16.f32` (PV).
- `ex2.approx.f32` (no ftz), `fma.rn.f32`, `max.f32`, `rcp.rn.f32`.
- `shfl.sync.bfly.b32` offsets 2, 1 (four-lane row-group max/sum).
- `cvt.rn.f16x2.f32` (P operand), `cvt.rn.bf16x2.f32` (output).
Accumulators (`acc[32][4]`, `score[8][4]`, fragments) are indexed only through
the `unroll!` macro's constants; any `.local` depot in emitted PTX is a
regression. Reference: `reference/attention_prompt.rs` gates over the unchanged
FP64 `attention_online_reference` oracle. No PTX/GPU evidence yet. See
[prompt attention](optimizations/prompt-attention-ninfer.md).

## NInfer BF16 prompt attention, software-pipelined variant (opt-in, unmeasured)

Kernel `attention_prompt_bf16_pipelined` (`kernels/nvptx/attention_prompt_pipelined.rs`);
same ABI, grid, block and 98,304 B shared as `attention_prompt_bf16`, selected by
`MESH_SPECIALIZE_PROMPT_ATTENTION_PIPELINE=on`. Every site of the base kernel is reused
through `attention_prompt_ops.rs` (same shared symbol). Two new sites live in the
pipelined file, both with a `const` byte-offset operand:
- `ldmatrix.sync.aligned.m8n8.x4.shared.b16 {..}, [{address} + {off}]` (Q A and K B
  fragments; `ldmatrix_x4::<OFF>`).
- `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {..}, [{address} + {off}]` (V B
  fragments; `ldmatrix_x4_trans::<OFF>`).
Same swizzled bytes as the base kernel's `swizzle_address` loads; the k-step `hi * 128`
and tile-row offsets move into the immediate. See
[finding](findings/prompt-attention-pipeline-20261012.md).

## NInfer BF16 prompt attention, unrolled-staging variant (default 2026-10-16)

Kernel `attention_prompt_bf16_tiled` (`kernels/nvptx/attention_prompt_tiled.rs`); same ABI,
grid, block and 98,304 B shared as `attention_prompt_bf16_pipelined`, selected by
unset `MESH_SPECIALIZE_PROMPT_ATTENTION_TILED` when NInfer and pipeline are enabled;
`off` restores pipelined attention. Qualification evidence: `15f65bfbe`.
Reuses every pipelined-file helper and every
`attention_prompt_ops.rs` site. Two new sites, both in the tiled file:
- `cvta.to.global.u64` once per staged tile (`to_global`), replacing the per-copy conversion.
- `cp.async.cg.shared.global [{destination} + {dst_off}], [{source} + {src_off}], 16;` with
  `const` immediates on both sides (`copy_16::<DST, SRC>`); same 16-byte cg copies and the
  same shared swizzle as `ops::copy_16`.
Finding: [prompt-attention-tiled-20261015](findings/prompt-attention-tiled-20261015.md).

## BF16 split attention, lane-parallel-key verify variant (opt-in, unmeasured)

Kernels `attention_split_fine_bf16_v2[_position]` (`kernels/nvptx/attention_split_v2.rs`);
same ABI, grid `[4,slots,1]`, block 192 and workspace as `attention_split_fine_bf16`,
selected by `MESH_SPECIALIZE_VERIFY_ATTENTION_KERNEL=v2`. New sites, all in that file:
- `.shared .align 16 .b8 attention_split_v2_tiles[49152]` + `mov.u32` of its address
  (K0, K1, V; three BF16 [32,256] tiles).
- `ld.shared.v4.b32` (16-byte K row chunk by lane, V row chunk by lane).
- `shfl.sync.bfly.b32` offsets 16..1 (tile max over 32 lane-owned key scores).
- `shfl.sync.idx.b32` (broadcast lane-owned `p_j` for the PV loop).
Reused through `attention_prompt_ops.rs`: `cp.async.cg.shared.global ... 16`,
`cp.async.commit_group`, `cp.async.wait_group 0`, `st.shared.v4.b32` zero chunk,
`max.f32`, `fma.rn.f32`, `ex2.approx.f32`. Reused from `attention_split_math.rs`:
coordinates, `bar.sync 0`, `shfl.sync.bfly.b32` (final denominator warp_sum). Reference:
unchanged FP64 `attention_online_reference` oracle. See
[finding](findings/verify-attention-v2-20261012.md).

## BF16 paired A/B FP32 candidate (unqualified)

`kernels/nvptx/bf16_ab_decode_fp32.rs`: special-register coordinates; aligned
`ld.global.v4.u32`; `fma.rn.f32`; `add.rn.f32`; full-mask butterfly shuffle;
16-byte shared declaration/address; shared store/load; CTA barrier. Independent
logical FP64 oracle: `reference/bf16_ab_decode_fp32.rs`. ABI and admission
contracts: [BF16 A/B candidate](optimizations/decode-a16-pack.md). Rust PTX
compilation and host checks pass locally; GPU results are pending.

## BF16 paired A/B FP64 candidate (unqualified)

`kernels/nvptx/bf16_ab_decode_fp64.rs` adds eleven inline-asm sites:
`coordinates` (tid/CTA reads), `load8` (`ld.global.v4.u32`), `widen`
(`cvt.f64.f32`), `fma` (`fma.rn.f64`), `add` (`add.rn.f64`), `shuffle`
(full-mask `shfl.sync.bfly.b32`, applied to both FP64 words), `shared_base`
(32-byte aligned shared declaration/address), `store_partial`/`load_partial`
(`st.shared.f64`/`ld.shared.f64`), `narrow` (`cvt.rn.f32.f64`), and the
kernel's `bar.sync 0`. Independent oracle remains
`reference/bf16_ab_decode_fp32.rs`; the extended trial requires exact FP32/BF16
bits against that oracle and the unchanged control on all bounded fixtures.
Per-site evidence and reassociation limits are in
[the FP64 section](optimizations/decode-a16-pack.md#paired-fp64-continuation).
PTX/JIT, GPU, sanitizer, and actual-model qualification are pending.

## Exact FP8 vector16 decode (unqualified)

`kernels/nvptx/fp8_linear_exact_vector16.rs` adds two inline sites:
`coordinates` reads `%laneid`, `%tid.x`, `%ctaid.x`; `load16` issues readonly
`ld.global.v4.u32` for a fully readable aligned 16-byte global span. Integer
products/adds, full-mask paired-word shuffles, rounded conversion and scale
products reuse the unchanged helpers inventoried in `fp8_linear_exact.rs`.
Independent oracle: `reference/projections.rs::linear` (decoded logical FP64).
ABI, bounds, admission, complete fixture coverage and reproduction command:
[vector16 decode](findings/fp8-exact-vector16.md). PTX compilation, JIT resources,
GPU/sanitizer and full-model evidence are pending; no measured speedup.

## Native encoded embedding and F32 GDN parameters

`fp8_embedding_gather` and `gdn_gates_f32_params` add entry points but no new
inline assembly sites. They reuse inventoried indexing/rounding helpers from
`embedding_norm.rs` and `gdn_prepare.rs`; the existing BF16 gate entry calls the
same factored arithmetic body with BF16 loads. Independent oracles are
`reference/fp8_embedding_gather.rs` and `reference/gdn_gates_f32_params.rs`.
See [consumer contract](optimizations/ninfer-parameter-consumers.md) for parameter
order, round-before-norm boundary, alias contract and the nine-case harness.
Host tests and Rust PTX compilation pass; GPU qualification is pending.

Native-consumer qualification update: direct-source-1 and native-final-checks-1 pass all nine parameter cases, same-source model checks and three sanitizers. Racecheck used forced synchronization. All1589 canonical source and GPU tensor hashes match independent evidence; old raw-mspec33-step regression also passes. See optimizations/direct-ninfer-source.md for bounds and source/PTX pins.

## Exact NVFP4 PRMT decode candidate

`nvfp4_decode_exact_prmt` changes only E2M1 packed expansion in the existing
integer-group-dot schedule. Two generic `prmt.b32` instructions per expansion;
coordinate reads and four DP4A group instructions retain the control contract.
Integer scale/reduction and FP32/BF16 epilogue use existing inventoried helpers.
Independent reference/proof: `reference/nvfp4_decode_prmt.rs`; 65,536 controls,
524,288 halfword/neighbour combinations and explicit negative-zero cases.
Exact ABI, bounds and proof hashes are in evidence/nvfp4-prmt-host-proof-20260928.json.
Host tests, Linux-target Clippy and Just PTX compilation pass; GPU/resource/model
qualification is pending. Default remains baseline.

## NVFP4 A16 fused SwiGLU candidate

`kernels/nvptx/nvfp4_swiglu_a16.rs::nvfp4_swiglu_a16` is a Rust port of the
NInfer NVFP4 A16 GEMV decode schedule
`Nvfp4A16GemvSchedule<8, 2, 16, 4, Direct, Default, 2>` with the paired
`Nvfp4SwiGluRows<1>` policy and `Nvfp4SwiGluEpilogue::apply_pair` (Apache-2.0,
pin e31bc99b, `src/ops/linear/nvfp4/nvfp4_a16_gemv.cuh`,
`src/ops/linear_swiglu/nvfp4/`). The pinned decode instance uses `Direct`
scales, not `StagedRaw`, and its seventh parameter is `MinBlocksPerSm`, not a
phase unroll. Each warp owns one channel: its gate row and its up row. Launch:
grid `ceil(channels / 8)`, block 256, no shared memory, `width % 16 == 0`.
Full 512-value phases are unrolled by two. A partial tail phase is lane-guarded,
and tail channels exit warp-uniformly. NInfer uses one fused `[2I, K]` matrix
with one alpha, M128x4-swizzled scales, and a permuted row order. Here, gate and
up are two row-major matrices, each with its own inverse divisor, and the
scales are already unswizzled by the native view. The legacy entry retains its
15-argument ABI and six diagnostic/activation outputs. The stream entry
`nvfp4_swiglu_a16_act` in the same module shares the inline mainloop, reductions,
SiLU product, and BF16 conversion, but writes only one BF16 activation per channel.
Its 10-argument ABI is `(input: *const u16, gate_codes: *const u8,
gate_scales: *const u8, up_codes: *const u8, up_scales: *const u8,
activation: *mut u16, channels: u32, width: u32, gate_inv: f32, up_inv: f32)`.
Both entries use the geometry above; `probes.rs` already includes their module.
PTX families:
- `mov.u32` from `%tid.x` and `%ctaid.x`: coordinates.
- `ld.global.nc.v2.u32`: one 8-byte pack of 16 E2M1 codes per row per phase
  (`load_nvfp4_codes<Default, 16>`).
- `ld.global.nc.u8`: one direct E4M3 K16 scale per lane per row per phase.
- `ld.global.v4.u32` (x2, `+16`): sixteen BF16 activations as eight BF16x2 words.
- `cvt.u16.u32`, `cvt.rn.f16x2.e4m3x2`, `mov.b32 {lo, hi}`, `cvt.f32.f16`:
  exact E4M3 scale decode (`decode_nvfp4_e4m3`). Requires SM89+.
- `mov.b32 {b0, b1, b2, b3}`, `cvt.rn.f16x2.e2m1x2`, `mov.b32 {lo, hi}`,
  `cvt.f32.f16`: exact E2M1x2 decode (`decode_nvfp4_e2m1x2`). The low nibble
  goes to `.x`. Requires SM100a/SM120a and PTX ISA 8.6+.
- `mul.rn.f32`: `coefficient = e4m3(scale) * inverse_divisor`, `code * coefficient`,
  and the final `silu(gate) * up`.
- `fma.rn.f32`: four chains per row; pair `p` feeds `(2p) & 3` and `(2p + 1) & 3`.
- `add.rn.f32`: chain sum 0..3 in order, then reduction adds.
- `shfl.sync.down.b32` with offsets 16, 8, 4, 2, 1 and a full mask:
  `warp_reduce_sum` (lane 0 result).
- `cvt.rn.bf16.f32`: BF16 RN gate, up, and activation outputs in the legacy
  entry; only the activation conversion/store in the stream entry.
Accumulators use constant indices only. Any `st.local`/`ld.local` or nonzero
`.local` depot in the emitted PTX is a regression. SiLU keeps the shared Rust
arithmetic, not NInfer's `x / (1 + expf(-x))`. Gate/up BF16 and raw outputs are
still written by the legacy entry because the resident path returns them. Stream
launches use the activation-only entry and extend only `post.x` and
`mlp4.act.values` lifetimes. The separate-path planner buffers and legacy
operator checks remain intact. Activation arithmetic is unchanged; emitted PTX
bit identity, spill absence, GPU safety, and performance need parent validation.
No build or GPU run was performed for the single-output change. The earlier
prototype (one row per warp, scalar byte loads, 35% slower than separate kernels)
does not carry over. The independent logical FP64 dot/SwiGLU oracle is
`reference/nvfp4_swiglu_a16.rs`; the real/synthetic harness is
`src/kernels/cuda/nvfp4_swiglu_a16_operator/`. The explicit
`MESH_SPECIALIZE_NVFP4_MLP_SCHEDULE=a16-swiglu` dispatch is legacy-only, one
row, and `past > 0`. Source/PTX inventory is not compilation or GPU
qualification. Host build, PTX, real/synthetic GPU cases, three sanitizers,
whole-model quality, and timings are pending; baseline remains the default.
See [NVFP4 A16 SwiGLU](findings/nvfp4-a16-swiglu.md).

## NVFP4 A16 down-projection linear-add decode

`kernels/nvptx/nvfp4_a16_linear_add.rs::nvfp4_a16_linear_add_decode_k17408` is the
NInfer d44ab584 NVFP4 A16 GEMV with `LinearResidualAddEpilogue` at static K = 17408
(N % 16 == 0). It adds no new PTX family: the mainloop (`phase_pair_v2`), `chain_sum`,
`warp_reduce_pair`, `lane0_load_u16`, `add.rn.f32` and `cvt.rn.bf16.f32` are the
inventoried `nvfp4_swiglu_a16` / `fp8_a16_decode` helpers, with those helpers' visibility
widened to `pub(super)`. Epilogue: `out = bf16_rn(total + f32(residual))`, one rounding.
ABI `(input, codes, scales, residual, out, n, inverse_divisor)`, grid `n/16`, block 256.
Default promotion approved 2026-10-16: unset selects `a16-add` where admitted;
explicit `off` restores the quantized path. Arithmetic matches NInfer d44ab584,
with no activation quantization at M=1. Teacher-forced decode NLL delta +0.0061,
95% CI [-0.0150, +0.0273]; decode +1.4% at 512 and +1.4% at 8K.
Operator check: `xtask specialize nvfp4-a16-down-check`. PTX has no `.local`;
ptxas reports 47 registers, no spill. Operator and sanitizer runs are clean.
See [qualification evidence](evidence/nvfp4-a16-down-20261016/README.md) for
the retained greedy divergence and quality limitations.

## FP8 A16 decode linear-add (unqualified)

`kernels/nvptx/fp8_a16_linear_add.rs::fp8_a16_linear_add_decode` ports the NInfer
T=1 FP8 linear-add (Apache-2.0, pin e31bc99b,
`src/ops/linear_add/fp8/fp8_linear_add_decode.cu`: `Fp8A16GemvSchedule<8, 2, 8,
4, Default, 2, 2>` with `LinearResidualAddEpilogue`). It reuses the
`fp8_a16_decode.rs` mainloop, chain sum, and warp reduction unchanged; that file
now exposes them as `warp_rows`, `mainloop`, and `chain_total`, and the PTX of
`fp8_a16_decode` keeps the same instruction families. Launch: grid `ceil(n / 16)`,
block 256, no shared memory, `k % 256 == 0`. ABI `(input, weight, weight_scale,
residual, out, n, k)`. New PTX sites:
- `ld.global.u16`: one BF16 residual value per output row, read by lane 0 before
  it writes the same row (coherent load, since `out` may alias `residual`).
- `fma.rn.f32`: `fma(total, row_scale, f32(residual))`. This is nvcc's default
  `-fmad=true` contraction of `total * scale` (`fp8_a16_gemv.cuh:180`) followed by
  `value + residual.load(row, 0)` (`epilogue.cuh:17`).
- `cvt.rn.bf16.f32`: one BF16 RN store (`LinearBf16Output::store`).
Inherited sites (`mov.u32` coordinates, `ld.global.nc.v2.u32`, `ld.global.v4.u32`,
`ld.global.nc.u16`, FP8x2 decode, chain `fma.rn`/`add.rn`, `shfl.sync.down`) are
listed under F01. Accumulators use constant indices only. Any `st.local`/`ld.local`
or nonzero `.local` depot in the emitted PTX is a regression. The independent
oracle is the logical FP64 dot plus residual with no intermediate rounding, as in
NInfer's `tests/ops/linear_add/linear_add_test_common.cpp`. That oracle is not
written yet. PTX compilation, GPU cases, sanitizers, quality, and timing are
pending. See [FP8 decode linear-add](findings/fp8-a16-linear-add.md).

## NInfer GDN decode fusions

Selected by `MESH_SPECIALIZE_GDN_FUSION_SCHEDULE=ninfer` (the current default;
`separate` retains the unfused path), stream decode with one row. Ports of
Apache-2.0 NInfer e31bc99b. The QKV/Z fusion extension below is edit-only and has
no new PTX compilation, GPU, sanitizer, quality, or timing evidence. Accumulators use
constant indices only; any `st.local`/`ld.local` or nonzero `.local` depot in the
emitted PTX is a regression.

| Source symbol | Operation | Required target | Reference | Status |
| --- | --- | --- | --- | --- |
| `kernels/nvptx/gdn_norm_gating_ninfer.rs::gdn_norm_gating_ninfer` | `%tid.x`/`%ctaid.x`/`%nctaid.x` reads; `.shared` 196-byte scratch with `st.shared.f32`/`ld.shared.f32` and `bar.sync 0`; `ld.global.nc.v4.u32` (A row, B row, norm weight) and coherent `ld.global.v4.u32` (activation); `fma.rn.f32` dot and square accumulation and `a * inv + bias`; `mul.rn.f32`, `add.rn.f32`, `div.rn.f32`; `rsqrt.approx.f32`; full-mask `shfl.sync.down.b32` warp sums (shared with `fp8_a16_decode`); `cvt.rn.bf16.f32`; shared `gate_values` ex2/lg2 sites | SM120a | Pinned `bf16_gdn_norm_gating_proj_27.cu` (Tile 1, 512 threads); compare against `embedding_norm_bf16` + `bf16_linear_decode` + `gdn_gates*` and a logical FP64 reference with tolerance, since dots are FP32 and reassociated | Unbuilt, unqualified. Launch grid `[value_heads]`, block 512 |
| `kernels/nvptx/fp8_a16_gdn_conv.rs::fp8_a16_gdn_conv_decode` | Inherits the `fp8_a16_decode` mainloop, chain sum, and warp reduction unchanged; adds `mul.rn.f32` row scale, four chained `fma.rn.f32` convolution taps, `cvt.rn.bf16.f32` output and history stores, plain global BF16 loads/stores of the three-row history, shared FP64 Rust SiLU; Z warps use their separate matrix and only scale/BF16 RN stores | SM120a | Pinned `fp8_gdn_conv_fused.cu` (`launch_snapshot_decode`) and `gdn_conv.cuh`; compare QKV against `fp8_a16_decode` + `causal_conv4_bf16` and Z exactly against standalone `fp8_a16_decode` | QKV/Z extension unbuilt, unqualified. Launch grid `[ceil((n + z_rows) / 16)]`, block 256; Qwen has 10240 QKV + 6144 Z = 16384 rows, 1024 CTAs |

See `stream_forward/gdn_fusion.rs` for the replaced stream ops and planner lifetime
changes. kb: no findings file yet; this inventory row is the only record.

QKV/Z extension, 2026-10-04: the 12-argument ABI is `(input: *const u16,
weight: *const u8, weight_scale: *const u16, conv_weight: *const u16,
history: *mut u16, out: *mut u16, z_weight: *const u8, z_scale: *const u16,
z_out: *mut u16, n: u32, k: u32, z_rows: u32)`. Weights remain separate resident
objects, not physically concatenated. Each two-row warp selects one matrix;
the host rejects odd QKV boundaries, different K, non-FP8 weights, misalignment,
or either projection failing A16 admission. Loads clamp to the last row of
their own segment and stores guard that segment's extent. Z preserves the same
mainloop, ordered four-chain sum, down-shuffle reduction, `mul.rn.f32` scale
multiply, and `cvt.rn.bf16.f32` rounding as standalone A16. No Z FP32 diagnostic
output is written because stream execution consumes only `gdn.z.values`.

An admitted fused call removes the standalone Z projection launch, in addition
to the already replaced QKV projection, convolution, and history copy. Shared
FP8 input preparation now runs only on fallback, avoiding an unused quantization
launch when `ReuseInput` is selected. `gdn.z.values` starts at the QKV template
step, alongside `gdn.conv.values`; its last use and size stay unchanged. The
template retains all fallback buffers. Planner tests cover Z disjointness from
every buffer live at this earlier write and reject every missing required name
before mutation. The `separate` schedule does not widen lifetimes.

Decay elimination is skipped. Fused gating and recurrence selectors are
independent, and the fused gating output can feed either `gdn_recurrent_ninfer`
or baseline `gdn_recurrent`, both consuming precomputed decay. Removing it needs
a fused-only recurrence variant and conditional producer/consumer dispatch.
The norm/gating ABI, 12-argument NInfer recurrence ABI, baseline recurrence, and
`separate` outputs stay unchanged. Parent qualification must rebuild PTX, check
for local spills, compare exact Z BF16 words and QKV/history, run planner tests
and sanitizers, and measure the launch reduction. No speedup is claimed here.

## Native packed MTP continuation

The earlier synthetic-only FC and Q4 entries are historical. Real packed FC
now passes sparse and bounded dense, all-row BF16 comparisons with two poison
repeats under normal execution and all three sanitizers. See
[resident FC evidence](findings/native-mtp-q8-fc-resident.md). Real Q4 now passes
all 131072 proposal rows against independent scheduled FP32/BF16 and FP64
references, with two poisons and all three sanitizers. Its signed map remains
separate from the 248320-token target vocabulary. See
[resident Q4 evidence](findings/native-q4-operator-qualification.md).
Neither result qualifies arbitrary activations, complete native MTP or model
throughput.

| Source symbol | Instructions / reused sites | Reference | Status |
| --- | --- | --- | --- |
| `native_mtp_q8_projection/instructions.rs` | CTA/thread coordinates; CTA barrier; async commit/wait; shared halfword, word and vector FP32 loads/stores; global noncoherent scale load/address conversion; full-mask indexed shuffle; signed-code/BF16 and FP16 conversions; ldmatrix.x2; BF16 m16n8k16 MMA; FP32 FMA/add; uniformly predicated odd-warp store/barrier; BF16 RNE | Independent `reference/native_mtp_q8_projection.rs`, bounded half-unit G32 dot proof, scale-FMA and ordered four/eight-split reduction; mutation tests in the host projection module | Source reviewed; host build, Rust PTX, all-row real-parent execution and sanitizers pending |
| `native_mtp_q8_projection/staging.rs` | Four/eight-split shared allocation/address conversion; aligned vector16 cp.async.cg code copies, cp.async.ca activation/scale copies and zero-fill | Same independent projection reference, complete parent planes, five distinct columns and exact all-row two-poison gates | Unqualified; physical QKV/gate-up/output/down parents, not substitute logical-row geometry |

The bounded reference proves exact representability of each unscaled G32 dot
for these fixtures. It does not certify internal MMA summation for arbitrary
BF16 activations. Scale-FMA order and split reduction remain part of the gate.

Q8 execution update: Rust PTX and host builds pass. All 16 real physical-parent
cases pass exact all-row two-poison BF16 checks under normal execution,
memcheck and synccheck. Racecheck hit the 1200-second bound without a completed
report and is not qualified. The table's original pending status is historical;
see [Q8 projection evidence](findings/native-mtp-q8-projections.md) for hashes,
retained failures and the remaining partitioned racecheck gate. No arbitrary
activation, complete native MTP or model-throughput claim follows.

Partitioned Q8 racecheck recovery now passes all original indices 0 through 15
exactly once in eight bounded processes. Every process exits 0 with zero hazards,
errors or warnings and the unchanged all-row two-poison BF16/hash gates pass.
PTX is unchanged; the case-selection executable and source are separately pinned
in trial C. The full-matrix timeout and interrupted trial remain preserved.
This closes bounded operator sanitizer coverage, not arbitrary-activation,
complete native MTP or whole-model performance qualification.

## Native MTP activation kernels (unqualified)

| Source symbol | Instructions / reused sites | Reference | Status |
| --- | --- | --- | --- |
| `kernels/nvptx/mtp_source_ops.rs::native_mtp_attention_gate` | `block_and_thread` reads `%ctaid.x` and `%tid.x`; exact BF16-to-FP32 bit decode; `source_exp` uses `ex2.approx.ftz.f32` on `value * LOG2_E`; `source_sigmoid` uses `div.rn.f32`; `multiply_rn` uses `mul.rn.f32`; `encode_bf16` uses `cvt.rn.bf16.f32`; count-guarded BF16 write | Independent mathematical FP64 sigmoid/product and direct BF16 RNE in `reference/native_mtp_activation.rs`; trial in `src/kernels/cuda/native_mtp_activation_trial.rs` | Inventory only; host build/tests, device PTX/JIT, GPU execution/resources/sanitizers, pinned-source arithmetic and full-model qualification pending |
| `kernels/nvptx/mtp_source_ops.rs::native_mtp_silu_mul` | Reuses the same coordinate, BF16 decode, exponential, multiply and BF16 RNE sites; `source_silu` uses its own `div.rn.f32` site; count-guarded BF16 write | Independent mathematical FP64 SiLU/product and direct BF16 RNE in `reference/native_mtp_activation.rs`; same activation trial | Inventory only; host build/tests, device PTX/JIT, GPU execution/resources/sanitizers, pinned-source arithmetic and full-model qualification pending |
| `kernels/nvptx/mtp_source_ops.rs::native_mtp_silu_mul_paired` | Same coordinate, BF16 decode, `source_silu`, `multiply_rn` and BF16 RNE sites as `native_mtp_silu_mul`; reads gate and up from one fused `[gate | up]` row (row = index / width) instead of two split buffers; count-guarded BF16 write | Same reference as `native_mtp_silu_mul`; bit-identity checked through native MTP4 token md5 | Default in the native MTP feed-forward since 2026-10-11; GPU md5/sanitizer runs pending |
| `kernels/nvptx/mtp_source_ops.rs::native_mtp_gather_columns` | Special-register thread/block coordinate; count-guarded BF16 load from a strided QKV row (two column ranges joined at `split`) and BF16 store; pure copy, no arithmetic | Replaces per-row `cuMemcpyDtoD_v2` slicing for native MTP query/gate, key and value; bit-identity checked through native MTP4 token md5 | Default in native MTP attention since 2026-10-11; GPU md5/sanitizer runs pending |
| `kernels/nvptx/mtp_source_ops.rs::native_mtp_concat_rows` | Special-register thread/block coordinate; count-guarded BF16 load from one of two row-major inputs and BF16 store; pure copy, no arithmetic | Replaces two per-row `cuMemcpyDtoD_v2` copies per row in the native MTP stem (embedding | hidden FC input); bit-identity checked through native MTP4 token md5 | Default in native MTP stem since 2026-10-11; GPU md5/sanitizer runs pending |
| `kernels/nvptx/mtp_small.rs::{mtp_small_embedding,mtp_small_concat,mtp_small_split,mtp_small_swiglu,mtp_small_residual}` | Reuses the thread and block register reads and control arithmetic. Concat and QKV split use `ld.global.v4.u32` and `st.global.v4.u32` for one aligned eight-BF16 copy per lane. Residual add uses two of those vector loads and one vector store; the intervening FP32 add and BF16 rounding are unchanged. Embedding reads four FP8 codes together and writes two BF16 pairs. SwiGLU reads and writes BF16 pairs while calling the scalar SiLU on each channel. All entries reuse the grid dependency wait and trigger. | Direct CUDA comparison against scalar controls, including separate Q, gate, K, and V checks; `ports-1/mtp-small/proof/witness.log` on Carrack | Single-row native MTP default; `MESH_SPECIALIZE_MTP_SMALL=off` restores the original entries. Zero spills and all four Compute Sanitizer tools clean. |
| `kernels/nvptx/mtp_norm.rs::{mtp_small_embedding_norm,mtp_small_residual_norm}` | Reuses the control's lane mapping, shared partials, reduction tree, rounded arithmetic, and grid dependency instructions. Nullable output pointers skip only writes to discarded planes. | Same witness; checks the BF16 residual/sum, BF16 normalized, and FP32 raw planes, then checks the live outputs with optional planes omitted. | Same single-row selector, gated by the existing wide norm setting. |

Both entries require NVPTX with BF16 RNE conversion support and a 256-thread
CTA. Each lane uses `block * 256 + thread`, returns before input reads or output
writes when `index >= count`, and otherwise owns one output element. Equal-sized
BF16 input/output arrays must cover `count`. There are no shared-memory,
barrier, shuffle, tensor-core or async-copy sites in this source.

The device computes sigmoid or SiLU in FP32, multiplies the activation by the
decoded BF16 factor with `mul.rn.f32`, then rounds that single product to BF16.
It does not round the activation separately to BF16. The exponential scaling
multiply and denominator addition are Rust FP32 expressions, not additional
explicit rounded inline-PTX sites. `source_exp` is approximate and FTZ; its name
does not establish identity with pinned Ninfer `expf` or binary equivalence.

The independent reference instead uses stable FP64 sigmoid/SiLU, an FP64 product,
and direct FP64-to-BF16 RNE without an intermediate FP32 rounding boundary.
Its signed-zero, midpoint-sensitive and bounded finite-BF16 fixtures test the
mathematical single-product rounding contract, not the device exponential's
instruction schedule or pinned Ninfer arithmetic. The present trial requests
exact BF16 comparison with zero tolerance and two distinct output-poison repeats
for both entries. These are trial requirements, not observed results. No build,
host test, emitted PTX, GPU or sanitizer evidence was collected for these kernels
in this inventory update. Complete native MTP, full-model quality/performance,
source equivalence and runtime admission remain unqualified; prior packed
FC/Q4/Q8 operator results do not qualify these activations.

## FP8 A16 sliced-K MMA head (unqualified, opt-in)

Opt-in only via `MESH_SPECIALIZE_HEAD_SCHEDULE=mma` (default `gemv`), stream output
head with one row. Port of Apache-2.0 NInfer e31bc99b
`src/ops/linear/fp8/fp8_a16_sliced_k_mma.cuh` as selected by
`shapes/n248320_k5120.cu` for T<=8: `Fp8ScheduleInstance<Fp8A16SlicedKMmaSchedule<16,
8, 1>, 5120, 8>` (16 K warps, 64-value warp K slices, 1,024-value K groups, 5 groups,
one stage, ca activations, cg codes, ActiveOnly staging, identity epilogue). Launch
grid `[15520, 1, 1]`, block 512, 32,768 static shared bytes, no dynamic shared, no
scratch. ABI `(input, weight, weight_scale, out, unrounded)`. No PTX compilation, GPU
case, sanitizer, quality, or timing evidence exists yet. Accumulators are one
`[f32; 4]` with constant indices; any `st.local`/`ld.local` or nonzero `.local` depot
in the emitted PTX is a regression. Upstream's `__launch_bounds__(512, 1)` has no
Rust equivalent here; check the JIT register count stays at or below 128.

| Source symbol | Operation | Required target | Reference | Status |
| --- | --- | --- | --- | --- |
| `kernels/nvptx/fp8_a16_head_mma.rs::fp8_a16_head_mma`, `::fp8_a16_head_mma_rows` (1..=8 token columns, same asm set) and `fp8_a16_head_mma/ptx.rs` | `%tid.x`/`%ctaid.x` reads; `.shared .align 16` 32,768-byte staging/partial union; `cvta.to.global.u64` with `add.s64` byte offsets; `cp.async.cg.shared.global` 16-byte code copies and `cp.async.ca.shared.global` 16-byte activation copies with src-size 16/0 zero fill; `cp.async.commit_group`/`wait_group 0`; `bar.sync 0` (including a predicated odd-warp `st.shared.v4.f32` before an unconditional barrier); `ld.shared.u16` code pairs; `cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16` + `cvt.rn.bf16x2.f32` exact E4M3x2 to BF16x2 widening; `ldmatrix.sync.aligned.m8n8.x2.shared.b16`; `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`; `st.shared.v4.f32`/`ld.shared.v4.f32` split-K partials; `add.rn.f32` reduction; `ld.global.nc.u16` BF16 row scales; `shfl.sync.idx.b32`; `mul.rn.f32` scale; `cvt.rn.bf16.f32` + `st.global.b16` logits; `st.global.f32` pre-rounding product | SM89+ (e4m3x2 conversion), SM120a target | Pinned sliced-K schedule; compare against `fp8_a16_decode` and a logical FP64 dot times BF16 scale with tolerance, since MMA fragment order and the 16-way split-K reduction differ from the GEMV chains | Built (PTX `85f17cce...`, 0 `.local`); opt-in `MESH_SPECIALIZE_HEAD_SCHEDULE=mma`, whole-model tokens identical to the GEMV head in `perf-mg-20261004-q` (+0.1% decode); no standalone oracle check or sanitizer run |

Split-K stays inside each CTA (no second kernel, no atomics): odd warps publish their
fragment, each even warp adds its odd partner, even warps 2..14 publish, then warp 0
adds slots 2, 4, ..., 14 in order, multiplies by the BF16 row scale once, and stores.
kb: no findings file yet; this inventory row is the only record.

## Opt-in NInfer A8 prefill

| Source symbol | Operation | Required target | Reference | Status |
| --- | --- | --- | --- | --- |
| `kernels/nvptx/fp8_a8_prefill.rs::fp8_a8_prefill_ninfer` and child modules | 64x128x128 E4M3 A8 GEMM, 2x4 warps, two `cp.async.cg` stages with zero fill, XOR16 swizzle, x4/x2 `ldmatrix`, m16n8k32 FP32 MMA, ping-pong K32 fragments, explicit RN row/weight scale multiplies, shared BF16 pairs and global vector16 stores, extra FP32 output | SM120a | NInfer e31bc99b `fp8_a8_mma.cuh`, `fp8_instances.cuh`, shape crossovers; existing independent FP8 logical-dot oracle for parent qualification | Unbuilt, unqualified. Opt-in `MESH_SPECIALIZE_FP8_PREFILL_SCHEDULE=ninfer`; [contract](findings/fp8-a8-prefill-port.md). PTX local-depot, GPU, sanitizer, quality, and timing checks NOT RUN |
| `kernels/nvptx/fp8_a8_prefill_tma.rs::fp8_a8_prefill_tma` | TMA form of the 64x128x128 E4M3 A8 GEMM (one 64-token and one 128-row SWIZZLE_128B box per K128 stage, 2x4 MMA warps, thread 0 issues tiles, three stages, 74,816 B dynamic shared, no static shared). Adds no new asm: `cp.async.bulk.tensor.2d` load, `mbarrier.init/arrive/arrive.expect_tx/try_wait.parity`, `fence.mbarrier_init`, `bar.sync 0`, `bar.sync 1, 256`, `bar.warp.sync`, special-register reads and the extern dynamic shared base are reused from `nvfp4_a4_swiglu_tma/ptx.rs`; x4/x2 `ldmatrix` and m16n8k32 E4M3 MMA reused from `fp8_a8_prefill/instructions.rs`; epilogue asm (`mul.rn.f32` x2, `cvt.rn.bf16.f32`, `st.shared.b32`, `ld.shared.v4.b32` + `st.global.v4.b32`) reused via `#[path]` include of `fp8_a8_prefill/epilogue.rs` | SM120a | NInfer d44ab584 `fp8_a8_tma_mma.cuh` `Fp8A8TmaMmaSchedule<64,128,128,2,4,3,1>`; `fp8_a8_prefill_ninfer` as bit-exact control (same swizzled shared layout, MMA order, epilogue) | Default for FP8 A8 prefill wherever `fp8_a8_prefill_ninfer` is admitted (token-identical on pg19-512/wiki-2k/pg19-8k, memcheck/synccheck/racecheck clean 2026-10-09; `MESH_SPECIALIZE_FP8_PREFILL_TMA_SCHEDULE=cp-async` control) |
| `kernels/nvptx/fp8_a8_swiglu.rs::fp8_a8_swiglu_prefill` and `fp8_a8_swiglu/staging.rs` | Fused gate/up 64x128x128 two-stage GEMM, 64 output channels/CTA; reuses `fp8_a8_prefill::instructions` asm unchanged (static 49152 B shared declaration, CTA/thread reads, `bar.sync`, `cp.async.wait_group`, x4/x2 `ldmatrix`, m16n8k32 E4M3 MMA); `cvta.to.global.u64` + `cp.async.cg.shared.global` 16B zero fill and `cp.async.commit_group` copied from `fp8_a8_prefill/staging.rs`, with W rows gathered from two tensors (per 32-row warp block, 16 gate rows then the matching 16 up rows) | SM120a | NInfer Apache-2.0 e31bc99b `fp8_linear_swiglu_a8.cu`, `token_major_mma_epilogue.cuh`; two `fp8_a8_prefill_ninfer` launches plus `mlp_silu_product` as control (control rounds gate/up to BF16 first; fused rounds once) | Default since 2026-10-08; decode-mode gate PASS |
| `kernels/nvptx/fp8_a8_swiglu/epilogue.rs` | `mul.rn.f32` x2 per branch (`acc * row_scale`, then `* weight_scale`, same sequence as `fp8_a8_prefill` `scale`), `mul.rn.f32` for `silu(gate) * up`; local FP32 silu `mul.rn.f32` by -log2(e), `ex2.approx.f32`, `add.rn.f32`, `div.rn.f32` (copied from `nvfp4_a4_swiglu/epilogue.rs`); `cvt.rn.bf16.f32` once per output with `st.shared.b32` pair staging (row stride 72 elements); `ld.shared.v4.b32` + `st.global.v4.b32` 16B vector stores guarded by M; no FP32 raw output | SM120a | Same as above | Default since 2026-10-08; decode-mode gate PASS |
| `kernels/nvptx/fp8_a8_swiglu_tma.rs::fp8_a8_swiglu_prefill_tma` | TMA form of the fused gate/up 64x128x128 SwiGLU GEMM (one 64-token activation box and eight `[128 B, 16 row]` SWIZZLE_128B weight boxes per K128 stage: per 32-row warp block, 16 gate rows then the 16 up rows of the same channels; thread 0 issues; three stages, 24,576 B each; 74,816 B dynamic shared, no static shared). Adds no new asm: `cp.async.bulk.tensor.2d` load, `mbarrier.init/arrive/arrive.expect_tx/try_wait.parity` (expect_tx = 24,576 B per stage), `fence.mbarrier_init`, `bar.sync 0`, `bar.sync 1, 256`, `bar.warp.sync`, special-register reads and the extern dynamic shared base are reused from `nvfp4_a4_swiglu_tma/ptx.rs`; x4/x2 `ldmatrix` and the legacy m16n8k32 E4M3 MMA reused from `fp8_a8_prefill/instructions.rs`; epilogue asm reused via `#[path]` include of `fp8_a8_swiglu/epilogue.rs` | SM120a | NInfer Apache-2.0 e31bc99b `fp8_linear_swiglu_a8.cu`, `token_major_mma_epilogue.cuh` and d44ab584 `fp8_a8_tma_mma.cuh`; `fp8_a8_swiglu_prefill` as bit-exact control (same swizzled shared layout, MMA order, epilogue) | NOT BUILT, ptxas/GPU/sanitizer NOT RUN. Opt-in `MESH_SPECIALIZE_FP8_SWIGLU_TMA=on`, default `off`; [finding](findings/fp8-swiglu-tma-20261012.md) |
| `src/kernels/cuda/stream_forward/fp8_swiglu_prefill_tma.rs` | Host only (no asm): u8 rank-2 `[k, rows]` SWIZZLE_128B tensor maps, boxes `[128, 64]` (activation) and `[128, 16]` (gate, up), launched with 74,816 B dynamic shared | n/a | `fp8_prefill_tma.rs::Fp8Tma::map` | NOT BUILT. Same status as the kernel row above |

F09 stream rollback (increment 3): `gdn_replay.rs::gdn_recurrent_record` and
`gdn_replay_state` are now launched from `src/kernels/cuda/stream_forward/gdn_record.rs`
in the stream verify forward (record, `grid=[value_heads,1,1]`, `block=[width,1,1]`,
no dynamic shared) and in `fold_gdn` (replay, same launch shape, rows 1..=5). No PTX
source or instruction changed; the existing `mul.rn/add.rn/sub.rn.f32` and CTA/thread
reads keep their F09 reference (`reference/gdn_replay.rs`). Stream integration is
unbuilt and not GPU-run; see `findings/stream-native-mtp-speculation.md` Increment 3.

## NInfer small-token A16 sliced-K verify projections (unqualified, opt-in)

`kernels/nvptx/a16_verify.rs` (children `a16_verify/{common,extra_ptx,fp8,nvfp4}.rs`) ports
NInfer's small-T A16 sliced-K Tensor Core projections (Apache-2.0, pin e31bc99b,
`src/ops/linear/{fp8/fp8_a16_sliced_k_mma.cuh,nvfp4/nvfp4_a16_sliced_k_mma.cuh}`). Entries,
all `2 <= tokens <= 8` (stream admission is 2..=5), static shared only, no scratch, no atomics:

| Entry | Schedule | Grid / block | Static shared | ABI |
| --- | --- | --- | --- | --- |
| `fp8_a16_small_t_w16s1` | `Fp8A16SlicedKMmaSchedule<16, 8, 1>`, K=5120 | `[n/16]` / 512 | 32,768 | `(input, weight, scale, out, unrounded, n, k, tokens)` |
| `fp8_a16_small_t_w8s2` | `<8, 8, 2>`, K=6144 and K=17408 | `[n/16]` / 256 | 32,768 | same |
| `nvfp4_a16_small_t_w4s2` | `Nvfp4A16SlicedKMmaSchedule<4, 8, 2>`, K=17408 down | `[n/16]` / 128 | 12,800 | `(input, codes, scales, out, unrounded, n, k, tokens, alpha)` |
| `nvfp4_swiglu_small_t_w8s2` | `<8, 8, 2>` + `Nvfp4SwiGluRows<8>`, K=5120 | `[channels/8]` / 256 | 25,600 | `(input, gate codes, gate scales, up codes, up scales, out, channels, k, tokens, gate alpha, up alpha)` |
| `fp8_a16_small_t_w4v16_segments` | `fp8_a16_small_t_w16s1` arithmetic (16 virtual K slices) on NInfer's `<4, 16, 7>` 128-thread CTA, up to 3 output segments, `k % 1024 == 0` | `[sum(n)/16]` / 128 | 8,192 | `(input, {weight, scale, out, unrounded, n} x 3, k, tokens)`; unused segments pass `n = 0` |

| Source symbol | Operation | Required target | Reference | Status |
| --- | --- | --- | --- | --- |
| `a16_verify/fp8.rs`, `common.rs`, and the shared `fp8_a16_head_mma/ptx.rs` wrappers | `cp.async.cg` 16-byte code copies, `cp.async.ca` 16-byte zero-filled activation copies (src-size 16/0 for inactive token columns), `commit_group`, `wait_group 0`, `bar.sync 0` (predicated odd-warp `st.shared.v4.f32` before an unconditional barrier), `ld.shared.u16`, `cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16` + `cvt.rn.bf16x2.f32` exact widening, `ldmatrix.sync.aligned.m8n8.x2.shared.b16`, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, `shfl.sync.idx.b32`, `ld.global.nc.u16` row scales, `add.rn.f32`/`mul.rn.f32`, `cvt.rn.bf16.f32` + `st.global.b16`, `st.global.f32` | SM89+, SM120a target | Same as the head port: FP64 logical dot times BF16 scale with tolerance; BF16 MMA fragment order and the K-warp split-K differ from the GEMV chains | Source only |
| `a16_verify/extra_ptx.rs` | per-entry `.shared .align 16 .b8 a16_verify_*_tile[N]` (names above); `cp.async.wait_group 1` (two-stage); `cp.async.ca.shared.global ..., 4` four-byte scale groups; `ld.shared.u8`; `cvt.rn.f16x2.e2m1x2` + `cvt.f32.f16` + `cvt.u16.u32` + `cvt.rn.f16x2.e4m3x2` + `mul.rn.f32` + `cvt.rn.bf16x2.f32` (`nvfp4_scaled_pair_bf16`: exact for finite codes) | SM100a/SM120a for E2M1 | Same reference; NVFP4 weight scales in NInfer's native M128x4 swizzled layout (each 4-byte `cp.async.ca` group is still contiguous; only the source offset changed, via `nvfp4_linear::swizzled_scale_offset`) | Source only |
| `a16_verify/fp8_w4v16.rs` (`MESH_SPECIALIZE_FIVEROW_PROJ`, default off) | No new instruction forms: reuses `ptx.rs` `cp.async.cg`/`commit_group`/`wait_group 0`/`bar.sync 0`, `ld.shared.u16` + E4M3 widening, `ldmatrix.x2`, `mma.sync.m16n8k16.bf16`, `st/ld.shared.v4.f32`, `add.rn.f32`/`mul.rn.f32`, scale/BF16/FP32 stores; `common::stage_activation` zero-filled `cp.async.ca`; new static `.shared .align 16 .b8 a16_verify_fp8_w4v16_tile[8192]` (`extra_ptx.rs`) | SM89+, SM120a target | Bitwise against `fp8_a16_small_t_w16s1` and `_pair` on identical operands plus the unchanged W16 FP64 bound (`fiverow-projection-check`, [finding](findings/fiverow-projection-20261030.md)) | ptxas sm_120a: 64 registers, 0 stack/spill, 8,192 B smem; GPU NOT RUN |
| `a16_verify/nvfp4.rs` | `silu` (repository FP64 arithmetic, `silu.rs`) then `mul.rn.f32` by `up`; `st.global.b16` activation | SM120a | `nvfp4_swiglu_a16` mainloop reference per token (tolerance: BF16 MMA, not chains) | Source only |

| `a16_verify/simt.rs` (SIMT M=2..4 port of `fp8_a16_simt.cuh`) | per-entry `.shared .align 16 .b8 a16_verify_simt_t{2,3,4}_tile[2048/3072/4096]` (shared-phase entries); `cvta.to.global.u64`; `ld.global.nc.v4.u32` / `ld.global.nc.v2.u32` code and token-packed activation loads (`load_ldg`); `ld.global.v4.u32` + `st.shared.v4.u32` shared-phase staging; `ld.shared.v4.u32`; `bar.sync 0` before and after each shared phase; `cvt.u16.u32` + `cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16` (exact E4M3 decode); `fma.rn.f32`, `add.rn.f32`, `shfl.sync.down.b32` (reused `fp8_a16_decode.rs` wrappers); reused `ptx.rs` `ld.global.nc.u16` scale, `mul.rn.f32`, `cvt.rn.bf16.f32` + `st.global.b16`, `st.global.f32` | SM89+, SM120a target | FP64 logical dot times BF16 scale (`reference/fp8_a16_decode.rs` per token) with a tolerance; one FP32 chain per lane in K order then a warp tree, not bit-identical to the reference or to sliced-K | Built PTX `0cd1f4ca`, 0 `.local`, default for 2..=4-row FP8 verify since 2026-10-05; chain-equal in spec runs; no oracle or sanitizer |

Entries of `a16_verify/simt.rs`, ABI `(input, weight, scale, out, unrounded, n, k, tokens)` like the
sliced-K FP8 entries; `tokens` must equal the entry's T (otherwise nothing is written); block 256:

| Entry | NInfer `Fp8A16SimtSchedule<8, R, V, T, 1, access>` | Grid | Static shared |
| --- | --- | --- | --- |
| `fp8_a16_simt_r2v16s_t2` / `_t3` / `_t4` | `R=2, V=16`, SharedPhase, T=2/3/4 | `[n/16]` | 2,048 / 3,072 / 4,096 |
| `fp8_a16_simt_r2v16p_t2` | `R=2, V=16`, TokenPacked, T=2 | `[n/16]` | 0 |
| `fp8_a16_simt_r2v8p_t4` | `R=2, V=8`, TokenPacked, T=4 (`k % 256 == 0`) | `[n/16]` | 0 |
| `fp8_a16_simt_r1v16p_t2` / `_t3` / `_t4` | `R=1, V=16`, TokenPacked, T=2/3/4 | `[n/8]` | 0 |

Accumulators are one `[f32; 4]` with constant indices (sliced-K) or `[[f32; T]; 2]` indexed
only by fully unrolled constant-trip loops (SIMT); any `st.local`/`ld.local` or nonzero
`.local` depot in the emitted PTX is a regression. Upstream `__launch_bounds__(512, 1)` (W16)
has no Rust equivalent; check the JIT register count stays at or below 128 for the 512-thread
entry. No PTX build, GPU case, sanitizer, quality, or timing evidence exists. See
[stream verify small-T](findings/stream-verify-small-t.md).

## NInfer chunked GDN prefill (unqualified)

`kernels/nvptx/gdn_chunked_ninfer.rs` (children `gdn_chunked_ninfer/{instructions,prepare,recurrence}.rs`) ports
NInfer's chunked Gated DeltaNet prefill (Apache-2.0, pin e31bc99b,
`src/ops/linear_attention/gated_delta_net/chunked/{launch.h,prepare.cu,recurrence.cu}`, `prepare_kernel<false>` and
`chunk_recurrence_kernel<64>`). Chunk 16, state dim 128, 256 threads. Entries:

| Entry | Grid / block | Shared | ABI |
| --- | --- | --- | --- |
| `gdn_chunk_ninfer_prepare` | `[value_heads * ceil(tokens/16)]` / 256 | static 11,648 | `(q f32, k f32, g f32, beta u16, qk_workspace, control_workspace, tokens, qk_heads, value_heads)` |
| `gdn_chunk_ninfer_recurrence` | `[value_heads * 2]` / 256 | dynamic 61,952 (`RECURRENCE_SHARED_BYTES`, 48 KiB opt-in) | `(qk_workspace, control_workspace, v u16, state_in f32, state_out f32, out u16, tokens, qk_heads, value_heads)` |

Workspace: `qk_heads*chunks*8192` B QkChunk region then `value_heads*chunks*2304` B ControlChunk region, 256-aligned.

| Source symbol | Operation | Required target | Reference | Status |
| --- | --- | --- | --- | --- |
| `gdn_chunked_ninfer/instructions.rs` | `mov.u32 %tid.x/%ctaid.x`, `bar.sync 0`, `bar.warp.sync`, `ex2.approx.f32` (NInfer `exp2_approx`), `fma.rn.f32`, `cvt.rn.bf16x2.f32`, `shfl.sync.up.b32`/`shfl.sync.idx.b32` (16-lane segments, mask 0xffff), `ld.shared.{f32,u32,v4.u32}`, `st.shared.{f32,u32,v2.f32,v4.u32}`, `ld.global.{v4,v2}.f32`, `st.global.{v2.f32,v4.u32,b32}`, `ldmatrix` m8n8 x2/x4/x4.trans, `mma.sync` m16n8k16 BF16 and m16n8k8 TF32 (FP32 accumulate), `cvta.to.global` + `cp.async.cg.shared.global` 16 B with and without zero fill, `cp.async.commit_group`, `wait_group 1/0` | SM120a | NInfer `mma.cuh`, `memory.cuh`, `math.cuh`, `warp.cuh` | Unbuilt, unqualified |
| `gdn_chunked_ninfer/prepare.rs::gdn_chunk_ninfer_prepare` | static `.shared .align 16 .b8 gdn_chunk_ninfer_prepare_tile[11648]`; BF16 RN Q/K staging, 16-lane inclusive scan, K.K^T and Q.K^T BF16 MMA, exp2-weighted lower/mqk, forward substitution, global vector16 workspace stores | SM120a | `prepare.cu`; independent scalar chunk-solve oracle for parent qualification | Unbuilt, unqualified. PTX local-depot/spill, GPU, sanitizer, quality, timing NOT RUN |
| `gdn_chunked_ninfer/recurrence.rs::gdn_chunk_ninfer_recurrence` | `.extern .shared .align 16 .b8 gdn_chunk_ninfer_recurrence_shared[]` via `global_asm!`; two-stage cp.async.cg pipeline; TF32/BF16 MMA with register-resident FP32 state; BF16 RNE output stores | SM120a | `recurrence.cu`; independent scalar recurrence with tolerance (TF32/BF16 MMA rounding) | Unbuilt, unqualified. Same checks NOT RUN |

## NInfer BF16 GDN gating projection prefill (unqualified)

`kernels/nvptx/gdn_gating_ninfer.rs` (children `gdn_gating_ninfer/{instructions,mainloop}.rs`) ports
NInfer's Qwen 27B BF16 GDN gating MMA (Apache-2.0, pin e31bc99b,
`src/ops/gdn_gating_proj/bf16/{bf16_gdn_gating_proj_gemm_mma.cuh,bf16_gdn_gating_proj_kernels.cu,bf16_gdn_gating_proj_plan.cpp}`,
`launch_bf16_prefill_mma<Bf16Gdn27Geometry, 8|4>`) as a non-cooperative two-kernel pair. 48 heads, hidden 5120,
rows 1..=2048 (NInfer routes MMA from 9 rows: split 8 up to 1024, split 4 above). Entries:

| Entry | Grid / block | Shared | ABI |
| --- | --- | --- | --- |
| `gdn_gating_ninfer_partial_split8` | `[ceil(rows/128), 3, 8]` / 256 | static 40,960 (`PARTIAL_SHARED_BYTES`) | `(x u16, a_weight u16, b_weight u16, workspace f32, rows u32)` |
| `gdn_gating_ninfer_partial_split4` | `[ceil(rows/128), 3, 4]` / 512 | static 40,960 | same |
| `gdn_gating_ninfer_finish` | `[ceil(rows*48/256)]` / 256 | none | `(workspace f32, a_log f32, dt_bias f32, beta u16, gate f32, decay f32, rows u32, splits u32)` |

Workspace `splits * rows * 96 * 4` B, `[split][token][96]` f32 (A rows 0..48, B rows 48..96), every element written once.

| Source symbol | Operation | Required target | Reference | Status |
| --- | --- | --- | --- | --- |
| `gdn_gating_ninfer/instructions.rs::{coordinates_split8,coordinates_split4}` | per-entry `.shared .align 16 .b8 gdn_gating_ninfer_tile_w8/_w16[40960]`; `mov.u32 %tid.x/%ctaid.x/%ctaid.y/%ctaid.z` | SM120a | n/a | Unbuilt, unqualified |
| `gdn_gating_ninfer/instructions.rs::{barrier,commit,wait_one}` | `bar.sync 0`, `cp.async.commit_group`, `cp.async.wait_group 1` | SM80+ | NInfer `cp_commit`/`cp_wait<1>` | Unbuilt, unqualified |
| `gdn_gating_ninfer/instructions.rs::cp_async_16` | `cvta.to.global.u64` + `cp.async.cg.shared.global ..., 16, {bytes}` (zero fill for token tails, bytes 16/0) | SM80+ | NInfer `cp_async_zfill<16, Cache::cg>` | Unbuilt, unqualified |
| `gdn_gating_ninfer/instructions.rs::{ldmatrix_x2,ldmatrix_x4}` | `ldmatrix.sync.aligned.m8n8.x2/.x4.shared.b16` | SM75+ | NInfer `ldmatrix_x2/x4` | Unbuilt, unqualified |
| `gdn_gating_ninfer/instructions.rs::mma_bf16` | `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` | SM80+ | NInfer `mma_bf16`; independent FP64 logical dot of BF16 `x`/weights with tolerance (FP32 MMA accumulation, split-K reassociated) | Unbuilt, unqualified |
| `gdn_gating_ninfer.rs::gdn_gating_ninfer_finish` | `mov.u32 %ctaid.x/%tid.x`; shared `add.rn.f32` (`fp8_a16_decode.rs`) fixed split-order sum; shared `gate_values` `mul.rn`/`ex2.approx`/`lg2.approx`/`div.rn`/`cvt.rn.bf16.f32` sites | SM120a | Existing `gdn_gates_f32_params` fed with BF16-rounded dots as control; new path gates from the FP32 sums (arithmetic change) | Unbuilt, unqualified. PTX local-depot/spill, GPU, sanitizer, quality, timing NOT RUN |
| `gdn_gating_small_t.rs::gdn_gating_small_t_partial` (`window`) | `.shared .align 16 .b8 gdn_gating_small_t_x[8192]`; `mov.u32 %tid.x/%ctaid.x/%ctaid.y/%ctaid.z` | SM120a | NInfer d44ab584 `bf16_gdn_gating_proj_small_t_partial_kernel<8,512,4>` (SmallTSplit10, 2..=8 rows); finish reuses `gdn_gating_ninfer_finish` with splits 10 | Carrack bisect/spec only; sanitizer, quality NOT RUN at write time |
| `gdn_gating_small_t.rs::{load_global,store_shared,load_shared,barrier}` | `ld.global.nc.v4.u32`, `st.shared.v4.u32`, `ld.shared.v4.u32`, `bar.sync 0` | SM70+ | NInfer `uint4` loads/`__syncthreads` | same |
| `gdn_gating_small_t.rs` dot/reduce | shared `fma.rn.f32` and `shfl.sync.down` `warp_reduce_sum` from `fp8_a16_decode.rs` | SM70+ | NInfer `fmaf` element order, `warp_reduce_sum` offsets 16..1 | same |

## Prefill GEMM register candidates (2026-10-11, unqualified, opt-in)

| Site | Instructions | Target | Reference | Status |
| --- | --- | --- | --- | --- |
| `kernels/nvptx/nvfp4_a4_swiglu_tma/fragment.rs::Lanes::{new,activation,weight}` (used by `nvfp4_a4_swiglu_prefill_tma_ldm[_split]` and `nvfp4_a4_linear_add_prefill_tma_ldm`) | No new asm: reuses `ptx::ldmatrix_x4/x2` and `ptx::word` (`ld.shared.b32`) with per-thread offsets computed once per CTA; the 64B-swizzle chunk XOR is hoisted because every fragment origin is a multiple of 8 rows | SM120a | `activation_ldmatrix` / `weight_ldmatrix` (identical addresses by construction, see [finding](findings/prefill-gemm-regs-20261011.md)) | NOT BUILT, ptxas/GPU/sanitizer NOT RUN. `MESH_SPECIALIZE_NVFP4_TMA_LDM=on\|split`, default `off` |
| `kernels/nvptx/fp8_a8_prefill/instructions.rs::mma_mxf8` (used by `fp8_a8_prefill_tma_mxf8`) | `mov.b32 unit, 0x7f7f7f7f` and `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0` with both scales = UE8M0 0x7F (2^0) and byte/thread selectors `{0, 0}`; same A/B fragment registers as the `kind::f8f6f4` MMA | SM120a, PTX 8.7+ | NInfer d44ab584 newer FP8 MMA; existing `fp8_a8_prefill_tma` as bit-identity control | NOT BUILT, ptxas/GPU/sanitizer NOT RUN. `MESH_SPECIALIZE_FP8_MMA=mxf8f6f4`, default `legacy` |
| `mtp_round_control.rs::mtp_round_control` | No inline assembly and no floating point: one thread, u32 global loads/stores, integer compares, a 16-byte control-block store. No barrier, atomic or shared memory | SM120a (any) | Host oracle `resident_speculation/device_round.rs::decide` (same prefix/correction/rollback/stop semantics; `check` mode compares device and oracle every round); `longest_accepted_prefix` for the prefix | Source only, written 2026-10-11; PTX build, device run, sanitizers NOT RUN; see [device round](findings/stream-mtp-device-round-20261011.md) |

## Independent optimization candidates, 2026-10-13

These entries are opt-in experiments. Source registration, CPU arithmetic tests,
native compilation, device execution, safety, quality and performance are separate
gates. No default promotion or speed gain is recorded here.

The frozen four-codegen overlay is
`449ce4093384dbbca0b04e9685c5442041c24d81faa84db00cfae899ad915001`
over `20315d79ba8bc74f1f7d35049638247335ff9e03`. Its native build passed
1073 library tests and 42 validation tests. PTX SHA256 is
`08010b9033568d97007670079f54004d74c0f842e8970ddab6a9ce64d49378eb`;
xtask SHA256 is
`9a104bc40e32a0694f5a9b90e5d1b562bb208082395521f9775b72f42e62165c`.
The build retained 11 untouched native Clippy findings and two existing NVPTX
unnecessary-unsafe warnings. Exact-entry SASS/register/spill evidence and strong
independent GPU operator checks have not been collected. The durable GPU job's
terminal verdict is pending, not PASS.

| Source owner and entry | New or reused instruction sites | Target and independent reference | Evidence boundary |
| --- | --- | --- | --- |
| `fp8_add_k17408_loads_first.rs::fp8_a16_linear_add_decode_k17408_loads_first` and children | `loads::{codes,activations,iterations}` use ordered default-cache `ld.global.nc.v2.u32`, coherent `ld.global.v4.u32`, and opaque `mov.u32` of 17. `accumulation::weights` uses `cvt.u16.u32`, `cvt.rn.f16x2.e4m3x2`, `mov.b32`, `cvt.f32.f16`. Existing coordinates, FP32 FMA/add, chain sum, DOWN shuffle, scale/residual loads and BF16 RNE are reused unchanged. No barrier, shared memory, MMA or new reduction. | SM89+ conversion, built for SM120a; `reference/fp8_add_k17408_loads_first.rs` and [contract](findings/fp8-add-k17408-loads-first-first-batch.md). Exact scheduled FP32 result plus independent FP64 diagnostics, cancellation, signed scales, ties and final K phase. | Registered and included in the frozen PTX above. Independent selector defaults `baseline`; K6144 stays unchanged. Source orders four phases per iteration, but emitted ordering/resources, in-place residual GPU checks, full-request quality and seven-pair gain remain unqualified. |
| `fp8_pair_loads_first.rs::fp8_a16_decode_pair_loads_first` and `mainloop.rs` | CTA register read and `mul.rn.f32`; ordered `ld.global.nc.L1::no_allocate.v2.u32` codes and `ld.global.nc.v4.u32` activations; E4M3x2-to-FP16x2-to-FP32 conversion. Existing four chains, reduction, scaling, raw-output and BF16 RNE sites are unchanged. | SM89+ conversion, SM120a build; `reference/fp8_pair_loads_first.rs` and [contract](findings/fp8-pair-loads-first-first-batch.md). Independent logical codec, scheduled FP32 sums and FP64 dots. | Registered and built in the frozen PTX. This changes load/cache policy as well as batching; it is not cache-neutral. Both matrix tails, optional raw outputs, poison/guards and exact control-device comparison are still required. |
| `gdn_conv_loads_first.rs::fp8_a16_gdn_conv_decode_ninfer_silu_loads_first`, `mainloop.rs`, `epilogue.rs` | Ordered default-cache `ld.global.nc.v2.u32` codes, coherent `ld.global.v4.u32` activations, u16 extraction/E4M3x2 conversions, `mul.rn.f32`. Reuses FP32 FMA/add, full-mask serial shuffle, predicated history/tap loads, BF16 RNE and current FP32 NInfer SiLU. | SM89+ conversion, SM120a build; `reference/gdn_conv_loads_first.rs` and [contract](findings/gdn-conv-loads-first-first-batch.md). Independent projections, oldest-first history/convolution and next-history checks. | Registered and built in the frozen PTX. CPU `exp2` does not emulate device `ex2.approx`; GPU bit identity must compare the active control. Independent flag rejects incompatible aggregate-v2 or repository-SiLU choices. |
| `nvfp4_swiglu_loads_first.rs::nvfp4_swiglu_a16_act_ninfer_silu_loads_first` and children | Coordinates `mov.u32`; phase loads `ld.global.nc.u8`, `ld.global.nc.v2.u32`, coherent `ld.global.v4.u32`; E4M3 and E2M1 pair conversions; explicit `mul.rn.f32`, `fma.rn.f32`, `add.rn.f32`, full-mask `shfl.sync.down.b32`; FP32 `ex2.approx`/RN division SiLU and BF16 RNE. | SM100a/SM120a E2M1 conversion; `reference/nvfp4_swiglu_loads_first.rs` and [contract](findings/nvfp4-swiglu-loads-first-first-batch.md). Independent native scale swizzle, inverse scales, logical weights and four-chain arithmetic. | Registered and built in the frozen PTX. Two-phase loads preserve the active reduction and SiLU, with guarded partial phases. Hardware approximation identity, guards, SASS/resources, quality and matched timing remain separate. |

The four codegen references passed 28 parent-run CPU tests. The registered Q8 and
compressed-attention references also passed their host tests in the 588-test
suite. Those runs do not execute MMA, barriers, asynchronous copies or CUDA
graphs. The independently frozen Q8/attention native build is pending its actual
terminal receipt and is not covered by the four-codegen PTX hash above.

| Source owner and entry | New or reused instruction sites | Target and independent reference | Evidence boundary |
| --- | --- | --- | --- |
| `native_mtp_q8_fc_r64t128.rs::native_mtp_q8_fc_r64t128` and private `instructions.rs` | `cvt.u64.u32`; thread/CTA register reads; aligned static shared base of 10496 bytes; `bar.sync 0`; shared byte/BF16/FP32 stores and word/FP32 loads; signed-byte shifts and conversions; BF16 packing; `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`; FP16 scale conversion, FP32 FMA and BF16 RNE. | SM120a qualification target; `reference/native_mtp_q8_fc_r64t128.rs` and [contract](findings/q8-fc-r64t128-first-batch.md). Independent signed-G32 scheduled scalar and FP64 diagnostics; bounded exact GPU fixtures are a separate trial. | Registered; [2026-10-14 Q8 qualification](evidence/q8-prefill-20261014/) rejected default promotion: identity 24/24, but timing gate failed at decode 2048/8192 and full-request 8192. Opt-in only; default `window`, no gain claimed. |
| `native_mtp_q8_kv_c128_pair.rs::native_mtp_q8_kv_c128_pair` and `staging.rs` | Aligned static shared base of 18432 bytes; `cvta.to.global.u64`; zero-filled `cp.async.ca.shared.global`. Reuses unchanged projection coordinates, commit/wait/barrier, code loads, FP16 scale-pair loads, indexed full-mask shuffle, signed-code conversion/BF16 packing, `ldmatrix.m8n8.x2`, BF16 MMA, FP32 FMA and BF16 RNE. Existing split-reduction helpers are not called. | SM120a target; `reference/native_mtp_q8_kv_c128_pair.rs` and [contract](findings/q8-kv-c128-pair-first-batch.md). Full-parent K6144/V13312 decoy offsets, signed/subnormal scales, exact bounded dyadic activations, poison and tails. | Registered; [2026-10-14 Q8 qualification](evidence/q8-prefill-20261014/) rejected default promotion: identity 24/24, but timing gate failed at decode 2048/8192 and full-request 8192. Opt-in only; default `window`, no gain claimed. |
| `attention_split_fp8_v2.rs::{attention_split_fine_fp8_v2,attention_split_fine_fp8_v2_position}` and children | `staging::shared_base` declares aligned 49152-byte K0/K1/V storage; `ld.shared.v4.b32`; indexed and butterfly full-mask shuffles. Reuses coordinates, `bar.sync 0`, shared stores, butterfly sum, FP32 max/FMA/approximate exponential, FP16 scale conversion and RN multiply/BF16 conversion. No new MMA, async-copy or codec arithmetic. | SM120a target; `reference/attention_split_fp8_v2.rs` and [contract](findings/fp8-attention-v2-first-batch.md). Independent codec staging, complete FP64 attention and unchanged BF16-v2 error/RNE budgets. | Registered and opt-in only for fine rows2..8 with positive actual past. Keeps common 258-float partial records, reducer and conservative 16-key slot bound despite 32-key candidate tiles. Eager/device-position, poisoned inactive slots, positive-past graph replay and safety/long quality are unqualified. M1 and zero-past retain v1. |
| `attention_verify_qcache.rs::{attention_split_fine_bf16_v2_qcache,attention_split_fine_bf16_v2_qcache_position}` and children | `memory::shared_base` reads a dynamic `.extern .shared .align 16 attention_verify_qcache_shared[]` (global_asm) via `mov.u32`; `ld.shared.v4.b32`; butterfly/indexed full-mask shuffles; Q staged with reused `cp.async.cg.shared.global` 16B. Reuses v2 arithmetic and the unchanged reducer. | SM120a target; `reference/attention_verify_qcache.rs` ([contract](findings/attention-verify-qcache-first-batch.md)). Complete FP64 attention, v2 budgets. | Registered; opt-in only via `MESH_SPECIALIZE_VERIFY_ATTENTION_QCACHE=on` (rows2..8, past>=4096, 73728 B dynamic shared). Eager/graph, safety, quality and speed are NOTRUN. |
| `attention_split_mma.rs::{attention_split_fine_bf16_mma,attention_split_fine_bf16_mma_position}` | Static `.shared .align 16 attention_split_mma_tiles[49152]` via `mov.u32`; reused `ops::copy_16` (`cp.async.cg.shared.global`), `store_zero_16`, `commit`/`wait_all`, `barrier`; reused `ldmatrix.sync.aligned.m8n8.x4[.trans].shared.b16`, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, `ex2.approx.f32`, `max.f32`, `cvt.rn.bf16x2.f32`, quad `shfl.sync.bfly.b32`. No new instruction; P is split into two BF16 parts (hi, lo) for PV. | SM120a target; `reference/attention_v2.rs` (complete FP64 attention) via `verify-attention-mma-check`. | Registered; opt-in only via `MESH_SPECIALIZE_VERIFY_ATTENTION_MMA=on` (rows 2..=5). PTX builds with both entries and no `.local`; ptxas, GPU correctness, timing, graph and quality are NOTRUN. |

MTP operator candidate sites (2026-10-30): `mtp_norm.rs::{mtp_embedding_norm_wide,
mtp_residual_norm_wide}` each declare one aligned 1024-byte CTA shared array
and reuse the existing exact FP32 operations, tree/shuffle reduction and BF16
conversion. Twenty literal-index slots per thread keep all arrays in registers.
References: `reference/{embedding_norm,residual_norm}.rs`, `mtp-ops-check`
(all output bytes versus control, independent scalar tolerance, guards and
repeats). The spilling FP8 query-transform experiment was withdrawn; it adds
no retained assembly sites or dispatch changes. No new MMA or codec instruction
is introduced.
See [MTP operators](findings/mtp-operators-20261030.md) for launch contracts,
retained spill evidence and unrun GPU gates.

The BF16 grouped entry's 2026-10-30 revision uses two QK producer warps and
four channel-half PV consumer warps,
shared-resident Q and the existing `fp8_kv_verify_v2_merge` natural merge.
It adds no assembly site. `shared_scores` reuses shared word stores/loads
and two CTA barriers to publish scores in the retired K tile. All QK readers
finish before score writes, and all score consumers finish before the next
K load. Every warp supplies published swizzled Q/K/V addresses; high/low P
fragments and accumulator mapping are unchanged. The independent oracle remains
`reference/attention_v2.rs`, now explicitly exercised at 512/8192/32767 keys,
five rows, with unchanged tolerance. See
[BF16 grouped verify repair](findings/verify-attention-grouped-20261030.md)
for the CHANGED contract and resource/gate evidence; earlier resource and
qualification statements above describe the old four-warp revision only.

BF16 M1 adds no device assembly site. Its independent host selector reuses
`attention_split_fine_bf16_v2` and its position entry with a decode-owned fixed
workspace plan. BF16 M1 v2 became the user-approved default on 2026-10-16; FP8 KV defaults to v1, and verify selection is unchanged. Existing
verify-v2 evidence does not qualify the new M1 consumer. See
[M1 contract](findings/decode-attention-m1-first-batch.md).

### Prompt-only FP16 V experiment

The following entries are registered for independent prompt-only trials. They
are not admitted by generation, native/BF16 draft, compressed KV or graph
sessions. The immutable V-format contract rejects those combinations before
state or forward scratch allocation. BF16 remains the default. Registered
format/reference tests and the new device module have not yet been compiled or
executed in this integration; no existing PTX hash covers them.

| Source owner and entry | New or reused instruction sites | Independent reference | Evidence boundary |
| --- | --- | --- | --- |
| `attention_v_fp16.rs::attention_kv_append_v_fp16` | No private inline assembly. Reuses `attention_prompt_ops::coordinates` register reads and `pack_f16x2` RNE conversion; scalar BF16 input loads, unchanged K-word stores and FP16 V-word stores use ordinary device Rust. No clamping, reduction, MMA, barrier or shared memory. | `reference/attention_v_fp16.rs` and its literal conversion/cache fixtures; [contract and complete reader audit](findings/append-fp16-v-first-batch.md). | Exact nine-argument append ABI; block256, dynamic shared0, odd-width tails and nonzero past. Full cache images, guards, IEEE conversion fixtures and device safety remain NOTRUN. |
| `attention_v_fp16/prompt.rs::attention_prompt_v_fp16` and private math/tiles | No private inline assembly. Reuses shared-base/register reads, swizzled `cp.async` copies and commit/wait, converged barriers, `ldmatrix`, BF16 QK MMA, FP16 PV MMA, FP32 softmax/approximate exponential, RNE probability packing and BF16 output rounding from `attention_prompt_ops`. Omits only staged BF16-to-FP16 V conversion. | Independent logical FP64 prompt and FP16 decode/conversion fixtures in `reference/attention_v_fp16/`; non-pipelined BF16 control is a separate required device comparison. | Exact nine-argument prompt ABI, grid `[ceil(M/64),24,1]`, block128, dynamic shared98304. Explicit prompt-only format and pipeline-off control are required. Arithmetic, poisoned-cache tails, unfiltered safety, quality and timing are unqualified; this is not a BF16 PV experiment. |

## Offline exact-entry SASS collection, 2026-10-14 UTC

The completed offline `ptxas`/`nvdisasm` collection ran from 2026-10-14T01:03:54Z
through 2026-10-14T01:04:00Z. Archive: [exact-entry SASS evidence](evidence/optimization-codegen-sass-20261013/),
SHA-256 `186bd0d09360b9484373d7a27160c69ca95f7b479596ac81f9bc49a4e8054eae`.
The source PTX SHA-256 is
`08010b9033568d97007670079f54004d74c0f842e8970ddab6a9ce64d49378eb`.
The nine exact entries in `summary.json` each report `ptxas_rc=0`,
`symbol_present=true`, and `status=PASS`; the nine corresponding `.ptxas.log`
files name the same entry compiled for `sm_120a`. Toolchain: CUDA 13.4,
`ptxas` V13.4.92. This is unrestricted offline SM120a compilation, not
driver-JIT resource evidence.

| Exact entry | Registers / thread | Stack frame | Spill stores / loads | Barriers |
| --- | ---: | ---: | ---: | ---: |
| `fp8_a16_linear_add_decode_k17408` | 38 | 0 B | 0 / 0 | 0 |
| `fp8_a16_linear_add_decode_k17408_loads_first` | 40 | 0 B | 0 / 0 | 0 |
| `fp8_a16_linear_add_decode_k6144` | 38 | 0 B | 0 / 0 | 0 |
| `fp8_a16_decode_pair` | 42 | 0 B | 0 / 0 | 0 |
| `fp8_a16_decode_pair_loads_first` | 44 | 0 B | 0 / 0 | 0 |
| `fp8_a16_gdn_conv_decode_ninfer_silu` | 50 | 0 B | 0 / 0 | 0 |
| `fp8_a16_gdn_conv_decode_ninfer_silu_loads_first` | 71 | 0 B | 0 / 0 | 0 |
| `nvfp4_swiglu_a16_act_ninfer_silu` | 56 | 0 B | 0 / 0 | 0 |
| `nvfp4_swiglu_a16_act_ninfer_silu_loads_first` | 56 | 0 B | 0 / 0 | 0 |

The K17408 loads-first candidate was rejected as default on 2026-10-14; see
[its qualification finding](findings/fp8-add-k17408-loads-first-first-batch.md#qualification-2026-10-14).

The GDN loads-first entry uses 21 more registers per thread than its baseline
(71 versus 50). This is a measured compiler resource result only; it does not
establish speed or occupancy. These SASS receipts cover four codegen candidates
only: static K17408 linear-add loads-first, FP8 decode-pair loads-first, GDN
convolution loads-first, and NVFP4 SwiGLU loads-first. They do not cover newer
Q8, attention, V, A4, MLP, or Q-cache entries. Disassembly presence alone does
not prove that the emitted load schedule is equivalent to the source-level
schedule.

Arithmetic correctness, driver-JIT resource comparison, GPU safety, long quality,
paired model timing, and default promotion remain NOTRUN. The classification is
`offline-ptxas-not-driver-jit`; no driver JIT or GPU execution was used.

## FP8 GEMM final-wave split-K (opt-in, 2026-10-24, GPU NOT RUN)

`kernels/nvptx/fp8_gemm_tail.rs` + `fp8_gemm_tail_entries.rs`: entries `fp8_gemm_tail_partial` and `fp8_gemm_tail_reduce`.
Reuses the existing mxf8 128x256 tile MMA/TMA/mbarrier PTX through `ptx::*`; no new inline asm strings. Reference: NInfer
`fp8_a8_tma_mma.cuh:24-220` (design only) and the current `fp8_a8_prefill_tma_mxf8_t128r256`. PTX `.local` count 0 for both entries.
Check: `fp8-gemm-tail-check`. Finding: [fp8-gemm-tail-20261024](findings/fp8-gemm-tail-20261024.md).

## Producer-warp FP8 128x256 mainloop (opt-in, 2026-10-30, GPU NOT RUN)

`kernels/nvptx/fp8_gemm_tail_producer.rs`: entry `fp8_gemm_tail_partial_producer` (288 threads).
New sites: `ldmatrix.sync.aligned.m8n8.x4.shared.b16` and `.x2` with a compile-time byte offset
folded into the address operand (`[{address} + {off}]`, as `attention_prompt_pipelined.rs`), and
inline `cvt.rn.bf16.f32` / `st.shared.b32` BF16 pair staging copied from `Output::pair`. Every
other site (TMA, mbarrier, `mma_mxf8`, `bar.sync 1, 256`) reuses `ptx::*` / `instructions.rs`.
Launch bounds `.maxntid 288` / `.maxnreg 168` come from `src/kernels/ptx_launch_bounds/fp8_mainloop.rs`.
Reference: NInfer 2c94555b `fp8_a8_tma_mma.cuh:138-206`, `fp8_a8_mma_common.cuh:59-223` (design);
bitwise against `fp8_gemm_tail_partial`/`_reduce` and `fp8_a8_prefill_tma_mxf8_t128r256[_pair]`.
Check: `fp8-prefill-mainloop-check`. Finding: [fp8-prefill-mainloop-20261030](findings/fp8-prefill-mainloop-20261030.md).

## FP8 sliced-K prefill instances (opt-in, 2026-11-02)

`kernels/nvptx/a16_verify/fp8_sliced.rs`: entries `fp8_a16_sliced_t8_w4s1`, `_t16_w4s1`, `_t16_w8s2`, `_t16_w4s2`,
`_t32_w8s1` (NInfer `Fp8SlicedInstance<T,W,S>`). Generic over warps W, stages S (1 or 2) and token fragments F
(`kBlockTokens = 8F`); one dynamic shared window `fp8_sliced_shared` (new `.extern .shared` symbol). No new inline asm:
`cp.async` 16 B (`ptx::copy_cg`, `copy_ca_fill`), `cp.async.wait_group 1/0`, `ldmatrix.x2`, `mma.sync m16n8k16 bf16`,
FP8->BF16 widen, `shfl`, BF16/FP32 stores reuse `fp8_a16_head_mma/ptx.rs` and `a16_verify/extra_ptx.rs`. Host
`stream_forward/fp8_prefill_sliced.rs`, default on since the promotion (`MESH_SPECIALIZE_FP8_PREFILL_SLICED=off` restores `fp8_linear_exact4`). ptxas 13.4: 48 / 64 / 56 / 56 /
84 registers, 0 spill. Reference: NInfer 2c94555b `fp8_a16_sliced_k_mma.cuh`, `shapes/n14336_k5120.cu:16-18`,
`n34816_k5120.cu:17-19`, `n5120_k6144.cu:16-21`, `n5120_k17408.cu:20-25`; oracle `fp8_linear_exact4` / FP64 (CHANGED:
NLL gate). Design: [fp8-prefill-sliced-design-20261102](findings/fp8-prefill-sliced-design-20261102.md).

## Producer-warp FP8 t64r128 tiles (opt-in, 2026-11-02)

`kernels/nvptx/fp8_a8_prefill_tma_producer.rs` (child of `fp8_a8_prefill_tma`): entries
`fp8_a8_prefill_tma_mxf8_producer`, `_pair_producer` and `_triple_producer` (288 threads). No new
inline asm: TMA, mbarrier, `ldmatrix`, `mma_mxf8` and `bar.sync 1, 256` reuse `ptx::*`,
`instructions.rs` and the parent's `issue`/`full`/`empty`. Thread 256 issues every tile after its
`empty` wait; consumers wait `full` only. Launch bounds `.maxntid 288` / `.maxnreg 168` come from
`src/kernels/ptx_launch_bounds/fp8_mainloop.rs` (`KERNELS`). Opt-in
`MESH_SPECIALIZE_FP8_PREFILL_T64_MAINLOOP=on`. Reference: NInfer 2c94555b `fp8_a8_tma_mma.cuh` producer branch;
bitwise against `fp8_a8_prefill_tma_mxf8[_pair|_triple]`. Finding:
[fp8-prefill-t64-mainloop-20261102](findings/fp8-prefill-t64-mainloop-20261102.md).

### Two-stage pair producer (default-off, 2026-11-07)

| Source symbol | New sites | Target and independent reference | Status |
| --- | --- | --- | --- |
| `fp8_a8_prefill_tma_producer.rs::fp8_a8_prefill_tma_mxf8_pair_producer_s2` (`run::<2>`, `produce::<2>`, `consume::<2>`) | None: the existing producer body made generic over `STAGES` and instantiated at 2 (288 threads, 49,216 B dynamic shared, `.maxntid 288` / `.maxnreg 96` from `ptx_launch_bounds/fp8_mainloop.rs::S2_PAIR_KERNEL`). Reuses `ptx::{expect_tx,load_tile,wait_barrier,arrive,init_barrier,fence_barrier_init,sync_all,sync_warp,sync_consumers,shared_base,coordinates}`, `instructions.rs::mma_mxf8`, `Layout` `ldmatrix` and the epilogue asm. Existing entries now call `run::<3>` with unchanged bodies | SM120a; NInfer 2c94555b `Fp8A8TmaMmaSchedule<64,128,128,2,4,2,1>` (`fp8_a8_tma_mma.cuh` producer branch, design only); bitwise control `fp8_a8_prefill_tma_mxf8_pair` and `_pair_producer` | Default-off `MESH_SPECIALIZE_FP8_PREFILL_PAIR_PRODUCER_S2`; UNQUALIFIED: NOT BUILT, ptxas/GPU/sanitizers NOT RUN. Finding: [fp8-pair-producer-s2-20261107](findings/fp8-pair-producer-s2-20261107.md) |
| `fp8_a8_prefill_tma_ninfer.rs::{wait, fp8_a8_prefill_tma_mxf8_pair_ninfer, fp8_a8_prefill_tma_mxf8_triple_ninfer}` | One: `mbarrier.try_wait.parity.shared::cta.b64 ready, [addr], parity, 0x989680` (suspend-time hint) with `selp.u32` and a Rust retry loop, on the full and empty barriers. The rest is the S2 pair producer body (`run::<2>`), reusing `ptx::{expect_tx,load_tile,arrive,init_barrier,fence_barrier_init,sync_all,sync_warp,sync_consumers,shared_base,coordinates}`, `mma_mxf8`, `Layout` `ldmatrix` and the epilogue asm; 288 threads, 49,216 B dynamic shared, `.maxntid 288` / `.maxnreg 96` from `ptx_launch_bounds/fp8_mainloop.rs::NINFER_KERNELS` | SM120a; NInfer 2c94555b `pipeline.cuh` `cta_mbarrier_wait` (`kSuspendTicks = 0x989680`) and `Fp8A8TmaMmaSchedule<64,128,128,2,4,2,1>`; bitwise controls `fp8_a8_prefill_tma_mxf8_pair` and `fp8_a8_prefill_tma_mxf8` + `_pair` via `xtask specialize fp8-prefill-raster-check` / `fp8-prefill-n-tile-check` | Default off (`MESH_SPECIALIZE_FP8_PREFILL_RASTER=ninfer`, `MESH_SPECIALIZE_FP8_PREFILL_N_TILE=ninfer`); local NVPTX build only, ptxas/GPU/sanitizers PENDING; [finding](findings/fp8-prefill-ninfer-schedule-20261107.md) |

### Suspend-hinted pair with folded main-loop addressing (default-off, 2026-11-07)

| Source symbol | New sites | Target and independent reference | Status |
| --- | --- | --- | --- |
| `nvfp4_a4_swiglu_tma/ptx.rs::wait_barrier_suspend` | One: `mbarrier.try_wait.parity.shared::cta.b64 ready, [addr], parity, ticks` (suspend-time hint operand, PTX ISA 7.8, sm_90+) with `selp.u32` and a Rust retry loop, as `wait_barrier`. | SM120a. Reference: PTX ISA `mbarrier.test_wait/try_wait`; NInfer 2c94555b `pipeline.cuh` `cta_mbarrier_wait` (`kSuspendTicks` 0x989680). | Inlined only into the new entry; no existing entry calls it. |
| `fp8_a8_prefill_tma_wait_hint.rs::{x4, x2, Offsets, consume, fp8_a8_prefill_tma_mxf8_pair_wait_hint}` | None new: `ldmatrix.sync.aligned.m8n8.{x4,x2}.shared.b16` as `Layout::{a,b}` at hoisted per-lane offsets (same addresses), `wait_barrier_suspend` (10,000,000 ns) on the full and empty barriers, carried stage/phase. Reuses `ptx::{expect_tx,load_tile,arrive,init_barrier,fence_barrier_init,sync_all,sync_warp,sync_consumers,shared_base,coordinates}`, `mma_mxf8` and the epilogue asm; 256 threads, 74,816 B dynamic shared. | Opt-in `MESH_SPECIALIZE_FP8_PREFILL_WAIT_HINT=on` (`src/kernels/fp8_prefill_wait_hint.rs`). Bitwise against `fp8_a8_prefill_tma_mxf8_pair` via `xtask specialize fp8-prefill-wait-hint-check`. | NOT PROMOTED 2026-11-08: bitwise, memcheck, racecheck and synccheck pass; seven-pair A/B is parity (medians 1.0000-1.0003, `findings/fp8-prefill-wait-hint-ab-20261108.md`). |

## Fused prefill attention preparation, 2026-10-24

Flag `MESH_SPECIALIZE_ATTN_PREP_FUSED=off|on` (default off); finding
[`attn-prep-fused-20261024.md`](findings/attn-prep-fused-20261024.md). Reference: the existing
`attention_qk_prepare`, `attention_kv_append`, `kv_fp8_encode_bf16_width256[_hadamard]` and
`attention_gate_bf16` kernels in `attn-prep-fused-check`; zero bit mismatches required. GPU NOT RUN.

| Source under kernels/nvptx | New sites | Target/reference |
| --- | --- | --- |
| `attn_prep_fused.rs::attention_prep_qk_fused` | Reuses `prefill_small_ops` register ops (mul/add/div/rsqrt, bfly and idx shuffles); aligned u32 global stores. No shared | SM120a; old Q and K prepare outputs and gate copy |
| `attn_prep_fused.rs::attention_prep_kv_encode` | Calls the unchanged `kv_fp8::encode_row` (its existing `kv_fp8_encode_partials` shared and `bar.sync`); no new declaration | SM120a; old append then encode, ordinary K and V codes, scales, status |
| `attn_prep_fused.rs::attention_gate_fused` | `ld.global.v4.u32`, `st.global.v4.u32` BF16x8, `ex2.approx.f32`, explicit FP32 mul/add/div | SM120a; `attention_gate_bf16` BF16 output |
## Prefill residual/embedding norm, 2026-10-24

Default off under `MESH_SPECIALIZE_PREFILL_RESIDUAL_NORM`. Reference: existing
`residual_norm_bf16_v2` / `embedding_norm_bf16_v2` in `prefill-residual-norm-check`; zero bit
mismatches required. GPU qualification is NOT RUN.

| Source under kernels/nvptx | New sites | Target/reference |
| --- | --- | --- |
| `norm_prefill.rs::residual_norm_bf16_prefill`, `embedding_norm_bf16_prefill` | `.shared .align 4 .b8 prefill_residual_norm_partials[64]` / `prefill_embedding_norm_partials[64]` declarations plus `mov.u32` base. Everything else reuses sites from `norm_v2.rs` / `embedding_norm.rs` (full-mask `shfl.sync.bfly.b32`, `add.rn`/`mul.rn`/`div.rn`/`sqrt.rn`, `st.shared.f32`/`ld.shared.f32`, `bar.sync 0`) | SM120a; `residual_norm_bf16_v2`, `embedding_norm_bf16_v2` bitwise. NInfer `rmsnorm_cta_bf16x2_kernel<Kind,256,10,true,5120>` (structure only) |
## NVFP4 verify down v2, 2026-10-24

### Isolated prefill inverse rsqrt, 2026-10-25

`MESH_SPECIALIZE_PREFILL_NORM_ARITHMETIC=exact|rsqrt` defaults to exact. The
rsqrt candidate requires the existing prefill norm parent, keeps its virtual-512
reduction and residual BF16 rounding, and changes only the inverse epilogue.
CHANGED and unqualified; host/device, operator, quality and safety gates apply.

| Source symbol | New site | Target and independent reference | Status |
| --- | --- | --- | --- |
| `prefill_norm_rsqrt.rs::inverse_rms` | `rsqrt.approx.f32` after the existing `div.rn.f32` mean and `add.rn.f32` epsilon; no FTZ | SM120a; existing CPU f64 embedding/residual norm oracles, exact copy bytes and established observable BF16 bound | Default off; real GPU and long-quality qualification pending |

### Isolated verify FP32 convolution window, 2026-10-25

| Source symbol | New sites | Target and independent reference | Status |
| --- | --- | --- | --- |
| `gdn_verify_fp32_window.rs::gdn_verify_conv_fp32_window` | Coordinate reads, four ordered `fma.rn.f32` operations, shared `silu_ninfer` arithmetic, BF16 RNE global publication; FP32 projected history retained within T2/T3 window | SM120a; independent logical joined-history CPU f32-FMA/f64 convolution and SiLU oracle, exact BF16 history/record bytes | CHANGED, `MESH_SPECIALIZE_VERIFY_GDN_CONV_ARITHMETIC=fp32-window`; default rounded; GPU qualification pending |

### GDN verify preparation fusion, 2026-10-30

| Source symbol | New sites | Target and reference | Status |
| --- | --- | --- | --- |
| `gdn_verify_prepare.rs::{shuffle,inverse,divide,root,gdn_recurrent_ninfer_record_prepare}` | Full-mask butterfly and lane-zero indexed shuffle; rounded FP32 division and square root; BF16 scalar loads; reuses v2 recurrence loads/stores and FMA helpers | SM120a; original Q/K halving tree plus bytewise state/output/record control and independent `gdn_recurrent_reference::WideF64`, state 1e-5/output 1e-4 | REJECTED 2026-10-30: EXACT but verify 1.0025 BF16 / 1.0027 FP8 (slower), `/data/parity4-evidence-20261025/gdn-20261030`; source not committed (archived outside the tree); [finding](findings/gdn-verify-prepare-20261030.md) |

### Current pinned T5 GDN FP8 projection, 2026-10-25

| Source symbol | New sites | Target and independent reference | Status |
| --- | --- | --- | --- |
| `a16_verify/fp8_t16.rs::fp8_a16_gdn_t16_w4s7` | External dynamic shared base, `cp.async.wait_group 6`, seven-stage cg weight/ca padded-zero activation pipeline; existing MMA, ldmatrix, split reduction and BF16/raw stores | SM120a; existing decoded FP64 small-token projection oracle and unchanged Higham bound with W4 | Default-off CHANGED T5 override; 24 operator cases PASS, 64 registers, zero local/static shared, 86016 dynamic shared; model/quality/safety pending |
| `fp8_a16_token_rows.rs::fp8_a16_token_rows` | `%ctaid.y` token coordinate; unchanged ordinary FP8 A16 mainloop, chain/reduction and raw/BF16 store helpers | SM120a; independent decoded FP64 oracle in `reference/canonical_fp8_rows.rs` plus bitwise actual ordinary M1 GPU comparison | Opt-in dispatch only (full canonical target, or default-off GDN lifts per `findings/gdn-ordinary-verify-lifts-20261107.md`); unqualified; build, 535 operator cases, resources and safety pending |
| `fp8_a16_add_token_rows.rs` dynamic and K6144/K17408 entries | `%ctaid.y` token coordinate; reused ordinary dynamic/static mainloops, FP32 residual FMA and BF16 RNE | SM120a; `reference/canonical_fp8_add_rows.rs` independent dot/residual bound and actual ordinary GPU equality | Opt-in dispatch only (full canonical target, or default-off GDN lifts per `findings/gdn-ordinary-verify-lifts-20261107.md`); unqualified; actual operator and safety pending |
| `kv_fp8_grouped_mma.rs` canonical by-value and position entries | Existing `%ctaid.z` split-id helper as token coordinate; per-token rebased Q/partial, unchanged ordinary decode tile | SM120a; existing independent grouped-attention oracle and full FP32 partial/BF16 equality | Opt-in dispatch only (full canonical target, or default-off `MESH_SPECIALIZE_GDN_VERIFY_ATTENTION`); unqualified; ordinary PTX unchanged after local-label normalization, actual operator pending |
| `nvfp4_token_rows.rs` SwiGLU and K17408 down entries | `%ctaid.y` token coordinate; ordinary loads-first four-chain dequant/paired reduction, Ninfer SiLU or FP32 residual-add, one BF16 rounding | SM120a; existing logical NVFP4 references plus actual ordinary GPU bit comparison | Opt-in dispatch only (full canonical target, or default-off GDN lifts per `findings/gdn-ordinary-verify-lifts-20261107.md`); unqualified; operator, resources, timing and safety pending |
| `gdn_canonical_conv.rs::gdn_canonical_conv` | `%ctaid.x`/`%tid.x`; reused explicit four weight-first `fma.rn.f32` and BF16 RNE; Ninfer SiLU | SM120a; independent indexed FP32 FMA and FP64 convolution, actual fused M1 GPU control | Opt-in dispatch only (full canonical target, or default-off `MESH_SPECIALIZE_GDN_CANONICAL_INPUT`); unqualified; raw-current/BF16-history contract, operator and safety pending |
| `fp8_a16_shared_tokens.rs` `fp8_a16_shared_tokens` and `fp8_a16_shared_tokens_r80` | Ordered read-only code/activation packs, E4M3x2 decode, independent ordinary FMA chains sharing loaded weights, unchanged ordinary reduction/store helpers; r80 is the same body under `.maxnreg 80` | SM120a; actual ordinary M1 GPU bits per token (canonical-fp8-rows-check) | Selected for 4-5 verify rows at measured widths; 1605/1605 bit-identical; 96 regs/0 spill and 80 regs/48 B spill. 2026-11-13: also routed by default-off `MESH_SPECIALIZE_VERIFY_SHARED_FP8` under ordinary-exact; no new site; three-way `verify-shared-fp8-exact-check` ([finding](findings/ordinary-exact-shared-verify-20261113.md)). Batch 2: default on under binary-default ordinary-exact |
| `attention_split_v2.rs` canonical BF16 by-value and position entries | `%ctaid.z` token coordinate; unchanged ordinary M1 v2 attention partial and per-query split partition | SM120a; existing complete-dot FP64 attention oracle plus full partial/output raw/BF16 equality | Opt-in dispatch only (full canonical target, or default-off `MESH_SPECIALIZE_GDN_VERIFY_ATTENTION` with BF16 KV); unqualified; PTX identity, operator, resources and safety pending |
| `nvfp4_swiglu_shared_tokens.rs::nvfp4_swiglu_shared_split_t5`, `nvfp4_down_shared_tokens.rs::nvfp4_down_shared_split_t5` (batch 2, 2026-11-13) | No new asm text: `%ctaid.x/y/z`, `%tid.x` reads and the existing load/decode/FMA/shuffle/SiLU/residual helpers. Two warps per channel (pair): even warp runs the unchanged T3 program on tokens 1-3, odd warp the unchanged T2+prefetch program on tokens 4-5 rebased by 3 rows; grid `[n/4]` / `[n/8]`; 0 shared, 0 local in PTX | SM120a; M1 `nvfp4_swiglu_a16_act_ninfer_silu_loads_first` / `nvfp4_a16_linear_add_decode_k17408` per row, token-row lift, and the single-warp T5 as fourth witness (`verify-shared-nvfp4-split-exact-check`) | Default-off `MESH_SPECIALIZE_VERIFY_SHARED_NVFP4_SPLIT` (4-5 rows only); local NVPTX build only; GPU, ptxas, sanitizers NOT RUN ([finding](findings/ordinary-exact-shared-verify-20261113.md)) |
| `fp8_a16_add_shared_tokens.rs::fp8_a16_add_shared_tokens_k6144/_k17408` (batch 2) | One new site group: `%ctaid.y/z` read; otherwise the `mainloop_static` ordered loads (`ld.global.nc.v2.u32`, `ld.global.v4.u32`), `opaque_u32` trip count, `accumulate_rows`, `chain_total`, `warp_reduce_sum`, `fma.rn` residual epilogue and `cvt.rn.bf16.f32`, made `pub(super)` unchanged. Codes loaded once per iteration for up to 5 named token chains; constant-index epilogue; 0 local, 0 shared in PTX | SM120a; M1 `fp8_a16_linear_add_decode_k*` per row, token-row `fp8_a16_add_token_rows_k*`, FP64 oracle (`verify-shared-fp8-add-exact-check`, disjoint and exact alias) | Default-off `MESH_SPECIALIZE_VERIFY_SHARED_FP8_ADD` (GDN/attention output K6144 and FP8 down K17408, 4-5 rows); GPU NOT RUN |
| `attention_split_v2/shared.rs::attention_split_shared_bf16_v2[_position]` (batch 2) | `%ctaid.z` read; otherwise the unchanged v2 `stage_tile` (`cp.async`), `State::<1>::{scores,update,accumulate,store}`, `clear_inactive`, `bar.sync 0`, `shfl`, `ex2.approx`, `fma.rn`. One CTA per (KV head, split): K/V staged once, each token keeps its own M1 partition (`tiles_z`, `active_z`, begin/end) and key count; tokens outside their range do nothing; tail zero-fill from `past+T` only reaches masked scores. 49,152 B static shared, 0 local in PTX | SM120a; M1 `attention_split_fine_bf16_v2` (rows 1) + reduce per token, canonical lift, every partial record word and final BF16/FP32 (`verify-shared-attention-exact-check`) | Default-off `MESH_SPECIALIZE_VERIFY_SHARED_ATTENTION` (needs attention parent, BF16 KV); GPU NOT RUN |

| Source symbol | Operation | Required target | Independent reference | Status |
| --- | --- | --- | --- | --- |
| `a16_verify/down_add_v2.rs::e2m1x8_to_f32` | `cvt.rn.f16x2.e2m1x2` x4, `cvt.f32.f16` x8 (same sequence as `nvfp4_swiglu_a16.rs::e2m1x8_to_f32`) | SM120a | Existing `nvfp4_verify_down_add` bitwise (`nvfp4-verify-down-v2-check`) plus decoded FP64 oracle | Default off; GPU NOTRUN |
| `a16_verify/down_add_v2.rs::weights` | `ld.global.nc.v2.u32` codes, `ld.global.nc.u8` K16 scale (same as `down_add.rs::weights`) | SM120a | Same | Default off; GPU NOTRUN |
| `a16_verify/down_add_v2.rs::nvfp4_verify_down_add_v2` | Reused `down_add.rs::activation` and `decode_scale`, FP32 FMA/add, BF16 RNE, shuffle reduction; PTX .local count 0 | SM120a | Same | Default off; GPU NOTRUN |
| `kv_fp8_verify_v2.rs::shared_base` and module-scope `global_asm!` | Extern dynamic shared `kv_fp8_verify_v2_tiles` (78,592 B): Q codes/scales, swizzled K/V codes, FP16 V, gathered scales (V scale as splat FP16x2), one FP16 P plane, alpha | SM120a | `kv-fp8-verify-v2-check`: F1b path and host FP64, max/mean 2e-2/2e-3 | KV_FP8_VERIFY_V2; default off; GPU NOTRUN |
| `kv_fp8_verify_v2/tile.rs::{issue_tile,scores,stage_values,dequant_half,State::{update,consume,accumulate}}` | Copy of the F1b verify tile: `mma_mxf8` QK, single-plane `pack_f16x2` P, `mma_f16` PV, `cvt.rn.f16x2.e4m3x2` + `mul.rn.f16x2` V convert, cp.async staging via `attention_prompt_ops` | SM120a | Same op check; rows 2 and 5 | PTX `.local` count 0 |
| `kv_fp8_verify_v2/query.rs` | Warp-per-row H256 butterfly with `shfl.sync.bfly`, register-pair stages, FP8 `cvt.rn.satfinite.e4m3x2`; no CTA barriers | SM120a | Same op check | Same arithmetic order as the F1b CTA transform |
| `kv_fp8_verify_v2/merge.rs` | Natural merge: `shfl.sync.bfly` block max/sum, `ex2.approx`, `div.rn`, `cvt.rn.bf16.f32`; static shared 1,056 B `kv_fp8_verify_v2_merge_scratch` | SM120a | Same op check | Replaces `attention_split_reduce_bf16` only under the flag |
| `kv_fp8_verify_v2.rs::launch_bounds` | Adds `.maxntid 256` and `.maxnreg 232` to the two v2 partial entries before JIT; no other entry changes | SM120a | Host idempotence test | Raw rustc PTX needs the same directives for offline ptxas |
| `kv_fp8_verify_v2/tile.rs::opaque` | Register-only `mov.u32` hiding the QK k-loop bound so the loop stays rolled | SM120a | Same op check; ptxas at cap 232: 168 regs, 0 B spill (was 292 B) | No arithmetic change |

### Fused prefill residual/norm/quantize, 2026-10-30

| Source symbol | New sites | Target and independent reference | Status |
| --- | --- | --- | --- |
| `prefill_fused_quant.rs::{scratch,store_word,load_word}` | `.shared .align 16 .b8 prefill_fused_quant_scratch[10304]` (16 reduction words, 2560-word rounded row), `mov.u32` base, `st.shared.u32`/`ld.shared.u32` | SM120a; separate `*_norm_bf16_prefill` + `fp8_quantize_bf16_rows` / `nvfp4_quantize_ninfer` bitwise (`prefill-fused-quant-check`) | Default off; ptxas 56 regs, 0 stack/spill; GPU NOT RUN |
| `prefill_fused_quant.rs::prefill_fused_quant` | No other new sites: reuses `norm_prefill.rs` (`block_sum_halves`, `pair_of`), `norm_v2.rs`, `embedding_norm.rs` (`add.rn`, BF16 RNE, partials, `bar.sync 0`), `prefill_small_ops.rs` (`div.rn`, full-mask `shfl.sync.bfly`), `fp8_quantize.rs::encode_e4m3fn_rne`, `nvfp4_quantize_ninfer::quantize_group` | Same | Same |
| `nvfp4_quantize_ninfer.rs::quantize_group` | Existing group arithmetic moved unchanged out of the entry; entry stores its result | Existing NVFP4 quantizer checks | No arithmetic change |

### Packed fused NVFP4 epilogue, 2026-11-07

See [the finding](findings/prefill-fused-quant-packed-20261107.md).

| Source symbol | New sites | Target and independent reference | Status |
| --- | --- | --- | --- |
| `prefill_fused_quant.rs::prefill_fused_quant_packed` | New entry; `fused::<true>` body shared with the unchanged `prefill_fused_quant` (`fused::<false>`). No new shared declaration: reuses `prefill_fused_quant_scratch` and all norm/FP8 sites above | SM120a; `prefill-fused-quant-check` bitwise vs separate norm + `nvfp4_quantize_ninfer` | Opt-in `MESH_SPECIALIZE_PREFILL_FUSED_QUANT_PACKED`, default off; UNQUALIFIED: NOT BUILT, ptxas and GPU NOT RUN |
| `prefill_fused_quant.rs::load_quad` | `ld.shared.v4.u32` of four staged pairs at `ROW_OFFSET + group * 32` (16-byte aligned) replacing four `ld.shared.u32` | Same check | UNQUALIFIED |
| `nvfp4_quantize_ninfer.rs::e2m1x8_magnitudes` | Four `cvt.rn.satfinite.e2m1x2.f32` on nonnegative magnitudes in [0, 6] (high value as operand `a`, upper nibble), scoped `.reg .b8`, `mov.b32 {c0, c1, c2, c3}` | Same check, plus host table `prefill_fused_quant_e2m1_tests.rs`: software threshold encoder = PTX `.rn` nearest-even oracle at every level, midpoint tie and their f32 neighbours, and a 2^-12-step dense sweep of [0, 6] | UNQUALIFIED; hardware nibble order unverified until the GPU check |
| `nvfp4_quantize_ninfer.rs::{group_scale,bounded_magnitude,quantize_group_packed}`, `nvfp4_quantize_ninfer/e2m1.rs` | None new: existing `div.rn`/`mul.rn`/E4M3 scale sites split into helpers; `encode_e2m1_magnitude` moved unchanged to the asm-free `e2m1.rs`; `sign_byte` is Rust integer ops | Existing NVFP4 quantizer checks | `quantize_group` and `nvfp4_quantize_ninfer` keep the software encoder |

### Warp-query FP8 draft decode partial, 2026-11-04

| Source symbol | New sites | Target and independent reference | Status |
| --- | --- | --- | --- |
| `kv_fp8_grouped_mma.rs::fp8_kv_grouped_mma_decode_warp[_position]` | New entries over the existing decode tile; `_position` adds `griddepcontrol.wait`/`launch_dependents` (PDL table above); `.maxntid 256,1,1` / `.minnctapersm 2` from `ptx_launch_bounds/grouped.rs` | SM120a; `mtp-fp8-warp-query-check`: bitwise partial/BF16/FP32 equality with `fp8_kv_grouped_mma_decode[_position]` plus host FP64 | Opt-in `MESH_SPECIALIZE_MTP_FP8_WARP_QUERY`, default off; NOT BUILT, GPU NOT RUN |
| `kv_fp8_grouped_mma/warp.rs::prepare_rows` | Reuses `kv_fp8_verify_v2/query.rs::{lane_stage,register_stage,warp_max}` (`shfl.sync.bfly.b32` full mask), `kv_fp8_hadamard::{store,store_byte,quantize}`, `div.rn.f32`; no CTA barrier | Same check; same stride order/operands as `tile.rs::prepare_queries` | Replaces 156 `bar.sync` per CTA |
| `kv_fp8_grouped_mma/warp.rs::opaque` | Register-only `mov.u32` hiding the QK k-loop bound (copy of `kv_fp8_verify_v2/tile.rs::opaque`) | Same check; ptxas zero-stack/zero-spill gate pending | No arithmetic change |

### N=5120 64x64 FP8 prefill tile, 2026-11-05

| Source symbol | New sites | Target and independent reference | Status |
| --- | --- | --- | --- |
| `fp8_a8_prefill_tma_tiles.rs::t64r64::fp8_a8_prefill_tma_mxf8_t64r64` | None: a new `tile!` instance (64x64, 2x2 warps of 32x32, 128 threads, 3 stages, 50,240 B) reusing `ptx::{expect_tx,load_tile,wait_barrier,arrive,init_barrier,sync_all}`, `ldmatrix_x4/_x2`, `instructions.rs::{swizzle,mma_mxf8}` and the macro's `mul.rn`/`cvt.rn.bf16.f32`/`st.shared.b32`/`v4` epilogue | SM120a; NInfer 2c94555b `Fp8A8T64R64K128` (`fp8_instances.cuh:22`, `projection/fp8/shapes/n5120_k6144.cu:36-37`); `fp8-prefill-n5120-t64r64-check`: BF16/FP32 bitwise vs `fp8_a8_prefill_tma_mxf8` plus host FP64 | Opt-in `MESH_SPECIALIZE_FP8_PREFILL_N5120_T64R64`, default off; NOT BUILT, GPU NOT RUN |

### Prefill/MTP0 wave 1 (bit-preserving), 2026-11-14

See [the finding](findings/prefill-mtp0-wave1-20261114.md). NOT RUN on GPU; ptxas not run.

| Source symbol | New sites | Target and independent reference | Status |
| --- | --- | --- | --- |
| `attention_split_reduce_v2.rs::scratch` | Module-scope `global_asm!` `.shared .align 16 .b8 attention_split_reduce_v2_scratch[14344]` (512 headers, 512 max/exp pairs, 512 entries, count+sum) and `mov.u32` of its address (`pure, nomem`) | SM120a; `attention-reduce-v2-exact-check`: bitwise vs `attention_split_reduce_bf16`, plus the FP64 attention oracle on real `attention_split_fine_bf16_v2` partials and a host FP64 merge on synthetic records | `MESH_SPECIALIZE_ATTENTION_REDUCE`, default `v2` since 2026-11-14 (lead A/B: decode +1.22% at 32K, tokens identical); `v1` selectable |
| `attention_split_reduce_v2.rs::load_word` | `ld.shared.b32` of a published scratch word after `bar.sync 0` | Same check | Same |
| `attention_split_reduce_v2.rs::attention_split_reduce_bf16_v2` | No other new sites. Reuses `attention_split_math.rs` (`coordinates`, `store_word` = `st.shared.b32`, `barrier` = `bar.sync 0` x4 reached by all 256 threads, `exp` = `mul.rn` + `ex2.approx.f32`, `divide` = `div.rn.f32`, `round_bf16` = `cvt.rn.bf16.f32`) and `grid_dependency` wait/trigger. Rustc PTX (local `just specialize-ptx`): 0 `.local`, 0 `fma` | Same check | Not in `pdl::ENTRIES`/`VERIFY_ENTRIES` (no PDL attribute) |
| `nvfp4_quantize_ninfer.rs::nvfp4_quantize_ninfer_packed` | New entry, no new sites: existing `thread_index`, `ld.global.nc.v4.u32`, `quantize_group_packed` (`cvt.rn.satfinite.e2m1x2.f32`, E4M3 scale `cvt`, `div.rn`/`mul.rn`); the effective store is skipped for a null pointer | SM120a; `nvfp4-quantize-packed-exact-check`: bitwise vs `nvfp4_quantize_ninfer` and host `nvfp4_quantize_reference`, widths 5120/17408, rows 1..2048 | `MESH_SPECIALIZE_NVFP4_QUANTIZE_PACKED`, default `on` since 2026-11-14 (lead A/B: prefill -0.86% at 8K, tokens identical); `off` selectable |
| `prefill_fused_quant.rs::quantize_nvfp4::<true>` | No new sites: the effective store is skipped for a null pointer (packed entry only) | Same check (fused site, every row count) | Same opt-in; 65..=255-row packed opt-in unchanged |

### Prefill wave 2 (bit-identical), 2026-11-14

See [the finding](findings/prefill-wave2-20261114.md). Local NVPTX build and PTX body diffs only;
ptxas, GPU, sanitizers NOT RUN. Default entries' PTX is unchanged against the pre-wave-2 build
after register/label normalization (`fp8_gemm_tail_partial_producer`,
`fp8_a8_swiglu_prefill_tma_t128r256`, `attention_prompt_bf16_tiled`, `attention_prep_qk_fused`,
`nvfp4_a4_*_prefill_tma_ldm`, `ws2`: identical; the opt-in `nvfp4_a4_*_prefill_tma_ws`: one
inverted branch predicate, same control flow).

| Source symbol | New sites | Target and independent reference | Status |
| --- | --- | --- | --- |
| `nvfp4_a4_swiglu_tma/ptx.rs::wait::<HINT>` (+ `SUSPEND_TICKS`) | None new: dispatches to the existing `wait_barrier` or `wait_barrier_suspend` (`mbarrier.try_wait.parity.shared::cta.b64 ready, [a], p, 0x989680`, `selp.u32`, Rust retry loop) | NInfer 2c94555b `pipeline.cuh:87-100` | Used only by the wave-2 entries below |
| `nvfp4_a4_swiglu_tma.rs::nvfp4_a4_swiglu_prefill_tma_ws_hint`, `nvfp4_a4_linear_add_tma.rs::nvfp4_a4_linear_add_prefill_tma_ws_hint` (C-2) | No new asm text: the `_ws` body (`produce::<true>`, `consume_ws::<true>`) with the hinted wait on full and empty barriers; existing `setmaxnreg.dec/inc 40/232`, `ldmatrix`, TMA, `mma_nvfp4`; `.maxntid 384, 1, 1` + `.maxnreg 168` from `ptx_launch_bounds/nvfp4_tma_ws.rs` | SM120a; `nvfp4-tma-ws-exact-check`: zero tolerance vs `_ldm` (default) and `_tma`, N=17,408/K=5,120 and N=5,120/K=17,408, rows 256..2048 incl. in-place down | Opt-in `MESH_SPECIALIZE_NVFP4_TMA_WS` = `on`, `down` or `swiglu`, plus `MESH_SPECIALIZE_NVFP4_TMA_WS_HINT=on`; default off |
| `nvfp4_a4_*_prefill_tma_ws` (C-1/D-1, existing entries) | None: header now `.maxntid 384, 1, 1` + `.maxnreg 168` in both the loader and `just specialize-ptx` (was `.maxnreg 168` only); host requires <=168 registers, 0 local bytes | Same check | `MESH_SPECIALIZE_NVFP4_TMA_WS` (`off`, `on`, `down`, `swiglu`), default off |
| `fp8_gemm_tail_producer.rs::fp8_gemm_tail_partial_producer_hint` (B-2) | No new asm text: `run::<true>` of the producer mainloop, both mbarrier waits through `ptx::wait::<true>`; bounds from `fp8_mainloop::KERNELS` (288 / 168) | SM120a; `fp8-prefill-wave2-exact-check`: BF16 + raw FP32 bitwise vs `fp8_gemm_tail_partial_producer` at the five 128x256 projection shapes, split and unsplit, plus host FP64 | `MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP_HINT`, default `on` since wave 3 (lead A/B 6215e12ea); `off` selectable |
| `fp8_a8_swiglu_bulk.rs::fp8_a8_swiglu_prefill_tma_t128r256_producer[_hint]` (B-1) | No new asm text: the Bulk tile's `issue` (TMA, `expect_tx`), `Bases::step` (`ldmatrix` x4/x2 at immediate offsets, `mma_mxf8`) of the tail producer, `arrive`, `cvt.rn.bf16.f32` store; 288 threads, bounds from `fp8_mainloop::KERNELS` | SM120a; same check: bitwise vs `fp8_a8_swiglu_prefill_tma_t128r256`, rows 193..2048; third way `fp8_a8_swiglu_prefill_mxf8` at the existing one-ULP bound | Opt-in `MESH_SPECIALIZE_FP8_SWIGLU_PRODUCER` = `on` or `hint`; default off |
| `attention_prompt_tiled.rs::attention_prompt_bf16_tiled_vf16` (A-0) | None: the tiled body with `block_step::<_, false>` (no `convert_v`, i.e. no `ld.shared.v4`/`cvt.rn.f16x2.f32`/`st.shared.v4` pass) | SM120a; `prompt-v-convert-timing`: bitwise vs `attention_prompt_bf16_tiled` on RNE-FP16 V (`reference/attention_v_fp16.rs`) | Routed as the prompt reader under `MESH_SPECIALIZE_KV_V_FP16=on` (wave 3); `kv-v-fp16-exact-check` |
| `attn_prep_fused.rs::attention_prep_qk_fused_v2` (E-3) | One: `shfl.sync.bfly.b32` of a packed BF16 pair (offset 16) for the RoPE partner. Otherwise the existing `load_pairs`, `square_sum`, `rsqrt.approx`, `mul.rn`/`add.rn`/`div.rn`, RNE rounding | SM120a; `attn-prep-qk-v2-exact-check`: zero tolerance vs `attention_prep_qk_fused` (Q, K, gate), 24/4 heads, width 256, rotary 64, rows 1..2048 | Opt-in `MESH_SPECIALIZE_ATTN_PREP_QK=v2`; default `v1` |

### Prefill wave 3: FP16 V cache, 2026-11-14

See [the finding](findings/prefill-wave3-vf16-20261114.md). Local NVPTX build and PTX body diff
only (6 new entries, 0 existing entries changed); ptxas, GPU, sanitizers NOT RUN. All entries are
selected only by `MESH_SPECIALIZE_KV_V_FP16=on` (default off).

| Site | PTX | Reference | Selection / limits |
| --- | --- | --- | --- |
| `attention_v_fp16.rs::f16_to_f32` (guarded append) | New: `cvt.f32.f16` of the stored FP16 word (exact for every binary16) | Host `attention_v_fp16_reference::fp16_value`; exhaustive test `readback_is_exact_exactly_inside_the_fp16_lattice` | Readback comparison only; not an output |
| `attention_v_fp16.rs::append_guarded` | New: `red.relaxed.gpu.global.add.u32 [counter], 1` per inexact element; reuses `pack_f16x2` (`cvt.rn.f16x2.f32`, the prompt kernel's `convert_v` instruction) and `grid_dependency` wait/trigger | `kv-v-fp16-exact-check`: V cache = host RNE FP16 image; guard count = host count on adversarial V | `attention_kv_append_v_fp16_guarded[_position]`, block 256, shared 0; counter one aligned global u32 per forward object; host fails the forward before commit if nonzero |
| `attention_split_v2/vf16.rs::halves` | New: `mov.b32 {l, h}` + two `cvt.f32.f16` (exact) | Same check: bitwise vs `attention_split_fine_bf16_v2` (decode and verify, value and position), FP64 third way | `attention_split_fine_vf16_v2[_position]`; grid/block/static shared as the BF16 entry; BF16 entries' PTX unchanged |
| `attention_split_mma/vf16.rs::to_bf16x2`, `convert_own_chunks` | New: `ld.shared.v4.b32`, per word `mov.b32 {l, h}` + two `cvt.f32.f16` + `cvt.rn.bf16x2.f32` (existing `pack_bf16x2`), `st.shared.v4.b32`; own `stage_tile` chunks only, after `cp.async.wait_group 0`, before the publishing `bar.sync` | Same check: bitwise vs `attention_split_fine_bf16_mma` rows 2..=5, value and position, with `fp8_kv_verify_v2_merge` | `attention_split_fine_vf16_mma[_position]`; 128 threads, 49,152 B static shared; PDL lists include both |

## Prefill wave 4 classified FP16 V append

`attention_v_fp16.rs::append_classified` owns
`attention_kv_append_v_fp16_classified[_position]`. Uses existing
`cvt.rn.f16x2.f32` / `cvt.f32.f16` and one
`red.relaxed.gpu.global.add.u32` to one of three aligned counters per classified
element. Counter slots are overflow including infinity, subnormal loss, NaN.
PDL wait precedes the position read; dependent launch trigger follows append.
Reference: `reference/attention_v_fp16/tests.rs::all_bf16_words_match_the_device_conversion_classes`,
the independent half-lattice oracle and `kv-v-fp16-exact-check` round section.
Finding: `findings/prefill-wave3-vf16-20261114.md`, wave 4. No GPU validation.
