mod admission;
mod baseline;
mod checkpoint;
mod chunked_bench;
mod entry;
mod fixtures;
#[cfg(target_os = "linux")]
mod lifecycle_observation;
mod mlp_workspace;
mod model;
mod model_bench;
mod model_profile;
mod model_score;
mod mtp;
mod mtp_draft_graph;
mod mtp_draft_prefill_fused;
mod mtp_draft_prefill_wide;
mod native_mtp_activation;
mod native_mtp_fc_resident;
mod native_mtp_forward;
mod native_mtp_q4_resident;
mod native_mtp_q8_projection_resident;
mod native_mtp_qualify;
mod native_mtp_report;
mod native_mtp_residency;
mod ninfer_inspect;
mod ninfer_op_probe;
mod nvfp4_a16_down;
mod nvfp4_prmt;
mod observations;
mod parity_contract;
mod parity_diagnostics;
mod prefill_boundary_check;
mod probe;
mod request_sequence;
mod session_zero_model;
mod stream_check;
mod stream_speculation;
mod stream_verify_check;
mod target_batch_decode;

use crate::command::DynResult;

pub(crate) fn run(args: &[String]) -> DynResult<()> {
    match args {
        #[cfg(target_os = "linux")]
        [command, rest @ ..] if command == "lifecycle-observation" => {
            lifecycle_observation::run(rest)
        }
        [command, rest @ ..] if command == "mtp-ops-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::mtp_ops)
        }
        [command, rest @ ..] if command == "qwen-prefill-boundary-check" => prefill_boundary_check::run(rest),
        [command, rest @ ..] if command == "parity-gate" => parity_contract::run(rest),
        [command, rest @ ..] if command == "technique-runtime-report" => {
            parity_contract::run_technique_runtime(rest)
        }
        [command, rest @ ..] if command == "technique-oracle-gen" => {
            parity_contract::run_technique_oracle(rest)
        }
        [command, rest @ ..] if command == "technique-raw-assemble" => {
            parity_contract::run_technique_raw(rest)
        }
        [command, rest @ ..] if command == "ninfer-op-probe" => ninfer_op_probe::run(rest),
        [command, rest @ ..] if command == "parity-collect" => parity_contract::run_collect(rest),
        [command, rest @ ..] if command == "parity-import-ours" => parity_contract::run_raw(rest),
        [command, rest @ ..] if command == "parity-bench-ours" => parity_contract::run_bench(rest),
        [command, rest @ ..] if command == "parity-bench-ninfer" => {
            parity_contract::run_bench_ninfer(rest)
        }
        [command, rest @ ..] if command == "parity-import-ninfer" => {
            parity_contract::run_import_ninfer(rest)
        }
        [command, rest @ ..] if command == "parity-run" => parity_contract::run_execute(rest),
        [command, rest @ ..] if command == "parity-ptx" => parity_diagnostics::run(rest),
        [command, rest @ ..] if command == "mtp-draft-graph-check" => mtp_draft_graph::run(rest),
        [command, rest @ ..] if command == "native-mtp-forward-check" => {
            native_mtp_forward::run(rest)
        }
        [command, rest @ ..] if command == "native-mtp-activation-check" => {
            native_mtp_activation::run(rest)
        }
        [command, rest @ ..] if command == "target-batch-decode-check" => {
            target_batch_decode::run(rest)
        }
        [command, rest @ ..] if command == "native-mtp-residency-check" => {
            native_mtp_residency::run(rest)
        }
        [command, rest @ ..] if command == "native-mtp-q8-fc-resident-check" => {
            native_mtp_fc_resident::run(rest)
        }
        [command, rest @ ..] if command == "native-mtp-q4-resident-check" => {
            native_mtp_q4_resident::run(rest)
        }
        [command, rest @ ..] if command == "native-mtp-q8-projection-resident-check" => {
            native_mtp_q8_projection_resident::run(rest)
        }
        [command, rest @ ..] if command == "native-mtp-qualify" => {
            native_mtp_qualify::run(rest)
        }
        [command, rest @ ..] if command == "ninfer-inspect" => ninfer_inspect::run(rest),
        [command, rest @ ..] if command == "qwen-chunked-bench" => chunked_bench::run(rest),
        [command, rest @ ..] if command == "qwen-model-profile" => model_profile::run(rest),
        [command, rest @ ..] if command == "qwen-model-score" => model_score::run(rest),
        [command, rest @ ..] if command == "qwen-stream-check" => stream_check::run(rest),
        [command, rest @ ..] if command == "qwen-stream-verify-check" => {
            stream_verify_check::run(rest)
        }
        [command, rest @ ..] if command == "qwen-native-mtp-stream-spec" => {
            stream_speculation::run(rest)
        }
        [command, rest @ ..] if command == "qwen-mtp-reference" => mtp::reference(rest),
        [command, rest @ ..] if command == "qwen-mtp-check" => mtp::run(rest),
        [command, rest @ ..] if command == "mlp-workspace-check" => mlp_workspace::run(rest),
        [command, rest @ ..] if command == "qwen-model-bench" => model_bench::run(rest),
        [command, rest @ ..] if command == "qwen-request-sequence" => request_sequence::run(rest),
        [command, rest @ ..] if command == "qwen-model-trace" => model::trace(rest),
        [command, rest @ ..] if command == "qwen-model-reference" => model::reference(rest),
        [command, rest @ ..] if command == "qwen-model-check" => model::check(rest),
        [command, rest @ ..] if command == "qwen-resident-gdn-check" => entry::resident_gdn(rest),
        [command, rest @ ..] if command == "qwen-resident-attention-check" => {
            entry::resident_attention(rest)
        }
        [command, rest @ ..] if command == "qwen-fp8-mlp-check" => entry::fp8_mlp(rest),
        [command, rest @ ..] if command == "qwen-residency-check" => entry::residency(rest),
        [command, rest @ ..] if command == "qwen-attention-check" => entry::attention(rest),
        [command, rest @ ..] if command == "qwen-projection-check" => entry::projections(rest),
        [command, rest @ ..] if command == "qwen-entry-check" => entry::run(rest),
        [command, rest @ ..] if command == "checkpoint-import" => checkpoint::run(rest),
        [command, rest @ ..] if command == "admission-probe" => admission::run(rest),
        [command, rest @ ..] if command == "baseline" => baseline::run(rest),
        [command, rest @ ..] if command == "baseline-plan" => fixtures::run(rest),
        [command, rest @ ..] if command == "nvfp4-probe" => probe::run(rest),
        [command, rest @ ..] if command == "candidate-fp8-add-check" => {
            probe::candidate_fp8_add(rest)
        }
        [command, rest @ ..] if command == "candidate-prompt-v-fp16-check" => {
            probe::candidate_prompt_v_fp16(rest)
        }
        [command, rest @ ..] if command == "nvfp4-a16-down-check" => nvfp4_a16_down::run(rest),
        [command, rest @ ..] if command == "nvfp4-prmt-check" => nvfp4_prmt::synthetic(rest),
        [command, rest @ ..] if command == "nvfp4-prmt-real-check" => nvfp4_prmt::real(rest),
        [command, rest @ ..] if command == "nvfp4-a16-swiglu-check" => {
            probe::nvfp4_a16_swiglu(rest)
        }
        [command, rest @ ..] if command == "native-mtp-q8-gemv-check" => {
            probe::native_mtp_q8_gemv(rest)
        }
        [command, rest @ ..] if command == "native-mtp-q8-fc-check" => {
            probe::native_mtp_q8_fc(rest)
        }
        [command, rest @ ..] if command == "native-mtp-q8-fc-k64-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::draft_fc_k64)
        }
        [command, rest @ ..] if command == "native-mtp-q8-fc-mma-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::draft_fc_mma)
        }
        [command, rest @ ..] if command == "native-mtp-q8-fc-vector-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::draft_fc_vector)
        }
        [command, rest @ ..] if command == "native-mtp-q8-fc-pipeline-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::draft_fc_pipeline)
        }
        [command, rest @ ..] if command == "native-mtp-q8-fc-pipeline-real-check" => {
            entry::draft_fc_pipeline_resident(rest)
        }
        [command, rest @ ..] if command == "verify-fp8-down-family-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::verify_down_projection)
        }
        [command, rest @ ..] if command == "nvfp4-down-shared-check" => {
            probe::run_probe(rest,mesh_specialize::kernels::canonical_nvfp4_rows::check_shared)
        }
        [command, rest @ ..] if command == "nvfp4-swiglu-shared-check" => {
            probe::run_probe(rest,mesh_specialize::kernels::canonical_nvfp4_rows::check_shared_swiglu)
        }
        [command, rest @ ..] if command == "verify-shared-swiglu-exact-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::canonical_nvfp4_rows::check_verify_shared_swiglu)
        }
        [command, rest @ ..] if command == "verify-shared-down-exact-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::canonical_nvfp4_rows::check_verify_shared_down)
        }
        [command, rest @ ..] if command == "verify-shared-fp8-exact-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::canonical_fp8_shared::check_verify_shared)
        }
        [command, rest @ ..] if command == "verify-shared-nvfp4-split-exact-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::canonical_nvfp4_rows::check_verify_shared_split)
        }
        [command, rest @ ..] if command == "verify-shared-fp8-add-exact-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::canonical_fp8_add_rows::check_shared)
        }
        [command, rest @ ..] if command == "verify-shared-attention-exact-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::canonical_bf16_attention::check_shared)
        }
        [command, rest @ ..] if command == "attention-reduce-v2-exact-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::attention_split_reduce::check)
        }
        [command, rest @ ..] if command == "nvfp4-quantize-packed-exact-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::nvfp4_quantize_packed)
        }
        [command, rest @ ..] if command == "residual-fold-exact-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::residual_fold)
        }
        [command, rest @ ..] if command == "nvfp4-tma-ws-exact-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::prefill_wave2::nvfp4_tma_ws_exact)
        }
        [command, rest @ ..] if command == "nvfp4-tma-ws-timing" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::prefill_wave2::nvfp4_tma_ws_timing)
        }
        [command, rest @ ..] if command == "fp8-prefill-wave2-exact-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::prefill_wave2::fp8_prefill_wave2_exact)
        }
        [command, rest @ ..] if command == "fp8-prefill-wave2-timing" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::prefill_wave2::fp8_prefill_wave2_timing)
        }
        [command, rest @ ..] if command == "prompt-v-convert-timing" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::prefill_wave2::prompt_v_convert_timing)
        }
        [command, rest @ ..] if command == "attn-prep-qk-v2-exact-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::prefill_wave2::attn_prep_qk_v2_exact)
        }
        [command, rest @ ..] if command == "attn-prep-qk-v2-timing" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::prefill_wave2::attn_prep_qk_v2_timing)
        }
        [command, rest @ ..] if command == "kv-v-fp16-exact-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::prefill_wave2::kv_v_fp16_exact)
        }
        [command, rest @ ..] if command == "fp8-grouped-reduce-v2-exact-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::prefill_wave2::fp8_grouped_reduce_v2_exact)
        }
        [command, rest @ ..] if command == "nvfp4-shared-token-guards-check" => {
            probe::run_probe(rest,mesh_specialize::kernels::canonical_nvfp4_rows::check_shared_rejected)
        }
        [command, rest @ ..] if command == "native-mtp-q4-head-check" => {
            probe::native_mtp_q4_head(rest)
        }
        [command, rest @ ..] if command == "nvfp4-a16-swiglu-real-check" => {
            probe::nvfp4_a16_swiglu_real(rest)
        }
        [command, rest @ ..] if command == "attention-v2-check" => probe::attention_v2(rest),
        [command, rest @ ..] if command == "attention-prompt-check" => {
            probe::attention_prompt(rest)
        }
        [command, rest @ ..] if command == "attention-prompt-tiled-check" => {
            probe::attention_prompt_tiled(rest)
        }
        [command, rest @ ..] if command == "verify-attention-mma-check" => {
            probe::verify_attention_mma(rest)
        }
        [command, rest @ ..] if command == "kv-fp8-verify-mma-check" => {
            probe::kv_fp8_verify_mma(rest)
        }
        [command, rest @ ..] if command == "session-zero-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::session_zero_check::run)
        }
        [command, rest @ ..] if command == "session-zero-model-check" => {
            session_zero_model::run(rest)
        }
        [command, rest @ ..] if command == "kv-fp8-hw-decode-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::kv_fp8_hw_decode_check::run)
        }
        [command, rest @ ..] if command == "mtp-draft-prefill-wide-check" => {
            mtp_draft_prefill_wide::run(rest)
        }
        [command, rest @ ..] if command == "mtp-draft-prefill-fused-check" => {
            mtp_draft_prefill_fused::run(rest)
        }
        [command, rest @ ..] if command == "kv-fp8-prompt-direct-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::kv_fp8_prompt_direct_check::run)
        }
        [command, rest @ ..] if command == "kv-fp8-grouped-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::kv_dtype::grouped_check::run)
        }
        [command, rest @ ..] if command == "mtp-fp8-warp-query-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::kv_dtype::grouped_check::warp_query)
        }
        [command, rest @ ..] if command == "kv-fp8-verify-v2-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::kv_fp8_verify_v2_check::run)
        }
        [command, rest @ ..] if command == "kv-fp8-prompt-mma-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::kv_fp8_prompt_mma_check::run)
        }
        [command, rest @ ..] if command == "kv-fp8-prompt-mma-v2-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::kv_fp8_prompt_mma_v2_check::run)
        }
        [command, rest @ ..] if command == "kv-fp8-prompt-mma-v3-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::kv_fp8_prompt_mma_v3_check::run)
        }
        [command, rest @ ..] if command == "prefill-attn-vector-io-check" => {
            probe::prefill_attn_vector_io(rest)
        }
        [command, rest @ ..] if command == "prefill-attn-split-loop-check" => probe::run_probe(
            rest,
            mesh_specialize::kernels::prefill_attn_vector_io_check::run_split_loop,
        ),
        [command, rest @ ..] if command == "fp8-swiglu-tma-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::fp8_swiglu_tma_check::run)
        }
        [command, rest @ ..] if command == "attn-prep-fused-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::attn_prep_fused_check::run)
        }
        [command, rest @ ..] if command == "prefill-residual-norm-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::prefill_residual_norm_check::run)
        }
        [command, rest @ ..] if command == "prefill-fused-quant-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::prefill_fused_quant)
        }
        [command, rest @ ..] if command == "prefill-norm-rsqrt-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::prefill_norm_rsqrt_check::run)
        }
        [command, rest @ ..] if command == "mtp-draft-fp8-kv-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::mtp_draft_fp8_kv_check::run)
        }
        [command, rest @ ..] if command == "prefill-small-kernels-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::prefill_small_check::run)
        }
        [command, rest @ ..] if command == "prefill-fp8-quantize-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::candidate_checks::prefill_fp8_quantize)
        }
        [command, rest @ ..] if command == "fp8-gemm-tail-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::fp8_gemm_tail_check::run)
        }
        [command, rest @ ..] if command == "fp8-prefill-wait-hint-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::fp8_gemm_tail_check::wait_hint)
        }
        [command, rest @ ..] if command == "fp8-prefill-mainloop-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::fp8_gemm_tail_check::mainloop)
        }
        [command, rest @ ..] if command == "fp8-prefill-n5120-t64r64-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::fp8_gemm_tail_check::n5120_t64r64)
        }
        [command, rest @ ..] if command == "fp8-prefill-bounds-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::fp8_gemm_tail_check::prefill_bounds)
        }
        [command, rest @ ..] if command == "prefill-launch-bounds-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::prefill_launch_bounds_check::run)
        }
        [command, rest @ ..] if command == "nvfp4-swiglu-ninfer-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::nvfp4_swiglu_ninfer_check::run)
        }
        [command, rest @ ..] if command == "nvfp4-down-ninfer-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::nvfp4_down_ninfer_check::run)
        }
        [command, rest @ ..] if command == "gdn-prefill-fused-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::gdn_prefill_fused_check::run)
        }
        [command, rest @ ..] if command == "gdn-verify-v2-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::gdn_verify_v2_check::run)
        }
        [command, rest @ ..] if command == "gdn-verify-fp32-window-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::gdn_verify_fp32_window_check::run)
        }
        [command, rest @ ..] if command == "fp8-verify-path-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::fp8_verify_path_check::run)
        }
        [command, rest @ ..] if command == "attention-warp-check" => probe::attention_warp(rest),
        [command, rest @ ..] if command == "attention-staged-check" => {
            probe::attention_staged(rest)
        }
        [command, rest @ ..] if command == "attention-unrolled-check" => {
            probe::attention_unrolled(rest)
        }
        [command, rest @ ..] if command == "exponential-unrolled-check" => {
            probe::exponential_unrolled(rest)
        }
        [command, rest @ ..] if command == "feature-attention-check" => {
            probe::feature_attention(rest)
        }
        [command, rest @ ..] if command == "feature-gdn-ninfer-check" => {
            probe::feature_gdn_ninfer(rest)
        }
        [command, rest @ ..] if command == "verify-small-t-check" => probe::verify_small_t(rest),
        [command, rest @ ..] if command == "gdn-t5-projection-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::gdn_t5_projection_check::check)
        }
        [command, rest @ ..] if command == "fiverow-projection-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::verify_fiverow_projection::check)
        }
        [command, rest @ ..] if command == "canonical-fp8-rows-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::canonical_fp8_rows::check)
        }
        [command, rest @ ..] if command == "canonical-fp8-attention-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::canonical_fp8_attention::check)
        }
        [command, rest @ ..] if command == "canonical-fp8-add-rows-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::canonical_fp8_add_rows::check)
        }
        [command, rest @ ..] if command == "canonical-nvfp4-rows-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::canonical_nvfp4_rows::check)
        }
        [command, rest @ ..] if command == "canonical-gdn-conv-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::canonical_gdn_conv::check)
        }
        [command, rest @ ..] if command == "canonical-fp8-shared-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::canonical_fp8_shared::check)
        }
        [command, rest @ ..] if command == "canonical-bf16-attention-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::canonical_bf16_attention::check)
        }
        [command, rest @ ..] if command == "verify-down-add-check" || command == "verify-fp8-swiglu-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::verify_epilogues::check)
        }
        [command, rest @ ..] if command == "nvfp4-verify-down-v2-check" => {
            probe::run_probe(rest, mesh_specialize::kernels::verify_down_v2::check)
        }
        [command, rest @ ..] if command == "feature-gdn-replay-check" => {
            probe::feature_gdn_replay(rest)
        }
        [command, rest @ ..] if command == "feature-graph-check" => probe::feature_graph(rest),
        [command, rest @ ..] if command == "feature-fusion-check" => probe::feature_fusion(rest),
        [command, rest @ ..] if command == "greedy-check" => probe::greedy(rest),
        [command, rest @ ..] if command == "a16-head-check" => probe::a16_head(rest),
        [command, rest @ ..] if command == "bf16-ab-decode-check" => probe::bf16_ab_decode(rest),
        [command, rest @ ..] if command == "native-parameter-check" => {
            probe::native_parameter(rest)
        }
        [command, rest @ ..] if command == "nvfp4-pipeline-check" => probe::nvfp4_pipeline(rest),
        [command, rest @ ..] if command == "feature-projection-check" => {
            probe::feature_projection(rest)
        }
        [command, rest @ ..] if command == "fp8-exact-check" => probe::fp8_exact(rest),
        [command, rest @ ..] if command == "fp8-quantize-check" => probe::fp8_quantize(rest),
        [command, rest @ ..] if command == "instruction-probe" => probe::instructions(rest),
        [command, rest @ ..] if command == "workload-probe" => probe::workloads(rest),
        [command, rest @ ..] if command == "workload-check" => probe::workload_check(rest),
        _ => Err("usage: xtask specialize fp8-quantize-check --ptx PATH --device ORDINAL --output NEW_FILE".into()),
    }
}
