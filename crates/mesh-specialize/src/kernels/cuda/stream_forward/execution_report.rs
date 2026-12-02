//! Execution report of a constructed `StreamForward`: the JSON record of its
//! arena plan, selected schedules, resolved kernels and per-forward transfers.

use super::{
    StreamForward,
    ab_schedule::PairedAb,
    conv_prefill, decode_graph_exec, decode_norm, fp8_gemm_tail, fp8_swiglu_prefill,
    fp8_swiglu_prefill_tma, functions, gated_norm_prefill, gdn_chunked, gdn_chunked_ninfer,
    gdn_gating_ninfer, head_schedule,
    kv_fp8::{KvFp8, direct::Direct},
    norm_kernel, nvfp4_linear_add_prefill, nvfp4_quantize_schedule, nvfp4_swiglu_prefill,
    prefill_dispatch_table, prefill_fused_quant, prefill_residual_norm, prefill_small,
    prompt_attention,
    split_attention::SplitAttention,
    staged_attention::StagedAttention,
    verify_graph_exec,
};
use serde_json::{Value, json};

impl StreamForward<'_, '_, '_> {
    pub(in crate::kernels::cuda) fn report(&self) -> Value {
        let mut report = json!({
            "max_rows": self.max_rows,
            "stream_max_rows": self.stream_max_rows,
            "weight_representations": self.bound.representation_report(),
            "arena_bytes": self.arena_bytes,
            "arena_peak_live_bytes": self.peak_live_bytes,
            "attention_profile": self.attention_profile.name(),
            "attention_warp_fp64_handle_resolved": self.kernels.causal_attention_warp.is_some(),
            "attention_unrolled_fp64_handle_resolved": self.kernels.causal_attention_unrolled.is_some(),
            "fp8_decode_schedule": self.kernels.fp8_decode_report(),
            "fp8_quantize_schedule": self.kernels.fp8_quantize_schedule.name(),
            "nvfp4_swiglu_schedule": self.kernels.nvfp4_swiglu_report(),
            "nvfp4_prefill_schedule": self.kernels.nvfp4_prefill_schedule.name(),
            "fp8_residual_schedule": self.kernels.fp8_residual_report(),
            "fp8_prefill_schedule": self.kernels.fp8_prefill_report(),
            "gdn_fusion_schedule": self.kernels.gdn_fusion_report(),
            "head_schedule": self.kernels.head_report(),
            "verify_schedule": self.kernels.verify.report(),
            "attention_workspace_bytes": self.split_attention.as_ref().map_or(0, SplitAttention::workspace_bytes)
                + self.staged_attention.as_ref().map_or(0, StagedAttention::workspace_bytes),
            "split_attention": self.split_attention.as_ref().map(SplitAttention::report),
            "staged_attention": self.staged_attention.as_ref().map(StagedAttention::report),
            "prompt_attention": self.prompt_attention.as_ref().map(prompt_attention::PromptAttention::report),
            "kv_dtype": self.kv_dtype.name(),
            "kv_fp8": self.kv_fp8.as_ref().map(KvFp8::report),
            "kv_fp8_encode_launches": self.kv_fp8.as_ref().map_or(0, KvFp8::encode_launches),
            "kv_fp8_decode_launches": self.kv_fp8.as_ref().map_or(0, KvFp8::decode_launches),
            "gdn_prefill_schedule": self.kernels.gdn_prefill_schedule.name(),
            "gdn_decode_schedule": self.kernels.gdn_decode_schedule.name(),
            "gdn_chunked": self.kernels.gdn_chunked.as_ref().map(|_| gdn_chunked::report(&self.shapes)),
            "gdn_chunked_ninfer": self.kernels.gdn_chunked_ninfer.as_ref().map(|_| gdn_chunked_ninfer::report()),
            "ab_schedule": self.ab_schedule.name(),
            "ab_decode": self.ab_schedule.report(1, self.shapes.gdn_value_heads, self.shapes.hidden),
            "ab_max_rows": self.ab_schedule.report(self.max_rows, self.shapes.gdn_value_heads, self.shapes.hidden),
            "paired_ab": self.paired_ab.as_ref().map(PairedAb::report),
            "decode_graph": decode_graph_exec::report(self.decode_graph.as_ref()),
            "verify_graph": verify_graph_exec::report(self.verify_graph.as_ref()),
            "rope_table_bytes": self.rope.buffer.len(),
            "rope_positions": self.rope.positions,
            "kernels": functions::KERNEL_NAMES,
            "per_forward_host_transfers": [
                "token IDs: stream-ordered pageable HtoD, 4 bytes per row",
                "selection: 16-byte DtoH after one stream synchronize",
                "logits: optional diagnostic DtoH of vocabulary*2 bytes",
                "verify logits: opt-in scoring DtoH of rows*vocabulary*2 bytes",
            ],
            "verify_logits_enabled": self.verify_logits.is_some(),
        });
        report["pdl"] = crate::kernels::pdl::report(self.module.pdl_verify_applied());
        report["fp8_prefill_sliced"] = self.kernels.fp8_prefill_sliced.as_ref().map_or(
            serde_json::Value::Null,
            super::fp8_prefill_sliced::Kernels::report,
        );
        report["prefill_chunk_head"] = json!({
            "mode": head_schedule::chunk_head()
                .map_or("invalid", head_schedule::ChunkHead::name),
            "env": head_schedule::CHUNK_HEAD_ENV,
        });
        report["canonical_target"] = json!({
            "env":crate::kernels::canonical_target::ENV,
            "enabled":self.kernels.canonical.is_some(),
            "projection_mlp_conv_enqueues":self.kernels.canonical.as_ref().map_or(0,|k|k.selections.get()),
            "shared_down_enqueues":self.kernels.canonical.as_ref().map_or(0,|k|k.down_shared_selections.get()),
            "shared_down_env":crate::kernels::canonical_target::SHARED_DOWN_ENV,
            "shared_swiglu_enqueues":self.kernels.canonical.as_ref().map_or(0,|k|k.swiglu_shared_selections.get()),
            "shared_fp8_enqueues":self.kernels.canonical.as_ref().map_or(0,|k|k.projection_shared_selections.get()),
            "shared_swiglu_env":crate::kernels::canonical_target::SHARED_SWIGLU_ENV,
            "scope":"explicit verify forwards only; ordinary M1 and prompt arithmetic unchanged",
            "status":"unqualified default-off experiment",
        });
        report["kv_fp8_direct"] = json!(self.kv_direct.as_ref().map(Direct::report));
        report["kv_v_fp16"] = super::vf16::Vf16::report(self.vf16.as_ref());
        report["verify_gdn_conv_arithmetic"] =
            match crate::kernels::verify_gdn_conv_arithmetic::report() {
                Ok(value) => value,
                Err(error) => json!({"error": error.to_string()}),
            };
        report["kv_fp8_direct_launches"] =
            json!(self.kv_direct.as_ref().map_or(0, Direct::launches));
        report["prefill_dispatch"] = prefill_dispatch_table::report();
        report["prefill_small_kernels"] = prefill_small::report(self.kernels.small.is_some());
        report["prefill_residual_norm"] =
            prefill_residual_norm::report(self.kernels.prefill_norm.is_some());
        report["prefill_fused_quant"] =
            prefill_fused_quant::report(self.kernels.fused_quant.as_ref());
        report["prefill_ninfer_quant"] =
            super::prefill_ninfer_quant::report(self.kernels.ninfer_quant.as_ref());
        report["prefill_residual_fold"] = super::residual_fold::report();
        report["fp8_prefill_tma_resources"] = json!(self.fp8_tma.as_ref().map(|tma| {
            [Some(&tma.function), tma.pair.as_ref()]
                .into_iter()
                .flatten()
                .map(|f| f.resources().map(|r| [r.registers, r.local_bytes]).ok())
                .collect::<Vec<_>>()
        }));
        report["fp8_prefill_n5120_t64r64"] =
            json!(self.fp8_tma.as_ref().map(|tma| tma.n5120_report()));
        report["fp8_prefill_mainloop"] = json!(
            self.fp8_tma
                .as_ref()
                .and_then(|tma| tma.tail.as_ref())
                .map(fp8_gemm_tail::Tail::report)
        );
        report["nvfp4_down_decode"] = self.kernels.nvfp4_down_decode_report();
        report["nvfp4_a4_tile"] = json!(self.kernels.nvfp4_a4_tile.tile.name());
        report["nvfp4_quantize"] = json!({
            "schedule": nvfp4_quantize_schedule::current().map(|s| s.name()).unwrap_or("invalid"),
            "env": nvfp4_quantize_schedule::ENV,
            "ninfer_kernel": self.kernels.nvfp4_quantize.ninfer.as_ref().map(|_| nvfp4_quantize_schedule::KERNEL),
            "packed": {"env": nvfp4_quantize_schedule::PACKED_ENV,
                "kernel": self.kernels.nvfp4_quantize.packed.as_ref().map(|_| nvfp4_quantize_schedule::PACKED_KERNEL),
                "class": "EXACT (E-1); effective plane skipped for A4/TMA consumers"},
        });
        report["fp8_swiglu_prefill"] = json!({
            "schedule": self.kernels.fp8_swiglu_prefill_schedule.name(),
            "env": fp8_swiglu_prefill::ENV,
            "kernel": self.kernels.fp8_swiglu_prefill.as_ref()
                .and_then(|_| fp8_swiglu_prefill_tma::current_mma().ok())
                .map(fp8_swiglu_prefill::kernel),
            "mma": {
                "env": fp8_swiglu_prefill_tma::MMA_ENV,
                "mode": fp8_swiglu_prefill_tma::current_mma().map(|m| m.name()).unwrap_or("invalid"),
            },
            "tma": {
                "env": fp8_swiglu_prefill_tma::ENV,
                "mode": fp8_swiglu_prefill_tma::current().map(|m| m.name()).unwrap_or("invalid"),
                "kernel": self.fp8_swiglu_tma.as_ref().map(|tma| tma.kernel),
            },
        });
        report["nvfp4_swiglu_prefill"] = json!({
            "schedule": self.kernels.nvfp4_swiglu_prefill_schedule.name(),
            "env": nvfp4_swiglu_prefill::ENV,
            "kernel": self.kernels.nvfp4_swiglu_prefill.as_ref().map(|_| nvfp4_swiglu_prefill::KERNEL),
        });
        report["nvfp4_linear_add_prefill"] = json!({
            "schedule": self.kernels.nvfp4_linear_add_prefill_schedule.name(),
            "env": nvfp4_linear_add_prefill::ENV,
            "kernel": self.kernels.nvfp4_linear_add_prefill.as_ref().map(|_| nvfp4_linear_add_prefill::KERNEL),
        });
        report["decode_norm"] = json!({
            "schedule": self.kernels.decode_norm_schedule.name(),
            "env": decode_norm::ENV,
            "kernel": decode_norm::KERNEL,
        });
        report["norm_kernel"] = norm_kernel::report(self.kernels.norm_kernel_schedule);
        report["gdn_gated_norm_prefill"] = json!({
            "schedule": self.kernels.gated_norm_prefill_schedule.name(),
            "decode_gated_rmsnorm": self.kernels.gated_norm_prefill_schedule.decode_enabled(),
            "decode_env": gated_norm_prefill::DECODE_ENV,
            "env": gated_norm_prefill::ENV,
            "kernel": self.kernels.gated_norm_prefill_schedule.prefill_kernel(),
        });
        report["gdn_conv_prefill"] = json!({
            "schedule": self.kernels.conv_prefill_schedule.name(),
            "env": conv_prefill::ENV,
            "kernel": self.kernels.conv_prefill.as_ref().map(|_| conv_prefill::KERNEL),
        });
        report["gdn_gating"] = json!({
            "schedule": self.kernels.gdn_gating_schedule.name(),
            "ninfer": self.kernels.gdn_gating_ninfer.as_ref().map(|_| gdn_gating_ninfer::report(self.kernels.gdn_gating_schedule)),
        });
        report
    }
}
