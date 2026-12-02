//! Kernel handles resolved once per executor, never per launch.

use super::super::driver::{Function, Module};
use super::{
    decode_functions::DecodeFunctions, fp8_prefill_schedule, fp8_residual_schedule, gdn_chunked,
    gdn_chunked_ninfer, gdn_fusion_schedule, gdn_gating_ninfer, head_schedule,
    nvfp4_quantize_schedule, verify_schedule::Verify,
};
use crate::kernels::{
    decode_codegen,
    decode_load_schedule::Symbols,
    fp8_decode_schedule::{Decisions, Schedule, Selection},
    fp8_profile::Profile,
    fp8_quantize_schedule, gdn_decode_schedule, gdn_prefill_schedule, kv_dtype,
    nvfp4_down_decode_schedule, nvfp4_swiglu_schedule,
};
use anyhow::{Context as _, Result, ensure};
use std::cell::Cell;

/// Every kernel the default exact profile can launch in a whole forward.
pub(super) struct Functions<'m, 'ctx> {
    pub(super) canonical: Option<super::canonical_target::Kernels<'m, 'ctx>>,
    pub(super) gdn_input: Option<super::canonical_target::gdn_input::Kernels<Function<'m, 'ctx>>>,
    pub(super) attn_prep: Option<super::attn_prep_fused::Kernels<'m, 'ctx>>,
    pub(super) small: Option<super::prefill_small::Kernels<'m, 'ctx>>,
    pub(super) prefill_norm: Option<super::prefill_residual_norm::Kernels<'m, 'ctx>>,
    pub(super) fused_quant: Option<super::prefill_fused_quant::Kernels<'m, 'ctx>>,
    pub(super) ninfer_quant: Option<super::prefill_ninfer_quant::Kernels<'m, 'ctx>>,
    decode_symbols: Symbols,
    pub(super) fp8_embedding_gather: Function<'m, 'ctx>,
    pub(super) embedding_norm: Function<'m, 'ctx>,
    embedding_norm_wide: Option<Function<'m, 'ctx>>,
    pub(super) decode_norm_schedule: super::decode_norm::Schedule,
    pub(super) norm_kernel_schedule: super::norm_kernel::Schedule,
    norm_v2: Option<super::norm_kernel::Kernels<Function<'m, 'ctx>>>,
    pub(super) residual_norm: Function<'m, 'ctx>,
    pub(super) residual_add: Function<'m, 'ctx>,
    pub(super) fp8_quantize: Function<'m, 'ctx>,
    pub(super) fp8_quantize_schedule: fp8_quantize_schedule::Schedule,
    pub(super) fused_norm_fp8: Option<Function<'m, 'ctx>>,
    pub(super) fp8_linear_exact: Function<'m, 'ctx>,
    fp8_linear_exact_vector16: Option<Function<'m, 'ctx>>,
    fp8_a16_decode: Option<Function<'m, 'ctx>>,
    pub(super) fp8_a16_decode_pair: Option<Function<'m, 'ctx>>,
    fp8_linear_add: Option<Function<'m, 'ctx>>,
    fp8_residual_schedule: fp8_residual_schedule::Schedule,
    fp8_linear_add_selected: Cell<usize>,
    /// `MESH_SPECIALIZE_FP8_ADD_DECODE=static` entries, in `STATIC_ADD_KERNELS` order.
    fp8_linear_add_static: Option<Vec<Function<'m, 'ctx>>>,
    fp8_add_decode: super::fp8_a16::AddDecode,
    fp8_linear_add_static_selected: Cell<usize>,
    head_mma: Option<Function<'m, 'ctx>>,
    head_rows: Option<Function<'m, 'ctx>>,
    head_schedule: head_schedule::Schedule,
    head_mma_selected: Cell<usize>,
    gdn_norm_gating: Option<Function<'m, 'ctx>>,
    gdn_conv: Option<Function<'m, 'ctx>>,
    gdn_fusion_schedule: gdn_fusion_schedule::Schedule,
    gdn_norm_gating_selected: Cell<usize>,
    gdn_conv_selected: Cell<usize>,
    fp8_decode_schedule: Schedule,
    fp8_decode_decisions: Decisions,
    pub(super) fp8_linear_exact4: Function<'m, 'ctx>,
    pub(super) fp8_verify_exact: Function<'m, 'ctx>,
    pub(super) fp8_prefill_exact: Function<'m, 'ctx>,
    pub(super) nvfp4_quantize: nvfp4_quantize_schedule::Kernels<'m, 'ctx>,
    pub(super) nvfp4_decode_exact: Function<'m, 'ctx>,
    nvfp4_swiglu_a16: Option<Function<'m, 'ctx>>,
    nvfp4_swiglu_schedule: nvfp4_swiglu_schedule::Schedule,
    nvfp4_swiglu_a16_selected: Cell<usize>,
    nvfp4_down_decode: Option<Function<'m, 'ctx>>,
    nvfp4_down_decode_schedule: nvfp4_down_decode_schedule::Schedule,
    nvfp4_down_decode_selected: Cell<usize>,
    pub(super) nvfp4_linear: Function<'m, 'ctx>,
    pub(super) nvfp4_prefill: Option<Function<'m, 'ctx>>,
    pub(super) nvfp4_profile: crate::kernels::nvfp4_profile::Profile,
    pub(super) nvfp4_a4_prefill: Option<Function<'m, 'ctx>>,
    pub(super) nvfp4_prefill_schedule: super::nvfp4_prefill_schedule::Schedule,
    pub(super) nvfp4_swiglu_prefill: Option<Function<'m, 'ctx>>,
    pub(super) nvfp4_swiglu_prefill_schedule: super::nvfp4_swiglu_prefill::Schedule,
    pub(super) nvfp4_linear_add_prefill: Option<Function<'m, 'ctx>>,
    pub(super) nvfp4_a4_tile: super::nvfp4_a4_tile::Kernels<'m, 'ctx>,
    pub(super) fp8_swiglu_prefill: Option<Function<'m, 'ctx>>,
    pub(super) fp8_swiglu_prefill_schedule: super::fp8_swiglu_prefill::Schedule,
    pub(super) nvfp4_linear_add_prefill_schedule: super::nvfp4_linear_add_prefill::Schedule,
    pub(super) conv_prefill: Option<Function<'m, 'ctx>>,
    pub(super) conv_prefill_schedule: super::conv_prefill::Schedule,
    pub(super) gated_norm_four_warps: Option<Function<'m, 'ctx>>,
    pub(super) gated_norm_eight_warps: Option<Function<'m, 'ctx>>,
    pub(super) gated_norm_prefill_schedule: super::gated_norm_prefill::Schedule,
    pub(super) fp8_prefill_native: Option<Function<'m, 'ctx>>,
    fp8_a8_prefill: Option<Function<'m, 'ctx>>,
    fp8_prefill_schedule: fp8_prefill_schedule::Schedule,
    fp8_prefill_compatible: bool,
    fp8_a8_prefill_selected: Cell<usize>,
    /// Opt-in small-token (2..=5 row) NInfer A16 sliced-K projections; handles resolve
    /// only under `MESH_SPECIALIZE_VERIFY_SCHEDULE=ninfer`.
    pub(super) verify: Verify<'m, 'ctx>,
    /// Opt-in 6..24-row FP8 prefill projections on NInfer's A16 sliced-K instances.
    pub(super) fp8_prefill_sliced: Option<super::fp8_prefill_sliced::Kernels<'m, 'ctx>>,
    pub(super) bf16_linear_decode: Function<'m, 'ctx>,
    pub(super) causal_conv4: Function<'m, 'ctx>,
    pub(super) gdn_qk_norm: Function<'m, 'ctx>,
    pub(super) gdn_gates_f32_params: Function<'m, 'ctx>,
    pub(super) gdn_gates: Function<'m, 'ctx>,
    pub(super) gdn_recurrent: Function<'m, 'ctx>,
    pub(super) gdn_recurrent_ninfer: Option<Function<'m, 'ctx>>,
    pub(super) gdn_decode_schedule: gdn_decode_schedule::Schedule,
    pub(super) gdn_prefill_schedule: gdn_prefill_schedule::Schedule,
    pub(super) gdn_chunked: Option<gdn_chunked::Kernels<'m, 'ctx>>,
    pub(super) gdn_chunked_ninfer: Option<gdn_chunked_ninfer::Kernels<'m, 'ctx>>,
    pub(super) gdn_gating_schedule: gdn_gating_ninfer::Schedule,
    pub(super) gdn_gating_ninfer: Option<gdn_gating_ninfer::Kernels<'m, 'ctx>>,
    pub(super) gdn_gated_rms_norm: Function<'m, 'ctx>,
    pub(super) attention_qk_prepare: Function<'m, 'ctx>,
    pub(super) attention_kv_append: Function<'m, 'ctx>,
    pub(super) kv_fp8_encode: Option<Function<'m, 'ctx>>,
    pub(super) kv_fp8_decode: Option<Function<'m, 'ctx>>,
    pub(super) kv_fp8_hadamard: [Option<Function<'m, 'ctx>>; 2],
    pub(super) causal_attention: Function<'m, 'ctx>,
    pub(super) causal_attention_warp: Option<Function<'m, 'ctx>>,
    pub(super) causal_attention_unrolled: Option<Function<'m, 'ctx>>,
    pub(super) attention_gate: Function<'m, 'ctx>,
    pub(super) mlp_silu_product: Function<'m, 'ctx>,
    pub(super) greedy_tiles: Function<'m, 'ctx>,
    pub(super) greedy_finish: Function<'m, 'ctx>,
    pub(super) greedy_rows: Option<[Function<'m, 'ctx>; 2]>,
}

pub(super) const KERNEL_NAMES: [&str; 26] = [
    "fp8_embedding_gather",
    "embedding_norm_bf16",
    "residual_norm_bf16",
    "residual_add_bf16",
    "fp8_quantize_bf16",
    "fp8_linear_exact",
    "fp8_linear_exact4",
    "fp8_verify_exact",
    "fp8_prefill_exact",
    "nvfp4_quantize_bf16",
    "nvfp4_decode_exact",
    "nvfp4_linear",
    "bf16_linear_decode",
    "causal_conv4_bf16",
    "gdn_qk_norm",
    "gdn_gates",
    "gdn_gates_f32_params",
    "gdn_recurrent",
    "gdn_gated_rms_norm",
    "attention_qk_prepare",
    "attention_kv_append",
    "causal_attention_bf16",
    "attention_gate_bf16",
    "mlp_silu_product",
    "greedy_bf16_tiles",
    "greedy_bf16_finish",
];

impl<'m, 'ctx> Functions<'m, 'ctx> {
    fn batched_greedy(module: &'m Module<'ctx>) -> Result<Option<[Function<'m, 'ctx>; 2]>> {
        if !crate::kernels::mtp_ops::decode_bookkeeping()? {
            return Ok(None);
        }
        Ok(Some([
            module.function("greedy_bf16_tiles_rows")?,
            module.function("greedy_bf16_finish_rows")?,
        ]))
    }

    fn unrolled_attention(module: &'m Module<'ctx>) -> Result<Option<Function<'m, 'ctx>>> {
        (crate::kernels::attention_profile::current()?
            == crate::kernels::attention_profile::Profile::UnrolledFp64)
            .then(|| module.function("causal_attention_unrolled_fp64"))
            .transpose()
    }
    /// StreamForward admits only the exact arithmetic profile. All pointer and
    /// finite-code contracts are inherited from the prevalidated stream bindings.
    pub(super) fn fp8_decode(
        &self,
        rows: usize,
        width: usize,
        pointers: [u64; 2],
    ) -> Result<&Function<'m, 'ctx>> {
        let selection = self
            .fp8_decode_schedule
            .select(Profile::Exact, rows, width, pointers);
        self.fp8_decode_decisions.record(selection);
        if selection == Selection::Vector16 {
            self.fp8_linear_exact_vector16
                .as_ref()
                .context("vector16 handle was not resolved")
        } else {
            Ok(&self.fp8_linear_exact)
        }
    }

    /// The A16 kernel when the opt-in schedule admits this projection; only
    /// admitted launches are recorded, so fallbacks are counted once by `fp8_decode`.
    pub(super) fn fp8_a16(
        &self,
        rows: usize,
        width: usize,
        channels: usize,
    ) -> Result<Option<&Function<'m, 'ctx>>> {
        let selection = self.fp8_decode_schedule.select_a16(rows, width, channels);
        if selection != Selection::A16 {
            return Ok(None);
        }
        self.fp8_decode_decisions.record(selection);
        self.fp8_a16_decode
            .as_ref()
            .map(Some)
            .context("a16 handle was not resolved")
    }

    /// The fused FP8 linear-add kernel when the fused residual schedule is selected
    /// and the A16 decode schedule admits this projection. Only admitted launches
    /// are counted; fallbacks run the separate projection and residual add. Under
    /// `MESH_SPECIALIZE_FP8_ADD_DECODE=static` a shape with a compile-time-K entry
    /// (and `channels % 16 == 0`) gets that entry, taking precedence over the dynamic
    /// v1/v2 symbol; every other admitted shape keeps the dynamic kernel.
    pub(super) fn fp8_linear_add(
        &self,
        rows: usize,
        width: usize,
        channels: usize,
    ) -> Result<Option<&Function<'m, 'ctx>>> {
        if !self.fp8_residual_schedule.is_fused()
            || self.fp8_decode_schedule.select_a16(rows, width, channels) != Selection::A16
        {
            return Ok(None);
        }
        self.fp8_linear_add_selected
            .set(self.fp8_linear_add_selected.get().saturating_add(1));
        if let Some(statics) = &self.fp8_linear_add_static
            && let Some(index) = super::fp8_a16::static_add_index(width, channels)
        {
            self.fp8_linear_add_static_selected
                .set(self.fp8_linear_add_static_selected.get().saturating_add(1));
            return statics
                .get(index)
                .map(Some)
                .context("fp8 static linear-add handle was not resolved");
        }
        self.fp8_linear_add
            .as_ref()
            .map(Some)
            .context("fp8 linear-add handle was not resolved")
    }

    /// The sliced-K MMA head kernel when the head schedule admits this
    /// projection: `fp8_a16_head_mma` for one row, `fp8_a16_head_mma_rows`
    /// (which takes a trailing `tokens` argument) for several. Only admitted
    /// launches are counted.
    pub(super) fn head_mma(
        &self,
        shape: [usize; 3],
        pointers: head_schedule::Pointers,
    ) -> Option<&Function<'m, 'ctx>> {
        if !self.head_schedule.admits(shape, pointers) {
            return None;
        }
        let function = if shape[0] == 1 {
            self.head_mma.as_ref()?
        } else {
            self.head_rows.as_ref()?
        };
        self.head_mma_selected
            .set(self.head_mma_selected.get().saturating_add(1));
        Some(function)
    }

    pub(super) fn head_batched(&self) -> bool {
        self.head_schedule.is_batched() && self.head_rows.is_some()
    }

    pub(super) fn head_report(&self) -> serde_json::Value {
        serde_json::json!({
            "requested": self.head_schedule.name(),
            "env": head_schedule::ENV,
            "kernel": head_schedule::MMA_KERNEL,
            "rows_kernel": head_schedule::ROWS_KERNEL,
            "scope": "stream output head, N248320/K5120 FP8 with 16-byte aligned input and weight; mma admits one row, batched admits 1..=8 rows in one launch; otherwise the ordinary FP8 projection",
            "counts_are": "host selection decisions, including capture, excluding graph replays; not GPU launch counts",
            "selected_mma": self.head_mma_selected.get(),
            "handle_resolved": self.head_mma.is_some(),
            "rows_handle_resolved": self.head_rows.is_some(),
        })
    }

    /// `embedding_norm_bf16_wide` when the decode norm schedule admits the shape,
    /// otherwise `embedding_norm_bf16`. Both share one ABI and launch geometry.
    pub(super) fn embedding_norm_for(&self, rows: usize, width: usize) -> &Function<'m, 'ctx> {
        self.embedding_norm_wide
            .as_ref()
            .filter(|_| self.decode_norm_schedule.admits(rows, width))
            .unwrap_or(&self.embedding_norm)
    }

    /// `(kernel, block threads)` for an embedding-norm launch: `embedding_norm_bf16_v2`
    /// when `MESH_SPECIALIZE_NORM_KERNEL=v2` admits the width and BF16 pointers,
    /// otherwise the legacy/wide choice of `embedding_norm_for` at 256 threads.
    pub(super) fn embedding_norm_launch(
        &self,
        rows: usize,
        width: usize,
        pointers: &[u64],
    ) -> (&Function<'m, 'ctx>, u32) {
        match self
            .norm_v2
            .as_ref()
            .filter(|_| self.norm_kernel_schedule.admits(width, pointers))
        {
            Some(v2) => (&v2.embedding, super::norm_kernel::THREADS),
            None => (self.embedding_norm_for(rows, width), 256),
        }
    }

    /// `(kernel, block threads)` for a residual-norm launch; see `embedding_norm_launch`.
    pub(super) fn residual_norm_launch(
        &self,
        width: usize,
        pointers: &[u64],
    ) -> (&Function<'m, 'ctx>, u32) {
        match self
            .norm_v2
            .as_ref()
            .filter(|_| self.norm_kernel_schedule.admits(width, pointers))
        {
            Some(v2) => (&v2.residual, super::norm_kernel::THREADS),
            None => (&self.residual_norm, 256),
        }
    }

    pub(super) fn gdn_fusion_schedule(&self) -> gdn_fusion_schedule::Schedule {
        self.gdn_fusion_schedule
    }

    /// The fused norm + A/B + gating kernel for single-row decode (and verify rows
    /// when admitted) under the `ninfer` schedule. Only admitted launches are counted.
    pub(super) fn gdn_norm_gating(&self, rows: usize) -> Option<&Function<'m, 'ctx>> {
        if rows != 1 && !gdn_fusion_schedule::verify_rows(rows).unwrap_or(false) {
            return None;
        }
        let function = self.gdn_norm_gating.as_ref()?;
        self.gdn_norm_gating_selected
            .set(self.gdn_norm_gating_selected.get().saturating_add(1));
        Some(function)
    }

    /// The fused QKV/Z A16 + convolution kernel for single-row decode under the
    /// `ninfer` schedule when the A16 decode schedule admits both projections.
    pub(super) fn gdn_conv(
        &self,
        rows: usize,
        width: usize,
        channels: [usize; 2],
    ) -> Option<&Function<'m, 'ctx>> {
        let function = self.gdn_conv.as_ref()?;
        if rows != 1
            || channels
                .iter()
                .any(|&n| self.fp8_decode_schedule.select_a16(rows, width, n) != Selection::A16)
        {
            return None;
        }
        self.gdn_conv_selected
            .set(self.gdn_conv_selected.get().saturating_add(1));
        Some(function)
    }

    pub(super) fn gdn_fusion_report(&self) -> serde_json::Value {
        serde_json::json!({
            "requested": self.gdn_fusion_schedule.name(),
            "env": gdn_fusion_schedule::ENV,
            "verify_env": gdn_fusion_schedule::VERIFY_ENV,
            "verify_fused_rows_enabled": gdn_fusion_schedule::verify_rows(2).ok(),
            "kernels": [gdn_fusion_schedule::NORM_GATING_KERNEL, self.decode_symbols.gdn_conv],
            "baseline_conv_kernel": gdn_fusion_schedule::CONV_KERNEL,
            "scope": "stream GDN decode, M=1 only; QKV/Z conv fusion needs a16 admission for both matrices and an even QKV boundary",
            "counts_are": "host selection decisions, including capture, excluding graph replays; not GPU launch counts",
            "selected_norm_gating": self.gdn_norm_gating_selected.get(),
            "selected_conv": self.gdn_conv_selected.get(),
            "norm_gating_handle_resolved": self.gdn_norm_gating.is_some(),
            "conv_handle_resolved": self.gdn_conv.is_some(),
            "canonical_input": match super::canonical_target::gdn_input::report(
                self.gdn_input.as_ref(), self.canonical.is_some()) {
                Ok(value) => value,
                Err(error) => serde_json::json!({"error": error.to_string()}),
            },
        })
    }

    pub(super) fn fp8_residual_report(&self) -> serde_json::Value {
        serde_json::json!({
            "requested": self.fp8_residual_schedule.name(),
            "env": fp8_residual_schedule::ENV,
            "kernel": self.decode_symbols.dynamic_add,
            "baseline_kernel": fp8_residual_schedule::KERNEL,
            "static_kernels": [super::fp8_a16::STATIC_ADD_KERNELS[0].1, self.decode_symbols.add_k17408],
            "scope": "stream FP8 GDN/attention out and FP8 MLP down, M=1 under the a16 decode admission",
            "counts_are": "host selection decisions, including capture, excluding graph replays; not GPU launch counts",
            "selected_fused": self.fp8_linear_add_selected.get(),
            "handle_resolved": self.fp8_linear_add.is_some(),
            "add_decode": self.fp8_add_decode.name(),
            "add_decode_env": super::fp8_a16::ADD_DECODE_ENV,
            "selected_static": self.fp8_linear_add_static_selected.get(),
            "static_handles_resolved": self.fp8_linear_add_static.is_some(),
        })
    }

    /// The fused A16 SwiGLU kernel when the opt-in schedule admits this decode MLP.
    /// Only admitted launches are counted; fallbacks run the separate path.
    pub(super) fn nvfp4_swiglu_a16(
        &self,
        rows: usize,
        width: usize,
        channels: usize,
    ) -> Result<Option<&Function<'m, 'ctx>>> {
        if !self.nvfp4_swiglu_schedule.admits(rows, width, channels) {
            return Ok(None);
        }
        self.nvfp4_swiglu_a16_selected
            .set(self.nvfp4_swiglu_a16_selected.get().saturating_add(1));
        self.nvfp4_swiglu_a16
            .as_ref()
            .map(Some)
            .context("nvfp4 a16 swiglu handle was not resolved")
    }

    /// The fused A16 down-projection linear-add kernel when the schedule admits
    /// this decode MLP. Only admitted launches are counted; fallbacks run quantize, the
    /// exact GEMV and the separate residual add.
    pub(super) fn nvfp4_down_decode(
        &self,
        rows: usize,
        width: usize,
        channels: usize,
    ) -> Result<Option<&Function<'m, 'ctx>>> {
        if !self
            .nvfp4_down_decode_schedule
            .admits(rows, width, channels)
        {
            return Ok(None);
        }
        self.nvfp4_down_decode_selected
            .set(self.nvfp4_down_decode_selected.get().saturating_add(1));
        self.nvfp4_down_decode
            .as_ref()
            .map(Some)
            .context("nvfp4 a16 down linear-add handle was not resolved")
    }

    pub(super) fn nvfp4_down_decode_report(&self) -> serde_json::Value {
        let schedule = self.nvfp4_down_decode_schedule;
        serde_json::json!({
            "requested": schedule.name(),
            "env": nvfp4_down_decode_schedule::ENV,
            "resolved_kernel": schedule.kernel().unwrap_or("nvfp4_quantize+nvfp4_decode_exact+residual_add_bf16"),
            "a16_add_kernel": nvfp4_down_decode_schedule::A16_ADD_KERNEL,
            "scope": "stream NVFP4 MLP down projection, M=1 decode only, K17408; prefill, verify and FP8 MLPs keep their paths",
            "counts_are": "host selection decisions, including capture, excluding graph replays; not GPU launch counts",
            "selected_a16_add": self.nvfp4_down_decode_selected.get(),
            "a16_add_handle_resolved": self.nvfp4_down_decode.is_some(),
        })
    }

    pub(super) fn nvfp4_swiglu_report(&self) -> serde_json::Value {
        serde_json::json!({
            "requested": self.nvfp4_swiglu_schedule.name(),
            "env": nvfp4_swiglu_schedule::ENV,
            "kernel": self.decode_symbols.nvfp4_swiglu,
            "baseline_kernel": super::nvfp4_swiglu_a16::KERNEL,
            "scope": "stream NVFP4 MLP, M=1 only; other rows and FP8 MLPs use the separate path",
            "counts_are": "host selection decisions, including capture, excluding graph replays; not GPU launch counts",
            "selected_a16": self.nvfp4_swiglu_a16_selected.get(),
            "a16_handle_resolved": self.nvfp4_swiglu_a16.is_some(),
        })
    }

    pub(super) fn fp8_decode_report(&self) -> serde_json::Value {
        let mut report = self.fp8_decode_decisions.report(self.fp8_decode_schedule);
        report["vector16_handle_resolved"] = self.fp8_linear_exact_vector16.is_some().into();
        report["a16_handle_resolved"] = self.fp8_a16_decode.is_some().into();
        report["pair_kernel"] = self.decode_symbols.fp8_pair.into();
        report["baseline_pair_kernel"] = super::fp8_a16::PAIR_KERNEL.into();
        report["pair_handle_resolved"] = self.fp8_a16_decode_pair.is_some().into();
        report
    }

    pub(super) fn fp8_a8_prefill(
        &self,
        shape: [usize; 3],
        pointers: [u64; 3],
    ) -> Option<&Function<'m, 'ctx>> {
        if !self.fp8_prefill_compatible || !self.fp8_prefill_schedule.admits(shape, pointers) {
            return None;
        }
        let function = self.fp8_a8_prefill.as_ref()?;
        self.fp8_a8_prefill_selected
            .set(self.fp8_a8_prefill_selected.get().saturating_add(1));
        Some(function)
    }

    pub(super) fn fp8_prefill_report(&self) -> serde_json::Value {
        serde_json::json!({
            "requested": self.fp8_prefill_schedule.name(),
            "env": fp8_prefill_schedule::ENV,
            "kernel": fp8_prefill_schedule::KERNEL,
            "scope": "stream FP8 prefill, rows 9..2048, pinned A8 shape crossovers, aligned codes/weights/output; native-prefill and native-prefill-audit profiles only",
            "quantizer": "existing fp8_quantize_bf16, not Ninfer reciprocal-multiply quantization",
            "counts_are": "host selection decisions, including capture, excluding graph replays; not GPU launch counts",
            "selected_ninfer": self.fp8_a8_prefill_selected.get(),
            "handle_resolved": self.fp8_a8_prefill.is_some(),
            "profile_compatible": self.fp8_prefill_compatible,
        })
    }

    fn resolve(module: &'m Module<'ctx>, name: &str) -> Result<Function<'m, 'ctx>> {
        module
            .function(name)
            .with_context(|| format!("resolve stream forward kernel {name}"))
    }

    fn gdn_recurrent_ninfer(
        module: &'m Module<'ctx>,
        schedule: gdn_decode_schedule::Schedule,
    ) -> Result<Option<Function<'m, 'ctx>>> {
        (schedule == gdn_decode_schedule::Schedule::Ninfer)
            .then(|| Self::resolve(module, gdn_decode_schedule::NINFER_KERNEL))
            .transpose()
    }

    fn resolve_a4_shared(
        module: &'m Module<'ctx>,
        enabled: bool,
        name: &str,
    ) -> Result<Option<Function<'m, 'ctx>>> {
        let shared = super::nvfp4_prefill_schedule::SHARED_BYTES;
        enabled
            .then(|| {
                let f = Self::resolve(module, name)?;
                f.set_max_dynamic_shared(shared)?;
                Ok(f)
            })
            .transpose()
    }

    pub(super) fn new(module: &'m Module<'ctx>) -> Result<Self> {
        let get = |name: &str| Self::resolve(module, name);
        let decode = DecodeFunctions::resolve(get)?;
        let fp8_decode_schedule = decode.fp8_decode_schedule;
        let fp8_quantize_schedule = fp8_quantize_schedule::current()?;
        let (head_schedule, head_mma, head_rows) = head_schedule::resolve(get)?;
        let fused_norm_fp8 = super::fused_norm_fp8::resolve(get)?;
        let verify = Verify::new(module)?;
        ensure!(
            !(verify.schedule().is_ninfer() && fp8_quantize_schedule.reuses_inputs()),
            "MESH_SPECIALIZE_FP8_QUANTIZE_SCHEDULE=reuse-input does not support MESH_SPECIALIZE_VERIFY_SCHEDULE=ninfer"
        );
        ensure!(
            !(fp8_decode_schedule == Schedule::A16 && fp8_quantize_schedule.reuses_inputs()),
            "MESH_SPECIALIZE_FP8_QUANTIZE_SCHEDULE=reuse-input does not support MESH_SPECIALIZE_FP8_DECODE_SCHEDULE=a16"
        );
        let causal_attention_warp = crate::kernels::attention_profile::current()?
            .uses_warp(1)
            .then(|| get(crate::kernels::attention_warp_plan::KERNEL))
            .transpose()?;
        let causal_attention_unrolled = Self::unrolled_attention(module)?;
        let kv_fp8 = kv_dtype::current()? == kv_dtype::KvDtype::Fp8;
        let kv_fp8_encode = kv_fp8.then(|| get(kv_dtype::ENCODE_KERNEL)).transpose()?;
        let kv_fp8_decode = kv_fp8
            .then(|| get(kv_dtype::decode_kernel()?))
            .transpose()?;
        let nvfp4_profile = crate::kernels::nvfp4_profile::current()?;
        let nvfp4_prefill = match nvfp4_profile.schedule(16, 8, 64).kernel {
            "nvfp4_linear" => None,
            kernel => Some(get(kernel)?),
        };
        let a4_shared = |enabled, name| Self::resolve_a4_shared(module, enabled, name);
        let nvfp4_prefill_schedule = super::nvfp4_prefill_schedule::current()?;
        let nvfp4_a4_prefill = a4_shared(
            matches!(
                nvfp4_prefill_schedule,
                super::nvfp4_prefill_schedule::Schedule::Ninfer
            ),
            super::nvfp4_prefill_schedule::KERNEL,
        )?;
        let nvfp4_swiglu_prefill_schedule = super::nvfp4_swiglu_prefill::current()?;
        let nvfp4_swiglu_prefill = a4_shared(
            nvfp4_swiglu_prefill_schedule == super::nvfp4_swiglu_prefill::Schedule::Ninfer,
            super::nvfp4_swiglu_prefill::KERNEL,
        )?;
        let nvfp4_linear_add_prefill_schedule = super::nvfp4_linear_add_prefill::current()?;
        let nvfp4_linear_add_prefill = a4_shared(
            nvfp4_linear_add_prefill_schedule == super::nvfp4_linear_add_prefill::Schedule::Ninfer,
            super::nvfp4_linear_add_prefill::KERNEL,
        )?;
        let a4_enabled = [
            &nvfp4_a4_prefill,
            &nvfp4_linear_add_prefill,
            &nvfp4_swiglu_prefill,
        ]
        .map(Option::is_some);
        let nvfp4_a4_tile = super::nvfp4_a4_tile::resolve(get, a4_enabled)?;
        let (fp8_swiglu_prefill_schedule, fp8_swiglu_prefill) =
            super::fp8_swiglu_prefill::resolve(get)?;
        let (conv_prefill_schedule, conv_prefill) = super::conv_prefill::resolve(get)?;
        let (gated_norm_prefill_schedule, [gated_norm_four_warps, gated_norm_eight_warps]) =
            super::gated_norm_prefill::resolve(get)?;
        let (decode_norm_schedule, embedding_norm_wide) = super::decode_norm::resolve(get)?;
        let (norm_kernel_schedule, norm_v2) = super::norm_kernel::resolve(get)?;
        let fp8_prefill_profile = crate::kernels::fp8_profile::current()?;
        let fp8_prefill_schedule = fp8_prefill_schedule::current()?;
        let fp8_a8_prefill = fp8_prefill_schedule
            .is_ninfer()
            .then(|| get(fp8_prefill_schedule::KERNEL))
            .transpose()?;
        let fp8_prefill_compatible = matches!(
            fp8_prefill_profile,
            Profile::NativePrefill | Profile::NativePrefillAudit
        );
        let fp8_prefill_native = fp8_prefill_profile.native_kernel().map(get).transpose()?;
        let gdn_decode_schedule = gdn_decode_schedule::current()?;
        let gdn_recurrent_ninfer = Self::gdn_recurrent_ninfer(module, gdn_decode_schedule)?;
        let nvfp4_down_decode_schedule = nvfp4_down_decode_schedule::current()?;
        let nvfp4_down_decode = nvfp4_down_decode_schedule.kernel().map(get).transpose()?;
        let gdn_prefill_schedule = gdn_prefill_schedule::current()?;
        let gdn_chunked = gdn_prefill_schedule
            .is_chunked()
            .then(|| gdn_chunked::Kernels::resolve(module))
            .transpose()?;
        let gdn_gating_schedule = gdn_gating_ninfer::current()?;
        let gdn_gating_ninfer = gdn_gating_schedule
            .resolves()
            .then(|| gdn_gating_ninfer::Kernels::resolve(module))
            .transpose()?;
        crate::kernels::gdn_prefill_fused::enabled()?;
        let gdn_chunked_ninfer = gdn_prefill_schedule
            .is_ninfer()
            .then(|| gdn_chunked_ninfer::Kernels::resolve(module))
            .transpose()?;
        Ok(Self {
            canonical: super::canonical_target::Kernels::resolve(module)?,
            gdn_input: super::canonical_target::gdn_input::resolve(module)?,
            decode_symbols: decode.symbols,
            causal_attention_unrolled,
            causal_attention_warp,
            fp8_linear_exact_vector16: decode.vector16,
            fp8_a16_decode: decode.a16,
            fp8_a16_decode_pair: decode.handles.fp8_pair,
            fp8_linear_add: decode.handles.linear_add,
            fp8_residual_schedule: decode.fp8_residual_schedule,
            fp8_linear_add_selected: Cell::new(0),
            fp8_linear_add_static: decode.handles.static_add,
            fp8_add_decode: decode.fp8_add_decode,
            fp8_linear_add_static_selected: Cell::new(0),
            head_mma,
            head_rows,
            head_schedule,
            head_mma_selected: Cell::new(0),
            gdn_norm_gating: decode.gdn_norm_gating,
            gdn_conv: decode.handles.gdn_conv,
            gdn_fusion_schedule: decode.gdn_fusion_schedule,
            gdn_norm_gating_selected: Cell::new(0),
            gdn_conv_selected: Cell::new(0),
            fp8_decode_schedule,
            fp8_quantize_schedule,
            small: super::prefill_small::Kernels::resolve(module)?,
            attn_prep: super::attn_prep_fused::Kernels::resolve(module)?,
            prefill_norm: super::prefill_residual_norm::Kernels::resolve(module)?,
            fused_quant: super::prefill_fused_quant::Kernels::resolve(get)?,
            ninfer_quant: super::prefill_ninfer_quant::Kernels::resolve(get)?,
            fused_norm_fp8,
            fp8_decode_decisions: Decisions::default(),
            fp8_embedding_gather: get("fp8_embedding_gather")?,
            embedding_norm: get("embedding_norm_bf16")?,
            embedding_norm_wide,
            decode_norm_schedule,
            norm_kernel_schedule,
            norm_v2,
            residual_norm: get("residual_norm_bf16")?,
            residual_add: get("residual_add_bf16")?,
            fp8_quantize: get("fp8_quantize_bf16")?,
            fp8_linear_exact: get("fp8_linear_exact")?,
            fp8_linear_exact4: get("fp8_linear_exact4")?,
            fp8_verify_exact: get("fp8_verify_exact")?,
            fp8_prefill_exact: get("fp8_prefill_exact")?,
            nvfp4_quantize: nvfp4_quantize_schedule::Kernels::resolve(module)?,
            nvfp4_decode_exact: get(crate::kernels::nvfp4_decode_schedule::current()?.kernel())?,
            nvfp4_swiglu_a16: decode.handles.nvfp4_swiglu,
            nvfp4_swiglu_schedule: decode.nvfp4_swiglu_schedule,
            nvfp4_swiglu_a16_selected: Cell::new(0),
            nvfp4_down_decode,
            nvfp4_down_decode_schedule,
            nvfp4_down_decode_selected: Cell::new(0),
            nvfp4_linear: get("nvfp4_linear")?,
            nvfp4_prefill,
            nvfp4_profile,
            nvfp4_a4_prefill,
            nvfp4_prefill_schedule,
            nvfp4_swiglu_prefill,
            nvfp4_swiglu_prefill_schedule,
            nvfp4_linear_add_prefill,
            nvfp4_a4_tile,
            nvfp4_linear_add_prefill_schedule,
            fp8_swiglu_prefill,
            fp8_swiglu_prefill_schedule,
            conv_prefill,
            conv_prefill_schedule,
            gated_norm_four_warps,
            gated_norm_eight_warps,
            gated_norm_prefill_schedule,
            fp8_prefill_native,
            fp8_a8_prefill,
            fp8_prefill_schedule,
            fp8_prefill_compatible,
            fp8_a8_prefill_selected: Cell::new(0),
            verify,
            fp8_prefill_sliced: super::fp8_prefill_sliced::Kernels::resolve(module)?,
            bf16_linear_decode: get("bf16_linear_decode")?,
            causal_conv4: get(decode_codegen::selected_symbol("causal_conv4_bf16")?)?,
            gdn_qk_norm: get("gdn_qk_norm")?,
            gdn_gates_f32_params: get("gdn_gates_f32_params")?,
            gdn_gates: get("gdn_gates")?,
            gdn_recurrent: get("gdn_recurrent")?,
            gdn_recurrent_ninfer,
            gdn_decode_schedule,
            gdn_prefill_schedule,
            gdn_chunked,
            gdn_chunked_ninfer,
            gdn_gating_schedule,
            gdn_gating_ninfer,
            gdn_gated_rms_norm: get("gdn_gated_rms_norm")?,
            attention_qk_prepare: get("attention_qk_prepare")?,
            attention_kv_append: get("attention_kv_append")?,
            kv_fp8_encode,
            kv_fp8_decode,
            kv_fp8_hadamard: super::kv_fp8::resolve_hadamard(module)?,
            causal_attention: get("causal_attention_bf16")?,
            attention_gate: get("attention_gate_bf16")?,
            mlp_silu_product: get("mlp_silu_product")?,
            greedy_tiles: get("greedy_bf16_tiles")?,
            greedy_finish: get("greedy_bf16_finish")?,
            greedy_rows: Self::batched_greedy(module)?,
        })
    }
}
