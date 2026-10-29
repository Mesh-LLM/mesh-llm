//! Whole-model forward on one explicit stream over one preplanned arena.
//!
//! `StreamForward` launches the same kernels, with the same arguments, grids and
//! arithmetic, as the legacy default exact profile (`resident_model.rs`), but:
//! the context is entered once per forward; every kernel handle is resolved at
//! construction; every intermediate lives in one arena planned on the host with
//! liveness-based reuse; the forward enqueues no allocation, free or
//! synchronization; and selection runs on device, ending in one stream
//! synchronize and one 16-byte readback. Persistent state (K/V, convolution
//! history, GDN recurrence) and cursor transaction semantics are unchanged.
//! With the explicit SplitDecode profile, M<=8 uses split/reduce instead, with
//! one separately owned persistent workspace; larger chunks keep exact attention.
//!
//! Per-forward host transfers: one stream-ordered pageable upload of the token
//! IDs (4 bytes per row), one stream synchronize, and one 16-byte selection
//! readback. Full BF16 logits are downloaded only when requested.

mod ab_schedule;
mod attention_projections;
mod attn_prep_fused;
pub(super) mod bench;
mod canonical_target;
pub(in crate::kernels) mod check;
pub(in crate::kernels) mod chunked_bench;
mod conv_prefill;
mod decode_functions;
mod decode_graph;
mod decode_graph_exec;
mod decode_norm;
mod executor;
mod fp8_a16;
mod fp8_gemm_tail;
mod fp8_prefill_pair;
mod fp8_prefill_schedule;
mod fp8_prefill_tma;
mod fp8_prefill_triple;
mod fp8_residual_schedule;
mod fp8_swiglu_prefill;
mod fp8_swiglu_prefill_tma;
mod functions;
mod fused_norm_fp8;
mod gated_norm_prefill;
mod gdn_chunked;
mod gdn_chunked_ninfer;
mod gdn_fusion;
mod gdn_fusion_schedule;
mod gdn_gating_ninfer;
mod gdn_record;
mod gdn_snapshot;
mod graph_check;
pub(super) mod graph_decode;
mod graph_drain;
mod graph_position;
mod head_schedule;
mod kv_fp8;
mod layers;
mod max_rows;
mod norm_kernel;
mod nvfp4_a4_tile;
mod nvfp4_linear_add_decode;
mod nvfp4_linear_add_prefill;
mod nvfp4_prefill_schedule;
mod nvfp4_quantize_schedule;
mod nvfp4_swiglu_a16;
mod nvfp4_swiglu_prefill;
mod nvfp4_swiglu_tma;
mod ops;
mod plan;
pub(in crate::kernels) mod prefill_boundary_check;
mod prefill_dispatch_table;
mod prefill_residual_norm;
mod prefill_small;
pub(in crate::kernels::cuda) mod prefix_checkpoint;
mod program;
pub(in crate::kernels::cuda) mod prompt_attention;
mod prompt_attention_schedule;
mod prompt_attention_tiled_schedule;
pub(in crate::kernels) mod speculation;
mod split_attention;
mod staged_attention;
pub(in crate::kernels::cuda) mod stochastic;
mod verify;
pub(in crate::kernels) mod verify_check;
mod verify_graph;
mod verify_graph_exec;
mod verify_logits;
mod verify_schedule;
mod weights;
pub(in crate::kernels) mod zero_check;

use super::{
    driver::{
        Buffer, Context, Module,
        graph::{ActiveStream, Stream},
    },
    resident_model::Session,
    resident_state::ResidentState,
    resident_weights::ResidentWeights,
};
use crate::kernels::attention_staged_plan::CoefficientSchedule;
use crate::{
    engine::rope::TextRope,
    kernels::{
        DecoderConfig, ab_schedule as ab_profile, attention_profile, fp8_profile, kv_dtype,
        nvfp4_profile,
    },
};
use ab_schedule::PairedAb;
use anyhow::{Context as _, Result, anyhow, ensure};
use decode_graph_exec::DecodeGraph;
use functions::Functions;
use kv_fp8::{KvFp8, direct::Direct};
use layers::Step;
use ops::Enqueue;
use plan::ArenaPlan;
use program::{SELECTION_BYTES, Shapes, Slots, forward_program_with};
use serde_json::{Value, json};
use split_attention::SplitAttention;
use staged_attention::StagedAttention;
use std::cell::{Cell, RefCell};
use verify::VerifyExport;
use verify_graph_exec::VerifyGraph;
use weights::{Block, ModelWeights};

const ROPE_CHUNK_ROWS: usize = 2048;

pub(super) struct StreamForward<'m, 'w, 'ctx> {
    // First fields: dropped before the stream, arena, RoPE, workspaces, GDN record
    // and verify export they captured.
    decode_graph: Option<RefCell<DecodeGraph<'m, 'ctx>>>,
    verify_graph: Option<RefCell<VerifyGraph<'m, 'ctx>>>,
    context: &'ctx Context,
    module: &'m Module<'ctx>,
    _weights: &'w ResidentWeights<'ctx>,
    kernels: Functions<'m, 'ctx>,
    attention_profile: attention_profile::Profile,
    split_attention: Option<SplitAttention<'m, 'ctx>>,
    staged_attention: Option<StagedAttention<'m, 'ctx>>,
    prompt_attention: Option<prompt_attention::PromptAttention<'m, 'ctx>>,
    kv_dtype: kv_dtype::KvDtype,
    v_format: crate::kernels::kv_v_format::SessionVFormat,
    kv_fp8: Option<KvFp8<'ctx>>,
    kv_direct: Option<Direct<'m, 'ctx>>,
    ab_schedule: ab_profile::Schedule,
    paired_ab: Option<PairedAb<'m, 'ctx>>,
    stream: Stream<'ctx>,
    arena: Buffer<'ctx>,
    rope: Rope<'ctx>,
    slots: Slots,
    bound: ModelWeights,
    shapes: Shapes,
    max_rows: usize,
    stream_max_rows: usize,
    arena_bytes: usize,
    peak_live_bytes: usize,
    /// Rows of the last successful eager-or-graph forward; 0 after a failure.
    completed_rows: Cell<usize>,
    record: Option<gdn_record::GdnRecord<'m, 'ctx>>,
    /// The recorded verify forward `fold_gdn` may fold; cleared by any other forward.
    recorded: Cell<Option<gdn_record::Recorded>>,
    recording: Cell<bool>,
    /// Per-prefix final-residual copies written by recorded verify forwards.
    verify_export: Option<VerifyExport<'ctx>>,
    /// Rows the last forward exported to `verify_export`; 0 after any other forward.
    verify_exported: Cell<usize>,
    /// `[VERIFY_ROWS, vocabulary]` BF16 per-row logits; allocated only by
    /// `enable_verify_logits` (teacher-forced verify scoring).
    verify_logits: Option<Buffer<'ctx>>,
    swiglu_tma: Option<nvfp4_swiglu_tma::Tma<'m, 'ctx>>,
    fp8_tma: Option<fp8_prefill_tma::Fp8Tma<'m, 'ctx>>,
    fp8_swiglu_tma: Option<fp8_swiglu_prefill_tma::SwigluTma<'m, 'ctx>>,
}

/// Which head a forward enqueues after the last layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Head {
    /// Prefill and decode: the last row into record 0.
    Last,
    /// Explicit prompt chunk, including a one-row tail at nonzero past.
    Prefill,
    /// Verify: every row `r` into record `r`.
    EveryRow,
    /// `EveryRow` that also copies each row's logits out (eager only, opt-in).
    EveryRowLogits,
    /// Non-final prefill chunk: no head, because its selection is discarded.
    Discarded,
}

/// Selected token, committed cursor, and optional diagnostic logits.
pub(super) struct StreamOutput {
    pub(super) token: u32,
    pub(super) past: usize,
    pub(super) logits: Option<Vec<u16>>,
}

/// BF16 cos/sin tables for every position up to the configured capacity.
struct Rope<'ctx> {
    buffer: Buffer<'ctx>,
    positions: usize,
    half: usize,
}

impl<'m, 'w, 'ctx> StreamForward<'m, 'w, 'ctx> {
    /// Bind weights, plan and allocate the arena for up to `max_rows` rows, upload
    /// the row-ID and RoPE tables, resolve kernels, and create the stream.
    pub(super) fn new(
        weights: &'w ResidentWeights<'ctx>,
        module: &'m Module<'ctx>,
        config: &DecoderConfig,
        max_rows: usize,
    ) -> Result<Self> {
        let kv_dtype = kv_dtype::current()?;
        let v_format = crate::kernels::kv_v_format::SessionVFormat::continuation(
            crate::kernels::kv_v_format::SessionScope::StreamForward,
            kv_dtype,
        )?;
        let attention_profile = ensure_supported_profiles()?;
        let ab_schedule = ab_profile::current()?;
        let context = weights.context();
        ensure!(
            module.belongs_to(context),
            "stream forward module belongs to another context"
        );
        // Row-limit decisions for every launch above 512 rows (all other kernels
        // are admitted at 2048 by their device contracts; see ops.rs/layers.rs):
        // split/staged/warp attention and paired A/B run only at rows <= 8 and
        // rows == 1, so larger forwards never reach them; the wide NVFP4 prefill
        // is widened through `nvfp4_profile::schedule_wide`; FP8 native prefill,
        // prompt attention, exact attention, conv, GDN recurrence and quantizers
        // all admit 2048; chunked GDN already loops over 16-row blocks.
        let stream_max_rows = max_rows::current()?;
        ensure!(
            (1..=stream_max_rows).contains(&max_rows),
            "stream forward max rows must be in 1..={stream_max_rows} ({} raises the ceiling up to {})",
            max_rows::ENV,
            max_rows::LIMIT
        );
        let shapes = Shapes::from_config(config)?;
        // Default construction neither resolves split handles nor allocates scratch.
        let split_attention = (attention_profile == attention_profile::Profile::SplitDecode)
            .then(|| SplitAttention::new(context, module, &shapes, max_rows, config.capacity))
            .transpose()?;
        ensure!(
            split_attention.is_some()
                || crate::kernels::verify_attention_qcache::from_env()?
                    == crate::kernels::verify_attention_qcache::Mode::Off,
            "{}=on requires split-decode attention",
            crate::kernels::verify_attention_qcache::ENV
        );
        ensure!(
            split_attention.is_some()
                || crate::kernels::verify_attention_mma::from_env()?
                    == crate::kernels::verify_attention_mma::Mode::Off,
            "{}=on requires split-decode attention",
            crate::kernels::verify_attention_mma::ENV
        );
        let staged_attention = attention_profile
            .uses_staged(1)
            .then(|| {
                CoefficientSchedule::current().and_then(|staged_schedule| {
                    StagedAttention::new(context, module, &shapes, config.capacity, staged_schedule)
                })
            })
            .transpose()?;
        let prompt_attention = prompt_attention::PromptAttention::new(module, &shapes, &v_format)?;
        let kv_fp8 = (kv_dtype == kv_dtype::KvDtype::Fp8)
            .then(|| KvFp8::new(context, &shapes, config.capacity))
            .transpose()?;
        let split_profile = attention_profile == attention_profile::Profile::SplitDecode;
        let kv_direct = kv_dtype::direct_active(kv_dtype, split_profile)?
            .then(|| Direct::new(context, module, &shapes, (max_rows, config.capacity)))
            .transpose()?;
        ensure!(
            kv_direct.is_some()
                || crate::kernels::kv_fp8_verify_mma::from_env()?
                    == crate::kernels::kv_fp8_verify_mma::Mode::Off,
            "{}=on requires direct FP8 split-decode attention",
            crate::kernels::kv_fp8_verify_mma::ENV
        );
        let bound = ModelWeights::bind(weights, config)?;
        let mut specs = forward_program_with(
            &shapes,
            max_rows,
            crate::kernels::fp8_quantize_schedule::current()?.reuses_inputs(),
            crate::kernels::gdn_prefill_schedule::current()?,
            gdn_gating_ninfer::current()?,
        )?;
        nvfp4_swiglu_a16::prepare_selected(&mut specs)?;
        nvfp4_swiglu_prefill::prepare_selected(&mut specs)?;
        fp8_swiglu_prefill::prepare_selected(&mut specs)?;
        fp8_a16::prepare_selected(&mut specs)?;
        fused_norm_fp8::prepare_selected(&mut specs)?;
        fp8_prefill_triple::prepare_selected(&mut specs, max_rows)?;
        verify_schedule::prepare_selected(&mut specs)?;
        gdn_fusion::prepare_selected(gdn_fusion_schedule::current()?, &mut specs)?;
        canonical_target::prepare(&mut specs)?;
        let paired_ab = PairedAb::new(ab_schedule, module, &shapes, &mut specs)?;
        let plan = ArenaPlan::place(&specs)?;
        if let Some(paired) = &paired_ab {
            paired.validate_plan(&plan, max_rows)?;
        }
        let arena = Buffer::new_tagged(context, plan.total_bytes, super::driver::Category::Arena)?;
        let slots = Slots::resolve(&plan, arena.pointer())?;
        arena.upload_at(slots.row_ids_offset, &row_id_bytes(max_rows)?)?;
        let rope = Rope::new(context, config)?;
        let kernels = Functions::new(module)?;
        let swiglu_tma =
            nvfp4_swiglu_tma::Tma::new(context, module, &bound, &slots.mlp_nvfp4, max_rows)?;
        let fp8_tma = fp8_prefill_tma::Fp8Tma::new(context, module)?;
        let fp8_swiglu_tma = fp8_swiglu_prefill_tma::SwigluTma::new(
            context,
            module,
            kernels.fp8_swiglu_prefill_schedule,
        )?;
        let stream = Stream::new(context)?;
        let decode_graph = match decode_graph::current()? {
            decode_graph::Mode::Off => None,
            decode_graph::Mode::Auto
                if decode_graph::admit(attention_profile, kv_dtype).is_err() =>
            {
                None
            }
            decode_graph::Mode::Auto => Some(RefCell::new(DecodeGraph::new(context, module)?)),
            decode_graph::Mode::On => {
                decode_graph::admit(attention_profile, kv_dtype)?;
                Some(RefCell::new(DecodeGraph::new(context, module)?))
            }
        };
        let verify_admitted = verify_graph::admit(attention_profile, kv_dtype);
        let verify_graph = match verify_graph::current()? {
            decode_graph::Mode::Off => None,
            decode_graph::Mode::Auto if verify_admitted.is_err() => None,
            decode_graph::Mode::Auto | decode_graph::Mode::On => {
                verify_admitted?;
                Some(RefCell::new(VerifyGraph::new(context, module)?))
            }
        };
        // Construction uploads use the legacy stream; finish them before any
        // work on the nonblocking stream can read the tables.
        context.synchronize()?;
        Ok(Self {
            decode_graph,
            verify_graph,
            context,
            module,
            _weights: weights,
            kernels,
            attention_profile,
            split_attention,
            staged_attention,
            prompt_attention,
            kv_dtype,
            v_format,
            kv_fp8,
            kv_direct,
            ab_schedule,
            paired_ab,
            stream,
            arena,
            rope,
            slots,
            bound,
            shapes,
            max_rows,
            stream_max_rows,
            arena_bytes: plan.total_bytes,
            peak_live_bytes: plan.peak_live_bytes,
            completed_rows: Cell::new(0),
            record: None,
            recorded: Cell::new(None),
            recording: Cell::new(false),
            verify_export: None,
            verify_exported: Cell::new(0),
            verify_logits: None,
            swiglu_tma,
            fp8_tma,
            fp8_swiglu_tma,
        })
    }

    pub(super) fn report(&self) -> Value {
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
        report["fp8_prefill_tma_resources"] = json!(self.fp8_tma.as_ref().map(|tma| {
            [Some(&tma.function), tma.pair.as_ref()]
                .into_iter()
                .flatten()
                .map(|f| f.resources().map(|r| [r.registers, r.local_bytes]).ok())
                .collect::<Vec<_>>()
        }));
        report["nvfp4_down_decode"] = self.kernels.nvfp4_down_decode_report();
        report["nvfp4_a4_tile"] = json!(self.kernels.nvfp4_a4_tile.tile.name());
        report["nvfp4_quantize"] = json!({
            "schedule": nvfp4_quantize_schedule::current().map(|s| s.name()).unwrap_or("invalid"),
            "env": nvfp4_quantize_schedule::ENV,
            "ninfer_kernel": self.kernels.nvfp4_quantize.ninfer.as_ref().map(|_| nvfp4_quantize_schedule::KERNEL),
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
            "kernel": self.kernels.gated_norm_prefill.as_ref().map(|_| gated_norm_prefill::KERNEL),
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

    /// Run one forward of `tokens` against `session`.
    ///
    /// Callers must ensure no legacy-stream work that writes `session` state is
    /// still pending (the legacy path and `Session::new` finish with a context
    /// synchronize before this is called). A failure leaves the cursor poisoned.
    pub(super) fn forward(
        &self,
        tokens: &[u32],
        session: &mut Session<'_>,
        return_logits: bool,
    ) -> Result<StreamOutput> {
        let ((token, logits), past) = self.execute(tokens, session, Head::Last, |forward| {
            let token = forward.read_selection()?;
            let logits = return_logits
                .then(|| forward.download_logits())
                .transpose()?;
            Ok((token, logits))
        })?;
        Ok(StreamOutput {
            token,
            past,
            logits,
        })
    }

    /// Validate, enqueue and synchronize one forward, run `read` on the completed
    /// arena, then commit. Only `Head::Last` M=1 forwards may use the decode graph.
    fn execute<T>(
        &self,
        tokens: &[u32],
        session: &mut Session<'_>,
        head: Head,
        read: impl FnOnce(&Self) -> Result<T>,
    ) -> Result<(T, usize)> {
        self.execute_checked(tokens, session, head, None, read)
    }

    fn execute_checked<T>(
        &self,
        tokens: &[u32],
        session: &mut Session<'_>,
        head: Head,
        check: Option<(&mut prefill_boundary_check::CheckContext<'_>, usize)>,
        read: impl FnOnce(&Self) -> Result<T>,
    ) -> Result<(T, usize)> {
        let rows = tokens.len();
        ensure!(
            (1..=self.max_rows).contains(&rows),
            "stream forward rows must be in 1..={}",
            self.max_rows
        );
        ensure!(
            tokens
                .iter()
                .all(|&id| (id as usize) < self.shapes.vocabulary),
            "decoder token is outside vocabulary"
        );
        ensure!(
            session.state.belongs_to(self.context),
            "stream forward session belongs to another context"
        );
        self.v_format
            .ensure_same_storage(session.state.v_format())?;
        ensure!(
            session
                .cursor
                .past()
                .checked_add(rows)
                .is_some_and(|end| end <= self.rope.positions),
            "stream forward positions exceed the precomputed RoPE capacity"
        );
        let token_bytes: Vec<u8> = tokens.iter().flat_map(|id| id.to_le_bytes()).collect();
        session
            .state
            .ensure_frontier(session.cursor.past(), rows, session.cursor.capacity())?;
        self.completed_rows.set(0);
        self.verify_exported.set(0);
        if !self.recording.get() {
            self.recorded.set(None);
        }
        let transaction = session.cursor.begin(rows)?;
        if let Some((check, index)) = check {
            check.before_forward(index)?;
        }
        let step = Step {
            rows,
            past: transaction.past(),
            capacity: transaction.capacity(),
            cos: self.rope.cos(transaction.past())?,
            sin: self.rope.sin(transaction.past())?,
        };
        if let Some(split) = self.split_attention.as_ref().filter(|_| step.rows <= 8) {
            split.plan(&step)?;
        }
        if let Some(staged) = self.staged_attention.as_ref().filter(|_| step.rows == 1) {
            staged.plan(&step)?;
        }
        if let Some(prompt) = self
            .prompt_attention
            .as_ref()
            .filter(|p| p.admits(step.rows))
        {
            prompt.plan(&step)?;
        }
        if let Some(kv) = &self.kv_fp8 {
            kv.validate_once(&session.state, self.attention_weights(), &step)?;
            if let Some(direct) = self.kv_direct.as_ref().filter(|d| d.admits(step.rows)) {
                direct.plan(&step)?;
                direct.validate_input(self.slots.attention.q_prepared[0], &step)?;
            }
        }
        let verify_admitted = self
            .kv_direct
            .as_ref()
            .is_none_or(|direct| direct.graph_admits(&step));
        let qcache_admitted = self
            .split_attention
            .as_ref()
            .is_none_or(|split| split.graph_admits(step.rows, step.past));
        ensure!(
            head != Head::EveryRow
                || self.verify_graph.is_none()
                || verify_admitted
                || verify_graph::current()? != decode_graph::Mode::On,
            "FP8 attention v2 requires nonzero past for forced verify graph replay"
        );
        if let Some(graph) = self
            .decode_graph
            .as_ref()
            .filter(|_| rows == 1 && head == Head::Last)
        {
            self.forward_graph(graph, tokens[0], &session.state, &step)?;
        } else if let Some(graph) = self
            .verify_graph
            .as_ref()
            .filter(|_| head == Head::EveryRow && verify_admitted && qcache_admitted)
        {
            self.forward_verify_graph(graph, tokens, &session.state, &step)?;
        } else {
            let active = self.stream.enter()?;
            let enqueued = self.enqueue(&active, &token_bytes, &session.state, &step, head);
            let synchronized = active.synchronize();
            drop(active);
            complete(enqueued, synchronized)?;
        }
        if let Some(kv) = &self.kv_fp8 {
            kv.check_encode_status(&session.state, self.attention_weights(), &step)?;
        }
        let value = read(self)?;
        self.completed_rows.set(rows);
        if self.exports_verify(head) {
            self.verify_exported.set(rows);
        }
        Ok((value, transaction.commit()))
    }

    fn enqueue(
        &self,
        active: &ActiveStream<'_, 'ctx>,
        tokens: &[u8],
        state: &ResidentState<'_>,
        step: &Step,
        head: Head,
    ) -> Result<()> {
        ensure!(
            tokens.len() <= self.max_rows * 4,
            "token upload exceeds planned slot"
        );
        // SAFETY: The token slot lies in the owned arena with max_rows*4 bytes; the
        // previous forward synchronized this stream and no other stream uses the arena.
        unsafe { active.copy_from_host(self.slots.tokens, tokens)? };
        self.enqueue_body(
            active,
            state,
            step,
            None,
            matches!(head, Head::Prefill | Head::Discarded),
            matches!(head, Head::EveryRow | Head::EveryRowLogits),
        )?;
        prefill_boundary_check::live::body_completed();
        self.enqueue_head(active, step.rows, head)?;
        self.enqueue_verify_export(active, head, step.rows)
    }

    fn enqueue_layers(
        &self,
        active: &ActiveStream<'_, 'ctx>,
        state: &ResidentState<'_>,
        step: &Step,
        position: Option<&graph_position::Position<'m, 'ctx>>,
    ) -> Result<()> {
        self.enqueue_body(active, state, step, position, false, false)?;
        self.enqueue_head(active, step.rows, Head::Last)
    }

    /// Embedding and every layer; afterwards `hidden` holds each row's final residual.
    fn enqueue_body(
        &self,
        active: &ActiveStream<'_, 'ctx>,
        state: &ResidentState<'_>,
        step: &Step,
        position: Option<&graph_position::Position<'m, 'ctx>>,
        prefill: bool,
        verify: bool,
    ) -> Result<()> {
        // SAFETY: Every slot address was resolved from an arena plan for max_rows >=
        // step.rows inside `self.arena`; weight addresses come from verified bindings
        // borrowed for 'w; state addresses are checked against their region extents;
        // `forward` synchronizes this stream before returning or releasing anything.
        let mut e = unsafe { Enqueue::new(active, &self.kernels) };
        e.prefill = prefill;
        e.canonical = crate::kernels::canonical_target::applies(
            self.kernels.canonical.is_some(),
            verify,
            step.rows,
        );
        e.position = position;
        e.tma = self.swiglu_tma.as_ref();
        e.fp8_tma = self.fp8_tma.as_ref();
        e.fp8_swiglu_tma = self.fp8_swiglu_tma.as_ref();
        let recording = self
            .recording
            .get()
            .then_some(self.record.as_ref())
            .flatten();
        let mut gdn_ordinal = 0;
        let (slots, shapes) = (&self.slots, &self.shapes);
        layers::entry(&e, &self.bound, slots, shapes, step.rows)?;
        for layer in &self.bound.layers {
            match &layer.block {
                Block::Gdn(weights) => {
                    e.record = recording.map(|record| (record, gdn_ordinal));
                    gdn_ordinal += 1;
                    layers::gdn(
                        &e,
                        weights,
                        slots,
                        shapes,
                        state,
                        step.rows,
                        self.paired_ab.as_ref(),
                    )?;
                    e.record = None;
                }
                Block::Attention(weights) => {
                    layers::attention(
                        &e,
                        weights,
                        slots,
                        shapes,
                        state,
                        step,
                        layers::AttentionSchedules {
                            split: self.split_attention.as_ref(),
                            staged: self.staged_attention.as_ref(),
                            kv_fp8: self.kv_fp8.as_ref(),
                            kv_direct: self.kv_direct.as_ref(),
                            prompt: self.prompt_attention.as_ref(),
                        },
                    )?;
                }
            }
            layers::mlp(&e, &layer.mlp, slots, shapes, step.rows)?;
        }
        Ok(())
    }

    fn enqueue_head(&self, active: &ActiveStream<'_, 'ctx>, rows: usize, head: Head) -> Result<()> {
        // SAFETY: As in `enqueue_body`: head slots are planned for max_rows >= rows,
        // head weights are borrowed for 'w, and the caller synchronizes the stream.
        let e = unsafe { Enqueue::new(active, &self.kernels) };
        match head {
            Head::Last | Head::Prefill => {
                layers::head(&e, &self.bound, &self.slots, &self.shapes, rows)
            }
            Head::EveryRow => layers::head_rows(&e, &self.bound, &self.slots, &self.shapes, rows),
            Head::EveryRowLogits => self.enqueue_head_logits(&e, rows),
            Head::Discarded => Ok(()),
        }
    }

    /// Prefill a non-final chunk of `tokens` and return the committed cursor.
    /// Under the default `skip` chunk-head mode only the embedding and layers
    /// run; no token is selected. State writes are those of `forward`, because
    /// the head only writes arena temporaries the next forward rewrites first.
    pub(super) fn prefill(&self, tokens: &[u32], session: &mut Session<'_>) -> Result<usize> {
        match head_schedule::chunk_head()? {
            head_schedule::ChunkHead::Run => {
                Ok(self.forward_prompt_chunk(tokens, session, false)?.past)
            }
            head_schedule::ChunkHead::Skip => Ok(self
                .execute(tokens, session, Head::Discarded, |_| Ok(()))?
                .1),
        }
    }

    /// Forward `tokens` in chunks of at most `max_rows`: non-final chunks run
    /// through [`Self::prefill`], the final chunk through [`Self::forward`].
    /// Prompts that fit one chunk take the single-forward path unchanged.
    pub(super) fn forward_chunked(
        &self,
        tokens: &[u32],
        session: &mut Session<'_>,
    ) -> Result<StreamOutput> {
        let chunks: Vec<&[u32]> = tokens.chunks(self.max_rows).collect();
        let (last, body) = chunks
            .split_last()
            .ok_or_else(|| anyhow::anyhow!("chunked forward requires tokens"))?;
        for chunk in body {
            self.prefill(chunk, session)?;
        }
        self.forward_prompt_chunk(last, session, false)
    }

    /// Row capacity of one forward.
    pub(super) fn max_rows(&self) -> usize {
        self.max_rows
    }

    fn attention_weights(&self) -> impl Iterator<Item = &weights::AttentionWeights> {
        self.bound
            .layers
            .iter()
            .filter_map(|layer| match &layer.block {
                Block::Attention(w) => Some(&**w),
                Block::Gdn(_) => None,
            })
    }

    fn read_selection(&self) -> Result<u32> {
        let mut bytes = [0_u8; SELECTION_BYTES];
        self.arena
            .download_at(self.slots.result_offset, &mut bytes)?;
        parse_selection(&bytes, self.shapes.vocabulary)
    }

    fn download_logits(&self) -> Result<Vec<u16>> {
        let mut raw = vec![0_u8; self.shapes.vocabulary * 2];
        self.arena.download_at(self.slots.logits_offset, &mut raw)?;
        Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|word| u16::from_le_bytes(*word))
            .collect())
    }
}

impl<'ctx> Rope<'ctx> {
    /// Build `[cos | sin]` for positions `0..capacity` with the legacy host tables.
    fn new(context: &'ctx Context, config: &DecoderConfig) -> Result<Self> {
        let shape = &config.attention_shape;
        let rope = TextRope::new(shape.rotary_dim, shape.rope_theta)?;
        let positions = config.capacity;
        ensure!(positions > 0, "stream forward capacity must be positive");
        let half = shape.rotary_dim / 2;
        let table_bytes = positions
            .checked_mul(half * 2)
            .context("RoPE table extent overflows usize")?;
        let mut cos = Vec::with_capacity(table_bytes);
        let mut sin = Vec::with_capacity(table_bytes);
        let mut past = 0;
        while past < positions {
            let rows = (positions - past).min(ROPE_CHUNK_ROWS);
            let tables = rope.tables(past, rows)?;
            cos.extend(tables.cos.iter().flat_map(|value| value.to_le_bytes()));
            sin.extend(tables.sin.iter().flat_map(|value| value.to_le_bytes()));
            past += rows;
        }
        ensure!(
            cos.len() == table_bytes && sin.len() == table_bytes,
            "RoPE table extent mismatch"
        );
        let buffer = Buffer::new_tagged(context, table_bytes * 2, super::driver::Category::Arena)?;
        buffer.upload_at(0, &cos)?;
        buffer.upload_at(table_bytes, &sin)?;
        Ok(Self {
            buffer,
            positions,
            half,
        })
    }

    fn cos(&self, past: usize) -> Result<u64> {
        self.address(0, past)
    }

    fn sin(&self, past: usize) -> Result<u64> {
        self.address(self.positions * self.half * 2, past)
    }

    fn address(&self, table: usize, past: usize) -> Result<u64> {
        ensure!(past < self.positions, "RoPE position is out of range");
        let offset = u64::try_from(table + past * self.half * 2)?;
        self.buffer
            .pointer()
            .checked_add(offset)
            .context("RoPE address overflow")
    }
}

/// Validate one device greedy record exactly as `resident_greedy::Selector` does.
fn parse_selection(bytes: &[u8; SELECTION_BYTES], vocabulary: usize) -> Result<u32> {
    let words: [u32; 4] = std::array::from_fn(|index| {
        let mut word = [0; 4];
        word.copy_from_slice(&bytes[index * 4..index * 4 + 4]);
        u32::from_le_bytes(word)
    });
    let vocabulary = u32::try_from(vocabulary)?;
    ensure!(words[1] <= 1, "invalid GPU greedy status");
    if words[1] != 0 {
        ensure!(words[2] < vocabulary, "invalid nonfinite GPU position");
        return Err(anyhow!("nonfinite logit at {}", words[2]));
    }
    ensure!(
        words[0] < vocabulary
            && words[2] == u32::MAX
            && words[3] <= u32::from(u16::MAX)
            && words[3] & 0x7f80 != 0x7f80,
        "invalid finite GPU selection"
    );
    Ok(words[0])
}

/// Combine an enqueue result with the stream synchronize that always follows it.
fn complete(enqueued: Result<()>, synchronized: Result<()>) -> Result<()> {
    match (enqueued, synchronized) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(error), Ok(())) => Err(error),
        (Ok(()), Err(error)) => Err(error.context("synchronize stream forward")),
        (Err(error), Err(sync)) => {
            Err(error.context(format!("stream synchronize also failed: {sync:#}")))
        }
    }
}

fn row_id_bytes(rows: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(rows * 4);
    for row in 0..rows {
        bytes.extend_from_slice(&u32::try_from(row)?.to_le_bytes());
    }
    Ok(bytes)
}

/// Projection restrictions are unchanged; attention admits an explicit decode-only opt-in.
fn ensure_supported_profiles() -> Result<attention_profile::Profile> {
    let fp8 = fp8_profile::current()?;
    ensure!(
        matches!(
            fp8,
            fp8_profile::Profile::Exact
                | fp8_profile::Profile::NativePrefill
                | fp8_profile::Profile::NativePrefillShort
        ),
        "stream execution supports MESH_SPECIALIZE_FP8_PROFILE=exact, native-prefill or native-prefill-short (found {})",
        fp8.name()
    );
    let nvfp4 = nvfp4_profile::current()?;
    ensure!(
        nvfp4 != nvfp4_profile::Profile::TiledPrefill,
        "stream execution supports MESH_SPECIALIZE_NVFP4_PROFILE=baseline or wide-prefill (found {})",
        nvfp4.name()
    );
    ensure!(
        crate::kernels::nvfp4_mlp_schedule::current()?
            == crate::kernels::nvfp4_mlp_schedule::Schedule::Baseline,
        "stream execution does not support MESH_SPECIALIZE_NVFP4_MLP_SCHEDULE=a16-swiglu"
    );
    let attention = attention_profile::current()?;
    ensure!(
        attention.supports_stream(),
        "stream execution requires MESH_SPECIALIZE_ATTENTION_PROFILE=exact, split-decode, warp-fp64, unrolled-fp64, or staged-fp64 (found {})",
        attention.name()
    );
    ensure!(
        !super::model_workspace::enabled()?,
        "stream execution requires MESH_SPECIALIZE_MLP_WORKSPACE=off"
    );
    ensure!(
        super::resident_fp8_splitk::configured_splits()?.is_none(),
        "stream execution requires MESH_SPECIALIZE_FP8_SPLIT_K=off"
    );
    ensure!(
        !super::nvfp4_projection_audit::enabled()?,
        "stream execution does not support MESH_SPECIALIZE_NVFP4_AUDIT"
    );
    Ok(attention)
}

#[cfg(test)]
mod tests {
    use super::{parse_selection, row_id_bytes};

    fn record(words: [u32; 4]) -> [u8; 16] {
        let mut bytes = [0; 16];
        for (chunk, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn finite_selection_record_yields_its_token() {
        assert_eq!(
            parse_selection(&record([7, 0, u32::MAX, 0x3f80]), 10).unwrap(),
            7
        );
    }

    #[test]
    fn invalid_selection_records_are_rejected() {
        for words in [
            [7, 1, 3, 0],
            [7, 2, u32::MAX, 0],
            [10, 0, u32::MAX, 0x3f80],
            [7, 0, 3, 0x3f80],
            [7, 0, u32::MAX, 0x7f80],
            [7, 0, u32::MAX, 0x1_0000],
        ] {
            assert!(parse_selection(&record(words), 10).is_err(), "{words:?}");
        }
    }

    #[test]
    fn row_ids_are_consecutive_little_endian_words() {
        assert_eq!(
            row_id_bytes(3).unwrap(),
            [0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0]
        );
    }
}
