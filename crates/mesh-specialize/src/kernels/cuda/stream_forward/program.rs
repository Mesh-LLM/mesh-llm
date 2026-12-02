//! The whole-forward buffer template and the arena slot map derived from it.
//!
//! The template lists, in execution order, one GDN block, one attention block,
//! one FP8 MLP, one NVFP4 MLP, the head, and greedy selection. A real forward
//! executes a block section followed by exactly one MLP section per layer, so
//! every buffer that is simultaneously live in a real forward is also
//! simultaneously live in this template: layer-local temporaries never cross a
//! section, and the only cross-section buffers (`hidden`, `post.*`, inputs, and
//! outputs) have template lifetimes that cover every section they span. The
//! executor in `layers.rs` must issue operations in this order and touch only
//! the named buffers declared here.

use super::gdn_gating_ninfer::{self, Schedule as GdnGatingSchedule};
use super::plan::{ArenaPlan, BufferSpec, Program};
use super::{gdn_chunked, gdn_chunked_ninfer};
use crate::kernels::DecoderConfig;
use crate::kernels::fp8_quantize_schedule::{Schedule as Fp8QuantizeSchedule, SharedInputGroup};
use crate::kernels::gdn_prefill_schedule::Schedule as GdnPrefillSchedule;
use anyhow::{Context as _, Result, ensure};

/// Planner ceiling: the runtime ceiling (`max_rows`) is chosen per process.
pub(super) const MAX_ROWS: usize = super::max_rows::LIMIT;
/// Most rows one verify forward selects; record `r` lives at `result + 16 * r`.
pub(super) const VERIFY_ROWS: usize = 5;
pub(super) const SELECTION_BYTES: usize = 16;

/// Model extents that determine every arena buffer size.
#[derive(Clone, Copy, Debug)]
pub(super) struct Shapes {
    pub(super) hidden: usize,
    pub(super) intermediate: usize,
    pub(super) vocabulary: usize,
    pub(super) gdn_key_heads: usize,
    pub(super) gdn_value_heads: usize,
    pub(super) gdn_head_width: usize,
    pub(super) query_heads: usize,
    pub(super) kv_heads: usize,
    pub(super) attention_width: usize,
    pub(super) rotary_dim: usize,
}

impl Shapes {
    pub(super) fn from_config(config: &DecoderConfig) -> Result<Self> {
        let gdn = &config.gdn_shape;
        let attention = &config.attention_shape;
        ensure!(
            gdn.hidden == config.hidden
                && attention.hidden == config.hidden
                && gdn.intermediate == attention.intermediate,
            "stream forward requires one hidden and intermediate width"
        );
        Ok(Self {
            hidden: config.hidden,
            intermediate: gdn.intermediate,
            vocabulary: config.vocabulary,
            gdn_key_heads: gdn.key_heads,
            gdn_value_heads: gdn.value_heads,
            gdn_head_width: gdn.head_width,
            query_heads: attention.query_heads,
            kv_heads: attention.kv_heads,
            attention_width: attention.head_width,
            rotary_dim: attention.rotary_dim,
        })
    }

    pub(super) fn gdn_qkv(&self) -> usize {
        (2 * self.gdn_key_heads + self.gdn_value_heads) * self.gdn_head_width
    }
    pub(super) fn gdn_inner(&self) -> usize {
        self.gdn_value_heads * self.gdn_head_width
    }
    pub(super) fn query_width(&self) -> usize {
        self.query_heads * self.attention_width
    }
    pub(super) fn kv_width(&self) -> usize {
        self.kv_heads * self.attention_width
    }
    pub(super) fn greedy_tiles(&self) -> usize {
        self.vocabulary.div_ceil(1024)
    }
}

/// Build buffer lifetimes for a forward of `rows` rows with the serial GDN recurrence.
#[cfg(test)]
pub(super) fn forward_program(
    shapes: &Shapes,
    rows: usize,
    reuse_fp8_input: bool,
) -> Result<Vec<BufferSpec>> {
    forward_program_with(
        shapes,
        rows,
        reuse_fp8_input,
        GdnPrefillSchedule::Recurrent,
        GdnGatingSchedule::Split,
    )
}

/// As `forward_program`, adding chunked-GDN scratch when `gdn_prefill` admits `rows`.
pub(super) fn forward_program_with(
    shapes: &Shapes,
    rows: usize,
    reuse_fp8_input: bool,
    gdn_prefill: GdnPrefillSchedule,
    gdn_gating: GdnGatingSchedule,
) -> Result<Vec<BufferSpec>> {
    forward_program_selected(
        shapes,
        rows,
        reuse_fp8_input,
        gdn_prefill,
        gdn_gating,
        crate::kernels::verify_gdn_conv_arithmetic::current()?,
    )
}

/// Explicit arithmetic selection permits deterministic planner comparisons without
/// changing the process-fixed environment selector.
pub(super) fn forward_program_selected(
    shapes: &Shapes,
    rows: usize,
    reuse_fp8_input: bool,
    gdn_prefill: GdnPrefillSchedule,
    gdn_gating: GdnGatingSchedule,
    arithmetic: crate::kernels::verify_gdn_conv_arithmetic::Arithmetic,
) -> Result<Vec<BufferSpec>> {
    ensure!(
        (1..=MAX_ROWS).contains(&rows),
        "stream forward rows must be in 1..={MAX_ROWS}"
    );
    let h = shapes.hidden;
    let mut p = Program::new();
    p.whole("tokens", rows * 4)?;
    p.whole("row_ids", rows * 4)?;
    p.whole("hidden", rows * h * 2)?;
    // Whole-forward: verify heads rewrite head temporaries after earlier records.
    p.whole("greedy.result", VERIFY_ROWS * SELECTION_BYTES)?;
    p.op(
        &["tokens"],
        &[
            ("hidden", rows * h * 2),
            ("entry.normalized", rows * h * 2),
            ("entry.raw", rows * h * 4),
        ],
    )?;
    let quantize_schedule = if reuse_fp8_input {
        Fp8QuantizeSchedule::ReuseInput
    } else {
        Fp8QuantizeSchedule::Baseline
    };
    let chunk_scratch = if gdn_prefill.select(rows).is_chunked() {
        gdn_chunked::buffers(shapes)?.to_vec()
    } else if gdn_prefill.select(rows).is_ninfer() {
        gdn_chunked_ninfer::buffers(shapes, rows)?.to_vec()
    } else {
        Vec::new()
    };
    let gating = gdn_gating
        .applies(shapes, rows)
        .then(|| gdn_gating_ninfer::buffer(rows));
    gdn_section(
        &mut p,
        shapes,
        rows,
        quantize_schedule,
        &chunk_scratch,
        gating,
        // `rows` is arena capacity, not the next forward's active rows. A selected
        // 2048-row arena also serves 2/3-row verify calls, so only rounded plans
        // may omit this lifetime; restricting it to capacity 2/3 would alias raw.
        arithmetic == crate::kernels::verify_gdn_conv_arithmetic::Arithmetic::Fp32Window
            && rows >= 2,
    )?;
    attention_section(&mut p, shapes, rows, quantize_schedule)?;
    mlp_section(&mut p, shapes, rows, "mlp8", false, quantize_schedule)?;
    mlp_section(&mut p, shapes, rows, "mlp4", true, quantize_schedule)?;
    let head_rows = rows.min(VERIFY_ROWS);
    norm(&mut p, "head.norm", "hidden", head_rows, h)?;
    projection(
        &mut p,
        "head",
        "head.norm.out",
        [head_rows, h, shapes.vocabulary],
        false,
        None,
    )?;
    p.op(
        &["head.values"],
        &[("greedy.partials", head_rows * shapes.greedy_tiles() * 16)],
    )?;
    p.op(
        &["greedy.partials"],
        &[("greedy.result", VERIFY_ROWS * SELECTION_BYTES)],
    )?;
    p.keep("head.values")?;
    Ok(p.finish())
}

fn norm(p: &mut Program, name: &str, input: &str, rows: usize, width: usize) -> Result<()> {
    let n = |suffix: &str| format!("{name}.{suffix}");
    p.op(
        &[input, "row_ids"],
        &[
            (&n("copy"), rows * width * 2),
            (&n("out"), rows * width * 2),
            (&n("raw"), rows * width * 4),
        ],
    )
}

/// Quantize then project; `shape` is `[rows, width, channels]`.
fn projection(
    p: &mut Program,
    name: &str,
    input: &str,
    shape: [usize; 3],
    nvfp4: bool,
    shared_quantized: Option<&str>,
) -> Result<()> {
    let [rows, width, channels] = shape;
    let n = |suffix: &str| format!("{name}.{suffix}");
    if nvfp4 {
        p.op(
            &[input],
            &[
                (&n("codes"), rows * width / 2),
                (&n("scales"), rows * width / 16),
                (&n("effective"), rows * width / 16 * 4),
            ],
        )?;
    } else if shared_quantized.is_none() {
        p.op(
            &[input],
            &[(&n("codes"), rows * width), (&n("scales"), rows * 4)],
        )?;
    }
    let codes = shared_quantized.unwrap_or(name);
    let codes_name = format!("{codes}.codes");
    let scales_name = format!("{codes}.scales");
    // FP8 A16 decode reads the BF16 input directly in this op, so the input
    // must stay live and cannot alias the outputs.
    let reads: &[&str] = if nvfp4 {
        &[&codes_name, &scales_name]
    } else {
        &[&codes_name, &scales_name, input]
    };
    p.op(
        reads,
        &[
            (&n("values"), rows * channels * 2),
            (&n("raw"), rows * channels * 4),
        ],
    )
}

fn bf16_projection(
    p: &mut Program,
    name: &str,
    input: &str,
    rows: usize,
    channels: usize,
) -> Result<()> {
    p.op(
        &[input],
        &[
            (&format!("{name}.values"), rows * channels * 2),
            (&format!("{name}.raw"), rows * channels * 4),
        ],
    )
}

fn gdn_section(
    p: &mut Program,
    s: &Shapes,
    m: usize,
    quantize_schedule: Fp8QuantizeSchedule,
    chunk_scratch: &[(&str, usize)],
    gating: Option<(&str, usize)>,
    fp32_window: bool,
) -> Result<()> {
    let (h, qkv, inner, vh) = (s.hidden, s.gdn_qkv(), s.gdn_inner(), s.gdn_value_heads);
    let qk = m * s.gdn_key_heads * s.gdn_head_width * 4;
    norm(p, "gdn.norm", "hidden", m, h)?;
    projection(p, "gdn.qkv", "gdn.norm.out", [m, h, qkv], false, None)?;
    projection(
        p,
        "gdn.z",
        "gdn.norm.out",
        [m, h, inner],
        false,
        quantize_schedule.shared_source(SharedInputGroup::GdnQkvZ),
    )?;
    bf16_projection(p, "gdn.a", "gdn.norm.out", m, vh)?;
    bf16_projection(p, "gdn.b", "gdn.norm.out", m, vh)?;
    let conv_reads: &[&str] = if fp32_window {
        &["gdn.qkv.values", "gdn.qkv.raw"]
    } else {
        &["gdn.qkv.values"]
    };
    p.op(
        conv_reads,
        &[
            ("gdn.conv.next", qkv * 6),
            ("gdn.conv.values", m * qkv * 2),
            ("gdn.conv.raw", m * qkv * 4),
            ("gdn.conv.silu", m * qkv * 4),
        ],
    )?;
    p.op(&["gdn.conv.next"], &[])?; // stream copy into persistent history
    p.op(&["gdn.conv.values"], &[("gdn.q", qk), ("gdn.k", qk)])?;
    let gates = [
        ("gdn.beta", m * vh * 2),
        ("gdn.g", m * vh * 4),
        ("gdn.decay", m * vh * 4),
    ];
    match gating {
        // NInfer gating reads the normalized input here; a/b stay planned for
        // forwards below its row threshold.
        Some(partials) => p.op(
            &["gdn.norm.out", "gdn.a.values", "gdn.b.values"],
            &[partials, gates[0], gates[1], gates[2]],
        )?,
        None => p.op(&["gdn.a.values", "gdn.b.values"], &gates)?,
    }
    // The chunked schedule's per-chunk launches share this one template step,
    // so its scratch is live exactly while the recurrence outputs are written.
    let mut recurrence = vec![
        ("gdn.rec.values", m * inner * 2),
        ("gdn.rec.raw", m * inner * 4),
    ];
    recurrence.extend_from_slice(chunk_scratch);
    // The NInfer schedule reads the log decay instead of its exponential.
    let decay = if gdn_chunked_ninfer::owns(chunk_scratch) {
        "gdn.g"
    } else {
        "gdn.decay"
    };
    p.op(
        &["gdn.q", "gdn.k", "gdn.conv.values", "gdn.beta", decay],
        &recurrence,
    )?;
    p.op(
        &["gdn.rec.values", "gdn.z.values"],
        &[
            ("gdn.gated.values", m * inner * 2),
            ("gdn.gated.normalized", m * inner * 4),
            ("gdn.gated.weighted", m * inner * 2),
            ("gdn.gated.silu", m * inner * 4),
            ("gdn.gated.raw", m * inner * 4),
        ],
    )?;
    projection(p, "gdn.out", "gdn.gated.values", [m, inner, h], false, None)?;
    p.op(
        &["hidden", "gdn.out.values"],
        &[
            ("post.sum", m * h * 2),
            ("post.x", m * h * 2),
            ("gdn.post.raw", m * h * 4),
        ],
    )
}

fn attention_section(
    p: &mut Program,
    s: &Shapes,
    m: usize,
    quantize_schedule: Fp8QuantizeSchedule,
) -> Result<()> {
    let (h, qw, kvw) = (s.hidden, s.query_width(), s.kv_width());
    norm(p, "attn.norm", "hidden", m, h)?;
    projection(p, "attn.q", "attn.norm.out", [m, h, 2 * qw], false, None)?;
    projection(
        p,
        "attn.k",
        "attn.norm.out",
        [m, h, kvw],
        false,
        quantize_schedule.shared_source(SharedInputGroup::AttentionQkv),
    )?;
    projection(
        p,
        "attn.v",
        "attn.norm.out",
        [m, h, kvw],
        false,
        quantize_schedule.shared_source(SharedInputGroup::AttentionQkv),
    )?;
    for (name, input, width) in [
        ("attn.qp", "attn.q.values", qw),
        ("attn.kp", "attn.k.values", kvw),
    ] {
        let n = |suffix: &str| format!("{name}.{suffix}");
        p.op(
            &[input],
            &[
                (&n("values"), m * width * 2),
                (&n("normalized"), m * width * 2),
                (&n("raw"), m * width * 4),
                (&n("gate"), m * width * 2),
            ],
        )?;
    }
    p.op(&["attn.kp.values", "attn.v.values"], &[])?; // K/V append into state
    p.op(
        &["attn.qp.values"],
        &[("attn.o.values", m * qw * 2), ("attn.o.raw", m * qw * 4)],
    )?;
    p.op(
        &["attn.o.values", "attn.qp.gate"],
        &[
            ("attn.gated.values", m * qw * 2),
            ("attn.gated.sigmoid", m * qw * 4),
            ("attn.gated.activated", m * qw * 2),
            ("attn.gated.raw", m * qw * 4),
        ],
    )?;
    projection(p, "attn.out", "attn.gated.values", [m, qw, h], false, None)?;
    p.op(
        &["hidden", "attn.out.values"],
        &[
            ("post.sum", m * h * 2),
            ("post.x", m * h * 2),
            ("attn.post.raw", m * h * 4),
        ],
    )
}

fn mlp_section(
    p: &mut Program,
    s: &Shapes,
    m: usize,
    name: &str,
    nvfp4: bool,
    quantize_schedule: Fp8QuantizeSchedule,
) -> Result<()> {
    let (h, i) = (s.hidden, s.intermediate);
    let n = |suffix: &str| format!("{name}.{suffix}");
    let shared_gate = (!nvfp4)
        .then(|| quantize_schedule.shared_source(SharedInputGroup::Fp8MlpGateUp))
        .flatten()
        .map(|_| n("gate"));
    projection(p, &n("gate"), "post.x", [m, h, i], nvfp4, None)?;
    projection(
        p,
        &n("up"),
        "post.x",
        [m, h, i],
        nvfp4,
        shared_gate.as_deref(),
    )?;
    p.op(
        &[&n("gate.values"), &n("up.values")],
        &[
            (&n("act.values"), m * i * 2),
            (&n("act.silu"), m * i * 4),
            (&n("act.activated"), m * i * 2),
            (&n("act.raw"), m * i * 4),
        ],
    )?;
    projection(p, &n("down"), &n("act.values"), [m, i, h], nvfp4, None)?;
    p.op(&["post.sum", &n("down.values")], &[("hidden", m * h * 2)])?;
    Ok(())
}

/// Device addresses for one projection's quantized input and outputs.
/// `effective` is zero for FP8, which has no effective-scale output.
#[derive(Clone, Copy, Debug)]
pub(super) struct ProjectionSlots {
    pub(super) codes: u64,
    pub(super) scales: u64,
    pub(super) effective: u64,
    pub(super) values: u64,
    pub(super) raw: u64,
}

/// `embedding_norm_bf16` outputs: residual copy, normalized, FP32 diagnostic.
#[derive(Clone, Copy, Debug)]
pub(super) struct NormSlots {
    pub(super) copy: u64,
    pub(super) out: u64,
    pub(super) raw: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct GdnSlots {
    pub(super) norm: NormSlots,
    pub(super) qkv: ProjectionSlots,
    pub(super) z: ProjectionSlots,
    /// BF16 A and B outputs as `[values, raw]`.
    pub(super) a: [u64; 2],
    pub(super) b: [u64; 2],
    /// Convolution outputs in kernel order: next history, values, conv, SiLU.
    pub(super) conv: [u64; 4],
    pub(super) q: u64,
    pub(super) k: u64,
    /// Gate outputs in kernel order: beta, g, decay.
    pub(super) gates: [u64; 3],
    /// Recurrence outputs: values, raw.
    pub(super) recurrent: [u64; 2],
    /// Gated-norm outputs in kernel order: values, normalized, weighted, SiLU, raw.
    pub(super) gated: [u64; 5],
    pub(super) out: ProjectionSlots,
    pub(super) post_raw: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct AttentionSlots {
    pub(super) norm: NormSlots,
    pub(super) q: ProjectionSlots,
    pub(super) k: ProjectionSlots,
    pub(super) v: ProjectionSlots,
    /// Preparation outputs in kernel order: values, normalized, raw, gate.
    pub(super) q_prepared: [u64; 4],
    pub(super) k_prepared: [u64; 4],
    /// Attention outputs: values, raw.
    pub(super) output: [u64; 2],
    /// Gate outputs in kernel order: values, sigmoid, activated, raw.
    pub(super) gated: [u64; 4],
    pub(super) out: ProjectionSlots,
    pub(super) post_raw: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct MlpSlots {
    pub(super) gate: ProjectionSlots,
    pub(super) up: ProjectionSlots,
    /// SiLU-product outputs in kernel order: values, SiLU, activated, raw.
    pub(super) activation: [u64; 4],
    /// Planned bytes of `act.silu`; H-1 may plan it below `max_rows`.
    pub(super) silu_bytes: usize,
    pub(super) down: ProjectionSlots,
}

/// Every device address the executor uses, resolved once at construction.
#[derive(Clone, Copy, Debug)]
pub(super) struct Slots {
    pub(super) tokens: u64,
    pub(super) row_ids: u64,
    pub(super) hidden: u64,
    /// Entry outputs discarded after the embedding: normalized, raw.
    pub(super) entry: [u64; 2],
    pub(super) post_sum: u64,
    pub(super) post_x: u64,
    pub(super) gdn: GdnSlots,
    pub(super) attention: AttentionSlots,
    pub(super) mlp_fp8: MlpSlots,
    pub(super) mlp_nvfp4: MlpSlots,
    pub(super) head_norm: NormSlots,
    pub(super) head: ProjectionSlots,
    pub(super) partials: u64,
    pub(super) result: u64,
    /// Chunked-GDN prefill scratch; `None` unless the plan includes it.
    pub(super) gdn_chunk: Option<gdn_chunked::Scratch>,
    /// NInfer chunked-GDN workspace; `None` unless the plan includes it.
    pub(super) gdn_chunk_ninfer: Option<gdn_chunked_ninfer::Scratch>,
    /// NInfer GDN gating split-K partials; present when the plan admits it.
    pub(super) gdn_gating: Option<u64>,
    /// Arena byte offsets for host readback.
    pub(super) logits_offset: usize,
    pub(super) result_offset: usize,
    pub(super) hidden_offset: usize,
    pub(super) row_ids_offset: usize,
}

struct Resolver<'a> {
    plan: &'a ArenaPlan,
    base: u64,
}

impl Resolver<'_> {
    fn at(&self, name: &str) -> Result<u64> {
        let offset = u64::try_from(self.plan.get(name)?.offset)?;
        self.base
            .checked_add(offset)
            .with_context(|| format!("arena address overflow for `{name}`"))
    }
    fn optional(&self, name: &str) -> Result<u64> {
        match self.plan.offset(name) {
            Some(_) => self.at(name),
            None => Ok(0),
        }
    }
    fn many<const N: usize>(&self, prefix: &str, suffixes: [&str; N]) -> Result<[u64; N]> {
        let mut addresses = [0; N];
        for (address, suffix) in addresses.iter_mut().zip(suffixes) {
            *address = self.at(&format!("{prefix}.{suffix}"))?;
        }
        Ok(addresses)
    }
    fn projection(&self, name: &str) -> Result<ProjectionSlots> {
        Ok(ProjectionSlots {
            codes: self.optional(&format!("{name}.codes"))?,
            scales: self.optional(&format!("{name}.scales"))?,
            effective: self.optional(&format!("{name}.effective"))?,
            values: self.at(&format!("{name}.values"))?,
            raw: self.at(&format!("{name}.raw"))?,
        })
    }
    fn norm(&self, name: &str) -> Result<NormSlots> {
        let [copy, out, raw] = self.many(name, ["copy", "out", "raw"])?;
        Ok(NormSlots { copy, out, raw })
    }
    fn gdn(&self) -> Result<GdnSlots> {
        Ok(GdnSlots {
            norm: self.norm("gdn.norm")?,
            qkv: self.projection("gdn.qkv")?,
            z: self.projection("gdn.z")?,
            a: self.many("gdn.a", ["values", "raw"])?,
            b: self.many("gdn.b", ["values", "raw"])?,
            conv: self.many("gdn.conv", ["next", "values", "raw", "silu"])?,
            q: self.at("gdn.q")?,
            k: self.at("gdn.k")?,
            gates: [
                self.at("gdn.beta")?,
                self.at("gdn.g")?,
                self.at("gdn.decay")?,
            ],
            recurrent: self.many("gdn.rec", ["values", "raw"])?,
            gated: self.many(
                "gdn.gated",
                ["values", "normalized", "weighted", "silu", "raw"],
            )?,
            out: self.projection("gdn.out")?,
            post_raw: self.at("gdn.post.raw")?,
        })
    }
    fn attention(&self) -> Result<AttentionSlots> {
        let prepared = ["values", "normalized", "raw", "gate"];
        Ok(AttentionSlots {
            norm: self.norm("attn.norm")?,
            q: self.projection("attn.q")?,
            k: self.projection("attn.k")?,
            v: self.projection("attn.v")?,
            q_prepared: self.many("attn.qp", prepared)?,
            k_prepared: self.many("attn.kp", prepared)?,
            output: self.many("attn.o", ["values", "raw"])?,
            gated: self.many("attn.gated", ["values", "sigmoid", "activated", "raw"])?,
            out: self.projection("attn.out")?,
            post_raw: self.at("attn.post.raw")?,
        })
    }
    fn mlp(&self, name: &str) -> Result<MlpSlots> {
        Ok(MlpSlots {
            gate: self.projection(&format!("{name}.gate"))?,
            up: self.projection(&format!("{name}.up"))?,
            activation: self.many(
                &format!("{name}.act"),
                ["values", "silu", "activated", "raw"],
            )?,
            silu_bytes: self.plan.get(&format!("{name}.act.silu"))?.bytes,
            down: self.projection(&format!("{name}.down"))?,
        })
    }
}

impl Slots {
    /// Resolve every executor buffer against an arena based at `base`.
    pub(super) fn resolve(plan: &ArenaPlan, base: u64) -> Result<Self> {
        let r = Resolver { plan, base };
        Ok(Self {
            tokens: r.at("tokens")?,
            row_ids: r.at("row_ids")?,
            hidden: r.at("hidden")?,
            entry: r.many("entry", ["normalized", "raw"])?,
            post_sum: r.at("post.sum")?,
            post_x: r.at("post.x")?,
            gdn: r.gdn()?,
            attention: r.attention()?,
            mlp_fp8: r.mlp("mlp8")?,
            mlp_nvfp4: r.mlp("mlp4")?,
            head_norm: r.norm("head.norm")?,
            head: r.projection("head")?,
            partials: r.at("greedy.partials")?,
            result: r.at("greedy.result")?,
            gdn_chunk: gdn_chunked::resolve(plan, base)?,
            gdn_chunk_ninfer: gdn_chunked_ninfer::resolve(plan, base)?,
            gdn_gating: gdn_gating_ninfer::resolve(plan, base)?,
            logits_offset: plan.get("head.values")?.offset,
            result_offset: plan.get("greedy.result")?.offset,
            hidden_offset: plan.get("hidden")?.offset,
            row_ids_offset: plan.get("row_ids")?.offset,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::plan::{ArenaPlan, BufferSpec, peak_live_bytes};
    use super::{MAX_ROWS, SELECTION_BYTES, Shapes, Slots, VERIFY_ROWS, forward_program};

    fn qwen() -> Shapes {
        Shapes {
            hidden: 5120,
            intermediate: 17408,
            vocabulary: 248_320,
            gdn_key_heads: 16,
            gdn_value_heads: 48,
            gdn_head_width: 128,
            query_heads: 24,
            kv_heads: 4,
            attention_width: 256,
            rotary_dim: 64,
        }
    }

    fn find<'a>(specs: &'a [BufferSpec], name: &str) -> &'a BufferSpec {
        specs.iter().find(|spec| spec.name == name).unwrap()
    }

    #[test]
    fn qwen_program_places_and_resolves_every_slot() {
        for rows in [1, 2, 4, 15, 16, 17, 128, 512, MAX_ROWS] {
            let specs = forward_program(&qwen(), rows, false).unwrap();
            let plan = ArenaPlan::place(&specs).unwrap();
            plan.validate(&specs).unwrap();
            assert!(plan.total_bytes >= plan.peak_live_bytes);
            assert!(plan.total_bytes <= specs.iter().map(|s| s.bytes + 256).sum());
            let slots = Slots::resolve(&plan, 1 << 40).unwrap();
            assert_eq!(slots.gdn.qkv.effective, 0);
            assert_ne!(slots.mlp_nvfp4.gate.effective, 0);
            let tokens = plan.get("tokens").unwrap().offset as u64;
            assert_eq!(slots.tokens, (1 << 40) + tokens);
        }
    }

    #[test]
    fn carried_buffers_are_never_reused_during_the_forward() {
        let specs = forward_program(&qwen(), 16, false).unwrap();
        let end = specs.iter().map(|s| s.last).max().unwrap();
        for name in ["tokens", "row_ids", "hidden", "greedy.result"] {
            let spec = find(&specs, name);
            assert_eq!((spec.first, spec.last), (0, end), "{name}");
        }
        assert_eq!(find(&specs, "head.values").last, end);
        let post = find(&specs, "post.sum");
        let gdn_first = find(&specs, "gdn.norm.out").first;
        let nvfp4_add = find(&specs, "mlp4.down.values").last;
        assert!(post.first < find(&specs, "attn.norm.out").first);
        assert!(post.first > gdn_first && post.last == nvfp4_add);
    }

    #[test]
    fn slot_extents_grow_with_rows_so_max_rows_plans_cover_smaller_forwards() {
        let small = forward_program(&qwen(), 1, false).unwrap();
        let large = forward_program(&qwen(), MAX_ROWS, false).unwrap();
        assert_eq!(small.len(), large.len());
        for spec in &small {
            let other = find(&large, &spec.name);
            assert!(other.bytes >= spec.bytes, "{}", spec.name);
            assert_eq!((other.first, other.last), (spec.first, spec.last));
        }
    }

    #[test]
    fn peak_live_bound_matches_the_widest_step() {
        let specs = forward_program(&qwen(), MAX_ROWS, false).unwrap();
        // The MLP SiLU product keeps gate, up, and four outputs live.
        let activation = MAX_ROWS * 17408 * (2 + 2 + 2 + 4 + 2 + 4);
        assert!(peak_live_bytes(&specs) >= activation);
        assert!(forward_program(&qwen(), 0, false).is_err());
        assert!(forward_program(&qwen(), MAX_ROWS + 1, false).is_err());
    }

    #[test]
    fn reuse_plan_keeps_group_quantization_alive_and_omits_duplicate_buffers() {
        let reused_specs = forward_program(&qwen(), 1, true).unwrap();
        let baseline_specs = forward_program(&qwen(), 1, false).unwrap();
        let reused = ArenaPlan::place(&reused_specs).unwrap();
        let baseline = ArenaPlan::place(&baseline_specs).unwrap();
        for (source, followers) in [
            ("gdn.qkv", vec!["gdn.z"]),
            ("attn.q", vec!["attn.k", "attn.v"]),
            ("mlp8.gate", vec!["mlp8.up"]),
        ] {
            assert!(reused.offset(&format!("{source}.codes")).is_some());
            assert!(reused.offset(&format!("{source}.scales")).is_some());
            assert!(baseline.offset(&format!("{source}.codes")).is_some());
            assert!(baseline.offset(&format!("{source}.scales")).is_some());
            let source_codes = find(&reused_specs, &format!("{source}.codes"));
            let source_scales = find(&reused_specs, &format!("{source}.scales"));
            let last_follower = followers
                .iter()
                .map(|follower| find(&reused_specs, &format!("{follower}.values")).first)
                .max()
                .unwrap();
            assert_eq!(source_codes.last, last_follower, "{source} codes lifetime");
            assert_eq!(
                source_scales.last, last_follower,
                "{source} scales lifetime"
            );
            for follower in followers {
                assert!(reused.offset(&format!("{follower}.codes")).is_none());
                assert!(reused.offset(&format!("{follower}.scales")).is_none());
                assert!(baseline.offset(&format!("{follower}.codes")).is_some());
                assert!(baseline.offset(&format!("{follower}.scales")).is_some());
            }
        }
        assert!(reused.total_bytes <= baseline.total_bytes);
        assert!(reused.offset("mlp4.gate.codes").is_some());
        assert!(reused.offset("mlp4.up.codes").is_some());
    }

    #[test]
    fn verify_result_holds_five_records_disjoint_from_every_head_buffer() {
        for rows in [1, 5, MAX_ROWS] {
            let specs = forward_program(&qwen(), rows, false).unwrap();
            let plan = ArenaPlan::place(&specs).unwrap();
            let result = plan.get("greedy.result").unwrap();
            assert_eq!(result.bytes, VERIFY_ROWS * SELECTION_BYTES);
            let slots = Slots::resolve(&plan, 0).unwrap();
            assert_eq!(slots.result_offset, result.offset);
            assert_eq!(slots.result, u64::try_from(result.offset).unwrap());
            for spec in specs.iter().filter(|spec| spec.name != "greedy.result") {
                let other = plan.get(&spec.name).unwrap();
                let disjoint = other.offset + other.bytes <= result.offset
                    || result.offset + result.bytes <= other.offset;
                assert!(disjoint, "{} overlaps greedy.result", spec.name);
            }
        }
    }

    #[test]
    fn hidden_offset_addresses_the_whole_forward_residual() {
        let rows = 5;
        let specs = forward_program(&qwen(), rows, false).unwrap();
        let plan = ArenaPlan::place(&specs).unwrap();
        let slots = Slots::resolve(&plan, 1 << 40).unwrap();
        let hidden = plan.get("hidden").unwrap();
        assert_eq!(slots.hidden_offset, hidden.offset);
        assert_eq!(
            slots.hidden,
            (1 << 40) + u64::try_from(hidden.offset).unwrap()
        );
        assert_eq!(hidden.bytes, rows * 5120 * 2);
    }
}
