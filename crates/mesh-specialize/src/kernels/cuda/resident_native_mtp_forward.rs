mod activation;
mod attention;
mod attention_ops;
mod checks;
mod device_tokens;
mod execution;
mod selection;
#[path = "../../../reference/native_mtp_stem.rs"]
pub(super) mod stem_reference;
mod teacher_rows;
pub(super) use device_tokens::{ChainStep, TokenChain};
pub(super) use execution::StemCase;
#[cfg(test)]
mod tests;

use super::{
    driver::{Buffer, Context, Module},
    resident_attention_prepare::Preparation,
    resident_embedding::Embedding,
    resident_greedy::Selector,
    resident_mtp,
    resident_native_mtp::ResidentNativeMtp,
    resident_norm::Norm,
    resident_weights::ResidentWeights,
};
use crate::{engine::layout::Layout, engine::rope::TextRope, kernels::DecoderConfig};
use anyhow::{Result, bail, ensure};
use std::{
    cell::{Cell, RefCell},
    sync::OnceLock,
};

pub(super) type Session<'ctx> = resident_mtp::Session<'ctx>;

const HIDDEN: usize = 5_120;
const BF16_BYTES: usize = 2;
const MAX_ROWS: usize = 5;
/// Rows of one hidden-only wide forward: the smallest of the prompt attention,
/// embedding, norm, RoPE preparation and session row limits (all 2048).
pub(super) const MAX_WIDE_ROWS: usize = 2_048;
const MAX_CONTEXT: usize = 262_144;
const INTERMEDIATE: usize = 17_408;
const QUERY_HEADS: usize = 24;
const KV_HEADS: usize = 4;
const HEAD_WIDTH: usize = 256;
const ROTARY_DIM: usize = 64;
const VOCABULARY: usize = 248_320;
const PROPOSAL_ROWS: usize = 131_072;
const EPSILON: f32 = 1e-6;
const SELECT_ENV: &str = "MESH_SPECIALIZE_MTP_PROPOSAL_SELECT";

/// `device` (default) selects the first maximal proposal row with
/// `greedy_bf16_tiles` and reads back 16 bytes, leaving `Output::logits` empty;
/// tokens matched `host` on the 2026-10-10 MTP4 trial. `host` downloads the
/// 131072 proposal logits and scans them on the host. The native MTP forward
/// trial compares logits and always uses host selection.
fn device_selection() -> Result<bool> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    let parsed = VALUE.get_or_init(|| {
        parse_selection(std::env::var(SELECT_ENV).ok().as_deref())
            .map_err(|error| error.to_string())
    });
    parsed.clone().map_err(anyhow::Error::msg)
}

fn parse_selection(value: Option<&str>) -> Result<bool> {
    match value {
        Some("host") => Ok(false),
        None | Some("device") => Ok(true),
        Some(other) => bail!("{SELECT_ENV} must be host or device (found {other:?})"),
    }
}

pub(super) struct Model<'w, 'ctx> {
    target_owner: &'w ResidentWeights<'ctx>,
    native: &'w ResidentNativeMtp<'ctx>,
    target_norm: Norm<'w, 'ctx>,
    embedding: Embedding<'w, 'ctx>,
    hidden_norm: Norm<'w, 'ctx>,
    input_norm: Norm<'w, 'ctx>,
    post_attention_norm: Norm<'w, 'ctx>,
    final_norm: Norm<'w, 'ctx>,
    query_prepare: Preparation<'w, 'ctx>,
    key_prepare: Preparation<'w, 'ctx>,
    rope_cos: Buffer<'ctx>,
    rope_sin: Buffer<'ctx>,
    layout: Layout,
    capacity: usize,
    selector: Option<RefCell<Selector<'ctx>>>,
    /// Proposal-row to target-id map on the device (device token chain only);
    /// `native_mtp_proposal_token` reads it behind its record range check.
    device_map: Option<Buffer<'ctx>>,
    /// Slot the current `forward_chained` step writes; `None` outside one.
    chain: Cell<Option<device_tokens::ChainSlot>>,
}

/// Valid host token that `forward_chained` passes for row-count and range checks
/// while the embedding reads the real id from the previous slot.
const CHAINED_PLACEHOLDER: u32 = 0;

/// Routes one forward to a chain slot and clears the routes however it returns.
/// It is the only writer of both side channels: `Model::chain` (read by the
/// proposal step) and the embedding's device id route (read by the stem).
struct ChainRoutes<'m, 'w, 'ctx> {
    model: &'m Model<'w, 'ctx>,
}

impl<'m, 'w, 'ctx> ChainRoutes<'m, 'w, 'ctx> {
    fn set(
        model: &'m Model<'w, 'ctx>,
        slot: device_tokens::ChainSlot,
        device_ids: Option<u64>,
    ) -> Self {
        model.chain.set(Some(slot));
        model.embedding.set_device_ids(device_ids);
        Self { model }
    }
}

impl Drop for ChainRoutes<'_, '_, '_> {
    fn drop(&mut self) {
        self.model.chain.set(None);
        self.model.embedding.set_device_ids(None);
    }
}

/// Uploads RoPE cos/sin rows for positions `0..capacity` once, so each draft step
/// addresses its rows by byte offset instead of uploading fresh tables. Positions are
/// computed independently, so chunked construction is bit-identical to per-step tables.
fn rope_tables<'ctx>(
    context: &'ctx Context,
    rope: &TextRope,
    capacity: usize,
) -> Result<(Buffer<'ctx>, Buffer<'ctx>)> {
    ensure!(capacity > 0, "native MTP capacity must be positive");
    let bytes = capacity
        .checked_mul(ROPE_ROW_BYTES)
        .ok_or_else(|| anyhow::anyhow!("native RoPE table extent overflow"))?;
    let cos = Buffer::new(context, bytes)?;
    let sin = Buffer::new(context, bytes)?;
    let mut start = 0;
    while start < capacity {
        let rows = (capacity - start).min(2048);
        let tables = rope.tables(start, rows)?;
        let offset = start * ROPE_ROW_BYTES;
        cos.upload_at(offset, &encode_words(&tables.cos))?;
        sin.upload_at(offset, &encode_words(&tables.sin))?;
        start += rows;
    }
    Ok((cos, sin))
}

fn encode_words(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// BF16 bytes per position in each RoPE table (`ROTARY_DIM / 2` frequencies).
pub(super) const ROPE_ROW_BYTES: usize = ROTARY_DIM / 2 * 2;

pub(super) struct Output<'ctx> {
    pub(super) hidden: Buffer<'ctx>,
    pub(super) logits: Vec<u16>,
    pub(super) token: u32,
    pub(super) proposal_row: usize,
    pub(super) past: usize,
}

impl<'w, 'ctx> Model<'w, 'ctx> {
    pub(super) fn new(
        target_owner: &'w ResidentWeights<'ctx>,
        native: &'w ResidentNativeMtp<'ctx>,
        config: &DecoderConfig,
    ) -> Result<Self> {
        // The draft keeps its own BF16 KV cache in `ResidentState`; the target KV dtype
        // (BF16, or FP8 through the direct kernels) is enforced by the stream forward.
        checks::validate_model_config(config)?;
        ensure!(
            target_owner.belongs_to(native.context()),
            "target and native MTP weights belong to different CUDA contexts"
        );
        let views = native.views();
        let target_norm = Norm::new(target_owner, &config.final_norm, HIDDEN, EPSILON)?;
        let embedding = Embedding::from_native_mtp(
            target_owner,
            native,
            super::resident_embedding::NativeMtpEmbeddingConfig {
                table_name: &config.embedding_table,
                shape: [VOCABULARY, HIDDEN],
                epsilon: EPSILON,
            },
        )?;
        let hidden_norm =
            Norm::from_native_mtp(native.norm(&views.norms.hidden)?, HIDDEN, EPSILON)?;
        let input_norm = Norm::from_native_mtp(native.norm(&views.norms.input)?, HIDDEN, EPSILON)?;
        let post_attention_norm =
            Norm::from_native_mtp(native.norm(&views.norms.post_attention)?, HIDDEN, EPSILON)?;
        let final_norm =
            Norm::from_native_mtp(native.norm(&views.norms.final_norm)?, HIDDEN, EPSILON)?;
        let query_prepare = Preparation::from_native_mtp(
            native.norm(&views.norms.query)?,
            QUERY_HEADS,
            HEAD_WIDTH,
            ROTARY_DIM,
            true,
        )?;
        let key_prepare = Preparation::from_native_mtp(
            native.norm(&views.norms.key)?,
            KV_HEADS,
            HEAD_WIDTH,
            ROTARY_DIM,
            false,
        )?;
        selection::validate_views(views)?;
        let rope = TextRope::new(ROTARY_DIM, config.attention_shape.rope_theta)?;
        let (rope_cos, rope_sin) = rope_tables(native.context(), &rope, config.capacity)?;
        // Admit the teacher-row mode at construction so a bad value fails early.
        teacher_rows::mode()?;
        let selector = device_selection()?
            .then(|| Selector::new(native.context(), PROPOSAL_ROWS).map(RefCell::new))
            .transpose()?;
        let device_map = device_tokens::enabled()?
            .then(|| {
                device_tokens::upload_map(native.context(), |row| {
                    views.proposal_tokens.target_id(row).map(|id| id.value())
                })
            })
            .transpose()?;
        Ok(Self {
            target_owner,
            native,
            target_norm,
            embedding,
            hidden_norm,
            input_norm,
            post_attention_norm,
            final_norm,
            query_prepare,
            key_prepare,
            rope_cos,
            rope_sin,
            layout: resident_mtp::mtp_state_layout(config)?,
            capacity: config.capacity,
            selector,
            device_map,
            chain: Cell::new(None),
        })
    }

    /// Host proposal selection, so every forward returns its proposal logits.
    pub(super) fn with_host_selection(mut self) -> Self {
        self.selector = None;
        self
    }

    pub(super) fn target_hidden<'a>(
        &self,
        ctx: &'a Context,
        module: &Module<'_>,
        raw: &Buffer<'_>,
        rows: usize,
    ) -> Result<Buffer<'a>> {
        ensure!(
            self.target_owner.belongs_to(ctx) && module.belongs_to(ctx),
            "target hidden owner or module belongs to another CUDA context"
        );
        checks::validate_matrix(ctx, raw, rows, HIDDEN, "target hidden")?;
        self.target_norm.run(ctx, module, raw, rows)
    }

    /// Draft forward of `1..=MAX_ROWS` rows. One and five rows run one pass of the
    /// draft block; 2..=4 rows follow `MESH_SPECIALIZE_MTP_TEACHER_ROWS` (one batched
    /// pass by default, or serial per-row passes). Either way the output holds
    /// every row's hidden and the proposal of the last row.
    pub(super) fn forward<'a>(
        &self,
        ctx: &'a Context,
        module: &Module<'_>,
        tokens: &[u32],
        normalized_target_hidden: &Buffer<'_>,
        session: &mut resident_mtp::Session<'_>,
    ) -> Result<Output<'a>> {
        let rows =
            checks::validate_forward(self, ctx, module, tokens, normalized_target_hidden, session)?;
        // One context push for the whole forward; the per-launch, lookup and copy
        // wrappers inside join it instead of pushing and popping per driver call.
        let _current_context = ctx.activate()?;
        if (2..MAX_ROWS).contains(&rows) && teacher_rows::mode()? == teacher_rows::Mode::Serial {
            return execution::forward_serial(
                self,
                ctx,
                module,
                tokens,
                normalized_target_hidden,
                session,
            );
        }
        execution::forward_rows(self, ctx, module, tokens, normalized_target_hidden, session)
    }

    /// A per-round device token chain for `steps` M=1 draft steps, or `None` with
    /// `MESH_SPECIALIZE_MTP_DEVICE_TOKENS` off.
    pub(super) fn token_chain<'a>(
        &self,
        ctx: &'a Context,
        steps: usize,
    ) -> Result<Option<TokenChain<'a>>> {
        if !device_tokens::enabled()? {
            return Ok(None);
        }
        ensure!(
            self.selector.is_some() && self.device_map.is_some(),
            "MESH_SPECIALIZE_MTP_DEVICE_TOKENS=on requires device proposal selection"
        );
        TokenChain::new(ctx, steps).map(Some)
    }

    /// One M=1 draft step of a device token chain: the same forward as `forward`,
    /// but step 0 embeds `first_token` (the round's cached proposal) and step `k`
    /// embeds the id step `k - 1` left in its slot. The step's proposal stays in
    /// slot `step` until `read_chain`; returns the hidden row and the new `past`.
    pub(super) fn forward_chained<'a>(
        &self,
        ctx: &'a Context,
        module: &Module<'_>,
        normalized_target_hidden: &Buffer<'_>,
        session: &mut resident_mtp::Session<'_>,
        step: ChainStep<'_, '_>,
    ) -> Result<(Buffer<'a>, usize)> {
        let ChainStep {
            chain,
            step,
            first_token,
        } = step;
        ensure!(
            chain.belongs_to(ctx) && self.selector.is_some() && self.device_map.is_some(),
            "device token chain belongs to another context or lacks device selection"
        );
        let slot = chain.slot(step)?;
        let (token, device_ids) = match device_tokens::input_slot(step) {
            None => (first_token, None),
            Some(previous) => (CHAINED_PLACEHOLDER, Some(chain.slot(previous)?.id)),
        };
        let _routes = ChainRoutes::set(self, slot, device_ids);
        let output = self.forward(ctx, module, &[token], normalized_target_hidden, session)?;
        Ok((output.hidden, output.past))
    }

    /// The proposals of the first `steps` chain slots from one batched download,
    /// checked against the host proposal map and the vocabulary.
    pub(super) fn read_chain(&self, chain: &TokenChain<'_>, steps: usize) -> Result<Vec<u32>> {
        let bytes = chain.read(steps)?;
        let map = &self.native.views().proposal_tokens;
        device_tokens::decode_proposals(&bytes, steps, |row| {
            map.target_id(row).map(|id| id.value())
        })
    }

    /// Prefill rows whose proposal is discarded: same draft state as `forward`
    /// (1 or 5 rows use the same row kernels), without the proposal head.
    pub(super) fn forward_hidden<'a>(
        &self,
        ctx: &'a Context,
        module: &Module<'_>,
        tokens: &[u32],
        normalized_target_hidden: &Buffer<'_>,
        session: &mut resident_mtp::Session<'_>,
    ) -> Result<(Buffer<'a>, usize)> {
        let rows =
            checks::validate_forward(self, ctx, module, tokens, normalized_target_hidden, session)?;
        ensure!(
            rows == 1 || rows == MAX_ROWS,
            "hidden-only native MTP forward takes 1 or {MAX_ROWS} rows"
        );
        let _current_context = ctx.activate()?;
        execution::forward_hidden(self, ctx, module, tokens, normalized_target_hidden, session)
    }

    /// `target_hidden` for up to `MAX_WIDE_ROWS` rows in one norm launch.
    pub(super) fn target_hidden_wide<'a>(
        &self,
        ctx: &'a Context,
        module: &Module<'_>,
        raw: &Buffer<'_>,
        rows: usize,
    ) -> Result<Buffer<'a>> {
        ensure!(
            self.target_owner.belongs_to(ctx) && module.belongs_to(ctx),
            "target hidden owner or module belongs to another CUDA context"
        );
        checks::validate_wide_matrix(ctx, raw, rows, "wide target hidden")?;
        self.target_norm.run(ctx, module, raw, rows)
    }

    /// Hidden-only prefill of `1..=MAX_WIDE_ROWS` rows: same draft state layout as
    /// `forward_hidden`, with NInfer prompt attention and 5-row Q8 windows, so the
    /// arithmetic may differ from the 5-row path (draft proposals only).
    pub(super) fn forward_hidden_wide<'a>(
        &self,
        ctx: &'a Context,
        module: &Module<'_>,
        tokens: &[u32],
        normalized_target_hidden: &Buffer<'_>,
        session: &mut resident_mtp::Session<'_>,
    ) -> Result<(Buffer<'a>, usize)> {
        let hidden = normalized_target_hidden;
        let _current_context = ctx.activate()?;
        execution::forward_hidden_wide(self, ctx, module, tokens, hidden, session)
    }

    /// KV-only prefill of `1..=MAX_WIDE_ROWS` rows whose hidden output would be
    /// discarded: runs the wide stem, the K/V projections, key norm + RoPE and the
    /// K/V append only, leaving the same cache rows and cursor as
    /// `forward_hidden_wide` over the same input. Returns the new `past`.
    pub(super) fn forward_kv_wide(
        &self,
        ctx: &Context,
        module: &Module<'_>,
        tokens: &[u32],
        target_hidden: &Buffer<'_>,
        session: &mut resident_mtp::Session<'_>,
    ) -> Result<usize> {
        let _current_context = ctx.activate()?;
        execution::forward_kv_wide(self, ctx, module, tokens, target_hidden, session)
    }
}
