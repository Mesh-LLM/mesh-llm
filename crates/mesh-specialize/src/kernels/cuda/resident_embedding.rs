//! Resident encoded embedding lookup with the existing BF16 normalization boundary.

mod binding;
#[cfg(test)]
mod tests;

use self::binding::validate_shape;
use super::{
    driver::{Buffer, Context, Module},
    resident_native_mtp::ResidentNativeMtp,
    resident_norm::{Norm, Normalized},
    resident_weights::ResidentWeights,
};
use anyhow::{Context as _, Result, ensure};
use std::{cell::Cell, ffi::c_void};

pub(super) use binding::bind_table;

/// Host-token rows served by the persistent id buffers: the native MTP forward's
/// widest pass (the teacher's verify rows); wider calls (prefill) upload per call.
const HOST_ROWS: usize = 5;
const HOST_ID_BYTES: usize = HOST_ROWS * 4;

pub(super) struct Embedding<'w, 'ctx> {
    owner: &'w ResidentWeights<'ctx>,
    table: u64,
    scale: Option<u64>,
    norm: Norm<'w, 'ctx>,
    vocabulary: usize,
    width: usize,
    epsilon: f32,
    /// Persistent identity row map (native MTP only); replaces per-call gather ids.
    identity: Option<u64>,
    /// One-row token id already on the device (native MTP device token chain);
    /// while set, `run` embeds it instead of uploading its host token.
    device_ids: Cell<Option<u64>>,
    /// Persistent upload target for up to `HOST_ROWS` host token ids.
    host_ids: Buffer<'ctx>,
    /// Persistent `0..HOST_ROWS` row map for the FP8 gather when no identity map
    /// is bound; written once at construction and never rewritten.
    row_map: Option<Buffer<'ctx>>,
}

pub(super) struct NativeMtpEmbeddingConfig<'view> {
    pub(super) table_name: &'view str,
    pub(super) shape: [usize; 2],
    pub(super) epsilon: f32,
}

impl<'w, 'ctx> Embedding<'w, 'ctx> {
    pub(super) fn new(
        owner: &'w ResidentWeights<'ctx>,
        table_name: &str,
        norm_name: &str,
        shape: [usize; 2],
        epsilon: f32,
    ) -> Result<Self> {
        let [vocabulary, width] = shape;
        validate_shape(vocabulary, width, epsilon)?;
        let (table, scale) = bind_table(owner, table_name, vocabulary, width)?;
        let norm = Norm::new(owner, norm_name, width, epsilon)?;
        let row_map = scale.map(|_| sequential_row_map(owner)).transpose()?;
        Ok(Self {
            owner,
            table,
            scale,
            norm,
            vocabulary,
            width,
            epsilon,
            identity: None,
            device_ids: Cell::new(None),
            host_ids: Buffer::new(owner.context(), HOST_ID_BYTES)?,
            row_map,
        })
    }

    /// Use the canonical target table and saved native-MTP embedding gamma.
    /// Both owners must outlive this embedding; FP8 rows are gathered to BF16 first.
    pub(super) fn from_native_mtp(
        owner: &'w ResidentWeights<'ctx>,
        native_mtp: &'w ResidentNativeMtp<'ctx>,
        config: NativeMtpEmbeddingConfig<'_>,
    ) -> Result<Self> {
        let binding = native_mtp.embedding_norm()?;
        let [vocabulary, width] = config.shape;
        validate_shape(vocabulary, width, config.epsilon)?;
        ensure!(
            owner.belongs_to(native_mtp.context()),
            "canonical embedding and native MTP norms belong to different contexts"
        );
        let (table, scale) = bind_table(owner, config.table_name, vocabulary, width)?;
        let norm = Norm::from_native_mtp(binding, width, config.epsilon)?;
        let identity = Some(native_mtp.identity_row_map().pointer());
        Ok(Self {
            owner,
            table,
            scale,
            norm,
            vocabulary,
            width,
            epsilon: config.epsilon,
            identity,
            device_ids: Cell::new(None),
            host_ids: Buffer::new(owner.context(), HOST_ID_BYTES)?,
            row_map: None,
        })
    }

    /// Lookup token rows and run the resident fused BF16 embedding/norm kernel.
    pub(super) fn run<'a>(
        &self,
        context: &'a Context,
        module: &Module<'_>,
        tokens: &[u32],
    ) -> Result<Normalized<'a>> {
        ensure!(
            self.owner.belongs_to(context) && self.norm.belongs_to(context),
            "resident embedding belongs to another context"
        );
        ensure!(
            module.belongs_to(context),
            "resident embedding module belongs to another context"
        );
        let (_count, bf16_bytes, fp32_bytes, id_bytes) = output_extents(tokens.len(), self.width)?;
        let ids = match self.device_ids.get() {
            // `native_mtp_proposal_token` wrote either a validated proposal-map
            // entry or its in-vocabulary placeholder (rejected record); the host
            // checks the slot after the round's batched readback.
            Some(pointer) => {
                ensure!(tokens.len() == 1, "device token ids embed one row");
                DeviceIds::Borrowed(pointer)
            }
            None => {
                validate_tokens(self.vocabulary, tokens)?;
                if tokens.len() <= HOST_ROWS {
                    // The synchronous pageable upload drains the legacy stream first,
                    // so the previous call's kernels (the only readers of this
                    // buffer, all on that stream) finish before it is overwritten.
                    let (bytes, length) = pack_tokens(tokens)?;
                    self.host_ids.upload(&bytes[..length])?;
                    DeviceIds::Borrowed(self.host_ids.pointer())
                } else {
                    let ids = Buffer::new(context, id_bytes)?;
                    ids.upload(&token_bytes(tokens, id_bytes)?)?;
                    DeviceIds::Owned(ids)
                }
            }
        };
        let residual = Buffer::new(context, bf16_bytes)?;
        let normalized = Buffer::new(context, bf16_bytes)?;
        let control = self.norm.entry(tokens.len(), false)?;
        let compact = tokens.len() == 1
            && control == "mtp_embedding_norm_wide"
            && super::native_draft_graph::packed_small_ops();
        let (entry, unrounded) = if compact {
            ("mtp_small_embedding_norm", None)
        } else {
            (control, Some(Buffer::new(context, fp32_bytes)?))
        };

        let gathered = self.gather(context, module, ids.pointer(), tokens.len(), bf16_bytes)?;
        let (table, row_ids) = gathered
            .as_ref()
            .map_or((self.table, ids.pointer()), |(table, ids)| {
                (table.pointer(), ids.pointer())
            });
        let mut pointers = [
            table,
            row_ids,
            self.norm.weight_pointer(),
            residual.pointer(),
            normalized.pointer(),
            unrounded.as_ref().map_or(0, Buffer::pointer),
        ];
        let mut width = u32::try_from(self.width).context("embedding width does not fit u32")?;
        let mut epsilon = self.epsilon;
        let [p0, p1, p2, p3, p4, p5] = &mut pointers;
        let mut args: [*mut c_void; 8] = [
            (p0 as *mut u64).cast(),
            (p1 as *mut u64).cast(),
            (p2 as *mut u64).cast(),
            (p3 as *mut u64).cast(),
            (p4 as *mut u64).cast(),
            (p5 as *mut u64).cast(),
            (&mut width as *mut u32).cast(),
            (&mut epsilon as *mut f32).cast(),
        ];
        // SAFETY: Arguments follow embedding_norm_bf16's six-pointer ABI. Host
        // tokens are checked here; a device id is a validated proposal-map entry
        // or placeholder 0, both below the vocabulary (`native_mtp_proposal_token`
        // range-checks the record row before it reads the map). All allocations
        // have at least the extents read, and resident weights, module, the
        // persistent id buffers and temporaries belong to this context and live
        // through sync (or stay parked in the pool, reused in legacy-stream order;
        // the persistent host ids are rewritten only by a legacy-ordered upload).
        unsafe {
            module.function(entry)?.launch(
                [u32::try_from(tokens.len())?, 1, 1],
                [256, 1, 1],
                0,
                &mut args,
            )?;
        }
        context.synchronize_unless_pooled()?;
        drop(ids);
        drop(unrounded);
        Ok(Normalized {
            residual,
            normalized,
        })
    }

    pub(super) fn belongs_to(&self, context: &Context) -> bool {
        self.owner.belongs_to(context) && self.norm.belongs_to(context)
    }

    /// Route the next `run` calls to a one-row device token id (`None` restores
    /// host tokens). The caller clears it when its forward returns.
    pub(super) fn set_device_ids(&self, pointer: Option<u64>) {
        self.device_ids.set(pointer);
    }

    /// Dequantize only requested rows, retaining temporaries through the norm launch.
    fn gather<'a>(
        &self,
        context: &'a Context,
        module: &Module<'_>,
        tokens: u64,
        rows: usize,
        bytes: usize,
    ) -> Result<Option<(Buffer<'a>, DeviceIds<'a>)>> {
        let Some(scale) = self.scale else {
            return Ok(None);
        };
        let output = Buffer::new(context, bytes)?;
        let ids = match (self.identity, &self.row_map) {
            (Some(pointer), _) => DeviceIds::Borrowed(pointer),
            (None, Some(row_map)) if rows <= HOST_ROWS => DeviceIds::Borrowed(row_map.pointer()),
            (None, _) => {
                let ids = Buffer::new(context, rows * 4)?;
                let sequential: Vec<u32> = (0..u32::try_from(rows)?).collect();
                ids.upload(&token_bytes(&sequential, rows * 4)?)?;
                DeviceIds::Owned(ids)
            }
        };
        let mut pointers = [self.table, scale, tokens, output.pointer()];
        let mut width = u32::try_from(self.width)?;
        let [p0, p1, p2, p3] = &mut pointers;
        let mut args: [*mut c_void; 5] = [
            (p0 as *mut u64).cast(),
            (p1 as *mut u64).cast(),
            (p2 as *mut u64).cast(),
            (p3 as *mut u64).cast(),
            (&mut width as *mut u32).cast(),
        ];
        let (entry, grid, block) = if self.identity.is_some()
            && rows == 1
            && width == 5120
            && super::native_draft_graph::packed_small_ops()
        {
            ("mtp_small_embedding", 10, 128)
        } else {
            ("fp8_embedding_gather", u32::try_from(rows)?, 256)
        };
        // SAFETY: Constructor verified the encoded table/scale extents; run checked
        // host token IDs and contexts, and device ids are validated proposal-map
        // entries or placeholder 0. Output is rows*width BF16, not a vocabulary table.
        unsafe {
            module
                .function(entry)?
                .launch([grid, 1, 1], [block, 1, 1], 0, &mut args)?;
        }
        context.synchronize_unless_pooled()?;
        Ok(Some((output, ids)))
    }
}

/// Upload `0..HOST_ROWS` once into a persistent row map for the FP8 gather.
fn sequential_row_map<'ctx>(owner: &ResidentWeights<'ctx>) -> Result<Buffer<'ctx>> {
    let sequential: [u32; HOST_ROWS] = std::array::from_fn(|row| row as u32);
    let (bytes, length) = pack_tokens(&sequential)?;
    let row_map = Buffer::new(owner.context(), HOST_ID_BYTES)?;
    row_map.upload(&bytes[..length])?;
    Ok(row_map)
}

/// Device row ids: borrowed (persistent identity or row map, persistent host
/// ids, or a device token chain slot) or a per-call upload kept live through
/// the launch.
enum DeviceIds<'a> {
    Borrowed(u64),
    Owned(Buffer<'a>),
}

impl DeviceIds<'_> {
    fn pointer(&self) -> u64 {
        match self {
            Self::Borrowed(pointer) => *pointer,
            Self::Owned(ids) => ids.pointer(),
        }
    }
}

fn validate_tokens(vocabulary: usize, tokens: &[u32]) -> Result<()> {
    ensure!(
        (1..=2048).contains(&tokens.len()),
        "embedding token count is out of range"
    );
    let vocabulary = u64::try_from(vocabulary).context("embedding vocabulary does not fit u64")?;
    ensure!(
        tokens.iter().all(|&token| u64::from(token) < vocabulary),
        "embedding token is out of vocabulary range"
    );
    Ok(())
}

fn output_extents(rows: usize, width: usize) -> Result<(usize, usize, usize, usize)> {
    ensure!(
        (1..=2048).contains(&rows),
        "embedding token count is out of range"
    );
    ensure!(
        (1..=32768).contains(&width),
        "embedding width is out of range"
    );
    let count = rows
        .checked_mul(width)
        .context("embedding output element count overflows usize")?;
    let bf16_bytes = count
        .checked_mul(2)
        .context("embedding BF16 output extent overflows usize")?;
    let fp32_bytes = count
        .checked_mul(4)
        .context("embedding FP32 output extent overflows usize")?;
    let id_bytes = rows
        .checked_mul(4)
        .context("embedding token byte extent overflows usize")?;
    Ok((count, bf16_bytes, fp32_bytes, id_bytes))
}

/// Pack `1..=HOST_ROWS` token ids little-endian into a fixed array; returns the
/// array and the number of leading bytes that carry ids.
fn pack_tokens(tokens: &[u32]) -> Result<([u8; HOST_ID_BYTES], usize)> {
    ensure!(
        (1..=HOST_ROWS).contains(&tokens.len()),
        "packed embedding token count is out of range"
    );
    let mut bytes = [0_u8; HOST_ID_BYTES];
    for (slot, token) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(tokens) {
        slot.copy_from_slice(&token.to_le_bytes());
    }
    Ok((bytes, tokens.len() * 4))
}

fn token_bytes(tokens: &[u32], expected_bytes: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(expected_bytes);
    for token in tokens {
        bytes.extend_from_slice(&token.to_le_bytes());
    }
    ensure!(
        bytes.len() == expected_bytes,
        "embedding token byte extent mismatch"
    );
    Ok(bytes)
}
