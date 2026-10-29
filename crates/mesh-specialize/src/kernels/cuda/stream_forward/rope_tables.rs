use crate::{
    engine::rope::TextRope,
    kernels::{
        DecoderConfig,
        cuda::driver::{Buffer, Context},
    },
};
use anyhow::{Context as _, Result, ensure};
const ROPE_CHUNK_ROWS: usize = 2048;

/// BF16 cos/sin tables for every position up to the configured capacity.
pub(super) struct Rope<'ctx> {
    pub(super) buffer: Buffer<'ctx>,
    pub(super) positions: usize,
    half: usize,
}

impl<'ctx> Rope<'ctx> {
    /// Build `[cos | sin]` for positions `0..capacity` with the legacy host tables.
    pub(super) fn new(context: &'ctx Context, config: &DecoderConfig) -> Result<Self> {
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
        let buffer = Buffer::new_tagged(
            context,
            table_bytes * 2,
            crate::kernels::cuda::driver::Category::Arena,
        )?;
        buffer.upload_at(0, &cos)?;
        buffer.upload_at(table_bytes, &sin)?;
        Ok(Self {
            buffer,
            positions,
            half,
        })
    }

    pub(super) fn cos(&self, past: usize) -> Result<u64> {
        self.address(0, past)
    }

    pub(super) fn sin(&self, past: usize) -> Result<u64> {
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
