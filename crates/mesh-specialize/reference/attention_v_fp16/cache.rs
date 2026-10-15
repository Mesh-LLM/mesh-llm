//! Logical token-major append oracle. No CUDA launch or tile indexing is shared.

use anyhow::{Context as _, Result, ensure};

#[derive(Clone, Copy, Debug)]
pub struct AppendShape {
    pub rows: usize,
    pub kv_heads: usize,
    pub width: usize,
    pub past: usize,
    pub capacity: usize,
}

impl AppendShape {
    pub fn extents(self) -> Result<(usize, usize, usize)> {
        ensure!(
            (1..=2048).contains(&self.rows),
            "append rows outside 1..=2048"
        );
        ensure!(
            (1..=128).contains(&self.kv_heads),
            "append KV heads outside 1..=128"
        );
        ensure!(
            (2..=256).contains(&self.width),
            "append width outside 2..=256"
        );
        ensure!(
            (1..=262_144).contains(&self.capacity),
            "append capacity outside 1..=262144"
        );
        ensure!(
            self.past <= self.capacity && self.rows <= self.capacity - self.past,
            "append exceeds cache capacity"
        );
        let row_width = self.kv_heads * self.width;
        let count = self
            .rows
            .checked_mul(row_width)
            .context("append input extent overflow")?;
        let start = self
            .past
            .checked_mul(row_width)
            .context("append start overflow")?;
        let total = self
            .capacity
            .checked_mul(row_width)
            .context("append cache extent overflow")?;
        Ok((count, start, total))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheImage {
    pub keys_bf16: Vec<u16>,
    pub values_fp16: Vec<u16>,
}

/// Appends raw BF16 inputs, preserving every K bit and every untouched cache word.
pub fn append(shape: AppendShape, input: (&[u16], &[u16]), cache: &mut CacheImage) -> Result<()> {
    let (count, start, total) = shape.extents()?;
    ensure!(
        input.0.len() == count && input.1.len() == count,
        "append input extent mismatch"
    );
    ensure!(
        cache.keys_bf16.len() == total && cache.values_fp16.len() == total,
        "append cache extent mismatch"
    );
    cache.keys_bf16[start..start + count].copy_from_slice(input.0);
    for (destination, &source) in cache.values_fp16[start..start + count]
        .iter_mut()
        .zip(input.1)
    {
        *destination = super::bf16_to_fp16(source);
    }
    Ok(())
}
