//! A16 NVFP4 decode MLP down projection: the BF16 SwiGLU activation feeds
//! `nvfp4_a16_linear_add_decode_k17408` directly, which adds the BF16 residual in FP32
//! and rounds once. It replaces the activation quantize, the exact GEMV, and the
//! separate residual add (three launches) with one. Default where admitted;
//! `MESH_SPECIALIZE_NVFP4_DOWN_DECODE=off` restores the quantized path. The kernel handle is resolved once at
//! executor construction, and the launch uses only fixed arena and weight pointers, so
//! it is safe to capture in the decode graph.

use super::{
    ops::{Args, Enqueue, to_u32},
    weights::{Arithmetic, ProjectionWeights},
};
use anyhow::Result;

/// Eight warps per CTA, two output rows per warp.
const ROWS_PER_CTA: usize = 16;
const THREADS: u32 = 256;

impl Enqueue<'_, '_, '_, '_> {
    /// Launch the fused down projection writing `out = residual + down(input)` when the
    /// schedule admits this forward and report whether it did. Arguments are
    /// `(input, codes, scales, residual, out, n, inverse weight divisor)`.
    pub(super) fn nvfp4_linear_add_decode(
        &self,
        w: &ProjectionWeights,
        input: u64,
        [residual, out]: [u64; 2],
        rows: usize,
    ) -> Result<bool> {
        if self.canonical {
            return self.canonical_down(w, input, [residual, out], rows);
        }
        let Arithmetic::Nvfp4 {
            inverse_weight_divisor,
            ..
        } = w.arithmetic
        else {
            return Ok(false);
        };
        // Kernel contract: 16-byte activation, 8-byte code plane, 4-byte scale plane,
        // 2-byte BF16 residual and output. Anything else keeps the separate path.
        let aligned = input.is_multiple_of(16)
            && w.weight.is_multiple_of(8)
            && w.scale.is_multiple_of(4)
            && residual.is_multiple_of(2)
            && out.is_multiple_of(2);
        if !aligned {
            return Ok(false);
        }
        let Some(function) = self.kernels.nvfp4_down_decode(rows, w.width, w.channels)? else {
            return Ok(false);
        };
        let args = Args::new()
            .ptrs(&[input, w.weight, w.scale, residual, out])
            .u32(to_u32(w.channels)?)
            .f32(inverse_weight_divisor);
        let grid = [to_u32(w.channels / ROWS_PER_CTA)?, 1, 1];
        self.launch(function, grid, [THREADS, 1, 1], args)?;
        Ok(true)
    }
}
