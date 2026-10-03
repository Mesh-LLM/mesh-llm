//! Opt-in A16 FP8 decode projection: the BF16 activation feeds the existing
//! `fp8_a16_decode` kernel directly, with no activation quantize launch.

use super::{
    ops::{Args, Enqueue, to_u32},
    program::ProjectionSlots,
    weights::ProjectionWeights,
};
use anyhow::Result;

const WARPS_PER_BLOCK: usize = 4;
const THREADS: u32 = 128;

impl Enqueue<'_, '_, '_, '_> {
    /// Launch `fp8_a16_decode` when the A16 schedule admits this projection and
    /// report whether it did. Mirrors the resident A16 launch: arguments
    /// `(input, weight, weight_scale, out, unrounded, n, k)`, one output
    /// channel per warp, four warps per block.
    pub(super) fn fp8_a16_projection(
        &self,
        w: &ProjectionWeights,
        input: u64,
        s: &ProjectionSlots,
        rows: usize,
    ) -> Result<bool> {
        let Some(function) = self.kernels.fp8_a16(rows, w.width, w.channels)? else {
            return Ok(false);
        };
        let args = Args::new()
            .ptrs(&[input, w.weight, w.scale, s.values, s.raw])
            .u32(to_u32(w.channels)?)
            .u32(to_u32(w.width)?);
        let grid = [to_u32(w.channels.div_ceil(WARPS_PER_BLOCK))?, 1, 1];
        self.launch(function, grid, [THREADS, 1, 1], args)?;
        Ok(true)
    }
}
