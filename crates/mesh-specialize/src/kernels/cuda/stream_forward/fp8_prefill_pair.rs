//! Two TMA FP8 A8 prefill projections that share one quantized activation in a single
//! launch (`MESH_SPECIALIZE_FP8_PREFILL_PAIR=on`): GDN `qkv`+`z` and attention `k`+`v`.
//!
//! NInfer d44ab584 writes these through segmented outputs of one A8 MMA launch; here the
//! weights stay separate byte ranges, so `fp8_a8_prefill_tma_mxf8_pair` walks both in one
//! grid with the single-matrix tile, K order and epilogue (bit-identical outputs).

use super::{
    ops::{Args, Enqueue, to_u32},
    program::ProjectionSlots,
    weights::{Arithmetic, ProjectionWeights},
};
use anyhow::Result;

/// Smallest row count the A8 prefill route admits; smaller forwards use verify/decode kernels.
const MIN_ROWS: usize = 9;

impl Enqueue<'_, '_, '_, '_> {
    /// Launches both projections in one grid when the pair route applies; `false` leaves
    /// them to the separate path. `quantized` is the shared FP8 input when already prepared.
    pub(super) fn fp8_prefill_pair(
        &self,
        [(w0, s0), (w1, s1)]: [(&ProjectionWeights, &ProjectionSlots); 2],
        input: u64,
        rows: usize,
        quantized: Option<[u64; 2]>,
    ) -> Result<bool> {
        let Some(tma) = self.fp8_tma else {
            return Ok(false);
        };
        let Some(pair) = &tma.pair else {
            return Ok(false);
        };
        if rows < MIN_ROWS
            || !matches!(w0.arithmetic, Arithmetic::Fp8)
            || !matches!(w1.arithmetic, Arithmetic::Fp8)
            || w0.width != w1.width
            || !w0.channels.is_multiple_of(tma.rows)
            || !w1.channels.is_multiple_of(tma.rows)
        {
            return Ok(false);
        }
        let [codes, scales] = match quantized {
            Some(shared) => shared,
            None => [s0.codes, s0.scales],
        };
        let admitted = |w: &ProjectionWeights, s: &ProjectionSlots| {
            self.kernels
                .fp8_a8_prefill([rows, w.channels, w.width], [codes, w.weight, s.values])
                .is_some()
        };
        if !admitted(w0, s0) || !admitted(w1, s1) {
            return Ok(false);
        }
        if quantized.is_none() {
            self.launch(
                &self.kernels.fp8_quantize,
                [to_u32(rows)?, 1, 1],
                [256, 1, 1],
                Args::new()
                    .ptrs(&[input, codes, scales])
                    .u32(to_u32(w0.width)?),
            )?;
        }
        let raw = |s: &ProjectionSlots| if tma.raw { s.raw } else { 0 };
        let mut args = Args::new()
            .ptr(scales)
            .u32(to_u32(rows)?)
            .u32(to_u32(w0.width)?)
            .ptr(tma.map(codes, rows, w0.width, to_u32(tma.tokens)?)?);
        for (w, s) in [(w0, s0), (w1, s1)] {
            args = args
                .ptrs(&[w.scale, s.values, raw(s)])
                .u32(to_u32(w.channels)?)
                .ptr(tma.map(w.weight, w.channels, w.width, to_u32(tma.rows)?)?);
        }
        let tiles = (w0.channels + w1.channels) / tma.rows * rows.div_ceil(tma.tokens);
        let grid = [to_u32(tiles)?, 1, 1];
        self.launch_shared(pair, [grid, [tma.threads, 1, 1]], tma.shared, args)?;
        Ok(true)
    }
}
