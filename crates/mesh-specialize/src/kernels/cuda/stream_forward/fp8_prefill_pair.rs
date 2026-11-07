//! Two TMA FP8 A8 prefill projections that share one quantized activation in a single
//! launch (`MESH_SPECIALIZE_FP8_PREFILL_PAIR=on`): GDN `qkv`+`z` and attention `k`+`v`.
//!
//! NInfer d44ab584 writes these through segmented outputs of one A8 MMA launch; here the
//! weights stay separate byte ranges, so `fp8_a8_prefill_tma_mxf8_pair` walks both in one
//! grid with the single-matrix tile, K order and epilogue (bit-identical outputs). With
//! `MESH_SPECIALIZE_FP8_PREFILL_LARGE=t128r256`, large chunks whose widths fill 256-row tiles
//! take `fp8_a8_prefill_tma_mxf8_t128r256_pair` instead. The triple has only the default tile
//! and declines such chunks (`Fp8Tma::triple_tile`), since the large tile is not bit-identical.

use super::{
    fp8_prefill_tma::Tile,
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
        matrices: [(&ProjectionWeights, &ProjectionSlots); 2],
        input: u64,
        rows: usize,
        quantized: Option<[u64; 2]>,
    ) -> Result<bool> {
        let channels = [matrices[0].0.channels, matrices[1].0.channels];
        let Some(tile) = self.fp8_tma.and_then(|tma| tma.pair_tile(rows, channels)) else {
            return Ok(false);
        };
        self.fp8_prefill_group(tile, &matrices, input, rows, quantized)
    }

    /// Three-matrix variant for attention Q|gate, K and V
    /// (`MESH_SPECIALIZE_FP8_PREFILL_TRIPLE=on`).
    pub(super) fn fp8_prefill_triple(
        &self,
        matrices: [(&ProjectionWeights, &ProjectionSlots); 3],
        input: u64,
        rows: usize,
        quantized: Option<[u64; 2]>,
    ) -> Result<bool> {
        let channels = matrices.map(|(w, _)| w.channels);
        let Some(tile) = self.fp8_tma.and_then(|tma| tma.triple_tile(rows, channels)) else {
            return Ok(false);
        };
        self.fp8_prefill_group(tile, &matrices, input, rows, quantized)
    }

    fn fp8_prefill_group(
        &self,
        tile: Tile<'_, '_, '_>,
        matrices: &[(&ProjectionWeights, &ProjectionSlots)],
        input: u64,
        rows: usize,
        quantized: Option<[u64; 2]>,
    ) -> Result<bool> {
        let Some(tma) = self.fp8_tma else {
            return Ok(false);
        };
        let (w0, s0) = matrices[0];
        if rows < MIN_ROWS
            || matrices.iter().any(|(w, _)| {
                !matches!(w.arithmetic, Arithmetic::Fp8)
                    || w.width != w0.width
                    || !w.channels.is_multiple_of(tile.rows)
            })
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
        if !matrices.iter().all(|(w, s)| admitted(w, s)) {
            return Ok(false);
        }
        if quantized.is_none() {
            self.launch(
                self.fp8_quantizer(w0.width),
                [to_u32(rows)?, 1, 1],
                [256, 1, 1],
                Args::new()
                    .ptrs(&[input, codes, scales])
                    .u32(to_u32(w0.width)?),
            )?;
        }
        let raw = |s: &ProjectionSlots| if tma.raw { s.raw } else { 0 };
        if self.fp8_tail(
            tma,
            tile,
            super::fp8_gemm_tail::Projection {
                matrices,
                input: [codes, scales],
                rows,
            },
        )? {
            return Ok(true);
        }
        let mut args = Args::new()
            .ptr(scales)
            .u32(to_u32(rows)?)
            .u32(to_u32(w0.width)?)
            .ptr(tma.map(codes, rows, w0.width, to_u32(tile.tokens)?)?);
        for (w, s) in matrices {
            args = args
                .ptrs(&[w.scale, s.values, raw(s)])
                .u32(to_u32(w.channels)?)
                .ptr(tma.map(w.weight, w.channels, w.width, to_u32(tile.rows)?)?);
        }
        let channels: usize = matrices.iter().map(|(w, _)| w.channels).sum();
        let grid = [to_u32(tile.tiles(rows, channels))?, 1, 1];
        self.launch_shared(
            tile.function,
            [grid, [tile.threads, 1, 1]],
            tile.shared,
            args,
        )?;
        Ok(true)
    }
}
