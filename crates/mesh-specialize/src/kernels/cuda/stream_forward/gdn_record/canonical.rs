//! Ordinary-arithmetic canonical convolution record publication.
use super::{GdnRecord, Mode};
use crate::kernels::cuda::stream_forward::{
    ops::{Args, Enqueue, to_u32},
    program::GdnSlots,
    weights::GdnWeights,
};
use anyhow::{Context as _, Result};

impl GdnRecord<'_, '_> {
    pub(in crate::kernels::cuda::stream_forward) fn conv_for_forward(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        w: &GdnWeights,
        g: &GdnSlots,
        record: (usize, Mode),
        history: u64,
        rows: usize,
    ) -> Result<()> {
        if e.canonical {
            self.conv_canonical(e, w, g, record.0, history, rows)
        } else {
            self.conv_v2(
                e,
                record.0,
                [g.qkv.values, w.conv, history, g.conv[1]],
                rows,
            )
        }
    }

    pub(in crate::kernels::cuda::stream_forward) fn conv_canonical(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        w: &GdnWeights,
        g: &GdnSlots,
        ordinal: usize,
        history: u64,
        rows: usize,
    ) -> Result<()> {
        let function = &e
            .kernels
            .canonical
            .as_ref()
            .context("canonical GDN handle missing")?
            .conv;
        let a = self.addrs(ordinal)?;
        self.mode.set(Mode::Fused);
        e.launch(
            function,
            [to_u32(self.dims.channels().div_ceil(64))?, 1, 1],
            [64, 1, 1],
            Args::new()
                .ptrs(&[
                    g.qkv.raw,
                    w.conv,
                    history,
                    a.pre_history,
                    a.qkv,
                    g.conv[1],
                    0,
                    0,
                ])
                .u32(to_u32(rows)?)
                .u32(to_u32(self.dims.channels())?),
        )
    }
}
