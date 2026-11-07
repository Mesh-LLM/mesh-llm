//! Ordinary-arithmetic canonical convolution record publication.
use super::{GdnRecord, Mode};
use crate::kernels::cuda::stream_forward::{ops::Enqueue, program::GdnSlots, weights::GdnWeights};
use anyhow::Result;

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
        if e.canonical_gdn_input(rows) {
            self.conv_canonical(e, w, g, record.0, history, rows)
        } else {
            self.conv_selected(e, w, g, record, history, rows)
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
        let a = self.addrs(ordinal)?;
        self.mode.set(Mode::Fused);
        e.canonical_conv(
            [g.qkv.raw, w.conv, history, a.pre_history, a.qkv, g.conv[1]],
            rows,
            self.dims.channels(),
            true,
        )
    }
}
