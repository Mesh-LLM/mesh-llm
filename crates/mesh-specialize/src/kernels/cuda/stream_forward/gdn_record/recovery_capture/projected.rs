use super::{Span, Width};
use anyhow::{Result, ensure};

pub(crate) struct Source {
    pub(crate) width: Width,
    pub(crate) arena: Span,
    pub(crate) projected: Span,
}

impl Source {
    pub(crate) fn validate(&self, observed: (u64, usize, bool)) -> Result<()> {
        let (address, rows, fused_conv) = observed;
        ensure!(
            !fused_conv,
            "capture rejects fused-M1 convolution: raw QKV is not written"
        );
        ensure!(
            Width::from_rows(rows)? == self.width,
            "projected capture rows differ"
        );
        ensure!(
            address == self.projected.start,
            "projected capture source address differs"
        );
        ensure!(
            self.projected.bytes == self.width.rows() * 20480,
            "projected capture extent differs"
        );
        ensure!(
            address.is_multiple_of(16),
            "unaligned projected capture source"
        );
        self.arena.contains(self.projected)
    }
}
