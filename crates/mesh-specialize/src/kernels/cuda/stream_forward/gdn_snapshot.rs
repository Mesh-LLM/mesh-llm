//! In-place GDN state snapshot for speculative rejection.
//!
//! A verify forward advances every GDN recurrence and convolution history by all
//! of its rows, and neither can be truncated afterwards. Attention K/V needs no
//! copy: rows past the rewound cursor are never read and are overwritten by the
//! replay. One device allocation holds every `{prefix}.gdn.recurrent` and
//! `{prefix}.gdn.history` region and is reused across capture/restore cycles.
//! Copies run on the legacy stream, which the nonblocking forward stream does
//! not order against, so capture and restore end with a context synchronize.

use crate::kernels::cuda::{
    driver::{Buffer, Context},
    resident_model::Session,
};
use anyhow::{Context as _, Result, ensure};

/// One saved region: its name and its byte range inside the snapshot buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry {
    name: String,
    offset: usize,
    bytes: usize,
}

pub(super) struct GdnSnapshot<'ctx> {
    buffer: Buffer<'ctx>,
    entries: Vec<Entry>,
    captured: bool,
}

impl<'ctx> GdnSnapshot<'ctx> {
    /// Allocate room for every GDN region of `session`'s layout.
    pub(super) fn new(context: &'ctx Context, session: &Session<'_>) -> Result<Self> {
        let entries = plan(
            session
                .state
                .layout()
                .regions
                .iter()
                .map(|region| (region.name.as_str(), region.length)),
        )?;
        let total = entries.last().map_or(0, |entry| entry.offset + entry.bytes);
        Ok(Self {
            buffer: Buffer::new(context, total)?,
            entries,
            captured: false,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.buffer.len()
    }

    pub(super) fn regions(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|entry| entry.name.as_str())
    }

    /// Copy every GDN region of `session` into the snapshot.
    pub(super) fn capture(&mut self, session: &Session<'_>) -> Result<()> {
        self.captured = false;
        for entry in &self.entries {
            session.state.copy_region_to(
                &entry.name,
                0,
                &self.buffer,
                entry.offset,
                entry.bytes,
            )?;
        }
        self.buffer.context().synchronize()?;
        self.captured = true;
        Ok(())
    }

    /// Write the captured GDN regions back into `session`.
    pub(super) fn restore(&self, session: &mut Session<'_>) -> Result<()> {
        ensure!(self.captured, "GDN snapshot restore requires a capture");
        for entry in &self.entries {
            session.state.copy_region_from_at(
                &entry.name,
                0,
                &self.buffer,
                entry.offset,
                entry.bytes,
            )?;
        }
        self.buffer.context().synchronize()
    }
}

fn is_gdn_region(name: &str) -> bool {
    name.ends_with(".gdn.recurrent") || name.ends_with(".gdn.history")
}

/// Pack GDN regions in layout order at 256-byte aligned offsets.
fn plan<'a>(regions: impl Iterator<Item = (&'a str, u64)>) -> Result<Vec<Entry>> {
    let mut entries = Vec::new();
    let mut offset = 0_usize;
    for (name, length) in regions.filter(|(name, _)| is_gdn_region(name)) {
        let bytes = usize::try_from(length).context("GDN region length does not fit usize")?;
        entries.push(Entry {
            name: name.to_owned(),
            offset,
            bytes,
        });
        offset = offset
            .checked_add(bytes)
            .and_then(|end| end.checked_next_multiple_of(256))
            .context("GDN snapshot extent overflows usize")?;
    }
    ensure!(!entries.is_empty(), "state layout has no GDN regions");
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::{Entry, plan};

    #[test]
    fn plan_keeps_only_gdn_regions_at_aligned_offsets() {
        let entries = plan(
            [
                ("layers.00.gdn.history", 100),
                ("layers.00.gdn.recurrent", 512),
                ("layers.03.attention.k", 4096),
                ("layers.04.gdn.history", 100),
            ]
            .into_iter(),
        )
        .unwrap();
        let expected = [
            ("layers.00.gdn.history", 0, 100),
            ("layers.00.gdn.recurrent", 256, 512),
            ("layers.04.gdn.history", 768, 100),
        ]
        .map(|(name, offset, bytes)| Entry {
            name: name.to_owned(),
            offset,
            bytes,
        });
        assert_eq!(entries, expected);
    }

    #[test]
    fn plan_rejects_layouts_without_gdn_state() {
        assert!(plan([("layers.03.attention.k", 4096)].into_iter()).is_err());
    }
}
