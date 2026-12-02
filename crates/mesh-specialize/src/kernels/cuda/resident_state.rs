//! Canonical persistent model state with dense or demand-backed target storage.

mod backing;
mod diagnostic_rewind;
mod gdn_banks;

pub(super) use diagnostic_rewind::DiagnosticRewind;

use super::driver::{Attribution, Buffer, Category, Context};
use crate::engine::layout::Layout;
use crate::kernels::{
    kv_dtype,
    kv_v_format::{CacheAccess, SessionVFormat},
    session_zero::{self, Mode as ZeroMode},
};
use anyhow::{Context as _, Result, ensure};
use backing::{Backing, frontier_ranges};
use serde_json::{Value, json};

const TRANSFER_CHUNK_BYTES: usize = 1024 * 1024;

pub(super) struct ResidentState<'ctx> {
    arena: Backing<'ctx>,
    layout: Layout,
    v_format: SessionVFormat,
    gdn_banks: Option<gdn_banks::Banks<'ctx>>,
    // Diagnostic owner witness: weak references observe that this state was dropped.
    lifetime: std::rc::Rc<()>,
}

impl<'ctx> ResidentState<'ctx> {
    pub(super) fn new(ctx: &'ctx Context, layout: &Layout) -> Result<Self> {
        // Under `MESH_SPECIALIZE_KV_V_FP16=on` a target state is the stream FP16-V contract.
        let format = SessionVFormat::target(kv_dtype::current()?)?;
        Self::new_with_format(ctx, layout, format)
    }

    pub(super) fn new_with_format(
        ctx: &'ctx Context,
        layout: &Layout,
        v_format: SessionVFormat,
    ) -> Result<Self> {
        let canonical = canonical_layout(layout)?;
        let arena = Backing::new(ctx, &canonical, session_zero::from_env()?)?;
        Ok(Self {
            arena,
            layout: canonical,
            v_format,
            gdn_banks: None,
            lifetime: std::rc::Rc::new(()),
        })
    }

    /// Whole-arena zero state for diagnostics that read every byte (residency
    /// `verify_zero`, unused-tail checks). Independent of the process default,
    /// whose `selective` mode leaves unexposed KV rows uninitialized.
    pub(super) fn new_whole_zero(ctx: &'ctx Context, layout: &Layout) -> Result<Self> {
        let v_format = SessionVFormat::target(kv_dtype::current()?)?;
        let canonical = canonical_layout(layout)?;
        let arena = Backing::new(ctx, &canonical, ZeroMode::Device)?;
        Ok(Self {
            arena,
            layout: canonical,
            v_format,
            gdn_banks: None,
            lifetime: std::rc::Rc::new(()),
        })
    }

    pub(super) fn v_format(&self) -> &SessionVFormat {
        &self.v_format
    }

    /// Checkpoint-only allocation. The caller must restore every defined GDN
    /// range and active KV row, then synchronize before publishing a cursor.
    /// Unused KV capacity remains write-before-read, as in selective zero mode.
    pub(super) fn for_prefix_restore(
        ctx: &'ctx Context,
        layout: &Layout,
        v_format: SessionVFormat,
    ) -> Result<Self> {
        let canonical = canonical_layout(layout)?;
        let arena = Backing::for_restore(ctx, &canonical, session_zero::from_env()?)?;
        Ok(Self {
            arena,
            layout: canonical,
            v_format,
            gdn_banks: None,
            lifetime: std::rc::Rc::new(()),
        })
    }

    /// Qualification only: materialize the full logical arena, including padding,
    /// and poison it before initialization. This intentionally defeats paging's
    /// memory savings; no cursor is changed.
    pub(super) fn poison_and_initialize(&mut self, pattern: u8, mode: ZeroMode) -> Result<()> {
        self.arena.ensure_range(0, self.arena.len())?;
        let chunk = vec![pattern; TRANSFER_CHUNK_BYTES];
        for offset in (0..self.arena.len()).step_by(chunk.len()) {
            let length = (self.arena.len() - offset).min(chunk.len());
            self.arena.upload_at(offset, &chunk[..length])?;
        }
        self.arena.initialize(&self.layout, mode)
    }

    pub(super) fn cache_entry(&self, access: CacheAccess) -> Result<&'static str> {
        Ok(self.v_format.entry(access)?)
    }

    pub(super) fn layout(&self) -> &Layout {
        &self.layout
    }

    pub(super) fn belongs_to(&self, context: &Context) -> bool {
        self.arena.belongs_to(context)
    }

    pub(super) fn fork<'a>(&self, context: &'a Context) -> Result<ResidentState<'a>> {
        self.require_canonical_gdn_bank()?;
        ensure!(
            self.belongs_to(context),
            "resident state belongs to another CUDA context"
        );
        let layout = canonical_layout(&self.layout)?;
        let bytes = usize::try_from(layout.bytes)
            .context("resident-state layout size does not fit usize")?;
        ensure!(
            self.arena.len() == bytes,
            "resident-state arena extent differs from its layout"
        );
        let arena = self.arena.fork(context)?;
        Ok(ResidentState {
            arena,
            layout,
            v_format: self.v_format.clone(),
            gdn_banks: None,
            lifetime: std::rc::Rc::new(()),
        })
    }

    /// Base device address and extent; graph replay keys captured state addresses on these.
    pub(super) fn extent(&self) -> (u64, usize) {
        (self.arena.pointer(), self.arena.len())
    }

    /// Map every KV plane through the end of the pending forward, before graph
    /// capture or execution. Mapping is not initialization: append must write
    /// these rows before any attention read. Dense storage remains a no-op.
    pub(super) fn ensure_frontier(
        &mut self,
        past: usize,
        rows: usize,
        capacity: usize,
    ) -> Result<()> {
        if !self.arena.is_paged() {
            return Ok(());
        }
        let ranges = frontier_ranges(&self.layout, past, rows, capacity)?;
        self.arena.ensure_ranges(&ranges)
    }

    /// Actual allocation kind and physical backing, not virtual reservation size.
    pub(super) fn storage_report(&self) -> Value {
        self.arena.storage_report()
    }

    /// Weak witness that expires exactly when this state is dropped.
    pub(super) fn lifetime_token(&self) -> std::rc::Weak<()> {
        std::rc::Rc::downgrade(&self.lifetime)
    }

    /// Reset recurrence after a completed request. KV rows are overwritten before
    /// the new cursor exposes them; keeping the arena preserves graph bindings.
    pub(super) fn reset_mtp_request(&mut self) -> Result<()> {
        let ranges = crate::kernels::mtp_session_reuse::reset_regions(&self.layout)
            .map(|region| {
                Ok((
                    usize::try_from(region.offset)?,
                    usize::try_from(region.length)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        self.arena.zero_ranges(ranges, session_zero::from_env()?)?;
        if let Some(banks) = &mut self.gdn_banks {
            banks.reset();
        }
        Ok(())
    }

    pub(super) fn pointer(&self, name: &str, bytes: usize) -> Result<u64> {
        let region = self.layout.region(name)?;
        ensure!(
            region.length == u64::try_from(bytes)?,
            "state region extent mismatch: {name}"
        );
        if let Some(banks) = self.current_gdn_bank(name) {
            return banks.pointer(name);
        }
        self.arena
            .pointer()
            .checked_add(region.offset)
            .context("state pointer overflow")
    }

    pub(super) fn copy_from(&mut self, name: &str, source: &Buffer<'_>) -> Result<()> {
        self.pointer(name, source.len())?;
        let start = usize::try_from(self.layout.region(name)?.offset)?;
        self.require_canonical_gdn_range(start, source.len())?;
        self.arena.copy_from_buffer(start, source, 0, source.len())
    }

    pub(super) fn copy_state_range(
        &mut self,
        name: &str,
        source: &ResidentState<'_>,
        offset: usize,
        bytes: usize,
    ) -> Result<()> {
        ensure!(self.layout == source.layout, "state copy layouts differ");
        self.v_format.ensure_same_storage(&source.v_format)?;
        let start = self.region_range(name, offset, bytes)?;
        self.require_canonical_gdn_range(start, bytes)?;
        source.require_canonical_gdn_range(start, bytes)?;
        self.arena.copy_from_at(start, &source.arena, start, bytes)
    }

    pub(super) fn copy_region_to(
        &self,
        name: &str,
        offset: usize,
        destination: &Buffer<'_>,
        destination_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        let start = self.region_range(name, offset, bytes)?;
        self.require_canonical_gdn_range(start, bytes)?;
        self.arena
            .copy_to_buffer(start, destination, destination_offset, bytes)
    }

    /// Pre-admit a complete named-region copy unit before any destination mapping.
    pub(super) fn ensure_regions<'a>(
        &mut self,
        regions: impl IntoIterator<Item = (&'a str, usize, usize)>,
    ) -> Result<()> {
        let ranges = regions
            .into_iter()
            .map(|(name, offset, bytes)| {
                let start = self.region_range(name, offset, bytes)?;
                let end = start
                    .checked_add(bytes)
                    .context("state region end overflow")?;
                Ok(start..end)
            })
            .collect::<Result<Vec<_>>>()?;
        self.arena.ensure_ranges(&ranges)
    }

    pub(super) fn copy_region_from_at(
        &mut self,
        name: &str,
        offset: usize,
        source: &Buffer<'_>,
        source_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        let start = self.region_range(name, offset, bytes)?;
        self.require_canonical_gdn_range(start, bytes)?;
        self.arena
            .copy_from_buffer(start, source, source_offset, bytes)
    }

    fn region_range(&self, name: &str, offset: usize, bytes: usize) -> Result<usize> {
        let region = self.layout.region(name)?;
        ensure!(
            offset
                .checked_add(bytes)
                .is_some_and(|end| end <= region.length as usize),
            "state copy exceeds region {name}"
        );
        usize::try_from(region.offset)?
            .checked_add(offset)
            .context("state region offset overflow")
    }

    pub(super) fn read_region(&self, name: &str, bytes: &mut [u8]) -> Result<()> {
        self.pointer(name, bytes.len())?;
        self.read_region_at(name, 0, bytes)
    }

    pub(super) fn read_region_at(&self, name: &str, offset: usize, bytes: &mut [u8]) -> Result<()> {
        let start = self.region_range(name, offset, bytes.len())?;
        self.require_canonical_gdn_range(start, bytes.len())?;
        self.arena.download_at(start, bytes)
    }

    /// Whole-logical-arena qualification, not a defined-state comparator. Reject
    /// sparse backing before the first read; never materialize holes to verify.
    pub(super) fn verify_zero(&self) -> Result<Value> {
        self.require_canonical_gdn_bank()?;
        let bytes_checked = usize::try_from(self.layout.bytes)
            .context("resident-state layout size does not fit usize")?;
        ensure!(
            self.arena.len() == bytes_checked,
            "resident-state arena extent differs from its layout"
        );
        self.arena.check_mapped(0, bytes_checked)?;
        let mut chunk = vec![0_u8; TRANSFER_CHUNK_BYTES];
        let mut offset = 0_usize;
        let mut nonzero_bytes = 0_u64;
        while offset < bytes_checked {
            let length = (bytes_checked - offset).min(chunk.len());
            let bytes = &mut chunk[..length];
            self.arena.download_at(offset, bytes)?;
            let nonzero = u64::try_from(bytes.iter().filter(|&&byte| byte != 0).count())?;
            nonzero_bytes = nonzero_bytes
                .checked_add(nonzero)
                .context("resident-state nonzero byte count overflows u64")?;
            offset = offset
                .checked_add(length)
                .context("resident-state verification offset overflows usize")?;
        }
        Ok(json!({
            "bytes_checked": self.layout.bytes,
            "nonzero_bytes": nonzero_bytes,
            "passed": nonzero_bytes == 0,
            "regions": self.layout.regions.len(),
        }))
    }
}

fn canonical_layout(layout: &Layout) -> Result<Layout> {
    let canonical = Layout::new(
        layout
            .regions
            .iter()
            .map(|region| (region.name.clone(), region.length)),
    )?;
    ensure!(
        canonical == *layout,
        "resident-state layout is not canonical"
    );
    Ok(canonical)
}

fn state_attribution(layout: &Layout) -> Result<Attribution> {
    let draft = layout
        .regions
        .iter()
        .all(|region| region.name.starts_with("mtp.attention."));
    let category = if draft {
        Category::DraftKv
    } else {
        Category::TargetKv
    };
    let kv_bytes = layout
        .regions
        .iter()
        .filter(|region| region.name.contains(".attention."))
        .try_fold(0_usize, |bytes, region| -> Result<usize> {
            bytes
                .checked_add(usize::try_from(region.length)?)
                .context("state KV attribution overflows usize")
        })?;
    let mut attribution = Attribution::new(category, kv_bytes);
    attribution.other_bytes = usize::try_from(layout.bytes)? - kv_bytes;
    Ok(attribution)
}

/// Initialize persistent state, excluding only write-before-read KV planes in selective mode.
pub(super) fn initialize_arena(arena: &Buffer<'_>, layout: &Layout, mode: ZeroMode) -> Result<()> {
    match mode {
        ZeroMode::Host | ZeroMode::Device => zero_ranges(arena, [(0, arena.len())], mode),
        ZeroMode::Selective => {
            let ranges = session_zero::initial_regions(layout)
                .map(|region| {
                    Ok((
                        usize::try_from(region.offset)?,
                        usize::try_from(region.length)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            zero_ranges(arena, ranges, mode)
        }
    }
}

/// Zero `(offset, length)` ranges of `arena`; every mode completes before returning.
pub(super) fn zero_ranges(
    arena: &Buffer<'_>,
    ranges: impl IntoIterator<Item = (usize, usize)>,
    mode: ZeroMode,
) -> Result<()> {
    match mode {
        ZeroMode::Host => {
            let zeroes = vec![0_u8; TRANSFER_CHUNK_BYTES];
            for (first, bytes) in ranges {
                for offset in (0..bytes).step_by(zeroes.len()) {
                    let length = (bytes - offset).min(zeroes.len());
                    arena.upload_at(first + offset, &zeroes[..length])?;
                }
            }
            Ok(())
        }
        ZeroMode::Device | ZeroMode::Selective => {
            for (offset, bytes) in ranges {
                arena.zero_at(offset, bytes)?;
            }
            arena.synchronize()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::canonical_layout;
    use crate::engine::layout::Layout;

    #[test]
    fn canonical_layout_recomputation_rejects_forged_offsets_and_sizes() {
        let valid = Layout::new([
            ("layers.00.state".to_owned(), 128),
            ("layers.01.state".to_owned(), 512),
        ])
        .unwrap();
        assert_eq!(canonical_layout(&valid).unwrap(), valid);

        let mut bad_offset = valid.clone();
        bad_offset.regions[1].offset += 256;
        assert!(canonical_layout(&bad_offset).is_err());

        let mut bad_size = valid;
        bad_size.bytes += 256;
        assert!(canonical_layout(&bad_size).is_err());
    }
}
