//! Dense allocation or stable-address demand-backed target state.

use super::{TRANSFER_CHUNK_BYTES, initialize_arena, state_attribution, zero_ranges};
use crate::engine::layout::Layout;
use crate::kernels::cuda::driver::{Buffer, Context, vmm::Vmm};
use crate::kernels::{
    kv_dtype::is_kv_region,
    session_zero::{self, Mode as ZeroMode},
};
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use serde_json::{Value, json};
use std::{ops::Range, sync::OnceLock};

const ENV: &str = "MESH_SPECIALIZE_CONTEXT_STORAGE";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Storage {
    Dense,
    Paged,
}

impl Storage {
    fn parse(value: Option<&str>) -> Result<Self> {
        match value {
            None | Some("dense") => Ok(Self::Dense),
            Some("paged") => Ok(Self::Paged),
            Some(other) => bail!("{ENV} must be dense or paged (found {other:?})"),
        }
    }

    fn current() -> Result<Self> {
        static SELECTED: OnceLock<Result<Storage, String>> = OnceLock::new();
        fixed_selection(&SELECTED, || match std::env::var(ENV) {
            Ok(value) => Self::parse(Some(&value)),
            Err(std::env::VarError::NotPresent) => Self::parse(None),
            Err(error) => Err(error).context(ENV),
        })
    }

    fn for_layout(self, layout: &Layout) -> Result<Self> {
        match self {
            Self::Dense => Ok(Self::Dense),
            Self::Paged => {
                // Both native and BF16 drafts use this namespace, independently
                // of their SessionVFormat. Never page a draft by target selection.
                if layout
                    .regions
                    .iter()
                    .all(|r| r.name.starts_with("mtp.attention."))
                {
                    return Ok(Self::Dense);
                }
                ensure!(
                    layout.regions.iter().all(|r| known_target_region(&r.name))
                        && layout.regions.iter().any(|r| is_kv_region(&r.name)),
                    "{ENV}=paged requires a known target layers.<index> state layout"
                );
                Ok(Self::Paged)
            }
        }
    }
}

fn fixed_selection(
    selected: &OnceLock<Result<Storage, String>>,
    read: impl FnOnce() -> Result<Storage>,
) -> Result<Storage> {
    match selected.get_or_init(|| read().map_err(|error| error.to_string())) {
        Ok(storage) => Ok(*storage),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn known_target_region(name: &str) -> bool {
    let Some((index, suffix)) = name.strip_prefix("layers.").and_then(|s| s.split_once('.')) else {
        return false;
    };
    !index.is_empty()
        && index.bytes().all(|byte| byte.is_ascii_digit())
        && (matches!(suffix, "gdn.history" | "gdn.recurrent")
            || (suffix
                .strip_prefix("attention.")
                .is_some_and(|s| !s.contains('.'))
                && is_kv_region(name)))
}

pub(super) enum Backing<'ctx> {
    Dense(Buffer<'ctx>),
    Paged(Vmm<'ctx>),
}

impl<'ctx> Backing<'ctx> {
    pub(super) fn new(ctx: &'ctx Context, layout: &Layout, mode: ZeroMode) -> Result<Self> {
        let mut arena = Self::for_restore(ctx, layout, mode)?;
        arena.initialize(layout, mode)?;
        Ok(arena)
    }

    /// Allocate backing without clearing bytes that a checkpoint will overwrite.
    pub(super) fn for_restore(ctx: &'ctx Context, layout: &Layout, mode: ZeroMode) -> Result<Self> {
        let bytes = usize::try_from(layout.bytes)?;
        let arena = match Storage::current()?.for_layout(layout)? {
            Storage::Dense => Self::Dense(Buffer::new_accounted(
                ctx,
                bytes,
                state_attribution(layout)?,
            )?),
            Storage::Paged => {
                ensure!(
                    mode == ZeroMode::Selective,
                    "{ENV}=paged requires MESH_SPECIALIZE_SESSION_ZERO=selective"
                );
                Self::Paged(Vmm::new(ctx, bytes)?)
            }
        };
        Ok(arena)
    }

    pub(super) fn initialize(&mut self, layout: &Layout, mode: ZeroMode) -> Result<()> {
        match self {
            Self::Dense(buffer) => initialize_arena(buffer, layout, mode),
            Self::Paged(_) => {
                let ranges = match mode {
                    ZeroMode::Host | ZeroMode::Device => vec![(0, self.len())],
                    ZeroMode::Selective => session_zero::initial_regions(layout)
                        .map(|r| Ok((usize::try_from(r.offset)?, usize::try_from(r.length)?)))
                        .collect::<Result<Vec<_>>>()?,
                };
                self.zero_ranges(ranges, mode)
            }
        }
    }

    pub(super) fn zero_ranges(
        &mut self,
        ranges: impl IntoIterator<Item = (usize, usize)>,
        mode: ZeroMode,
    ) -> Result<()> {
        match self {
            Self::Dense(buffer) => zero_ranges(buffer, ranges, mode),
            Self::Paged(vmm) => {
                let ranges = ranges
                    .into_iter()
                    .map(|(offset, bytes)| {
                        let end = offset
                            .checked_add(bytes)
                            .context("state zero range overflow")?;
                        Ok(offset..end)
                    })
                    .collect::<Result<Vec<_>>>()?;
                vmm.ensure_ranges(&ranges)?;
                let zeroes = (mode == ZeroMode::Host).then(|| vec![0; TRANSFER_CHUNK_BYTES]);
                for range in ranges {
                    let (offset, bytes) = (range.start, range.len());
                    match mode {
                        ZeroMode::Host => {
                            let chunk = zeroes.as_deref().context("missing host zero buffer")?;
                            for relative in (0..bytes).step_by(chunk.len()) {
                                vmm.upload_at(
                                    offset + relative,
                                    &chunk[..(bytes - relative).min(chunk.len())],
                                )?;
                            }
                        }
                        ZeroMode::Device | ZeroMode::Selective => vmm.zero_at(offset, bytes)?,
                    }
                }
                vmm.context().synchronize()
            }
        }
    }

    pub(super) fn is_paged(&self) -> bool {
        matches!(self, Self::Paged(_))
    }

    pub(super) fn pointer(&self) -> u64 {
        match self {
            Self::Dense(buffer) => buffer.pointer(),
            Self::Paged(vmm) => vmm.pointer(),
        }
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Dense(buffer) => buffer.len(),
            Self::Paged(vmm) => vmm.len(),
        }
    }

    pub(super) fn belongs_to(&self, ctx: &Context) -> bool {
        match self {
            Self::Dense(buffer) => buffer.belongs_to(ctx),
            Self::Paged(vmm) => vmm.belongs_to(ctx),
        }
    }

    pub(super) fn ensure_range(&mut self, offset: usize, bytes: usize) -> Result<()> {
        match self {
            Self::Dense(_) => Ok(()),
            Self::Paged(vmm) => vmm.ensure_range(offset, bytes),
        }
    }

    /// All planes share one physical admission; dense storage needs no growth.
    pub(super) fn ensure_ranges(&mut self, ranges: &[Range<usize>]) -> Result<()> {
        match self {
            Self::Dense(_) => Ok(()),
            Self::Paged(vmm) => vmm.ensure_ranges(ranges),
        }
    }

    pub(super) fn check_mapped(&self, offset: usize, bytes: usize) -> Result<()> {
        let end = offset
            .checked_add(bytes)
            .context("state byte range overflow")?;
        ensure!(end <= self.len(), "state byte range exceeds allocation");
        match self {
            Self::Dense(_) => Ok(()),
            Self::Paged(vmm) => vmm.check_mapped(offset..end),
        }
    }

    pub(super) fn upload_at(&mut self, offset: usize, bytes: &[u8]) -> Result<()> {
        self.ensure_range(offset, bytes.len())?;
        match self {
            Self::Dense(buffer) => buffer.upload_at(offset, bytes),
            Self::Paged(vmm) => vmm.upload_at(offset, bytes),
        }
    }

    pub(super) fn download_at(&self, offset: usize, bytes: &mut [u8]) -> Result<()> {
        self.check_mapped(offset, bytes.len())?;
        match self {
            Self::Dense(buffer) => buffer.download_at(offset, bytes),
            Self::Paged(vmm) => vmm.download_at(offset, bytes),
        }
    }

    pub(super) fn copy_from_buffer(
        &mut self,
        offset: usize,
        source: &Buffer<'_>,
        source_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        self.ensure_range(offset, bytes)?;
        match self {
            Self::Dense(buffer) => buffer.copy_from_at(offset, source, source_offset, bytes),
            Self::Paged(vmm) => vmm.copy_from_buffer(offset, source, source_offset, bytes),
        }
    }

    pub(super) fn copy_to_buffer(
        &self,
        offset: usize,
        destination: &Buffer<'_>,
        destination_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        self.check_mapped(offset, bytes)?;
        match self {
            Self::Dense(buffer) => {
                destination.copy_from_at(destination_offset, buffer, offset, bytes)
            }
            Self::Paged(vmm) => vmm.copy_to_buffer(offset, destination, destination_offset, bytes),
        }
    }

    pub(super) fn copy_from_at(
        &mut self,
        offset: usize,
        source: &Backing<'_>,
        source_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        source.check_mapped(source_offset, bytes)?;
        self.ensure_range(offset, bytes)?;
        match (self, source) {
            (Self::Dense(destination), Backing::Dense(source)) => {
                destination.copy_from_at(offset, source, source_offset, bytes)
            }
            (Self::Dense(destination), Backing::Paged(source)) => {
                source.copy_to_buffer(source_offset, destination, offset, bytes)
            }
            (Self::Paged(destination), Backing::Dense(source)) => {
                destination.copy_from_buffer(offset, source, source_offset, bytes)
            }
            (Self::Paged(destination), Backing::Paged(source)) => {
                destination.copy_from_vmm(offset, source, source_offset, bytes)
            }
        }
    }

    pub(super) fn fork<'a>(&self, ctx: &'a Context) -> Result<Backing<'a>> {
        ensure!(self.belongs_to(ctx), "state fork context mismatch");
        match self {
            Self::Dense(buffer) => {
                let copy = Buffer::new_accounted(ctx, buffer.len(), buffer.attribution())?;
                copy.copy_from_at(0, buffer, 0, buffer.len())?;
                Ok(Backing::Dense(copy))
            }
            Self::Paged(vmm) => {
                let mut copy = Vmm::new(ctx, vmm.len())?;
                // Copy physical backing, not logical initialized state: padding
                // may be undefined, but no host read or unmapped read occurs.
                let ranges = vmm.mapped_ranges();
                copy.ensure_ranges(&ranges)?;
                for range in ranges {
                    copy.copy_from_vmm(range.start, vmm, range.start, range.len())?;
                }
                Ok(Backing::Paged(copy))
            }
        }
    }

    pub(super) fn storage_report(&self) -> Value {
        let (kind, mapped) = match self {
            Self::Dense(buffer) => ("dense", buffer.len()),
            Self::Paged(vmm) => ("paged", vmm.mapped_bytes()),
        };
        let mut report = json!({
            "kind": kind,
            "logical_bytes": self.len(),
            "physical_mapped_bytes": mapped,
        });
        if let Self::Paged(vmm) = self {
            report["vmm"] = vmm.storage_report();
        }
        report
    }
}

/// Logical KV prefixes only; the VMM driver rounds these to physical pages.
/// Planning all ranges first prevents malformed geometry partially mapping state.
pub(super) fn frontier_ranges(
    layout: &Layout,
    past: usize,
    rows: usize,
    capacity: usize,
) -> Result<Vec<Range<usize>>> {
    let end = past
        .checked_add(rows)
        .context("state frontier overflows usize")?;
    ensure!(
        capacity > 0 && end <= capacity,
        "state frontier exceeds capacity"
    );
    layout
        .regions
        .iter()
        .filter(|r| is_kv_region(&r.name))
        .map(|region| {
            let length = usize::try_from(region.length)?;
            ensure!(
                length.is_multiple_of(capacity) && length >= capacity,
                "KV region {} is not divisible into capacity rows",
                region.name
            );
            let bytes = (length / capacity)
                .checked_mul(end)
                .context("KV frontier byte extent overflow")?;
            let start = usize::try_from(region.offset)?;
            let limit = start
                .checked_add(bytes)
                .context("KV frontier end overflow")?;
            ensure!(
                limit <= usize::try_from(layout.bytes)?,
                "KV frontier exceeds arena"
            );
            Ok(start..limit)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::kv_dtype::KvDtype;
    use crate::packages::qwen3_8_27b::schedule::Schedule;

    #[test]
    fn frontier_covers_active_bf16_and_fp8_planes_not_unused_capacity() {
        for dtype in [KvDtype::Bf16, KvDtype::Fp8] {
            // Given: the actual target schedule, including recurrence and history.
            let layout = Schedule::with_kv_dtype(1024, dtype).unwrap().states;
            // When: a three-row tail follows a 256-row chunk.
            let ranges = frontier_ranges(&layout, 256, 3, 1024).unwrap();
            // Then: independent dtype strides match every KV prefix, not the arena.
            let kv: Vec<_> = layout
                .regions
                .iter()
                .filter(|r| is_kv_region(&r.name))
                .collect();
            assert_eq!(ranges.len(), if dtype == KvDtype::Bf16 { 32 } else { 96 });
            for (region, range) in kv.iter().zip(&ranges) {
                let stride = if region.name.ends_with("_scale") {
                    8
                } else if region.name.ends_with("_status") {
                    16
                } else if dtype == KvDtype::Bf16 {
                    2048
                } else {
                    1024
                };
                let start = usize::try_from(region.offset).unwrap();
                assert_eq!(*range, start..start + 259 * stride);
                assert!(range.len() < usize::try_from(region.length).unwrap());
            }
            for region in session_zero::initial_regions(&layout) {
                let start = usize::try_from(region.offset).unwrap();
                let end = start + usize::try_from(region.length).unwrap();
                assert!(
                    ranges
                        .iter()
                        .all(|range| range.end <= start || range.start >= end)
                );
            }
            assert!(
                ranges.iter().map(Range::len).sum::<usize>()
                    < usize::try_from(layout.bytes).unwrap()
            );
        }
    }

    #[test]
    fn frontier_preserves_exact_boundaries_without_page_or_tail_writes() {
        // Given: two one-byte-row KV planes, separated by canonical alignment.
        let layout = Layout::new([
            ("layers.03.attention.k".into(), 1025),
            ("layers.03.attention.v".into(), 1025),
        ])
        .unwrap();
        for end in [0_usize, 255, 256, 257, 1024, 1025] {
            // When: the prefix ends at, before, or after a page-like boundary.
            let ranges =
                frontier_ranges(&layout, end.saturating_sub(1), usize::from(end != 0), 1025)
                    .unwrap();
            // Then: the driver receives exact logical prefixes, not rounded writes.
            assert_eq!(ranges, vec![0..end, 1280..1280 + end]);
        }
    }

    #[test]
    fn invalid_frontier_and_nondivisible_planes_are_rejected() {
        // Given: canonical planes with different per-row widths.
        let layout = Layout::new([
            ("layers.03.attention.k".into(), 2048),
            ("layers.03.attention.v".into(), 1024),
        ])
        .unwrap();
        // When / Then: no map plan is returned for an invalid bound or shape.
        for (past, rows, capacity) in [
            (0, 1, 0),
            (8, 1, 8),
            (9, 0, 8),
            (usize::MAX, 1, usize::MAX),
            (0, 1, 3),
            (0, 1, 4096),
        ] {
            assert!(frontier_ranges(&layout, past, rows, capacity).is_err());
        }
    }

    #[test]
    fn paged_selection_keeps_drafts_dense_and_rejects_unknown_layouts() {
        // Given: actual target layouts and the independent draft namespace.
        let target = Schedule::with_kv_dtype(8, KvDtype::Bf16).unwrap().states;
        let draft = Layout::new([
            ("mtp.attention.k".into(), 16384),
            ("mtp.attention.v".into(), 16384),
        ])
        .unwrap();
        // When / Then: only known target layouts select paged backing.
        assert_eq!(Storage::Paged.for_layout(&target).unwrap(), Storage::Paged);
        assert_eq!(Storage::Paged.for_layout(&draft).unwrap(), Storage::Dense);
        assert_eq!(Storage::Dense.for_layout(&target).unwrap(), Storage::Dense);
        for name in [
            "attention.k",
            "layers.draft.attention.k",
            "layers.03.attention.extra.attention.k",
            "layers.03.control",
            "layers.03.gdn.history",
        ] {
            let unknown = Layout::new([(name.into(), 1024)]).unwrap();
            assert!(Storage::Paged.for_layout(&unknown).is_err());
            assert_eq!(Storage::Dense.for_layout(&unknown).unwrap(), Storage::Dense);
        }
    }

    #[test]
    fn selection_is_strict_and_fixed_including_errors() {
        // Given: local caches avoid changing the process environment in tests.
        let selected = OnceLock::new();
        let error = OnceLock::new();
        // When / Then: default, valid choices, and errors retain their first value.
        assert_eq!(Storage::parse(None).unwrap(), Storage::Dense);
        assert_eq!(Storage::parse(Some("dense")).unwrap(), Storage::Dense);
        assert_eq!(
            fixed_selection(&selected, || Storage::parse(Some("paged"))).unwrap(),
            Storage::Paged
        );
        assert_eq!(
            fixed_selection(&selected, || panic!("selector reread")).unwrap(),
            Storage::Paged
        );
        for invalid in ["", "PAGED", "paged ", "on", "off"] {
            assert!(Storage::parse(Some(invalid)).is_err());
        }
        assert!(fixed_selection(&error, || Storage::parse(Some("bad"))).is_err());
        assert!(fixed_selection(&error, || panic!("error reread")).is_err());
    }
}
