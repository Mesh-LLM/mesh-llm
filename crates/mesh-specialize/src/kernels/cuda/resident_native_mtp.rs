use super::{
    driver::{Buffer, Context},
    resident_weights::BufferRegionSink,
};
use crate::{
    engine::layout::{Layout, Region},
    packages::qwen3_8_27b::{
        native_mtp_views::{Bf16NormView, BytePlane, NativeMtpViews, Q4MatrixView, Q8MatrixView},
        native_source::NativeModelSource,
    },
};
use anyhow::{Context as _, Result, ensure};
use std::{collections::BTreeMap, ops::Range};

mod checks;
mod norm_binding;
#[cfg(test)]
mod tests;

pub(in crate::kernels::cuda) use norm_binding::NativeMtpNormBinding;

const MAX_READBACK_BYTES: usize = 1024 * 1024;
const HEAD_ROWS: u32 = 131_072;

pub(super) struct ResidentNativeMtp<'ctx> {
    arena: Buffer<'ctx>,
    layout: Layout,
    hashes: BTreeMap<String, String>,
    views: NativeMtpViews,
    /// Identity Q4 head row map, uploaded once instead of once per draft head.
    head_row_map: Buffer<'ctx>,
    /// Contiguous parent-row run of each `saved_q8` view, scanned once at load.
    q8_rows: [Option<Range<usize>>; 8],
    /// Contiguous parent-row run of the proposal head, scanned once at load.
    head_rows: Option<Range<usize>>,
}

pub(super) struct NativeMtpParentBinding<'owner, 'ctx> {
    arena: &'owner Buffer<'ctx>,
    region: &'owner Region,
    sha256: &'owner str,
}

pub(super) struct NativeMtpQ8Binding<'owner, 'ctx> {
    parent: NativeMtpParentBinding<'owner, 'ctx>,
    view: &'owner Q8MatrixView,
    rows: &'owner Option<Range<usize>>,
}

pub(super) struct NativeMtpQ4Binding<'owner, 'ctx> {
    parent: NativeMtpParentBinding<'owner, 'ctx>,
    view: &'owner Q4MatrixView,
    rows: &'owner Option<Range<usize>>,
}

/// The saved Q8 views in the order `q8_rows` records their row runs.
fn saved_q8(views: &NativeMtpViews) -> [&Q8MatrixView; 8] {
    [
        &views.fc,
        &views.query_gate,
        &views.key,
        &views.value,
        &views.attention_output,
        &views.mlp_gate,
        &views.mlp_up,
        &views.mlp_down,
    ]
}

impl<'ctx> ResidentNativeMtp<'ctx> {
    pub(super) fn load(context: &'ctx Context, source: &mut NativeModelSource) -> Result<Self> {
        let views = source.native_mtp_views()?.clone();
        let parents: Vec<_> = source.native_mtp_parents()?.cloned().collect();
        let layout = Layout::new(
            parents
                .iter()
                .map(|parent| (parent.object_id().to_owned(), parent.bytes())),
        )?;
        let arena = Buffer::new_tagged(
            context,
            usize::try_from(layout.bytes)?,
            super::driver::Category::Weights,
        )?;
        let mut hashes = BTreeMap::new();
        for parent in &parents {
            let region = layout.region(parent.object_id())?;
            let mut sink = BufferRegionSink::new(
                &arena,
                usize::try_from(region.offset)?,
                usize::try_from(region.length)?,
            );
            let copied = source.copy_native_mtp_parent(parent.object_id(), &mut sink)?;
            ensure!(
                copied == region.length,
                "short resident native MTP parent copy"
            );
            sink.finish(parent.object_id())?;
            hashes.insert(parent.object_id().to_owned(), parent.sha256().to_owned());
        }
        let row_bytes: Vec<u8> = (0..HEAD_ROWS).flat_map(u32::to_le_bytes).collect();
        let head_row_map =
            Buffer::new_tagged(context, row_bytes.len(), super::driver::Category::Weights)?;
        head_row_map.upload(&row_bytes)?;
        // `views` is never mutated after load, so these runs stay valid for its lifetime.
        let q8_rows = saved_q8(&views).map(|view| checks::contiguous_rows(&view.source_rows));
        let head_rows = checks::contiguous_rows(&views.proposal_head.source_rows);
        Ok(Self {
            arena,
            layout,
            hashes,
            views,
            head_row_map,
            q8_rows,
            head_rows,
        })
    }

    /// Returns the persistent identity row map for `rows` Q4 head rows.
    /// Identity u32 row map (0..131072), uploaded once; covers any <=2048-row index.
    pub(super) fn identity_row_map(&self) -> &Buffer<'ctx> {
        &self.head_row_map
    }

    pub(super) fn head_row_map(&self, rows: usize) -> Result<&Buffer<'ctx>> {
        ensure!(
            rows == HEAD_ROWS as usize,
            "native MTP head row map covers {HEAD_ROWS} rows, not {rows}"
        );
        Ok(&self.head_row_map)
    }

    pub(super) fn layout(&self) -> &Layout {
        &self.layout
    }

    pub(super) fn views(&self) -> &NativeMtpViews {
        &self.views
    }

    pub(super) fn context(&self) -> &'ctx Context {
        self.arena.context()
    }

    pub(super) fn belongs_to(&self, context: &Context) -> bool {
        self.arena.belongs_to(context)
    }

    pub(super) fn parent(&self, object_id: &str) -> Result<NativeMtpParentBinding<'_, 'ctx>> {
        Ok(NativeMtpParentBinding {
            arena: &self.arena,
            region: self.layout.region(object_id)?,
            sha256: self
                .hashes
                .get(object_id)
                .context("native MTP parent hash missing")?,
        })
    }

    pub(super) fn q8(&self, view: &Q8MatrixView) -> Result<NativeMtpQ8Binding<'_, 'ctx>> {
        let (index, saved) = checks::saved_position(saved_q8(&self.views), view)?;
        let parent = self.parent(&saved.object_id)?;
        parent.plane_pointer(&saved.codes)?;
        parent.plane_pointer(&saved.scale_bits)?;
        Ok(NativeMtpQ8Binding {
            parent,
            view: saved,
            rows: &self.q8_rows[index],
        })
    }

    pub(super) fn q4(&self, view: &Q4MatrixView) -> Result<NativeMtpQ4Binding<'_, 'ctx>> {
        let (_, saved) = checks::saved_position([&self.views.proposal_head], view)?;
        let parent = self.parent(&saved.object_id)?;
        parent.plane_pointer(&saved.codes)?;
        parent.plane_pointer(&saved.scale_bits)?;
        Ok(NativeMtpQ4Binding {
            parent,
            view: saved,
            rows: &self.head_rows,
        })
    }

    /// Bind a saved BF16 norm view. The result borrows this resident owner.
    /// Equal clones resolve to the saved view; changed metadata is rejected.
    pub(super) fn norm(&self, view: &Bf16NormView) -> Result<NativeMtpNormBinding<'_, 'ctx>> {
        let saved = checks::saved_view(
            [
                &self.views.norms.embedding,
                &self.views.norms.hidden,
                &self.views.norms.final_norm,
                &self.views.norms.input,
                &self.views.norms.post_attention,
                &self.views.norms.query,
                &self.views.norms.key,
            ],
            view,
        )?;
        norm_binding::bind(
            self.parent(&saved.object_id)?,
            saved,
            self.head_row_map.pointer(),
        )
    }

    pub(super) fn embedding_norm(&self) -> Result<NativeMtpNormBinding<'_, 'ctx>> {
        self.norm(&self.views.norms.embedding)
    }
}

impl NativeMtpParentBinding<'_, '_> {
    pub(super) fn object_id(&self) -> &str {
        &self.region.name
    }

    pub(super) fn bytes(&self) -> u64 {
        self.region.length
    }

    pub(super) const fn sha256(&self) -> &str {
        self.sha256
    }

    pub(super) fn pointer(&self) -> Result<u64> {
        checks::device_pointer(self.arena.pointer(), self.region.offset)
    }

    fn plane_pointer(&self, plane: &BytePlane) -> Result<u64> {
        checks::parent_range(self.region.length, plane)?;
        checks::device_pointer(self.pointer()?, plane.offset)
    }

    pub(super) fn read_range(&self, offset: u64, destination: &mut [u8]) -> Result<()> {
        ensure!(
            destination.len() <= MAX_READBACK_BYTES,
            "native MTP readback exceeds chunk limit"
        );
        let plane = BytePlane {
            offset,
            bytes: u64::try_from(destination.len())?,
        };
        checks::parent_range(self.region.length, &plane)?;
        let arena_offset = self
            .region
            .offset
            .checked_add(offset)
            .context("native MTP readback arena offset overflow")?;
        self.arena
            .download_at(usize::try_from(arena_offset)?, destination)
    }
}

impl<'owner, 'ctx> NativeMtpQ8Binding<'owner, 'ctx> {
    pub(super) const fn view(&self) -> &'owner Q8MatrixView {
        self.view
    }

    pub(super) const fn parent(&self) -> &NativeMtpParentBinding<'owner, 'ctx> {
        &self.parent
    }

    pub(super) fn codes_pointer(&self) -> Result<u64> {
        self.parent.plane_pointer(&self.view.codes)
    }

    pub(super) fn scale_bits_pointer(&self) -> Result<u64> {
        self.parent.plane_pointer(&self.view.scale_bits)
    }

    /// Whether the saved row map is exactly `expected` (never for an empty range),
    /// from the run recorded at load instead of a per-launch `source_rows` scan.
    pub(super) fn rows_are(&self, expected: Range<usize>) -> bool {
        checks::rows_match(self.rows.as_ref(), &expected)
    }
}

impl<'owner, 'ctx> NativeMtpQ4Binding<'owner, 'ctx> {
    pub(super) const fn view(&self) -> &'owner Q4MatrixView {
        self.view
    }

    pub(super) const fn parent(&self) -> &NativeMtpParentBinding<'owner, 'ctx> {
        &self.parent
    }

    pub(super) fn codes_pointer(&self) -> Result<u64> {
        self.parent.plane_pointer(&self.view.codes)
    }

    pub(super) fn scale_bits_pointer(&self) -> Result<u64> {
        self.parent.plane_pointer(&self.view.scale_bits)
    }

    /// Whether the saved row map is exactly `expected` (never for an empty range),
    /// from the run recorded at load instead of a per-launch `source_rows` scan.
    pub(super) fn rows_are(&self, expected: Range<usize>) -> bool {
        checks::rows_match(self.rows.as_ref(), &expected)
    }
}
