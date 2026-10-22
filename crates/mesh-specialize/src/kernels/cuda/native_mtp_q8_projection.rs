// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' Q8 sliced-K schedule at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d, src/ops/linear/q8/.
// Modified: resident Rust CUDA-driver projection and qualification helpers; K/V slices
// of the QKV parent for KV-only draft prefill.
mod compare;
mod fixture;
pub(in crate::kernels::cuda) mod launch;
mod qualification;

#[cfg(test)]
mod tests;

#[path = "../../../reference/native_mtp_q8_projection.rs"]
pub(super) mod reference;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::kernels) enum DensePattern {
    AlternatingUnit,
    SignedMix,
}

use super::{
    driver::{Buffer, Context, Module},
    resident_native_mtp::ResidentNativeMtp,
};
use crate::packages::qwen3_8_27b::native_mtp_views::{NativeMtpViews, Q8MatrixView};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::kernels) enum ProjectionKind {
    QueryKeyValue,
    MlpGateUp,
    AttentionOutput,
    MlpDown,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum OutputInitialization {
    Poison(u16),
}

pub(super) struct ResidentProjectionRequest<'a, 'ctx> {
    pub(super) context: &'a Context,
    pub(super) module: &'a Module<'ctx>,
    pub(super) resident: &'a ResidentNativeMtp<'ctx>,
    pub(super) carrier_view: &'a Q8MatrixView,
    pub(super) input: &'a Buffer<'ctx>,
    pub(super) kind: ProjectionKind,
    pub(super) tokens: usize,
    pub(super) initialization: OutputInitialization,
}

pub(in crate::kernels::cuda) struct DeviceProjectionRequest<'a, 'ctx> {
    pub(in crate::kernels::cuda) context: &'a Context,
    pub(in crate::kernels::cuda) module: &'a Module<'ctx>,
    pub(in crate::kernels::cuda) resident: &'a ResidentNativeMtp<'ctx>,
    pub(in crate::kernels::cuda) carrier_view: &'a Q8MatrixView,
    pub(in crate::kernels::cuda) input: &'a Buffer<'ctx>,
    pub(in crate::kernels::cuda) kind: ProjectionKind,
    pub(in crate::kernels::cuda) tokens: usize,
}

/// One contiguous 1024-row slice of the physical QKV parent: the K or V projection
/// alone, for KV-only draft prefill. It runs the `native_mtp_q8_projection_kv_*`
/// entries with the QKV schedule and codes/scales offset to the slice's first parent
/// row, so each output row is bit-identical to that row of a QKV projection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::kernels::cuda) enum SliceKind {
    Key,
    Value,
}

pub(in crate::kernels::cuda) struct SliceProjectionRequest<'a, 'ctx> {
    pub(in crate::kernels::cuda) context: &'a Context,
    pub(in crate::kernels::cuda) module: &'a Module<'ctx>,
    pub(in crate::kernels::cuda) resident: &'a ResidentNativeMtp<'ctx>,
    pub(in crate::kernels::cuda) input: &'a Buffer<'ctx>,
    pub(in crate::kernels::cuda) kind: SliceKind,
    pub(in crate::kernels::cuda) tokens: usize,
}

pub(in crate::kernels::cuda) struct SlicePairProjectionRequest<'a, 'ctx> {
    pub(in crate::kernels::cuda) context: &'a Context,
    pub(in crate::kernels::cuda) module: &'a Module<'ctx>,
    pub(in crate::kernels::cuda) resident: &'a ResidentNativeMtp<'ctx>,
    pub(in crate::kernels::cuda) input: &'a Buffer<'ctx>,
    pub(in crate::kernels::cuda) tokens: usize,
    /// Q8 schedule whose `kv_launch` admits the paired entry for `tokens`.
    pub(in crate::kernels::cuda) schedule: crate::kernels::mtp_q8_prefill_schedule::Choices,
}

pub(in crate::kernels) struct RealParentQualificationRequest<'a> {
    pub(in crate::kernels) artifact: &'a std::path::Path,
    pub(in crate::kernels) ptx: &'a str,
    pub(in crate::kernels) device: i32,
    pub(in crate::kernels) kind: ProjectionKind,
    pub(in crate::kernels) tokens: usize,
    pub(in crate::kernels) pattern: DensePattern,
}

impl ProjectionKind {
    pub(super) const fn dimensions(self) -> [usize; 2] {
        match self {
            Self::QueryKeyValue => [14_336, 5_120],
            Self::MlpGateUp => [34_816, 5_120],
            Self::AttentionOutput => [5_120, 6_144],
            Self::MlpDown => [5_120, 17_408],
        }
    }

    pub(super) const fn entry(self, tokens: usize) -> Option<&'static str> {
        match (self, tokens) {
            (Self::QueryKeyValue, 1) => Some("native_mtp_q8_projection_qkv_c4"),
            (Self::QueryKeyValue, 5) => Some("native_mtp_q8_projection_qkv_c8"),
            (Self::MlpGateUp, 1) => Some("native_mtp_q8_projection_mlp_c4"),
            (Self::MlpGateUp, 5) => Some("native_mtp_q8_projection_mlp_c8"),
            (Self::AttentionOutput, 1) => Some("native_mtp_q8_projection_attention_output_c4"),
            (Self::AttentionOutput, 5) => Some("native_mtp_q8_projection_attention_output_c8"),
            (Self::MlpDown, 1) => Some("native_mtp_q8_projection_mlp_down_c4"),
            (Self::MlpDown, 5) => Some("native_mtp_q8_projection_mlp_down_c8"),
            _ => None,
        }
    }

    pub(super) const fn split_warps(self, tokens: usize) -> Option<usize> {
        match (self, tokens) {
            (Self::QueryKeyValue, 1) => Some(8),
            (Self::QueryKeyValue, 5) => Some(4),
            (Self::MlpGateUp, 1 | 5) => Some(4),
            (Self::AttentionOutput | Self::MlpDown, 1 | 5) => Some(8),
            _ => None,
        }
    }

    pub(super) const fn parent_rows(self) -> usize {
        match self {
            Self::QueryKeyValue => 14_336,
            Self::MlpGateUp => 34_816,
            Self::AttentionOutput | Self::MlpDown => 5_120,
        }
    }

    pub(super) const fn physical_k(self) -> usize {
        self.dimensions()[1]
    }

    fn validate_carrier(
        self,
        resident: &ResidentNativeMtp<'_>,
        view: &Q8MatrixView,
    ) -> anyhow::Result<()> {
        let views = resident.views();
        let valid = match self {
            Self::QueryKeyValue => is_saved(&[&views.query_gate, &views.key, &views.value], view),
            Self::MlpGateUp => is_saved(&[&views.mlp_gate, &views.mlp_up], view),
            Self::AttentionOutput => is_saved(&[&views.attention_output], view),
            Self::MlpDown => is_saved(&[&views.mlp_down], view),
        };
        anyhow::ensure!(
            valid,
            "Q8 projection carrier is not a saved view for this parent"
        );
        Ok(())
    }
}

/// Whether `view` is one of `saved`: by address first (the forward passes the
/// saved views themselves), then by full metadata so equal clones still match.
fn is_saved(saved: &[&Q8MatrixView], view: &Q8MatrixView) -> bool {
    saved.iter().any(|candidate| std::ptr::eq(*candidate, view)) || saved.contains(&view)
}

impl SliceKind {
    /// Output rows of one slice (`KV_HEADS * HEAD_WIDTH`).
    pub(super) const ROWS: usize = 1_024;
    /// The physical parent the slice is cut from.
    pub(super) const PARENT: ProjectionKind = ProjectionKind::QueryKeyValue;

    /// First row of the slice in the physical QKV parent.
    pub(super) const fn first_row(self) -> usize {
        match self {
            Self::Key => 6_144,
            Self::Value => 13_312,
        }
    }

    pub(super) const fn entry(tokens: usize) -> Option<&'static str> {
        match tokens {
            1 => Some("native_mtp_q8_projection_kv_c4"),
            5 => Some("native_mtp_q8_projection_kv_c8"),
            _ => None,
        }
    }

    /// The QKV split counts: a row's reduction order depends on them.
    pub(super) const fn split_warps(tokens: usize) -> Option<usize> {
        Self::PARENT.split_warps(tokens)
    }

    /// Byte offsets of the slice's first row in the parent code and FP16 scale planes.
    pub(super) const fn plane_offsets(self) -> [usize; 2] {
        let k = Self::PARENT.physical_k();
        [self.first_row() * k, self.first_row() * (k / 32) * 2]
    }

    pub(super) fn carrier(self, views: &NativeMtpViews) -> &Q8MatrixView {
        match self {
            Self::Key => &views.key,
            Self::Value => &views.value,
        }
    }
}

pub(super) fn project_resident_q8<'a, 'ctx>(
    request: ResidentProjectionRequest<'a, 'ctx>,
) -> anyhow::Result<Buffer<'a>> {
    launch::project(request)
}

pub(in crate::kernels::cuda) fn project_resident_q8_device<'a, 'ctx>(
    request: DeviceProjectionRequest<'a, 'ctx>,
) -> anyhow::Result<Buffer<'a>> {
    launch::project_device(request)
}

pub(in crate::kernels::cuda) fn project_resident_q8_slice_device<'a, 'ctx>(
    request: SliceProjectionRequest<'a, 'ctx>,
) -> anyhow::Result<Buffer<'a>> {
    launch::project_slice_device(request)
}

pub(in crate::kernels::cuda) fn project_resident_q8_slice_pair<'a, 'ctx>(
    request: SlicePairProjectionRequest<'a, 'ctx>,
) -> anyhow::Result<[Buffer<'a>; 2]> {
    launch::kv_pair::project(request)
}

pub(in crate::kernels) fn qualify_real_parent(
    request: RealParentQualificationRequest<'_>,
) -> anyhow::Result<serde_json::Value> {
    qualification::run(request)
}
