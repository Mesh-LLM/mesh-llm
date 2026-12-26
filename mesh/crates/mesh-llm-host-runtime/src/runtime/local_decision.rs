use std::path::Path;

use anyhow::{Result, ensure};

use super::local::{LocalOpenAiModelStartSpec, LocalRuntimeModelHandle};
use super::{local_clef, local_laya};
use crate::models::gguf::{GgufCompactMeta, scan_gguf_compact_meta};

/// Whether the GGUF at `path` is a decision model.
pub(crate) fn is_decision_model(path: &Path) -> bool {
    scan_gguf_compact_meta(path).is_some_and(|meta| LocalDecision::from_metadata(&meta).is_some())
}

pub(super) enum LocalDecision<'a> {
    Clef(&'a GgufCompactMeta),
    Laya(&'a GgufCompactMeta),
}

impl<'a> LocalDecision<'a> {
    pub(super) fn from_metadata(meta: &'a GgufCompactMeta) -> Option<Self> {
        match meta.architecture.as_str() {
            local_clef::CLEF_ARCHITECTURE => Some(Self::Clef(meta)),
            local_laya::LAYA_ARCHITECTURE => Some(Self::Laya(meta)),
            _ => None,
        }
    }

    pub(super) async fn start(
        self,
        spec: LocalOpenAiModelStartSpec<'_>,
        model_name: String,
        weights: u64,
        packaged: bool,
    ) -> Result<(
        String,
        LocalRuntimeModelHandle,
        tokio::sync::oneshot::Receiver<()>,
    )> {
        // Neither native reader uses the stages a layer package provides.
        match self {
            Self::Clef(meta) => {
                ensure!(!packaged, "Clef requires a complete local GGUF file");
                local_clef::start_local_clef_model(spec, model_name, weights, meta).await
            }
            Self::Laya(meta) => {
                ensure!(
                    !packaged,
                    "Laya models must be served from a GGUF file, not a layer package"
                );
                local_laya::start_local_laya_model(spec, model_name, weights, meta).await
            }
        }
    }
}
