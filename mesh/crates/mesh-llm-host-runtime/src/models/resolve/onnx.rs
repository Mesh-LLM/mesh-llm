//! Resolve ONNX bundles while keeping snapshot pointers and sibling assets together.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use hf_hub::RepoTypeModel;
use skippy_model_artifact::{
    onnx::{OnnxBundle, is_onnx_selector},
    parse_hf_resolve_url_parts, resolve_model_artifact,
};
use skippy_model_ref::ModelRef;

use crate::models::local::{huggingface_repo_folder_name, is_safe_hf_repo_component};
use crate::models::{huggingface_hub_cache_dir, track_managed_model_usage};

pub(crate) fn is_onnx_ref(reference: &str) -> bool {
    parse_onnx_model_ref(reference).is_some()
}

pub(crate) fn parse_onnx_model_ref(reference: &str) -> Option<ModelRef> {
    let reference = reference.trim();
    let parsed = match parse_hf_resolve_url_parts(reference) {
        Some((repo, revision, file)) => ModelRef {
            repo: repo.to_owned(),
            revision: revision.map(str::to_owned),
            selector: Some(file.to_owned()),
        },
        None => ModelRef::parse(reference).ok()?,
    };
    parsed
        .selector
        .as_deref()
        .is_some_and(is_onnx_selector)
        .then_some(parsed)
}

fn cached_pinned_onnx_path(reference: &ModelRef, cache_root: &Path) -> Option<PathBuf> {
    let revision = reference
        .revision
        .as_deref()
        .filter(|rev| rev.len() == 40 && rev.bytes().all(|byte| byte.is_ascii_hexdigit()))?;
    if !reference.repo.split('/').all(is_safe_hf_repo_component) {
        return None;
    }
    let snapshot = cache_root
        .join(huggingface_repo_folder_name(&reference.repo, RepoTypeModel))
        .join("snapshots")
        .join(revision);
    let bundle = OnnxBundle::in_directory(&snapshot, reference.selector.as_deref())?;
    Some(snapshot.join(bundle.primary()))
}

pub(super) async fn resolve_onnx_bundle(reference: &ModelRef) -> Result<PathBuf> {
    if let Some(path) = cached_pinned_onnx_path(reference, &huggingface_hub_cache_dir()) {
        super::record_resolved_model_usage(&path, Some(&reference.display_id()));
        return Ok(path);
    }

    let repository = skippy_model_hf::HfModelRepository::from_env()?;
    let artifact = resolve_model_artifact(reference, &repository).await?;
    let paths = repository.download_artifact_files(&artifact).await?;
    let primary = paths
        .iter()
        .find(|path| path.ends_with(&artifact.primary_file))
        .context("downloaded ONNX bundle is missing its primary graph")?;
    if let Err(err) = track_managed_model_usage(
        primary,
        &paths,
        &artifact.model_id,
        Some(&artifact.canonical_ref),
        "huggingface",
    ) {
        tracing::warn!(
            "failed to record managed ONNX bundle usage for {}: {err}",
            primary.display()
        );
    }
    Ok(primary.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_cache_lookup_requires_the_complete_requested_snapshot() {
        let root = tempfile::tempdir().unwrap();
        let revision = "0123456789abcdef0123456789abcdef01234567";
        let reference = parse_onnx_model_ref(&format!("example/encoder@{revision}:onnx")).unwrap();
        let snapshot = root
            .path()
            .join("models--example--encoder/snapshots")
            .join(revision);
        std::fs::create_dir_all(snapshot.join("onnx")).unwrap();
        let primary = snapshot.join("onnx/model.onnx");
        std::fs::write(&primary, b"fixture").unwrap();
        std::fs::write(snapshot.join("config.json"), b"{}").unwrap();
        assert!(cached_pinned_onnx_path(&reference, root.path()).is_none());

        std::fs::write(snapshot.join("tokenizer.json"), b"{}").unwrap();
        assert_eq!(
            cached_pinned_onnx_path(&reference, root.path()),
            Some(primary)
        );
        let moving = parse_onnx_model_ref("example/encoder@main:onnx").unwrap();
        assert!(cached_pinned_onnx_path(&moving, root.path()).is_none());
    }
}
