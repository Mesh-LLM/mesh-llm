use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

pub use skippy_model_hf::store::installed::{InstalledModelArtifact, scan_installed_artifacts_in};
pub use skippy_model_hf::store::local::{
    HuggingFaceModelIdentity, direct_hf_cache_root_gguf_paths, huggingface_hub_cache,
    huggingface_hub_cache_dir, huggingface_identity_for_path, huggingface_repo_folder_name,
    layered_package_layer_count_for_path, layered_package_total_bytes_for_path, model_ref_for_path,
    replace_model_ref_path, scan_hf_cache_fast, scan_hf_cache_info, scan_installed_models,
    scan_installed_models_in,
};

use mesh_llm_skippy_adapter::local_gguf::content_ref_for_path;
pub use mesh_llm_skippy_adapter::local_gguf::find_model_path;
pub use mesh_llm_skippy_adapter::mesh_cache_dir as mesh_llm_cache_dir;

/// Scan model directories for GGUF files and return the name each is listed under.
pub fn scan_local_models() -> Vec<String> {
    let mut names: Vec<_> = skippy_model_hf::store::local::scan_local_models()
        .into_iter()
        .map(listed_model_ref)
        .collect();
    names.sort();
    names.dedup();
    names
}

/// The name a listing shows for a scanned model.
///
/// A local GGUF is listed under its content name once a load has hashed it, which
/// is the name it is served under. It keeps the scanned, path-derived name until
/// then, or while a config entry or a runtime load offers it under that name.
/// Sharded sets and Hugging Face models always keep theirs.
pub(crate) fn listed_model_ref(scanned: String) -> String {
    if !scanned.starts_with("local-gguf/") || is_served_model_ref(&scanned) {
        return scanned;
    }
    let path = find_model_path(&scanned);
    let sharded = path
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| skippy_model_ref::split_gguf_shard_info(name).is_some());
    if sharded {
        return scanned;
    }
    content_ref_for_path(&path).unwrap_or(scanned)
}

/// The name to serve `path` under when it was requested as `requested`. A content
/// name is kept, so that requests can use the name the caller asked for.
pub fn model_ref_for_request(requested: &str, path: &Path) -> String {
    content_ref_for_path(path)
        .filter(|content| content == requested)
        .unwrap_or_else(|| model_ref_for_path(path))
}

/// A repository component must remain inside its generated Hugging Face
/// cache directory on every host.
pub(super) fn is_safe_hf_repo_component(component: &str) -> bool {
    !component.is_empty()
        && component != "."
        && component != ".."
        && component
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
}

pub fn gguf_metadata_cache_path(path: &Path) -> Option<PathBuf> {
    skippy_model_hf::store::local::gguf_metadata_cache_path_in(path, &mesh_llm_cache_dir())
}

#[cfg(test)]
pub use skippy_model_hf::store::local::huggingface_snapshot_path;

pub fn find_mmproj_path(model_name: &str, model_path: &Path) -> Option<PathBuf> {
    if let Some(path) = crate::models::remote_catalog::find_loaded_model_exact(model_name)
        .and_then(|m| m.mmproj)
        .map(|asset| crate::models::catalog::models_dir().join(asset.file))
        .filter(|p| p.exists())
    {
        return Some(path);
    }
    skippy_model_hf::store::local::find_mmproj_path(model_name, model_path)
}

fn served_model_refs() -> &'static Mutex<HashSet<String>> {
    static SERVED_MODEL_REFS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    SERVED_MODEL_REFS.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Record the ref this node serves `path` under.
///
/// The served ref is authoritative: it is what `/v1/models` must list and what
/// the request resolver routes on, whether it is a runtime-minted
/// `local-gguf/sha256-…` id, an explicit `--model` alias, or a configured
/// alias. Registering the path lets by-name lookups (GGUF metadata in
/// particular) reach the file; registering the ref lets the public-id
/// derivation know it must not rename the model from that path.
pub fn remember_served_model_ref(model_ref: &str, path: &Path) {
    // Replace, never prefer: the served alias must describe the file that is
    // loaded under it now, even if an earlier registration used another path.
    replace_model_ref_path(model_ref, path);
    if let Ok(mut refs) = served_model_refs().lock() {
        refs.insert(model_ref.to_string());
    }
}

/// The file to describe `model_ref` by: the one this node serves under that name, even if it
/// is a content name and the file has other content. If that file is gone, this is the ordinary
/// lookup. To open a file, use [`find_model_path`].
pub fn served_model_path(model_ref: &str) -> PathBuf {
    is_served_model_ref(model_ref)
        .then(|| skippy_model_hf::store::local::find_model_path(model_ref))
        .filter(|path| path.exists())
        .unwrap_or_else(|| find_model_path(model_ref))
}

/// Whether `model_ref` was registered by [`remember_served_model_ref`].
pub fn is_served_model_ref(model_ref: &str) -> bool {
    served_model_refs()
        .lock()
        .map(|refs| refs.contains(model_ref))
        .unwrap_or(false)
}

#[cfg(test)]
mod mesh_cache_location_tests {
    #[test]
    fn the_adapter_and_the_runtime_installer_agree_on_the_mesh_cache() {
        assert_eq!(
            super::mesh_llm_cache_dir(),
            mesh_llm_system::native_runtime_install::mesh_cache_dir()
        );
        assert_eq!(super::mesh_llm_cache_dir().file_name().unwrap(), "mesh-llm");
    }
}
