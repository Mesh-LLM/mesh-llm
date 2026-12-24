//! Content names for local GGUF files that belong to no Hugging Face repository.
//!
//! Skippy names such a file after its path, size and modification time. A load
//! hashes the file, and from then on it also has the name it is served under.
use crate::hash_cache;
use skippy_model_hf::store::local;
use std::path::{Path, PathBuf};

const CONTENT_REF_PREFIX: &str = "local-gguf/sha256-";

pub fn content_ref(sha256: &str) -> String {
    format!("{CONTENT_REF_PREFIX}{sha256}")
}

/// Whether `model_ref` holds a whole digest. Skippy's path-derived names hold 16 digits.
pub fn is_content_ref(model_ref: &str) -> bool {
    model_ref
        .strip_prefix(CONTENT_REF_PREFIX)
        .is_some_and(|digest| digest.len() == 64)
}

/// Whether `model_ref` names a local GGUF, by its content or by its path. A Hugging Face
/// repository can have an owner called `local-gguf` too.
pub fn is_local_gguf_ref(model_ref: &str) -> bool {
    model_ref
        .strip_prefix(CONTENT_REF_PREFIX)
        .is_some_and(|digits| matches!(digits.len(), 16 | 64))
}

/// The content name of `path` if a load has hashed it and it is unchanged since.
/// Never hashes the file itself.
pub fn content_ref_for_path(path: &Path) -> Option<String> {
    hash_cache::recorded_digest(path).map(|digest| content_ref(&digest))
}

/// The file in the model cache whose recorded content `model_ref` names.
pub fn path_for_content_ref(model_ref: &str) -> Option<PathBuf> {
    if !is_content_ref(model_ref) {
        return None;
    }
    let root = local::huggingface_hub_cache_dir();
    local::direct_hf_cache_root_gguf_paths(&root)
        .into_iter()
        .chain(local::scan_hf_cache_fast(&root))
        .find(|path| content_ref_for_path(path).as_deref() == Some(model_ref))
}

/// Skippy's lookup, which also finds a local GGUF by its content name.
pub fn find_model_path(model_ref: &str) -> PathBuf {
    let path = local::find_model_path(model_ref);
    if path.exists() {
        return path;
    }
    path_for_content_ref(model_ref).unwrap_or(path)
}
