//! Content names for local GGUF files that belong to no Hugging Face repository.
//!
//! Skippy names such a file after its path, size and modification time. A load
//! hashes the file, and from then on it also has the name it is served under.
use crate::hash_cache;
use skippy_api::{hash_cache::file_ctime_nanos, source::direct_gguf_source_paths};
use skippy_model_hf::store::local;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::SystemTime;

const CONTENT_REF_PREFIX: &str = "local-gguf/sha256-";

pub fn content_ref(sha256: &str) -> String {
    format!("{CONTENT_REF_PREFIX}{sha256}")
}

/// Whether `model_ref` holds a whole digest. Skippy's path-derived names hold 16 digits.
pub fn is_content_ref(model_ref: &str) -> bool {
    digit_count(model_ref) == Some(64)
}

/// Whether `model_ref` names a local GGUF, by its content or by its path. A Hugging Face
/// repository can have an owner called `local-gguf` too.
pub fn is_local_gguf_ref(model_ref: &str) -> bool {
    matches!(digit_count(model_ref), Some(16 | 64))
}

/// How many digits a generated name holds. They are always in lower case.
fn digit_count(model_ref: &str) -> Option<usize> {
    let digits = model_ref.strip_prefix(CONTENT_REF_PREFIX)?;
    digits
        .bytes()
        .all(|digit| matches!(digit, b'0'..=b'9' | b'a'..=b'f'))
        .then_some(digits.len())
}

/// The content name of `path` if a load has hashed it and it is unchanged since.
/// Never hashes the file itself.
pub fn content_ref_for_path(path: &Path) -> Option<String> {
    hash_cache::recorded_digest(path).map(|digest| content_ref(&digest))
}

/// Size, modification time and change time of each file of a GGUF.
type FileStates = Vec<(u64, Option<SystemTime>, Option<i128>)>;

/// The file each content name is served from, and its state when it was registered.
static SERVED: Mutex<BTreeMap<String, (PathBuf, Option<FileStates>)>> = Mutex::new(BTreeMap::new());

/// Let the content name `model_ref` find `path` until that file changes. This needs no
/// recorded digest, which a sharded set or a node without a digest cache doesn't have.
pub fn remember_served_file(model_ref: &str, path: &Path) {
    if is_content_ref(model_ref) {
        let served = (path.to_path_buf(), file_states(path));
        SERVED
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(model_ref.to_string(), served);
    }
}

fn unchanged_served_file(model_ref: &str) -> Option<PathBuf> {
    let (path, states) = SERVED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(model_ref)?
        .clone();
    (states.is_some() && file_states(&path) == states).then_some(path)
}

fn file_states(path: &Path) -> Option<FileStates> {
    let state = |file: &PathBuf| {
        let metadata = file.metadata().ok()?;
        Some((
            metadata.len(),
            metadata.modified().ok(),
            file_ctime_nanos(&metadata),
        ))
    };
    direct_gguf_source_paths(path)
        .ok()?
        .iter()
        .map(state)
        .collect()
}

/// The unchanged file whose content `model_ref` names: the one served under that name, or
/// one in the model cache with a recorded digest.
pub fn path_for_content_ref(model_ref: &str) -> Option<PathBuf> {
    if !is_content_ref(model_ref) {
        return None;
    }
    if let Some(path) = unchanged_served_file(model_ref) {
        return Some(path);
    }
    let root = local::huggingface_hub_cache_dir();
    local::direct_hf_cache_root_gguf_paths(&root)
        .into_iter()
        .chain(local::scan_hf_cache_fast(&root))
        .find(|path| content_ref_for_path(path).as_deref() == Some(model_ref))
}

/// Skippy's lookup, which also finds a local GGUF by its content name. Like Skippy's, it
/// returns a path that doesn't exist if it finds no file.
pub fn find_model_path(model_ref: &str) -> PathBuf {
    if !is_content_ref(model_ref) {
        return local::find_model_path(model_ref);
    }
    // Skippy would return the file last served under this name, even with other content.
    path_for_content_ref(model_ref)
        .unwrap_or_else(|| local::huggingface_hub_cache_dir().join(format!("{model_ref}.gguf")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_lower_case_digest_makes_a_generated_name() {
        for (digits, content, local) in [
            ("a1".repeat(32), true, true),
            ("a1".repeat(8), false, true),
            ("a1".repeat(20), false, false),
            ("g1".repeat(32), false, false),
            ("g1".repeat(8), false, false),
            ("A1".repeat(32), false, false),
        ] {
            let name = content_ref(&digits);
            assert_eq!(is_content_ref(&name), content, "{name}");
            assert_eq!(is_local_gguf_ref(&name), local, "{name}");
        }
    }
}
