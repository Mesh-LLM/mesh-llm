//! Mesh policy for the shared advisory source-digest cache.
use skippy_api::hash_cache::{SidecarDigestCache, file_ctime_nanos, file_mtime_nanos};
use std::fs::Metadata;
use std::path::{Path, PathBuf};
const CACHE_DIR_ENV: &str = "MESH_LLM_HASH_CACHE_DIR";
/// Resolve the default cache location.
///
/// Precedence:
/// 1. `MESH_LLM_HASH_CACHE_DIR` environment variable
/// 2. `~/.mesh-llm/cache/hashes`
/// 3. `None` (caching disabled, digests are always recomputed)
pub fn open_default() -> Option<SidecarDigestCache> {
    if let Some(dir) = std::env::var_os(CACHE_DIR_ENV).filter(|dir| !dir.is_empty()) {
        return Some(SidecarDigestCache::open_in(PathBuf::from(dir)));
    }
    Some(SidecarDigestCache::open_in(default_dir()?))
}

/// The digest recorded for `path`, if the file is unchanged since it was hashed.
///
/// shortcut: Skippy's `file_ctime_nanos` reads no change time on Windows, so there a file
/// swapped for one of the same size and modification time keeps its old digest until a load
/// hashes it, and a runtime load by the old content name still serves it under that name.
/// Lift this in Skippy, which writes the cache's other records.
pub(crate) fn recorded_digest(path: &Path) -> Option<String> {
    let path = path.canonicalize().ok()?;
    let metadata = path.metadata().ok()?;
    open_default()?.lookup(
        &path,
        metadata.len(),
        file_mtime_nanos(&metadata)?,
        file_ctime_nanos(&metadata),
    )
}

/// Record the digest of `path`. `metadata` must be from before the file was hashed,
/// so that a file changed meanwhile misses.
pub(crate) fn record_digest(path: &Path, metadata: &Metadata, sha256: &str) {
    if let (Some(cache), Some(mtime)) = (open_default(), file_mtime_nanos(metadata)) {
        cache.store(
            path,
            metadata.len(),
            mtime,
            file_ctime_nanos(metadata),
            sha256,
        );
    }
}

/// The default location, `~/.mesh-llm/cache/hashes`.
#[cfg(not(any(test, feature = "test-support")))]
fn default_dir() -> Option<PathBuf> {
    Some(
        dirs::home_dir()?
            .join(".mesh-llm")
            .join("cache")
            .join("hashes"),
    )
}

/// Under test there is no default location. Package verification runs
/// through `open_default`, so its tests used to leave entries keyed to
/// already deleted temp fixtures in the developer's real cache on every
/// run. A test that exercises caching opens an explicit directory through
/// `open_in`, and `MESH_LLM_HASH_CACHE_DIR` above still redirects the
/// default for a test that wants it.
#[cfg(any(test, feature = "test-support"))]
fn default_dir() -> Option<PathBuf> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_default_cache_never_reaches_the_real_home_under_test() {
        // Measured on Windows 11 before this guard: one full run of the crate's
        // tests wrote six entries into `~/.mesh-llm/cache/hashes`, every one
        // keyed to a temp fixture that no longer existed. An explicit
        // directory in the environment is the one override that still applies.
        if std::env::var_os(CACHE_DIR_ENV).is_none() {
            assert!(open_default().is_none());
        }
    }
}
