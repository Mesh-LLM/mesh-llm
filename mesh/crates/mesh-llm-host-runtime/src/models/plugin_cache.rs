//! Host-owned staging, SHA-256 verification, and atomic cache commits for
//! `model_source.v1` plugins.
//!
//! Plugins never write directly to the Hugging Face cache or local model cache.
//! The host hands each attempt a unique staging directory (`StagingDirGuard`),
//! validates every returned path stays strictly inside that directory, verifies
//! every file's SHA-256 before installing any file, commits atomically into the
//! canonical cache layout, and deletes the staging directory on both success
//! and failure.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use mesh_llm_plugin::model_source::{ModelSourceCachedFile, ModelSourceFetchedFile};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// RAII guard for a unique per-attempt staging directory.
/// Always deletes the staging directory when dropped so failed or cancelled
/// plugin fetches never leave orphaned multi-gigabyte directories on disk.
pub(crate) struct StagingDirGuard {
    path: PathBuf,
}

impl StagingDirGuard {
    pub(crate) fn create_under(base_cache_dir: &Path) -> Result<Self> {
        let staging_root = base_cache_dir.join("plugin-staging");
        std::fs::create_dir_all(&staging_root).with_context(|| {
            format!(
                "Create model-source plugin staging root {}",
                staging_root.display()
            )
        })?;
        let path = staging_root.join(format!("attempt-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path).with_context(|| {
            format!(
                "Create model-source plugin staging directory {}",
                path.display()
            )
        })?;
        Ok(Self { path })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for StagingDirGuard {
    fn drop(&mut self) {
        if self.path.exists()
            && let Err(err) = std::fs::remove_dir_all(&self.path)
        {
            tracing::warn!(
                path = %self.path.display(),
                error = %err,
                "failed to clean up model-source plugin staging directory"
            );
        }
    }
}

/// Verified and committed repo-addressed download in the canonical HF cache.
#[derive(Clone, Debug)]
pub(crate) struct CommittedRepoFiles {
    pub revision: String,
    pub snapshot_dir: PathBuf,
    pub files: BTreeMap<String, PathBuf>,
    pub cached_records: Vec<ModelSourceCachedFile>,
}

/// Verified and committed direct-URI download in the provider-scoped cache.
#[derive(Clone, Debug)]
pub(crate) struct CommittedDirectUriFiles {
    pub primary_path: PathBuf,
    pub paths: Vec<PathBuf>,
    pub cached_records: Vec<ModelSourceCachedFile>,
}

pub(crate) fn is_valid_commit_sha(value: &str) -> bool {
    value.len() == 40 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) fn is_valid_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) fn hf_repo_cache_dir(hf_cache_dir: &Path, repo: &str) -> Result<PathBuf> {
    let mut parts = repo.split('/');
    let (Some(org), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
        bail!("Invalid Hugging Face repository identifier: {repo:?}");
    };
    if org.is_empty() || name.is_empty() || !is_safe_segment(org) || !is_safe_segment(name) {
        bail!("Invalid Hugging Face repository identifier: {repo:?}");
    }
    Ok(hf_cache_dir.join(format!("models--{org}--{name}")))
}

fn is_safe_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && !segment.contains(['/', '\\', '\0'])
        && !segment.chars().any(char::is_control)
}

/// Validate a repository/archive-relative path and normalize to `/`-separated
/// form, rejecting absolute paths, `..`, backslashes, and control characters.
pub(crate) fn validate_relative_path(raw: &str) -> Result<String> {
    if raw.is_empty() || raw.contains(['\\', '\0']) || raw.chars().any(char::is_control) {
        bail!("Invalid relative model file path: {raw:?}");
    }
    let path = Path::new(raw);
    if path.is_absolute() {
        bail!("Model file path must be relative: {raw:?}");
    }
    let mut segments = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => {
                let text = part
                    .to_str()
                    .with_context(|| format!("Non-UTF-8 model file path: {raw:?}"))?;
                if text.is_empty() {
                    bail!("Invalid empty path segment in {raw:?}");
                }
                segments.push(text);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("Model file path escapes target root: {raw:?}");
            }
        }
    }
    if segments.is_empty() {
        bail!("Model file path is empty: {raw:?}");
    }
    Ok(segments.join("/"))
}

/// Resolve a plugin-reported `staged_path` and prove that its canonical target
/// is a regular file strictly inside `dest_dir` (blocking symlink escapes and
/// directory traversal).
pub(crate) fn validate_staged_file(dest_dir: &Path, raw_staged_path: &str) -> Result<PathBuf> {
    if raw_staged_path.trim().is_empty() {
        bail!("Plugin returned an empty staged_path");
    }
    let canonical_dest = std::fs::canonicalize(dest_dir)
        .with_context(|| format!("Canonicalize staging directory {}", dest_dir.display()))?;
    let candidate = {
        let p = Path::new(raw_staged_path);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            canonical_dest.join(p)
        }
    };
    let canonical_file = std::fs::canonicalize(&candidate).with_context(|| {
        format!(
            "Plugin-reported staged file does not exist: {}",
            candidate.display()
        )
    })?;
    if !canonical_file.starts_with(&canonical_dest) {
        bail!(
            "Plugin-reported staged file {} escapes host staging directory {}",
            canonical_file.display(),
            canonical_dest.display()
        );
    }
    let metadata = std::fs::metadata(&canonical_file)
        .with_context(|| format!("Read metadata for staged file {}", canonical_file.display()))?;
    if !metadata.is_file() {
        bail!(
            "Plugin-reported staged path is not a regular file: {}",
            canonical_file.display()
        );
    }
    Ok(canonical_file)
}

/// Look up an already-cached repo file in the canonical HF cache layout.
///
/// Only resolves `None` / `"main"` (via `refs/main`) or an explicit 40-hex
/// commit SHA. Moving branches or tags return `None` so stale `refs/main` bytes
/// are never served under another revision.
pub(crate) fn find_cached_hf_repo_file(
    hf_cache_dir: &Path,
    repo: &str,
    revision: Option<&str>,
    relative_file: &str,
) -> Option<(String, PathBuf)> {
    let repo_dir = hf_repo_cache_dir(hf_cache_dir, repo).ok()?;
    let rel = validate_relative_path(relative_file).ok()?;
    let commit = match revision {
        None | Some("main") => {
            let ref_text = std::fs::read_to_string(repo_dir.join("refs").join("main")).ok()?;
            let trimmed = ref_text.trim();
            if !is_valid_commit_sha(trimmed) {
                return None;
            }
            trimmed.to_ascii_lowercase()
        }
        Some(rev) if is_valid_commit_sha(rev) => rev.to_ascii_lowercase(),
        Some(_) => return None,
    };
    let candidate = repo_dir.join("snapshots").join(&commit).join(&rel);
    let canonical = std::fs::canonicalize(&candidate).ok()?;
    canonical.is_file().then_some((commit, candidate))
}

/// Two-phase SHA-256 verification and atomic commit of plugin-fetched repo
/// files into the canonical Hugging Face cache layout.
///
/// Fails closed if:
/// - `commit_revision` is not a valid 40-hex commit SHA
/// - `fetched_files` is empty or contains duplicate/invalid relative paths
/// - any `staged_path` escapes `dest_dir` or is not a regular file
/// - any file lacks an expected SHA-256 digest (host-supplied takes precedence
///   over plugin-supplied)
/// - any file's computed SHA-256 differs from its expected SHA-256
pub(crate) async fn commit_plugin_repo_files_to_hf_cache(
    hf_cache_dir: &Path,
    repo: &str,
    requested_revision: Option<&str>,
    commit_revision: &str,
    dest_dir: &Path,
    fetched_files: &[ModelSourceFetchedFile],
    host_expected_sha256: &BTreeMap<String, String>,
) -> Result<CommittedRepoFiles> {
    let commit = commit_revision.trim().to_ascii_lowercase();
    if !is_valid_commit_sha(&commit) {
        bail!(
            "Model source plugin returned non-commit revision {commit_revision:?} for {repo}; \
             a 40-character commit SHA is required"
        );
    }
    if fetched_files.is_empty() {
        bail!("Model source plugin returned zero files for {repo}");
    }

    // Phase 1: validate every path and expected SHA-256 before hashing or writing.
    let mut staged_entries = Vec::with_capacity(fetched_files.len());
    let mut seen_rel = BTreeSet::new();
    for entry in fetched_files {
        let rel = validate_relative_path(&entry.relative_path)?;
        if !seen_rel.insert(rel.clone()) {
            bail!("Model source plugin returned duplicate file path {rel:?}");
        }
        let staged = validate_staged_file(dest_dir, &entry.staged_path)?;
        let expected_sha = host_expected_sha256
            .get(&rel)
            .or(entry.sha256.as_ref())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .with_context(|| {
                format!(
                    "Refusing to commit unverified model file {repo}/{rel}: missing expected SHA-256 digest"
                )
            })?;
        if !is_valid_sha256_hex(&expected_sha) {
            bail!("Invalid expected SHA-256 digest {expected_sha:?} for {repo}/{rel}");
        }
        let size_bytes = std::fs::metadata(&staged)?.len();
        staged_entries.push((rel, staged, expected_sha, size_bytes));
    }

    // Phase 1b: hash all staged files in parallel and fail closed on any mismatch
    // before touching the HF cache.
    let mut hash_tasks = tokio::task::JoinSet::new();
    for (idx, (rel, staged, expected_sha, _size)) in staged_entries.iter().enumerate() {
        let rel = rel.clone();
        let staged = staged.clone();
        let expected_sha = expected_sha.clone();
        hash_tasks.spawn_blocking(move || -> Result<usize> {
            let actual = sha256_file(&staged)?;
            if actual != expected_sha {
                bail!("SHA-256 mismatch for {rel}: expected {expected_sha}, got {actual}");
            }
            Ok(idx)
        });
    }
    while let Some(joined) = hash_tasks.join_next().await {
        joined.context("SHA-256 verification task panicked")??;
    }

    // Phase 2: all files verified — install blobs + atomic snapshot symlinks.
    let repo_dir = hf_repo_cache_dir(hf_cache_dir, repo)?;
    let blobs_dir = repo_dir.join("blobs");
    let snapshot_dir = repo_dir.join("snapshots").join(&commit);
    std::fs::create_dir_all(&blobs_dir)?;
    std::fs::create_dir_all(&snapshot_dir)?;

    let mut committed_files = BTreeMap::new();
    let mut cached_records = Vec::with_capacity(staged_entries.len());
    for (rel, staged, expected_sha, size_bytes) in staged_entries {
        let blob_path = blobs_dir.join(&expected_sha);
        install_file_atomically(&staged, &blob_path)?;

        let snapshot_path = snapshot_dir.join(&rel);
        if let Some(parent) = snapshot_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let depth = rel.split('/').count();
        let mut rel_target = PathBuf::new();
        for _ in 0..=depth {
            rel_target.push("..");
        }
        rel_target.push("blobs");
        rel_target.push(&expected_sha);
        install_symlink_or_copy_atomically(&rel_target, &blob_path, &snapshot_path)?;

        cached_records.push(ModelSourceCachedFile {
            relative_path: rel.clone(),
            cached_path: snapshot_path.display().to_string(),
            sha256: Some(expected_sha),
            size_bytes: Some(size_bytes),
        });
        committed_files.insert(rel, snapshot_path);
    }

    if matches!(requested_revision, None | Some("main")) {
        let refs_dir = repo_dir.join("refs");
        std::fs::create_dir_all(&refs_dir)?;
        write_file_atomically(&refs_dir.join("main"), commit.as_bytes())?;
    }

    Ok(CommittedRepoFiles {
        revision: commit,
        snapshot_dir,
        files: committed_files,
        cached_records,
    })
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct DirectUriCacheMeta {
    plugin: String,
    content_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    default_primary_path: Option<String>,
    #[serde(default)]
    files: BTreeMap<String, DirectUriCachedEntry>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DirectUriCachedEntry {
    sha256: String,
    size_bytes: u64,
}

fn direct_uri_cache_dir(
    mesh_cache_dir: &Path,
    plugin_name: &str,
    content_id: &str,
) -> Result<PathBuf> {
    let safe_plugin = plugin_name.trim().to_ascii_lowercase();
    let safe_id = content_id.trim();
    if !is_safe_segment(&safe_plugin) || !is_safe_segment(safe_id) {
        bail!("Invalid plugin direct-URI cache key ({plugin_name:?}, {content_id:?})");
    }
    Ok(mesh_cache_dir
        .join("plugin-sources")
        .join(safe_plugin)
        .join(safe_id))
}

/// Commit a local direct-URI plugin fetch into the provider-scoped cache,
/// merging `source-meta.json` atomically so fetching file A then file B under
/// the same `content_id` preserves both entries.
pub(crate) async fn commit_plugin_direct_uri_files_to_cache(
    mesh_cache_dir: &Path,
    plugin_name: &str,
    content_id: &str,
    dest_dir: &Path,
    fetched_files: &[ModelSourceFetchedFile],
    primary_relative_path: Option<&str>,
    record_as_default: bool,
) -> Result<CommittedDirectUriFiles> {
    if fetched_files.is_empty() {
        bail!("Model source plugin '{plugin_name}' returned zero files");
    }
    let entry_dir = direct_uri_cache_dir(mesh_cache_dir, plugin_name, content_id)?;
    let files_dir = entry_dir.join("files");
    std::fs::create_dir_all(&files_dir)?;

    let mut validated = Vec::with_capacity(fetched_files.len());
    let mut seen = BTreeSet::new();
    for entry in fetched_files {
        let rel = validate_relative_path(&entry.relative_path)?;
        if !seen.insert(rel.clone()) {
            bail!("Model source plugin '{plugin_name}' returned duplicate file {rel:?}");
        }
        let staged = validate_staged_file(dest_dir, &entry.staged_path)?;
        let expected_sha = entry
            .sha256
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        if let Some(sha) = expected_sha.as_deref()
            && !is_valid_sha256_hex(sha)
        {
            bail!("Invalid SHA-256 digest {sha:?} for {rel}");
        }
        let size_bytes = std::fs::metadata(&staged)?.len();
        validated.push((rel, staged, expected_sha, size_bytes));
    }

    // Hash all files (verifying optional plugin-provided SHA-256).
    let mut hash_tasks = tokio::task::JoinSet::new();
    for (idx, (rel, staged, expected_sha, _size)) in validated.iter().enumerate() {
        let rel = rel.clone();
        let staged = staged.clone();
        let expected_sha = expected_sha.clone();
        hash_tasks.spawn_blocking(move || -> Result<(usize, String)> {
            let actual = sha256_file(&staged)?;
            if let Some(expected) = expected_sha
                && actual != expected
            {
                bail!("SHA-256 mismatch for {rel}: expected {expected}, got {actual}");
            }
            Ok((idx, actual))
        });
    }
    let mut computed_hashes = vec![String::new(); validated.len()];
    while let Some(joined) = hash_tasks.join_next().await {
        let (idx, sha) = joined.context("SHA-256 task panicked")??;
        computed_hashes[idx] = sha;
    }

    let meta_path = entry_dir.join("source-meta.json");
    let mut meta: DirectUriCacheMeta = std::fs::read_to_string(&meta_path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_else(|| DirectUriCacheMeta {
            plugin: plugin_name.to_ascii_lowercase(),
            content_id: content_id.to_string(),
            default_primary_path: None,
            files: BTreeMap::new(),
        });
    // Prune stale entries no longer present on disk.
    meta.files.retain(|rel, _| files_dir.join(rel).is_file());

    let mut installed_paths = Vec::with_capacity(validated.len());
    let mut cached_records = Vec::with_capacity(validated.len());
    for ((rel, staged, _expected, size_bytes), sha) in validated.into_iter().zip(computed_hashes) {
        let target = files_dir.join(&rel);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        install_file_atomically(&staged, &target)?;
        meta.files.insert(
            rel.clone(),
            DirectUriCachedEntry {
                sha256: sha.clone(),
                size_bytes,
            },
        );
        cached_records.push(ModelSourceCachedFile {
            relative_path: rel,
            cached_path: target.display().to_string(),
            sha256: Some(sha),
            size_bytes: Some(size_bytes),
        });
        installed_paths.push(target);
    }

    let resolved_primary_rel = primary_relative_path
        .and_then(|raw| validate_relative_path(raw).ok())
        .filter(|rel| files_dir.join(rel).is_file())
        .or_else(|| {
            cached_records
                .first()
                .map(|record| record.relative_path.clone())
        })
        .context("No committed file available as primary model path")?;

    if record_as_default {
        meta.default_primary_path = Some(resolved_primary_rel.clone());
    }
    write_file_atomically(&meta_path, &serde_json::to_vec_pretty(&meta)?)?;

    Ok(CommittedDirectUriFiles {
        primary_path: files_dir.join(&resolved_primary_rel),
        paths: installed_paths,
        cached_records,
    })
}

/// Look up an already-cached direct-URI download for `(plugin_name, content_id)`.
pub(crate) fn lookup_cached_plugin_direct_uri(
    mesh_cache_dir: &Path,
    plugin_name: &str,
    content_id: &str,
    requested_file: Option<&str>,
) -> Option<CommittedDirectUriFiles> {
    let entry_dir = direct_uri_cache_dir(mesh_cache_dir, plugin_name, content_id).ok()?;
    let files_dir = entry_dir.join("files");
    let raw = std::fs::read_to_string(entry_dir.join("source-meta.json")).ok()?;
    let meta: DirectUriCacheMeta = serde_json::from_str(&raw).ok()?;

    let primary_rel = match requested_file {
        Some(selector) => {
            let trimmed = selector.trim();
            if trimmed.is_empty() {
                meta.default_primary_path.clone()?
            } else {
                let normalized = validate_relative_path(trimmed).ok();
                if let Some(exact) = normalized
                    && meta.files.contains_key(&exact)
                {
                    exact
                } else {
                    let needle = trimmed.to_ascii_lowercase();
                    meta.files
                        .keys()
                        .find(|rel| rel.to_ascii_lowercase().contains(&needle))?
                        .clone()
                }
            }
        }
        None => meta.default_primary_path.clone()?,
    };

    let primary_path = files_dir.join(&primary_rel);
    if !primary_path.is_file() {
        return None;
    }
    let mut paths = Vec::new();
    let mut cached_records = Vec::new();
    for (rel, entry) in &meta.files {
        let p = files_dir.join(rel);
        if p.is_file() {
            cached_records.push(ModelSourceCachedFile {
                relative_path: rel.clone(),
                cached_path: p.display().to_string(),
                sha256: Some(entry.sha256.clone()),
                size_bytes: Some(entry.size_bytes),
            });
            paths.push(p);
        }
    }
    Some(CommittedDirectUriFiles {
        primary_path,
        paths,
        cached_records,
    })
}

pub(crate) fn sha256_file(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("Open file for SHA-256 verification: {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn install_file_atomically(src: &Path, dst: &Path) -> Result<()> {
    if dst.is_file() {
        return Ok(());
    }
    let parent = dst.parent().context("destination path has no parent")?;
    std::fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(".tmp-{}", uuid::Uuid::new_v4()));
    if std::fs::rename(src, &tmp).is_err() {
        std::fs::copy(src, &tmp).with_context(|| {
            format!(
                "Copy staged file {} into cache temp {}",
                src.display(),
                tmp.display()
            )
        })?;
    }
    if let Err(err) = std::fs::rename(&tmp, dst) {
        let _ = std::fs::remove_file(&tmp);
        if dst.is_file() {
            return Ok(());
        }
        return Err(err).with_context(|| format!("Install blob {}", dst.display()));
    }
    Ok(())
}

fn install_symlink_or_copy_atomically(
    relative_target: &Path,
    blob_path: &Path,
    link_path: &Path,
) -> Result<()> {
    let parent = link_path.parent().context("snapshot path has no parent")?;
    let tmp = parent.join(format!(".link-{}", uuid::Uuid::new_v4()));
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(relative_target, &tmp).with_context(|| {
            format!(
                "Create temporary snapshot symlink {} -> {}",
                tmp.display(),
                relative_target.display()
            )
        })?;
    }
    #[cfg(not(unix))]
    {
        let _ = relative_target;
        if std::fs::hard_link(blob_path, &tmp).is_err() {
            std::fs::copy(blob_path, &tmp)?;
        }
    }
    let _ = blob_path;
    if let Err(err) = std::fs::rename(&tmp, link_path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("Install snapshot entry {}", link_path.display()));
    }
    Ok(())
}

fn write_file_atomically(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().context("target file has no parent")?;
    let tmp = parent.join(format!(".tmp-{}", uuid::Uuid::new_v4()));
    std::fs::write(&tmp, bytes)?;
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("Write {}", path.display()));
    }
    Ok(())
}
