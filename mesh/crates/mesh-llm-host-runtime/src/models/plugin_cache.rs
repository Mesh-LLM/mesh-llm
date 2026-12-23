//! Host-owned staging, TOCTOU-safe SHA-256 verification, and atomic cache
//! commits for `model_source.v1` plugins.
//!
//! Plugins never write directly to the Hugging Face cache or local model cache.
//! The host hands each attempt a unique staging directory (`StagingDirGuard`),
//! validates every returned path stays strictly inside that directory, verifies
//! the exact requested file set and pinned commit SHA before copying, copies
//! each file into a host-owned temporary inode while computing SHA-256 on
//! `spawn_blocking` (preventing post-verify mutation by an open plugin fd or
//! hardlink), commits atomically into the canonical cache layout, and deletes
//! the staging directory on both success and failure.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, bail};
use mesh_llm_plugin::model_source::{ModelSourceCachedFile, ModelSourceFetchedFile};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Stale staging directories left behind by a hard crash are swept after 24 h.
const STALE_STAGING_AGE: Duration = Duration::from_secs(24 * 60 * 60);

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
        sweep_stale_staging_dirs(&staging_root);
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

fn sweep_stale_staging_dirs(staging_root: &Path) {
    let Ok(entries) = std::fs::read_dir(staging_root) else {
        return;
    };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with("attempt-") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let Ok(modified) = meta.modified() else {
            continue;
        };
        if now.duration_since(modified).unwrap_or(Duration::ZERO) >= STALE_STAGING_AGE {
            let _ = std::fs::remove_dir_all(&path);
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
    pub primary_relative_path: String,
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
    if !is_safe_segment(org) || !is_safe_segment(name) {
        bail!("Invalid Hugging Face repository identifier: {repo:?}");
    }
    Ok(hf_cache_dir.join(format!("models--{org}--{name}")))
}

fn is_safe_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && !segment.contains(['/', '\\', ':', '\0'])
        && !segment.chars().any(char::is_control)
}

/// Validate a safe single-segment git ref name (`main`, `v2`, `release-1`) for
/// `refs/<name>` caching, rejecting path traversal, slashes, and colons.
fn safe_ref_name(revision: &str) -> Option<&str> {
    let trimmed = revision.trim();
    if is_valid_commit_sha(trimmed) {
        return None;
    }
    is_safe_segment(trimmed).then_some(trimmed)
}

/// Validate a repository/archive-relative path and normalize to `/`-separated
/// form, rejecting absolute paths, `..`, backslashes, colons, and control chars.
pub(crate) fn validate_relative_path(raw: &str) -> Result<String> {
    if raw.is_empty() || raw.contains(['\\', ':', '\0']) || raw.chars().any(char::is_control) {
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
                if !is_safe_segment(text) {
                    bail!("Invalid path segment {text:?} in {raw:?}");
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
/// - For a 40-hex commit SHA: reads `snapshots/<commit>/<file>` directly.
/// - For `None` or a safe branch/tag ref name (e.g. `"main"`, `"v2"`): reads
///   `refs/<ref>` (which must contain a valid 40-hex commit SHA) and looks up
///   `snapshots/<commit>/<file>`. Never falls back to `refs/main` for another
///   branch or tag.
pub(crate) fn find_cached_hf_repo_file(
    hf_cache_dir: &Path,
    repo: &str,
    revision: Option<&str>,
    relative_file: &str,
) -> Option<(String, PathBuf)> {
    let repo_dir = hf_repo_cache_dir(hf_cache_dir, repo).ok()?;
    let rel = validate_relative_path(relative_file).ok()?;
    let commit = match revision {
        Some(rev) if is_valid_commit_sha(rev) => rev.to_ascii_lowercase(),
        None => read_valid_ref_commit(&repo_dir, "main")?,
        Some(rev) => {
            let ref_name = safe_ref_name(rev)?;
            read_valid_ref_commit(&repo_dir, ref_name)?
        }
    };
    let candidate = repo_dir.join("snapshots").join(&commit).join(&rel);
    let canonical = std::fs::canonicalize(&candidate).ok()?;
    canonical.is_file().then_some((commit, candidate))
}

fn read_valid_ref_commit(repo_dir: &Path, ref_name: &str) -> Option<String> {
    let ref_text = std::fs::read_to_string(repo_dir.join("refs").join(ref_name)).ok()?;
    let trimmed = ref_text.trim();
    is_valid_commit_sha(trimmed).then(|| trimmed.to_ascii_lowercase())
}

/// Guard ensuring temporary host-owned `.verify-*` files are deleted if
/// verification or commit aborts partway through.
struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Copy `src` into a brand-new host-owned file `dst` while computing SHA-256
/// in one streaming pass. Because `dst` is a freshly created inode never opened
/// by the plugin, the plugin cannot mutate its contents after verification.
fn copy_to_host_temp_and_hash(src: &Path, dst: &Path) -> Result<(String, u64)> {
    let mut reader = std::fs::File::open(src)
        .with_context(|| format!("Open staged file for verification: {}", src.display()))?;
    let mut writer = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dst)
        .with_context(|| format!("Create host verification temp file {}", dst.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut total = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        writer.write_all(&buf[..n])?;
        total += n as u64;
    }
    writer.sync_all()?;
    Ok((hex::encode(hasher.finalize()), total))
}

/// Inputs for [`commit_plugin_repo_files_to_hf_cache`].
pub(crate) struct RepoCacheCommitRequest<'a> {
    pub hf_cache_dir: &'a Path,
    pub repo: &'a str,
    pub requested_revision: Option<&'a str>,
    pub commit_revision: &'a str,
    pub dest_dir: &'a Path,
    pub fetched_files: &'a [ModelSourceFetchedFile],
    pub expected_relative_files: &'a BTreeSet<String>,
    pub host_expected_sha256: &'a BTreeMap<String, String>,
    pub require_host_digests: bool,
}

/// Two-phase TOCTOU-safe SHA-256 verification and atomic commit of
/// plugin-fetched repo files into the canonical Hugging Face cache layout.
///
/// Fails closed if:
/// - `commit_revision` is not a valid 40-hex commit SHA
/// - `requested_revision` is a 40-hex commit SHA that differs from `commit_revision`
/// - `fetched_files` does not match `expected_relative_files` (missing required
///   files OR unrequested extra files)
/// - any `staged_path` escapes `dest_dir` or is not a regular file
/// - any file lacks an expected SHA-256 digest (`require_host_digests` enforces
///   that every digest comes from `host_expected_sha256`, never the plugin)
/// - any file's computed SHA-256 differs from its expected SHA-256
pub(crate) async fn commit_plugin_repo_files_to_hf_cache(
    request: RepoCacheCommitRequest<'_>,
) -> Result<CommittedRepoFiles> {
    let RepoCacheCommitRequest {
        hf_cache_dir,
        repo,
        requested_revision,
        commit_revision,
        dest_dir,
        fetched_files,
        expected_relative_files,
        host_expected_sha256,
        require_host_digests,
    } = request;
    let commit = commit_revision.trim().to_ascii_lowercase();
    if !is_valid_commit_sha(&commit) {
        bail!(
            "Model source plugin returned non-commit revision {commit_revision:?} for {repo}; \
             a 40-character commit SHA is required"
        );
    }
    if let Some(req_rev) = requested_revision
        && is_valid_commit_sha(req_rev)
        && !req_rev.eq_ignore_ascii_case(&commit)
    {
        bail!(
            "Model source plugin returned commit {commit} for {repo}, \
             which does not match requested pinned commit {req_rev}"
        );
    }
    if fetched_files.is_empty() {
        bail!("Model source plugin returned zero files for {repo}");
    }

    // Phase 1: validate paths, exact requested file set, and expected SHA-256s
    // BEFORE copying or touching the HF cache.
    let mut staged_entries = Vec::with_capacity(fetched_files.len());
    let mut seen_rel = BTreeSet::new();
    for entry in fetched_files {
        let rel = validate_relative_path(&entry.relative_path)?;
        if !seen_rel.insert(rel.clone()) {
            bail!("Model source plugin returned duplicate file path {rel:?}");
        }
        if !expected_relative_files.is_empty() && !expected_relative_files.contains(&rel) {
            bail!(
                "Model source plugin returned unrequested file {rel:?} for {repo}; \
                 refusing to commit unexpected files"
            );
        }
        let staged = validate_staged_file(dest_dir, &entry.staged_path)?;
        let expected_sha = if require_host_digests {
            host_expected_sha256
                .get(&rel)
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .with_context(|| {
                    format!(
                        "Refusing to commit {repo}/{rel}: host-authoritative SHA-256 digest is required"
                    )
                })?
        } else {
            host_expected_sha256
                .get(&rel)
                .or(entry.sha256.as_ref())
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .with_context(|| {
                    format!(
                        "Refusing to commit unverified model file {repo}/{rel}: missing expected SHA-256 digest"
                    )
                })?
        };
        if !is_valid_sha256_hex(&expected_sha) {
            bail!("Invalid expected SHA-256 digest {expected_sha:?} for {repo}/{rel}");
        }
        staged_entries.push((rel, staged, expected_sha));
    }

    for required in expected_relative_files {
        if !seen_rel.contains(required) {
            bail!(
                "Model source plugin omitted required file {required:?} for {repo}; \
                 aborting before cache commit"
            );
        }
    }

    let repo_dir = hf_repo_cache_dir(hf_cache_dir, repo)?;
    let blobs_dir = repo_dir.join("blobs");
    let snapshot_dir = repo_dir.join("snapshots").join(&commit);
    std::fs::create_dir_all(&blobs_dir)?;
    std::fs::create_dir_all(&snapshot_dir)?;
    sweep_stale_verify_temps(&blobs_dir);

    // Phase 1b: copy every staged file into a host-owned temp inode inside
    // `blobs/` and verify SHA-256 on blocking worker threads before installing
    // any blob or snapshot symlink. Each temp file is owned by a per-file
    // `TempFileGuard` until its rename succeeds.
    let mut verify_tasks = tokio::task::JoinSet::new();
    for (idx, (rel, staged, expected_sha)) in staged_entries.iter().enumerate() {
        let temp_blob = blobs_dir.join(format!(".verify-{}", uuid::Uuid::new_v4()));
        let rel = rel.clone();
        let staged = staged.clone();
        let expected_sha = expected_sha.clone();
        verify_tasks.spawn_blocking(move || -> Result<(usize, TempFileGuard, u64)> {
            let guard = TempFileGuard::new(temp_blob);
            let (actual, size_bytes) = copy_to_host_temp_and_hash(&staged, guard.path())?;
            if actual != expected_sha {
                bail!("SHA-256 mismatch for {rel}: expected {expected_sha}, got {actual}");
            }
            Ok((idx, guard, size_bytes))
        });
    }
    let mut verified_blobs: Vec<Option<(TempFileGuard, u64)>> =
        (0..staged_entries.len()).map(|_| None).collect();
    while let Some(joined) = verify_tasks.join_next().await {
        let (idx, guard, size_bytes) = joined.context("SHA-256 verification task panicked")??;
        verified_blobs[idx] = Some((guard, size_bytes));
    }

    // Phase 2: all host-owned temp blobs are verified — install blobs +
    // snapshot symlinks on a blocking thread so async workers never stall.
    let requested_ref = requested_revision.unwrap_or("main").to_string();
    let repo_dir_clone = repo_dir.clone();
    let blobs_dir_clone = blobs_dir.clone();
    let snapshot_dir_clone = snapshot_dir.clone();
    let commit_clone = commit.clone();
    let install_plan: Vec<(String, TempFileGuard, String, u64)> = staged_entries
        .into_iter()
        .zip(verified_blobs)
        .map(|((rel, _staged, sha), verified)| {
            let (guard, size) = verified.expect("all verification tasks completed");
            (rel, guard, sha, size)
        })
        .collect();

    let (committed_files, cached_records) = tokio::task::spawn_blocking(move || {
        install_verified_hf_blobs(
            &repo_dir_clone,
            &blobs_dir_clone,
            &snapshot_dir_clone,
            &commit_clone,
            &requested_ref,
            install_plan,
        )
    })
    .await
    .context("HF cache install task panicked")??;

    Ok(CommittedRepoFiles {
        revision: commit,
        snapshot_dir,
        files: committed_files,
        cached_records,
    })
}

fn install_verified_hf_blobs(
    repo_dir: &Path,
    blobs_dir: &Path,
    snapshot_dir: &Path,
    commit: &str,
    requested_ref: &str,
    install_plan: Vec<(String, TempFileGuard, String, u64)>,
) -> Result<(BTreeMap<String, PathBuf>, Vec<ModelSourceCachedFile>)> {
    let mut committed_files = BTreeMap::new();
    let mut cached_records = Vec::with_capacity(install_plan.len());
    for (rel, mut temp_guard, expected_sha, size_bytes) in install_plan {
        let blob_path = blobs_dir.join(&expected_sha);
        std::fs::rename(temp_guard.path(), &blob_path)
            .with_context(|| format!("Install blob {}", blob_path.display()))?;
        temp_guard.disarm();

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

    if let Some(ref_name) = safe_ref_name(requested_ref) {
        let refs_dir = repo_dir.join("refs");
        std::fs::create_dir_all(&refs_dir)?;
        write_file_atomically(&refs_dir.join(ref_name), commit.as_bytes())?;
    }

    Ok((committed_files, cached_records))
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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct DirectUriAliasRecord {
    pub(crate) content_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) primary_relative_path: Option<String>,
}

fn direct_uri_plugin_dir(mesh_cache_dir: &Path, plugin_name: &str) -> Result<PathBuf> {
    let safe_plugin = plugin_name.trim().to_ascii_lowercase();
    if !is_safe_segment(&safe_plugin) {
        bail!("Invalid plugin direct-URI cache plugin name ({plugin_name:?})");
    }
    Ok(mesh_cache_dir.join("plugin-sources").join(safe_plugin))
}

fn hash_cache_key_segment(prefix: &str, value: &str) -> String {
    let digest = Sha256::digest(value.as_bytes());
    format!("{prefix}-{}", hex::encode(digest))
}

fn direct_uri_cache_dir(
    mesh_cache_dir: &Path,
    plugin_name: &str,
    content_id: &str,
) -> Result<PathBuf> {
    let trimmed = content_id.trim();
    if trimmed.is_empty() {
        bail!("Invalid empty plugin direct-URI content_id for '{plugin_name}'");
    }
    // Hash the content_id so arbitrary provider identifiers (OCI `sha256:...`
    // digests, S3 ETags with quotes/slashes, BT infohashes, NAS paths) are
    // always valid, collision-free directory names on every OS.
    let dir_name = hash_cache_key_segment("id", trimmed);
    Ok(direct_uri_plugin_dir(mesh_cache_dir, plugin_name)?.join(dir_name))
}

/// Record a persistent pointer from `request_key` (keyed by provider, full URI,
/// and optional selector) to `(content_id, primary_relative_path)` so subsequent
/// online and offline lookups return the exact cached primary file without
/// colliding across selectors or distinct URIs that share a `content_id`.
pub(crate) fn record_direct_uri_alias(
    mesh_cache_dir: &Path,
    plugin_name: &str,
    request_key: &str,
    content_id: &str,
    primary_relative_path: &str,
) -> Result<()> {
    let plugin_dir = direct_uri_plugin_dir(mesh_cache_dir, plugin_name)?;
    std::fs::create_dir_all(&plugin_dir)?;
    let validated_primary = validate_relative_path(primary_relative_path)?;
    let alias_path = plugin_dir.join(format!(
        "{}.ref.json",
        hash_cache_key_segment("uri", request_key)
    ));
    let payload = serde_json::to_vec_pretty(&DirectUriAliasRecord {
        content_id: content_id.trim().to_string(),
        primary_relative_path: Some(validated_primary),
    })?;
    write_file_atomically(&alias_path, &payload)
}

/// Resolve a previously recorded `request_key -> (content_id, primary_relative_path)`
/// alias if present.
pub(crate) fn resolve_direct_uri_alias(
    mesh_cache_dir: &Path,
    plugin_name: &str,
    request_key: &str,
) -> Option<DirectUriAliasRecord> {
    let plugin_dir = direct_uri_plugin_dir(mesh_cache_dir, plugin_name).ok()?;
    let alias_path = plugin_dir.join(format!(
        "{}.ref.json",
        hash_cache_key_segment("uri", request_key)
    ));
    let raw = std::fs::read_to_string(alias_path).ok()?;
    let record: DirectUriAliasRecord = serde_json::from_str(&raw).ok()?;
    let trimmed = record.content_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    let primary_relative_path = record
        .primary_relative_path
        .as_deref()
        .and_then(|rel| validate_relative_path(rel).ok());
    Some(DirectUriAliasRecord {
        content_id: trimmed.to_string(),
        primary_relative_path,
    })
}

fn sweep_stale_verify_temps_across_plugin(plugin_dir: &Path) {
    let Ok(entries) = std::fs::read_dir(plugin_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_str().is_some_and(|s| s.starts_with("id-")) {
            continue;
        }
        let verify_dir = entry.path().join(".verify");
        if verify_dir.is_dir() {
            sweep_stale_verify_temps(&verify_dir);
        }
    }
}

fn sweep_stale_verify_temps(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.starts_with(".verify-") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let age = meta
            .modified()
            .ok()
            .and_then(|mtime| now.duration_since(mtime).ok())
            .unwrap_or(Duration::ZERO);
        if age >= STALE_STAGING_AGE {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// Input parameters for committing a direct-URI plugin fetch into the cache.
pub(crate) struct DirectUriCommitRequest<'a> {
    pub mesh_cache_dir: &'a Path,
    pub plugin_name: &'a str,
    pub content_id: &'a str,
    pub dest_dir: &'a Path,
    pub fetched_files: &'a [ModelSourceFetchedFile],
    pub primary_relative_path: Option<&'a str>,
    pub requested_selector: Option<&'a str>,
}

/// Commit a local direct-URI plugin fetch into the provider-scoped cache,
/// verifying host-owned copies on `spawn_blocking`, replacing target files
/// atomically (never leaving stale bytes next to updated metadata), and
/// merging `source-meta.json` atomically.
pub(crate) async fn commit_plugin_direct_uri_files_to_cache(
    request: DirectUriCommitRequest<'_>,
) -> Result<CommittedDirectUriFiles> {
    let DirectUriCommitRequest {
        mesh_cache_dir,
        plugin_name,
        content_id,
        dest_dir,
        fetched_files,
        primary_relative_path,
        requested_selector,
    } = request;
    let record_as_default = requested_selector.is_none();
    if fetched_files.is_empty() {
        bail!("Model source plugin '{plugin_name}' returned zero files");
    }
    let plugin_dir = direct_uri_plugin_dir(mesh_cache_dir, plugin_name)?;
    let entry_dir = direct_uri_cache_dir(mesh_cache_dir, plugin_name, content_id)?;
    let files_dir = entry_dir.join("files");
    // Keep verification temps in a dedicated sibling directory on the same
    // filesystem — strictly outside `files/` — so crash sweeps cover nested
    // paths and sibling content IDs without ever touching committed `files/`.
    let verify_dir = entry_dir.join(".verify");
    std::fs::create_dir_all(&files_dir)?;
    std::fs::create_dir_all(&verify_dir)?;
    sweep_stale_verify_temps_across_plugin(&plugin_dir);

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
        validated.push((rel, staged, expected_sha));
    }

    // Copy to host-owned temps & hash on blocking workers before replacing anything.
    let mut verify_tasks = tokio::task::JoinSet::new();
    for (idx, (rel, staged, expected_sha)) in validated.iter().enumerate() {
        let target = files_dir.join(rel);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let temp_target = verify_dir.join(format!(".verify-{}", uuid::Uuid::new_v4()));
        let rel = rel.clone();
        let staged = staged.clone();
        let expected_sha = expected_sha.clone();
        verify_tasks.spawn_blocking(move || -> Result<(usize, TempFileGuard, String, u64)> {
            let guard = TempFileGuard::new(temp_target);
            let (actual, size_bytes) = copy_to_host_temp_and_hash(&staged, guard.path())?;
            if let Some(expected) = expected_sha
                && actual != expected
            {
                bail!("SHA-256 mismatch for {rel}: expected {expected}, got {actual}");
            }
            Ok((idx, guard, actual, size_bytes))
        });
    }

    let mut verified: Vec<Option<(TempFileGuard, String, u64)>> =
        (0..validated.len()).map(|_| None).collect();
    while let Some(joined) = verify_tasks.join_next().await {
        let (idx, guard, sha, size_bytes) = joined.context("SHA-256 task panicked")??;
        verified[idx] = Some((guard, sha, size_bytes));
    }

    let install_plan = DirectUriInstallPlan {
        entry_dir,
        files_dir,
        verify_dir,
        plugin_lower: plugin_name.to_ascii_lowercase(),
        content_id: content_id.to_string(),
        plan: validated
            .into_iter()
            .zip(verified)
            .map(|((rel, _, _), item)| {
                let (guard, sha, size) = item.expect("all verification tasks completed");
                (rel, guard, sha, size)
            })
            .collect(),
        primary_relative_path: primary_relative_path.map(str::to_string),
        requested_selector: requested_selector.map(str::to_string),
        record_as_default,
    };

    tokio::task::spawn_blocking(move || install_verified_direct_uri_files(install_plan))
        .await
        .context("Direct-URI cache commit task panicked")?
}

struct DirectUriInstallPlan {
    entry_dir: PathBuf,
    files_dir: PathBuf,
    verify_dir: PathBuf,
    plugin_lower: String,
    content_id: String,
    plan: Vec<(String, TempFileGuard, String, u64)>,
    primary_relative_path: Option<String>,
    requested_selector: Option<String>,
    record_as_default: bool,
}

fn rollback_direct_uri_install(installed: Vec<(PathBuf, Option<PathBuf>)>) {
    for (target, backup) in installed.into_iter().rev() {
        match backup {
            Some(backup_path) => {
                let _ = std::fs::rename(&backup_path, &target);
            }
            None => {
                let _ = std::fs::remove_file(&target);
            }
        }
    }
}

fn acquire_direct_uri_commit_lock(entry_dir: &Path) -> Result<std::fs::File> {
    let lock_path = entry_dir.join(".commit.lock");
    let lock_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .with_context(|| format!("Open direct-URI commit lock {}", lock_path.display()))?;
    lock_file
        .lock()
        .with_context(|| format!("Acquire direct-URI commit lock {}", lock_path.display()))?;
    Ok(lock_file)
}

fn install_verified_direct_uri_files(
    install: DirectUriInstallPlan,
) -> Result<CommittedDirectUriFiles> {
    let DirectUriInstallPlan {
        entry_dir,
        files_dir,
        verify_dir,
        plugin_lower,
        content_id,
        plan,
        primary_relative_path,
        requested_selector,
        record_as_default,
    } = install;
    // Serialize all file replacements, rollback, and `source-meta.json` updates
    // for this `content_id` across concurrent tasks and processes so a failing
    // install can never roll back another writer's committed files or lose its
    // metadata entries.
    let _commit_lock = acquire_direct_uri_commit_lock(&entry_dir)?;
    let meta_path = entry_dir.join("source-meta.json");
    let mut meta: DirectUriCacheMeta = std::fs::read_to_string(&meta_path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_else(|| DirectUriCacheMeta {
            plugin: plugin_lower.clone(),
            content_id: content_id.clone(),
            default_primary_path: None,
            files: BTreeMap::new(),
        });
    meta.files.retain(|rel, _| files_dir.join(rel).is_file());

    // Pre-validate every target path before renaming any file so a conflict
    // (such as an existing directory at a later target) never leaves partial
    // replacements behind.
    for (rel, _, _, _) in &plan {
        let target = files_dir.join(rel);
        if target.is_dir() {
            bail!(
                "Cannot install direct-URI file {rel:?}: target {} is a directory",
                target.display()
            );
        }
    }

    // Validate selector against the freshly fetched files before installing so
    // an explicit `--file` / quant selector can never silently fall back to an
    // unrelated file.
    let selector_match = if let Some(selector) = requested_selector.as_deref() {
        let fetched_keys: BTreeMap<String, DirectUriCachedEntry> = plan
            .iter()
            .map(|(rel, _, sha, size)| {
                (
                    rel.clone(),
                    DirectUriCachedEntry {
                        sha256: sha.clone(),
                        size_bytes: *size,
                    },
                )
            })
            .collect();
        let probe_meta = DirectUriCacheMeta {
            plugin: plugin_lower,
            content_id,
            default_primary_path: None,
            files: fetched_keys,
        };
        let matched =
            select_cached_file_key(&probe_meta, DirectUriCacheLookup::UserSelector(selector));
        if matched.is_none() {
            bail!("Model source plugin returned no file matching requested selector {selector:?}");
        }
        matched
    } else {
        None
    };

    let mut installed_paths = Vec::with_capacity(plan.len());
    let mut cached_records = Vec::with_capacity(plan.len());
    let mut rollback_log: Vec<(PathBuf, Option<PathBuf>)> = Vec::with_capacity(plan.len());
    for (rel, mut temp_guard, sha, size_bytes) in plan {
        let target = files_dir.join(&rel);
        let backup_path = if target.is_file() {
            let backup = verify_dir.join(format!(".verify-backup-{}", uuid::Uuid::new_v4()));
            if let Err(err) = std::fs::rename(&target, &backup) {
                rollback_direct_uri_install(rollback_log);
                return Err(err).with_context(|| {
                    format!(
                        "Back up previous direct-URI file {} before replacement",
                        target.display()
                    )
                });
            }
            Some(backup)
        } else {
            None
        };
        if let Err(err) = std::fs::rename(temp_guard.path(), &target) {
            if let Some(backup) = backup_path {
                let _ = std::fs::rename(&backup, &target);
            }
            rollback_direct_uri_install(rollback_log);
            return Err(err)
                .with_context(|| format!("Install direct-URI file {}", target.display()));
        }
        temp_guard.disarm();
        rollback_log.push((target.clone(), backup_path));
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

    let resolved_primary_rel = match selector_match
        .or_else(|| {
            primary_relative_path
                .as_deref()
                .and_then(|raw| validate_relative_path(raw).ok())
                .filter(|rel| files_dir.join(rel).is_file())
        })
        .or_else(|| {
            cached_records
                .first()
                .map(|record| record.relative_path.clone())
        }) {
        Some(rel) => rel,
        None => {
            rollback_direct_uri_install(rollback_log);
            bail!("No committed file available as primary model path");
        }
    };

    if record_as_default {
        meta.default_primary_path = Some(resolved_primary_rel.clone());
    }
    let serialized_meta = match serde_json::to_vec_pretty(&meta) {
        Ok(bytes) => bytes,
        Err(err) => {
            rollback_direct_uri_install(rollback_log);
            return Err(err.into());
        }
    };
    if let Err(err) = write_file_atomically(&meta_path, &serialized_meta) {
        rollback_direct_uri_install(rollback_log);
        return Err(err);
    }
    for (_, backup) in rollback_log {
        if let Some(backup_path) = backup {
            let _ = std::fs::remove_file(backup_path);
        }
    }

    Ok(CommittedDirectUriFiles {
        primary_path: files_dir.join(&resolved_primary_rel),
        primary_relative_path: resolved_primary_rel,
        paths: installed_paths,
        cached_records,
    })
}

/// Strategy for matching a file inside a cached direct-URI entry's
/// `source-meta.json`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum DirectUriCacheLookup<'a> {
    /// Require an exact normalized relative-path key in `source-meta.json`
    /// (used for resolver-supplied and persisted alias primary paths; never
    /// falls back to basename or quant matching).
    ExactPath(&'a str),
    /// Match a user-supplied `--file` / quant selector (exact relative path,
    /// then case-insensitive basename, then exact GGUF quant token).
    UserSelector(&'a str),
    /// Fall back to `default_primary_path` (used only when `content_id` is the
    /// request-scoped key itself with no selector).
    DefaultPrimary,
}

/// Look up an already-cached direct-URI download for `(plugin_name, content_id)`.
pub(crate) fn lookup_cached_plugin_direct_uri(
    mesh_cache_dir: &Path,
    plugin_name: &str,
    content_id: &str,
    lookup: DirectUriCacheLookup<'_>,
) -> Option<CommittedDirectUriFiles> {
    let entry_dir = direct_uri_cache_dir(mesh_cache_dir, plugin_name, content_id).ok()?;
    let files_dir = entry_dir.join("files");
    let raw = std::fs::read_to_string(entry_dir.join("source-meta.json")).ok()?;
    let meta: DirectUriCacheMeta = serde_json::from_str(&raw).ok()?;

    let primary_rel = select_cached_file_key(&meta, lookup)?;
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
        primary_relative_path: primary_rel,
        paths,
        cached_records,
    })
}

fn select_cached_file_key(
    meta: &DirectUriCacheMeta,
    lookup: DirectUriCacheLookup<'_>,
) -> Option<String> {
    let selector = match lookup {
        DirectUriCacheLookup::DefaultPrimary => return meta.default_primary_path.clone(),
        DirectUriCacheLookup::ExactPath(raw) => {
            let exact = validate_relative_path(raw.trim()).ok()?;
            return meta.files.contains_key(&exact).then_some(exact);
        }
        DirectUriCacheLookup::UserSelector(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return None;
            }
            trimmed
        }
    };
    if let Ok(exact) = validate_relative_path(selector)
        && meta.files.contains_key(&exact)
    {
        return Some(exact);
    }
    // Exact case-insensitive basename match next.
    let lower = selector.to_ascii_lowercase();
    if let Some(found) = meta.files.keys().find(|rel| {
        Path::new(rel)
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|name| name.eq_ignore_ascii_case(&lower))
    }) {
        return Some(found.clone());
    }
    // Exact GGUF quant selector match next (avoids Q4_K matching Q4_K_M ambiguously).
    if let Some(found) = meta.files.keys().find(|rel| {
        skippy_model_ref::quant_selector_from_gguf_file(rel)
            .is_some_and(|quant| quant.eq_ignore_ascii_case(&lower))
    }) {
        return Some(found.clone());
    }
    None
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
    #[cfg(windows)]
    {
        // Prefer a relative symlink to `blobs/<sha256>` so Skippy's HF cache
        // indexer reads the verified blob digest locally without querying
        // Hugging Face. Fall back to a hard link or copy when the Windows
        // account lacks symlink privileges (Developer Mode / Administrator).
        if std::os::windows::fs::symlink_file(relative_target, &tmp).is_err()
            && std::fs::hard_link(blob_path, &tmp).is_err()
        {
            std::fs::copy(blob_path, &tmp)?;
        }
    }
    #[cfg(not(any(unix, windows)))]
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
