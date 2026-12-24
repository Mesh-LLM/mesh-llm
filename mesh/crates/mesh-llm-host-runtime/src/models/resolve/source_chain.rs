//! Ordered model-source execution (`huggingface` + `model_source.v1` plugins).
//!
//! Enforces host-owned trust and fallback invariants across all model
//! acquisition paths:
//! - HTTP 401 (`AuthRequired`) and 403 (`Forbidden`) from Hugging Face never
//!   fall back to a plugin.
//! - `HF_HUB_OFFLINE=1` never falls back to network plugins on a cache miss.
//! - Peer-originated stage loads never invoke `model_source.v1` plugins
//!   (neither direct URIs nor repo-addressed fallback).
//! - Repo-addressed plugin fetches stage into a unique host directory, enforce
//!   the exact requested file set and pinned 40-hex commit SHA, copy to
//!   host-owned temporary inodes before SHA-256 verification, commit atomically
//!   into the canonical HF cache, and cancel + clean up on timeout/failure.
//! - Direct URI schemes (`s3://`, `oci://`, `nas://`, `bt://`, `magnet:?`,
//!   etc.) use plugin `resolve` (or a full-URI SHA-256 key, never authority
//!   alone) so multi-model buckets/hosts never collide in cache.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use hf_hub::HFError;
use mesh_llm_plugin::model_source::{
    ModelSourceCachedFile, ModelSourceExpectedFile, ModelSourceFetchRequest, ModelSourceRangeResult,
};
use sha2::{Digest, Sha256};

use crate::models::catalog::HfDownload;
use crate::models::download_policy::{
    active_plugin_manager, effective_sources_for_target, is_huggingface_source, is_offline_mode,
    is_peer_originated_download, parse_direct_uri_scheme,
};
use crate::models::plugin_cache::{
    CommittedDirectUriFiles, CommittedRepoFiles, DirectUriAliasRecord, DirectUriCacheLookup,
    DirectUriCommitRequest, RepoCacheCommitRequest, StagingDirGuard,
    commit_plugin_direct_uri_files_to_cache, commit_plugin_repo_files_to_hf_cache,
    find_cached_hf_repo_file, is_valid_commit_sha, is_valid_sha256_hex,
    lookup_cached_plugin_direct_uri, record_direct_uri_alias, resolve_direct_uri_alias,
    validate_relative_path,
};
use crate::models::{
    DownloadTransferStats, huggingface_hub_cache_dir, mesh_llm_cache_dir, track_managed_model_usage,
};
use crate::plugin::PluginManager;
use crate::plugin::model_source::{
    MODEL_SOURCE_FETCH_TIMEOUT, MODEL_SOURCE_METADATA_TIMEOUT, MODEL_SOURCE_RANGE_READ_TIMEOUT,
};

/// Maximum single sparse range-read request size (`16 MiB`).
const MAX_PLUGIN_RANGE_READ_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum raw bytes requested in a single `model_source.v1` `read_range` RPC
/// (`8 MiB` raw -> ~`10.67 MiB` base64, safely below the `16 MiB` plugin
/// transport frame limit including JSON and protobuf framing overhead).
const MAX_PLUGIN_RANGE_WIRE_CHUNK_BYTES: u64 = 8 * 1024 * 1024;

/// Best-effort cancellation guard that sends `model_source.v1` `cancel(fetch_id)`
/// if the awaiting future is dropped mid-fetch before [`Self::disarm`] is called.
struct FetchCancelGuard {
    manager: PluginManager,
    plugin_name: String,
    fetch_id: String,
    armed: bool,
}

impl FetchCancelGuard {
    fn new(manager: PluginManager, plugin_name: String, fetch_id: String) -> Self {
        Self {
            manager,
            plugin_name,
            fetch_id,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for FetchCancelGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let manager = self.manager.clone();
        let plugin_name = self.plugin_name.clone();
        let fetch_id = self.fetch_id.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                manager.model_source_cancel(&plugin_name, &fetch_id).await;
            });
        }
    }
}

/// Whether a Hugging Face failure may fall back to a subsequent configured
/// `model_source.v1` plugin.
///
/// Private and license-gated repositories return HTTP 401 (`AuthRequired`) or
/// HTTP 403 (`Forbidden`). Offline mode (`HF_HUB_OFFLINE=1`) must also never
/// fall back to network plugins on a local cache miss.
pub(crate) fn should_fallback_hf_error_to_plugin(error: &anyhow::Error) -> bool {
    if is_offline_mode() {
        return false;
    }
    let is_auth_or_license_gate = error.chain().any(|cause| {
        cause
            .downcast_ref::<HFError>()
            .is_some_and(|hf_err| match hf_err {
                HFError::AuthRequired { .. } | HFError::Forbidden { .. } => true,
                HFError::Http { context } => matches!(context.status.as_u16(), 401 | 403),
                _ => false,
            })
    });
    !is_auth_or_license_gate
}

/// Orchestrate `models::catalog::fetch_hf_repo_file` across the configured
/// source chain (`huggingface` + opted-in `model_source.v1` plugins).
pub(crate) async fn fetch_hf_repo_file_across_sources<HfFn, HfFut>(
    repo: &str,
    revision: Option<&str>,
    file: &str,
    label: &str,
    required_files: Vec<String>,
    fetch_hf: HfFn,
) -> Result<HfDownload>
where
    HfFn: FnOnce() -> HfFut,
    HfFut: Future<Output = Result<HfDownload>>,
{
    let sources = effective_sources_for_target(Some(label), Some(repo));
    let mut fetch_hf = Some(fetch_hf);
    let mut last_error: Option<anyhow::Error> = None;

    for source in &sources {
        if is_huggingface_source(source) {
            if let Some(call_hf) = fetch_hf.take() {
                let pre_cached = existing_cached_hf_paths(repo, revision, &required_files);
                match call_hf().await {
                    Ok(download) => {
                        let newly_fetched: Vec<PathBuf> = download
                            .paths
                            .iter()
                            .filter(|path| !was_pre_cached_path(&pre_cached, path))
                            .cloned()
                            .collect();
                        if !newly_fetched.is_empty() {
                            notify_cached_hf_files_if_public(
                                &sources,
                                repo,
                                revision,
                                &newly_fetched,
                            )
                            .await;
                        }
                        return Ok(download);
                    }
                    Err(err) => {
                        if !should_fallback_hf_error_to_plugin(&err) {
                            return Err(err);
                        }
                        last_error = Some(err);
                    }
                }
            }
        } else {
            // Let `fetch_hf_repo_file_from_plugin` check the local HF cache
            // first so previously downloaded plugin-only repos still load in
            // offline mode; its own offline guard rejects misses before any
            // plugin dispatch.
            match fetch_hf_repo_file_from_plugin(
                source,
                &sources,
                repo,
                revision,
                file,
                &required_files,
            )
            .await
            {
                Ok(download) => return Ok(download),
                Err(err) => {
                    tracing::warn!(
                        source = %source,
                        repo,
                        file,
                        error = %err,
                        "model_source.v1 plugin fetch failed"
                    );
                    last_error = Some(err);
                }
            }
        }
    }

    Err(last_error.unwrap_or_else(|| {
        anyhow::anyhow!("No configured download source succeeded for {repo}/{file}")
    }))
}

/// Inputs for [`fetch_repo_files_via_plugin`].
pub(crate) struct PluginRepoFetchOptions<'a> {
    pub plugin_name: &'a str,
    pub effective_sources: &'a [String],
    pub repo: &'a str,
    pub revision: Option<&'a str>,
    pub requested_files: &'a [String],
    pub host_expected_sha256: &'a BTreeMap<String, String>,
    pub require_host_digests: bool,
    pub timeout: Duration,
}

async fn fetch_hf_repo_file_from_plugin(
    plugin_name: &str,
    effective_sources: &[String],
    repo: &str,
    revision: Option<&str>,
    primary_file: &str,
    required_files: &[String],
) -> Result<HfDownload> {
    let revision_name = revision.unwrap_or("main");
    let (committed, transfer_stats) = fetch_repo_files_via_plugin(PluginRepoFetchOptions {
        plugin_name,
        effective_sources,
        repo,
        revision,
        requested_files: required_files,
        host_expected_sha256: &BTreeMap::new(),
        require_host_digests: false,
        timeout: MODEL_SOURCE_FETCH_TIMEOUT,
    })
    .await?;
    let mut paths: Vec<PathBuf> = committed.files.values().cloned().collect();
    paths.sort();
    let expected_primary = validate_relative_path(primary_file)?;
    let path = committed
        .files
        .get(&expected_primary)
        .cloned()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Model source plugin '{plugin_name}' did not commit requested asset {repo}/{primary_file}@{revision_name}"
            )
        })?;
    let display_name = Path::new(primary_file)
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or(primary_file);
    let model_ref = format!("{repo}@{}/{primary_file}", committed.revision);
    if let Err(err) =
        track_managed_model_usage(&path, &paths, display_name, Some(&model_ref), plugin_name)
    {
        tracing::warn!(
            "failed to record managed model usage for {}: {err}",
            path.display()
        );
    }
    Ok(HfDownload {
        path,
        paths,
        transfer_stats,
    })
}

/// Fetch one or more files for a repository from a named `model_source.v1`
/// plugin, enforce exact requested file set & pinned commit, verify SHA-256 on
/// host-owned temporary copies, and commit atomically into the canonical HF
/// cache.
pub(crate) async fn fetch_repo_files_via_plugin(
    options: PluginRepoFetchOptions<'_>,
) -> Result<(CommittedRepoFiles, Option<DownloadTransferStats>)> {
    let PluginRepoFetchOptions {
        plugin_name,
        effective_sources,
        repo,
        revision,
        requested_files,
        host_expected_sha256,
        require_host_digests,
        timeout,
    } = options;
    if requested_files.is_empty() {
        bail!("Cannot fetch zero files from model source plugin '{plugin_name}'");
    }
    let normalized_requested: Vec<String> = requested_files
        .iter()
        .map(|f| validate_relative_path(f))
        .collect::<Result<Vec<_>>>()?;
    let expected_relative_set: BTreeSet<String> = normalized_requested.iter().cloned().collect();
    let hf_cache_dir = huggingface_hub_cache_dir();

    if let Some(cached) = try_verified_cached_repo_files(
        &hf_cache_dir,
        repo,
        revision,
        &normalized_requested,
        host_expected_sha256,
        require_host_digests,
    )
    .await?
    {
        return Ok((cached, None));
    }
    if is_offline_mode() {
        bail!("Model files for {repo} are not cached in offline mode (HF_HUB_OFFLINE=1)");
    }

    let manager = active_plugin_manager().with_context(|| {
        format!("Model source plugin '{plugin_name}' is configured but no plugin runtime is active")
    })?;
    let plugin = manager
        .ensure_model_source_plugin(plugin_name)
        .await?
        .with_context(|| {
            format!(
                "Configured model source '{plugin_name}' is not an installed model_source.v1 plugin"
            )
        })?;
    if !plugin.available {
        bail!("Configured model source plugin '{plugin_name}' is currently unavailable");
    }

    let pinned_requested_commit = revision
        .filter(|rev| is_valid_commit_sha(rev))
        .map(|rev| rev.to_ascii_lowercase());
    let (resolved_revision, expected_sha256) =
        resolve_expected_digests_and_revision(DigestResolutionInput {
            manager: &manager,
            plugin: &plugin,
            effective_sources,
            repo,
            revision,
            normalized_requested: &normalized_requested,
            host_expected_sha256,
            require_host_digests,
            pinned_commit: pinned_requested_commit.clone(),
        })
        .await;

    let expected_files = normalized_requested
        .iter()
        .map(|path| ModelSourceExpectedFile {
            path: path.clone(),
            expected_sha256: expected_sha256.get(path).cloned(),
            size_bytes: None,
        })
        .collect::<Vec<_>>();

    let staging = StagingDirGuard::create_under(&mesh_llm_cache_dir())?;
    let fetch_id = format!("fetch-{}", uuid::Uuid::new_v4());
    let fetch_request = ModelSourceFetchRequest {
        fetch_id: Some(fetch_id.clone()),
        repo: Some(repo.to_string()),
        revision: resolved_revision
            .clone()
            .or_else(|| revision.map(str::to_string)),
        file: normalized_requested.first().cloned(),
        direct_uri: None,
        dest_dir: staging.path().display().to_string(),
        expected_sha256: normalized_requested
            .first()
            .and_then(|f| expected_sha256.get(f).cloned()),
        expected_files,
        timeout_ms: Some(timeout.as_millis().min(u128::from(u64::MAX)) as u64),
    };

    let mut cancel_guard = FetchCancelGuard::new(
        manager.clone(),
        plugin.plugin_name.clone(),
        fetch_id.clone(),
    );
    let fetch_result = match manager
        .model_source_fetch(&plugin.plugin_name, fetch_request, timeout)
        .await
    {
        Ok(result) => {
            cancel_guard.disarm();
            result
        }
        Err(err) => {
            manager
                .model_source_cancel(&plugin.plugin_name, &fetch_id)
                .await;
            cancel_guard.disarm();
            return Err(err).with_context(|| {
                format!(
                    "Model source plugin '{}' failed to fetch {repo}",
                    plugin.plugin_name
                )
            });
        }
    };

    // Reject a fetch response that returns a different commit than the pinned
    // commit sent to the plugin (whether pinned by the caller or established
    // by `describe` above).
    let expected_pinned_commit = pinned_requested_commit
        .as_deref()
        .or(resolved_revision.as_deref());
    if let (Some(expected), Some(returned)) =
        (expected_pinned_commit, fetch_result.revision.as_deref())
    {
        let returned_trimmed = returned.trim();
        if !returned_trimmed.eq_ignore_ascii_case(expected) {
            bail!(
                "Model source plugin '{}' returned revision {returned_trimmed:?} for {repo}, expected pinned commit {expected}",
                plugin.plugin_name
            );
        }
    }

    let commit_rev = fetch_result
        .revision
        .as_deref()
        .or(resolved_revision.as_deref())
        .with_context(|| {
            format!(
                "Model source plugin '{}' did not return a 40-character commit SHA for {repo}",
                plugin.plugin_name
            )
        })?;

    let committed = commit_plugin_repo_files_to_hf_cache(RepoCacheCommitRequest {
        hf_cache_dir: &hf_cache_dir,
        repo,
        requested_revision: revision,
        commit_revision: commit_rev,
        dest_dir: staging.path(),
        fetched_files: &fetch_result.files,
        expected_relative_files: &expected_relative_set,
        host_expected_sha256: &expected_sha256,
        require_host_digests,
    })
    .await?;

    // Notify ONLY the plugin that supplied these bytes so private-source
    // downloads are never leaked to unrelated plugins in `effective_sources`.
    let _ = effective_sources;
    let source_only = [plugin.plugin_name.clone()];
    manager
        .model_source_notify_cached(
            &source_only,
            Some(repo),
            Some(&committed.revision),
            None,
            committed.cached_records.clone(),
        )
        .await;

    let stats = transfer_stats_from_fetch(fetch_result.total_bytes, fetch_result.elapsed_ms);
    Ok((committed, stats))
}

struct DigestResolutionInput<'a> {
    manager: &'a PluginManager,
    plugin: &'a crate::plugin::model_source::ModelSourcePluginInfo,
    effective_sources: &'a [String],
    repo: &'a str,
    revision: Option<&'a str>,
    normalized_requested: &'a [String],
    host_expected_sha256: &'a BTreeMap<String, String>,
    require_host_digests: bool,
    pinned_commit: Option<String>,
}

async fn resolve_expected_digests_and_revision(
    input: DigestResolutionInput<'_>,
) -> (Option<String>, BTreeMap<String, String>) {
    let mut expected_sha256 = input.host_expected_sha256.clone();
    let mut resolved_revision = input.pinned_commit;

    // Query `describe` upfront when needed to learn the commit SHA or fallback
    // digests, keeping plugin digests separate until we try host-sourced HF
    // metadata below.
    let mut described_files = Vec::new();
    let needs_more_digests = input
        .normalized_requested
        .iter()
        .any(|f| !expected_sha256.contains_key(f));
    if input.plugin.supports_describe
        && (resolved_revision.is_none() || (!input.require_host_digests && needs_more_digests))
        && let Ok(desc) = input
            .manager
            .model_source_describe(
                &input.plugin.plugin_name,
                input.repo,
                input.revision,
                None,
                MODEL_SOURCE_METADATA_TIMEOUT,
            )
            .await
    {
        if resolved_revision.is_none()
            && let Some(rev) = desc.revision.as_deref()
            && is_valid_commit_sha(rev)
        {
            resolved_revision = Some(rev.to_ascii_lowercase());
        }
        described_files = desc.files;
    }

    let hf_allowed = input
        .effective_sources
        .iter()
        .any(|s| s.eq_ignore_ascii_case("huggingface"));
    if hf_allowed && !is_offline_mode() {
        let hf_meta_rev = resolved_revision
            .as_deref()
            .or(input.revision)
            .unwrap_or("main");
        merge_hf_expected_digests(
            input.repo,
            hf_meta_rev,
            &input.plugin.plugin_name,
            input.normalized_requested,
            &mut expected_sha256,
        )
        .await;
    }

    if !input.require_host_digests {
        for file_info in described_files {
            if let Ok(rel) = validate_relative_path(&file_info.path)
                && let Some(sha) = file_info.sha256
                && !expected_sha256.contains_key(&rel)
            {
                expected_sha256.insert(rel, sha);
            }
        }
    }

    (resolved_revision, expected_sha256)
}

/// Prefer host-sourced Hugging Face LFS digests whenever `"huggingface"` is
/// in `effective_sources` and reachable online, falling back to plugin digests
/// only when HF tree metadata is unavailable or times out.
async fn merge_hf_expected_digests(
    repo: &str,
    hf_meta_rev: &str,
    plugin_name: &str,
    normalized_requested: &[String],
    expected_sha256: &mut BTreeMap<String, String>,
) {
    if !normalized_requested
        .iter()
        .any(|f| !expected_sha256.contains_key(f))
    {
        return;
    }
    match tokio::time::timeout(
        MODEL_SOURCE_METADATA_TIMEOUT,
        fetch_hf_expected_sha256_map(repo, hf_meta_rev, normalized_requested),
    )
    .await
    {
        Ok(Ok(hf_digests)) => {
            for (rel, sha) in hf_digests {
                expected_sha256.entry(rel).or_insert(sha);
            }
        }
        Ok(Err(err)) => {
            tracing::debug!(
                repo,
                revision = hf_meta_rev,
                plugin = plugin_name,
                error = %err,
                "Hugging Face LFS digest lookup unavailable; falling back to plugin-provided digests"
            );
        }
        Err(_) => {
            tracing::debug!(
                repo,
                revision = hf_meta_rev,
                plugin = plugin_name,
                "Hugging Face LFS digest lookup timed out; falling back to plugin-provided digests"
            );
        }
    }
}

/// Fetch authoritative LFS SHA-256 digests for `files` in `repo@revision`
/// directly from Hugging Face's tree metadata (used for receipt audit Option A
/// verification when `"huggingface"` is in `[downloads].sources`).
pub(crate) async fn fetch_hf_expected_sha256_map(
    repo: &str,
    revision: &str,
    requested_files: &[String],
) -> Result<BTreeMap<String, String>> {
    let api = crate::models::build_hf_tokio_api(false)?;
    let (owner, name) = repo
        .split_once('/')
        .with_context(|| format!("Invalid Hugging Face repository identifier: {repo:?}"))?;
    let mut digests = BTreeMap::new();
    let mut dirs_to_check: BTreeSet<String> = BTreeSet::new();
    for file in requested_files {
        let rel = validate_relative_path(file)?;
        let parent = Path::new(&rel)
            .parent()
            .and_then(|p| p.to_str())
            .unwrap_or("")
            .to_string();
        dirs_to_check.insert(parent);
    }

    use tokio_stream::StreamExt as _;
    for dir in dirs_to_check {
        let model = api.model(owner, name);
        let stream = model
            .list_tree()
            .revision(revision.to_string())
            .maybe_path_in_repo((!dir.is_empty()).then_some(dir))
            .expand(true)
            .send()
            .with_context(|| format!("Fetch Hugging Face tree metadata for {repo}@{revision}"))?;
        tokio::pin!(stream);
        while let Some(entry) = stream.next().await {
            let entry = entry.with_context(|| {
                format!("Read Hugging Face tree metadata for {repo}@{revision}")
            })?;
            if let hf_hub::repository::RepoTreeEntry::File {
                path,
                lfs: Some(lfs),
                ..
            } = entry
                && let Ok(rel) = validate_relative_path(&path)
                && let Some(sha) = lfs.sha256.as_deref()
                && is_valid_sha256_hex(sha)
            {
                digests.insert(rel, sha.to_ascii_lowercase());
            }
        }
    }
    Ok(digests)
}

/// Read a sparse byte range from an opted-in `model_source.v1` plugin that
/// advertises `supports_range_read`, chunking requests over the wire so even
/// maximum `16 MiB` reads stay well below the `16 MiB` plugin frame cap after
/// base64 expansion.
pub async fn read_repo_range_via_plugin(
    plugin_name: &str,
    range: crate::plugin::ModelSourceRangeRead<'_>,
) -> Result<ModelSourceRangeResult> {
    let (bytes, total_size) = read_repo_range_bytes_via_plugin(plugin_name, range).await?;
    use base64::Engine as _;
    Ok(ModelSourceRangeResult {
        data_base64: base64::engine::general_purpose::STANDARD.encode(&bytes),
        total_size,
    })
}

/// Read raw bytes for a sparse byte range from an opted-in `model_source.v1`
/// plugin that advertises `supports_range_read`, chunking wire RPCs to
/// [`MAX_PLUGIN_RANGE_WIRE_CHUNK_BYTES`].
pub(crate) async fn read_repo_range_bytes_via_plugin(
    plugin_name: &str,
    range: crate::plugin::ModelSourceRangeRead<'_>,
) -> Result<(Vec<u8>, Option<u64>)> {
    if is_offline_mode() {
        bail!("Cannot read remote range from model source plugin '{plugin_name}' in offline mode");
    }
    if is_peer_originated_download() {
        bail!("Peer-originated requests may not invoke model_source.v1 read_range");
    }
    if range.length == 0 || range.length > MAX_PLUGIN_RANGE_READ_BYTES {
        bail!(
            "Invalid read_range length {} (must be 1..={MAX_PLUGIN_RANGE_READ_BYTES})",
            range.length
        );
    }
    let _ = validate_relative_path(range.file)?;
    let sources = effective_sources_for_target(None, Some(range.repo));
    if !sources
        .iter()
        .any(|source| source.eq_ignore_ascii_case(plugin_name))
    {
        bail!(
            "Model source plugin '{plugin_name}' is not opted in for repository '{}'",
            range.repo
        );
    }
    let manager = active_plugin_manager().with_context(|| {
        format!("Model source plugin '{plugin_name}' is not available for read_range")
    })?;
    let plugin = manager
        .ensure_model_source_plugin(plugin_name)
        .await?
        .with_context(|| format!("Unknown model_source.v1 plugin '{plugin_name}'"))?;
    if !plugin.available || !plugin.supports_range_read {
        bail!("Model source plugin '{plugin_name}' does not support read_range");
    }

    use base64::Engine as _;
    let mut assembled = Vec::with_capacity(range.length as usize);
    let mut total_size: Option<u64> = None;
    let mut remaining = range.length;
    let mut current_offset = range.offset;

    while remaining > 0 {
        let chunk_len = remaining.min(MAX_PLUGIN_RANGE_WIRE_CHUNK_BYTES);
        let chunk_range = crate::plugin::ModelSourceRangeRead {
            repo: range.repo,
            revision: range.revision,
            file: range.file,
            offset: current_offset,
            length: chunk_len,
        };
        let result = manager
            .model_source_read_range(
                &plugin.plugin_name,
                chunk_range,
                MODEL_SOURCE_RANGE_READ_TIMEOUT,
            )
            .await?;
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(result.data_base64.as_bytes())
            .with_context(|| {
                format!(
                    "Model source plugin '{}' returned invalid base64 for read_range",
                    plugin.plugin_name
                )
            })?;
        if decoded.len() as u64 > chunk_len {
            bail!(
                "Model source plugin '{}' returned {} bytes for read_range chunk of {} bytes",
                plugin.plugin_name,
                decoded.len(),
                chunk_len
            );
        }
        if total_size.is_none() {
            total_size = result.total_size;
        }
        let got = decoded.len() as u64;
        assembled.extend_from_slice(&decoded);
        current_offset = current_offset.saturating_add(got);
        remaining = remaining.saturating_sub(got);
        if got < chunk_len {
            break;
        }
    }

    Ok((assembled, total_size))
}

/// Look up already-cached repository files in the local Hugging Face cache and
/// verify every file's actual bytes against `expected_sha256` (fail-closed if
/// any digest is missing or mismatches).
pub(crate) async fn find_verified_cached_repo_files(
    repo: &str,
    revision: &str,
    requested_files: &[String],
    expected_sha256: &BTreeMap<String, String>,
) -> Result<Option<CommittedRepoFiles>> {
    let mut normalized_requested = Vec::with_capacity(requested_files.len());
    for file in requested_files {
        normalized_requested.push(validate_relative_path(file)?);
    }
    let hf_cache = huggingface_hub_cache_dir();
    try_verified_cached_repo_files(
        &hf_cache,
        repo,
        Some(revision),
        &normalized_requested,
        expected_sha256,
        true,
    )
    .await
}

fn existing_cached_hf_paths(
    repo: &str,
    revision: Option<&str>,
    required_files: &[String],
) -> BTreeSet<PathBuf> {
    let hf_cache = huggingface_hub_cache_dir();
    let mut found = BTreeSet::new();
    for file in required_files {
        if let Ok(rel) = validate_relative_path(file)
            && let Some((_, path)) = find_cached_hf_repo_file(&hf_cache, repo, revision, &rel)
        {
            if let Ok(canonical) = std::fs::canonicalize(&path) {
                found.insert(canonical);
            }
            found.insert(path);
        }
    }
    found
}

fn was_pre_cached_path(pre_cached: &BTreeSet<PathBuf>, path: &Path) -> bool {
    if pre_cached.contains(path) {
        return true;
    }
    std::fs::canonicalize(path)
        .ok()
        .is_some_and(|canonical| pre_cached.contains(&canonical))
}

fn transfer_stats_from_fetch(bytes: u64, elapsed_ms: u64) -> Option<DownloadTransferStats> {
    if bytes == 0 {
        return None;
    }
    let elapsed = Duration::from_millis(elapsed_ms);
    let bytes_per_sec = (elapsed_ms > 0).then_some(bytes as f64 / (elapsed_ms as f64 / 1000.0));
    Some(DownloadTransferStats {
        bytes,
        elapsed,
        bytes_per_sec,
    })
}

async fn try_verified_cached_repo_files(
    hf_cache_dir: &Path,
    repo: &str,
    revision: Option<&str>,
    normalized_requested: &[String],
    host_expected_sha256: &BTreeMap<String, String>,
    require_host_digests: bool,
) -> Result<Option<CommittedRepoFiles>> {
    if require_host_digests {
        for rel in normalized_requested {
            if !host_expected_sha256.contains_key(rel) {
                bail!(
                    "Missing host-authoritative SHA-256 digest for {repo}/{rel}; refusing unverified plugin/cache bytes"
                );
            }
        }
    }
    let Some(cached) = try_cached_repo_files(hf_cache_dir, repo, revision, normalized_requested)
    else {
        return Ok(None);
    };
    if !require_host_digests {
        return Ok(Some(cached));
    }
    if verify_cached_files_against_digests(&cached.files, host_expected_sha256).await? {
        return Ok(Some(cached));
    }
    tracing::warn!(
        repo,
        revision = revision.unwrap_or("main"),
        "cached files failed host-authoritative SHA-256 check; re-fetching from plugin"
    );
    Ok(None)
}

async fn verify_cached_files_against_digests(
    cached: &BTreeMap<String, PathBuf>,
    expected_sha256: &BTreeMap<String, String>,
) -> Result<bool> {
    let pairs: Vec<(PathBuf, String)> = cached
        .iter()
        .map(|(rel, path)| {
            let expected = expected_sha256
                .get(rel)
                .with_context(|| format!("missing host-authoritative SHA-256 for {rel}"))?;
            Ok((path.clone(), expected.clone()))
        })
        .collect::<Result<Vec<_>>>()?;
    tokio::task::spawn_blocking(move || {
        for (path, expected) in pairs {
            let actual = crate::models::artifact_transfer::file_sha256_hex(&path)?;
            if !actual.eq_ignore_ascii_case(&expected) {
                return Ok(false);
            }
        }
        Ok(true)
    })
    .await
    .context("join cached digest verification task")?
}

fn try_cached_repo_files(
    hf_cache_dir: &Path,
    repo: &str,
    revision: Option<&str>,
    requested_files: &[String],
) -> Option<CommittedRepoFiles> {
    let mut commit: Option<String> = None;
    let mut files = BTreeMap::new();
    let mut cached_records = Vec::with_capacity(requested_files.len());
    for requested in requested_files {
        let rel = validate_relative_path(requested).ok()?;
        let (found_commit, path) = find_cached_hf_repo_file(hf_cache_dir, repo, revision, &rel)?;
        if let Some(existing) = &commit
            && existing != &found_commit
        {
            return None;
        }
        commit = Some(found_commit);
        let size_bytes = std::fs::metadata(&path).ok().map(|m| m.len());
        cached_records.push(ModelSourceCachedFile {
            relative_path: rel.clone(),
            cached_path: path.display().to_string(),
            sha256: None,
            size_bytes,
        });
        files.insert(rel, path);
    }
    let revision = commit?;
    let snapshot_dir = crate::models::plugin_cache::hf_repo_cache_dir(hf_cache_dir, repo)
        .ok()?
        .join("snapshots")
        .join(&revision);
    Some(CommittedRepoFiles {
        revision,
        snapshot_dir,
        files,
        cached_records,
    })
}

/// Query repository sibling files (`(path, size_bytes)`) from configured
/// `model_source.v1` plugins that support `describe`.
pub(crate) async fn describe_repo_siblings_via_plugins(
    repo: &str,
    revision: Option<&str>,
    sources: &[String],
) -> Result<Vec<(String, Option<u64>)>> {
    if is_offline_mode() {
        bail!("Cannot inspect remote repository {repo} in offline mode (HF_HUB_OFFLINE=1)");
    }
    let Some(manager) = active_plugin_manager() else {
        bail!("No model_source.v1 plugin runtime is active to describe {repo}");
    };
    let mut last_error: Option<anyhow::Error> = None;
    for source in sources {
        if is_huggingface_source(source) {
            continue;
        }
        let Ok(Some(plugin)) = manager.ensure_model_source_plugin(source).await else {
            continue;
        };
        if !plugin.available || !plugin.supports_describe {
            continue;
        }
        match manager
            .model_source_describe(
                &plugin.plugin_name,
                repo,
                revision,
                None,
                MODEL_SOURCE_METADATA_TIMEOUT,
            )
            .await
        {
            Ok(desc) if !desc.files.is_empty() => {
                let entries = desc
                    .files
                    .into_iter()
                    .filter_map(|file| {
                        validate_relative_path(&file.path)
                            .ok()
                            .map(|path| (path, file.size_bytes))
                    })
                    .collect::<Vec<_>>();
                if !entries.is_empty() {
                    return Ok(entries);
                }
            }
            Ok(_) => {}
            Err(err) => {
                last_error = Some(err);
            }
        }
    }
    Err(last_error.unwrap_or_else(|| {
        anyhow::anyhow!("No configured model_source.v1 plugin could describe repository {repo}")
    }))
}

/// Resolve and fetch a local direct plugin URI (for example `s3://...`,
/// `oci://...`, `nas://...`, `bt://...`, `magnet:?...`) through an opted-in
/// `model_source.v1` plugin.
///
/// Must NEVER be called on peer stage-fetch paths.
pub(crate) async fn download_direct_uri_via_plugin(
    uri: &str,
    file_selector: Option<&str>,
    model_id: Option<&str>,
) -> Result<(CommittedDirectUriFiles, Option<DownloadTransferStats>)> {
    let scheme = parse_direct_uri_scheme(uri)
        .with_context(|| format!("Not a supported direct model source URI: {uri:?}"))?;
    let sources = effective_sources_for_target(model_id, None);
    let mesh_cache = mesh_llm_cache_dir();
    let request_key = direct_uri_request_key(uri, file_selector);

    // In offline mode, resolve directly from cached provider aliases without
    // requiring a live plugin manager or waking lazy plugins.
    if is_offline_mode() {
        if let Some(cached) =
            lookup_offline_cached_direct_uri(&mesh_cache, &sources, &request_key, file_selector)
        {
            return Ok((cached, None));
        }
        bail!("Direct model URI {uri:?} is not cached in offline mode (HF_HUB_OFFLINE=1)");
    }

    let manager = active_plugin_manager().with_context(|| {
        format!(
            "Direct URI scheme '{scheme}:' requires an installed and configured model_source.v1 plugin in [downloads].sources"
        )
    })?;
    let plugin = manager
        .find_model_source_for_uri_scheme(&scheme, &sources)
        .await?
        .with_context(|| {
            format!(
                "No opted-in model_source.v1 plugin handles URI scheme '{scheme}:'. \
                 Install a plugin declaring '{scheme}' and add its name to [downloads].sources or pass --download-source <plugin>."
            )
        })?;

    let (resolved_hint_id, cached) = resolve_and_lookup_cached_direct_uri(
        &manager,
        &plugin,
        &mesh_cache,
        uri,
        &request_key,
        file_selector,
    )
    .await?;
    if let Some(cached) = cached {
        if let Some(ref resolved_id) = resolved_hint_id
            && let Err(err) = record_direct_uri_alias(
                &mesh_cache,
                &plugin.plugin_name,
                &request_key,
                resolved_id,
                &cached.primary_relative_path,
            )
        {
            tracing::warn!(
                plugin = %plugin.plugin_name,
                uri,
                error = %err,
                "failed to record direct-URI alias on cache hit"
            );
        }
        return Ok((cached, None));
    }

    let staging = StagingDirGuard::create_under(&mesh_cache)?;
    let fetch_id = format!("fetch-{}", uuid::Uuid::new_v4());
    let fetch_request = ModelSourceFetchRequest {
        fetch_id: Some(fetch_id.clone()),
        repo: None,
        revision: None,
        file: file_selector.map(str::to_string),
        direct_uri: Some(uri.to_string()),
        dest_dir: staging.path().display().to_string(),
        expected_sha256: None,
        expected_files: Vec::new(),
        timeout_ms: Some(MODEL_SOURCE_FETCH_TIMEOUT.as_millis() as u64),
    };
    let mut cancel_guard = FetchCancelGuard::new(
        manager.clone(),
        plugin.plugin_name.clone(),
        fetch_id.clone(),
    );
    let fetch_result = match manager
        .model_source_fetch(
            &plugin.plugin_name,
            fetch_request,
            MODEL_SOURCE_FETCH_TIMEOUT,
        )
        .await
    {
        Ok(result) => {
            cancel_guard.disarm();
            result
        }
        Err(err) => {
            manager
                .model_source_cancel(&plugin.plugin_name, &fetch_id)
                .await;
            cancel_guard.disarm();
            return Err(err).with_context(|| {
                format!(
                    "Model source plugin '{}' failed to fetch direct URI {uri:?}",
                    plugin.plugin_name
                )
            });
        }
    };

    let content_id = fetch_result
        .content_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or(resolved_hint_id)
        .unwrap_or_else(|| request_key.clone());

    let committed = commit_plugin_direct_uri_files_to_cache(DirectUriCommitRequest {
        mesh_cache_dir: &mesh_cache,
        plugin_name: &plugin.plugin_name,
        content_id: &content_id,
        dest_dir: staging.path(),
        fetched_files: &fetch_result.files,
        primary_relative_path: fetch_result.primary_relative_path.as_deref(),
        requested_selector: file_selector,
    })
    .await?;

    record_direct_uri_post_commit(
        &manager,
        &mesh_cache,
        &plugin.plugin_name,
        uri,
        &request_key,
        &content_id,
        &committed,
    )
    .await;

    let stats = transfer_stats_from_fetch(fetch_result.total_bytes, fetch_result.elapsed_ms);
    Ok((committed, stats))
}

async fn record_direct_uri_post_commit(
    manager: &PluginManager,
    mesh_cache: &Path,
    plugin_name: &str,
    uri: &str,
    request_key: &str,
    content_id: &str,
    committed: &CommittedDirectUriFiles,
) {
    if let Err(err) = record_direct_uri_alias(
        mesh_cache,
        plugin_name,
        request_key,
        content_id,
        &committed.primary_relative_path,
    ) {
        tracing::warn!(
            plugin = plugin_name,
            uri,
            error = %err,
            "failed to record direct-URI cache alias"
        );
    }

    let display_name = committed
        .primary_path
        .file_name()
        .and_then(|v| v.to_str())
        .unwrap_or(content_id);
    if let Err(err) = track_managed_model_usage(
        &committed.primary_path,
        &committed.paths,
        display_name,
        Some(uri),
        plugin_name,
    ) {
        tracing::warn!(
            path = %committed.primary_path.display(),
            error = %err,
            "failed to record managed model usage for plugin direct URI"
        );
    }

    // Notify ONLY the plugin that supplied these bytes so private-source
    // downloads are never leaked to unrelated plugins in `sources`.
    let source_only = [plugin_name.to_string()];
    manager
        .model_source_notify_cached(
            &source_only,
            None,
            None,
            Some(uri),
            committed.cached_records.clone(),
        )
        .await;
}

async fn resolve_and_lookup_cached_direct_uri(
    manager: &PluginManager,
    plugin: &crate::plugin::model_source::ModelSourcePluginInfo,
    mesh_cache: &Path,
    uri: &str,
    request_key: &str,
    file_selector: Option<&str>,
) -> Result<(Option<String>, Option<CommittedDirectUriFiles>)> {
    let resolved_uri = if plugin.supports_resolve && !is_offline_mode() {
        let resolved = manager
            .model_source_resolve(
                &plugin.plugin_name,
                uri,
                file_selector,
                MODEL_SOURCE_METADATA_TIMEOUT,
            )
            .await
            .with_context(|| {
                format!(
                    "Model source plugin '{}' failed to resolve direct URI {uri:?}",
                    plugin.plugin_name
                )
            })?;
        let trimmed = resolved.content_id.trim();
        if trimmed.is_empty() {
            bail!(
                "Model source plugin '{}' returned an empty content_id when resolving {uri:?}",
                plugin.plugin_name
            );
        }
        Some((trimmed.to_string(), resolved.primary_relative_path))
    } else {
        None
    };

    let alias = resolve_direct_uri_alias(mesh_cache, &plugin.plugin_name, request_key);
    let normalized_selector = file_selector.map(str::trim).filter(|s| !s.is_empty());
    let (resolved_hint_id, cached) = if let Some((resolved_id, resolved_primary)) = resolved_uri {
        let resolved_primary_norm = resolved_primary
            .as_deref()
            .and_then(|rel| validate_relative_path(rel).ok());
        // Prefer an exact prior alias for `(provider, uri, selector)` when it
        // matches the resolved content ID and (if provided) resolved primary.
        let alias_hit = alias
            .as_ref()
            .filter(|rec| rec.content_id == resolved_id)
            .filter(|rec| {
                resolved_primary_norm.is_none()
                    || rec.primary_relative_path == resolved_primary_norm
            })
            .and_then(|rec| {
                lookup_from_alias_record(mesh_cache, &plugin.plugin_name, rec, normalized_selector)
            });
        // Otherwise deduplicate against `resolved_id` ONLY when this request
        // explicitly identifies a file: user `--file` uses selector matching,
        // while a resolver-supplied `primary_relative_path` requires an exact
        // metadata key (never basename/quant fallback across nested files).
        let hit = alias_hit.or_else(|| {
            let lookup = if let Some(selector) = normalized_selector {
                DirectUriCacheLookup::UserSelector(selector)
            } else {
                DirectUriCacheLookup::ExactPath(resolved_primary_norm.as_deref()?)
            };
            lookup_cached_plugin_direct_uri(mesh_cache, &plugin.plugin_name, &resolved_id, lookup)
        });
        (Some(resolved_id), hit)
    } else {
        let hit = alias
            .as_ref()
            .and_then(|rec| {
                lookup_from_alias_record(mesh_cache, &plugin.plugin_name, rec, normalized_selector)
            })
            .or_else(|| {
                let lookup = normalized_selector
                    .map(DirectUriCacheLookup::UserSelector)
                    .unwrap_or(DirectUriCacheLookup::DefaultPrimary);
                lookup_cached_plugin_direct_uri(
                    mesh_cache,
                    &plugin.plugin_name,
                    request_key,
                    lookup,
                )
            });
        (None, hit)
    };
    Ok((resolved_hint_id, cached))
}

fn lookup_from_alias_record(
    mesh_cache: &Path,
    plugin_name: &str,
    rec: &DirectUriAliasRecord,
    normalized_selector: Option<&str>,
) -> Option<CommittedDirectUriFiles> {
    let lookup = if let Some(exact_primary) = rec.primary_relative_path.as_deref() {
        DirectUriCacheLookup::ExactPath(exact_primary)
    } else {
        DirectUriCacheLookup::UserSelector(normalized_selector?)
    };
    lookup_cached_plugin_direct_uri(mesh_cache, plugin_name, &rec.content_id, lookup)
}

fn lookup_offline_cached_direct_uri(
    mesh_cache: &Path,
    sources: &[String],
    request_key: &str,
    file_selector: Option<&str>,
) -> Option<CommittedDirectUriFiles> {
    let normalized_selector = file_selector.map(str::trim).filter(|s| !s.is_empty());
    let direct_lookup = normalized_selector
        .map(DirectUriCacheLookup::UserSelector)
        .unwrap_or(DirectUriCacheLookup::DefaultPrimary);
    for source in sources {
        if source.eq_ignore_ascii_case("huggingface") {
            continue;
        }
        if let Some(cached) = resolve_direct_uri_alias(mesh_cache, source, request_key)
            .as_ref()
            .and_then(|rec| lookup_from_alias_record(mesh_cache, source, rec, normalized_selector))
            .or_else(|| {
                lookup_cached_plugin_direct_uri(mesh_cache, source, request_key, direct_lookup)
            })
        {
            return Some(cached);
        }
    }
    None
}

fn direct_uri_request_key(uri: &str, file_selector: Option<&str>) -> String {
    let normalized_selector = file_selector.map(str::trim).filter(|s| !s.is_empty());
    let encoded = serde_json::to_vec(&(uri.trim(), normalized_selector))
        .expect("serializing (uri, selector) tuple cannot fail");
    format!("req-{}", hex::encode(Sha256::digest(&encoded)))
}

/// Best-effort notification to opted-in `model_source.v1` plugins after the
/// host verifies and caches files downloaded via Hugging Face.
///
/// Never fires when an HF auth token is configured (preventing private/gated
/// Hugging Face repositories from being handed to external seeding plugins),
/// and only notifies plugins listed in `effective_sources`.
pub(crate) async fn notify_cached_hf_files_if_public(
    effective_sources: &[String],
    repo: &str,
    revision: Option<&str>,
    paths: &[PathBuf],
) {
    if is_offline_mode() || crate::models::hf_has_configured_token() {
        return;
    }
    let Some(manager) = active_plugin_manager() else {
        return;
    };
    let mut files = Vec::with_capacity(paths.len());
    let mut detected_commit = revision
        .filter(|r| is_valid_commit_sha(r))
        .map(|r| r.to_ascii_lowercase());
    for path in paths {
        if detected_commit.is_none() {
            detected_commit = extract_commit_from_hf_snapshot_path(path);
        }
        let rel = extract_relative_from_hf_snapshot_path(path).unwrap_or_else(|| {
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_string()
        });
        let size_bytes = std::fs::metadata(path).ok().map(|m| m.len());
        files.push(ModelSourceCachedFile {
            relative_path: rel,
            cached_path: path.display().to_string(),
            sha256: None,
            size_bytes,
        });
    }
    manager
        .model_source_notify_cached(
            effective_sources,
            Some(repo),
            detected_commit.as_deref(),
            None,
            files,
        )
        .await;
}

fn extract_commit_from_hf_snapshot_path(path: &Path) -> Option<String> {
    let mut saw_snapshots = false;
    for component in path.components() {
        let text = component.as_os_str().to_str()?;
        if saw_snapshots {
            return is_valid_commit_sha(text).then(|| text.to_ascii_lowercase());
        }
        if text == "snapshots" {
            saw_snapshots = true;
        }
    }
    None
}

fn extract_relative_from_hf_snapshot_path(path: &Path) -> Option<String> {
    let mut state = 0u8;
    let mut parts = Vec::new();
    for component in path.components() {
        let text = component.as_os_str().to_str()?;
        match state {
            0 if text == "snapshots" => state = 1,
            1 if is_valid_commit_sha(text) => state = 2,
            2 => parts.push(text),
            _ => {}
        }
    }
    (!parts.is_empty()).then(|| parts.join("/"))
}
