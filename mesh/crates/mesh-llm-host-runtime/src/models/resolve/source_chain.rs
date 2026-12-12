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
    parse_direct_uri_scheme,
};
use crate::models::plugin_cache::{
    CommittedDirectUriFiles, CommittedRepoFiles, RepoCacheCommitRequest, StagingDirGuard,
    commit_plugin_direct_uri_files_to_cache, commit_plugin_repo_files_to_hf_cache,
    find_cached_hf_repo_file, is_valid_commit_sha, is_valid_sha256_hex,
    lookup_cached_plugin_direct_uri, validate_relative_path,
};
use crate::models::{
    DownloadTransferStats, huggingface_hub_cache_dir, mesh_llm_cache_dir, track_managed_model_usage,
};
use crate::plugin::model_source::{MODEL_SOURCE_FETCH_TIMEOUT, MODEL_SOURCE_METADATA_TIMEOUT};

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
                match call_hf().await {
                    Ok(download) => {
                        notify_cached_hf_files_if_public(&sources, repo, revision, &download.paths)
                            .await;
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
            if is_offline_mode() {
                last_error = Some(anyhow::anyhow!(
                    "Model asset {repo}/{file} is not cached in offline mode (HF_HUB_OFFLINE=1)"
                ));
                continue;
            }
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

    // Check canonical HF cache first so re-running with a plugin before HF
    // hits local cache instead of re-downloading.
    if let Some(cached) =
        try_cached_repo_files(&hf_cache_dir, repo, revision, &normalized_requested)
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

    let mut expected_sha256 = host_expected_sha256.clone();
    let pinned_requested_commit = revision
        .filter(|rev| is_valid_commit_sha(rev))
        .map(|rev| rev.to_ascii_lowercase());
    let mut resolved_revision = pinned_requested_commit.clone();

    // When the plugin supports `describe` and host digests are not exclusively
    // mandated, query expected digests and commit metadata upfront.
    if plugin.supports_describe
        && (resolved_revision.is_none()
            || (!require_host_digests
                && normalized_requested
                    .iter()
                    .any(|f| !expected_sha256.contains_key(f))))
        && let Ok(desc) = manager
            .model_source_describe(
                &plugin.plugin_name,
                repo,
                revision,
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
        if !require_host_digests {
            for file_info in desc.files {
                if let Ok(rel) = validate_relative_path(&file_info.path)
                    && let Some(sha) = file_info.sha256
                    && !expected_sha256.contains_key(&rel)
                {
                    expected_sha256.insert(rel, sha);
                }
            }
        }
    }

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

    let fetch_result = match manager
        .model_source_fetch(&plugin.plugin_name, fetch_request, timeout)
        .await
    {
        Ok(result) => result,
        Err(err) => {
            manager
                .model_source_cancel(&plugin.plugin_name, &fetch_id)
                .await;
            return Err(err).with_context(|| {
                format!(
                    "Model source plugin '{}' failed to fetch {repo}",
                    plugin.plugin_name
                )
            });
        }
    };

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

    // Best-effort notify_cached strictly to opted-in plugins in effective_sources.
    manager
        .model_source_notify_cached(
            effective_sources,
            Some(repo),
            Some(&committed.revision),
            None,
            committed.cached_records.clone(),
        )
        .await;

    let stats = transfer_stats_from_fetch(fetch_result.total_bytes, fetch_result.elapsed_ms);
    Ok((committed, stats))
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
/// advertises `supports_range_read`.
pub async fn read_repo_range_via_plugin(
    plugin_name: &str,
    range: crate::plugin::ModelSourceRangeRead<'_>,
) -> Result<ModelSourceRangeResult> {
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
    manager
        .model_source_read_range(&plugin.plugin_name, range, MODEL_SOURCE_METADATA_TIMEOUT)
        .await
}

fn transfer_stats_from_fetch(bytes: u64, elapsed_ms: u64) -> Option<DownloadTransferStats> {
    if bytes == 0 {
        return None;
    }
    let elapsed = Duration::from_millis(elapsed_ms);
    let bytes_per_sec = (elapsed_ms > 0).then(|| bytes as f64 / (elapsed_ms as f64 / 1000.0));
    Some(DownloadTransferStats {
        bytes,
        elapsed,
        bytes_per_sec,
    })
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

    let mesh_cache = mesh_llm_cache_dir();

    // Ask the plugin to resolve the URI to a stable content_id (ETag, OCI
    // digest, infohash, etc.) when supported; otherwise key on the SHA-256 of
    // the full URI so two paths under the same S3 bucket or NAS host never
    // collide.
    let resolved_hint_id = if plugin.supports_resolve && !is_offline_mode() {
        manager
            .model_source_resolve(
                &plugin.plugin_name,
                uri,
                file_selector,
                MODEL_SOURCE_METADATA_TIMEOUT,
            )
            .await
            .ok()
            .map(|res| res.content_id.trim().to_string())
            .filter(|id| !id.is_empty())
    } else {
        None
    };
    let lookup_id = resolved_hint_id
        .clone()
        .unwrap_or_else(|| full_uri_cache_key(uri));

    if let Some(cached) =
        lookup_cached_plugin_direct_uri(&mesh_cache, &plugin.plugin_name, &lookup_id, file_selector)
    {
        return Ok((cached, None));
    }
    if is_offline_mode() {
        bail!("Direct model URI {uri:?} is not cached in offline mode (HF_HUB_OFFLINE=1)");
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
    let fetch_result = match manager
        .model_source_fetch(
            &plugin.plugin_name,
            fetch_request,
            MODEL_SOURCE_FETCH_TIMEOUT,
        )
        .await
    {
        Ok(result) => result,
        Err(err) => {
            manager
                .model_source_cancel(&plugin.plugin_name, &fetch_id)
                .await;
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
        .unwrap_or_else(|| full_uri_cache_key(uri));

    let committed = commit_plugin_direct_uri_files_to_cache(
        &mesh_cache,
        &plugin.plugin_name,
        &content_id,
        staging.path(),
        &fetch_result.files,
        fetch_result.primary_relative_path.as_deref(),
        file_selector.is_none(),
    )
    .await?;

    let display_name = committed
        .primary_path
        .file_name()
        .and_then(|v| v.to_str())
        .unwrap_or(&content_id);
    if let Err(err) = track_managed_model_usage(
        &committed.primary_path,
        &committed.paths,
        display_name,
        Some(uri),
        &plugin.plugin_name,
    ) {
        tracing::warn!(
            path = %committed.primary_path.display(),
            error = %err,
            "failed to record managed model usage for plugin direct URI"
        );
    }

    manager
        .model_source_notify_cached(
            &sources,
            None,
            None,
            Some(uri),
            committed.cached_records.clone(),
        )
        .await;

    let stats = transfer_stats_from_fetch(fetch_result.total_bytes, fetch_result.elapsed_ms);
    Ok((committed, stats))
}

/// Deterministic SHA-256 cache key over the full trimmed URI, ensuring two
/// different objects on the same S3 bucket, NAS host, or OCI registry never
/// collide in the provider-scoped cache.
fn full_uri_cache_key(uri: &str) -> String {
    format!("uri-{}", hex::encode(Sha256::digest(uri.trim().as_bytes())))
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
    if crate::models::hf_token_override().is_some() {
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
