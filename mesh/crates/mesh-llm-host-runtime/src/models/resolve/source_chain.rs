//! Ordered model-source execution (`huggingface` + `model_source.v1` plugins).
//!
//! Enforces host-owned trust and fallback invariants across all model
//! acquisition paths:
//! - HTTP 401 (`AuthRequired`) and 403 (`Forbidden`) from Hugging Face never
//!   fall back to a plugin.
//! - Repo-addressed plugin fetches always stage into a unique host directory,
//!   verify SHA-256 and 40-hex commit SHA (fail-closed), and commit atomically
//!   into the canonical Hugging Face cache.
//! - Direct URI schemes (`bt://`, `magnet:?`, `ipfs://`, etc.) are allowed
//!   only on local paths when a matching `model_source.v1` plugin is opted in,
//!   and are unconditionally refused on peer stage-fetch paths.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use hf_hub::HFError;
use mesh_llm_plugin::model_source::{
    ModelSourceCachedFile, ModelSourceExpectedFile, ModelSourceFetchRequest,
};

use crate::models::download_policy::{
    active_plugin_manager, effective_sources_for_model, is_huggingface_source,
    parse_direct_uri_scheme,
};
use crate::models::plugin_cache::{
    CommittedDirectUriFiles, CommittedRepoFiles, StagingDirGuard,
    commit_plugin_direct_uri_files_to_cache, commit_plugin_repo_files_to_hf_cache,
    find_cached_hf_repo_file, is_valid_commit_sha, lookup_cached_plugin_direct_uri,
    validate_relative_path,
};
use crate::models::{
    DownloadTransferStats, huggingface_hub_cache_dir, mesh_llm_cache_dir, track_managed_model_usage,
};
use crate::plugin::model_source::{MODEL_SOURCE_FETCH_TIMEOUT, MODEL_SOURCE_METADATA_TIMEOUT};

/// Whether a Hugging Face failure may fall back to a subsequent configured
/// `model_source.v1` plugin.
///
/// Private and license-gated repositories return HTTP 401 (`AuthRequired`) or
/// HTTP 403 (`Forbidden`). Those must never fall back to third-party plugins.
pub(crate) fn should_fallback_hf_error_to_plugin(error: &anyhow::Error) -> bool {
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

/// Fetch one or more files for a Hugging Face repository from a named
/// `model_source.v1` plugin, verify SHA-256 + commit SHA, and commit atomically
/// into the canonical Hugging Face cache.
pub(crate) async fn fetch_repo_files_via_plugin(
    plugin_name: &str,
    repo: &str,
    revision: Option<&str>,
    requested_files: &[String],
    host_expected_sha256: &BTreeMap<String, String>,
) -> Result<(CommittedRepoFiles, Option<DownloadTransferStats>)> {
    if requested_files.is_empty() {
        bail!("Cannot fetch zero files from model source plugin '{plugin_name}'");
    }
    let hf_cache_dir = huggingface_hub_cache_dir();

    // Check canonical HF cache first so re-running with a plugin before HF
    // hits local cache instead of re-downloading.
    if let Some(cached) = try_cached_repo_files(&hf_cache_dir, repo, revision, requested_files) {
        return Ok((cached, None));
    }

    let manager = active_plugin_manager().with_context(|| {
        format!("Model source plugin '{plugin_name}' is configured but no plugin runtime is active")
    })?;
    let plugin = manager
        .model_source_plugin_by_name(plugin_name)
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
    let mut resolved_revision = revision
        .filter(|rev| is_valid_commit_sha(rev))
        .map(|rev| rev.to_ascii_lowercase());

    // When the plugin supports `describe`, query expected digests and commit
    // metadata upfront so the host can pass expectations into `fetch`.
    if plugin.supports_describe
        && (resolved_revision.is_none()
            || requested_files
                .iter()
                .any(|f| !expected_sha256.contains_key(f)))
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
        for file_info in desc.files {
            if let Ok(rel) = validate_relative_path(&file_info.path)
                && let Some(sha) = file_info.sha256
                && !expected_sha256.contains_key(&rel)
            {
                expected_sha256.insert(rel, sha);
            }
        }
    }

    let expected_files = requested_files
        .iter()
        .map(|path| ModelSourceExpectedFile {
            path: path.clone(),
            expected_sha256: expected_sha256.get(path).cloned(),
            size_bytes: None,
        })
        .collect::<Vec<_>>();

    let staging = StagingDirGuard::create_under(&mesh_llm_cache_dir())?;
    let fetch_request = ModelSourceFetchRequest {
        repo: Some(repo.to_string()),
        revision: resolved_revision
            .clone()
            .or_else(|| revision.map(str::to_string)),
        file: requested_files.first().cloned(),
        direct_uri: None,
        dest_dir: staging.path().display().to_string(),
        expected_sha256: requested_files
            .first()
            .and_then(|f| expected_sha256.get(f).cloned()),
        expected_files,
        deadline_ms: Some(MODEL_SOURCE_FETCH_TIMEOUT.as_millis() as u64),
    };

    let fetch_result = manager
        .model_source_fetch(
            &plugin.plugin_name,
            fetch_request,
            MODEL_SOURCE_FETCH_TIMEOUT,
        )
        .await
        .with_context(|| {
            format!(
                "Model source plugin '{}' failed to fetch {repo}",
                plugin.plugin_name
            )
        })?;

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

    let committed = commit_plugin_repo_files_to_hf_cache(
        &hf_cache_dir,
        repo,
        revision,
        commit_rev,
        staging.path(),
        &fetch_result.files,
        &expected_sha256,
    )
    .await?;

    // Verify every requested file is present in the committed snapshot.
    for requested in requested_files {
        let rel = validate_relative_path(requested)?;
        if !committed.files.contains_key(&rel) {
            bail!(
                "Model source plugin '{}' did not provide requested file {rel:?} for {repo}",
                plugin.plugin_name
            );
        }
    }

    // Best-effort notify_cached for opt-in seeding/gossip plugins.
    manager
        .model_source_notify_cached(
            Some(repo),
            Some(&committed.revision),
            None,
            committed.cached_records.clone(),
        )
        .await;

    let stats = transfer_stats_from_fetch(fetch_result.total_bytes, fetch_result.elapsed_ms);
    Ok((committed, stats))
}

fn transfer_stats_from_fetch(bytes: u64, elapsed_ms: u64) -> Option<DownloadTransferStats> {
    if bytes == 0 {
        return None;
    }
    let elapsed = std::time::Duration::from_millis(elapsed_ms);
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
    let Some(manager) = active_plugin_manager() else {
        bail!("No model_source.v1 plugin runtime is active to describe {repo}");
    };
    let mut last_error: Option<anyhow::Error> = None;
    for source in sources {
        if is_huggingface_source(source) {
            continue;
        }
        let Ok(Some(plugin)) = manager.model_source_plugin_by_name(source).await else {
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

/// Resolve and fetch a local direct plugin URI (for example `bt://...`,
/// `magnet:?...`, `ipfs://...`) through an opted-in `model_source.v1` plugin.
///
/// Must NEVER be called on peer stage-fetch paths.
pub(crate) async fn download_direct_uri_via_plugin(
    uri: &str,
    file_selector: Option<&str>,
    model_id: Option<&str>,
) -> Result<(CommittedDirectUriFiles, Option<DownloadTransferStats>)> {
    let scheme = parse_direct_uri_scheme(uri)
        .with_context(|| format!("Not a supported direct model source URI: {uri:?}"))?;
    let sources = effective_sources_for_model(model_id);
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
    if let Some(hint_id) = stable_direct_uri_cache_key(&scheme, uri)
        && let Some(cached) = lookup_cached_plugin_direct_uri(
            &mesh_cache,
            &plugin.plugin_name,
            &hint_id,
            file_selector,
        )
    {
        return Ok((cached, None));
    }

    let staging = StagingDirGuard::create_under(&mesh_cache)?;
    let fetch_request = ModelSourceFetchRequest {
        repo: None,
        revision: None,
        file: file_selector.map(str::to_string),
        direct_uri: Some(uri.to_string()),
        dest_dir: staging.path().display().to_string(),
        expected_sha256: None,
        expected_files: Vec::new(),
        deadline_ms: Some(MODEL_SOURCE_FETCH_TIMEOUT.as_millis() as u64),
    };
    let fetch_result = manager
        .model_source_fetch(
            &plugin.plugin_name,
            fetch_request,
            MODEL_SOURCE_FETCH_TIMEOUT,
        )
        .await
        .with_context(|| {
            format!(
                "Model source plugin '{}' failed to fetch direct URI {uri:?}",
                plugin.plugin_name
            )
        })?;

    let content_id = fetch_result
        .content_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| stable_direct_uri_cache_key(&scheme, uri))
        .with_context(|| {
            format!(
                "Model source plugin '{}' did not return a content_id for direct URI {uri:?}",
                plugin.plugin_name
            )
        })?;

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
        .model_source_notify_cached(None, None, Some(uri), committed.cached_records.clone())
        .await;

    let stats = transfer_stats_from_fetch(fetch_result.total_bytes, fetch_result.elapsed_ms);
    Ok((committed, stats))
}

/// Derive a safe deterministic cache key for a direct URI when its authority
/// segment is a clean identifier (for example `bt://<infohash>/...`), enabling
/// pre-fetch cache hits without calling the plugin.
fn stable_direct_uri_cache_key(scheme: &str, uri: &str) -> Option<String> {
    let rest = uri.trim().get(scheme.len() + 1..)?;
    let authority = rest.strip_prefix("//")?.split(['/', '?', '#']).next()?;
    if !authority.is_empty()
        && authority.len() <= 128
        && authority
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        Some(authority.to_ascii_lowercase())
    } else {
        None
    }
}

/// Best-effort notification to opt-in `model_source.v1` plugins after the host
/// verifies and caches files downloaded via Hugging Face.
pub(crate) async fn notify_cached_hf_files(repo: &str, revision: Option<&str>, paths: &[PathBuf]) {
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
        .model_source_notify_cached(Some(repo), detected_commit.as_deref(), None, files)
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
