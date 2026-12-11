//! Index registry construction, repo-addressed and direct BitTorrent transfers, and cache hits.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use mesh_llm_config::{DEFAULT_PIRATEFACE_INDEX_URL, DownloadsConfig, TorrentIndexKind};
use mesh_llm_torrent::cache::{
    CommittedCacheFile, commit_to_bt_cache, commit_to_hf_cache, hf_repo_folder_name,
    lookup_cached_bt,
};
use mesh_llm_torrent::index::direct::candidate_from_direct_ref;
use mesh_llm_torrent::index::json_index::GenericJsonTorrentIndex;
use mesh_llm_torrent::index::pirateface::PirateFaceIndex;
use mesh_llm_torrent::reference::{is_commit_sha, normalize_torrent_path, redact_torrent_label};
use mesh_llm_torrent::{
    FileSelectionCallback, IndexRegistry, TorrentDownloadOptions, TorrentFileEntry, TorrentIndex,
    download_torrent_files,
};

use super::progress::{render_torrent_progress, transfer_stats_from_download};
use super::selection::{
    build_direct_selection, select_candidate_files, select_matching_cached_files,
    select_primary_committed_file,
};
use crate::models::catalog::HfDownload;
use crate::models::download_policy::{DownloadSourceOverride, ensure_bittorrent_opted_in};
use crate::models::{huggingface_hub_cache_dir, mesh_llm_cache_dir, track_managed_model_usage};

/// Request parameters for downloading a repo-addressed model via BitTorrent indexes.
pub(super) struct RepoTorrentRequest<'a> {
    pub(super) repo: &'a str,
    pub(super) revision: Option<&'a str>,
    pub(super) file_or_selector: &'a str,
    pub(super) label: &'a str,
    pub(super) config: &'a DownloadsConfig,
    pub(super) progress: bool,
    pub(super) hf_cache_dir: &'a Path,
    pub(super) initial_peers: Vec<SocketAddr>,
}

/// Request parameters for downloading a direct BitTorrent ref (`bt://`, `magnet:?`, `.torrent`).
pub(super) struct DirectTorrentRequest<'a> {
    pub(super) input: &'a str,
    pub(super) explicit_file: Option<&'a str>,
    pub(super) config: &'a DownloadsConfig,
    pub(super) progress: bool,
    pub(super) bt_cache_dir: &'a Path,
    pub(super) initial_peers: Vec<SocketAddr>,
}

/// Build the configured [`IndexRegistry`] from `config`.
pub fn build_index_registry(config: &DownloadsConfig) -> IndexRegistry {
    let mut registry = IndexRegistry::new();
    for entry in config.effective_indexes() {
        if let Some(index) = build_single_index(&entry) {
            registry.push(index);
        }
    }
    registry
}

fn build_single_index(
    entry: &mesh_llm_config::TorrentIndexConfig,
) -> Option<Arc<dyn TorrentIndex>> {
    if !entry.enabled {
        return None;
    }
    match entry.kind {
        TorrentIndexKind::Gossip => {
            // Phase 2 will attach live peer gossip hints here.
            tracing::debug!("gossip torrent index registered (awaiting Phase 2 peer hints)");
            None
        }
        TorrentIndexKind::Pirateface => build_pirateface_index(entry),
        TorrentIndexKind::JsonIndex => build_json_index(entry),
    }
}

fn build_pirateface_index(
    entry: &mesh_llm_config::TorrentIndexConfig,
) -> Option<Arc<dyn TorrentIndex>> {
    let url = entry
        .url
        .as_deref()
        .filter(|u| !u.trim().is_empty())
        .unwrap_or(DEFAULT_PIRATEFACE_INDEX_URL);
    let name = entry
        .name
        .clone()
        .unwrap_or_else(|| "pirateface".to_string());
    match PirateFaceIndex::new(name, url) {
        Ok(index) => Some(Arc::new(index)),
        Err(error) => {
            tracing::warn!("failed to init pirateface index: {error:#}");
            None
        }
    }
}

fn build_json_index(entry: &mesh_llm_config::TorrentIndexConfig) -> Option<Arc<dyn TorrentIndex>> {
    let Some(url) = entry.url.as_deref().filter(|u| !u.trim().is_empty()) else {
        tracing::warn!("skipping json_index torrent index without url");
        return None;
    };
    let name = entry
        .name
        .clone()
        .unwrap_or_else(|| "json_index".to_string());
    match GenericJsonTorrentIndex::new(name, url) {
        Ok(index) => Some(Arc::new(index)),
        Err(error) => {
            tracing::warn!("failed to init json_index: {error:#}");
            None
        }
    }
}

/// Resolve and download a repository model via the configured BitTorrent indexes,
/// committing verified files into the canonical Hugging Face Hub cache layout.
pub async fn download_repo_via_bittorrent(
    repo: &str,
    revision: Option<&str>,
    file_or_selector: &str,
    label: &str,
    config: &DownloadsConfig,
    progress: bool,
) -> Result<HfDownload> {
    let hf_cache_dir = huggingface_hub_cache_dir();
    let registry = build_index_registry(config);
    let req = RepoTorrentRequest {
        repo,
        revision,
        file_or_selector,
        label,
        config,
        progress,
        hf_cache_dir: &hf_cache_dir,
        initial_peers: Vec::new(),
    };
    download_repo_with_registry(&registry, &req).await
}

pub(super) async fn download_repo_with_registry(
    registry: &IndexRegistry,
    req: &RepoTorrentRequest<'_>,
) -> Result<HfDownload> {
    if let Some(cached) = find_cached_hf_repo_download(
        req.hf_cache_dir,
        req.repo,
        req.revision,
        req.file_or_selector,
    ) {
        return Ok(cached);
    }
    if registry.is_empty() {
        bail!(
            "No BitTorrent torrent indexes are enabled; configure [downloads.bittorrent.indexes] or pass a direct magnet:/bt:///.torrent reference"
        );
    }

    let candidates = registry.resolve_repo(req.repo, req.revision).await;
    if candidates.is_empty() {
        bail!("No approved BitTorrent swarms found for {}", req.repo);
    }

    let mut errors = Vec::new();
    for candidate in candidates {
        if !candidate.trusted_manifest {
            errors.push(format!(
                "index '{}': candidate missing complete SHA-256 manifest (fail-closed)",
                candidate.source_index
            ));
            continue;
        }
        let Some(commit_revision) = candidate
            .revision
            .as_deref()
            .filter(|rev| is_commit_sha(rev))
        else {
            errors.push(format!(
                "index '{}': candidate missing valid 40-char commit revision",
                candidate.source_index
            ));
            continue;
        };
        let Ok(selected) = select_candidate_files(&candidate.files, req.file_or_selector) else {
            continue;
        };

        // Re-check the HF cache against the index's exact commit SHA before starting a
        // BitTorrent session: if `refs/main` was missing or pointed elsewhere while this
        // commit's snapshot is already on disk, skip the multi-GB transfer.
        if let Some(cached) = find_cached_hf_repo_download(
            req.hf_cache_dir,
            req.repo,
            Some(commit_revision),
            req.file_or_selector,
        ) {
            return Ok(cached);
        }

        // Keep staging under the HF cache root so atomic rename stays on the same filesystem.
        let staging_root = req.hf_cache_dir.join(".mesh-llm-bt-staging");
        let mut opts = build_download_options(
            req.label,
            req.config,
            req.progress,
            staging_root,
            selected.all_files.clone(),
            None,
            req.initial_peers.clone(),
        );
        if !req.initial_peers.is_empty() {
            opts.disable_trackers = true;
            opts.enable_lsd = false;
        }

        let downloaded = match download_torrent_files(&candidate, &opts).await {
            Ok(result) => result,
            Err(error) => {
                errors.push(format!("index '{}': {error:#}", candidate.source_index));
                continue;
            }
        };

        let update_main_ref = req.revision.is_none() || req.revision == Some("main");
        let hf_cache_owned = req.hf_cache_dir.to_path_buf();
        let repo_owned = req.repo.to_string();
        let rev_owned = commit_revision.to_string();
        let staging_dir = downloaded.staging_dir.clone();
        let total_bytes = downloaded.total_bytes;
        let elapsed = downloaded.elapsed;

        let committed = tokio::task::spawn_blocking(move || {
            let result = commit_to_hf_cache(
                &hf_cache_owned,
                &repo_owned,
                &rev_owned,
                &downloaded,
                update_main_ref,
            );
            let _ = std::fs::remove_dir_all(&staging_dir);
            result
        })
        .await
        .context("BitTorrent HF cache commit task panicked")?;

        let committed = match committed {
            Ok(files) => files,
            Err(error) => {
                errors.push(format!(
                    "index '{}' verification/commit failed: {error:#}",
                    candidate.source_index
                ));
                continue;
            }
        };

        return finalize_repo_download(
            req.repo,
            commit_revision,
            &selected.primary_file,
            committed,
            total_bytes,
            elapsed,
        );
    }

    if errors.is_empty() {
        bail!(
            "Found BitTorrent swarm(s) for {}, but none matched requested file/quant '{}'",
            req.repo,
            req.file_or_selector
        );
    }
    bail!(
        "BitTorrent download failed for {} ({}): {}",
        req.repo,
        req.file_or_selector,
        errors.join("; ")
    )
}

fn finalize_repo_download(
    repo: &str,
    commit_revision: &str,
    primary_file: &str,
    committed: Vec<CommittedCacheFile>,
    total_bytes: u64,
    elapsed: Duration,
) -> Result<HfDownload> {
    let primary_norm = normalize_torrent_path(primary_file);
    let path = committed
        .iter()
        .find(|f| {
            normalize_torrent_path(&f.relative_path.to_string_lossy())
                .eq_ignore_ascii_case(&primary_norm)
        })
        .map(|f| f.path.clone())
        .or_else(|| committed.first().map(|f| f.path.clone()))
        .context("BitTorrent commit produced no files")?;
    let paths: Vec<PathBuf> = committed.into_iter().map(|f| f.path).collect();
    let transfer_stats = transfer_stats_from_download(total_bytes, elapsed);

    let display_name = Path::new(primary_file)
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or(primary_file);
    let model_ref = format!("{repo}@{commit_revision}/{primary_file}");
    if let Err(err) =
        track_managed_model_usage(&path, &paths, display_name, Some(&model_ref), "bittorrent")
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

/// Download a direct `bt://...`, `magnet:?...`, or local `.torrent` reference into
/// MeshLLM's BitTorrent-native cache (`~/.cache/mesh-llm/torrents/<infohash_v1>/`).
///
/// Enforces the BitTorrent opt-in gate (honoring both per-call `source_override` and the
/// process-level `serve --download-source` override) and checks local cache first.
pub async fn download_direct_torrent_ref(
    input: &str,
    explicit_file: Option<&str>,
    config: &DownloadsConfig,
    source_override: DownloadSourceOverride,
    progress: bool,
) -> Result<HfDownload> {
    ensure_bittorrent_opted_in(config, source_override)?;
    let bt_cache_dir = mesh_llm_cache_dir().join("torrents");
    let req = DirectTorrentRequest {
        input,
        explicit_file,
        config,
        progress,
        bt_cache_dir: &bt_cache_dir,
        initial_peers: Vec::new(),
    };
    download_direct_torrent_ref_in(&req).await
}

pub(super) async fn download_direct_torrent_ref_in(
    req: &DirectTorrentRequest<'_>,
) -> Result<HfDownload> {
    let candidate = candidate_from_direct_ref(req.input)?;
    let requested_file = req
        .explicit_file
        .map(str::trim)
        .filter(|f| !f.is_empty())
        .map(str::to_string)
        .or_else(|| {
            (candidate.files.len() == 1 && candidate.torrent_bytes.is_none())
                .then(|| candidate.files[0].path.clone())
        });

    // Check BitTorrent-native cache before opening any network session.
    // Bare magnets (`requested_file.is_none()`) only hit cache when a previous bare
    // selection recorded `default_primary_path`, so an earlier `--file` fetch does not
    // masquerade as the torrent's default primary file.
    if let Some(infohash_v1) = candidate.canonical_infohash()
        && let Some(lookup) = lookup_cached_bt(req.bt_cache_dir, infohash_v1)
        && let Some((primary_path, matched_paths)) = select_matching_cached_files(
            &lookup.files,
            requested_file.as_deref(),
            lookup.default_primary_path.as_deref(),
        )
    {
        return Ok(HfDownload {
            path: primary_path,
            paths: matched_paths,
            transfer_stats: None,
        });
    }

    let (target_files, file_selector) =
        build_direct_selection(&candidate, requested_file.as_deref())?;
    let label = redact_torrent_label(req.input);
    let staging_root = req.bt_cache_dir.join(".bt-staging");
    let mut opts = build_download_options(
        &label,
        req.config,
        req.progress,
        staging_root,
        target_files.clone(),
        file_selector,
        req.initial_peers.clone(),
    );
    if !req.initial_peers.is_empty() {
        opts.disable_trackers = true;
        opts.enable_lsd = false;
    }

    let downloaded = download_torrent_files(&candidate, &opts).await?;
    let infohash_v1 = downloaded.infohash_v1.clone();
    let total_bytes = downloaded.total_bytes;
    let elapsed = downloaded.elapsed;
    let staging_dir = downloaded.staging_dir.clone();
    let bt_cache_owned = req.bt_cache_dir.to_path_buf();
    let default_primary_for_meta = requested_file
        .is_none()
        .then(|| {
            downloaded
                .files
                .iter()
                .find(|f| {
                    let name = f.relative_path.to_string_lossy().to_ascii_lowercase();
                    name.ends_with(".gguf") && !name.contains("mmproj") && !name.contains("imatrix")
                })
                .or_else(|| {
                    downloaded.files.iter().find(|f| {
                        f.relative_path
                            .to_string_lossy()
                            .to_ascii_lowercase()
                            .ends_with(".safetensors")
                    })
                })
                .or_else(|| downloaded.files.first())
                .map(|f| normalize_torrent_path(&f.relative_path.to_string_lossy()))
        })
        .flatten();

    let committed = tokio::task::spawn_blocking(move || {
        let result = commit_to_bt_cache(
            &bt_cache_owned,
            &downloaded,
            default_primary_for_meta.as_deref(),
        );
        let _ = std::fs::remove_dir_all(&staging_dir);
        result
    })
    .await
    .context("BitTorrent cache commit task panicked")??;

    let primary =
        select_primary_committed_file(&committed, requested_file.as_deref(), &target_files)
            .context("BitTorrent download committed no usable files")?;
    let paths: Vec<PathBuf> = committed.iter().map(|f| f.path.clone()).collect();
    let transfer_stats = transfer_stats_from_download(total_bytes, elapsed);

    let primary_rel = normalize_torrent_path(&primary.relative_path.to_string_lossy());
    let model_ref = format!("bt://{infohash_v1}/{primary_rel}");
    let display_name = primary
        .path
        .file_name()
        .and_then(|v| v.to_str())
        .unwrap_or(&primary_rel);
    if let Err(err) = track_managed_model_usage(
        &primary.path,
        &paths,
        display_name,
        Some(&model_ref),
        "bittorrent",
    ) {
        tracing::warn!(
            "failed to record managed model usage for {}: {err}",
            primary.path.display()
        );
    }

    Ok(HfDownload {
        path: primary.path.clone(),
        paths,
        transfer_stats,
    })
}

pub(super) fn find_cached_hf_repo_download(
    hf_cache_dir: &Path,
    repo: &str,
    revision: Option<&str>,
    file_or_selector: &str,
) -> Option<HfDownload> {
    let repo_folder = hf_repo_folder_name(repo).ok()?;
    let snapshots_dir = hf_cache_dir.join(&repo_folder).join("snapshots");
    let commit = match revision {
        Some(rev) if is_commit_sha(rev) => rev.to_ascii_lowercase(),
        None => std::fs::read_to_string(hf_cache_dir.join(&repo_folder).join("refs/main"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| is_commit_sha(s))?,
        Some(rev) if rev.eq_ignore_ascii_case("main") => {
            std::fs::read_to_string(hf_cache_dir.join(&repo_folder).join("refs/main"))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| is_commit_sha(s))?
        }
        Some(_) => return None,
    };
    let snapshot_root = snapshots_dir.join(&commit);
    if !snapshot_root.is_dir() {
        return None;
    }
    let files = collect_snapshot_files(&snapshot_root);
    if files.is_empty() {
        return None;
    }
    let selected = select_candidate_files(&files, file_or_selector).ok()?;
    let primary_path = snapshot_root.join(&selected.primary_file);
    if !primary_path.is_file() {
        return None;
    }
    let mut paths = Vec::new();
    for rel in &selected.all_files {
        let p = snapshot_root.join(rel);
        if !p.is_file() {
            return None;
        }
        paths.push(p);
    }
    Some(HfDownload {
        path: primary_path,
        paths,
        transfer_stats: None,
    })
}

fn collect_snapshot_files(snapshot_root: &Path) -> Vec<TorrentFileEntry> {
    let mut out = Vec::new();
    collect_snapshot_files_rec(snapshot_root, snapshot_root, &mut out);
    out
}

fn collect_snapshot_files_rec(root: &Path, current: &Path, out: &mut Vec<TorrentFileEntry>) {
    let Ok(entries) = std::fs::read_dir(current) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_snapshot_files_rec(root, &path, out);
        } else if path.is_file()
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(TorrentFileEntry {
                path: normalize_torrent_path(&rel.to_string_lossy()),
                size_bytes: std::fs::metadata(&path).ok().map(|m| m.len()),
                sha256: None,
                merkle_root: None,
            });
        }
    }
}

fn build_download_options(
    label: &str,
    config: &DownloadsConfig,
    progress: bool,
    staging_root: PathBuf,
    target_files: Vec<String>,
    file_selector: Option<FileSelectionCallback>,
    initial_peers: Vec<SocketAddr>,
) -> TorrentDownloadOptions {
    let mut opts = TorrentDownloadOptions::new(staging_root);
    opts.target_files = target_files;
    opts.file_selector = file_selector;
    opts.enable_dht = config.effective_enable_dht();
    opts.max_upload_bytes_per_sec = config.effective_max_upload_bytes_per_sec();
    opts.stall_timeout = Duration::from_secs(config.effective_stall_timeout_secs());
    opts.initial_peers = initial_peers;
    if progress {
        let safe_label = redact_torrent_label(label);
        let last_draw = Arc::new(Mutex::new(None::<Instant>));
        opts.on_progress = Some(Arc::new(move |snap| {
            render_torrent_progress(&safe_label, snap, &last_draw);
        }));
    }
    opts
}
