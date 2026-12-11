use std::net::SocketAddr;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use librqbit::{
    AddTorrent, AddTorrentOptions, AddTorrentResponse, DhtSessionConfig, ListOnlyResponse,
    ManagedTorrent, Session, SessionOptions, TorrentStatsState,
};

use crate::index::http::{build_index_http_client, read_bounded_response};
use crate::reference::{
    build_magnet_uri, normalize_torrent_path, parse_magnet_uri, redact_torrent_label,
    safe_relative_path, strip_web_seeds_from_magnet,
};
use crate::types::{
    DEFAULT_STALL_TIMEOUT_SECS, DownloadedTorrentFile, MAX_TORRENT_FILES,
    MAX_TORRENT_METAINFO_BYTES, TorrentCandidate, TorrentDownloadOptions, TorrentDownloadProgress,
    TorrentDownloadResult, TorrentFileEntry,
};

/// RAII guard that removes a temporary staging directory on Drop unless disarmed.
struct StagingDirGuard {
    path: PathBuf,
    armed: bool,
}

impl StagingDirGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StagingDirGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

struct PreparedDownload {
    torrent_bytes: Vec<u8>,
    only_files: Option<Vec<usize>>,
    seen_peers: Vec<SocketAddr>,
}

/// Download the selected files of `candidate` into a fresh staging directory under
/// `options.staging_root`, verify torrent metadata safety, report progress, enforce
/// bounded metadata & stall timeouts, and shut down cleanly on completion or error.
///
/// Any failure, timeout, or cancellation automatically deletes the staging directory.
pub async fn download_torrent_files(
    candidate: &TorrentCandidate,
    options: &TorrentDownloadOptions,
) -> Result<TorrentDownloadResult> {
    let started = Instant::now();
    // Fail fast for `.torrent` candidates (fetch metainfo, validate file safety, and
    // resolve selected file indices) before creating a staging directory or opening
    // BitTorrent sockets / DHT bootstrap.
    let preloaded = match load_torrent_bytes(candidate).await? {
        Some(torrent_bytes) => Some(prepare_from_torrent_bytes(
            torrent_bytes,
            Vec::new(),
            options,
        )?),
        None => None,
    };

    let staging_dir = prepare_staging_dir(&options.staging_root, candidate)?;
    let mut staging_guard = StagingDirGuard::new(staging_dir.clone());

    let session = create_download_session(&staging_dir, options).await?;
    let outcome = execute_download(
        &session,
        candidate,
        options,
        preloaded,
        &staging_dir,
        started,
    )
    .await;
    session.stop().await;

    let result = outcome?;
    staging_guard.disarm();
    Ok(result)
}

async fn execute_download(
    session: &Arc<Session>,
    candidate: &TorrentCandidate,
    options: &TorrentDownloadOptions,
    preloaded: Option<PreparedDownload>,
    staging_dir: &Path,
    started: Instant,
) -> Result<TorrentDownloadResult> {
    let prepared = match preloaded {
        Some(prepared) => prepared,
        None => {
            let (torrent_bytes, seen_peers) =
                resolve_magnet_metadata(session, candidate, options).await?;
            prepare_from_torrent_bytes(torrent_bytes, seen_peers, options)?
        }
    };
    let add_opts = build_download_add_options(candidate, options, &prepared, staging_dir);
    let timeout = effective_metadata_timeout(options);
    let response = tokio::time::timeout(
        timeout,
        session.add_torrent(
            AddTorrent::from_bytes(prepared.torrent_bytes),
            Some(add_opts),
        ),
    )
    .await
    .map_err(|_| {
        anyhow::anyhow!(
            "timed out after {}s adding torrent to BitTorrent session",
            timeout.as_secs()
        )
    })?
    .context("add torrent to librqbit session")?;

    let handle = response
        .into_handle()
        .context("librqbit session did not return a managed torrent handle")?;

    wait_with_progress_and_stall_check(&handle, options).await?;
    collect_downloaded_files(
        &handle,
        candidate,
        prepared.only_files.as_deref(),
        staging_dir,
        started.elapsed(),
    )
}

async fn create_download_session(
    staging_dir: &Path,
    options: &TorrentDownloadOptions,
) -> Result<Arc<Session>> {
    let mut session_opts = SessionOptions {
        dht: options.enable_dht.then_some(DhtSessionConfig {
            bootstrap_addrs: None,
            port: None,
            persistence: None,
        }),
        disable_trackers: options.disable_trackers,
        fastresume: false,
        persistence: None,
        listen: None,
        disable_local_service_discovery: !options.enable_lsd,
        client_name_and_version: Some("mesh-llm".to_string()),
        ..Default::default()
    };
    if options.max_upload_bytes_per_sec > 0 {
        let clamped = options.max_upload_bytes_per_sec.min(u64::from(u32::MAX)) as u32;
        session_opts.ratelimits.upload_bps = NonZeroU32::new(clamped);
    }
    Session::new_with_opts(staging_dir.to_path_buf(), session_opts)
        .await
        .context("initialize librqbit session")
}

fn prepare_from_torrent_bytes(
    torrent_bytes: Vec<u8>,
    seen_peers: Vec<SocketAddr>,
    options: &TorrentDownloadOptions,
) -> Result<PreparedDownload> {
    let discovered_files = parse_validated_file_entries(&torrent_bytes)?;
    let selected_paths = choose_target_paths(&discovered_files, options)?;
    let only_files = match_selected_file_indices(&discovered_files, &selected_paths)?;
    Ok(PreparedDownload {
        torrent_bytes,
        only_files,
        seen_peers,
    })
}

async fn resolve_magnet_metadata(
    session: &Arc<Session>,
    candidate: &TorrentCandidate,
    options: &TorrentDownloadOptions,
) -> Result<(Vec<u8>, Vec<SocketAddr>)> {
    let raw_magnet = candidate
        .magnet
        .clone()
        .or_else(|| {
            build_magnet_uri(
                candidate.infohash_v1.as_deref(),
                candidate.infohash_v2.as_deref(),
                &candidate.trackers,
            )
        })
        .context("torrent candidate has neither .torrent metadata nor magnet/infohash")?;
    // Strictly validate that `raw_magnet` is a `magnet:?` URI with a valid v1 `btih`
    // before passing it to `AddTorrent::from_url` (which otherwise accepts arbitrary `http(s)://` URLs).
    let parsed_magnet = parse_magnet_uri(&raw_magnet)
        .context("refusing non-magnet URL in BitTorrent metadata resolution")?;
    if let Some(expected_v1) = candidate.infohash_v1.as_deref() {
        anyhow::ensure!(
            parsed_magnet.infohash_v1.eq_ignore_ascii_case(expected_v1),
            "magnet infohash {} does not match candidate infohash {expected_v1}",
            parsed_magnet.infohash_v1
        );
    }
    let magnet = strip_web_seeds_from_magnet(&raw_magnet);
    let label = redact_torrent_label(&magnet);
    let initial_peers = merged_initial_peers(candidate, options, &[]);
    let trackers = (!candidate.trackers.is_empty()).then(|| candidate.trackers.clone());
    let list_opts = AddTorrentOptions {
        list_only: true,
        disable_trackers: options.disable_trackers,
        initial_peers: (!initial_peers.is_empty()).then_some(initial_peers),
        trackers,
        ..Default::default()
    };

    let timeout = effective_metadata_timeout(options);
    let response = tokio::time::timeout(
        timeout,
        session.add_torrent(AddTorrent::from_url(magnet), Some(list_opts)),
    )
    .await
    .map_err(|_| {
        anyhow::anyhow!(
            "timed out after {}s resolving BitTorrent metadata for {label}",
            timeout.as_secs()
        )
    })?
    .with_context(|| format!("resolve BitTorrent metadata for {label}"))?;

    let AddTorrentResponse::ListOnly(ListOnlyResponse {
        torrent_bytes,
        seen_peers,
        ..
    }) = response
    else {
        bail!("expected list-only metadata response for {label}");
    };
    anyhow::ensure!(
        torrent_bytes.len() <= MAX_TORRENT_METAINFO_BYTES,
        "resolved torrent metainfo for {label} exceeds {MAX_TORRENT_METAINFO_BYTES} byte limit"
    );
    Ok((torrent_bytes.to_vec(), seen_peers))
}

fn build_download_add_options(
    candidate: &TorrentCandidate,
    options: &TorrentDownloadOptions,
    prepared: &PreparedDownload,
    staging_dir: &Path,
) -> AddTorrentOptions {
    let initial_peers = merged_initial_peers(candidate, options, &prepared.seen_peers);
    let trackers = (!candidate.trackers.is_empty()).then(|| candidate.trackers.clone());
    AddTorrentOptions {
        overwrite: true,
        output_folder: Some(staging_dir.to_string_lossy().into_owned()),
        only_files: prepared.only_files.clone(),
        disable_trackers: options.disable_trackers,
        initial_peers: (!initial_peers.is_empty()).then_some(initial_peers),
        trackers,
        ..Default::default()
    }
}

fn merged_initial_peers(
    candidate: &TorrentCandidate,
    options: &TorrentDownloadOptions,
    seen_peers: &[SocketAddr],
) -> Vec<SocketAddr> {
    let mut peers = candidate.direct_peers.clone();
    for peer in options.initial_peers.iter().chain(seen_peers.iter()) {
        if !peers.contains(peer) {
            peers.push(*peer);
        }
    }
    peers
}

fn effective_metadata_timeout(options: &TorrentDownloadOptions) -> Duration {
    if options.stall_timeout.is_zero() {
        Duration::from_secs(DEFAULT_STALL_TIMEOUT_SECS)
    } else {
        options.stall_timeout
    }
}

async fn load_torrent_bytes(candidate: &TorrentCandidate) -> Result<Option<Vec<u8>>> {
    if let Some(bytes) = candidate.torrent_bytes.as_ref() {
        anyhow::ensure!(
            bytes.len() <= MAX_TORRENT_METAINFO_BYTES,
            "torrent metainfo exceeds {MAX_TORRENT_METAINFO_BYTES} bytes"
        );
        return Ok(Some(bytes.clone()));
    }
    let Some(url) = candidate.torrent_url.as_deref() else {
        return Ok(None);
    };
    anyhow::ensure!(
        url.starts_with("http://") || url.starts_with("https://"),
        "torrent_url must be an http:// or https:// URL"
    );
    match fetch_torrent_bytes_http(url).await {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if candidate.magnet.is_some() || candidate.infohash_v1.is_some() => {
            tracing::warn!(
                url = %redact_torrent_label(url),
                "failed to fetch .torrent over HTTP, falling back to magnet: {error:#}"
            );
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

async fn fetch_torrent_bytes_http(url: &str) -> Result<Vec<u8>> {
    let label = redact_torrent_label(url);
    let client = build_index_http_client(20)?;
    let response = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("GET {label}"))?
        .error_for_status()
        .with_context(|| format!("HTTP error fetching {label}"))?;
    read_bounded_response(response, MAX_TORRENT_METAINFO_BYTES, &label).await
}

fn parse_validated_file_entries(torrent_bytes: &[u8]) -> Result<Vec<TorrentFileEntry>> {
    let parsed = librqbit::torrent_from_bytes(torrent_bytes).context("parse torrent metainfo")?;
    let validated = parsed
        .info
        .data
        .validate()
        .context("validate torrent info")?;
    let mut entries = Vec::new();
    for detail in validated.iter_file_details() {
        anyhow::ensure!(
            entries.len() < MAX_TORRENT_FILES,
            "torrent exceeds maximum allowed file count ({MAX_TORRENT_FILES})"
        );
        let raw = detail.filename.to_pathbuf().to_string_lossy().into_owned();
        let safe = safe_relative_path(&raw)?;
        entries.push(TorrentFileEntry {
            path: normalize_torrent_path(&safe.to_string_lossy()),
            size_bytes: Some(detail.len),
            sha256: None,
            merkle_root: None,
        });
    }
    Ok(entries)
}

fn choose_target_paths(
    discovered_files: &[TorrentFileEntry],
    options: &TorrentDownloadOptions,
) -> Result<Vec<String>> {
    if !options.target_files.is_empty() {
        return Ok(options.target_files.clone());
    }
    if let Some(selector) = options.file_selector.as_ref() {
        return selector(discovered_files);
    }
    Ok(Vec::new())
}

fn match_selected_file_indices(
    discovered_files: &[TorrentFileEntry],
    target_files: &[String],
) -> Result<Option<Vec<usize>>> {
    if target_files.is_empty() {
        return Ok(None);
    }
    let mut selected = Vec::new();
    for want in target_files {
        let want_norm = normalize_torrent_path(want);
        let matched = discovered_files
            .iter()
            .position(|entry| entry.path == want_norm)
            .or_else(|| {
                discovered_files
                    .iter()
                    .position(|entry| entry.path.eq_ignore_ascii_case(&want_norm))
            })
            .or_else(|| unique_basename_index(discovered_files, &want_norm));
        let Some(idx) = matched else {
            bail!("requested file '{want_norm}' is not present in torrent metainfo");
        };
        if !selected.contains(&idx) {
            selected.push(idx);
        }
    }
    Ok(Some(selected))
}

fn unique_basename_index(files: &[TorrentFileEntry], needle: &str) -> Option<usize> {
    let needle_name = Path::new(needle).file_name().and_then(|n| n.to_str())?;
    let mut matches = files.iter().enumerate().filter(|(_, entry)| {
        Path::new(&entry.path)
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|name| name.eq_ignore_ascii_case(needle_name))
    });
    let (idx, _) = matches.next()?;
    matches.next().is_none().then_some(idx)
}

async fn wait_with_progress_and_stall_check(
    handle: &Arc<ManagedTorrent>,
    options: &TorrentDownloadOptions,
) -> Result<()> {
    let mut completion = Box::pin(handle.wait_until_completed());
    let mut ticker = tokio::time::interval(Duration::from_millis(250));
    let mut entered_live = false;
    let mut last_bytes = 0u64;
    let mut last_progress = Instant::now();

    loop {
        tokio::select! {
            done = &mut completion => {
                done.context("torrent download failed")?;
                emit_progress(handle, options);
                return Ok(());
            }
            _ = ticker.tick() => {
                let stats = handle.stats();
                if let Some(error) = stats.error.as_deref() {
                    bail!("torrent error: {error}");
                }
                emit_progress(handle, options);
                if matches!(stats.state, TorrentStatsState::Live) {
                    let current = live_progress_bytes(&stats);
                    if !entered_live {
                        // Reset baseline on first Live tick so Initializing's
                        // whole-torrent count cannot poison Live progress tracking.
                        entered_live = true;
                        last_bytes = current;
                        last_progress = Instant::now();
                    } else if current > last_bytes {
                        last_bytes = current;
                        last_progress = Instant::now();
                    }
                }
                if !options.stall_timeout.is_zero()
                    && last_progress.elapsed() >= options.stall_timeout
                {
                    let peers = stats
                        .live
                        .as_ref()
                        .map(|live| live.snapshot.peer_stats.live)
                        .unwrap_or(0);
                    bail!(
                        "BitTorrent download stalled after {}s ({} / {} bytes, {} live peers)",
                        options.stall_timeout.as_secs(),
                        stats.progress_bytes,
                        stats.total_bytes,
                        peers
                    );
                }
            }
        }
    }
}

fn live_progress_bytes(stats: &librqbit::TorrentStats) -> u64 {
    let fetched = stats
        .live
        .as_ref()
        .map(|live| live.snapshot.fetched_bytes)
        .unwrap_or(0);
    stats.progress_bytes.max(fetched)
}

fn emit_progress(handle: &Arc<ManagedTorrent>, options: &TorrentDownloadOptions) {
    let Some(callback) = options.on_progress.as_ref() else {
        return;
    };
    let stats = handle.stats();
    let (download_bytes_per_sec, live_peers) = stats
        .live
        .as_ref()
        .map(|live| {
            // librqbit's Speed.mbps is megabytes/sec (1_000_000 bytes/sec).
            (
                live.download_speed.mbps * 1_000_000.0,
                live.snapshot.peer_stats.live,
            )
        })
        .unwrap_or((0.0, 0));
    callback(&TorrentDownloadProgress {
        bytes_completed: stats.progress_bytes,
        total_bytes: stats.total_bytes,
        download_bytes_per_sec,
        live_peers: live_peers as usize,
    });
}

fn collect_downloaded_files(
    handle: &Arc<ManagedTorrent>,
    candidate: &TorrentCandidate,
    selected_indices: Option<&[usize]>,
    staging_dir: &Path,
    elapsed: Duration,
) -> Result<TorrentDownloadResult> {
    let infohash_v1 = hex::encode(handle.info_hash().0);
    if let Some(expected_v1) = candidate.infohash_v1.as_deref() {
        anyhow::ensure!(
            infohash_v1.eq_ignore_ascii_case(expected_v1),
            "downloaded torrent infohash {infohash_v1} does not match expected {expected_v1}"
        );
    }

    let files = handle
        .with_metadata(|meta| {
            let mut collected = Vec::new();
            for (idx, info) in meta.file_infos.iter().enumerate() {
                if info.attrs.padding {
                    continue;
                }
                if let Some(indices) = selected_indices
                    && !indices.contains(&idx)
                {
                    continue;
                }
                let raw = info.relative_filename.to_string_lossy();
                let safe_rel = safe_relative_path(&raw)?;
                let norm = normalize_torrent_path(&safe_rel.to_string_lossy());
                let staged_path = staging_dir.join(&safe_rel);
                anyhow::ensure!(
                    staged_path.is_file(),
                    "expected downloaded torrent file missing at {}",
                    staged_path.display()
                );
                let expected_sha256 = candidate
                    .find_file(&norm)
                    .and_then(|entry| entry.sha256.clone());
                collected.push(DownloadedTorrentFile {
                    relative_path: safe_rel,
                    staged_path,
                    size_bytes: info.len,
                    expected_sha256,
                });
            }
            Ok::<_, anyhow::Error>(collected)
        })
        .context("read downloaded torrent metadata")??;

    anyhow::ensure!(
        !files.is_empty(),
        "BitTorrent download completed without any matching files"
    );
    let total_bytes = files.iter().map(|f| f.size_bytes).sum();
    Ok(TorrentDownloadResult {
        infohash_v1,
        infohash_v2: candidate.infohash_v2.clone(),
        staging_dir: staging_dir.to_path_buf(),
        files,
        total_bytes,
        elapsed,
    })
}

fn prepare_staging_dir(staging_root: &Path, candidate: &TorrentCandidate) -> Result<PathBuf> {
    let prefix = candidate
        .canonical_infohash()
        .map(|h| &h[..h.len().min(16)])
        .unwrap_or("torrent");
    let unique = format!(
        "{prefix}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let dir = staging_root.join(unique);
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("create torrent staging dir {}", dir.display()))?;
    Ok(dir)
}
