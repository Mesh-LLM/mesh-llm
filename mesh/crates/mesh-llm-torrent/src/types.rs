//! Transfer metadata, options, progress, and result types for BitTorrent model downloads.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::reference::normalize_torrent_path;

/// Maximum `.torrent` metainfo payload accepted from HTTP or disk (32 MiB).
pub const MAX_TORRENT_METAINFO_BYTES: usize = 32 * 1024 * 1024;

/// Maximum JSON index payload accepted from an HTTP torrent index (4 MiB).
pub const MAX_INDEX_JSON_BYTES: usize = 4 * 1024 * 1024;

/// Maximum number of file entries permitted inside a single torrent.
pub const MAX_TORRENT_FILES: usize = 10_000;

/// Default stall timeout when a torrent makes zero progress (seconds).
pub const DEFAULT_STALL_TIMEOUT_SECS: u64 = 30;

/// Metadata for a single file declared inside a torrent.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TorrentFileEntry {
    /// Safe relative path inside the torrent (POSIX-style forward slashes).
    pub path: String,
    /// File length in bytes, when advertised by the index.
    pub size_bytes: Option<u64>,
    /// Expected lowercase 64-character hex SHA-256 digest, when known.
    pub sha256: Option<String>,
    /// Optional BEP-52 per-file SHA-256 Merkle root (64-char hex), when known.
    pub merkle_root: Option<String>,
}

/// A candidate torrent returned by a [`crate::index::TorrentIndex`] or direct ref.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct TorrentCandidate {
    /// Identifier of the index that produced this candidate (e.g. `"pirateface"`, `"gossip"`, `"direct"`).
    pub source_index: String,
    /// BitTorrent v1 infohash (40 lowercase hex characters), verified by `librqbit`.
    pub infohash_v1: Option<String>,
    /// Advisory BitTorrent v2 infohash (64 lowercase hex characters); not verified by `librqbit` v1 engine.
    pub infohash_v2: Option<String>,
    /// Optional magnet URI.
    pub magnet: Option<String>,
    /// Optional direct HTTP/HTTPS URL to a `.torrent` metainfo file (same-origin validated by index).
    pub torrent_url: Option<String>,
    /// Optional raw `.torrent` bytes already loaded and size-validated in memory.
    #[serde(skip)]
    pub torrent_bytes: Option<Vec<u8>>,
    /// Repository commit SHA pinned by this torrent, when mapped from a repo.
    pub revision: Option<String>,
    /// Files known to exist inside the torrent.
    pub files: Vec<TorrentFileEntry>,
    /// Additional tracker URLs.
    pub trackers: Vec<String>,
    /// Direct peer socket addresses (e.g. LAN/mesh peers from gossip).
    pub direct_peers: Vec<SocketAddr>,
    /// Reported seeder count, when known.
    pub seeders: Option<u32>,
    /// Whether every file in `files` carries a valid SHA-256 digest attested by the index.
    pub trusted_manifest: bool,
}

impl TorrentCandidate {
    /// Verified canonical infohash string (BitTorrent v1, which `librqbit` verifies).
    pub fn canonical_infohash(&self) -> Option<&str> {
        self.infohash_v1.as_deref()
    }

    /// Find a file entry matching `relative_path` (exact match, case-insensitive match,
    /// then unique basename fallback).
    pub fn find_file(&self, relative_path: &str) -> Option<&TorrentFileEntry> {
        let needle = normalize_torrent_path(relative_path);
        if let Some(found) = self
            .files
            .iter()
            .find(|entry| normalize_torrent_path(&entry.path) == needle)
        {
            return Some(found);
        }
        if let Some(found) = self
            .files
            .iter()
            .find(|entry| normalize_torrent_path(&entry.path).eq_ignore_ascii_case(&needle))
        {
            return Some(found);
        }
        let needle_name = Path::new(&needle).file_name().and_then(|n| n.to_str())?;
        let mut matches = self.files.iter().filter(|entry| {
            Path::new(&entry.path)
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| name.eq_ignore_ascii_case(needle_name))
        });
        let first = matches.next()?;
        if matches.next().is_none() {
            Some(first)
        } else {
            None
        }
    }
}

/// Progress snapshot emitted while downloading a torrent.
#[derive(Clone, Debug, Default)]
pub struct TorrentDownloadProgress {
    pub bytes_completed: u64,
    pub total_bytes: u64,
    pub download_bytes_per_sec: f64,
    pub live_peers: usize,
}

pub type ProgressCallback = Arc<dyn Fn(&TorrentDownloadProgress) + Send + Sync>;

/// Callback invoked after magnet/torrent metadata is resolved so callers can
/// pick exact relative file paths from the discovered file list (supporting
/// quant selectors and avoiding accidental whole-repo downloads on bare magnets).
pub type FileSelectionCallback =
    Arc<dyn Fn(&[TorrentFileEntry]) -> Result<Vec<String>> + Send + Sync>;

/// Runtime knobs for executing a BitTorrent download.
#[derive(Clone)]
pub struct TorrentDownloadOptions {
    /// Directory used for temporary staging while downloading.
    pub staging_root: PathBuf,
    /// Specific relative file paths to download. If empty and `file_selector` is set,
    /// `file_selector` chooses the files once torrent metadata is loaded.
    pub target_files: Vec<String>,
    /// Optional selector run against discovered torrent files when `target_files` is empty
    /// (e.g. quant matching or primary GGUF selection on a magnet URI).
    pub file_selector: Option<FileSelectionCallback>,
    /// Enable Mainline DHT peer discovery.
    pub enable_dht: bool,
    /// Disable HTTP/UDP tracker announces (useful in offline/LAN-only tests).
    pub disable_trackers: bool,
    /// Enable Local Service Discovery (LSD) LAN multicast (defaults to `false`).
    pub enable_lsd: bool,
    /// Maximum upload rate in bytes/sec during active download (`0` = unlimited).
    pub max_upload_bytes_per_sec: u64,
    /// Timeout for resolving magnet metadata (`add_torrent`) and for zero-progress stalls.
    pub stall_timeout: Duration,
    /// Additional direct peer addresses to connect to immediately.
    pub initial_peers: Vec<SocketAddr>,
    /// Optional progress callback invoked periodically during transfer.
    pub on_progress: Option<ProgressCallback>,
}

impl std::fmt::Debug for TorrentDownloadOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TorrentDownloadOptions")
            .field("staging_root", &self.staging_root)
            .field("target_files", &self.target_files)
            .field("has_file_selector", &self.file_selector.is_some())
            .field("enable_dht", &self.enable_dht)
            .field("disable_trackers", &self.disable_trackers)
            .field("enable_lsd", &self.enable_lsd)
            .field("max_upload_bytes_per_sec", &self.max_upload_bytes_per_sec)
            .field("stall_timeout", &self.stall_timeout)
            .field("initial_peers", &self.initial_peers)
            .finish()
    }
}

impl TorrentDownloadOptions {
    pub fn new(staging_root: PathBuf) -> Self {
        Self {
            staging_root,
            target_files: Vec::new(),
            file_selector: None,
            enable_dht: true,
            disable_trackers: false,
            enable_lsd: false,
            max_upload_bytes_per_sec: 0,
            stall_timeout: Duration::from_secs(DEFAULT_STALL_TIMEOUT_SECS),
            initial_peers: Vec::new(),
            on_progress: None,
        }
    }
}

/// A single downloaded file sitting in the staging directory prior to cache commit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DownloadedTorrentFile {
    /// Normalized relative path inside the torrent.
    pub relative_path: PathBuf,
    /// Absolute path to the downloaded file on disk.
    pub staged_path: PathBuf,
    /// File length in bytes.
    pub size_bytes: u64,
    /// Expected SHA-256 from the index manifest, when known.
    pub expected_sha256: Option<String>,
}

/// Output of a completed BitTorrent transfer before or after cache commit.
///
/// Removing `staging_dir` is the caller's responsibility once cache commit finishes.
#[derive(Clone, Debug)]
pub struct TorrentDownloadResult {
    /// Verified BitTorrent v1 infohash (40 lowercase hex chars).
    pub infohash_v1: String,
    /// Advisory BitTorrent v2 infohash, when advertised.
    pub infohash_v2: Option<String>,
    pub staging_dir: PathBuf,
    pub files: Vec<DownloadedTorrentFile>,
    pub total_bytes: u64,
    pub elapsed: Duration,
}
