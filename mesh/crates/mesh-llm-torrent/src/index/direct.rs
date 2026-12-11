use std::path::Path;

use anyhow::{Context, Result};

use crate::reference::{TorrentRef, normalize_torrent_path, safe_relative_path};
use crate::types::{
    MAX_TORRENT_FILES, MAX_TORRENT_METAINFO_BYTES, TorrentCandidate, TorrentFileEntry,
};

/// Resolve a direct BitTorrent reference (`bt://...`, `magnet:?...`, or local `.torrent` file path).
pub fn candidate_from_direct_ref(input: &str) -> Result<TorrentCandidate> {
    if TorrentRef::is_torrent_uri(input) {
        return Ok(TorrentRef::parse(input)?.into_candidate());
    }
    candidate_from_torrent_file(Path::new(input))
}

/// Load a local `.torrent` file into a [`TorrentCandidate`] with parsed infohash and file list.
pub fn candidate_from_torrent_file(path: &Path) -> Result<TorrentCandidate> {
    let metadata =
        std::fs::metadata(path).with_context(|| format!("stat torrent file {}", path.display()))?;
    anyhow::ensure!(
        metadata.is_file(),
        "torrent path {} is not a regular file",
        path.display()
    );
    anyhow::ensure!(
        metadata.len() <= MAX_TORRENT_METAINFO_BYTES as u64,
        "torrent file {} exceeds {MAX_TORRENT_METAINFO_BYTES} byte limit",
        path.display()
    );
    let bytes =
        std::fs::read(path).with_context(|| format!("read torrent file {}", path.display()))?;
    candidate_from_torrent_bytes(bytes, "direct")
}

/// Parse raw `.torrent` metainfo bytes into a [`TorrentCandidate`].
pub fn candidate_from_torrent_bytes(
    bytes: Vec<u8>,
    source_index: impl Into<String>,
) -> Result<TorrentCandidate> {
    anyhow::ensure!(
        bytes.len() <= MAX_TORRENT_METAINFO_BYTES,
        "torrent metainfo exceeds {MAX_TORRENT_METAINFO_BYTES} byte limit"
    );
    let parsed = librqbit::torrent_from_bytes(&bytes).context("parse torrent metainfo")?;
    let infohash_v1 = hex::encode(parsed.info_hash.0);
    let trackers: Vec<String> = parsed
        .iter_announce()
        .filter_map(|t| std::str::from_utf8(t.as_ref()).ok().map(str::to_string))
        .collect();
    let validated = parsed
        .info
        .data
        .validate()
        .context("validate torrent info")?;
    let mut files = Vec::new();
    for detail in validated.iter_file_details() {
        anyhow::ensure!(
            files.len() < MAX_TORRENT_FILES,
            "torrent exceeds maximum allowed file count ({MAX_TORRENT_FILES})"
        );
        let raw_path = detail.filename.to_pathbuf().to_string_lossy().into_owned();
        let safe = safe_relative_path(&raw_path)?;
        files.push(TorrentFileEntry {
            path: normalize_torrent_path(&safe.to_string_lossy()),
            size_bytes: Some(detail.len),
            sha256: None,
            merkle_root: None,
        });
    }
    Ok(TorrentCandidate {
        source_index: source_index.into(),
        infohash_v1: Some(infohash_v1),
        infohash_v2: None,
        magnet: None,
        torrent_url: None,
        torrent_bytes: Some(bytes),
        revision: None,
        files,
        trackers,
        direct_peers: Vec::new(),
        seeders: None,
        trusted_manifest: false,
    })
}
