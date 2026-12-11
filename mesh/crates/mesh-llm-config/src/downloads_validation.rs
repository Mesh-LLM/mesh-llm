use std::collections::HashSet;

use crate::diagnostic::ConfigDiagnostic;
use crate::validation_support::{validate_optional_http_url, validation_diagnostic};
use crate::{DownloadSourceKind, DownloadsConfig, TorrentIndexKind};

/// `[downloads]`: validate source uniqueness, explicit BitTorrent opt-in,
/// stall timeout bounds, and per-index names and URLs.
pub(crate) fn validate_downloads_config(downloads: &DownloadsConfig) -> Vec<ConfigDiagnostic> {
    let mut diagnostics = Vec::new();
    let mut seen_sources = HashSet::new();
    for source in &downloads.sources {
        if !seen_sources.insert(*source) {
            diagnostics.push(validation_diagnostic(
                "downloads.sources",
                format!(
                    "downloads.sources lists '{}' more than once",
                    source.as_str()
                ),
            ));
        }
    }
    if downloads.sources.contains(&DownloadSourceKind::Bittorrent) && !downloads.bittorrent.enabled
    {
        diagnostics.push(validation_diagnostic(
            "downloads.bittorrent.enabled",
            "downloads.sources includes 'bittorrent', which requires downloads.bittorrent.enabled = true",
        ));
    }
    if downloads.bittorrent.stall_timeout_secs == Some(0) {
        diagnostics.push(validation_diagnostic(
            "downloads.bittorrent.stall_timeout_secs",
            "downloads.bittorrent.stall_timeout_secs must be at least 1",
        ));
    }
    validate_torrent_indexes(downloads, &mut diagnostics);
    diagnostics
}

fn validate_torrent_indexes(downloads: &DownloadsConfig, diagnostics: &mut Vec<ConfigDiagnostic>) {
    let mut seen_names = HashSet::new();
    for (idx, index) in downloads.bittorrent.indexes.iter().enumerate() {
        if let Some(raw_name) = index.name.as_deref() {
            let trimmed = raw_name.trim();
            if trimmed.is_empty() {
                diagnostics.push(validation_diagnostic(
                    &format!("downloads.bittorrent.indexes[{idx}].name"),
                    "torrent index name must not be empty",
                ));
            } else if !seen_names.insert(trimmed.to_ascii_lowercase()) {
                diagnostics.push(validation_diagnostic(
                    &format!("downloads.bittorrent.indexes[{idx}].name"),
                    format!("duplicate torrent index name '{trimmed}'"),
                ));
            }
        }
        validate_torrent_index_url(idx, index, diagnostics);
    }
}

fn validate_torrent_index_url(
    idx: usize,
    index: &crate::TorrentIndexConfig,
    diagnostics: &mut Vec<ConfigDiagnostic>,
) {
    let field = format!("downloads.bittorrent.indexes[{idx}].url");
    match index.kind {
        TorrentIndexKind::JsonIndex => {
            let Some(url) = index
                .url
                .as_deref()
                .map(str::trim)
                .filter(|u| !u.is_empty())
            else {
                diagnostics.push(validation_diagnostic(
                    &field,
                    "json_index torrent index requires a non-empty http:// or https:// url",
                ));
                return;
            };
            if let Err(diag) = validate_optional_http_url(Some(url), &field) {
                diagnostics.push(diag);
            }
        }
        TorrentIndexKind::Pirateface => {
            if let Some(url) = index.url.as_deref()
                && let Err(diag) = validate_optional_http_url(Some(url), &field)
            {
                diagnostics.push(diag);
            }
        }
        TorrentIndexKind::Gossip => {
            if index.url.as_deref().is_some_and(|u| !u.trim().is_empty()) {
                diagnostics.push(validation_diagnostic(
                    &field,
                    "gossip torrent index does not accept a url",
                ));
            }
        }
    }
}
