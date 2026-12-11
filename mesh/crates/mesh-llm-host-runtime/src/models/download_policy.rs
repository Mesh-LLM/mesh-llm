//! Process-local model download source policy, CLI overrides, and BitTorrent opt-in gating.

use std::path::Path;
use std::sync::{LazyLock, RwLock};

use anyhow::Result;
use mesh_llm_config::{DownloadSourceKind, DownloadsConfig};

/// One-shot override for model download source selection (e.g. CLI `--download-source`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum DownloadSourceOverride {
    #[default]
    Auto,
    Huggingface,
    Bittorrent,
}

static ACTIVE_DOWNLOADS_CONFIG: LazyLock<RwLock<DownloadsConfig>> =
    LazyLock::new(|| RwLock::new(DownloadsConfig::default()));

static ACTIVE_DOWNLOAD_SOURCE_OVERRIDE: LazyLock<RwLock<DownloadSourceOverride>> =
    LazyLock::new(|| RwLock::new(DownloadSourceOverride::Auto));

/// Publish the loaded `[downloads]` configuration for process-local model acquisition.
pub fn set_active_downloads_config(config: DownloadsConfig) {
    let mut guard = ACTIVE_DOWNLOADS_CONFIG
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = config;
}

/// Read the active `[downloads]` configuration.
pub fn active_downloads_config() -> DownloadsConfig {
    ACTIVE_DOWNLOADS_CONFIG
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Publish a process-level CLI `--download-source` override (e.g. from `mesh-llm serve`).
pub fn set_active_download_source_override(override_source: DownloadSourceOverride) {
    let mut guard = ACTIVE_DOWNLOAD_SOURCE_OVERRIDE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = override_source;
}

/// Read the active CLI `--download-source` override.
pub fn active_download_source_override() -> DownloadSourceOverride {
    *ACTIVE_DOWNLOAD_SOURCE_OVERRIDE
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Resolve the ordered download sources to attempt given `config` and an explicit override.
pub fn effective_sources_with_override(
    config: &DownloadsConfig,
    source_override: DownloadSourceOverride,
) -> Vec<DownloadSourceKind> {
    let effective_override = match source_override {
        DownloadSourceOverride::Auto => active_download_source_override(),
        explicit => explicit,
    };
    match effective_override {
        DownloadSourceOverride::Auto => config.effective_sources(),
        DownloadSourceOverride::Huggingface => vec![DownloadSourceKind::Huggingface],
        DownloadSourceOverride::Bittorrent => vec![DownloadSourceKind::Bittorrent],
    }
}

/// Enforce that BitTorrent is explicitly opted into via config, per-call override,
/// or process-level `serve --download-source bittorrent` override.
pub fn ensure_bittorrent_opted_in(
    config: &DownloadsConfig,
    source_override: DownloadSourceOverride,
) -> Result<()> {
    let effective_override = match source_override {
        DownloadSourceOverride::Auto => active_download_source_override(),
        explicit => explicit,
    };
    anyhow::ensure!(
        config.bittorrent_enabled() || effective_override == DownloadSourceOverride::Bittorrent,
        "BitTorrent downloads are disabled; enable [downloads.bittorrent].enabled = true or pass --download-source bittorrent"
    );
    Ok(())
}

/// Returns true if `input` is a direct BitTorrent reference (`bt://...`, `magnet:?...`,
/// or an existing local `.torrent` file path).
pub fn is_direct_torrent_input(input: &str) -> bool {
    let trimmed = input.trim();
    trimmed.starts_with("bt://")
        || trimmed.starts_with("magnet:?")
        || (trimmed.ends_with(".torrent") && Path::new(trimmed).is_file())
}
