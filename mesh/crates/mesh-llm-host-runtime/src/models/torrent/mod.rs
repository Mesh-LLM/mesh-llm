//! BitTorrent model acquisition subsystem for the host runtime.
//!
//! When compiled with the `bittorrent` Cargo feature (enabled by default), this module
//! delegates to [`acquire`], [`selection`], and [`progress`]. Without the feature, it
//! exposes fail-closed stubs so minimal/distribution builds compile cleanly.

#[cfg(feature = "bittorrent")]
mod acquire;
#[cfg(feature = "bittorrent")]
mod progress;
#[cfg(feature = "bittorrent")]
mod selection;
#[cfg(all(test, feature = "bittorrent"))]
mod tests;

#[cfg(feature = "bittorrent")]
pub use acquire::{
    build_index_registry, download_direct_torrent_ref, download_repo_via_bittorrent,
};

#[cfg(not(feature = "bittorrent"))]
pub async fn download_repo_via_bittorrent(
    _repo: &str,
    _revision: Option<&str>,
    _file_or_selector: &str,
    _label: &str,
    _config: &mesh_llm_config::DownloadsConfig,
    _progress: bool,
) -> anyhow::Result<super::catalog::HfDownload> {
    anyhow::bail!("BitTorrent download support is disabled in this build")
}

#[cfg(not(feature = "bittorrent"))]
pub async fn download_direct_torrent_ref(
    _input: &str,
    _explicit_file: Option<&str>,
    config: &mesh_llm_config::DownloadsConfig,
    source_override: super::download_policy::DownloadSourceOverride,
    _progress: bool,
) -> anyhow::Result<super::catalog::HfDownload> {
    super::download_policy::ensure_bittorrent_opted_in(config, source_override)?;
    anyhow::bail!("BitTorrent download support is disabled in this build")
}
