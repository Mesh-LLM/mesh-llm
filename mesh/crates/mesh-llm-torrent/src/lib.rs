//! Vendor-neutral BitTorrent model downloader and pluggable torrent index resolvers.

pub mod cache;
pub mod engine;
pub mod index;
pub mod reference;
pub mod types;

pub use engine::download_torrent_files;
pub use index::{IndexRegistry, TorrentIndex};
pub use reference::TorrentRef;
pub use types::{
    DownloadedTorrentFile, FileSelectionCallback, ProgressCallback, TorrentCandidate,
    TorrentDownloadOptions, TorrentDownloadProgress, TorrentDownloadResult, TorrentFileEntry,
};
