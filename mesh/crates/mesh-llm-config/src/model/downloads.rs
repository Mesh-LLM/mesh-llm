use serde::{Deserialize, Serialize};

pub const DEFAULT_PIRATEFACE_INDEX_URL: &str = "https://pirateface.co";
pub const DEFAULT_BITTORRENT_STALL_TIMEOUT_SECS: u64 = 30;

/// Ordered model download transport source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadSourceKind {
    Huggingface,
    Bittorrent,
}

impl DownloadSourceKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Huggingface => "huggingface",
            Self::Bittorrent => "bittorrent",
        }
    }
}

/// Built-in pluggable torrent index provider kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TorrentIndexKind {
    Gossip,
    Pirateface,
    JsonIndex,
}

impl TorrentIndexKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gossip => "gossip",
            Self::Pirateface => "pirateface",
            Self::JsonIndex => "json_index",
        }
    }
}

fn default_true() -> bool {
    true
}

/// One configured torrent index entry under `[[downloads.bittorrent.indexes]]`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TorrentIndexConfig {
    pub kind: TorrentIndexKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

/// BitTorrent acquisition settings under `[downloads.bittorrent]`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BitTorrentDownloadsConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_dht: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_upload_bytes_per_sec: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stall_timeout_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub indexes: Vec<TorrentIndexConfig>,
}

/// Model download acquisition settings under `[downloads]`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DownloadsConfig {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<DownloadSourceKind>,
    #[serde(default)]
    pub bittorrent: BitTorrentDownloadsConfig,
}

impl DownloadsConfig {
    pub fn is_default(&self) -> bool {
        self.sources.is_empty() && self.bittorrent == BitTorrentDownloadsConfig::default()
    }

    /// Ordered download sources in effect. Defaults to `["huggingface"]` so
    /// BitTorrent remains opt-in. When `bittorrent.enabled = false`, any
    /// `"bittorrent"` entry is filtered out at runtime in addition to failing
    /// config validation.
    pub fn effective_sources(&self) -> Vec<DownloadSourceKind> {
        if !self.sources.is_empty() {
            let filtered: Vec<_> = self
                .sources
                .iter()
                .copied()
                .filter(|s| *s != DownloadSourceKind::Bittorrent || self.bittorrent.enabled)
                .collect();
            return filtered;
        }
        if self.bittorrent.enabled {
            return vec![
                DownloadSourceKind::Huggingface,
                DownloadSourceKind::Bittorrent,
            ];
        }
        vec![DownloadSourceKind::Huggingface]
    }

    /// Whether BitTorrent downloads are explicitly opted into.
    pub fn bittorrent_enabled(&self) -> bool {
        self.bittorrent.enabled
    }

    /// Configured torrent index chain. When BitTorrent is enabled and no explicit
    /// `[[downloads.bittorrent.indexes]]` entries are configured, automatically
    /// enables `gossip` and `pirateface`.
    pub fn effective_indexes(&self) -> Vec<TorrentIndexConfig> {
        if !self.bittorrent.indexes.is_empty() {
            return self.bittorrent.indexes.clone();
        }
        vec![
            TorrentIndexConfig {
                kind: TorrentIndexKind::Gossip,
                name: Some("gossip".to_string()),
                url: None,
                enabled: true,
            },
            TorrentIndexConfig {
                kind: TorrentIndexKind::Pirateface,
                name: Some("pirateface".to_string()),
                url: Some(DEFAULT_PIRATEFACE_INDEX_URL.to_string()),
                enabled: true,
            },
        ]
    }

    pub fn effective_enable_dht(&self) -> bool {
        self.bittorrent.enable_dht.unwrap_or(true)
    }

    pub fn effective_max_upload_bytes_per_sec(&self) -> u64 {
        self.bittorrent.max_upload_bytes_per_sec.unwrap_or(0)
    }

    pub fn effective_stall_timeout_secs(&self) -> u64 {
        self.bittorrent
            .stall_timeout_secs
            .unwrap_or(DEFAULT_BITTORRENT_STALL_TIMEOUT_SECS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config_to_toml, parse_config_toml};

    #[test]
    fn defaults_to_huggingface_only() {
        let cfg = parse_config_toml("").unwrap();
        assert_eq!(
            cfg.downloads.effective_sources(),
            vec![DownloadSourceKind::Huggingface]
        );
        assert!(!cfg.downloads.bittorrent_enabled());
        assert!(cfg.downloads.is_default());
    }

    #[test]
    fn enabling_bittorrent_auto_enables_gossip_and_pirateface_indexes() {
        let cfg = parse_config_toml("[downloads.bittorrent]\nenabled = true\n").unwrap();
        assert!(cfg.downloads.bittorrent_enabled());
        assert_eq!(
            cfg.downloads.effective_sources(),
            vec![
                DownloadSourceKind::Huggingface,
                DownloadSourceKind::Bittorrent
            ]
        );
        let indexes = cfg.downloads.effective_indexes();
        assert_eq!(indexes.len(), 2);
        assert_eq!(indexes[0].kind, TorrentIndexKind::Gossip);
        assert!(indexes[0].enabled);
        assert_eq!(indexes[1].kind, TorrentIndexKind::Pirateface);
        assert!(indexes[1].enabled);
    }

    #[test]
    fn unknown_fields_under_downloads_are_rejected() {
        assert!(parse_config_toml("[downloads]\nbogus = 1\n").is_err());
        assert!(parse_config_toml("[downloads.bittorrent]\nbogus = true\n").is_err());
    }

    #[test]
    fn downloads_config_survives_round_trip() {
        let raw = r#"
[downloads]
sources = ["bittorrent", "huggingface"]

[downloads.bittorrent]
enabled = true
enable_dht = false
stall_timeout_secs = 45

[[downloads.bittorrent.indexes]]
kind = "json_index"
name = "community"
url = "https://mirror.example.com/torrents"
enabled = true
"#;
        let cfg = parse_config_toml(raw).unwrap();
        let reloaded = parse_config_toml(&config_to_toml(&cfg).unwrap()).unwrap();
        assert_eq!(reloaded.downloads, cfg.downloads);
    }

    #[test]
    fn validates_downloads_config_diagnostics() {
        let valid = parse_config_toml(
            r#"
[downloads]
sources = ["huggingface", "bittorrent"]

[downloads.bittorrent]
enabled = true
stall_timeout_secs = 20

[[downloads.bittorrent.indexes]]
kind = "pirateface"
url = "https://pirateface.co"
enabled = true

[[downloads.bittorrent.indexes]]
kind = "json_index"
name = "mirror"
url = "https://mirror.example.com/torrents"
enabled = true
"#,
        )
        .unwrap();
        let errors: Vec<_> = crate::validate_config_diagnostics(&valid)
            .into_iter()
            .filter(|d| d.severity == crate::ConfigDiagnosticSeverity::Error)
            .collect();
        assert!(errors.is_empty(), "expected valid config, got {errors:?}");

        let invalid: crate::MeshConfig = toml::from_str(
            r#"
[downloads]
sources = ["bittorrent", "bittorrent"]

[downloads.bittorrent]
enabled = false
stall_timeout_secs = 0

[[downloads.bittorrent.indexes]]
kind = "json_index"
name = ""
enabled = true

[[downloads.bittorrent.indexes]]
kind = "pirateface"
name = "dup"
enabled = true

[[downloads.bittorrent.indexes]]
kind = "pirateface"
name = "dup"
enabled = true
"#,
        )
        .unwrap();
        let messages: Vec<_> = crate::validate_config_diagnostics(&invalid)
            .into_iter()
            .map(|d| d.message)
            .collect();
        assert!(messages.iter().any(|m| m.contains("more than once")));
        assert!(
            messages
                .iter()
                .any(|m| m.contains("bittorrent.enabled = true"))
        );
        assert!(messages.iter().any(|m| m.contains("at least 1")));
        assert!(messages.iter().any(|m| m.contains("requires a non-empty")));
        assert!(messages.iter().any(|m| m.contains("must not be empty")));
        assert!(
            messages
                .iter()
                .any(|m| m.contains("duplicate torrent index name"))
        );
    }
}
