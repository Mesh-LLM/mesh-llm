//! BitTorrent reference parsing (`bt://`, `magnet:?`), hash validation, path safety, and redaction.

use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use url::Url;

use crate::types::{TorrentCandidate, TorrentFileEntry};

/// Parsed BitTorrent-native model reference (`bt://<v1-infohash>[/<path>]` or `magnet:?...`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TorrentRef {
    /// BitTorrent v1 infohash (40 lowercase hex chars) — required and verified on download.
    pub infohash_v1: String,
    /// Optional advisory BitTorrent v2 infohash (64 lowercase hex chars).
    pub infohash_v2: Option<String>,
    /// Optional relative file path selected inside a multi-file torrent.
    pub file_path: Option<String>,
    /// Optional original magnet URI when parsed from `magnet:?...`.
    pub magnet: Option<String>,
    /// Optional display name (`dn=`) from magnet URI.
    pub display_name: Option<String>,
    /// Tracker URLs (`tr=`) from magnet URI.
    pub trackers: Vec<String>,
}

impl TorrentRef {
    /// Parse a `bt://<v1-infohash>[/<relative/path>]` or `magnet:?...` string.
    pub fn parse(input: &str) -> Result<Self> {
        let trimmed = input.trim();
        if let Some(rest) = trimmed.strip_prefix("bt://") {
            return parse_bt_uri(rest);
        }
        if trimmed.starts_with("magnet:?") {
            return parse_magnet_uri(trimmed);
        }
        bail!("not a BitTorrent reference (expected bt://... or magnet:?...)")
    }

    /// Returns true if `input` starts with a recognized BitTorrent URI scheme.
    pub fn is_torrent_uri(input: &str) -> bool {
        let trimmed = input.trim();
        trimmed.starts_with("bt://") || trimmed.starts_with("magnet:?")
    }

    /// Verified canonical infohash (always BitTorrent v1, 40 lowercase hex chars).
    pub fn canonical_infohash(&self) -> &str {
        &self.infohash_v1
    }

    /// Format the canonical `bt://<infohash_v1>[/<path>]` identity string.
    pub fn canonical_bt_uri(&self) -> String {
        match self.file_path.as_deref() {
            Some(path) if !path.is_empty() => format!("bt://{}/{path}", self.infohash_v1),
            _ => format!("bt://{}", self.infohash_v1),
        }
    }

    /// Convert into a [`TorrentCandidate`] suitable for [`crate::engine::download_torrent_files`].
    pub fn into_candidate(self) -> TorrentCandidate {
        let magnet = self.magnet.or_else(|| {
            build_magnet_uri(
                Some(&self.infohash_v1),
                self.infohash_v2.as_deref(),
                &self.trackers,
            )
        });
        let files = self
            .file_path
            .map(|path| {
                vec![TorrentFileEntry {
                    path,
                    size_bytes: None,
                    sha256: None,
                    merkle_root: None,
                }]
            })
            .unwrap_or_default();
        TorrentCandidate {
            source_index: "direct".to_string(),
            infohash_v1: Some(self.infohash_v1),
            infohash_v2: self.infohash_v2,
            magnet,
            torrent_url: None,
            torrent_bytes: None,
            revision: None,
            files,
            trackers: self.trackers,
            direct_peers: Vec::new(),
            seeders: None,
            trusted_manifest: false,
        }
    }
}

/// Redact tracker URLs, passkeys, and query parameters from a torrent ref or URL
/// before logging or displaying in error/progress messages.
pub fn redact_torrent_label(input: &str) -> String {
    let trimmed = input.trim();
    if trimmed.starts_with("magnet:?") {
        if let Ok(parsed) = parse_magnet_uri(trimmed) {
            return format!("magnet:?xt=urn:btih:{}", parsed.infohash_v1);
        }
        return "magnet:?<redacted>".to_string();
    }
    if (trimmed.starts_with("http://") || trimmed.starts_with("https://"))
        && let Ok(mut url) = Url::parse(trimmed)
    {
        let _ = url.set_username("");
        let _ = url.set_password(None);
        url.set_query(None);
        url.set_fragment(None);
        return url.to_string();
    }
    trimmed.to_string()
}

/// Validate that `path` is a safe relative path with no root, prefix, `..`, or Windows ADS `:` components.
pub fn safe_relative_path(path: &str) -> Result<PathBuf> {
    let normalized = path.trim().replace('\\', "/");
    anyhow::ensure!(!normalized.is_empty(), "torrent file path is empty");
    let candidate = Path::new(&normalized);
    let mut components = candidate.components();
    let Some(first) = components.next() else {
        bail!("torrent file path is empty");
    };
    let check_normal = |component: Component<'_>| match component {
        Component::Normal(seg) => {
            let text = seg.to_string_lossy();
            !text.is_empty() && !text.contains(':')
        }
        _ => false,
    };
    anyhow::ensure!(
        check_normal(first) && components.all(check_normal),
        "torrent file path '{path}' must be a safe relative path"
    );
    Ok(candidate.to_path_buf())
}

/// Normalize a torrent relative path to POSIX forward slashes without leading `./`.
pub fn normalize_torrent_path(path: &str) -> String {
    let trimmed = path.trim().replace('\\', "/");
    trimmed.trim_start_matches("./").to_string()
}

/// Validate a 64-character hex SHA-256 digest and return lowercase.
pub fn validate_sha256(value: &str) -> Result<String> {
    let trimmed = value.trim();
    anyhow::ensure!(
        trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()),
        "expected 64-character hex SHA-256 digest, got '{trimmed}'"
    );
    Ok(trimmed.to_ascii_lowercase())
}

/// Validate a 40-character hex git commit SHA and return lowercase.
pub fn validate_commit_sha(value: &str) -> Result<String> {
    let trimmed = value.trim();
    anyhow::ensure!(
        is_commit_sha(trimmed),
        "expected 40-character hex git commit SHA, got '{trimmed}'"
    );
    Ok(trimmed.to_ascii_lowercase())
}

/// Returns true if `value` is a 40-character hexadecimal git commit SHA.
pub fn is_commit_sha(value: &str) -> bool {
    value.len() == 40 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Validate a 40-character hex BitTorrent v1 infohash and return lowercase.
pub fn parse_infohash_v1(value: &str) -> Result<String> {
    let trimmed = value.trim();
    anyhow::ensure!(
        trimmed.len() == 40 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()),
        "expected 40-character hex BitTorrent v1 infohash, got '{trimmed}'"
    );
    Ok(trimmed.to_ascii_lowercase())
}

/// Validate a 64-character hex BitTorrent v2 infohash and return lowercase.
pub fn parse_infohash_v2(value: &str) -> Result<String> {
    let trimmed = value.trim();
    anyhow::ensure!(
        trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()),
        "expected 64-character hex BitTorrent v2 infohash, got '{trimmed}'"
    );
    Ok(trimmed.to_ascii_lowercase())
}

/// Remove BEP-19 web-seed (`ws=`) and `as=` query parameters from a magnet URI.
pub fn strip_web_seeds_from_magnet(magnet: &str) -> String {
    let Some(query) = magnet.strip_prefix("magnet:?") else {
        return magnet.to_string();
    };
    let kept: Vec<&str> = query
        .split('&')
        .filter(|part| {
            let key = part.split_once('=').map(|(k, _)| k).unwrap_or(part);
            !key.eq_ignore_ascii_case("ws") && !key.eq_ignore_ascii_case("as")
        })
        .collect();
    format!("magnet:?{}", kept.join("&"))
}

/// Construct a magnet URI from infohashes and trackers (without web-seeds).
pub fn build_magnet_uri(
    infohash_v1: Option<&str>,
    infohash_v2: Option<&str>,
    trackers: &[String],
) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(v1) = infohash_v1.filter(|s| !s.is_empty()) {
        parts.push(format!("xt=urn:btih:{}", v1.to_ascii_lowercase()));
    }
    if let Some(v2) = infohash_v2.filter(|s| !s.is_empty()) {
        parts.push(format!("xt=urn:btmh:1220{}", v2.to_ascii_lowercase()));
    }
    if parts.is_empty() {
        return None;
    }
    for tracker in trackers {
        if !tracker.trim().is_empty() {
            parts.push(format!("tr={}", urlencoding::encode(tracker.trim())));
        }
    }
    Some(format!("magnet:?{}", parts.join("&")))
}

fn parse_bt_uri(rest: &str) -> Result<TorrentRef> {
    let (raw_hash, raw_path) = match rest.split_once('/') {
        Some((hash, path)) => (hash, Some(path)),
        None => (rest, None),
    };
    let trimmed_hash = raw_hash.trim();
    if trimmed_hash.len() == 64 && trimmed_hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!(
            "BitTorrent v2-only infohashes (64-char hex) are not yet supported; use a 40-char hex v1 or hybrid v1+v2 infohash"
        );
    }
    let infohash_v1 = parse_infohash_v1(trimmed_hash)?;
    let file_path = match raw_path {
        Some(path) if !path.trim().is_empty() => {
            let safe = safe_relative_path(path)?;
            Some(normalize_torrent_path(&safe.to_string_lossy()))
        }
        _ => None,
    };
    Ok(TorrentRef {
        infohash_v1,
        infohash_v2: None,
        file_path,
        magnet: None,
        display_name: None,
        trackers: Vec::new(),
    })
}

/// Parse a `magnet:?` URI, requiring a valid v1 `xt=urn:btih:...` infohash.
pub fn parse_magnet_uri(input: &str) -> Result<TorrentRef> {
    let parsed = Url::parse(input).context("invalid magnet URI")?;
    anyhow::ensure!(parsed.scheme() == "magnet", "expected magnet: URI");

    let mut infohash_v1 = None;
    let mut infohash_v2 = None;
    let mut display_name = None;
    let mut trackers = Vec::new();

    for (key, value) in parsed.query_pairs() {
        match key.as_ref() {
            "xt" => {
                if let Some(v1) = value.strip_prefix("urn:btih:") {
                    infohash_v1 = Some(parse_infohash_v1(v1)?);
                } else if let Some(v2) = value.strip_prefix("urn:btmh:1220") {
                    infohash_v2 = Some(parse_infohash_v2(v2)?);
                }
            }
            "dn" if !value.trim().is_empty() => {
                display_name = Some(value.trim().to_string());
            }
            "tr" if !value.trim().is_empty() => {
                trackers.push(value.trim().to_string());
            }
            _ => {}
        }
    }

    let Some(infohash_v1) = infohash_v1 else {
        if infohash_v2.is_some() {
            bail!(
                "BitTorrent v2-only magnet URIs are not yet supported; provide a v1 (urn:btih) or hybrid v1+v2 magnet"
            );
        }
        bail!("magnet URI is missing an xt=urn:btih:... v1 infohash");
    };

    Ok(TorrentRef {
        infohash_v1,
        infohash_v2,
        file_path: None,
        magnet: Some(strip_web_seeds_from_magnet(input)),
        display_name,
        trackers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_bt_v1_and_rejects_v2_only_uris() {
        let v1 = "018f47fc28a3b1adec4295351b4f15415b9ebdb5";
        let parsed = TorrentRef::parse(&format!("bt://{v1}/Qwen3-8B-Q4_K_M.gguf")).unwrap();
        assert_eq!(parsed.infohash_v1, v1);
        assert_eq!(parsed.infohash_v2, None);
        assert_eq!(parsed.file_path.as_deref(), Some("Qwen3-8B-Q4_K_M.gguf"));
        assert_eq!(
            parsed.canonical_bt_uri(),
            format!("bt://{v1}/Qwen3-8B-Q4_K_M.gguf")
        );

        let v2 = "9c3e5a0d45a494472e75c5170168445a368c7089c60a52067329f4528276ec47";
        let err = TorrentRef::parse(&format!("bt://{v2}")).unwrap_err();
        assert!(format!("{err:#}").contains("v2-only"));
    }

    #[test]
    fn hybrid_magnet_uses_verified_v1_identity_and_redacts_trackers() {
        let magnet = "magnet:?xt=urn:btih:5728ef454118446fb9380c833a7adf0d4ee2c8f6\
            &xt=urn:btmh:12209c3e5a0d45a494472e75c5170168445a368c7089c60a52067329f4528276ec47\
            &tr=https%3A%2F%2Ftracker.example.com%2Fannounce%3Fpasskey%3Dsupersecret\
            &ws=https%3A%2F%2Fexample.com%2Fws%2F";
        let parsed = TorrentRef::parse(magnet).unwrap();
        assert_eq!(
            parsed.canonical_infohash(),
            "5728ef454118446fb9380c833a7adf0d4ee2c8f6"
        );
        assert!(!parsed.magnet.as_deref().unwrap().contains("ws="));

        let redacted = redact_torrent_label(magnet);
        assert_eq!(
            redacted,
            "magnet:?xt=urn:btih:5728ef454118446fb9380c833a7adf0d4ee2c8f6"
        );
        assert!(!redacted.contains("supersecret"));
    }

    #[test]
    fn rejects_unsafe_relative_paths() {
        for bad in [
            "",
            "/etc/passwd",
            "../secret.gguf",
            "dir/../model.gguf",
            "model.gguf:ads",
        ] {
            assert!(safe_relative_path(bad).is_err(), "{bad} must fail");
        }
        assert_eq!(
            safe_relative_path("sub/model.gguf").unwrap(),
            PathBuf::from("sub/model.gguf")
        );
    }
}
