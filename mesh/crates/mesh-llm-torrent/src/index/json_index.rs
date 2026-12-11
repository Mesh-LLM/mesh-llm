use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::Deserialize;

use crate::index::TorrentIndex;
use crate::index::http::{
    build_index_http_client, ensure_same_origin, read_bounded_response, validate_index_magnet,
};
use crate::reference::{
    normalize_torrent_path, parse_infohash_v1, parse_infohash_v2, safe_relative_path,
    validate_commit_sha, validate_sha256,
};
use crate::types::{MAX_INDEX_JSON_BYTES, TorrentCandidate, TorrentFileEntry};

/// Open, vendor-neutral HTTP JSON torrent index resolver.
///
/// Queries `{base_url}/v1/repos/{owner}/{repo}.json` (or `{base_url}` directly
/// when `base_url` ends with `.json` as a static catalog file).
#[derive(Clone, Debug)]
pub struct GenericJsonTorrentIndex {
    name: String,
    base_url: String,
    client: reqwest::Client,
}

impl GenericJsonTorrentIndex {
    pub fn new(name: impl Into<String>, base_url: impl Into<String>) -> Result<Self> {
        let client = build_index_http_client(15)?;
        Ok(Self {
            name: name.into(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            client,
        })
    }

    fn request_url(&self, repo: &str) -> String {
        if self.base_url.ends_with(".json") {
            return self.base_url.clone();
        }
        let encoded_repo = repo
            .split('/')
            .map(urlencoding::encode)
            .collect::<Vec<_>>()
            .join("/");
        format!("{}/v1/repos/{encoded_repo}.json", self.base_url)
    }

    fn resolve_same_origin_url(&self, raw: &str) -> Option<String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let resolved = if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            trimmed.to_string()
        } else {
            let base = if self.base_url.ends_with(".json") {
                self.base_url
                    .rsplit_once('/')
                    .map(|(prefix, _)| prefix)
                    .unwrap_or(&self.base_url)
            } else {
                &self.base_url
            };
            format!(
                "{}/{}",
                base.trim_end_matches('/'),
                trimmed.trim_start_matches('/')
            )
        };
        match ensure_same_origin(&self.base_url, &resolved) {
            Ok(url) => Some(url.to_string()),
            Err(error) => {
                tracing::warn!(
                    index = %self.name,
                    "ignoring cross-origin or invalid torrent_url from JSON index: {error:#}"
                );
                None
            }
        }
    }
}

#[derive(Debug, Deserialize)]
struct JsonIndexPayload {
    #[serde(default)]
    torrents: Vec<JsonIndexTorrent>,
}

#[derive(Debug, Deserialize)]
struct JsonIndexTorrent {
    #[serde(default)]
    repo: Option<String>,
    #[serde(default)]
    revision: Option<String>,
    #[serde(default)]
    infohash_v1: Option<String>,
    #[serde(default)]
    infohash_v2: Option<String>,
    #[serde(default)]
    magnet: Option<String>,
    #[serde(default)]
    torrent_url: Option<String>,
    #[serde(default)]
    seeders: Option<u32>,
    #[serde(default)]
    trackers: Vec<String>,
    #[serde(default)]
    files: Vec<JsonIndexFile>,
}

#[derive(Debug, Deserialize)]
struct JsonIndexFile {
    path: String,
    #[serde(default)]
    size_bytes: Option<u64>,
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    merkle_root: Option<String>,
}

#[async_trait]
impl TorrentIndex for GenericJsonTorrentIndex {
    fn name(&self) -> &str {
        &self.name
    }

    async fn resolve_repo(
        &self,
        repo: &str,
        revision: Option<&str>,
    ) -> Result<Vec<TorrentCandidate>> {
        let url = self.request_url(repo);
        let response = self
            .client
            .get(&url)
            .send()
            .await
            .with_context(|| format!("request JSON torrent index {}", self.name))?;
        if response.status() == reqwest::StatusCode::NOT_FOUND {
            return Ok(Vec::new());
        }
        let response = response
            .error_for_status()
            .with_context(|| format!("JSON torrent index '{}' returned error", self.name))?;
        let bytes = read_bounded_response(response, MAX_INDEX_JSON_BYTES, &self.name).await?;
        let payload: JsonIndexPayload = serde_json::from_slice(&bytes)
            .with_context(|| format!("parse JSON torrent index payload from '{}'", self.name))?;

        let pinned_revision = revision.filter(|rev| !rev.eq_ignore_ascii_case("main"));
        let mut candidates = Vec::new();
        for entry in payload.torrents {
            if let Some(entry_repo) = entry.repo.as_deref()
                && !entry_repo.eq_ignore_ascii_case(repo)
            {
                continue;
            }
            if let Some(wanted_rev) = pinned_revision
                && !entry
                    .revision
                    .as_deref()
                    .is_some_and(|rev| rev.eq_ignore_ascii_case(wanted_rev))
            {
                continue;
            }
            if let Some(candidate) = self.convert_entry(entry) {
                candidates.push(candidate);
            }
        }
        Ok(candidates)
    }
}

impl GenericJsonTorrentIndex {
    fn convert_entry(&self, entry: JsonIndexTorrent) -> Option<TorrentCandidate> {
        let mut infohash_v1 = entry
            .infohash_v1
            .as_deref()
            .and_then(|value| parse_infohash_v1(value).ok());
        let mut infohash_v2 = entry
            .infohash_v2
            .as_deref()
            .and_then(|value| parse_infohash_v2(value).ok());
        let revision = entry
            .revision
            .as_deref()
            .and_then(|rev| validate_commit_sha(rev).ok());
        let (validated_magnet, _magnet_trackers) =
            validate_index_magnet(entry.magnet.as_deref(), &mut infohash_v1, &mut infohash_v2);
        let torrent_url = entry
            .torrent_url
            .as_deref()
            .and_then(|url| self.resolve_same_origin_url(url));
        if infohash_v1.is_none() && validated_magnet.is_none() && torrent_url.is_none() {
            return None;
        }
        let mut files = Vec::new();
        for file in entry.files {
            let Ok(safe) = safe_relative_path(&file.path) else {
                continue;
            };
            let sha256 = file
                .sha256
                .as_deref()
                .and_then(|value| validate_sha256(value).ok());
            let merkle_root = file
                .merkle_root
                .as_deref()
                .and_then(|value| validate_sha256(value).ok());
            files.push(TorrentFileEntry {
                path: normalize_torrent_path(&safe.to_string_lossy()),
                size_bytes: file.size_bytes,
                sha256,
                merkle_root,
            });
        }
        let trusted_manifest = !files.is_empty() && files.iter().all(|f| f.sha256.is_some());
        Some(TorrentCandidate {
            source_index: self.name.clone(),
            infohash_v1,
            infohash_v2,
            magnet: validated_magnet,
            torrent_url,
            torrent_bytes: None,
            revision,
            files,
            trackers: entry.trackers,
            direct_peers: Vec::new(),
            seeders: entry.seeders,
            trusted_manifest,
        })
    }
}
