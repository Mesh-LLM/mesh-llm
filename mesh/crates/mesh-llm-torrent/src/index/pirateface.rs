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

pub const DEFAULT_PIRATEFACE_URL: &str = "https://pirateface.co";
const MAX_PIRATEFACE_QUANT_FETCHES: usize = 32;
const MAX_CONCURRENT_QUANT_FETCHES: usize = 4;

/// Optional [`TorrentIndex`] adapter for `pirateface.co` (and compatible mirrors).
#[derive(Clone, Debug)]
pub struct PirateFaceIndex {
    name: String,
    base_url: String,
    client: reqwest::Client,
}

impl PirateFaceIndex {
    pub fn new(name: impl Into<String>, base_url: impl Into<String>) -> Result<Self> {
        let client = build_index_http_client(15)?;
        Ok(Self {
            name: name.into(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            client,
        })
    }

    async fn fetch_torrent_entry(
        &self,
        repo: &str,
        quant: Option<&str>,
    ) -> Result<Option<PirateFaceTorrentResponse>> {
        let mut url = format!(
            "{}/api/torrents?repo={}",
            self.base_url,
            urlencoding::encode(repo)
        );
        if let Some(quant) = quant {
            url.push_str("&quant=");
            url.push_str(&urlencoding::encode(quant));
        }
        let response = self
            .client
            .get(&url)
            .send()
            .await
            .with_context(|| format!("request Pirate Face index '{}'", self.name))?;
        if matches!(
            response.status(),
            reqwest::StatusCode::NOT_FOUND | reqwest::StatusCode::UNAUTHORIZED
        ) {
            return Ok(None);
        }
        let response = response
            .error_for_status()
            .with_context(|| format!("Pirate Face index '{}' returned error", self.name))?;
        let bytes = read_bounded_response(response, MAX_INDEX_JSON_BYTES, &self.name).await?;
        let parsed: PirateFaceTorrentResponse = serde_json::from_slice(&bytes)
            .with_context(|| format!("parse Pirate Face response from '{}'", self.name))?;
        Ok(Some(parsed))
    }

    fn resolve_same_origin_url(&self, raw: &str) -> Option<String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let resolved = if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            trimmed.to_string()
        } else {
            format!("{}/{}", self.base_url, trimmed.trim_start_matches('/'))
        };
        match ensure_same_origin(&self.base_url, &resolved) {
            Ok(url) => Some(url.to_string()),
            Err(error) => {
                tracing::warn!(
                    index = %self.name,
                    "ignoring cross-origin or invalid torrent URL from Pirate Face: {error:#}"
                );
                None
            }
        }
    }

    fn to_candidate(&self, entry: &PirateFaceTorrentResponse) -> Option<TorrentCandidate> {
        if entry.status.as_deref() != Some("approved") {
            return None;
        }
        let mut infohash_v1 = entry
            .infohash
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
        let (validated_magnet, trackers) =
            validate_index_magnet(entry.magnet.as_deref(), &mut infohash_v1, &mut infohash_v2);
        let torrent_url = entry
            .torrent
            .as_deref()
            .and_then(|path| self.resolve_same_origin_url(path));
        if infohash_v1.is_none() && validated_magnet.is_none() && torrent_url.is_none() {
            return None;
        }
        let files = convert_pf_files(&entry.files);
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
            trackers,
            direct_peers: Vec::new(),
            seeders: entry.seeders,
            trusted_manifest,
        })
    }
}

fn convert_pf_files(raw_files: &[PirateFaceFile]) -> Vec<TorrentFileEntry> {
    raw_files
        .iter()
        .filter_map(|file| {
            let safe = safe_relative_path(&file.path).ok()?;
            let sha256 = file
                .sha256
                .as_deref()
                .and_then(|value| validate_sha256(value).ok());
            Some(TorrentFileEntry {
                path: normalize_torrent_path(&safe.to_string_lossy()),
                size_bytes: file.size,
                sha256,
                merkle_root: None,
            })
        })
        .collect()
}

#[derive(Debug, Deserialize)]
struct PirateFaceTorrentResponse {
    #[serde(default)]
    revision: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    seeders: Option<u32>,
    #[serde(default)]
    infohash: Option<String>,
    #[serde(rename = "infohashV2", default)]
    infohash_v2: Option<String>,
    #[serde(default)]
    magnet: Option<String>,
    #[serde(default)]
    torrent: Option<String>,
    #[serde(default)]
    quant: Option<String>,
    #[serde(default)]
    files: Vec<PirateFaceFile>,
    #[serde(default)]
    quants: Vec<PirateFaceQuantSummary>,
}

#[derive(Debug, Deserialize)]
struct PirateFaceQuantSummary {
    quant: String,
    #[serde(default)]
    revision: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PirateFaceFile {
    path: String,
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    size: Option<u64>,
}

#[async_trait]
impl TorrentIndex for PirateFaceIndex {
    fn name(&self) -> &str {
        &self.name
    }

    async fn resolve_repo(
        &self,
        repo: &str,
        revision: Option<&str>,
    ) -> Result<Vec<TorrentCandidate>> {
        let Some(primary) = self.fetch_torrent_entry(repo, None).await? else {
            return Ok(Vec::new());
        };
        let pinned_revision = revision.filter(|rev| !rev.eq_ignore_ascii_case("main"));
        let mut out = Vec::new();
        let primary_quant = primary.quant.clone();

        let primary_matches = pinned_revision.is_none_or(|wanted| {
            primary
                .revision
                .as_deref()
                .is_some_and(|rev| rev.eq_ignore_ascii_case(wanted))
        });
        if primary_matches && let Some(candidate) = self.to_candidate(&primary) {
            out.push(candidate);
        }

        // Pirate Face may list multiple approved revisions/file-sets under `quants[]`.
        // Filter out the primary quant and non-matching pinned revisions BEFORE capping
        // follow-up fetches, then fetch in bounded concurrent batches.
        let followup_quants: Vec<String> = primary
            .quants
            .iter()
            .filter(|summary| primary_quant.as_deref() != Some(summary.quant.as_str()))
            .filter(|summary| {
                pinned_revision.is_none_or(|wanted| {
                    summary
                        .revision
                        .as_deref()
                        .is_some_and(|rev| rev.eq_ignore_ascii_case(wanted))
                })
            })
            .take(MAX_PIRATEFACE_QUANT_FETCHES)
            .map(|summary| summary.quant.clone())
            .collect();

        let mut in_flight = tokio::task::JoinSet::new();
        let mut iter = followup_quants.into_iter();
        loop {
            while in_flight.len() < MAX_CONCURRENT_QUANT_FETCHES {
                let Some(quant) = iter.next() else {
                    break;
                };
                let index = self.clone();
                let repo_owned = repo.to_string();
                in_flight.spawn(async move {
                    let result = index.fetch_torrent_entry(&repo_owned, Some(&quant)).await;
                    (quant, result)
                });
            }
            let Some(joined) = in_flight.join_next().await else {
                break;
            };
            match joined {
                Ok((_, Ok(Some(extra)))) => {
                    if let Some(candidate) = self.to_candidate(&extra) {
                        out.push(candidate);
                    }
                }
                Ok((_, Ok(None))) => {}
                Ok((quant, Err(error))) => {
                    tracing::warn!(
                        index = %self.name,
                        repo,
                        quant = %quant,
                        "failed to fetch additional Pirate Face quant swarm: {error:#}"
                    );
                }
                Err(join_err) => {
                    tracing::warn!(
                        index = %self.name,
                        repo,
                        "Pirate Face quant fetch task failed: {join_err}"
                    );
                }
            }
        }

        // Prefer candidates with more reported seeders first.
        out.sort_by_key(|candidate| std::cmp::Reverse(candidate.seeders.unwrap_or(0)));
        Ok(out)
    }
}
