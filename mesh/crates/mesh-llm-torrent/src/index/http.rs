use std::time::Duration;

use anyhow::{Context, Result, bail};
use url::Url;

use crate::reference::parse_magnet_uri;

/// Validate an index-supplied `magnet` string, backfilling missing v1/v2 infohashes
/// from the parsed magnet URI and returning `(validated_magnet, parsed_trackers)`.
/// Non-magnet URLs (such as `http(s)://...`) are dropped to prevent SSRF via librqbit.
pub(crate) fn validate_index_magnet(
    raw: Option<&str>,
    infohash_v1: &mut Option<String>,
    infohash_v2: &mut Option<String>,
) -> (Option<String>, Vec<String>) {
    let Some(raw) = raw else {
        return (None, Vec::new());
    };
    let Ok(parsed) = parse_magnet_uri(raw) else {
        return (None, Vec::new());
    };
    if infohash_v1.is_none() {
        *infohash_v1 = Some(parsed.infohash_v1);
    }
    if infohash_v2.is_none() {
        *infohash_v2 = parsed.infohash_v2;
    }
    (Some(raw.trim().to_string()), parsed.trackers)
}

/// Build an HTTP client with redirects disabled to prevent cross-origin SSRF.
pub(crate) fn build_index_http_client(timeout_secs: u64) -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .user_agent("mesh-llm-torrent")
        .timeout(Duration::from_secs(timeout_secs))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .context("build HTTP client for torrent index")
}

/// Ensure `target_url` is HTTP(S) and shares the exact same scheme, host, and
/// effective port as `base_url` (preventing blind SSRF from untrusted index responses).
pub(crate) fn ensure_same_origin(base_url: &str, target_url: &str) -> Result<Url> {
    let base = Url::parse(base_url).with_context(|| format!("invalid base URL '{base_url}'"))?;
    let target =
        Url::parse(target_url).with_context(|| format!("invalid target URL '{target_url}'"))?;
    anyhow::ensure!(
        matches!(target.scheme(), "http" | "https"),
        "unsupported torrent URL scheme '{}'",
        target.scheme()
    );
    anyhow::ensure!(
        base.scheme() == target.scheme()
            && base.host_str() == target.host_str()
            && base.port_or_known_default() == target.port_or_known_default(),
        "torrent URL host/origin does not match configured index origin"
    );
    Ok(target)
}

/// Read an HTTP response body up to `max_bytes`, failing closed if the payload exceeds the cap.
pub(crate) async fn read_bounded_response(
    mut response: reqwest::Response,
    max_bytes: usize,
    label: &str,
) -> Result<Vec<u8>> {
    if let Some(len) = response.content_length()
        && len > max_bytes as u64
    {
        bail!("{label} response declares {len} bytes (max {max_bytes})");
    }
    let mut out = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .with_context(|| format!("read response chunk from {label}"))?
    {
        if out.len().saturating_add(chunk.len()) > max_bytes {
            bail!("{label} response exceeded {max_bytes} byte limit");
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}
