//! Model sources (`model_source.v1`): plugins that acquire model files from
//! alternate transports (private corporate registries, S3/GCS/R2, local NAS,
//! CDNs, BitTorrent/Pirate Face, IPFS, etc.) under host-owned ordering,
//! verification, and cache policy.
//!
//! A plugin declares [`MODEL_SOURCE_CAPABILITY`] (via [`model_source`]) and
//! handles calls with [`crate::SimplePlugin::with_model_source`]. The host
//! owns source ordering (`[downloads].sources` and per-model
//! `download_sources`), expected SHA-256 verification, atomic commits into the
//! canonical local cache, offline enforcement, 401/403 non-fallback, and
//! peer stage-fetch isolation.
//!
//! See `mesh/docs/plugins/model-source.md`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{ManifestEntry, proto};

/// Declared in a plugin manifest's capabilities, and listed in
/// `InitializeRequest.host_capabilities` by hosts that invoke model sources.
pub const MODEL_SOURCE_CAPABILITY: &str = "model_source.v1";

/// The handler name sent in `InvokeServiceRequest.service_name`.
pub const MODEL_SOURCE_SERVICE_NAME: &str = "model_source";

/// Builder for a plugin's [`proto::ModelSourceManifest`] declaration.
#[derive(Clone, Debug)]
pub struct ModelSourceBuilder {
    manifest: proto::ModelSourceManifest,
}

impl Default for ModelSourceBuilder {
    fn default() -> Self {
        Self {
            manifest: proto::ModelSourceManifest {
                uri_schemes: Vec::new(),
                supports_describe: false,
                supports_notify_cached: false,
                required: true,
                supports_resolve: false,
                supports_search: false,
                supports_range_read: false,
            },
        }
    }
}

/// Start a `model_source.v1` manifest declaration.
pub fn model_source() -> ModelSourceBuilder {
    ModelSourceBuilder::default()
}

impl ModelSourceBuilder {
    /// Declare a direct URI scheme this plugin can resolve on local opt-in
    /// (for example `"s3"`, `"oci"`, `"nas"`, `"bt"`, `"magnet"`, `"ipfs"`).
    pub fn uri_scheme(mut self, scheme: impl Into<String>) -> Self {
        let normalized = normalize_uri_scheme(&scheme.into());
        if !normalized.is_empty() && !self.manifest.uri_schemes.contains(&normalized) {
            self.manifest.uri_schemes.push(normalized);
        }
        self
    }

    /// Declare multiple direct URI schemes this plugin can resolve on local
    /// opt-in.
    pub fn uri_schemes<I, S>(mut self, schemes: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        for scheme in schemes {
            self = self.uri_scheme(scheme);
        }
        self
    }

    /// Advertise support for [`ModelSourceRequest::Describe`].
    pub fn supports_describe(mut self, supported: bool) -> Self {
        self.manifest.supports_describe = supported;
        self
    }

    /// Opt in to best-effort [`ModelSourceRequest::NotifyCached`] callbacks
    /// after the host verifies and commits a model into local cache.
    pub fn supports_notify_cached(mut self, supported: bool) -> Self {
        self.manifest.supports_notify_cached = supported;
        self
    }

    /// Advertise support for [`ModelSourceRequest::Resolve`] (mapping a direct
    /// URI to an immutable `content_id` / ETag / digest before fetching).
    pub fn supports_resolve(mut self, supported: bool) -> Self {
        self.manifest.supports_resolve = supported;
        self
    }

    /// Advertise support for [`ModelSourceRequest::Search`] (discovering
    /// private corporate, CDN, or local NAS models not listed on Hugging Face).
    pub fn supports_search(mut self, supported: bool) -> Self {
        self.manifest.supports_search = supported;
        self
    }

    /// Advertise support for [`ModelSourceRequest::ReadRange`] (sparse
    /// byte-range reads for CDNs, S3, NAS, or private mirrors).
    pub fn supports_range_read(mut self, supported: bool) -> Self {
        self.manifest.supports_range_read = supported;
        self
    }

    /// Whether startup fails closed on hosts that do not list
    /// [`MODEL_SOURCE_CAPABILITY`] (defaults to `true`).
    pub fn required(mut self, required: bool) -> Self {
        self.manifest.required = required;
        self
    }

    pub fn build(self) -> proto::ModelSourceManifest {
        self.manifest
    }
}

impl From<ModelSourceBuilder> for ManifestEntry {
    fn from(value: ModelSourceBuilder) -> Self {
        Self::ModelSource(value.build())
    }
}

impl From<proto::ModelSourceManifest> for ManifestEntry {
    fn from(value: proto::ModelSourceManifest) -> Self {
        Self::ModelSource(value)
    }
}

fn normalize_uri_scheme(raw: &str) -> String {
    raw.trim()
        .trim_end_matches("://")
        .trim_end_matches(':')
        .to_ascii_lowercase()
}

/// What the host sends to a `model_source.v1` plugin.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ModelSourceRequest {
    /// Lightweight availability check used to annotate search hits or inspect
    /// whether this source can serve a repository/file.
    Availability {
        repo: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        revision: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        file: Option<String>,
    },
    /// Resolve a direct URI (such as `s3://...`, `oci://...`, `nas://...`,
    /// `bt://...`, or `magnet:?...`) to a stable content identifier (ETag,
    /// OCI digest, file hash, or infohash) before fetching so the host can
    /// check its local cache without authority collisions.
    Resolve {
        uri: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        file: Option<String>,
    },
    /// Search models hosted by this source (for private corporate registries,
    /// internal mirrors, or local NAS directories not listed on Hugging Face).
    Search {
        query: String,
        #[serde(default = "default_search_limit")]
        limit: u32,
    },
    /// Resolve repository metadata: immutable 40-hex commit revision, file
    /// inventory (with optional sizes and SHA-256 digests), and optional
    /// branch-membership verification for receipt audits.
    Describe {
        repo: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        revision: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        branch: Option<String>,
    },
    /// Fetch model file(s) into the host-owned staging directory `dest_dir`.
    Fetch(ModelSourceFetchRequest),
    /// Best-effort cancellation request sent by the host if an in-flight
    /// `fetch` times out or is cancelled.
    Cancel { fetch_id: String },
    /// Sparse byte-range read for transports that support random access
    /// (CDNs, S3/GCS/R2, local NAS, private HTTP mirrors).
    ReadRange {
        repo: String,
        revision: String,
        file: String,
        offset: u64,
        length: u64,
    },
    /// Best-effort notification fired after the host verifies and commits a
    /// model into local cache (for opt-in seeding or peer gossip).
    NotifyCached {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        repo: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        revision: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        direct_uri: Option<String>,
        #[serde(default)]
        files: Vec<ModelSourceCachedFile>,
    },
}

fn default_search_limit() -> u32 {
    20
}

/// Host-supplied file expectation passed in [`ModelSourceFetchRequest`].
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ModelSourceExpectedFile {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
}

/// Parameters for [`ModelSourceRequest::Fetch`].
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ModelSourceFetchRequest {
    /// Host-assigned unique ID for this fetch attempt (referenced by
    /// [`ModelSourceRequest::Cancel`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fetch_id: Option<String>,
    /// Repository identifier (`org/repo`) for repo-addressed fetches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    /// Requested revision (branch, tag, or 40-hex commit SHA).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// Primary requested file or quant selector.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// Direct URI (e.g. `s3://...`, `oci://...`, `nas://...`, `bt://...`,
    /// `magnet:?...`) for local direct-URI fetches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direct_uri: Option<String>,
    /// Absolute path to a unique host-owned staging directory where the plugin
    /// must write every fetched file.
    pub dest_dir: String,
    /// Host-known expected SHA-256 hex digest for the primary file, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_sha256: Option<String>,
    /// Explicit set of files the host wants fetched (e.g. multi-shard GGUF or
    /// managed asset bundle).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expected_files: Vec<ModelSourceExpectedFile>,
    /// Optional wall-clock timeout duration in milliseconds for this fetch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

/// A verified cached file reported to a plugin via
/// [`ModelSourceRequest::NotifyCached`].
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ModelSourceCachedFile {
    pub relative_path: String,
    pub cached_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
}

/// What a `model_source.v1` plugin returns.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ModelSourceResponse {
    Availability(ModelSourceAvailability),
    Resolve(ModelSourceResolvedUri),
    Search(ModelSourceSearchResults),
    Describe(ModelSourceDescription),
    Fetch(ModelSourceFetchResult),
    Cancel(ModelSourceAck),
    ReadRange(ModelSourceRangeResult),
    NotifyCached(ModelSourceAck),
}

/// Transport-agnostic result of [`ModelSourceRequest::Availability`].
///
/// Transport-specific fields (for example `seeders`/`infohash` for BitTorrent,
/// `region`/`storage_class`/`etag` for S3/CDN, or `mount`/`lan_cached` for a
/// local NAS) belong in `metadata`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct ModelSourceAvailability {
    pub listed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license_gate: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

/// Result of [`ModelSourceRequest::Resolve`].
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct ModelSourceResolvedUri {
    /// Stable content identifier (for example an ETag, OCI digest, SHA-256,
    /// CID, or infohash) used to key the host's provider-scoped cache.
    pub content_id: String,
    #[serde(default)]
    pub immutable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_relative_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

/// A single model search hit returned by [`ModelSourceRequest::Search`].
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct ModelSourceSearchHit {
    /// Canonical model reference (for example `acme/internal-70b:Q4_K_M`,
    /// `s3://corp-models/internal-70b.gguf`, or `nas://models/qwen.gguf`).
    #[serde(rename = "ref")]
    pub model_ref: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

/// Result of [`ModelSourceRequest::Search`].
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct ModelSourceSearchResults {
    #[serde(default)]
    pub hits: Vec<ModelSourceSearchHit>,
}

/// Result of [`ModelSourceRequest::ReadRange`].
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct ModelSourceRangeResult {
    /// Base64-encoded bytes for `[offset .. offset + len]`.
    pub data_base64: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_size: Option<u64>,
}

/// A file entry returned by [`ModelSourceRequest::Describe`].
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ModelSourceFileInfo {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// Result of [`ModelSourceRequest::Describe`].
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct ModelSourceDescription {
    /// Immutable 40-hex commit SHA resolved by the source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// When `branch` was requested: `Some(true)` only if the source verified
    /// that `revision` is in the history of `branch`. Receipt audits fail
    /// closed on `None` or `Some(false)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_contains_commit: Option<bool>,
    #[serde(default)]
    pub files: Vec<ModelSourceFileInfo>,
}

/// A single file written into `dest_dir` by [`ModelSourceRequest::Fetch`].
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ModelSourceFetchedFile {
    /// Repository-relative (or archive-relative) path, using `/` separators.
    pub relative_path: String,
    /// Path to the fetched file inside `dest_dir` (relative to `dest_dir` or
    /// absolute path strictly contained inside `dest_dir`).
    pub staged_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// Lowercase hex SHA-256 digest asserted by the source's manifest/index.
    /// For repo-addressed fetches the host always verifies actual file bytes
    /// against an expected SHA-256 and fails closed if none is available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// Result of [`ModelSourceRequest::Fetch`].
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct ModelSourceFetchResult {
    /// Immutable 40-hex commit SHA for repo-addressed fetches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// Immutable content identifier for direct-URI fetches (for example an
    /// ETag, OCI digest, infohash, or CID).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_id: Option<String>,
    #[serde(default)]
    pub files: Vec<ModelSourceFetchedFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_relative_path: Option<String>,
    #[serde(default)]
    pub total_bytes: u64,
    #[serde(default)]
    pub elapsed_ms: u64,
}

/// Result of [`ModelSourceRequest::NotifyCached`] or
/// [`ModelSourceRequest::Cancel`].
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct ModelSourceAck {
    #[serde(default)]
    pub accepted: bool,
}

pub type ModelSourceFuture<'a> = std::pin::Pin<
    Box<dyn std::future::Future<Output = crate::PluginResult<ModelSourceResponse>> + Send + 'a>,
>;

pub type ModelSourceHandler = std::sync::Arc<
    dyn for<'a, 'ctx> Fn(
            ModelSourceRequest,
            &'a mut crate::PluginContext<'ctx>,
        ) -> ModelSourceFuture<'a>
        + Send
        + Sync,
>;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn manifest_builder_normalizes_uri_schemes_and_sets_capability() {
        let manifest = crate::plugin_manifest![
            model_source()
                .uri_schemes(["S3://", "oci:", "BT://", "s3"])
                .supports_describe(true)
                .supports_notify_cached(true)
                .supports_resolve(true)
                .supports_search(true)
                .supports_range_read(true)
        ];
        assert_eq!(manifest.capabilities, vec![MODEL_SOURCE_CAPABILITY]);
        let declaration = manifest.model_source.expect("model_source manifest");
        assert_eq!(declaration.uri_schemes, vec!["s3", "oci", "bt"]);
        assert!(declaration.supports_describe);
        assert!(declaration.supports_notify_cached);
        assert!(declaration.supports_resolve);
        assert!(declaration.supports_search);
        assert!(declaration.supports_range_read);
        assert!(declaration.required);
    }

    #[test]
    fn request_and_response_round_trip_json() {
        let request = ModelSourceRequest::Fetch(ModelSourceFetchRequest {
            fetch_id: Some("fetch-1".into()),
            repo: Some("org/model".into()),
            revision: Some("main".into()),
            file: Some("model.gguf".into()),
            direct_uri: None,
            dest_dir: "/tmp/stage".into(),
            expected_sha256: Some("a".repeat(64)),
            expected_files: vec![ModelSourceExpectedFile {
                path: "model.gguf".into(),
                expected_sha256: Some("a".repeat(64)),
                size_bytes: Some(128),
            }],
            timeout_ms: Some(30_000),
        });
        let encoded = serde_json::to_string(&request).unwrap();
        let decoded: ModelSourceRequest = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, request);

        let response = ModelSourceResponse::Availability(ModelSourceAvailability {
            listed: true,
            revision: Some("0".repeat(40)),
            content_id: Some("etag-abc".into()),
            size_bytes: Some(4096),
            license_gate: Some(false),
            summary: Some("cached on corp CDN".into()),
            metadata: BTreeMap::from([("region".into(), json!("us-east"))]),
        });
        let encoded = serde_json::to_string(&response).unwrap();
        let decoded: ModelSourceResponse = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, response);
    }

    #[test]
    fn required_model_source_refuses_host_without_capability() {
        let required = crate::plugin_manifest![model_source()];
        assert!(
            crate::host_capabilities::unsupported_requirement(Some(&required), |_| false).is_some()
        );
        assert!(
            crate::host_capabilities::unsupported_requirement(Some(&required), |cap| {
                cap == crate::host_capabilities::MODEL_SOURCE
            })
            .is_none()
        );

        let optional = crate::plugin_manifest![model_source().required(false)];
        assert!(
            crate::host_capabilities::unsupported_requirement(Some(&optional), |_| false).is_none()
        );
    }
}
