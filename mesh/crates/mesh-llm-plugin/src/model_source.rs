//! Model sources (`model_source.v1`): plugins that acquire model files from
//! alternate transports (BitTorrent/Pirate Face, local mirrors, object stores,
//! IPFS, etc.) under host-owned ordering, verification, and cache policy.
//!
//! A plugin declares [`MODEL_SOURCE_CAPABILITY`] (via [`model_source`]) and
//! handles calls with [`crate::SimplePlugin::with_model_source`]. The host
//! owns source ordering (`[downloads].sources` and per-model
//! `download_sources`), expected SHA-256 verification, atomic commits into the
//! canonical local cache, progress/cancellation, 401/403 non-fallback, and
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
    /// (for example `"bt"`, `"magnet"`, or `"ipfs"`).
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
    /// Repository identifier (`org/repo`) for repo-addressed fetches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    /// Requested revision (branch, tag, or 40-hex commit SHA).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// Primary requested file or quant selector.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// Direct URI (e.g. `bt://...`, `magnet:?...`) for local direct-URI fetches.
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
    /// Optional wall-clock deadline in milliseconds for this fetch attempt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadline_ms: Option<u64>,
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
    Describe(ModelSourceDescription),
    Fetch(ModelSourceFetchResult),
    NotifyCached(ModelSourceAck),
}

/// Result of [`ModelSourceRequest::Availability`].
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct ModelSourceAvailability {
    pub listed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seeders: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infohash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license_gate: Option<bool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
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
    /// infohash or CID).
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

/// Result of [`ModelSourceRequest::NotifyCached`].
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

    #[test]
    fn manifest_builder_normalizes_uri_schemes_and_sets_capability() {
        let manifest = crate::plugin_manifest![
            model_source()
                .uri_schemes(["BT://", "magnet:", "bt"])
                .supports_describe(true)
                .supports_notify_cached(true)
        ];
        assert_eq!(manifest.capabilities, vec![MODEL_SOURCE_CAPABILITY]);
        let declaration = manifest.model_source.expect("model_source manifest");
        assert_eq!(declaration.uri_schemes, vec!["bt", "magnet"]);
        assert!(declaration.supports_describe);
        assert!(declaration.supports_notify_cached);
        assert!(declaration.required);
    }

    #[test]
    fn request_and_response_round_trip_json() {
        let request = ModelSourceRequest::Fetch(ModelSourceFetchRequest {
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
            deadline_ms: Some(30_000),
        });
        let encoded = serde_json::to_string(&request).unwrap();
        let decoded: ModelSourceRequest = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, request);

        let response = ModelSourceResponse::Availability(ModelSourceAvailability {
            listed: true,
            revision: Some("0".repeat(40)),
            seeders: Some(12),
            infohash: Some("deadbeef".into()),
            license_gate: Some(false),
            metadata: BTreeMap::new(),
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
