//! Host-side dispatch for `model_source.v1` plugins.
//!
//! Unlike single-provider capabilities such as `object-store.v1`, an operator
//! can install multiple `model_source.v1` plugins (for example a local NAS
//! mirror, a corporate S3/OCI registry, and a BitTorrent/Pirate Face plugin)
//! and order them in `[downloads].sources` or per-model
//! `[[models]].download_sources`.

use std::time::Duration;

use anyhow::{Context, Result, bail};
use mesh_llm_plugin::model_source::{
    MODEL_SOURCE_CAPABILITY, MODEL_SOURCE_SERVICE_NAME, ModelSourceAvailability,
    ModelSourceCachedFile, ModelSourceDescription, ModelSourceFetchRequest, ModelSourceFetchResult,
    ModelSourceRangeResult, ModelSourceRequest, ModelSourceResolvedUri, ModelSourceResponse,
    ModelSourceSearchResults,
};

use super::{PluginManager, proto};

/// Default timeout for lightweight `availability` / `describe` / `resolve` queries.
pub(crate) const MODEL_SOURCE_METADATA_TIMEOUT: Duration = Duration::from_secs(10);
/// Short timeout for best-effort search availability annotations and private search.
pub(crate) const MODEL_SOURCE_SEARCH_TIMEOUT: Duration = Duration::from_secs(2);
/// Best-effort timeout for `notify_cached` and `cancel` callbacks.
pub(crate) const MODEL_SOURCE_NOTIFY_TIMEOUT: Duration = Duration::from_secs(5);
/// Generous timeout for `fetch` transfers (model weights can be multi-gigabyte).
pub(crate) const MODEL_SOURCE_FETCH_TIMEOUT: Duration = Duration::from_secs(3600);
/// Bounded timeout for receipt audit model fetches (much tighter than full downloads).
pub(crate) const MODEL_SOURCE_AUDIT_FETCH_TIMEOUT: Duration = Duration::from_secs(300);
/// The plugin control frame limit (16 MiB), less room for the envelope.
const MAX_INPUT_BYTES: usize = 16 * 1024 * 1024 - 64 * 1024;

/// Summary of an active/registered `model_source.v1` plugin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ModelSourcePluginInfo {
    pub plugin_name: String,
    pub available: bool,
    pub uri_schemes: Vec<String>,
    pub supports_describe: bool,
    pub supports_notify_cached: bool,
    pub supports_resolve: bool,
    pub supports_search: bool,
    pub supports_range_read: bool,
}

impl ModelSourcePluginInfo {
    pub(crate) fn matches_uri_scheme(&self, scheme: &str) -> bool {
        let normalized = scheme.trim().to_ascii_lowercase();
        self.uri_schemes
            .iter()
            .any(|declared| declared.eq_ignore_ascii_case(&normalized))
    }

    fn from_manifest(
        plugin_name: String,
        available: bool,
        manifest: Option<&proto::PluginManifest>,
    ) -> Self {
        let (
            uri_schemes,
            supports_describe,
            supports_notify_cached,
            supports_resolve,
            supports_search,
            supports_range_read,
        ) = manifest
            .and_then(|m| m.model_source.as_ref())
            .map(|decl| {
                (
                    decl.uri_schemes
                        .iter()
                        .map(|s| {
                            s.trim()
                                .trim_end_matches("://")
                                .trim_end_matches(':')
                                .to_ascii_lowercase()
                        })
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>(),
                    decl.supports_describe,
                    decl.supports_notify_cached,
                    decl.supports_resolve,
                    decl.supports_search,
                    decl.supports_range_read,
                )
            })
            .unwrap_or_default();
        Self {
            plugin_name,
            available,
            uri_schemes,
            supports_describe,
            supports_notify_cached,
            supports_resolve,
            supports_search,
            supports_range_read,
        }
    }
}

/// Parameters for a sparse byte-range read on a `model_source.v1` plugin.
#[derive(Debug, Clone, Copy)]
pub struct ModelSourceRangeRead<'a> {
    pub repo: &'a str,
    pub revision: &'a str,
    pub file: &'a str,
    pub offset: u64,
    pub length: u64,
}

impl PluginManager {
    /// All plugins declaring `model_source.v1`, sorted by plugin name.
    pub(crate) async fn model_source_plugins(&self) -> Result<Vec<ModelSourcePluginInfo>> {
        let mut candidates: Vec<(String, bool)> = self
            .capability_providers()
            .await?
            .into_iter()
            .filter(|provider| provider.capability == MODEL_SOURCE_CAPABILITY)
            .map(|provider| (provider.plugin_name, provider.available))
            .collect();
        candidates.extend(
            self.inner
                .capability_registration
                .plugins_for(MODEL_SOURCE_CAPABILITY)?
                .into_iter()
                .map(|plugin_name| (plugin_name, false)),
        );
        candidates.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
        candidates.dedup_by(|a, b| a.0 == b.0);

        let mut out = Vec::with_capacity(candidates.len());
        for (plugin_name, available) in candidates {
            let manifest = self.manifest_snapshot(&plugin_name).await;
            out.push(ModelSourcePluginInfo::from_manifest(
                plugin_name,
                available,
                manifest.as_ref(),
            ));
        }
        Ok(out)
    }

    /// Look up a configured `model_source.v1` plugin by name (case-insensitive),
    /// waking a `lazy_start` plugin if it is configured on this manager.
    pub(crate) async fn ensure_model_source_plugin(
        &self,
        source_name: &str,
    ) -> Result<Option<ModelSourcePluginInfo>> {
        let normalized = source_name.trim().to_ascii_lowercase();
        if let Some(existing) = self
            .model_source_plugins()
            .await?
            .into_iter()
            .find(|plugin| plugin.plugin_name.to_ascii_lowercase() == normalized)
            && existing.available
        {
            return Ok(Some(existing));
        }

        // If the plugin is configured with `lazy_start = true`, `manifest()`
        // wakes it and populates its capabilities before we inspect them.
        let matching_key = self
            .inner
            .plugins
            .keys()
            .find(|name| name.to_ascii_lowercase() == normalized)
            .cloned();
        if let Some(plugin_key) = matching_key
            && let Ok(Some(manifest)) = self.manifest(&plugin_key).await
        {
            let declares_cap = manifest
                .capabilities
                .iter()
                .any(|cap| cap == MODEL_SOURCE_CAPABILITY);
            if declares_cap {
                return Ok(Some(ModelSourcePluginInfo::from_manifest(
                    plugin_key,
                    true,
                    Some(&manifest),
                )));
            }
        }

        Ok(self
            .model_source_plugins()
            .await?
            .into_iter()
            .find(|plugin| plugin.plugin_name.to_ascii_lowercase() == normalized))
    }

    /// Find the first available `model_source.v1` plugin that declares
    /// `uri_scheme` and appears in `allowed_sources` (honoring source order).
    pub(crate) async fn find_model_source_for_uri_scheme(
        &self,
        uri_scheme: &str,
        allowed_sources: &[String],
    ) -> Result<Option<ModelSourcePluginInfo>> {
        for source in allowed_sources {
            if let Some(plugin) = self.ensure_model_source_plugin(source).await?
                && plugin.available
                && plugin.matches_uri_scheme(uri_scheme)
            {
                return Ok(Some(plugin));
            }
        }
        Ok(None)
    }

    /// Query `availability` on a `model_source.v1` plugin.
    pub(crate) async fn model_source_availability(
        &self,
        plugin_name: &str,
        repo: &str,
        revision: Option<&str>,
        file: Option<&str>,
        timeout: Duration,
    ) -> Result<ModelSourceAvailability> {
        let request = ModelSourceRequest::Availability {
            repo: repo.to_string(),
            revision: revision.map(str::to_string),
            file: file.map(str::to_string),
        };
        match self
            .invoke_model_source(plugin_name, &request, Some(timeout), true)
            .await?
        {
            ModelSourceResponse::Availability(availability) => Ok(availability),
            other => bail!(
                "model source plugin '{plugin_name}' returned unexpected response for availability: {other:?}"
            ),
        }
    }

    /// Resolve a direct URI to a stable `content_id` on a `model_source.v1` plugin.
    pub(crate) async fn model_source_resolve(
        &self,
        plugin_name: &str,
        uri: &str,
        file: Option<&str>,
        timeout: Duration,
    ) -> Result<ModelSourceResolvedUri> {
        let request = ModelSourceRequest::Resolve {
            uri: uri.to_string(),
            file: file.map(str::to_string),
        };
        match self
            .invoke_model_source(plugin_name, &request, Some(timeout), true)
            .await?
        {
            ModelSourceResponse::Resolve(resolved) => Ok(resolved),
            other => bail!(
                "model source plugin '{plugin_name}' returned unexpected response for resolve: {other:?}"
            ),
        }
    }

    /// Search private/local models hosted by a `model_source.v1` plugin.
    pub(crate) async fn model_source_search(
        &self,
        plugin_name: &str,
        query: &str,
        limit: u32,
        timeout: Duration,
    ) -> Result<ModelSourceSearchResults> {
        let request = ModelSourceRequest::Search {
            query: query.to_string(),
            limit,
        };
        match self
            .invoke_model_source(plugin_name, &request, Some(timeout), true)
            .await?
        {
            ModelSourceResponse::Search(results) => Ok(results),
            other => bail!(
                "model source plugin '{plugin_name}' returned unexpected response for search: {other:?}"
            ),
        }
    }

    /// Query `describe` on a `model_source.v1` plugin.
    pub(crate) async fn model_source_describe(
        &self,
        plugin_name: &str,
        repo: &str,
        revision: Option<&str>,
        branch: Option<&str>,
        timeout: Duration,
    ) -> Result<ModelSourceDescription> {
        let request = ModelSourceRequest::Describe {
            repo: repo.to_string(),
            revision: revision.map(str::to_string),
            branch: branch.map(str::to_string),
        };
        match self
            .invoke_model_source(plugin_name, &request, Some(timeout), true)
            .await?
        {
            ModelSourceResponse::Describe(description) => Ok(description),
            other => bail!(
                "model source plugin '{plugin_name}' returned unexpected response for describe: {other:?}"
            ),
        }
    }

    /// Invoke `fetch` on a `model_source.v1` plugin.
    pub(crate) async fn model_source_fetch(
        &self,
        plugin_name: &str,
        fetch: ModelSourceFetchRequest,
        timeout: Duration,
    ) -> Result<ModelSourceFetchResult> {
        let request = ModelSourceRequest::Fetch(fetch);
        match self
            .invoke_model_source(plugin_name, &request, Some(timeout), false)
            .await?
        {
            ModelSourceResponse::Fetch(result) => Ok(result),
            other => bail!(
                "model source plugin '{plugin_name}' returned unexpected response for fetch: {other:?}"
            ),
        }
    }

    /// Best-effort cancellation of an in-flight `fetch` attempt.
    pub(crate) async fn model_source_cancel(&self, plugin_name: &str, fetch_id: &str) {
        let request = ModelSourceRequest::Cancel {
            fetch_id: fetch_id.to_string(),
        };
        if let Err(err) = self
            .invoke_model_source(
                plugin_name,
                &request,
                Some(MODEL_SOURCE_NOTIFY_TIMEOUT),
                true,
            )
            .await
        {
            tracing::debug!(
                plugin = %plugin_name,
                fetch_id,
                error = %err,
                "best-effort model_source cancel failed"
            );
        }
    }

    /// Sparse byte-range read on a `model_source.v1` plugin supporting `read_range`.
    pub async fn model_source_read_range(
        &self,
        plugin_name: &str,
        range: ModelSourceRangeRead<'_>,
        timeout: Duration,
    ) -> Result<ModelSourceRangeResult> {
        let request = ModelSourceRequest::ReadRange {
            repo: range.repo.to_string(),
            revision: range.revision.to_string(),
            file: range.file.to_string(),
            offset: range.offset,
            length: range.length,
        };
        match self
            .invoke_model_source(plugin_name, &request, Some(timeout), true)
            .await?
        {
            ModelSourceResponse::ReadRange(range) => Ok(range),
            other => bail!(
                "model source plugin '{plugin_name}' returned unexpected response for read_range: {other:?}"
            ),
        }
    }

    /// Best-effort fan-out of `notify_cached` strictly to opted-in plugins
    /// listed in `allowed_sources` that also declare `supports_notify_cached`.
    /// Failures are logged at debug level and never fail the caller.
    pub(crate) async fn model_source_notify_cached(
        &self,
        allowed_sources: &[String],
        repo: Option<&str>,
        revision: Option<&str>,
        direct_uri: Option<&str>,
        files: Vec<ModelSourceCachedFile>,
    ) {
        if allowed_sources.is_empty() {
            return;
        }
        let Ok(plugins) = self.model_source_plugins().await else {
            return;
        };
        let targets: Vec<String> = plugins
            .into_iter()
            .filter(|plugin| {
                plugin.available
                    && plugin.supports_notify_cached
                    && allowed_sources
                        .iter()
                        .any(|allowed| allowed.eq_ignore_ascii_case(&plugin.plugin_name))
            })
            .map(|plugin| plugin.plugin_name)
            .collect();
        if targets.is_empty() {
            return;
        }
        let request = ModelSourceRequest::NotifyCached {
            repo: repo.map(str::to_string),
            revision: revision.map(str::to_string),
            direct_uri: direct_uri.map(str::to_string),
            files,
        };
        for plugin_name in targets {
            if let Err(err) = self
                .invoke_model_source(
                    &plugin_name,
                    &request,
                    Some(MODEL_SOURCE_NOTIFY_TIMEOUT),
                    true,
                )
                .await
            {
                tracing::debug!(
                    plugin = %plugin_name,
                    error = %err,
                    "best-effort model_source notify_cached failed"
                );
            }
        }
    }

    /// Invoke a `model_source.v1` request.
    ///
    /// When `request_local_timeout` is `true`, the deadline is enforced locally
    /// via `tokio::time::timeout` instead of passing it into `invoke_service`'s
    /// runtime-fatal timeout path, so a slow search availability check or
    /// `notify_cached` call never tears down the plugin process or interrupts
    /// an in-flight `fetch`.
    async fn invoke_model_source(
        &self,
        plugin_name: &str,
        request: &ModelSourceRequest,
        timeout: Option<Duration>,
        request_local_timeout: bool,
    ) -> Result<ModelSourceResponse> {
        let input_json = serde_json::to_string(request)?;
        if input_json.len() > MAX_INPUT_BYTES {
            bail!(
                "request too large for model source plugin '{plugin_name}' ({} bytes, limit {MAX_INPUT_BYTES})",
                input_json.len()
            );
        }
        #[cfg(test)]
        if self.is_test_bridge_enabled(plugin_name) {
            return match timeout {
                Some(duration) => tokio::time::timeout(
                    duration,
                    self.mcp_request(plugin_name, "model_source/invoke", request),
                )
                .await
                .with_context(|| format!("model source plugin '{plugin_name}' timed out"))?,
                None => {
                    self.mcp_request(plugin_name, "model_source/invoke", request)
                        .await
                }
            };
        }
        let plugin = self
            .inner
            .plugins
            .get(plugin_name)
            .with_context(|| format!("Unknown model source plugin '{plugin_name}'"))?;
        let response = if request_local_timeout {
            match timeout {
                Some(duration) => tokio::time::timeout(
                    duration,
                    plugin.invoke_service(
                        proto::ServiceKind::ModelSource,
                        MODEL_SOURCE_SERVICE_NAME,
                        &input_json,
                        None,
                    ),
                )
                .await
                .with_context(|| format!("model source plugin '{plugin_name}' timed out"))??,
                None => {
                    plugin
                        .invoke_service(
                            proto::ServiceKind::ModelSource,
                            MODEL_SOURCE_SERVICE_NAME,
                            &input_json,
                            None,
                        )
                        .await?
                }
            }
        } else {
            plugin
                .invoke_service(
                    proto::ServiceKind::ModelSource,
                    MODEL_SOURCE_SERVICE_NAME,
                    &input_json,
                    timeout,
                )
                .await?
        };
        if response.is_error {
            bail!(
                "model source plugin '{plugin_name}' failed: {}",
                response.output_json
            );
        }
        serde_json::from_str(&response.output_json).with_context(|| {
            format!("model source plugin '{plugin_name}' returned an invalid response")
        })
    }
}
