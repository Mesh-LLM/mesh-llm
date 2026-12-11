//! Host-side dispatch for `model_source.v1` plugins.
//!
//! Unlike single-provider capabilities such as `object-store.v1`, an operator
//! can install multiple `model_source.v1` plugins (for example a local mirror
//! and a BitTorrent/Pirate Face plugin) and order them in `[downloads].sources`
//! or per-model `[[models]].download_sources`.

use std::time::Duration;

use anyhow::{Context, Result, bail};
use mesh_llm_plugin::model_source::{
    MODEL_SOURCE_CAPABILITY, MODEL_SOURCE_SERVICE_NAME, ModelSourceAvailability,
    ModelSourceCachedFile, ModelSourceDescription, ModelSourceFetchRequest, ModelSourceFetchResult,
    ModelSourceRequest, ModelSourceResponse,
};

use super::{PluginManager, proto};

/// Default timeout for lightweight `availability` / `describe` queries.
pub(crate) const MODEL_SOURCE_METADATA_TIMEOUT: Duration = Duration::from_secs(10);
/// Short timeout for best-effort search availability annotations.
pub(crate) const MODEL_SOURCE_SEARCH_TIMEOUT: Duration = Duration::from_secs(2);
/// Best-effort timeout for `notify_cached` callbacks.
pub(crate) const MODEL_SOURCE_NOTIFY_TIMEOUT: Duration = Duration::from_secs(5);
/// Generous timeout for `fetch` transfers (model weights can be multi-gigabyte).
pub(crate) const MODEL_SOURCE_FETCH_TIMEOUT: Duration = Duration::from_secs(3600);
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
}

impl ModelSourcePluginInfo {
    pub(crate) fn matches_uri_scheme(&self, scheme: &str) -> bool {
        let normalized = scheme.trim().to_ascii_lowercase();
        self.uri_schemes
            .iter()
            .any(|declared| declared.eq_ignore_ascii_case(&normalized))
    }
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
            let (uri_schemes, supports_describe, supports_notify_cached) = manifest
                .as_ref()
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
                    )
                })
                .unwrap_or_default();
            out.push(ModelSourcePluginInfo {
                plugin_name,
                available,
                uri_schemes,
                supports_describe,
                supports_notify_cached,
            });
        }
        Ok(out)
    }

    /// Look up a specific `model_source.v1` plugin by name (case-insensitive).
    pub(crate) async fn model_source_plugin_by_name(
        &self,
        source_name: &str,
    ) -> Result<Option<ModelSourcePluginInfo>> {
        let normalized = source_name.trim().to_ascii_lowercase();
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
        let plugins = self.model_source_plugins().await?;
        for source in allowed_sources {
            if let Some(plugin) = plugins.iter().find(|plugin| {
                plugin.available
                    && plugin.plugin_name.eq_ignore_ascii_case(source)
                    && plugin.matches_uri_scheme(uri_scheme)
            }) {
                return Ok(Some(plugin.clone()));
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
            .invoke_model_source(plugin_name, &request, Some(timeout))
            .await?
        {
            ModelSourceResponse::Availability(availability) => Ok(availability),
            other => bail!(
                "model source plugin '{plugin_name}' returned unexpected response for availability: {other:?}"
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
            .invoke_model_source(plugin_name, &request, Some(timeout))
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
            .invoke_model_source(plugin_name, &request, Some(timeout))
            .await?
        {
            ModelSourceResponse::Fetch(result) => Ok(result),
            other => bail!(
                "model source plugin '{plugin_name}' returned unexpected response for fetch: {other:?}"
            ),
        }
    }

    /// Best-effort fan-out of `notify_cached` to every available
    /// `model_source.v1` plugin that opted in (`supports_notify_cached = true`).
    /// Failures are logged at debug level and never fail the caller.
    pub(crate) async fn model_source_notify_cached(
        &self,
        repo: Option<&str>,
        revision: Option<&str>,
        direct_uri: Option<&str>,
        files: Vec<ModelSourceCachedFile>,
    ) {
        let Ok(plugins) = self.model_source_plugins().await else {
            return;
        };
        let targets: Vec<String> = plugins
            .into_iter()
            .filter(|plugin| plugin.available && plugin.supports_notify_cached)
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
                .invoke_model_source(&plugin_name, &request, Some(MODEL_SOURCE_NOTIFY_TIMEOUT))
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

    async fn invoke_model_source(
        &self,
        plugin_name: &str,
        request: &ModelSourceRequest,
        timeout: Option<Duration>,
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
        let response = plugin
            .invoke_service(
                proto::ServiceKind::ModelSource,
                MODEL_SOURCE_SERVICE_NAME,
                &input_json,
                timeout,
            )
            .await?;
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
