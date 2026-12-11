//! Process-level model download policy and active `PluginManager` registry.
//!
//! Model acquisition functions (`models::catalog`, `models::resolve`,
//! `plugin::model_assets`, `models::search`, `network::receipt_audit`) run in
//! several contexts (full mesh serve, local-model-only, one-shot `download`
//! CLI, and background receipt audit threads). This module holds the active
//! host-owned source ordering policy (`[downloads].sources`, per-model
//! `[[models]].download_sources`, and CLI `--download-source`) together with
//! the active `PluginManager` handle so all call sites consult one consistent
//! source of truth.

use std::collections::BTreeMap;
use std::sync::{LazyLock, RwLock};

use mesh_llm_config::{
    BUILTIN_HUGGINGFACE_SOURCE, DownloadsConfig, MeshConfig, normalize_source_name,
};

use crate::plugin::PluginManager;

#[derive(Clone, Default)]
struct ActiveDownloadState {
    downloads: DownloadsConfig,
    per_model_sources: BTreeMap<String, Vec<String>>,
    cli_source_override: Option<String>,
    plugin_manager: Option<(PluginManager, tokio::runtime::Handle)>,
}

static DOWNLOAD_STATE: LazyLock<RwLock<ActiveDownloadState>> =
    LazyLock::new(|| RwLock::new(ActiveDownloadState::default()));

/// Apply `[downloads]`, per-model `download_sources`, and optional CLI
/// `--download-source` to the active process download policy.
pub fn configure_download_policy(config: &MeshConfig, cli_download_source: Option<&str>) {
    let mut per_model_sources = BTreeMap::new();
    for entry in &config.models {
        if let Some(sources) = &entry.download_sources {
            per_model_sources.insert(
                entry.model.trim().to_string(),
                sources.iter().map(|s| normalize_source_name(s)).collect(),
            );
        }
    }
    let normalized_cli = cli_download_source
        .map(normalize_source_name)
        .filter(|s| !s.is_empty() && s != "auto");

    let mut state = DOWNLOAD_STATE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    state.downloads = config.downloads.clone();
    state.per_model_sources = per_model_sources;
    state.cli_source_override = normalized_cli;
}

/// RAII guard that registers `PluginManager` as the active model-source
/// provider and clears it when dropped.
pub struct ActivePluginManagerGuard {
    previous: Option<(PluginManager, tokio::runtime::Handle)>,
}

impl Drop for ActivePluginManagerGuard {
    fn drop(&mut self) {
        let mut state = DOWNLOAD_STATE
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.plugin_manager = self.previous.take();
    }
}

/// Register the active `PluginManager` (and current Tokio runtime handle, used
/// by blocking receipt audit workers) for `model_source.v1` dispatch.
pub fn install_active_plugin_manager(manager: PluginManager) -> ActivePluginManagerGuard {
    let handle = tokio::runtime::Handle::current();
    let mut state = DOWNLOAD_STATE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let previous = state.plugin_manager.replace((manager, handle));
    ActivePluginManagerGuard { previous }
}

/// Active `PluginManager`, if a host runtime or scoped CLI command started one.
pub(crate) fn active_plugin_manager() -> Option<PluginManager> {
    DOWNLOAD_STATE
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .plugin_manager
        .as_ref()
        .map(|(manager, _)| manager.clone())
}

/// Active `PluginManager` paired with its Tokio runtime handle for blocking
/// callers (such as receipt audit worker threads).
pub(crate) fn active_plugin_manager_and_handle() -> Option<(PluginManager, tokio::runtime::Handle)>
{
    DOWNLOAD_STATE
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .plugin_manager
        .clone()
}

/// Effective ordered list of download sources for `model_id`.
///
/// Precedence:
/// 1. CLI `--download-source <source>` (when set and not `"auto"`)
/// 2. Per-model `[[models]].download_sources` (matching `model_id`)
/// 3. Node-wide `[downloads].sources`
/// 4. Default: `["huggingface"]`
pub fn effective_sources_for_model(model_id: Option<&str>) -> Vec<String> {
    let state = DOWNLOAD_STATE
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(override_source) = &state.cli_source_override {
        return vec![override_source.clone()];
    }
    if let Some(model_id) = model_id
        && let Some(sources) = state.per_model_sources.get(model_id.trim())
        && !sources.is_empty()
    {
        return sources.clone();
    }
    state.downloads.effective_sources()
}

/// Effective source names that refer to `model_source.v1` plugins (everything
/// other than `"huggingface"`), in configured order.
pub fn configured_plugin_sources(model_id: Option<&str>) -> Vec<String> {
    effective_sources_for_model(model_id)
        .into_iter()
        .filter(|source| source != BUILTIN_HUGGINGFACE_SOURCE)
        .collect()
}

/// Whether `source` names the built-in Hugging Face transport.
pub(crate) fn is_huggingface_source(source: &str) -> bool {
    source.eq_ignore_ascii_case(BUILTIN_HUGGINGFACE_SOURCE)
}

/// Extract the URI scheme from a potential direct plugin URI (for example
/// `"bt://..."` -> `Some("bt")`, `"magnet:?xt=..."` -> `Some("magnet")`,
/// `"ipfs://..."` -> `Some("ipfs")`).
///
/// Excludes `http`, `https`, `file`, and Windows drive letters (`C:\...`) so
/// Hugging Face URLs and local paths are never mistaken for direct plugin URIs.
pub fn parse_direct_uri_scheme(input: &str) -> Option<String> {
    let trimmed = input.trim();
    let colon = trimmed.find(':')?;
    if colon < 2 {
        // Reject single-letter Windows drive prefixes like `C:\model.gguf`.
        return None;
    }
    let scheme = &trimmed[..colon];
    if !scheme.bytes().enumerate().all(|(idx, b)| {
        if idx == 0 {
            b.is_ascii_alphabetic()
        } else {
            b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')
        }
    }) {
        return None;
    }
    let normalized = scheme.to_ascii_lowercase();
    if matches!(normalized.as_str(), "http" | "https" | "file") {
        return None;
    }
    // Reject `org/repo:Q4_K_M` — schemes never follow a `/`.
    if scheme.contains('/') {
        return None;
    }
    let rest = &trimmed[colon + 1..];
    if rest.starts_with("//") || rest.starts_with('?') {
        return Some(normalized);
    }
    None
}

#[cfg(test)]
pub(crate) struct TestDownloadPolicyGuard {
    previous: ActiveDownloadState,
}

#[cfg(test)]
impl Drop for TestDownloadPolicyGuard {
    fn drop(&mut self) {
        let mut state = DOWNLOAD_STATE
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *state = std::mem::take(&mut self.previous);
    }
}

#[cfg(test)]
pub(crate) fn set_download_policy_for_test(
    sources: Vec<String>,
    per_model_sources: BTreeMap<String, Vec<String>>,
    cli_source_override: Option<String>,
    plugin_manager: Option<PluginManager>,
) -> TestDownloadPolicyGuard {
    let plugin_entry = plugin_manager.map(|manager| (manager, tokio::runtime::Handle::current()));
    let mut state = DOWNLOAD_STATE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let previous = std::mem::replace(
        &mut *state,
        ActiveDownloadState {
            downloads: DownloadsConfig {
                sources: Some(sources),
            },
            per_model_sources,
            cli_source_override,
            plugin_manager: plugin_entry,
        },
    );
    TestDownloadPolicyGuard { previous }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_direct_uri_scheme_recognizes_plugin_uris_and_excludes_hf_and_paths() {
        assert_eq!(
            parse_direct_uri_scheme("bt://deadbeef/model.gguf").as_deref(),
            Some("bt")
        );
        assert_eq!(
            parse_direct_uri_scheme("magnet:?xt=urn:btih:deadbeef").as_deref(),
            Some("magnet")
        );
        assert_eq!(
            parse_direct_uri_scheme("ipfs://QmHash/model.gguf").as_deref(),
            Some("ipfs")
        );
        assert_eq!(
            parse_direct_uri_scheme("https://huggingface.co/org/repo"),
            None
        );
        assert_eq!(
            parse_direct_uri_scheme("http://127.0.0.1:8080/a.gguf"),
            None
        );
        assert_eq!(parse_direct_uri_scheme("org/repo:Q4_K_M"), None);
        assert_eq!(parse_direct_uri_scheme("C:\\models\\a.gguf"), None);
        assert_eq!(parse_direct_uri_scheme("/tmp/a.gguf"), None);
    }
}
