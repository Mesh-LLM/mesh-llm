//! Process-level model download policy and active `PluginManager` registry.
//!
//! Model acquisition functions (`models::catalog`, `models::resolve`,
//! `plugin::model_assets`, `models::search`, `network::receipt_audit`) run in
//! several contexts (full mesh serve, local-model-only, one-shot `download` /
//! `models download` CLI, and background receipt audit threads). This module
//! holds the active host-owned source ordering policy (`[downloads].sources`,
//! per-model `[[models]].download_sources`, and CLI `--download-source`)
//! together with the active `PluginManager` handle and peer-originated task
//! scope so all call sites consult one consistent source of truth.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::{LazyLock, RwLock};

pub use mesh_llm_config::validate_cli_download_source;
use mesh_llm_config::{
    BUILTIN_HUGGINGFACE_SOURCE, DownloadsConfig, MeshConfig, normalize_source_name,
};

use crate::plugin::PluginManager;

tokio::task_local! {
    /// Set to `true` while resolving a model specification requested by a
    /// remote mesh peer (split stage load). Peer-originated requests never
    /// invoke `model_source.v1` plugins.
    static PEER_ORIGINATED_DOWNLOAD: bool;
}

/// Execute `future` inside a peer-originated download scope where
/// `model_source.v1` plugins are unconditionally excluded.
pub(crate) async fn with_peer_originated_download<F, T>(future: F) -> T
where
    F: Future<Output = T>,
{
    PEER_ORIGINATED_DOWNLOAD.scope(true, future).await
}

/// Whether the current async task is handling a peer-originated model load.
pub(crate) fn is_peer_originated_download() -> bool {
    PEER_ORIGINATED_DOWNLOAD
        .try_with(|flag| *flag)
        .unwrap_or(false)
}

/// Whether Hugging Face offline mode (`HF_HUB_OFFLINE=1`) is enabled.
/// When offline, cache misses must not fall back to network model-source plugins.
pub(crate) fn is_offline_mode() -> bool {
    std::env::var("HF_HUB_OFFLINE")
        .ok()
        .is_some_and(|v| v.trim() == "1")
}

#[derive(Clone, Default)]
struct ActiveDownloadState {
    downloads: DownloadsConfig,
    per_model_sources: BTreeMap<String, Vec<String>>,
    /// Unambiguous `org/repo` -> `download_sources` index derived from
    /// `[[models]]` entries so sibling listing, exact HF URLs, and sidecar
    /// fetches all inherit the model's `download_sources` override.
    per_repo_sources: BTreeMap<String, Option<Vec<String>>>,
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
    let per_repo_sources = build_per_repo_index(&per_model_sources);
    let normalized_cli = cli_download_source
        .map(normalize_source_name)
        .filter(|s| !s.is_empty() && s != "auto");

    let mut state = DOWNLOAD_STATE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    state.downloads = config.downloads.clone();
    state.per_model_sources = per_model_sources;
    state.per_repo_sources = per_repo_sources;
    state.cli_source_override = normalized_cli;
}

/// Update only the config-derived portions of the active download policy
/// (called when dynamic config sync applies an updated `MeshConfig`,
/// preserving any process-level CLI `--download-source` and active
/// `PluginManager`).
pub(crate) fn refresh_download_policy_from_config(config: &MeshConfig) {
    let mut per_model_sources = BTreeMap::new();
    for entry in &config.models {
        if let Some(sources) = &entry.download_sources {
            per_model_sources.insert(
                entry.model.trim().to_string(),
                sources.iter().map(|s| normalize_source_name(s)).collect(),
            );
        }
    }
    let per_repo_sources = build_per_repo_index(&per_model_sources);
    let mut state = DOWNLOAD_STATE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    state.downloads = config.downloads.clone();
    state.per_model_sources = per_model_sources;
    state.per_repo_sources = per_repo_sources;
}

fn build_per_repo_index(
    per_model_sources: &BTreeMap<String, Vec<String>>,
) -> BTreeMap<String, Option<Vec<String>>> {
    let mut index: BTreeMap<String, Option<Vec<String>>> = BTreeMap::new();
    for (model_id, sources) in per_model_sources {
        let Some(repo) = extract_repo_identity(model_id) else {
            continue;
        };
        index
            .entry(repo)
            .and_modify(|existing| {
                if existing.as_ref() != Some(sources) {
                    *existing = None;
                }
            })
            .or_insert_with(|| Some(sources.clone()));
    }
    index
}

fn extract_repo_identity(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || parse_direct_uri_scheme(trimmed).is_some() {
        return None;
    }
    let stripped = trimmed
        .strip_prefix("https://huggingface.co/")
        .or_else(|| trimmed.strip_prefix("http://huggingface.co/"))
        .unwrap_or(trimmed);
    let before_selector = stripped.split(':').next().unwrap_or(stripped);
    let before_rev = before_selector.split('@').next().unwrap_or(before_selector);
    let mut parts = before_rev.split('/');
    let (Some(org), Some(name)) = (parts.next(), parts.next()) else {
        return None;
    };
    if org.is_empty() || name.is_empty() || org.contains('.') {
        return None;
    }
    Some(format!("{org}/{name}").to_ascii_lowercase())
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

/// Effective ordered list of download sources for `(model_id, repo)`.
///
/// Precedence:
/// 1. Peer-originated downloads (`resolve_model_spec_for_peer`) exclude all
///    `model_source.v1` plugins and keep only `"huggingface"` when configured.
/// 2. CLI `--download-source <source>` (when set and not `"auto"`).
/// 3. Per-model `[[models]].download_sources` matching exact `model_id` or
///    unambiguous `org/repo` identity.
/// 4. Node-wide `[downloads].sources`.
/// 5. Default: `["huggingface"]`.
pub fn effective_sources_for_target(model_id: Option<&str>, repo: Option<&str>) -> Vec<String> {
    let resolved = {
        let state = DOWNLOAD_STATE
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(override_source) = &state.cli_source_override {
            vec![override_source.clone()]
        } else if let Some(model_id) = model_id
            && let Some(sources) = state.per_model_sources.get(model_id.trim())
            && !sources.is_empty()
        {
            sources.clone()
        } else if let Some(repo_key) = repo
            .and_then(extract_repo_identity)
            .or_else(|| model_id.and_then(extract_repo_identity))
            && let Some(Some(sources)) = state.per_repo_sources.get(&repo_key)
            && !sources.is_empty()
        {
            sources.clone()
        } else {
            state.downloads.effective_sources()
        }
    };

    if is_peer_originated_download() {
        return resolved
            .into_iter()
            .filter(|source| is_huggingface_source(source))
            .collect();
    }
    resolved
}

/// Effective ordered list of download sources for `model_id`.
pub fn effective_sources_for_model(model_id: Option<&str>) -> Vec<String> {
    effective_sources_for_target(model_id, None)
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
/// `"s3://..."` -> `Some("s3")`, `"oci://..."` -> `Some("oci")`,
/// `"nas://..."` -> `Some("nas")`, `"bt://..."` -> `Some("bt")`,
/// `"magnet:?xt=..."` -> `Some("magnet")`).
///
/// Excludes `http`, `https`, `file`, and Windows drive letters (`C:\...`) so
/// Hugging Face URLs and local paths are never mistaken for direct plugin URIs.
pub fn parse_direct_uri_scheme(input: &str) -> Option<String> {
    let trimmed = input.trim();
    let colon = trimmed.find(':')?;
    if colon < 2 {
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
    let per_repo_sources = build_per_repo_index(&per_model_sources);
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
            per_repo_sources,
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
            parse_direct_uri_scheme("s3://corp-models/qwen.gguf").as_deref(),
            Some("s3")
        );
        assert_eq!(
            parse_direct_uri_scheme("oci://registry.corp/models/qwen:q4").as_deref(),
            Some("oci")
        );
        assert_eq!(
            parse_direct_uri_scheme("nas://fileserver/models/qwen.gguf").as_deref(),
            Some("nas")
        );
        assert_eq!(
            parse_direct_uri_scheme("bt://deadbeef/model.gguf").as_deref(),
            Some("bt")
        );
        assert_eq!(
            parse_direct_uri_scheme("magnet:?xt=urn:btih:deadbeef").as_deref(),
            Some("magnet")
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

    #[test]
    fn extract_repo_identity_matches_refs_and_hf_urls() {
        assert_eq!(
            extract_repo_identity("Org/Model:Q4_K_M").as_deref(),
            Some("org/model")
        );
        assert_eq!(
            extract_repo_identity("https://huggingface.co/Org/Model/resolve/main/file.gguf")
                .as_deref(),
            Some("org/model")
        );
        assert_eq!(
            extract_repo_identity("org/model@abc123/file.gguf").as_deref(),
            Some("org/model")
        );
    }
}
