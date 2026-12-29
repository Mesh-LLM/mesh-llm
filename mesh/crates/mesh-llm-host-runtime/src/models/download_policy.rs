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
    /// Selected ordered download sources carried across a model's primary
    /// fetch, split shards, and sidecars after resolving a model spec (such as
    /// `org/repo:Q4_K_M`) to an exact Hugging Face URL, so distinct per-model
    /// policies on the same repository never collapse to an ambiguous repo key.
    static SCOPED_DOWNLOAD_SOURCES: Vec<String>;
}

/// Execute `future` inside a peer-originated download scope where
/// `model_source.v1` plugins are unconditionally excluded.
pub(crate) async fn with_peer_originated_download<F, T>(future: F) -> T
where
    F: Future<Output = T>,
{
    PEER_ORIGINATED_DOWNLOAD.scope(true, Box::pin(future)).await
}

/// Execute `future` carrying the resolved download source chain for the current
/// model acquisition (primary file, split shards, and sidecars).
pub(crate) async fn with_scoped_download_sources<F, T>(sources: Vec<String>, future: F) -> T
where
    F: Future<Output = T>,
{
    SCOPED_DOWNLOAD_SOURCES
        .scope(sources, Box::pin(future))
        .await
}

/// Whether the current async task is handling a peer-originated model load.
pub(crate) fn is_peer_originated_download() -> bool {
    PEER_ORIGINATED_DOWNLOAD
        .try_with(|flag| *flag)
        .unwrap_or(false)
}

/// Whether Hugging Face offline mode (`HF_HUB_OFFLINE=1`) is enabled.
/// When offline, cache misses must not fall back to network model-source plugins.
pub fn is_offline_mode() -> bool {
    std::env::var("HF_HUB_OFFLINE")
        .ok()
        .is_some_and(|v| v.trim() == "1")
}

/// Whether full multi-shard plugin downloads during receipt audits are enabled.
pub(crate) fn allow_full_audit_downloads() -> bool {
    DOWNLOAD_STATE
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .downloads
        .allow_full_audit_downloads_enabled()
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
    /// Set while a [`TestDownloadPolicyGuard`] is alive, so a config applied by
    /// a test running in parallel doesn't replace that guard's policy.
    #[cfg(test)]
    held_by_test: bool,
}

static DOWNLOAD_STATE: LazyLock<RwLock<ActiveDownloadState>> =
    LazyLock::new(|| RwLock::new(ActiveDownloadState::default()));

/// Apply `[downloads]`, per-model `download_sources`, and optional CLI
fn normalize_model_key(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

struct IndexedModelSources {
    per_model: BTreeMap<String, Vec<String>>,
    per_repo: BTreeMap<String, Option<Vec<String>>>,
}

fn collect_per_model_and_repo_sources(
    entries: impl IntoIterator<Item = (String, Vec<String>)>,
) -> IndexedModelSources {
    let mut per_model_sources: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut exact_names: Vec<(String, Vec<String>)> = Vec::new();
    let mut repo_candidates: Vec<(String, Vec<String>)> = Vec::new();

    for (raw_model, raw_sources) in entries {
        let normalized_sources: Vec<String> = raw_sources
            .into_iter()
            .map(|s| normalize_source_name(&s))
            .collect();
        let trimmed = raw_model.trim();
        if trimmed.is_empty() {
            continue;
        }
        per_model_sources.insert(normalize_model_key(trimmed), normalized_sources.clone());
        exact_names.push((trimmed.to_string(), normalized_sources.clone()));
        if let Some(repo) = extract_repo_identity(trimmed) {
            repo_candidates.push((repo, normalized_sources.clone()));
        }
        // Resolve loaded catalog names (case-insensitive) to their canonical
        // name, exact ref, and backing repository so a per-model override such
        // as `model = "qwen3-8b-q4_k_m"` matches both catalog display labels
        // and repackaged HF repo fetches.
        if let Some(catalog_model) = crate::models::remote_catalog::find_loaded_model_exact(trimmed)
        {
            per_model_sources
                .entry(normalize_model_key(&catalog_model.name))
                .or_insert_with(|| normalized_sources.clone());
            per_model_sources
                .entry(normalize_model_key(&catalog_model.exact_ref()))
                .or_insert_with(|| normalized_sources.clone());
            if let Some(repo) = extract_repo_identity(&catalog_model.repo) {
                repo_candidates.push((repo, normalized_sources));
            }
        }
    }

    // Two entries can differ in letter case only, as two files of one repo do.
    per_model_sources.extend(exact_names);

    let mut per_repo_sources: BTreeMap<String, Option<Vec<String>>> = BTreeMap::new();
    for (repo, sources) in repo_candidates {
        per_repo_sources
            .entry(repo)
            .and_modify(|existing| {
                if existing.as_ref() != Some(&sources) {
                    *existing = None;
                }
            })
            .or_insert_with(|| Some(sources));
    }

    IndexedModelSources {
        per_model: per_model_sources,
        per_repo: per_repo_sources,
    }
}

/// Apply the node's loaded `[downloads]` / `[[models]]` config and optional CLI
/// `--download-source` to the active process download policy.
pub fn configure_download_policy(config: &MeshConfig, cli_download_source: Option<&str>) {
    let IndexedModelSources {
        per_model: per_model_sources,
        per_repo: per_repo_sources,
    } = collect_per_model_and_repo_sources(config.models.iter().filter_map(|entry| {
        entry
            .download_sources
            .as_ref()
            .map(|sources| (entry.model.clone(), sources.clone()))
    }));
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
    drop(state);
    crate::models::specialties::configure_model_specialties(config);
}

/// Update only the config-derived portions of the active download policy
/// (called when dynamic config sync applies an updated `MeshConfig`,
/// preserving any process-level CLI `--download-source` and active
/// `PluginManager`).
pub(crate) fn refresh_download_policy_from_config(config: &MeshConfig) {
    let IndexedModelSources {
        per_model: per_model_sources,
        per_repo: per_repo_sources,
    } = collect_per_model_and_repo_sources(config.models.iter().filter_map(|entry| {
        entry
            .download_sources
            .as_ref()
            .map(|sources| (entry.model.clone(), sources.clone()))
    }));
    let mut state = DOWNLOAD_STATE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    #[cfg(test)]
    if state.held_by_test {
        return;
    }
    state.downloads = config.downloads.clone();
    state.per_model_sources = per_model_sources;
    state.per_repo_sources = per_repo_sources;
    drop(state);
    crate::models::specialties::configure_model_specialties(config);
}

fn lookup_per_model_sources<'a>(
    per_model_sources: &'a BTreeMap<String, Vec<String>>,
    model_id: &str,
) -> Option<&'a Vec<String>> {
    if per_model_sources.is_empty() {
        return None;
    }
    if let Some(sources) = per_model_sources
        .get(model_id.trim())
        .or_else(|| per_model_sources.get(&normalize_model_key(model_id)))
    {
        return Some(sources);
    }
    if let Some(catalog_model) = crate::models::remote_catalog::find_loaded_model_exact(model_id) {
        if let Some(sources) = per_model_sources.get(&normalize_model_key(&catalog_model.name)) {
            return Some(sources);
        }
        if let Some(sources) =
            per_model_sources.get(&normalize_model_key(&catalog_model.exact_ref()))
        {
            return Some(sources);
        }
    }
    None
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
    let resolved = if let Ok(scoped) = SCOPED_DOWNLOAD_SOURCES.try_with(Clone::clone)
        && !scoped.is_empty()
    {
        scoped
    } else {
        let state = DOWNLOAD_STATE
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(override_source) = &state.cli_source_override {
            vec![override_source.clone()]
        } else if let Some(model_id) = model_id
            && let Some(sources) = lookup_per_model_sources(&state.per_model_sources, model_id)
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

/// Return all configured non-`"huggingface"` plugin source names needed for
/// downloading `model_ref`, plus any plugin sources configured for its
/// recommended catalog draft (or node defaults) when `include_draft` is `true`.
pub fn configured_plugin_sources_for_download(
    raw_query: &str,
    resolved_ref: &str,
    include_draft: bool,
) -> Vec<String> {
    let mut names = configured_plugin_sources(Some(resolved_ref));
    let mut push_unique = |sources: Vec<String>| {
        for source in sources {
            if !names
                .iter()
                .any(|existing| existing.eq_ignore_ascii_case(&source))
            {
                names.push(source);
            }
        }
    };
    push_unique(configured_plugin_sources(Some(raw_query)));
    if include_draft {
        push_unique(configured_plugin_sources(None));
        let catalog_model = super::find_remote_catalog_model_exact(raw_query)
            .or_else(|| super::find_remote_catalog_model_exact(resolved_ref));
        if let Some(model) = catalog_model
            && let Some(draft_name) = model.draft.as_deref()
        {
            push_unique(configured_plugin_sources(Some(draft_name)));
            if let Some(draft_ref) = super::remote_catalog_model_draft_ref(&model) {
                push_unique(configured_plugin_sources(Some(&draft_ref)));
            }
        }
        // Also retain any plugin source explicitly configured on a per-model
        // draft entry when the remote catalog isn't loaded locally yet.
        let state = DOWNLOAD_STATE
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for sources in state.per_model_sources.values() {
            for source in sources {
                if !source.eq_ignore_ascii_case("huggingface")
                    && !names
                        .iter()
                        .any(|existing| existing.eq_ignore_ascii_case(source))
                {
                    names.push(source.clone());
                }
            }
        }
    }
    names
}

/// Returns `true` when `input` uses a built-in Skippy/MeshLLM package URI
/// scheme (`hf://` or `gguf://`) that must always be dispatched to Skippy's
/// native handler rather than a `model_source.v1` plugin path.
pub fn is_builtin_package_uri(input: &str) -> bool {
    let trimmed = input.trim();
    let Some((scheme, rest)) = trimmed.split_once("://") else {
        return false;
    };
    !rest.is_empty() && matches!(scheme.to_ascii_lowercase().as_str(), "hf" | "gguf")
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
    if matches!(
        normalized.as_str(),
        "http" | "https" | "file" | "hf" | "gguf"
    ) {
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
    set_download_policy_with_options_for_test(
        sources,
        false,
        per_model_sources,
        cli_source_override,
        plugin_manager,
    )
}

#[cfg(test)]
pub(crate) fn set_download_policy_with_options_for_test(
    sources: Vec<String>,
    allow_full_audit_downloads: bool,
    per_model_sources: BTreeMap<String, Vec<String>>,
    cli_source_override: Option<String>,
    plugin_manager: Option<PluginManager>,
) -> TestDownloadPolicyGuard {
    let plugin_entry = plugin_manager.map(|manager| (manager, tokio::runtime::Handle::current()));
    let IndexedModelSources {
        per_model: per_model_sources,
        per_repo: per_repo_sources,
    } = collect_per_model_and_repo_sources(per_model_sources);
    let mut state = DOWNLOAD_STATE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let previous = std::mem::replace(
        &mut *state,
        ActiveDownloadState {
            downloads: DownloadsConfig {
                sources: Some(sources),
                allow_full_audit_downloads: allow_full_audit_downloads.then_some(true),
            },
            per_model_sources,
            per_repo_sources,
            cli_source_override,
            plugin_manager: plugin_entry,
            held_by_test: true,
        },
    );
    TestDownloadPolicyGuard { previous }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    #[test]
    #[serial]
    fn applying_a_config_keeps_the_policy_a_test_holds() {
        let _policy =
            set_download_policy_for_test(vec!["corp-s3".into()], BTreeMap::new(), None, None);
        refresh_download_policy_from_config(&MeshConfig::default());
        assert_eq!(effective_sources_for_model(None), ["corp-s3"]);
    }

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
            parse_direct_uri_scheme("hf://owner/layer-package@main"),
            None
        );
        assert_eq!(parse_direct_uri_scheme("gguf://owner/model"), None);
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
