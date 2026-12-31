//! Shared one-shot download acquisition for `mesh-llm download` and
//! `mesh-llm models download`.
//!
//! Configures the node's download policy, routes built-in/HF-only downloads to
//! the standard path, checks offline mode (including direct-URI aliases) before
//! resolving or starting any plugins, and manages the scoped `PluginManager`
//! lifecycle for plugin-backed downloads.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::Result;
use tokio::sync::mpsc;

use crate::RuntimeOptions;
use crate::models::{
    ModelDownload, download_direct_uri_with_file_details, download_model_ref_with_progress_details,
    download_model_ref_with_progress_details_direct, download_policy, remote_catalog,
};
use crate::plugin::{self, PluginHostMode, PluginManager, ResolvedPlugins};
use crate::runtime::load_resolved_plugins_for_names;

fn canonical_catalog_ref(query: &str) -> String {
    remote_catalog::find_model_exact(query)
        .map(|model| model.exact_ref())
        .unwrap_or_else(|| query.to_string())
}

/// Parameters for preparing a one-shot CLI model download.
pub struct DownloadAcquireOptions<'a> {
    pub config_path: Option<&'a Path>,
    pub publish: bool,
    pub nostr_discovery: bool,
    pub query: &'a str,
    pub draft: bool,
    pub direct: bool,
    pub progress: bool,
    pub download_source: Option<&'a str>,
    pub file_selector: Option<&'a str>,
}

/// Prepared plan for a one-shot CLI download.
pub enum DownloadAcquirePlan {
    /// No plugin sources or direct plugin URIs apply; run the standard
    /// Hugging Face / built-in package path.
    Standard { resolved_ref: String },
    /// Acquire through the host-runtime source chain (plugin sources and/or a
    /// direct plugin URI).
    PluginAware(PreparedPluginDownload),
}

/// Resolved target metadata for a plugin-aware one-shot CLI download.
pub struct PreparedPluginDownload {
    config_path: Option<PathBuf>,
    publish: bool,
    nostr_discovery: bool,
    query: String,
    resolved_ref: String,
    draft: bool,
    direct: bool,
    progress: bool,
    file_selector: Option<String>,
    is_direct_uri: bool,
    hf_is_primary: bool,
    plugin_names: Vec<String>,
}

/// Result of executing a [`PreparedPluginDownload`].
pub struct AcquiredPluginDownload {
    pub is_direct_uri: bool,
    pub download: ModelDownload,
    pub draft_result: Option<(String, PathBuf)>,
    pub draft_missing: bool,
}

/// Validate CLI download overrides, configure the process download policy, and
/// determine whether the request should run on the standard or plugin-aware
/// acquisition path.
pub fn prepare_configured_download(
    options: DownloadAcquireOptions<'_>,
) -> Result<DownloadAcquirePlan> {
    if let Some(source) = options.download_source {
        download_policy::validate_cli_download_source(source)?;
    }
    let config = plugin::load_config(options.config_path)?;
    download_policy::configure_download_policy(&config, options.download_source);

    let is_builtin_pkg = download_policy::is_builtin_package_uri(options.query);
    let is_direct_uri =
        !is_builtin_pkg && download_policy::parse_direct_uri_scheme(options.query).is_some();
    let resolved_ref = if is_direct_uri || is_builtin_pkg {
        options.query.to_string()
    } else {
        canonical_catalog_ref(options.query)
    };
    let plugin_names = if is_builtin_pkg {
        Vec::new()
    } else {
        download_policy::configured_plugin_sources_for_download(
            options.query,
            &resolved_ref,
            options.draft,
        )
    };
    let uses_plugin_sources = !is_builtin_pkg && (!plugin_names.is_empty() || is_direct_uri);
    if !uses_plugin_sources {
        return Ok(DownloadAcquirePlan::Standard { resolved_ref });
    }

    let hf_is_primary = download_policy::effective_sources_for_model(Some(&resolved_ref))
        .first()
        .is_some_and(|source| source.eq_ignore_ascii_case("huggingface"));

    Ok(DownloadAcquirePlan::PluginAware(PreparedPluginDownload {
        config_path: options.config_path.map(Path::to_path_buf),
        publish: options.publish,
        nostr_discovery: options.nostr_discovery,
        query: options.query.to_string(),
        resolved_ref,
        draft: options.draft,
        direct: options.direct,
        progress: options.progress,
        file_selector: options.file_selector.map(str::to_string),
        is_direct_uri,
        hf_is_primary,
        plugin_names,
    }))
}

impl PreparedPluginDownload {
    /// Execute the download, skipping plugin startup entirely in offline mode
    /// so offline direct-URI cache aliases and local HF snapshots resolve even
    /// when a configured plugin executable is unavailable.
    pub async fn execute<F>(self, mut record_attempt: F) -> Result<AcquiredPluginDownload>
    where
        F: FnMut(&str, bool),
    {
        // In offline mode (`HF_HUB_OFFLINE=1`), direct-URI aliases and local
        // Hugging Face cache hits never require a live plugin process. Checking
        // this before resolving or spawning plugins guarantees offline cache
        // hits succeed even when a configured plugin binary is missing.
        let scoped_manager = if download_policy::is_offline_mode() || self.plugin_names.is_empty() {
            None
        } else {
            start_scoped_download_plugins(&self).await?
        };

        let outcome = self.run_acquisition(&mut record_attempt).await;

        if let Some((manager, guard, mesh_drain)) = scoped_manager {
            drop(guard);
            manager.shutdown().await;
            mesh_drain.abort();
        }

        outcome
    }

    async fn run_acquisition<F>(&self, record_attempt: &mut F) -> Result<AcquiredPluginDownload>
    where
        F: FnMut(&str, bool),
    {
        if self.is_direct_uri {
            let result =
                download_direct_uri_with_file_details(&self.query, self.file_selector.as_deref())
                    .await;
            record_attempt(&self.query, result.is_ok());
            let download = result?;
            return Ok(AcquiredPluginDownload {
                is_direct_uri: true,
                download,
                draft_result: None,
                draft_missing: false,
            });
        }

        let result = download_model_ref_with_progress_details_direct(
            &self.resolved_ref,
            self.progress,
            self.direct,
        )
        .await;
        record_attempt(&self.resolved_ref, result.is_ok());
        let download = result?;

        let mut draft_result: Option<(String, PathBuf)> = None;
        let mut draft_missing = false;
        if self.draft {
            if let Some(draft_name) = download.details.as_ref().and_then(|d| d.draft.as_deref()) {
                let draft_ref = canonical_catalog_ref(draft_name);
                let draft_download =
                    download_model_ref_with_progress_details(&draft_ref, self.progress).await;
                record_attempt(&draft_ref, draft_download.is_ok());
                let draft_download = draft_download?;
                draft_result = Some((draft_name.to_string(), draft_download.path));
            } else {
                draft_missing = true;
            }
        }

        Ok(AcquiredPluginDownload {
            is_direct_uri: false,
            download,
            draft_result,
            draft_missing,
        })
    }
}

async fn start_scoped_download_plugins(
    prepared: &PreparedPluginDownload,
) -> Result<
    Option<(
        PluginManager,
        download_policy::ActivePluginManagerGuard,
        tokio::task::JoinHandle<()>,
    )>,
> {
    let options = RuntimeOptions {
        config: prepared.config_path.clone(),
        publish: prepared.publish,
        nostr_discovery: prepared.nostr_discovery,
        ..RuntimeOptions::default()
    };
    let resolved = match load_resolved_plugins_for_names(&options, &prepared.plugin_names) {
        Ok(resolved) => resolved,
        Err(err) if prepared.hf_is_primary && !prepared.is_direct_uri => {
            let _ = writeln!(
                mesh_llm_events::console_err(),
                "⚠️  Failed to prepare fallback model_source.v1 plugins ({err}); continuing with Hugging Face"
            );
            return Ok(None);
        }
        Err(err) => return Err(err),
    };
    report_missing_sources(&resolved, &mut mesh_llm_events::console_err());
    if resolved.externals.is_empty() {
        return Ok(None);
    }
    let (plugin_mesh_tx, mut plugin_mesh_rx) = mpsc::channel(64);
    let mesh_drain = tokio::spawn(async move { while plugin_mesh_rx.recv().await.is_some() {} });
    let host_mode = PluginHostMode {
        mesh_visibility: if prepared.publish || prepared.nostr_discovery {
            mesh_llm_plugin::MeshVisibility::Public
        } else {
            mesh_llm_plugin::MeshVisibility::Private
        },
    };
    match PluginManager::start(&resolved, host_mode, plugin_mesh_tx).await {
        Ok(manager) => {
            let guard = download_policy::install_active_plugin_manager(manager.clone());
            Ok(Some((manager, guard, mesh_drain)))
        }
        Err(err) if prepared.hf_is_primary && !prepared.is_direct_uri => {
            mesh_drain.abort();
            let _ = writeln!(
                mesh_llm_events::console_err(),
                "⚠️  Failed to start fallback model_source.v1 plugins ({err}); continuing with Hugging Face"
            );
            Ok(None)
        }
        Err(err) => {
            mesh_drain.abort();
            Err(err)
        }
    }
}

/// Say why a configured source plugin takes no part in this download: the
/// source chain that follows only knows that it does not answer.
fn report_missing_sources(resolved: &ResolvedPlugins, err: &mut impl Write) {
    for summary in &resolved.inactive {
        if let Some(error) = summary.error.as_deref() {
            let _ = writeln!(
                err,
                "⚠️  Model source plugin '{}' is not available: {error}",
                summary.name
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[serial_test::serial]
    fn a_source_plugin_that_is_not_installed_is_named_with_what_to_do() {
        let _overrides = crate::ConfigOverridesCleared::new();
        let temp = tempfile::tempdir().unwrap();
        let config = temp.path().join("config.toml");
        std::fs::write(
            &config,
            "[downloads]\nsources = [\"corp-mirror\"]\n\n[[plugin]]\nname = \"corp-mirror\"\n",
        )
        .unwrap();
        let options = RuntimeOptions {
            config: Some(config),
            ..RuntimeOptions::default()
        };
        let store = temp.path().join("plugins");
        let resolved = mesh_llm_config::with_env_override_for_test(
            "MESH_LLM_PLUGIN_DIR",
            store.to_str().unwrap(),
            || load_resolved_plugins_for_names(&options, &["corp-mirror".to_string()]),
        )
        .expect("the download goes on without the plugin");
        assert!(resolved.externals.is_empty());

        let mut printed = Vec::new();
        report_missing_sources(&resolved, &mut printed);
        let printed = String::from_utf8(printed).unwrap();
        assert!(printed.contains("'corp-mirror'"), "{printed}");
        assert!(
            printed.contains("mesh-llm plugins install corp-mirror"),
            "{printed}"
        );
    }
}
