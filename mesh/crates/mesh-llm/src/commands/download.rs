use std::io::Write;

use anyhow::Result;
use mesh_llm_cli::Cli;
use mesh_llm_host_runtime::command_support::models::{
    download_direct_uri_with_file, download_model_ref_with_progress_details, download_policy,
};
use mesh_llm_host_runtime::command_support::plugin;
use skippy_commands::models::lifecycle::{
    acquire_model_ref, canonical_catalog_ref, catalog_summaries,
};
use tokio::sync::mpsc;

pub(crate) async fn dispatch_download_command(
    cli: &Cli,
    name: Option<&str>,
    draft: bool,
    download_source: Option<&str>,
    file_selector: Option<&str>,
) -> Result<()> {
    if let Some(source) = download_source {
        download_policy::validate_cli_download_source(source)?;
    }
    let config = plugin::load_config(cli.config.as_deref())?;
    download_policy::configure_download_policy(&config, download_source);

    let Some(query) = name else {
        let models = catalog_summaries()?;
        let mut err = mesh_llm_events::console_err();
        writeln!(err, "Available models:")?;
        writeln!(err)?;
        for model in models {
            let size = model.size.as_deref().unwrap_or("?");
            let description = model.description.as_deref().unwrap_or("");
            writeln!(err, "  {:40} {:>6}  {}", model.name, size, description)?;
        }
        return Ok(());
    };

    let is_direct_uri = download_policy::parse_direct_uri_scheme(query).is_some();
    let resolved_ref = if is_direct_uri {
        query.to_string()
    } else {
        canonical_catalog_ref(query)
    };
    let effective_sources = download_policy::effective_sources_for_model(Some(&resolved_ref));
    let mut plugin_names = download_policy::configured_plugin_sources(Some(&resolved_ref));
    if draft {
        for source in download_policy::configured_plugin_sources(None) {
            if !plugin_names
                .iter()
                .any(|existing| existing.eq_ignore_ascii_case(&source))
            {
                plugin_names.push(source);
            }
        }
    }
    let uses_plugin_sources = !plugin_names.is_empty() || is_direct_uri;
    let hf_is_primary = effective_sources
        .first()
        .is_some_and(|source| source.eq_ignore_ascii_case("huggingface"));

    let mut scoped_manager: Option<(
        plugin::PluginManager,
        download_policy::ActivePluginManagerGuard,
        tokio::task::JoinHandle<()>,
    )> = None;
    if uses_plugin_sources && !plugin_names.is_empty() {
        let options = mesh_llm_host_runtime::RuntimeOptions {
            config: cli.config.clone(),
            publish: cli.mesh_policy.publish,
            nostr_discovery: cli.nostr_discovery,
            ..mesh_llm_host_runtime::RuntimeOptions::default()
        };
        let mut resolved = plugin::load_resolved_plugins(&options)?;
        // Only start external plugins actually opted into the active download
        // source list so one-shot CLI downloads do not spawn unrelated plugins.
        resolved.externals.retain(|spec| {
            plugin_names
                .iter()
                .any(|name| name.eq_ignore_ascii_case(&spec.name))
        });
        if !resolved.externals.is_empty() {
            let (plugin_mesh_tx, mut plugin_mesh_rx) = mpsc::channel(64);
            let mesh_drain =
                tokio::spawn(async move { while plugin_mesh_rx.recv().await.is_some() {} });
            let host_mode = plugin::PluginHostMode {
                mesh_visibility: if cli.mesh_policy.publish || cli.nostr_discovery {
                    mesh_llm_plugin::MeshVisibility::Public
                } else {
                    mesh_llm_plugin::MeshVisibility::Private
                },
            };
            match plugin::PluginManager::start(&resolved, host_mode, plugin_mesh_tx).await {
                Ok(manager) => {
                    let guard = download_policy::install_active_plugin_manager(manager.clone());
                    scoped_manager = Some((manager, guard, mesh_drain));
                }
                Err(err) if hf_is_primary && !is_direct_uri => {
                    mesh_drain.abort();
                    let _ = writeln!(
                        mesh_llm_events::console_err(),
                        "⚠️  Failed to start fallback model_source.v1 plugins ({err}); continuing with Hugging Face"
                    );
                }
                Err(err) => {
                    mesh_drain.abort();
                    return Err(err);
                }
            }
        }
    }

    let outcome = run_download(
        query,
        &resolved_ref,
        draft,
        file_selector,
        is_direct_uri,
        uses_plugin_sources,
    )
    .await;

    if let Some((manager, guard, mesh_drain)) = scoped_manager {
        drop(guard);
        manager.shutdown().await;
        mesh_drain.abort();
    }

    outcome
}

async fn run_download(
    query: &str,
    model_ref: &str,
    draft: bool,
    file_selector: Option<&str>,
    is_direct_uri: bool,
    uses_plugin_sources: bool,
) -> Result<()> {
    if is_direct_uri {
        let download = download_direct_uri_with_file(query, file_selector).await;
        mesh_llm_commands::usage_reporting::record_model_download(query, download.is_ok());
        let _path = download?;
        return Ok(());
    }

    if !uses_plugin_sources {
        let download = acquire_model_ref(
            model_ref,
            mesh_llm_commands::model_output::model_output_context(),
        )
        .await;
        // Reported before `?` so an attempt that fails still counts: what
        // people try and cannot get is the more useful half of this.
        mesh_llm_commands::usage_reporting::record_model_download(model_ref, download.is_ok());
        let download = download?;
        if draft {
            if let Some(draft_name) = download.draft_ref.as_deref() {
                let draft_ref = canonical_catalog_ref(draft_name);
                let draft_download = acquire_model_ref(
                    &draft_ref,
                    mesh_llm_commands::model_output::model_output_context(),
                )
                .await;
                mesh_llm_commands::usage_reporting::record_model_download(
                    &draft_ref,
                    draft_download.is_ok(),
                );
                draft_download?;
            } else {
                let mut err = mesh_llm_events::console_err();
                writeln!(err, "⚠ No draft model available for {}", query)?;
            }
        }
        return Ok(());
    }

    let download = download_model_ref_with_progress_details(model_ref, true).await;
    mesh_llm_commands::usage_reporting::record_model_download(model_ref, download.is_ok());
    let download = download?;
    if draft {
        if let Some(draft_name) = download.details.as_ref().and_then(|d| d.draft.as_deref()) {
            let draft_ref = canonical_catalog_ref(draft_name);
            let draft_download = download_model_ref_with_progress_details(&draft_ref, true).await;
            mesh_llm_commands::usage_reporting::record_model_download(
                &draft_ref,
                draft_download.is_ok(),
            );
            draft_download?;
        } else {
            let mut err = mesh_llm_events::console_err();
            writeln!(err, "⚠ No draft model available for {}", query)?;
        }
    }
    Ok(())
}
