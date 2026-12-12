//! Mesh console wiring for Skippy's model-command contract.
//!
//! When `mesh-llm models download <ref>` runs with non-Hugging-Face sources
//! configured in `[downloads].sources` (or `--download-source`), or with a
//! direct plugin URI (`s3://...`, `oci://...`, `nas://...`, `bt://...`, etc.),
//! we spin up the configured `model_source.v1` plugin(s) and route through the
//! host-runtime source chain so `mesh-llm models download` and `mesh-llm
//! download` honor the exact same policy.

use std::io::Write;

use anyhow::Result;
use mesh_llm_cli::Cli;
use mesh_llm_cli::models::ModelsCommand;
use mesh_llm_host_runtime::command_support::models::{
    download_direct_uri_with_file, download_model_ref_with_progress_details,
    download_model_ref_with_progress_details_direct, download_policy,
};
use mesh_llm_host_runtime::command_support::plugin;
use skippy_commands::models::lifecycle::canonical_catalog_ref;
use tokio::sync::mpsc;

pub async fn dispatch_models_command(cli: &Cli, command: &ModelsCommand) -> Result<()> {
    if let ModelsCommand::Download {
        model,
        draft,
        direct,
        json,
    } = command
    {
        if let Some(source) = cli.download_source.as_deref() {
            download_policy::validate_cli_download_source(source)?;
        }
        let config = plugin::load_config(cli.config.as_deref())?;
        download_policy::configure_download_policy(&config, cli.download_source.as_deref());
        let is_direct_uri = download_policy::parse_direct_uri_scheme(model).is_some();
        let resolved_ref = if is_direct_uri {
            model.clone()
        } else {
            canonical_catalog_ref(model)
        };
        let mut plugin_names = download_policy::configured_plugin_sources(Some(&resolved_ref));
        if *draft {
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
        let hf_is_primary = download_policy::effective_sources_for_model(Some(&resolved_ref))
            .first()
            .is_some_and(|source| source.eq_ignore_ascii_case("huggingface"));
        if uses_plugin_sources {
            return run_models_download_with_plugins(
                cli,
                ModelsDownloadPluginArgs {
                    raw_model: model,
                    model_ref: &resolved_ref,
                    draft: *draft,
                    direct: *direct,
                    json: *json,
                    is_direct_uri,
                    hf_is_primary,
                    plugin_names,
                },
            )
            .await;
        }
    }

    skippy_commands::models::run(
        command,
        mesh_llm_commands::model_output::model_output_context(),
    )
    .await
}

struct ModelsDownloadPluginArgs<'a> {
    raw_model: &'a str,
    model_ref: &'a str,
    draft: bool,
    direct: bool,
    json: bool,
    is_direct_uri: bool,
    hf_is_primary: bool,
    plugin_names: Vec<String>,
}

async fn run_models_download_with_plugins(
    cli: &Cli,
    args: ModelsDownloadPluginArgs<'_>,
) -> Result<()> {
    let ModelsDownloadPluginArgs {
        raw_model,
        model_ref,
        draft,
        direct,
        json,
        is_direct_uri,
        hf_is_primary,
        plugin_names,
    } = args;
    let options = mesh_llm_host_runtime::RuntimeOptions {
        config: cli.config.clone(),
        publish: cli.mesh_policy.publish,
        nostr_discovery: cli.nostr_discovery,
        ..mesh_llm_host_runtime::RuntimeOptions::default()
    };
    let mut resolved = plugin::load_resolved_plugins(&options)?;
    resolved.externals.retain(|spec| {
        plugin_names
            .iter()
            .any(|name| name.eq_ignore_ascii_case(&spec.name))
    });
    let mut scoped_manager: Option<(
        plugin::PluginManager,
        download_policy::ActivePluginManagerGuard,
        tokio::task::JoinHandle<()>,
    )> = None;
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

    let outcome = async {
        if is_direct_uri {
            let primary_path = download_direct_uri_with_file(raw_model, None).await?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "requested_ref": raw_model,
                        "path": primary_path,
                        "type": "gguf",
                        "resolved_ref": raw_model,
                    }))?
                );
            }
            return Ok::<(), anyhow::Error>(());
        }

        let download =
            download_model_ref_with_progress_details_direct(model_ref, !json, direct).await?;
        let mut draft_result: Option<(String, std::path::PathBuf)> = None;
        if draft
            && let Some(draft_name) = download.details.as_ref().and_then(|d| d.draft.as_deref())
        {
            let draft_ref = canonical_catalog_ref(draft_name);
            let draft_download =
                download_model_ref_with_progress_details(&draft_ref, !json).await?;
            draft_result = Some((draft_name.to_string(), draft_download.path));
        }
        if json {
            let kind = download.details.as_ref().map(|d| {
                if d.kind.contains("MLX") {
                    "mlx"
                } else {
                    "gguf"
                }
            });
            let mut payload = serde_json::json!({
                "requested_ref": raw_model,
                "path": download.path,
                "type": kind,
                "resolved_ref": download.details.as_ref().map(|d| d.exact_ref.clone()),
            });
            if download.paths.len() > 1 {
                payload["part_count"] = serde_json::json!(download.paths.len());
                payload["paths"] = serde_json::json!(download.paths);
            }
            if let Some(stats) = download.transfer_stats {
                let elapsed = stats.elapsed.as_secs_f64();
                payload["download"] = serde_json::json!({
                    "bytes": stats.bytes,
                    "elapsed_seconds": elapsed,
                    "bytes_per_second": stats.bytes_per_sec,
                    "avg_bytes_per_second": (elapsed > 0.0)
                        .then(|| (stats.bytes as f64 / elapsed).round() as u64),
                });
            }
            if draft {
                payload["draft"] = match draft_result {
                    Some((name, path)) => serde_json::json!({
                        "name": name,
                        "path": path,
                    }),
                    None => serde_json::Value::Null,
                };
            }
            println!("{}", serde_json::to_string_pretty(&payload)?);
        }
        Ok::<(), anyhow::Error>(())
    }
    .await;

    if let Some((manager, guard, mesh_drain)) = scoped_manager {
        drop(guard);
        manager.shutdown().await;
        mesh_drain.abort();
    }

    outcome
}
