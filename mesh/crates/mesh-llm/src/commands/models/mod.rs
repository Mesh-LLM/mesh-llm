//! Mesh console wiring for Skippy's model-command contract.
//!
//! Delegates plugin-aware `mesh-llm models download <ref>` requests to
//! [`mesh_llm_host_runtime::command_support::models::download_acquire`] so
//! `mesh-llm models download` and `mesh-llm download` share one acquisition
//! path and offline-cache check.

use anyhow::Result;
use mesh_llm_cli::Cli;
use mesh_llm_cli::models::ModelsCommand;
use mesh_llm_host_runtime::command_support::models::download_acquire::{
    DownloadAcquireOptions, DownloadAcquirePlan, prepare_configured_download,
};

pub async fn dispatch_models_command(cli: &Cli, command: &ModelsCommand) -> Result<()> {
    if let ModelsCommand::Download {
        model,
        draft,
        direct,
        json,
    } = command
        && let DownloadAcquirePlan::PluginAware(prepared) =
            prepare_configured_download(DownloadAcquireOptions {
                config_path: cli.config.as_deref(),
                publish: cli.mesh_policy.publish,
                nostr_discovery: cli.nostr_discovery,
                query: model,
                draft: *draft,
                direct: *direct,
                progress: !*json,
                download_source: cli.download_source.as_deref(),
                file_selector: None,
            })?
    {
        let acquired = prepared.execute(|_, _| {}).await?;
        if *json {
            let (kind, resolved_ref) = if acquired.is_direct_uri {
                (Some("gguf"), Some(model.clone()))
            } else {
                let kind = acquired.download.details.as_ref().map(|d| {
                    if d.kind.contains("MLX") {
                        "mlx"
                    } else {
                        "gguf"
                    }
                });
                let resolved_ref = acquired
                    .download
                    .details
                    .as_ref()
                    .map(|d| d.exact_ref.clone());
                (kind, resolved_ref)
            };
            let payload = format_download_json(
                model,
                kind,
                resolved_ref,
                &acquired.download,
                *draft && !acquired.is_direct_uri,
                acquired.draft_result,
            );
            println!("{}", serde_json::to_string_pretty(&payload)?);
        }
        return Ok(());
    }

    skippy_commands::models::run(
        command,
        mesh_llm_commands::model_output::model_output_context(),
    )
    .await
}

fn format_download_json(
    requested_ref: &str,
    kind: Option<&str>,
    resolved_ref: Option<String>,
    download: &mesh_llm_host_runtime::models::ModelDownload,
    include_draft: bool,
    draft_result: Option<(String, std::path::PathBuf)>,
) -> serde_json::Value {
    let mut payload = serde_json::json!({
        "requested_ref": requested_ref,
        "path": download.path,
        "type": kind,
        "resolved_ref": resolved_ref,
    });
    if download.paths.len() > 1 {
        payload["part_count"] = serde_json::json!(download.paths.len());
        payload["paths"] = serde_json::json!(download.paths);
    }
    if let Some(stats) = &download.transfer_stats {
        let elapsed = stats.elapsed.as_secs_f64();
        payload["download"] = serde_json::json!({
            "bytes": stats.bytes,
            "elapsed_seconds": elapsed,
            "bytes_per_second": stats.bytes_per_sec,
            "avg_bytes_per_second": (elapsed > 0.0)
                .then(|| (stats.bytes as f64 / elapsed).round() as u64),
        });
    }
    if include_draft {
        payload["draft"] = match draft_result {
            Some((name, path)) => serde_json::json!({
                "name": name,
                "path": path,
            }),
            None => serde_json::Value::Null,
        };
    }
    payload
}
