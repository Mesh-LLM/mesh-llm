use std::io::Write;

use anyhow::Result;
use mesh_llm_cli::Cli;
use mesh_llm_host_runtime::command_support::models::download_acquire::{
    DownloadAcquireOptions, DownloadAcquirePlan, prepare_configured_download,
};
use mesh_llm_host_runtime::command_support::models::download_policy;
use mesh_llm_host_runtime::command_support::plugin;
use skippy_commands::models::lifecycle::{
    acquire_model_ref, canonical_catalog_ref, catalog_summaries,
};

pub(crate) async fn dispatch_download_command(
    cli: &Cli,
    name: Option<&str>,
    draft: bool,
    download_source: Option<&str>,
    file_selector: Option<&str>,
) -> Result<()> {
    let Some(query) = name else {
        if let Some(source) = download_source {
            download_policy::validate_cli_download_source(source)?;
        }
        let config = plugin::load_config(cli.config.as_deref())?;
        download_policy::configure_download_policy(&config, download_source);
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

    match prepare_configured_download(DownloadAcquireOptions {
        config_path: cli.config.as_deref(),
        publish: cli.mesh_policy.publish,
        nostr_discovery: cli.nostr_discovery,
        query,
        draft,
        direct: false,
        progress: true,
        download_source,
        file_selector,
    })? {
        DownloadAcquirePlan::Standard { resolved_ref } => {
            let download = acquire_model_ref(
                &resolved_ref,
                mesh_llm_commands::model_output::model_output_context(),
            )
            .await;
            // Reported before `?` so an attempt that fails still counts: what
            // people try and cannot get is the more useful half of this.
            mesh_llm_commands::usage_reporting::record_model_download(
                &resolved_ref,
                download.is_ok(),
            );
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
            Ok(())
        }
        DownloadAcquirePlan::PluginAware(prepared) => {
            let acquired = prepared
                .execute(|model_ref, ok| {
                    mesh_llm_commands::usage_reporting::record_model_download(model_ref, ok);
                })
                .await?;
            if acquired.draft_missing {
                let mut err = mesh_llm_events::console_err();
                writeln!(err, "⚠ No draft model available for {}", query)?;
            }
            Ok(())
        }
    }
}
