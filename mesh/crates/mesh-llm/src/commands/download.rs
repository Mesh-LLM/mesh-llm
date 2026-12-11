use std::io::Write;
use std::path::Path;

use anyhow::{Result, bail};
use mesh_llm_cli::DownloadSourceArg;
use mesh_llm_host_runtime::models::{
    DownloadSourceOverride, active_downloads_config, download_direct_torrent_ref,
    download_model_ref_with_source, is_direct_torrent_input,
};
use skippy_commands::models::lifecycle::{
    acquire_model_ref, canonical_catalog_ref, catalog_summaries,
};

enum DownloadTarget<'a> {
    ListCatalog,
    DirectTorrent {
        input: String,
        file: Option<&'a str>,
    },
    ModelRef {
        query: &'a str,
        draft: bool,
    },
}

fn resolve_download_target<'a>(
    name: Option<&'a str>,
    draft: bool,
    source_override: DownloadSourceOverride,
    torrent: Option<&'a Path>,
    file: Option<&'a str>,
) -> Result<DownloadTarget<'a>> {
    if let Some(torrent_path) = torrent {
        if source_override == DownloadSourceOverride::Huggingface {
            bail!("--torrent cannot be combined with --download-source huggingface");
        }
        return Ok(DownloadTarget::DirectTorrent {
            input: torrent_path.to_string_lossy().into_owned(),
            file,
        });
    }

    let is_direct_uri = name.is_some_and(is_direct_torrent_input);
    if file.is_some() && !is_direct_uri {
        bail!("--file is only valid with --torrent or a direct BitTorrent URI (bt:// or magnet:?)");
    }

    match name {
        Some(query) if is_direct_uri => {
            if source_override == DownloadSourceOverride::Huggingface {
                bail!(
                    "Direct BitTorrent URIs cannot be combined with --download-source huggingface"
                );
            }
            if draft {
                bail!("--draft is not supported with direct BitTorrent URIs");
            }
            Ok(DownloadTarget::DirectTorrent {
                input: query.to_string(),
                file,
            })
        }
        Some(query) => Ok(DownloadTarget::ModelRef { query, draft }),
        None => Ok(DownloadTarget::ListCatalog),
    }
}

pub(crate) async fn dispatch_download_command(
    name: Option<&str>,
    draft: bool,
    download_source: Option<DownloadSourceArg>,
    torrent: Option<&Path>,
    file: Option<&str>,
) -> Result<()> {
    let source_override = crate::map_download_source(download_source);
    let target = resolve_download_target(name, draft, source_override, torrent, file)?;

    match target {
        DownloadTarget::DirectTorrent { input, file } => {
            let config = active_downloads_config();
            let download =
                download_direct_torrent_ref(&input, file, &config, source_override, true).await?;
            let mut err = mesh_llm_events::console_err();
            writeln!(
                err,
                "✓ Downloaded via BitTorrent: {}",
                download.path.display()
            )?;
        }
        DownloadTarget::ModelRef { query, draft }
            if should_use_host_source_pipeline(source_override) =>
        {
            download_via_host_source_pipeline(query, draft, source_override).await?;
        }
        DownloadTarget::ModelRef { query, draft } => {
            download_via_skippy_lifecycle(query, draft).await?;
        }
        DownloadTarget::ListCatalog => {
            let models = catalog_summaries()?;
            let mut err = mesh_llm_events::console_err();
            writeln!(err, "Available models:")?;
            writeln!(err)?;
            for model in models {
                let size = model.size.as_deref().unwrap_or("?");
                let description = model.description.as_deref().unwrap_or("");
                writeln!(err, "  {:40} {:>6}  {}", model.name, size, description)?;
            }
        }
    }
    Ok(())
}

async fn download_via_host_source_pipeline(
    query: &str,
    draft: bool,
    source_override: DownloadSourceOverride,
) -> Result<()> {
    let model_ref = canonical_catalog_ref(query);
    let download = download_model_ref_with_source(&model_ref, true, source_override).await;
    mesh_llm_commands::usage_reporting::record_model_download(&model_ref, download.is_ok());
    let download = download?;
    let mut err = mesh_llm_events::console_err();
    writeln!(err, "✓ Model ready: {}", download.path.display())?;
    if draft {
        let draft_ref = download
            .details
            .as_ref()
            .and_then(|details| details.draft.as_deref());
        if let Some(draft_name) = draft_ref {
            let draft_ref = canonical_catalog_ref(draft_name);
            let draft_download =
                download_model_ref_with_source(&draft_ref, true, source_override).await;
            mesh_llm_commands::usage_reporting::record_model_download(
                &draft_ref,
                draft_download.is_ok(),
            );
            draft_download?;
        } else {
            writeln!(err, "⚠ No draft model available for {query}")?;
        }
    }
    Ok(())
}

async fn download_via_skippy_lifecycle(query: &str, draft: bool) -> Result<()> {
    let model_ref = canonical_catalog_ref(query);
    let download = acquire_model_ref(
        &model_ref,
        mesh_llm_commands::model_output::model_output_context(),
    )
    .await;
    // Reported before `?` so an attempt that fails still counts: what
    // people try and cannot get is the more useful half of this.
    mesh_llm_commands::usage_reporting::record_model_download(&model_ref, download.is_ok());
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
            writeln!(err, "⚠ No draft model available for {query}")?;
        }
    }
    Ok(())
}

fn should_use_host_source_pipeline(source_override: DownloadSourceOverride) -> bool {
    match source_override {
        DownloadSourceOverride::Bittorrent => true,
        DownloadSourceOverride::Huggingface => false,
        DownloadSourceOverride::Auto => active_downloads_config().bittorrent_enabled(),
    }
}
