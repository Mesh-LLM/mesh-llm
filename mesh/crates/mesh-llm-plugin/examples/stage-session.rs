//! Test plugin for split inference. Logs requests and approves an absolute
//! ceiling up to STAGE_SESSION_LIMIT. No reservations or payments are made.
use anyhow::Context;
use mesh_llm_plugin::stage_session::{StageSessionDecision, StageSessionEvent, stage_session};
use mesh_llm_plugin::{
    PluginError, PluginMetadata, PluginRuntime, SimplePlugin, plugin_manifest, plugin_server_info,
};
use std::sync::Arc;
use tokio::io::AsyncWriteExt;
use tokio::sync::Mutex;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let path =
        std::env::var("STAGE_SESSION_LOG").context("set STAGE_SESSION_LOG to a JSONL path")?;
    let limit = match std::env::var("STAGE_SESSION_LIMIT") {
        Ok(value) => value
            .parse::<u64>()
            .context("invalid STAGE_SESSION_LIMIT")?,
        Err(std::env::VarError::NotPresent) => u64::MAX,
        Err(error) => return Err(error.into()),
    };
    let mut options = tokio::fs::OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    options.mode(0o600);
    let log = Arc::new(Mutex::new(options.open(path).await?));
    let name = "stage-session";
    let metadata = PluginMetadata::new(
        name,
        "1.0.0",
        plugin_server_info(
            name,
            "1.0.0",
            "Stage session fixture",
            "Approve split inference up to a test limit",
            None::<String>,
        ),
    )
    .with_manifest(plugin_manifest![stage_session()]);
    let plugin = SimplePlugin::new(metadata).with_stage_session(move |event, _context| {
        let log = log.clone();
        Box::pin(async move {
            let mut line = mesh_llm_plugin::json_bytes(&event)?;
            line.push(b'\n');
            let mut file = log.lock().await;
            file.write_all(&line)
                .await
                .map_err(|err| PluginError::internal(err.to_string()))?;
            file.flush()
                .await
                .map_err(|err| PluginError::internal(err.to_string()))?;
            Ok(match event {
                StageSessionEvent::Authorize { work_limit, .. } if work_limit <= limit => {
                    StageSessionDecision::Allow { work_limit }
                }
                StageSessionEvent::Authorize { .. } => StageSessionDecision::Deny,
                StageSessionEvent::Finish { .. } => StageSessionDecision::Recorded,
            })
        })
    });
    PluginRuntime::run(plugin).await
}
