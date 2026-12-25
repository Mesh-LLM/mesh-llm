//! The background node a launcher starts when nothing serves its port.
//!
//! The launcher runs `mesh-llm client --auto` as a child process. The child
//! joins the mesh the user asked for: the top-level joining flags
//! (`--mesh-discovery-mode`, `--join`, `--join-file`) and `--config` are passed
//! on to it.
use std::ffi::OsString;
use std::io::Write;
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::Duration;

use super::ModelInventory;
use anyhow::{Context, Result, bail};
use mesh_llm_cli::JoiningOptions;

/// The launcher's top-level flags that also apply to the node it starts.
#[derive(Clone, Copy)]
pub struct BackgroundNodeOptions<'a> {
    pub joining: &'a JoiningOptions,
    pub config: Option<&'a Path>,
}

/// Start the background node with [`client_args`].
///
/// Its output is discarded, so a config it would refuse is reported here.
pub(super) fn spawn(
    port: u16,
    console_port: Option<u16>,
    options: BackgroundNodeOptions<'_>,
) -> Result<Child> {
    mesh_llm_config::ensure_explicit_config_exists(options.config)?;
    mesh_llm_config::load_config(options.config)?;
    let exe = std::env::current_exe().unwrap_or_else(|_| "mesh-llm".into());
    Command::new(&exe)
        .args(client_args(port, console_port, options))
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("Failed to start mesh-llm node")
}

/// Look at `models_url` until it lists models, 40 times at most.
///
/// Fails early when `node`, the one this launcher started, has stopped and
/// nothing else answers. Another node can answer: when two launchers start at
/// the same time, the second node finds its port taken and stops.
pub(super) async fn wait_for_models(
    client: &reqwest::Client,
    models_url: &str,
    mut node: Option<&mut Child>,
    poll_interval: Duration,
) -> Result<ModelInventory> {
    let mut stopped: Option<ExitStatus> = None;
    for attempt in 1..=40 {
        match client.get(models_url).send().await {
            Ok(response) => {
                if let Ok(body) = response.json::<serde_json::Value>().await {
                    let models = ModelInventory::from_response(&body);
                    if !models.names.is_empty() {
                        return Ok(models);
                    }
                }
            }
            Err(_) => {
                if let Some(status) = stopped {
                    bail!(
                        "the mesh-llm node started in the background has stopped ({status}).\n\
                         Run `mesh-llm client --auto` with the same options to see why."
                    );
                }
            }
        }
        if let Some(node) = node.as_deref_mut() {
            stopped = node.try_wait()?;
        }
        tokio::time::sleep(poll_interval).await;
        if attempt % 5 == 0 {
            writeln!(
                mesh_llm_events::console_err(),
                "⏳ Waiting for mesh/models... ({:.0}s)",
                (poll_interval * attempt).as_secs_f64()
            )?;
        }
    }
    Ok(ModelInventory::default())
}

/// Arguments for the `mesh-llm client` child.
///
/// The discovery mode is always passed, so the child never falls back to its
/// own default. `--auto` stays next to a join token: with a token configured,
/// the runtime skips discovery and joins with the token.
pub(super) fn client_args(
    port: u16,
    console_port: Option<u16>,
    options: BackgroundNodeOptions<'_>,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = vec![
        "client".into(),
        "--auto".into(),
        "--port".into(),
        port.to_string().into(),
    ];
    if let Some(console_port) = console_port {
        args.push("--console".into());
        args.push(console_port.to_string().into());
    }
    if let Some(config) = options.config {
        args.push("--config".into());
        args.push(config.into());
    }
    let joining = options.joining;
    args.push("--mesh-discovery-mode".into());
    args.push(joining.mesh_discovery_mode.as_str().into());
    for token in &joining.join {
        args.push("--join".into());
        args.push(token.into());
    }
    for path in &joining.join_file {
        args.push("--join-file".into());
        args.push(path.into());
    }
    args
}

#[cfg(test)]
mod tests;
