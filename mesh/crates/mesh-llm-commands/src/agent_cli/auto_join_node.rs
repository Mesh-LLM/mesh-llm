//! The background node a launcher starts when nothing serves its port.
//!
//! The launcher runs `mesh-llm client --auto` as a child process. The child
//! joins the mesh the user asked for: the top-level joining flags
//! (`--mesh-discovery-mode`, `--discover`, `--join`, `--join-file`) and
//! `--config` are passed on to it.
use std::ffi::OsString;
use std::io::Write;
use std::net::Ipv4Addr;
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::Duration;

use super::ModelInventory;
use anyhow::{Context, Result, bail};
use mesh_llm_cli::{JoiningOptions, MeshDiscoveryMode};
use tokio::net::TcpStream;

/// The launcher's top-level flags that also apply to the node it starts.
#[derive(Clone, Copy)]
pub struct BackgroundNodeOptions<'a> {
    pub joining: &'a JoiningOptions,
    pub config: Option<&'a Path>,
}

impl BackgroundNodeOptions<'_> {
    /// The given flags that a node which already runs does not take over. The
    /// default discovery mode looks the same whether it was given or not.
    pub(super) fn flags_for_a_new_node(&self) -> Vec<&'static str> {
        [
            ("--config", self.config.is_some()),
            ("--join", !self.joining.join.is_empty()),
            ("--join-file", !self.joining.join_file.is_empty()),
            (
                "--mesh-discovery-mode",
                self.joining.mesh_discovery_mode != MeshDiscoveryMode::Nostr,
            ),
            ("--discover", self.joining.discover.is_some()),
        ]
        .into_iter()
        .filter_map(|(flag, given)| given.then_some(flag))
        .collect()
    }
}

/// How long the node a launcher starts has to live.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum NodeLifetime {
    /// As long as the agent that runs in this terminal.
    Terminal,
    /// Past the launcher, for an agent with a window of its own.
    BeyondTerminal,
}

/// Start the background node with [`client_args`].
///
/// Windows ends the programs of a console when its window closes. A node that
/// lives beyond the terminal gets a console of its own there, without a window.
///
/// Its output is discarded, so a config it would refuse is reported here. Only
/// the node itself checks the settings of a plugin against the plugin's schema.
pub(super) fn spawn(
    port: u16,
    console_port: Option<u16>,
    options: BackgroundNodeOptions<'_>,
    lifetime: NodeLifetime,
) -> Result<Child> {
    mesh_llm_config::ensure_explicit_config_exists(options.config)?;
    mesh_llm_config::load_config(options.config)?;
    let exe = std::env::current_exe().unwrap_or_else(|_| "mesh-llm".into());
    let mut node = Command::new(&exe);
    node.args(client_args(port, console_port, options))
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if lifetime == NodeLifetime::BeyondTerminal {
        #[cfg(windows)]
        std::os::windows::process::CommandExt::creation_flags(&mut node, 0x0800_0000); // CREATE_NO_WINDOW
    }
    node.spawn().context("Failed to start mesh-llm node")
}

/// The console port of a node that is started without `--console`.
const DEFAULT_CONSOLE_PORT: u16 = 3131;

/// How often [`wait_for_models`] looks before it gives up.
const MAX_POLLS: u32 = 40;

/// How many looks in a row must find no other node before the one that stopped
/// is reported. A node holds no port in its first moments, and one started with
/// another `--console` cannot be recognised until its API answers.
const LOOKS_WITHOUT_A_NODE: u32 = 3;

/// Look at `models_url` until it lists models, [`MAX_POLLS`] times at most.
///
/// Fails early when `node`, the one this launcher started, has stopped and no
/// other one answers or starts. When two launchers start at the same time, the
/// second node finds a port taken and stops, and the first one answers later.
pub(super) async fn wait_for_models(
    client: &reqwest::Client,
    models_url: &str,
    console_port: Option<u16>,
    mut node: Option<&mut Child>,
    poll_interval: Duration,
) -> Result<ModelInventory> {
    let mut stopped: Option<ExitStatus> = None;
    let mut looks_without_a_node = 0;
    for attempt in 1..=MAX_POLLS {
        match client.get(models_url).send().await {
            Ok(response) => {
                looks_without_a_node = 0;
                if let Ok(body) = response.json::<serde_json::Value>().await {
                    let models = ModelInventory::from_response(&body);
                    if !models.names.is_empty() {
                        return Ok(models);
                    }
                }
            }
            Err(_) => {
                if let Some(status) = stopped {
                    looks_without_a_node = if another_node_starts(console_port).await {
                        0
                    } else {
                        looks_without_a_node + 1
                    };
                    if attempt == MAX_POLLS || looks_without_a_node == LOOKS_WITHOUT_A_NODE {
                        bail!(
                            "the mesh-llm node started in the background has stopped ({status}).\n\
                             Run `mesh-llm client --auto` with the same options to see why."
                        );
                    }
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

/// Whether something holds the console port of the node that stopped. A node
/// takes that port first, and its API port only once it is ready.
async fn another_node_starts(console_port: Option<u16>) -> bool {
    let port = console_port.unwrap_or(DEFAULT_CONSOLE_PORT);
    TcpStream::connect((Ipv4Addr::LOCALHOST, port))
        .await
        .is_ok()
}

/// Arguments for the `mesh-llm client` child.
///
/// The discovery mode is always passed, so the child never falls back to its
/// own default. `--auto` stays next to a join token: with a token configured,
/// the runtime skips discovery and joins with the token. It stays next to
/// `--discover=<name>` too: the name then picks the mesh the child joins.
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
    // `--discover` takes its mesh name only after `=`.
    match joining.discover.as_deref() {
        Some("") => args.push("--discover".into()),
        Some(name) => args.push(format!("--discover={name}").into()),
        None => {}
    }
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
