//! The background node a launcher starts when nothing serves its port.
//!
//! The launcher runs `mesh-llm client --auto` as a child process. The child
//! joins the mesh the user asked for: the top-level joining flags
//! (`--mesh-discovery-mode`, `--join`, `--join-file`) and `--config` are passed
//! on to it.
use std::ffi::OsString;
use std::path::Path;
use std::process::{Child, Command, Stdio};

use anyhow::{Context, Result};
use mesh_llm_cli::JoiningOptions;

/// The launcher's top-level flags that also apply to the node it starts.
#[derive(Clone, Copy)]
pub struct BackgroundNodeOptions<'a> {
    pub joining: &'a JoiningOptions,
    pub config: Option<&'a Path>,
}

/// Start the background node with [`client_args`].
pub(super) fn spawn(
    port: u16,
    console_port: Option<u16>,
    options: BackgroundNodeOptions<'_>,
) -> Result<Child> {
    let exe = std::env::current_exe().unwrap_or_else(|_| "mesh-llm".into());
    Command::new(&exe)
        .args(client_args(port, console_port, options))
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("Failed to start mesh-llm node")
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
