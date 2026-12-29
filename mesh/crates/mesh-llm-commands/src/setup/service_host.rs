//! `mesh-llm service-host`: what the Windows background service runs.
//!
//! The scheduled task starts it under `conhost.exe --headless`. Ending the task
//! terminates only that console host, and Windows leaves the processes it
//! hosted running, so the service host watches its parent and exits once it
//! has gone; a kill-on-close job object then takes `mesh-llm serve` down with
//! it. The node's stdout and stderr go to a log file, and a failed node is
//! restarted with an exponential backoff, up to a fixed number of restarts. A
//! node that exits to update itself is followed through its update script,
//! which runs the new version.

use std::path::PathBuf;

/// The service host's process id and start time, written beside its log so
/// `uninstall` can stop a host that outlived its task. Only the Windows
/// service host writes it.
#[cfg(any(windows, test))]
pub(crate) fn render_service_host_record(pid: u32, started_at_unix: i64) -> String {
    format!("{pid} {started_at_unix}\n")
}

pub(crate) fn parse_service_host_record(record: &str) -> Option<(u32, i64)> {
    let mut fields = record.split_whitespace();
    let pid = fields.next()?.parse().ok()?;
    let started_at_unix = fields.next()?.parse().ok()?;
    fields.next().is_none().then_some((pid, started_at_unix))
}

/// The runtime root that the service host's node uses, for `mesh-llm stop`,
/// under the host's id and start time so that a record an earlier host left
/// is never read as this one's. It has a file of its own: releases before it
/// read `service-host.pid` as exactly two fields.
///
/// The node runs in `working_dir`, so a relative root is resolved from there,
/// not from wherever `stop` runs. `None` for a root that is not Unicode. The
/// closing newline tells a whole record from one read while it was written.
#[cfg(any(windows, test))]
pub(crate) fn render_service_root_record(
    pid: u32,
    started_at_unix: i64,
    root: &std::path::Path,
    working_dir: &std::path::Path,
) -> Option<String> {
    let root = working_dir.join(root);
    Some(format!("{pid} {started_at_unix}\n{}\n", root.to_str()?))
}

/// The host id, start time and runtime root of a root record; `None` for
/// anything else, including a root that is not absolute.
pub(crate) fn parse_service_root_record(record: &str) -> Option<(u32, i64, PathBuf)> {
    let (host, root) = record.strip_suffix('\n')?.split_once('\n')?;
    let (pid, started_at_unix) = parse_service_host_record(host)?;
    let root = PathBuf::from(root);
    root.is_absolute().then_some((pid, started_at_unix, root))
}

/// Entry point of the hidden `mesh-llm service-host` subcommand. `runtime_root`
/// gives the root of a child process from the variables added to this
/// process's environment for it.
pub fn run_service_host(
    runtime_root: fn(&[(String, String)]) -> anyhow::Result<PathBuf>,
) -> anyhow::Result<()> {
    #[cfg(windows)]
    {
        super::service_host_windows::run(runtime_root)
    }
    #[cfg(not(windows))]
    {
        let _ = runtime_root;
        anyhow::bail!("`mesh-llm service-host` only runs under the Windows background service")
    }
}
