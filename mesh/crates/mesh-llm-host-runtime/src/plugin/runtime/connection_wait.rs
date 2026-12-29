//! Waiting for a launched plugin to connect, for no longer than its process
//! can still do so.

use std::future::Future;

use anyhow::{Context, Result, bail};
use process_wrap::tokio::ChildWrapper;

/// `connection`, or an error as soon as the plugin's process ends with a
/// failure. A process that ends with success may be a launcher that handed
/// over to the real plugin, so the wait for the connection goes on.
pub(super) async fn connection_or_exit<T>(
    plugin_name: &str,
    connection: impl Future<Output = Result<T>>,
    child: &mut dyn ChildWrapper,
) -> Result<T> {
    tokio::pin!(connection);
    tokio::select! {
        // A plugin that connected is judged by what it says next, even when
        // its process has ended since.
        biased;
        connected = &mut connection => return connected,
        exit = child.wait() => {
            let status = exit
                .with_context(|| format!("Cannot watch the process of plugin '{plugin_name}'"))?;
            if !status.success() {
                // On Windows this prints a crash code in hexadecimal, the form
                // it is documented under (0xc0000135: a DLL is missing).
                bail!("Plugin '{plugin_name}' exited before it connected ({status})");
            }
        }
    }
    connection.await
}

#[cfg(test)]
mod tests {
    use super::super::tests::{exiting_test_command, plugin_for_spec};
    use super::*;
    use crate::plugin::in_process_builtin_spec;
    use std::time::Duration;

    async fn failure_of(code: i32) -> String {
        let mut child = exiting_test_command(code)
            .spawn()
            .expect("start a process that ends at once");
        let never = std::future::pending::<Result<()>>();
        tokio::time::timeout(
            Duration::from_secs(60),
            connection_or_exit("demo", never, &mut child),
        )
        .await
        .expect("a failed process ends the wait")
        .expect_err("nothing connected")
        .to_string()
    }

    #[tokio::test]
    async fn a_process_that_fails_ends_the_wait_with_its_code() {
        let error = failure_of(3).await;
        assert!(
            error.starts_with("Plugin 'demo' exited before it connected ("),
            "{error}"
        );
        assert!(error.ends_with(": 3)"), "{error}");
    }

    /// The node may be long up when a plugin starts: on its first use, or again
    /// after a crash. Its status says why that failed, as at node start.
    #[tokio::test]
    async fn a_plugin_that_dies_after_node_start_says_why_in_its_status() {
        let command = exiting_test_command(3);
        let command = command.as_std();
        let mut spec = in_process_builtin_spec("dies-later");
        spec.command = command.get_program().to_string_lossy().into_owned();
        spec.args = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        spec.startup.connect_timeout = Duration::from_secs(60);
        let plugin = plugin_for_spec(spec);

        for start in ["first use", "next supervisor round"] {
            let started = match start {
                "first use" => plugin.ensure_running().await,
                _ => plugin.supervise().await,
            };
            let error = started.expect_err("the process ends before it connects");
            let summary = plugin.summary().await;
            assert_eq!(summary.status, "restarting", "{start}");
            assert_eq!(summary.pid, None, "{start}");
            assert_eq!(summary.error, Some(format!("{error:#}")), "{start}");
            assert!(format!("{error:#}").ends_with(": 3)"), "{start}: {error:#}");
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn a_windows_crash_code_is_shown_in_hexadecimal() {
        // STATUS_DLL_NOT_FOUND, as the signed number `exit` takes.
        let error = failure_of(0xC000_0135_u32 as i32).await;
        assert!(error.contains("0xc0000135"), "{error}");
    }

    #[tokio::test]
    async fn a_launcher_that_ends_with_success_leaves_the_wait_open() {
        let mut child = exiting_test_command(0)
            .spawn()
            .expect("start a process that ends at once");
        child.wait().await.expect("the launcher ends");
        // The plugin it handed over to connects a moment later.
        let connection = async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            Ok("connected")
        };
        assert_eq!(
            connection_or_exit("demo", connection, &mut child)
                .await
                .unwrap(),
            "connected"
        );
        // Its process ID may belong to another process by now, so nothing may
        // be compared with it.
        assert_eq!(child.id(), None);
    }
}
