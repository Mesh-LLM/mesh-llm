use crate::InstalledPluginManifestMetadata;
use std::io::{ErrorKind, Read};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const PACKAGE_MANIFEST_TIMEOUT: Duration = Duration::from_secs(5);
const PACKAGE_MANIFEST_MAX_BYTES: usize = 1024 * 1024;
const PACKAGE_MANIFEST_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Queries a configured `command` plugin for its package manifest via
/// `--print-package-manifest`.
///
/// Returns `None` when the command is empty, cannot be executed, times out,
/// exits non-zero, exceeds 1 MiB on stdout, or does not emit valid
/// [`InstalledPluginManifestMetadata`] JSON.
pub fn load_package_manifest_from_command(
    command: &str,
) -> Option<InstalledPluginManifestMetadata> {
    load_package_manifest_from_command_with_timeout(command, PACKAGE_MANIFEST_TIMEOUT)
}

fn load_package_manifest_from_command_with_timeout(
    command: &str,
    timeout: Duration,
) -> Option<InstalledPluginManifestMetadata> {
    let command = command.trim();
    if command.is_empty() {
        return None;
    }

    let deadline = Instant::now() + timeout;
    let mut child = spawn_manifest_command(command, deadline)?;
    let stdout = child.stdout.take()?;

    let (tx, rx) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let read_ok = stdout
            .take((PACKAGE_MANIFEST_MAX_BYTES + 1) as u64)
            .read_to_end(&mut buf)
            .is_ok();
        let _ = tx.send(if read_ok && buf.len() <= PACKAGE_MANIFEST_MAX_BYTES {
            Some(buf)
        } else {
            None
        });
    });

    // Wait for stdout EOF (or oversized/timeout) BEFORE reaping `child`, so on
    // timeout `child` is still unreaped and `kill_manifest_process` can safely
    // signal the entire process group without PID/PGID reuse.
    let remaining = deadline.saturating_duration_since(Instant::now());
    let Some(bytes) = rx.recv_timeout(remaining).ok().flatten() else {
        kill_manifest_process(&mut child);
        return None;
    };

    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    kill_manifest_process(&mut child);
                    break None;
                }
                std::thread::sleep(PACKAGE_MANIFEST_POLL_INTERVAL);
            }
            Err(_) => {
                kill_manifest_process(&mut child);
                break None;
            }
        }
    }?;

    if !status.success() {
        return None;
    }

    serde_json::from_slice(&bytes).ok()
}

fn spawn_manifest_command(command: &str, deadline: Instant) -> Option<Child> {
    loop {
        let mut cmd = Command::new(command);
        cmd.arg("--print-package-manifest")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }

        match cmd.spawn() {
            Ok(child) => return Some(child),
            Err(err) if err.kind() == ErrorKind::ExecutableFileBusy => {
                if Instant::now() >= deadline {
                    return None;
                }
                std::thread::sleep(PACKAGE_MANIFEST_POLL_INTERVAL);
            }
            Err(_) => return None,
        }
    }
}

fn kill_manifest_process(child: &mut Child) {
    #[cfg(unix)]
    {
        if let Ok(pid) = libc::pid_t::try_from(child.id())
            && pid > 1
        {
            // SAFETY: `pid > 1`, `child` was spawned in its own process group via
            // `process_group(0)`, and has not been reaped yet (`try_wait` has not
            // returned `Ok(Some(_))`), so `-pid` targets only that group.
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::load_package_manifest_from_command;
    use crate::{
        InstalledPluginApplyMode, InstalledPluginConfigSchema, InstalledPluginManifestMetadata,
        InstalledPluginRestartScope, InstalledPluginSettingSchema, InstalledPluginValueKind,
        InstalledPluginValueSchema, InstalledPluginVisibility,
    };

    fn sample_manifest_json() -> String {
        serde_json::to_string(&InstalledPluginManifestMetadata {
            openai_exchange_hook: None,
            operation_bindings: Vec::new(),
            peer_blocks: false,
            config_schema: Some(InstalledPluginConfigSchema {
                plugin_name: "demo".to_string(),
                schema_version: 1,
                allow_unvalidated_config: false,
                settings: vec![InstalledPluginSettingSchema {
                    key: "url".to_string(),
                    value_schema: InstalledPluginValueSchema {
                        kind: InstalledPluginValueKind::Url,
                        enum_values: Vec::new(),
                        items: None,
                        object_properties: Vec::new(),
                        allow_additional_properties: false,
                    },
                    required: true,
                    default_json: None,
                    constraints: Vec::new(),
                    apply_mode: InstalledPluginApplyMode::DynamicValidationOnly,
                    restart_scope: InstalledPluginRestartScope::PluginProcess,
                    visibility: InstalledPluginVisibility::User,
                    description: None,
                    presentation: None,
                    control_behavior: None,
                }],
            }),
            web_ui: None,
        })
        .expect("serialize manifest")
    }

    #[test]
    fn empty_and_missing_commands_return_none() {
        assert!(load_package_manifest_from_command("").is_none());
        assert!(load_package_manifest_from_command("   ").is_none());
        assert!(
            load_package_manifest_from_command("/nonexistent/mesh-llm-plugin-binary").is_none()
        );
    }

    #[cfg(unix)]
    #[test]
    fn loads_manifest_from_executable_and_rejects_invalid_or_oversized_output() {
        use super::PACKAGE_MANIFEST_MAX_BYTES;
        use std::os::unix::fs::PermissionsExt;

        let manifest_json = sample_manifest_json();
        let dir = tempfile::tempdir().expect("tempdir");

        let valid_script = dir.path().join("valid-plugin.sh");
        std::fs::write(
            &valid_script,
            format!(
                "#!/bin/sh\nif [ \"$1\" = \"--print-package-manifest\" ]; then\n  printf '%s' '{}'\n  exit 0\nfi\nexit 1\n",
                manifest_json.replace('\'', "'\\''")
            ),
        )
        .expect("write valid script");
        std::fs::set_permissions(&valid_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod valid script");

        let manifest = load_package_manifest_from_command(valid_script.to_str().unwrap())
            .expect("manifest should load");
        let schema = manifest.config_schema.expect("config schema");
        assert_eq!(schema.plugin_name, "demo");
        assert_eq!(schema.settings.len(), 1);
        assert_eq!(schema.settings[0].key, "url");

        let invalid_script = dir.path().join("invalid-plugin.sh");
        std::fs::write(&invalid_script, "#!/bin/sh\nprintf 'not-json'\n")
            .expect("write invalid script");
        std::fs::set_permissions(&invalid_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod invalid script");
        assert!(load_package_manifest_from_command(invalid_script.to_str().unwrap()).is_none());

        let failing_script = dir.path().join("failing-plugin.sh");
        std::fs::write(&failing_script, "#!/bin/sh\nexit 2\n").expect("write failing script");
        std::fs::set_permissions(&failing_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod failing script");
        assert!(load_package_manifest_from_command(failing_script.to_str().unwrap()).is_none());

        let exact_limit_payload = dir.path().join("exact-limit.json");
        let mut exact_bytes = manifest_json.as_bytes().to_vec();
        exact_bytes.resize(PACKAGE_MANIFEST_MAX_BYTES, b' ');
        std::fs::write(&exact_limit_payload, &exact_bytes).expect("write exact-limit payload");
        let exact_limit_script = dir.path().join("exact-limit-plugin.sh");
        std::fs::write(
            &exact_limit_script,
            format!("#!/bin/sh\ncat {:?}\n", exact_limit_payload.display()),
        )
        .expect("write exact-limit script");
        std::fs::set_permissions(&exact_limit_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod exact-limit script");
        assert!(load_package_manifest_from_command(exact_limit_script.to_str().unwrap()).is_some());

        let oversized_payload = dir.path().join("oversized.json");
        exact_bytes.push(b' ');
        std::fs::write(&oversized_payload, &exact_bytes).expect("write oversized payload");
        let oversized_script = dir.path().join("oversized-plugin.sh");
        std::fs::write(
            &oversized_script,
            format!("#!/bin/sh\ncat {:?}\n", oversized_payload.display()),
        )
        .expect("write oversized script");
        std::fs::set_permissions(&oversized_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod oversized script");
        assert!(load_package_manifest_from_command(oversized_script.to_str().unwrap()).is_none());
    }

    #[cfg(unix)]
    fn is_process_running(pid: libc::pid_t) -> bool {
        // SAFETY: `kill(pid, 0)` only probes process existence without sending a signal.
        if unsafe { libc::kill(pid, 0) } != 0 {
            return false;
        }
        #[cfg(target_os = "linux")]
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat"))
            && let Some((_, rest)) = stat.rsplit_once(") ")
            && rest.starts_with('Z')
        {
            return false;
        }
        true
    }

    #[cfg(unix)]
    #[test]
    fn timeout_kills_grandchild_holding_stdout_within_bound() {
        use super::load_package_manifest_from_command_with_timeout;
        use std::os::unix::fs::PermissionsExt;
        use std::time::{Duration, Instant};

        let dir = tempfile::tempdir().expect("tempdir");
        let hanging_pid_file = dir.path().join("hanging-grandchild.pid");
        let hanging_script = dir.path().join("hanging-plugin.sh");
        std::fs::write(
            &hanging_script,
            format!(
                "#!/bin/sh\nsleep 20 &\necho $! > {:?}\nwait\n",
                hanging_pid_file.display()
            ),
        )
        .expect("write hanging script");
        std::fs::set_permissions(&hanging_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod hanging script");

        let start = Instant::now();
        let result = load_package_manifest_from_command_with_timeout(
            hanging_script.to_str().unwrap(),
            Duration::from_millis(200),
        );
        let elapsed = start.elapsed();
        assert!(result.is_none());
        assert!(
            elapsed < Duration::from_secs(2),
            "timeout took too long: {elapsed:?}"
        );
        if let Ok(pid_str) = std::fs::read_to_string(&hanging_pid_file)
            && let Ok(pid) = pid_str.trim().parse::<libc::pid_t>()
        {
            std::thread::sleep(Duration::from_millis(20));
            assert!(
                !is_process_running(pid),
                "hanging grandchild {pid} was not killed"
            );
        }

        let detached_pid_file = dir.path().join("detached-grandchild.pid");
        let detached_child_script = dir.path().join("detached-child.sh");
        std::fs::write(
            &detached_child_script,
            format!(
                "#!/bin/sh\nsleep 20 &\necho $! > {:?}\nprintf '{{}}'\n",
                detached_pid_file.display()
            ),
        )
        .expect("write detached child script");
        std::fs::set_permissions(
            &detached_child_script,
            std::fs::Permissions::from_mode(0o755),
        )
        .expect("chmod detached child script");

        let start = Instant::now();
        let result = load_package_manifest_from_command_with_timeout(
            detached_child_script.to_str().unwrap(),
            Duration::from_millis(200),
        );
        let elapsed = start.elapsed();
        assert!(result.is_none());
        assert!(
            elapsed < Duration::from_secs(2),
            "detached grandchild delayed return: {elapsed:?}"
        );
        if let Ok(pid_str) = std::fs::read_to_string(&detached_pid_file)
            && let Ok(pid) = pid_str.trim().parse::<libc::pid_t>()
        {
            std::thread::sleep(Duration::from_millis(20));
            assert!(
                !is_process_running(pid),
                "detached grandchild {pid} was leaked"
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn loads_manifest_from_windows_cmd_fixture() {
        let manifest_json = sample_manifest_json();
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("manifest.json"), &manifest_json)
            .expect("write manifest json");
        let script = dir.path().join("valid-plugin.cmd");
        std::fs::write(
            &script,
            "@echo off\r\nif \"%~1\"==\"--print-package-manifest\" (\r\n  type \"%~dp0manifest.json\"\r\n  exit /b 0\r\n)\r\nexit /b 1\r\n",
        )
        .expect("write cmd fixture");

        let manifest = load_package_manifest_from_command(script.to_str().unwrap())
            .expect("manifest should load on windows");
        assert_eq!(manifest.config_schema.expect("schema").plugin_name, "demo");
    }
}
