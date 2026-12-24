use crate::InstalledPluginManifestMetadata;
use std::io::{ErrorKind, Read};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

#[cfg(windows)]
mod windows;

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
    let mut probe = spawn_manifest_command(command, deadline)?;
    let child = &mut probe.child;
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
        kill_manifest_process(child);
        return None;
    };

    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    kill_manifest_process(child);
                    break None;
                }
                std::thread::sleep(PACKAGE_MANIFEST_POLL_INTERVAL);
            }
            Err(_) => {
                kill_manifest_process(child);
                break None;
            }
        }
    }?;

    if !status.success() {
        return None;
    }

    serde_json::from_slice(&bytes).ok()
}

struct ManifestProcess {
    child: Child,
    #[cfg(windows)]
    _job: windows::ManifestJob,
}

impl ManifestProcess {
    fn spawn(command: &mut Command) -> std::io::Result<Self> {
        #[cfg(windows)]
        {
            let (child, job) = windows::ManifestJob::spawn(command)?;
            Ok(Self { child, _job: job })
        }
        #[cfg(not(windows))]
        {
            command.spawn().map(|child| Self { child })
        }
    }
}

fn spawn_manifest_command(command: &str, deadline: Instant) -> Option<ManifestProcess> {
    // The host starts the plugin the same way: a bare name can be a batch file.
    #[cfg(windows)]
    let command = &mesh_llm_system::program::launchable_program(command, None);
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

        match ManifestProcess::spawn(&mut cmd) {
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
    fn sh_quote(path: &std::path::Path) -> String {
        let raw = path.to_str().expect("tempdir path is UTF-8");
        format!("'{}'", raw.replace('\'', "'\\''"))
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

        let payload_dir = dir.path().join("payload ' $HOME");
        std::fs::create_dir(&payload_dir).expect("create payload dir");
        let exact_limit_payload = payload_dir.join("exact-limit.json");
        let mut exact_bytes = manifest_json.as_bytes().to_vec();
        exact_bytes.resize(PACKAGE_MANIFEST_MAX_BYTES, b' ');
        std::fs::write(&exact_limit_payload, &exact_bytes).expect("write exact-limit payload");
        let exact_limit_script = dir.path().join("exact-limit-plugin.sh");
        std::fs::write(
            &exact_limit_script,
            format!("#!/bin/sh\ncat < {}\n", sh_quote(&exact_limit_payload)),
        )
        .expect("write exact-limit script");
        std::fs::set_permissions(&exact_limit_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod exact-limit script");
        assert!(load_package_manifest_from_command(exact_limit_script.to_str().unwrap()).is_some());

        let oversized_payload = payload_dir.join("oversized.json");
        exact_bytes.push(b' ');
        std::fs::write(&oversized_payload, &exact_bytes).expect("write oversized payload");
        let oversized_script = dir.path().join("oversized-plugin.sh");
        std::fs::write(
            &oversized_script,
            format!("#!/bin/sh\ncat < {}\n", sh_quote(&oversized_payload)),
        )
        .expect("write oversized script");
        std::fs::set_permissions(&oversized_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod oversized script");
        assert!(load_package_manifest_from_command(oversized_script.to_str().unwrap()).is_none());
    }

    #[cfg(unix)]
    fn probe_pid_alive(pid: libc::pid_t) -> bool {
        // SAFETY: `kill(pid, 0)` only probes process existence without sending a signal.
        unsafe { libc::kill(pid, 0) == 0 }
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    fn is_process_running(pid: libc::pid_t) -> bool {
        probe_pid_alive(pid)
    }

    #[cfg(target_os = "linux")]
    fn is_process_running(pid: libc::pid_t) -> bool {
        if !probe_pid_alive(pid) {
            return false;
        }
        match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            Ok(stat) => !stat
                .rsplit_once(") ")
                .is_some_and(|(_, rest)| rest.starts_with('Z') || rest.starts_with('X')),
            // A child reaped after the first probe fails this one; a missing
            // `/proc` must not count a live child as exited.
            Err(_) => probe_pid_alive(pid),
        }
    }

    #[cfg(unix)]
    #[test]
    fn timeout_kills_grandchild_holding_stdout_within_bound() {
        use super::load_package_manifest_from_command_with_timeout;
        use std::os::unix::fs::PermissionsExt;
        use std::time::{Duration, Instant};

        let dir = tempfile::tempdir().expect("tempdir");
        let pid_dir = dir.path().join("pids ' $HOME");
        std::fs::create_dir(&pid_dir).expect("create pid dir");
        let hanging_pid_file = pid_dir.join("hanging-grandchild.pid");
        let hanging_script = dir.path().join("hanging-plugin.sh");
        std::fs::write(
            &hanging_script,
            format!(
                "#!/bin/sh\nsleep 20 &\necho $! > {}\nwait\n",
                sh_quote(&hanging_pid_file)
            ),
        )
        .expect("write hanging script");
        std::fs::set_permissions(&hanging_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod hanging script");

        let start = Instant::now();
        let result = load_package_manifest_from_command_with_timeout(
            hanging_script.to_str().unwrap(),
            Duration::from_secs(2),
        );
        let elapsed = start.elapsed();
        assert!(result.is_none());
        assert!(
            elapsed >= Duration::from_millis(1800),
            "probe returned before timeout ({elapsed:?}); sleep likely failed to start"
        );
        assert!(
            elapsed < Duration::from_secs(6),
            "timeout took too long: {elapsed:?}"
        );
        assert_fixture_child_exited(&hanging_pid_file);

        let detached_pid_file = pid_dir.join("detached-grandchild.pid");
        let detached_child_script = dir.path().join("detached-child.sh");
        std::fs::write(
            &detached_child_script,
            format!(
                "#!/bin/sh\nsleep 20 &\necho $! > {}\nprintf '{{}}'\n",
                sh_quote(&detached_pid_file)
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
            Duration::from_secs(2),
        );
        let elapsed = start.elapsed();
        assert!(result.is_none());
        assert!(
            elapsed >= Duration::from_millis(1800),
            "probe returned before timeout ({elapsed:?}); sleep likely failed to start"
        );
        assert!(
            elapsed < Duration::from_secs(6),
            "detached grandchild delayed return: {elapsed:?}"
        );
        assert_fixture_child_exited(&detached_pid_file);
    }

    #[cfg(unix)]
    fn assert_fixture_child_exited(path: &std::path::Path) {
        let pid: libc::pid_t = std::fs::read_to_string(path)
            .expect("fixture recorded its child's PID")
            .trim()
            .parse()
            .expect("fixture recorded a valid PID");
        assert!(pid > 1, "fixture recorded non-child PID {pid}");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while is_process_running(pid) {
            assert!(
                std::time::Instant::now() < deadline,
                "fixture grandchild {pid} survived timeout"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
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

    #[cfg(windows)]
    #[test]
    fn windows_timeout_terminates_a_helper_holding_stdout() {
        use std::os::windows::ffi::OsStringExt;
        use windows_sys::Win32::Foundation::{CloseHandle, ERROR_INVALID_PARAMETER, WAIT_OBJECT_0};
        use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;
        use windows_sys::Win32::System::Threading::{
            OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject,
        };

        let mut directory = vec![0u16; 32_768];
        // SAFETY: the writable buffer contains the specified number of UTF-16 code units.
        let length = unsafe { GetSystemDirectoryW(directory.as_mut_ptr(), directory.len() as u32) };
        assert!(length > 0 && (length as usize) < directory.len());
        let directory = std::ffi::OsString::from_wide(&directory[..length as usize]);
        let powershell = std::path::PathBuf::from(directory)
            .join("WindowsPowerShell")
            .join("v1.0")
            .join("powershell.exe");
        assert!(powershell.is_file(), "Windows PowerShell must be available");

        let dir = tempfile::tempdir().expect("fixture directory");
        let script = dir.path().join("manifest.cmd");
        std::fs::write(
            &script,
            format!(
                "@echo off\r\n\"{}\" -NoProfile -ExecutionPolicy Bypass -File \"%~dp0start-helper.ps1\"\r\n",
                powershell.display()
            ),
        )
        .expect("write manifest fixture");
        std::fs::write(
            dir.path().join("start-helper.ps1"),
            r#"$ErrorActionPreference = 'Stop'
$helper = Start-Process (Join-Path $PSHOME 'powershell.exe') -ArgumentList '-NoProfile -Command Start-Sleep -Seconds 30' -NoNewWindow -PassThru
[IO.File]::WriteAllText((Join-Path $PSScriptRoot 'helper.pid'), [string]$helper.Id)
"#,
        )
        .expect("write helper fixture");

        let result = super::load_package_manifest_from_command_with_timeout(
            script.to_str().unwrap(),
            std::time::Duration::from_secs(5),
        );
        assert!(result.is_none());
        let pid: u32 = std::fs::read_to_string(dir.path().join("helper.pid"))
            .expect("probe started the helper")
            .parse()
            .expect("valid helper PID");
        // SAFETY: the fixture produced this PID. Only process wait access is requested.
        let handle = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, 0, pid) };
        if handle.is_null() {
            assert_eq!(
                std::io::Error::last_os_error().raw_os_error(),
                Some(ERROR_INVALID_PARAMETER as i32),
                "the helper must have exited"
            );
        } else {
            // SAFETY: the non-null process handle is owned and closed after waiting.
            let status = unsafe {
                let status = WaitForSingleObject(handle, 2000);
                CloseHandle(handle);
                status
            };
            assert_eq!(status, WAIT_OBJECT_0, "the helper must have exited");
        }
    }
}
