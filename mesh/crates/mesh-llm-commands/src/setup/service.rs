use super::SetupPlatform;
use super::service_files::{
    ensure_service_env_file, shell_quote, write_service_runner, write_windows_task_definition,
};
use super::service_paths::{ServiceInstallContext, ServicePaths};
use super::service_runner::{ServiceCommand, ServiceCommandRunner};
use super::service_task_account::{other_task_account, registered_task_definition};
use super::service_templates::{
    SERVICE_LABEL, SERVICE_NAME, WINDOWS_SERVICE_HOST_COMMAND, render_launchd_plist,
    render_systemd_unit, render_windows_task_xml,
};
use anyhow::{Context, Result, anyhow, bail};
use std::fs;
use std::time::Duration;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ServiceInstallReport {
    pub(crate) status: ServiceInstallStatus,
    pub(crate) summary: String,
    pub(crate) messages: Vec<String>,
    pub(crate) service_file: std::path::PathBuf,
    /// `service.env`: loaded by systemd and the launchd runner, and read by
    /// the Windows service host when it starts.
    pub(crate) env_file: Option<std::path::PathBuf>,
    pub(crate) runner_file: Option<std::path::PathBuf>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ServiceInstallStatus {
    Started,
    /// Registered to start at the user's next logon, but not running yet.
    StartsAtLogon,
    NeedsManualStart,
}

pub(crate) fn install_service(
    context: &ServiceInstallContext,
    runner: &mut dyn ServiceCommandRunner,
) -> Result<ServiceInstallReport> {
    match context.platform {
        SetupPlatform::Linux => install_systemd_service(context, runner),
        SetupPlatform::MacOs => install_launchd_service(context, runner),
        SetupPlatform::Windows => install_windows_task(context, runner),
    }
}

fn install_systemd_service(
    context: &ServiceInstallContext,
    runner: &mut dyn ServiceCommandRunner,
) -> Result<ServiceInstallReport> {
    let paths = ServicePaths::from_context(context);
    // ensure_service_env_file creates the service config directory owner-only.
    fs::create_dir_all(&paths.systemd_unit_dir)?;
    ensure_service_env_file(&paths.service_env_file)?;
    fs::write(
        &paths.systemd_unit_path,
        render_systemd_unit(
            &context.binary_path,
            &paths.service_env_file,
            &paths.mesh_config_file,
        ),
    )?;

    runner
        .run(&ServiceCommand::new(
            "systemctl",
            ["--user", "daemon-reload"],
        ))
        .context("reload systemd user service manager")?;

    let service_name = format!("{SERVICE_NAME}.service");
    let manual_start_hint = format!("Start it with: systemctl --user enable --now {service_name}");
    let started = if context.start_service {
        runner
            .run(&ServiceCommand::new(
                "systemctl",
                ["--user", "enable", service_name.as_str()],
            ))
            .with_context(|| format!("enable systemd user service {service_name}"))?;
        runner
            .run(&ServiceCommand::new(
                "systemctl",
                ["--user", "restart", service_name.as_str()],
            ))
            .or_else(|restart_error| {
                runner
                    .run(&ServiceCommand::new(
                        "systemctl",
                        ["--user", "start", service_name.as_str()],
                    ))
                    .with_context(|| {
                        format!(
                            "restart systemd user service {service_name} failed ({restart_error}); start fallback"
                        )
                    })
            })
            .with_context(|| format!("start systemd user service {service_name}"))?;
        true
    } else {
        false
    };

    let exec_line = format!("ExecStart={} serve", shell_quote(&context.binary_path));
    let mut messages = Vec::new();
    if started {
        messages.push(format!(
            "Installed and started systemd user service: {service_name}"
        ));
    } else {
        messages.push(format!("Installed {}", paths.systemd_unit_path.display()));
        messages.push(manual_start_hint.clone());
    }
    messages.push(format!("Command: {exec_line}"));
    messages.push(format!(
        "Optional env: {}",
        paths.service_env_file.display()
    ));
    messages.push(format!(
        "Private mesh: set MESH_LLM_JOIN_FILE=<token file> in {} (re-read on every rejoin)",
        paths.service_env_file.display()
    ));
    messages.push(format!(
        "Edit startup models: {}",
        paths.mesh_config_file.display()
    ));
    messages.push(format!("Logs: journalctl --user -u {service_name} -f"));
    messages.push("Boot without login (optional): sudo loginctl enable-linger $USER".to_string());

    Ok(ServiceInstallReport {
        status: if started {
            ServiceInstallStatus::Started
        } else {
            ServiceInstallStatus::NeedsManualStart
        },
        summary: if started {
            "installed and started".to_string()
        } else {
            "installed; automatic start needs manual follow-up".to_string()
        },
        messages,
        service_file: paths.systemd_unit_path,
        env_file: Some(paths.service_env_file),
        runner_file: None,
    })
}

fn install_launchd_service(
    context: &ServiceInstallContext,
    runner: &mut dyn ServiceCommandRunner,
) -> Result<ServiceInstallReport> {
    let paths = ServicePaths::from_context(context);
    // ensure_service_env_file creates the service config directory owner-only.
    fs::create_dir_all(&paths.launchd_agent_dir)?;
    fs::create_dir_all(&paths.launchd_log_dir)?;
    ensure_service_env_file(&paths.service_env_file)?;
    write_service_runner(
        &paths.service_runner,
        &context.binary_path,
        &paths.service_env_file,
    )?;

    let plist_existed = paths.launchd_plist_path.exists();
    fs::write(
        &paths.launchd_plist_path,
        render_launchd_plist(
            &paths.service_runner,
            &context.home_dir,
            &paths.launchd_stdout_log,
            &paths.launchd_stderr_log,
        ),
    )?;

    let launch_domain = format!("gui/{}", context.user_id);
    let manual_start_hint = format!(
        "Start it with: launchctl bootstrap {launch_domain} {}",
        paths.launchd_plist_path.display()
    );
    let mut warnings = Vec::new();
    let started = if context.start_service {
        if plist_existed
            && let Err(error) = runner.run(&ServiceCommand::new(
                "launchctl",
                [
                    "bootout",
                    launch_domain.as_str(),
                    paths.launchd_plist_path.to_string_lossy().as_ref(),
                ],
            ))
        {
            warnings.push(format!(
                "warning: could not unload the previous launchd agent before reinstalling: {error}"
            ));
        }

        runner
            .run(&ServiceCommand::new(
                "launchctl",
                [
                    "bootstrap",
                    launch_domain.as_str(),
                    paths.launchd_plist_path.to_string_lossy().as_ref(),
                ],
            ))
            .with_context(|| format!("bootstrap launchd agent {SERVICE_LABEL}"))?;
        runner
            .run(&ServiceCommand::new(
                "launchctl",
                [
                    "enable".to_string(),
                    format!("{launch_domain}/{SERVICE_LABEL}"),
                ],
            ))
            .with_context(|| format!("enable launchd agent {SERVICE_LABEL}"))?;
        runner
            .run(&ServiceCommand::new(
                "launchctl",
                [
                    "kickstart".to_string(),
                    "-k".to_string(),
                    format!("{launch_domain}/{SERVICE_LABEL}"),
                ],
            ))
            .with_context(|| format!("kickstart launchd agent {SERVICE_LABEL}"))?;
        true
    } else {
        false
    };

    let mut messages = Vec::new();
    if started {
        messages.push(format!(
            "Installed and started launchd agent: {SERVICE_LABEL}"
        ));
    } else {
        messages.push(format!("Installed {}", paths.launchd_plist_path.display()));
        messages.push(manual_start_hint.clone());
    }
    messages.extend(warnings);
    messages.push(format!(
        "Startup models: {}",
        paths.mesh_config_file.display()
    ));
    messages.push(format!(
        "Optional env: {}",
        paths.service_env_file.display()
    ));
    messages.push(format!(
        "Private mesh: set MESH_LLM_JOIN_FILE=<token file> in {} (re-read on every rejoin)",
        paths.service_env_file.display()
    ));
    messages.push(format!(
        "Logs: {} and {}",
        paths.launchd_stdout_log.display(),
        paths.launchd_stderr_log.display()
    ));

    Ok(ServiceInstallReport {
        status: if started {
            ServiceInstallStatus::Started
        } else {
            ServiceInstallStatus::NeedsManualStart
        },
        summary: if started {
            "installed and started".to_string()
        } else {
            "installed; automatic start needs manual follow-up".to_string()
        },
        messages,
        service_file: paths.launchd_plist_path,
        env_file: Some(paths.service_env_file),
        runner_file: Some(paths.service_runner),
    })
}

fn install_windows_task(
    context: &ServiceInstallContext,
    runner: &mut dyn ServiceCommandRunner,
) -> Result<ServiceInstallReport> {
    let paths = ServicePaths::from_context(context);
    if context.user_id.is_empty() {
        bail!("scheduled task installation needs the current user's SID");
    }
    let binary_dir = context.binary_path.parent().ok_or_else(|| {
        anyhow!(
            "mesh-llm binary path has no parent: {}",
            context.binary_path.display()
        )
    })?;
    let binary_file_name = context
        .binary_path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            anyhow!(
                "mesh-llm binary path has no file name: {}",
                context.binary_path.display()
            )
        })?;
    // The task names the binary relative to its directory, unquoted, because
    // `conhost --headless` drops the quoting of an argument with spaces.
    if binary_file_name.contains(char::is_whitespace) || binary_file_name.contains('"') {
        bail!(
            "the background service needs a mesh-llm binary name without spaces or quotes: {binary_file_name}"
        );
    }
    let already_registered = task_registered_for(&context.user_id, runner)?;
    ensure_service_env_file(&paths.service_env_file)?;
    write_windows_task_definition(
        &paths.windows_task_definition,
        &render_windows_task_xml(&context.user_id, binary_dir, binary_file_name),
    )?;

    let definition = paths.windows_task_definition.to_string_lossy().to_string();
    let manual_start_hint = format!(
        "Start it with: schtasks /Create /TN {SERVICE_NAME} /XML \"{definition}\" /F, then schtasks /Run /TN {SERVICE_NAME}"
    );
    let mut warnings = Vec::new();
    let task_start = if context.start_service {
        warnings.extend(register_windows_task(
            runner,
            &definition,
            already_registered,
        )?);
        Some(start_windows_task(runner)?)
    } else {
        // Setup did not start the task at all.
        None
    };
    let status = match task_start {
        Some(WindowsTaskStart::Started) => ServiceInstallStatus::Started,
        // The host ran and refused its configuration or serve failed: report
        // that rather than a start that did not happen.
        Some(WindowsTaskStart::StoppedBeforeServing) => ServiceInstallStatus::NeedsManualStart,
        Some(WindowsTaskStart::HasNotRun | WindowsTaskStart::Unverified) => {
            ServiceInstallStatus::StartsAtLogon
        }
        None => ServiceInstallStatus::NeedsManualStart,
    };

    let mut messages = Vec::new();
    match status {
        ServiceInstallStatus::Started => messages.push(format!(
            "Installed and started scheduled task: {SERVICE_NAME} (runs at your logon)"
        )),
        ServiceInstallStatus::StartsAtLogon => {
            messages.push(format!(
                "Installed scheduled task: {SERVICE_NAME}; it starts at your next logon"
            ));
            if task_start == Some(WindowsTaskStart::HasNotRun) {
                messages.push(format!(
                    "It could not start now: this account has no desktop session (setup over SSH, for example). Once signed in, start it with: schtasks /Run /TN {SERVICE_NAME}"
                ));
            }
            if task_start == Some(WindowsTaskStart::Unverified) {
                messages.push(format!(
                    "Setup asked it to start now but could not read whether it did. Check with: schtasks /Query /TN {SERVICE_NAME} /V /FO LIST"
                ));
            }
        }
        ServiceInstallStatus::NeedsManualStart => {
            messages.push(format!(
                "Installed {}",
                paths.windows_task_definition.display()
            ));
            messages.push(manual_start_hint);
        }
    }
    if task_start == Some(WindowsTaskStart::StoppedBeforeServing) {
        messages.push(format!(
            "The task ran, but the service host stopped before starting serve: see {} (its last lines say why; a service.env another principal can read or replace, or a line it cannot read, is refused)",
            paths.windows_log_file.display()
        ));
    }
    messages.extend(warnings);
    messages.push(format!(
        "Command: {} {WINDOWS_SERVICE_HOST_COMMAND} (runs serve, restarts it on failure)",
        context.binary_path.display()
    ));
    messages.push(format!(
        "Startup models: {} (the default; if the service's service.env sets MESH_LLM_CONFIG, the node reads that file and its startup models instead)",
        paths.mesh_config_file.display()
    ));
    messages.push(format!(
        "Optional env: {} (read when the task starts; MESH_LLM_SERVE_ARGS adds flags to serve, such as --auto)",
        paths.service_env_file.display()
    ));
    messages.push(format!(
        "Private mesh: write the invite token to {}, then restart the task (schtasks /End /TN {SERVICE_NAME}, then schtasks /Run /TN {SERVICE_NAME}): a node that started without a token starts its own mesh, and once it has one the file is re-read on every rejoin",
        paths
            .mesh_config_file
            .with_file_name("invite.token")
            .display()
    ));
    messages.push(format!("Logs: {}", paths.windows_log_file.display()));
    messages.push(format!("Stop it with: schtasks /End /TN {SERVICE_NAME}"));

    Ok(ServiceInstallReport {
        status,
        summary: match status {
            ServiceInstallStatus::Started => "installed and started",
            ServiceInstallStatus::StartsAtLogon => "installed; starts at the next logon",
            ServiceInstallStatus::NeedsManualStart => {
                "installed; automatic start needs manual follow-up"
            }
        }
        .to_string(),
        messages,
        service_file: paths.windows_task_definition,
        env_file: Some(paths.service_env_file),
        runner_file: None,
    })
}

/// Whether the task is already registered. Fails when it runs as another
/// account than `user_sid`: replacing it would end that account's service.
fn task_registered_for(user_sid: &str, runner: &mut dyn ServiceCommandRunner) -> Result<bool> {
    let Ok(definition) = registered_task_definition(runner) else {
        return Ok(false);
    };
    if let Some(account) = other_task_account(&definition, user_sid) {
        bail!(
            "the scheduled task {SERVICE_NAME} runs the background service of another account ({account}), and Windows keeps only one task of that name: it was left as it was. Run `mesh-llm setup --no-service` to finish and start your own node with `mesh-llm serve` instead (add `--port 9338 --console 3132` while the other one runs), or first remove that service in a PowerShell opened as administrator: schtasks /End /TN {SERVICE_NAME}, then schtasks /Delete /TN {SERVICE_NAME} /F"
        );
    }
    Ok(true)
}

/// Registers the task. Returns the warning to show when a part that setup can
/// do without failed.
///
/// A task that is already registered is replaced first. Windows refuses that
/// from the user's own shell when an earlier setup registered the task from an
/// elevated one, and the running node is then left alone. The running instance
/// is ended next: it would keep the old binary and its ports, and the task
/// ignores a second start while one runs. Ending the task ends its service
/// host, which takes the node down with it.
///
/// The task is then deleted and registered anew, because a replaced task keeps
/// the access rights it had: Windows applies the ones in the definition only to
/// a new task.
fn register_windows_task(
    runner: &mut dyn ServiceCommandRunner,
    definition: &str,
    already_registered: bool,
) -> Result<Option<String>> {
    let create = ServiceCommand::new(
        "schtasks",
        ["/Create", "/TN", SERVICE_NAME, "/XML", definition, "/F"],
    );
    if !already_registered {
        runner.run(&create).with_context(|| {
            format!(
                "register scheduled task {SERVICE_NAME} (if access was denied, another account of this PC may already have a task of that name)"
            )
        })?;
        return Ok(None);
    }

    runner.run(&create).with_context(|| {
        format!(
            "replace scheduled task {SERVICE_NAME} (the installed task was left as it was; if access was denied, setup first ran in a PowerShell opened as administrator: run `mesh-llm setup --service` once in such a PowerShell)"
        )
    })?;
    if let Err(error) = runner.run(&ServiceCommand::new(
        "schtasks",
        ["/End", "/TN", SERVICE_NAME],
    )) {
        // Not deleted then: no task would be left to end that instance with.
        return Ok(Some(format!(
            "warning: could not stop the running scheduled task, so its node keeps the version it started with: {error}"
        )));
    }
    if let Err(error) = runner.run(&ServiceCommand::new(
        "schtasks",
        ["/Delete", "/TN", SERVICE_NAME, "/F"],
    )) {
        return Ok(Some(format!(
            "warning: the scheduled task was updated but keeps its earlier access rights, because it could not be deleted and registered anew: {error}"
        )));
    }
    runner.run(&create).with_context(|| {
        format!(
            "register scheduled task {SERVICE_NAME} anew (the earlier one was stopped and deleted, so no background service is installed now: run `mesh-llm setup --service` again)"
        )
    })?;
    Ok(None)
}

/// What the registered task did once setup asked it to start.
#[derive(Debug, Eq, PartialEq)]
pub(crate) enum WindowsTaskStart {
    /// The host is still running, or ended cleanly after `serve` did.
    Started,
    /// The host ran and ended with a failure result: it refused its
    /// configuration or `serve` failed, so a start did not happen.
    StoppedBeforeServing,
    /// The task has not run, as when setup runs over SSH and the account has
    /// no desktop session.
    HasNotRun,
    /// Windows did not say, or its answer may be about an earlier run.
    Unverified,
}

/// How often, and how many times, setup looks at the task it just started.
const WINDOWS_TASK_LOOK_INTERVAL: Duration = Duration::from_millis(250);
const WINDOWS_TASK_LOOKS: usize = 8;

/// The last result of a task that runs (SCHED_S_TASK_RUNNING, 0x41301).
const WINDOWS_TASK_RUNNING: &str = "267009";
/// The last result of a task that never ran (SCHED_S_TASK_HAS_NOT_RUN, 0x41303).
const WINDOWS_TASK_HAS_NOT_RUN: &str = "267011";

/// Starts the registered task and watches it for about two seconds.
///
/// `schtasks /Run` succeeds even when the task cannot start, and Task
/// Scheduler starts the instance asynchronously, so one look proves nothing:
/// the task may not have begun yet, or may be about to end because the host
/// refuses its configuration. The last look decides.
///
/// Until the new run begins, the task may still show an earlier run's result.
/// The time of the last run tells them apart: it moves when a run begins. A
/// task that reads running needs no such check: when setup could not end the
/// earlier instance, that one goes on and the task ignores `/Run`. Neither does
/// one that never ran. Without the earlier time, any other result may be old.
fn start_windows_task(runner: &mut dyn ServiceCommandRunner) -> Result<WindowsTaskStart> {
    let query = ServiceCommand::new(
        "schtasks",
        ["/Query", "/TN", SERVICE_NAME, "/FO", "CSV", "/NH", "/V"],
    );
    let before = runner.output(&query).unwrap_or_default();
    let earlier_run = windows_task_last_run_time(&before);
    runner
        .run(&ServiceCommand::new(
            "schtasks",
            ["/Run", "/TN", SERVICE_NAME],
        ))
        .with_context(|| format!("start scheduled task {SERVICE_NAME}"))?;

    let mut start = WindowsTaskStart::Unverified;
    for _ in 0..WINDOWS_TASK_LOOKS {
        runner.pause(WINDOWS_TASK_LOOK_INTERVAL);
        let csv = runner.output(&query).unwrap_or_default();
        start = match windows_task_last_result(&csv) {
            None => WindowsTaskStart::Unverified,
            Some(result @ (WINDOWS_TASK_RUNNING | WINDOWS_TASK_HAS_NOT_RUN)) => {
                classify_windows_task_result(result)
            }
            Some(_) if earlier_run.is_none() => WindowsTaskStart::Unverified,
            Some(_) if windows_task_last_run_time(&csv) == earlier_run => {
                WindowsTaskStart::HasNotRun
            }
            Some(result) => classify_windows_task_result(result),
        };
    }
    Ok(start)
}

/// A task that has not run reads "has not run" (SCHED_S_TASK_HAS_NOT_RUN,
/// 0x41303), and one that runs reads "task running" (SCHED_S_TASK_RUNNING,
/// 0x41301). Those codes, unlike the status column, read the same in every
/// display language. Any other result is the host's exit code: a host that
/// refuses its configuration ends before it starts `serve`.
fn classify_windows_task_result(result: &str) -> WindowsTaskStart {
    match result {
        WINDOWS_TASK_RUNNING | "0" => WindowsTaskStart::Started,
        WINDOWS_TASK_HAS_NOT_RUN => WindowsTaskStart::HasNotRun,
        _ => WindowsTaskStart::StoppedBeforeServing,
    }
}

/// The last-run-time column of `schtasks /Query /FO CSV /NH /V`, in the
/// display language's format: only good for telling two runs apart.
fn windows_task_last_run_time(csv: &str) -> Option<&str> {
    windows_task_column(csv, 5)
}

/// The last-result column of `schtasks /Query /FO CSV /NH /V`.
pub(crate) fn windows_task_last_result(csv: &str) -> Option<&str> {
    windows_task_column(csv, 6)
}

fn windows_task_column(csv: &str, index: usize) -> Option<&str> {
    csv.lines()
        .next()?
        .trim()
        .trim_matches('"')
        .split("\",\"")
        .nth(index)
}
