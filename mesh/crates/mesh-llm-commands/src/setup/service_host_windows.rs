//! The Windows half of `mesh-llm service-host`: the log file, the
//! `mesh-llm serve` child, and the process-lifetime pieces from
//! `mesh_llm_system::process_lifetime`.

use super::service_env::{ServiceEnv, read_service_env};
use super::service_host::{render_service_host_record, render_service_root_record};
use super::service_paths::{
    WINDOWS_SERVICE_HOST_RECORD, WINDOWS_SERVICE_HOST_ROOT_RECORD, WINDOWS_SERVICE_LOG_FILE,
    service_env_file, windows_service_log_dir,
};
use super::service_supervisor::{
    Backoff, ConsoleHost, FIRST_RESTART_DELAY, HostOutcome, MAX_RESTARTS, RunningServe, STABLE_RUN,
    ServeExit, ServeLauncher, note, supervise,
};
use anyhow::{Context, Result, bail};
use mesh_llm_system::autoupdate::{
    SERVICE_HOST_ENV, UPDATE_HANDOFF_EXIT_CODE, update_script_left_by,
};
use mesh_llm_system::process_lifetime::{
    ChildJob, LeftProcess, ParentProcess, end_after_children_at_session_end,
    end_children_with_current_process,
};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const PREVIOUS_LOG_FILE: &str = "service.previous.log";
/// A log file is set aside once it would grow past this, and only the one
/// before it is kept, so a node that runs for weeks keeps its logs under
/// twice this size.
const LOG_ROTATE_BYTES: u64 = 10 * 1024 * 1024;
/// How long a node that is asked to stop may take. `mesh-llm stop` ends this
/// host after 5 seconds.
const STOP_PATIENCE: Duration = Duration::from_secs(4);

pub(super) fn run(runtime_root: fn(&[(String, String)]) -> Result<PathBuf>) -> Result<()> {
    let binary = std::env::current_exe().context("could not determine the mesh-llm binary")?;
    let home = dirs::home_dir().context("could not determine the home directory")?;
    let local_data = dirs::data_local_dir().context("could not determine %LOCALAPPDATA%")?;
    let log_dir = windows_service_log_dir(&local_data);
    let mut log = ServiceLog::open(&log_dir, LOG_ROTATE_BYTES)?;

    // Where `setup` puts `service.env`: its `config_root` is this directory
    // when %APPDATA% resolves, the home `.config` directory when it does not,
    // so the host resolves the file the same way `ServiceInstallContext`
    // does. A lookup that fails is logged: from here on the log is the only
    // place a failure can be reported.
    let config_root = match dirs::config_dir() {
        Some(config_root) => config_root,
        None => {
            note(
                &mut log,
                "warning: could not determine %APPDATA%; reading service.env from the home .config directory, as setup wrote it",
            );
            home.join(".config")
        }
    };

    // From here on the log is the only place a failure can be reported.
    if let Err(error) = record_this_host(&log_dir) {
        note(
            &mut log,
            &format!(
                "warning: could not record this service host for stop and uninstall: {error:#}"
            ),
        );
    }
    // A file that cannot be read stops the service: starting `serve` without
    // some of what the operator asked for would run a different node.
    let result = read_service_env(&service_env_file(&config_root)).and_then(|env| {
        note_service_env(&mut log, &env);
        if let Err(error) = record_runtime_root(&log_dir, runtime_root, &env, &home) {
            note(
                &mut log,
                &format!("warning: could not record the node's runtime root for stop: {error:#}"),
            );
        }
        host(binary, home, env, &mut log)
    });
    if let Err(error) = &result {
        note(&mut log, &format!("stopping: {error:#}"));
    }
    result
}

/// What `service.env` set, without values or flags: either may hold a token.
fn note_service_env(log: &mut dyn Write, env: &ServiceEnv) {
    let names = env.names();
    if !names.is_empty() {
        note(
            log,
            &format!("service.env sets {} for serve", names.join(", ")),
        );
    }
    if !env.serve_args.is_empty() {
        note(
            log,
            &format!(
                "service.env adds {} argument(s) to serve",
                env.serve_args.len()
            ),
        );
    }
}

fn host(binary: PathBuf, home: PathBuf, env: ServiceEnv, log: &mut ServiceLog) -> Result<()> {
    // Children inherit the job, so `mesh-llm serve` and anything it starts end
    // when this process does, however it ends.
    end_children_with_current_process().context("put the service host in a job")?;
    if let Err(error) = end_after_children_at_session_end() {
        note(
            log,
            &format!("warning: the node may not leave its mesh when Windows shuts down: {error}"),
        );
    }
    // Without the console host to watch, ending the task could not stop the node.
    let Some(console_host) = ParentProcess::open().context("watch the console host")? else {
        note(log, "the scheduled task had already ended; not starting");
        return Ok(());
    };
    let mut launcher = ServeCommand {
        binary,
        home,
        env,
        log: log.clone(),
    };
    let mut backoff = Backoff::new(FIRST_RESTART_DELAY, MAX_RESTARTS, STABLE_RUN);
    match supervise(&mut launcher, &TaskConsole(console_host), &mut backoff, log)? {
        HostOutcome::ServeExited | HostOutcome::TaskEnded => Ok(()),
        HostOutcome::GaveUp(_) => bail!("mesh-llm serve kept failing"),
    }
}

fn record_this_host(log_dir: &Path) -> Result<()> {
    let started_at_unix = mesh_llm_system::process::current_process_start_time_unix()?;
    fs::write(
        log_dir.join(WINDOWS_SERVICE_HOST_RECORD),
        render_service_host_record(std::process::id(), started_at_unix),
    )?;
    Ok(())
}

/// Records the runtime root this host's node uses: `serve` runs in `home`
/// with this environment and the variables of `service.env`. Without that
/// root (or with one an earlier host left), `stop` ends the service whatever
/// root it targets.
fn record_runtime_root(
    log_dir: &Path,
    runtime_root: fn(&[(String, String)]) -> Result<PathBuf>,
    env: &ServiceEnv,
    home: &Path,
) -> Result<()> {
    let root = runtime_root(&env.vars).context("could not determine the node's runtime root")?;
    let started_at_unix = mesh_llm_system::process::current_process_start_time_unix()?;
    let record = render_service_root_record(std::process::id(), started_at_unix, &root, home)
        .with_context(|| format!("the runtime root {} is not Unicode", root.display()))?;
    fs::write(log_dir.join(WINDOWS_SERVICE_HOST_ROOT_RECORD), record)?;
    Ok(())
}

/// The service log, written by the host and, through it, by the node.
#[derive(Clone)]
struct ServiceLog(Arc<Mutex<RotatingLog>>);

struct RotatingLog {
    dir: PathBuf,
    file: File,
    len: u64,
    /// The log is set aside once a write would take it past this.
    rotate_at: u64,
    /// How much the log may grow between attempts to set it aside.
    interval: u64,
}

impl RotatingLog {
    /// Starts a new log, keeping the one before beside it.
    ///
    /// Returns why the log could not be set aside, if it could not: something
    /// else then holds the file open (an editor, a scanner). The caller keeps
    /// the file it already has and reports the failure in the log.
    fn rotate(&mut self) -> io::Result<Option<io::Error>> {
        let current = self.dir.join(WINDOWS_SERVICE_LOG_FILE);
        match fs::rename(&current, self.dir.join(PREVIOUS_LOG_FILE)) {
            // A log that is already gone needs no setting aside.
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Ok(Some(error)),
        }
        self.file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&current)?;
        self.len = self.file.metadata()?.len();
        self.rotate_at = self.interval;
        Ok(None)
    }
}

impl ServiceLog {
    fn open(dir: &Path, interval: u64) -> Result<Self> {
        fs::create_dir_all(dir)
            .with_context(|| format!("create the service log directory {}", dir.display()))?;
        let (file, len) = start_log_file(dir).with_context(|| {
            format!(
                "open the service log {}",
                dir.join(WINDOWS_SERVICE_LOG_FILE).display()
            )
        })?;
        Ok(Self(Arc::new(Mutex::new(RotatingLog {
            dir: dir.to_path_buf(),
            file,
            len,
            rotate_at: interval,
            interval,
        }))))
    }
}

// The log before is kept beside the new one: the previous session's at each
// start, the earlier part of this one at each rotation.
fn start_log_file(dir: &Path) -> io::Result<(File, u64)> {
    let current = dir.join(WINDOWS_SERVICE_LOG_FILE);
    if current.exists() {
        let _ = fs::rename(&current, dir.join(PREVIOUS_LOG_FILE));
    }
    let file = OpenOptions::new().create(true).append(true).open(current)?;
    // Not zero when the old log could not be set aside.
    let len = file.metadata()?.len();
    Ok((file, len))
}

impl Write for ServiceLog {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let mut log = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let after = log.len + bytes.len() as u64;
        let kept = if log.len > 0 && after > log.rotate_at {
            log.rotate()?
        } else {
            None
        };
        log.file.write_all(bytes)?;
        log.len += bytes.len() as u64;
        if let Some(error) = kept {
            // Reported into the file directly: going through this writer would
            // rotate again and recurse.
            let line = format!("warning: could not set the previous service log aside: {error}\n");
            if log.file.write_all(line.as_bytes()).is_ok() {
                log.len += line.len() as u64;
            }
            // Give the holder another interval to let go of the file instead
            // of reopening it at every write.
            log.rotate_at = log.len + log.interval;
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .file
            .flush()
    }
}

/// Copies one output stream of the node into the log until it closes.
///
/// A log that can no longer be written (a full disk, a rotation that cannot
/// reopen the file) must not stop the pipe being drained: once the pipe buffer
/// fills, `mesh-llm serve` blocks on its next stdout/stderr write and the node
/// stalls with nothing to say why. The rest of the output is read away instead,
/// so the node keeps running without those logs.
fn forward(
    mut output: impl Read + Send + 'static,
    mut log: impl Write + Send + 'static,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        if io::copy(&mut output, &mut log).is_err() {
            let _ = io::copy(&mut output, &mut io::sink());
        }
    })
}

struct TaskConsole(ParentProcess);

impl ConsoleHost for TaskConsole {
    fn gone_within(&self, timeout: Duration) -> bool {
        self.0.gone_within(timeout)
    }
}

struct ServeCommand {
    binary: PathBuf,
    home: PathBuf,
    env: ServiceEnv,
    log: ServiceLog,
}

impl ServeCommand {
    /// `serve` with the flags and variables `service.env` gives it.
    fn command(&self) -> Command {
        let mut serve = Command::new(&self.binary);
        serve
            .arg("serve")
            .args(&self.env.serve_args)
            .envs(self.env.vars.iter().map(|(key, value)| (key, value)))
            .env(SERVICE_HOST_ENV, "1")
            .current_dir(&self.home);
        serve
    }
}

impl ServeLauncher for ServeCommand {
    type Running = ServeOrUpdate;

    fn launch(&mut self) -> io::Result<ServeOrUpdate> {
        let job = ChildJob::new()?;
        let mut serve = self
            .command()
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        if let Err(error) = job.add(&mut serve) {
            serve.stop();
            return Err(error);
        }
        // Through the host rather than straight into the file, so that the
        // log can be rotated while the node runs.
        if let Some(stdout) = serve.stdout.take() {
            forward(stdout, self.log.clone());
        }
        if let Some(stderr) = serve.stderr.take() {
            forward(stderr, self.log.clone());
        }
        Ok(ServeOrUpdate {
            serve,
            update: None,
            binary: self.binary.clone(),
            log: self.log.clone(),
            job,
        })
    }
}

/// `mesh-llm serve`, then the update script it left behind, if any.
///
/// To update itself, `serve` starts a script and exits. The script replaces
/// the binary, runs the new `serve` and exits with its code.
struct ServeOrUpdate {
    serve: Child,
    update: Option<LeftProcess>,
    binary: PathBuf,
    log: ServiceLog,
    /// Holds all of them. Windows does not end a node with the script that runs
    /// it: a node left alone would hold its ports against the next start.
    job: ChildJob,
}

impl RunningServe for ServeOrUpdate {
    fn try_exit(&mut self) -> io::Result<Option<ServeExit>> {
        if let Some(update) = &self.update {
            return Ok(update.try_wait()?.map(serve_exit));
        }
        let exit = self.serve.try_exit()?;
        if exit != Some(ServeExit::Failure(Some(UPDATE_HANDOFF_EXIT_CODE))) {
            return Ok(exit);
        }
        if let Some(script) = update_script_left_by(&self.binary, self.serve.id()) {
            self.update = self.job.open(script)?;
        }
        if self.update.is_none() {
            // The script has already ended, and with it the node it ran.
            return Ok(Some(ServeExit::Failure(None)));
        }
        note(
            &mut self.log,
            "mesh-llm serve exited to update itself; waiting for the update script, which runs the new version",
        );
        Ok(None)
    }

    // A node that is asked to stop tells its mesh that it leaves. Whatever is
    // left ends with the job, when this is dropped.
    fn stop(&mut self) {
        if self.job.ask_to_stop() {
            let asked = Instant::now();
            while asked.elapsed() < STOP_PATIENCE && matches!(self.try_exit(), Ok(None)) {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        self.serve.stop();
    }
}

fn serve_exit(status: ExitStatus) -> ServeExit {
    if status.success() {
        ServeExit::Success
    } else {
        ServeExit::Failure(status.code())
    }
}

impl RunningServe for Child {
    fn try_exit(&mut self) -> io::Result<Option<ServeExit>> {
        Ok(self.try_wait()?.map(serve_exit))
    }

    fn stop(&mut self) {
        let _ = self.kill();
        let _ = self.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait_for_exit(serve: &mut impl RunningServe) -> ServeExit {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(exit) = serve.try_exit().expect("try_exit") {
                return exit;
            }
            assert!(Instant::now() < deadline, "the child did not exit");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn cmd(args: &[&str]) -> Child {
        Command::new("cmd")
            .args(["/d", "/c"])
            .args(args)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn cmd")
    }

    fn read_log(log_dir: &Path, name: &str) -> String {
        fs::read_to_string(log_dir.join(name)).expect("read log")
    }

    #[test]
    fn serve_gets_the_flags_and_variables_of_service_env() {
        use std::ffi::OsStr;
        let temp = tempfile::tempdir().expect("tempdir");
        let env = super::super::service_env::parse_service_env(
            "RUST_LOG=info\nMESH_LLM_SERVE_ARGS=--auto --model \"C:\\Program Files\\m.gguf\"\n",
        )
        .expect("parses");
        let launcher = ServeCommand {
            binary: PathBuf::from("mesh-llm.exe"),
            home: temp.path().to_path_buf(),
            env,
            log: ServiceLog::open(temp.path(), LOG_ROTATE_BYTES).expect("open log"),
        };

        let serve = launcher.command();

        assert_eq!(
            serve.get_args().collect::<Vec<_>>(),
            ["serve", "--auto", "--model", "C:\\Program Files\\m.gguf"]
        );
        assert_eq!(
            serve.get_envs().collect::<Vec<_>>(),
            [
                (OsStr::new(SERVICE_HOST_ENV), Some(OsStr::new("1"))),
                (OsStr::new("RUST_LOG"), Some(OsStr::new("info"))),
            ]
        );
        assert_eq!(serve.get_current_dir(), Some(temp.path()));
    }

    #[test]
    fn the_recorded_root_is_the_one_service_env_gives_the_node() {
        let temp = tempfile::tempdir().expect("tempdir");
        let env = super::super::service_env::parse_service_env("MESH_LLM_RUNTIME_ROOT=D:\\state\n")
            .expect("parses");
        let runtime_root = |vars: &[(String, String)]| -> Result<PathBuf> {
            let (_, root) = vars
                .iter()
                .find(|(name, _)| name == "MESH_LLM_RUNTIME_ROOT")
                .context("no runtime root in the variables")?;
            Ok(PathBuf::from(root))
        };

        record_runtime_root(temp.path(), runtime_root, &env, temp.path()).expect("record");

        let record = read_log(temp.path(), WINDOWS_SERVICE_HOST_ROOT_RECORD);
        let root =
            super::super::service_host::parse_service_root_record(&record).map(|(_, _, root)| root);
        assert_eq!(root, Some(PathBuf::from("D:\\state")));
    }

    #[test]
    fn the_log_names_service_env_variables_but_not_their_values() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut log = ServiceLog::open(temp.path(), LOG_ROTATE_BYTES).expect("open log");
        let env = super::super::service_env::parse_service_env(
            "MESH_LLM_JOIN=secret-token\nMESH_LLM_SERVE_ARGS=--auto --join secret-token\n",
        )
        .expect("parses");

        note_service_env(&mut log, &env);
        drop(log);

        let written = read_log(temp.path(), WINDOWS_SERVICE_LOG_FILE);
        assert!(
            written.contains("service.env sets MESH_LLM_JOIN for serve"),
            "{written}"
        );
        assert!(
            written.contains("service.env adds 3 argument(s) to serve"),
            "{written}"
        );
        assert!(!written.contains("secret"), "{written}");
    }

    #[test]
    fn a_child_reports_its_exit_code() {
        assert_eq!(
            wait_for_exit(&mut cmd(&["exit", "3"])),
            ServeExit::Failure(Some(3))
        );
        assert_eq!(wait_for_exit(&mut cmd(&["exit", "0"])), ServeExit::Success);
    }

    #[test]
    fn stopping_a_running_child_ends_it() {
        let mut serve = cmd(&["ping", "-n", "30", "127.0.0.1"]);
        assert_eq!(serve.try_exit().expect("try_exit"), None);

        serve.stop();

        assert!(serve.try_wait().expect("try_wait").is_some());
    }

    #[test]
    fn a_serve_that_updates_itself_exits_with_its_update_script() {
        let temp = tempfile::tempdir().expect("tempdir");
        let log = ServiceLog::open(temp.path(), LOG_ROTATE_BYTES).expect("open log");
        let node = |serve| ServeOrUpdate {
            serve,
            update: None,
            binary: temp.path().join("mesh-llm.exe"),
            log: log.clone(),
            job: ChildJob::new().expect("job"),
        };
        let handoff = UPDATE_HANDOFF_EXIT_CODE.to_string();
        // Runs until its input closes.
        let script = || {
            Command::new("cmd")
                .args(["/d", "/c", "set /p line= & exit 7"])
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn the script")
        };
        let record = |serve: &Child, script: &Child| {
            let workspace = temp
                .path()
                .join(format!(".mesh-llm-update-{}-1", serve.id()));
            fs::create_dir(&workspace).expect("workspace");
            let pid_file = workspace.join("apply-update.pid");
            fs::write(pid_file, script.id().to_string()).expect("pid file");
        };

        let mut updating = node(cmd(&["exit", &handoff]));
        let mut update = script();
        updating.job.add(&mut update).expect("add the script");
        record(&updating.serve, &update);
        while updating.update.is_none() {
            assert_eq!(updating.try_exit().expect("try_exit"), None);
            std::thread::sleep(Duration::from_millis(20));
        }
        drop(update.stdin.take());
        assert_eq!(wait_for_exit(&mut updating), ServeExit::Failure(Some(7)));
        update.wait().expect("reap the script");

        // The script has ended, and another program got its id.
        let mut updated = node(cmd(&["exit", &handoff]));
        let mut other = script();
        record(&updated.serve, &other);
        assert_eq!(wait_for_exit(&mut updated), ServeExit::Failure(None));
        drop(other.stdin.take());
        other.wait().expect("reap the other program");

        // A new version that failed at once: its script has cleaned up.
        let updated = cmd(&["exit", &handoff]);
        assert_eq!(wait_for_exit(&mut node(updated)), ServeExit::Failure(None));
        let stopped = cmd(&["exit", "0"]);
        assert_eq!(wait_for_exit(&mut node(stopped)), ServeExit::Success);
    }

    /// Two versions of `mesh-llm serve`. The old one hands over to an update
    /// script and exits, as the real one does. The script waits until the
    /// service host has seen that, then installs the new one and runs it.
    const SERVE_STAND_INS: [(&str, &str); 5] = [
        (
            "mesh-llm.cmd",
            "@powershell -NoProfile -ExecutionPolicy Bypass -File \"%~dp0old.ps1\"\r\n",
        ),
        (
            "old.ps1",
            r#"$serve = (Get-CimInstance Win32_Process -Filter "ProcessId=$PID").ParentProcessId
$workspace = New-Item -ItemType Directory "$PSScriptRoot\.mesh-llm-update-$serve-1"
$update = "-NoProfile -ExecutionPolicy Bypass -File `"$PSScriptRoot\update.ps1`" $serve"
$script = Start-Process powershell -NoNewWindow -PassThru -ArgumentList $update
Set-Content "$workspace\apply-update.pid" $script.Id
Set-Content "$PSScriptRoot\script.pid" $script.Id
exit $(if ($env:MESH_LLM_SERVICE_HOST) { 75 } else { 0 })
"#,
        ),
        (
            "update.ps1",
            r#"while (-not (Select-String -Quiet 'exited to update itself' "$PSScriptRoot\service.log")) { Start-Sleep -Milliseconds 100 }
Copy-Item "$PSScriptRoot\new.cmd" "$PSScriptRoot\mesh-llm.cmd"
& "$PSScriptRoot\mesh-llm.cmd" serve
exit $LASTEXITCODE
"#,
        ),
        (
            "new.cmd",
            "@powershell -NoProfile -ExecutionPolicy Bypass -File \"%~dp0new.ps1\"\r\n",
        ),
        (
            "new.ps1",
            r#"Set-Content "$PSScriptRoot\node.pid" $PID
Start-Sleep 120
"#,
        ),
    ];

    // The host joins a kill-on-close job, so it runs in a child process: this
    // same test, with the variable set. `cmd` stands in for the console host,
    // whose exit is how the host learns that the task ended.
    #[test]
    fn an_update_outlives_serve_but_not_the_task() {
        const HOST_DIR: &str = "MESH_LLM_SERVICE_HOST_TEST_DIR";
        if let Some(dir) = std::env::var_os(HOST_DIR) {
            let dir = PathBuf::from(dir);
            let mut log = ServiceLog::open(&dir, LOG_ROTATE_BYTES).expect("open log");
            let binary = dir.join("mesh-llm.cmd");
            host(binary, dir, ServiceEnv::default(), &mut log).expect("host the node");
            return;
        }
        let temp = tempfile::tempdir().expect("tempdir");
        for (name, contents) in SERVE_STAND_INS {
            fs::write(temp.path().join(name), contents).expect("write a stand-in");
        }
        let mut task = Command::new("cmd")
            .args(["/d", "/c"])
            .arg(std::env::current_exe().expect("test binary"))
            .args([
                "--exact",
                "setup::service_host_windows::tests::an_update_outlives_serve_but_not_the_task",
                "--test-threads=1",
            ])
            .env(HOST_DIR, temp.path())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("start the service host");

        let read_pid = |file| -> Option<u32> {
            let pid = fs::read_to_string(temp.path().join(file)).ok()?;
            pid.trim().parse().ok()
        };
        let mut started_after = |before: Option<u32>| {
            let deadline = Instant::now() + Duration::from_secs(60);
            loop {
                if let Some(node) = read_pid("node.pid").filter(|node| Some(*node) != before) {
                    return node;
                }
                let ended = task.try_exit().expect("try_exit");
                let log = || read_log(temp.path(), WINDOWS_SERVICE_LOG_FILE);
                assert_eq!(ended, None, "the service ended first: {}", log());
                assert!(Instant::now() < deadline, "no new version: {}", log());
                std::thread::sleep(Duration::from_millis(100));
            }
        };
        let running = |node| mesh_llm_system::process::process_name_matches(node, "powershell");
        let updated = started_after(None);

        // Someone ends the script, which Windows does not take its node with.
        let script = read_pid("script.pid").expect("the script's id");
        let killed = Command::new("taskkill")
            .args(["/f", "/pid", &script.to_string()])
            .stdout(Stdio::null())
            .status()
            .expect("run taskkill");
        assert!(killed.success(), "taskkill failed: {killed}");
        let restarted = started_after(Some(updated));
        assert!(!running(updated), "two nodes run at the same time");
        assert!(running(restarted));

        task.stop();
        let deadline = Instant::now() + Duration::from_secs(10);
        while running(restarted) {
            assert!(Instant::now() < deadline, "the node outlived its task");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    #[test]
    fn opening_the_log_keeps_the_previous_session() {
        let temp = tempfile::tempdir().expect("tempdir");
        let log_dir = temp.path().join("logs");
        fs::create_dir_all(&log_dir).expect("log dir");
        fs::write(log_dir.join(WINDOWS_SERVICE_LOG_FILE), "last logon\n").expect("seed log");

        let mut log = ServiceLog::open(&log_dir, LOG_ROTATE_BYTES).expect("open log");
        note(&mut log, "this logon");
        drop(log);

        assert_eq!(read_log(&log_dir, PREVIOUS_LOG_FILE), "last logon\n");
        let current = read_log(&log_dir, WINDOWS_SERVICE_LOG_FILE);
        assert!(current.ends_with("] this logon\n"), "{current}");
        assert!(!current.contains("last logon"));
    }

    #[test]
    fn the_log_is_set_aside_once_it_would_pass_its_size() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut log = ServiceLog::open(temp.path(), 16).expect("open log");

        log.write_all(b"first 0123456\n").expect("write");
        log.write_all(b"second 012345\n").expect("write");
        assert_eq!(read_log(temp.path(), PREVIOUS_LOG_FILE), "first 0123456\n");
        assert_eq!(
            read_log(temp.path(), WINDOWS_SERVICE_LOG_FILE),
            "second 012345\n"
        );

        log.write_all(b"third 0123456\n").expect("write");
        assert_eq!(read_log(temp.path(), PREVIOUS_LOG_FILE), "second 012345\n");
        assert_eq!(
            read_log(temp.path(), WINDOWS_SERVICE_LOG_FILE),
            "third 0123456\n"
        );
    }

    #[test]
    fn a_log_that_cannot_be_set_aside_is_retried_after_another_interval() {
        let temp = tempfile::tempdir().expect("tempdir");
        // A rename cannot replace a directory, so the log cannot be set aside.
        fs::create_dir(temp.path().join(PREVIOUS_LOG_FILE)).expect("blocker");
        let mut log = ServiceLog::open(temp.path(), 16).expect("open log");

        log.write_all(b"first 0123456\n").expect("write");
        log.write_all(b"second 012345\n").expect("write");
        let kept = read_log(temp.path(), WINDOWS_SERVICE_LOG_FILE);
        assert!(kept.starts_with("first 0123456\n"), "{kept}");
        assert!(kept.contains("second 012345\n"), "{kept}");
        assert!(
            kept.contains("could not set the previous service log aside"),
            "{kept}"
        );

        fs::remove_dir(temp.path().join(PREVIOUS_LOG_FILE)).expect("unblock");
        // Rotation waits for another interval of growth rather than reopening
        // the file at every write, so this one still lands in the same log.
        log.write_all(b"third 0123456\n").expect("write");
        assert!(!temp.path().join(PREVIOUS_LOG_FILE).exists());
        log.write_all(b"fourth 0123456\n").expect("write");

        let previous = read_log(temp.path(), PREVIOUS_LOG_FILE);
        assert!(previous.ends_with("third 0123456\n"), "{previous}");
        assert_eq!(
            read_log(temp.path(), WINDOWS_SERVICE_LOG_FILE),
            "fourth 0123456\n"
        );
    }

    /// A log that has stopped accepting bytes, as a full disk would.
    struct FailingLog {
        written: usize,
        fails_after: usize,
    }

    impl Write for FailingLog {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            let room = self.fails_after.saturating_sub(self.written);
            if room == 0 {
                return Err(io::Error::other("no space left on device"));
            }
            let accepted = room.min(bytes.len());
            self.written += accepted;
            Ok(accepted)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// The node's output stream, counting what has been read from it.
    struct NodeOutput {
        bytes: io::Cursor<Vec<u8>>,
        read: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Read for NodeOutput {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let count = self.bytes.read(buf)?;
            self.read
                .fetch_add(count, std::sync::atomic::Ordering::SeqCst);
            Ok(count)
        }
    }

    #[test]
    fn a_log_that_cannot_be_written_still_drains_the_node_output() {
        const OUTPUT: usize = 64 * 1024;
        let read = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let output = NodeOutput {
            bytes: io::Cursor::new(vec![b'.'; OUTPUT]),
            read: Arc::clone(&read),
        };
        let log = FailingLog {
            written: 0,
            fails_after: 4096,
        };

        forward(output, log).join().expect("copy thread");

        // The node's pipe is never left full, so its next write returns.
        assert_eq!(
            read.load(std::sync::atomic::Ordering::SeqCst),
            OUTPUT,
            "the whole output should be read away"
        );
    }

    #[test]
    fn the_node_output_reaches_the_log() {
        let temp = tempfile::tempdir().expect("tempdir");
        let log = ServiceLog::open(temp.path(), LOG_ROTATE_BYTES).expect("open log");
        let mut child = Command::new("cmd")
            .args(["/d", "/c", "echo", "out&", "echo", "err", "1>&2"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn cmd");
        let copies = [
            forward(child.stdout.take().expect("stdout"), log.clone()),
            forward(child.stderr.take().expect("stderr"), log.clone()),
        ];
        child.wait().expect("wait for cmd");
        for copy in copies {
            copy.join().expect("copy thread");
        }

        let written = read_log(temp.path(), WINDOWS_SERVICE_LOG_FILE);
        assert!(written.contains("out"), "{written}");
        assert!(written.contains("err"), "{written}");
    }
}
