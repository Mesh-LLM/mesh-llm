use std::fs;
use std::io::{self, Read, Write};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::{AsRawHandle, OwnedHandle};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use tempfile::TempDir;
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, JOBOBJECT_BASIC_ACCOUNTING_INFORMATION,
    JobObjectBasicAccountingInformation, QueryInformationJobObject, TerminateJobObject,
};

use super::super::{
    NATIVE_RUNTIMES_DIR_NAME, PRODUCT_MANIFEST_NAME, ReleaseInfo, UPDATE_RECOVERY_MARKER,
    collect_bundle_files, finish_bundle_install, install_native_runtime_after_update,
};
use super::{
    PostInstallAction, WindowsUpdate, mesh_binary_name, remove_other_runtimes, write_script,
};
use crate::backend::BinaryFlavor;
use crate::native_runtime_install::{
    MESH_NATIVE_RUNTIME_CACHE_DIR_ENV, current_runtime_release, native_runtime_cache,
};
use crate::process_lifetime::kill_on_close_job;

const OLD_VERSION: &str = "0.80.0";
const NEW_VERSION: &str = "0.81.0";
const HELPER_TIMEOUT: Duration = Duration::from_secs(60);
const WAITING_MESSAGE: &str = "Waiting for MeshLLM to exit before installing the update.";
const FIXTURE_ROOT: &str = "MESH_LLM_WINDOWS_UPDATE_FIXTURE_ROOT";
const FIXTURE_MISSING_MANIFEST: &str = "MESH_LLM_WINDOWS_UPDATE_FIXTURE_MISSING_MANIFEST";
/// Holds the pinned runtime version. Without it, reading the pin fails.
const FIXTURE_PIN_FILE: &str = "pinned-runtime";

#[test]
fn windows_handoff_installs_the_composed_product_and_cleans_up() -> Result<()> {
    let fixture = UpdateFixture::new()?;
    let stderr = fixture.run_live_handoff(false)?;

    assert!(stderr.is_empty(), "Windows update reported: {stderr}");
    fixture.assert_installed_product(NEW_VERSION, OLD_VERSION)?;
    assert!(!fixture.workspace.exists());
    Ok(())
}

#[test]
fn windows_handoff_installs_under_a_non_ascii_path() -> Result<()> {
    // Windows PowerShell 5.1 garbles this path unless the script has a BOM.
    let fixture = UpdateFixture::with_prefix("mesh update Jérôme ")?;
    let stderr = fixture.run_live_handoff(false)?;

    assert!(stderr.is_empty(), "Windows update reported: {stderr}");
    fixture.assert_installed_product(NEW_VERSION, OLD_VERSION)?;
    assert!(!fixture.workspace.exists());
    Ok(())
}

#[test]
fn windows_handoff_installs_under_a_path_with_typographic_quotes() -> Result<()> {
    let fixture = UpdateFixture::with_prefix("mesh l\u{2019}atelier \u{2018}\u{201A}\u{201B} ")?;
    let stderr = fixture.run_live_handoff(false)?;

    assert!(stderr.is_empty(), "Windows update reported: {stderr}");
    fixture.assert_installed_product(NEW_VERSION, OLD_VERSION)?;
    assert!(!fixture.workspace.exists());
    Ok(())
}

#[test]
fn windows_handoff_installs_under_a_path_with_brackets() -> Result<()> {
    // PowerShell reads them as a pattern unless the path is given as literal.
    let fixture = UpdateFixture::with_prefix("mesh update [atelier] ")?;
    let stderr = fixture.run_live_handoff(false)?;

    assert!(stderr.is_empty(), "Windows update reported: {stderr}");
    fixture.assert_installed_product(NEW_VERSION, OLD_VERSION)?;
    assert!(!fixture.workspace.exists());
    Ok(())
}

#[test]
fn windows_handoff_restarts_with_the_arguments_it_was_given() -> Result<()> {
    let restart_args = [
        "serve",
        "--auto-update",
        "it's",
        "PC de l\u{2019}atelier",
        "\u{2018}a\u{2019} \u{201A}b\u{201B} \u{2019}'\u{2019}",
    ]
    .map(String::from);
    let fixture = UpdateFixture::new()?;
    let staged = staged_files(&fixture.extracted, false)?;
    let update = WindowsUpdate {
        exe: &fixture.install_dir.join(mesh_binary_name()),
        install_dir: &fixture.install_dir,
        workspace: &fixture.workspace,
        extracted: &fixture.extracted,
        backup: &fixture.workspace.join("backup"),
        staged_files: &staged,
    };
    let script = update.script(
        PostInstallAction::RestartCurrentProcess,
        exited_process_id()?,
        &restart_args,
    )?;
    // The fixture's binary cannot run: record the arguments it would get.
    let restart = "& $exePath @args";
    assert_eq!(script.matches(restart).count(), 2);
    let script = script.replace(
        restart,
        "[System.IO.File]::WriteAllLines($env:MESH_LLM_TEST_RESTART_ARGS, [string[]]$args)",
    );
    let script_path = fixture.workspace.join("apply-update.ps1");
    write_script(&script_path, &script)?;
    let received_path = fixture.root.path().join("restart-args.txt");
    let stderr_path = fixture.root.path().join("updater.stderr");
    let status = UpdateChild(
        Command::new("powershell")
            .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
            .arg(&script_path)
            .env("MESH_LLM_TEST_RESTART_ARGS", &received_path)
            .stdout(Stdio::null())
            .stderr(fs::File::create(&stderr_path)?)
            .spawn()?,
    )
    .wait_for_exit()?;

    let stderr = read_captured_stderr(&stderr_path)?;
    assert!(status.success(), "{stderr}");
    fixture.assert_installed_product(NEW_VERSION, OLD_VERSION)?;
    let received = fs::read_to_string(&received_path)?;
    assert_eq!(received.lines().collect::<Vec<_>>(), restart_args);
    Ok(())
}

#[test]
fn windows_update_removes_old_runtimes_but_not_a_pinned_one() -> Result<()> {
    let fixture = UpdateFixture::new()?;
    let old = write_cached_runtime(&fixture.runtime_cache(), "0.0.9")?;
    let pinned = write_cached_runtime(&fixture.runtime_cache(), "0.0.16")?;
    let current = write_cached_runtime(&fixture.runtime_cache(), current_runtime_release())?;
    fs::write(fixture.root.path().join(FIXTURE_PIN_FILE), "0.0.16")?;

    fixture.run_live_handoff(false)?;

    assert!(!old.exists());
    assert!(pinned.join("backend.dll").exists());
    assert!(current.join("backend.dll").exists());
    Ok(())
}

#[test]
fn windows_update_removes_no_runtime_when_the_pin_cannot_be_read() -> Result<()> {
    let fixture = UpdateFixture::new()?;
    let old = write_cached_runtime(&fixture.runtime_cache(), "0.0.9")?;

    fixture.run_live_handoff(false)?;

    assert!(old.join("backend.dll").exists());
    Ok(())
}

#[test]
fn a_native_runtime_that_a_node_has_loaded_stays_whole() -> Result<()> {
    let root = tempfile::tempdir()?;
    let cache = native_runtime_cache(Some(root.path()))?;
    let loaded = write_cached_runtime(root.path(), "0.0.16")?;
    let old = write_cached_runtime(root.path(), "0.0.9")?;
    // A running cmd.exe stands in for a loaded library: Windows holds both alike.
    let library = loaded.join("lib").join("loaded.exe");
    fs::copy(
        std::env::var_os("ComSpec").context("missing ComSpec")?,
        &library,
    )?;
    let mut node = UpdateChild(
        Command::new(&library)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()?,
    );

    remove_other_runtimes(&cache, "0.0.17", None)?;
    assert!(loaded.join("backend.dll").exists());
    assert!(!old.exists());

    drop(node.0.stdin.take());
    node.wait_for_exit()?;
    remove_other_runtimes(&cache, "0.0.17", None)?;
    assert!(!loaded.exists());
    Ok(())
}

#[test]
fn windows_handoff_restores_the_previous_product_after_a_partial_swap() -> Result<()> {
    let fixture = UpdateFixture::new()?;
    let stderr = fixture.run_live_handoff(true)?;
    assert_manifest_move_failed(&stderr);
    fixture.assert_installed_product(OLD_VERSION, NEW_VERSION)?;
    assert!(!fixture.workspace.exists());
    Ok(())
}

#[test]
fn windows_handoff_restores_a_runtime_that_was_backed_up_half_way() -> Result<()> {
    let fixture = UpdateFixture::new()?;
    let held = open_denying_moves(&runtime_library(&fixture.install_dir, OLD_VERSION))?;
    let stderr = fixture.run_live_handoff(false)?;
    drop(held);
    assert!(!stderr.is_empty(), "the update should have failed");
    fixture.assert_installed_product(OLD_VERSION, NEW_VERSION)?;
    assert!(!fixture.workspace.exists());
    Ok(())
}

#[test]
fn windows_handoff_removes_a_runtime_that_was_installed_half_way() -> Result<()> {
    let fixture = UpdateFixture::new()?;
    let held = open_denying_moves(&runtime_library(&fixture.extracted, NEW_VERSION))?;
    let stderr = fixture.run_live_handoff(false)?;
    drop(held);
    assert!(
        stderr.contains(&format!(
            "Failed to move staged update entry '{NATIVE_RUNTIMES_DIR_NAME}'."
        )),
        "{stderr}"
    );
    fixture.assert_installed_product(OLD_VERSION, NEW_VERSION)?;
    // Only the held file is left, and a later update may remove it.
    assert!(!fixture.workspace.join(UPDATE_RECOVERY_MARKER).exists());
    Ok(())
}

#[test]
fn windows_handoff_keeps_backups_when_restore_fails() -> Result<()> {
    let fixture = UpdateFixture::new()?;
    let staged = staged_files(&fixture.extracted, true)?;
    let exe = fixture.install_dir.join(mesh_binary_name());
    let backup = fixture.workspace.join("backup");
    let update = WindowsUpdate {
        exe: &exe,
        install_dir: &fixture.install_dir,
        workspace: &fixture.workspace,
        extracted: &fixture.extracted,
        backup: &backup,
        staged_files: &staged,
    };
    // Inject a restore failure at the first attempted backup move.
    let script = update.script(
        PostInstallAction::ExitAfterInstall,
        exited_process_id()?,
        &[],
    )?;
    let restore = "Move-Item -Force -LiteralPath $backupPath -Destination $dest";
    assert_eq!(script.matches(restore).count(), 1);
    let script = script.replace(restore, "throw 'Injected backup restore failure.'");
    let script_path = fixture.workspace.join("apply-update.ps1");
    write_script(&script_path, &script)?;
    let stderr_path = fixture.root.path().join("updater.stderr");
    let status = UpdateChild(
        Command::new("powershell")
            .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
            .arg(&script_path)
            .stdout(Stdio::null())
            .stderr(fs::File::create(&stderr_path)?)
            .spawn()?,
    )
    .wait_for_exit()?;
    assert!(!status.success());
    let stderr = read_captured_stderr(&stderr_path)?;
    assert_manifest_move_failed(&stderr);
    assert!(
        stderr.contains("Windows update rollback failed."),
        "{stderr}"
    );
    assert!(
        stderr.contains(fixture.workspace.to_string_lossy().as_ref()),
        "{stderr}"
    );
    assert!(fixture.workspace.join(UPDATE_RECOVERY_MARKER).is_file());
    assert_eq!(
        fs::read_to_string(backup.join(mesh_binary_name()))?,
        format!("host {OLD_VERSION}")
    );
    Ok(())
}

#[test]
fn windows_handoff_starts_the_previous_version_after_a_failed_update() -> Result<()> {
    let fixture = UpdateFixture::new()?;
    let (stdout, stderr) = fixture.run_restarting_handoff(&fixture.install_dir, true)?;
    assert!(stdout.contains("started-1"), "{stdout}{stderr}");
    assert!(!stdout.contains("marked"), "the recovery marker was left");
    assert_manifest_move_failed(&stderr);
    assert!(
        fixture
            .install_dir
            .join(runtime_directory(OLD_VERSION))
            .exists()
    );
    assert!(!fixture.workspace.exists());
    Ok(())
}

/// The script waits for the node it started. When both are ended together, only
/// a workspace without the marker is removed later.
#[test]
fn windows_handoff_leaves_no_marker_while_the_new_version_runs() -> Result<()> {
    let fixture = UpdateFixture::new()?;
    let (stdout, stderr) = fixture.run_restarting_handoff(&fixture.extracted, false)?;
    assert!(stdout.contains("started-1"), "{stdout}{stderr}");
    assert!(!stdout.contains("marked"), "the recovery marker was left");
    assert!(stderr.is_empty(), "Windows update reported: {stderr}");
    assert!(
        fixture
            .install_dir
            .join(runtime_directory(NEW_VERSION))
            .exists()
    );
    assert!(!fixture.workspace.exists());
    Ok(())
}

/// The marker is gone by then, and the backups are needed once more.
#[test]
fn windows_handoff_keeps_backups_when_neither_version_can_be_started() -> Result<()> {
    let fixture = UpdateFixture::new()?;
    let restore = "Move-Item -Force -LiteralPath $backupPath -Destination $dest";
    // The new version is a text file, which Windows cannot run.
    let (_, stderr, status) = fixture.run_script(false, |script| {
        assert_eq!(script.matches(restore).count(), 1);
        script.replace(restore, "throw 'Injected backup restore failure.'")
    })?;
    assert!(!status.success());
    assert!(
        stderr.contains("Windows update rollback failed."),
        "{stderr}"
    );
    assert!(fixture.workspace.join(UPDATE_RECOVERY_MARKER).is_file());
    Ok(())
}

#[test]
#[ignore = "runs in a fixture subprocess"]
fn updater_caller() -> Result<()> {
    let mut input = io::stdin().lock();
    // The parent assigns this caller to the job before allowing it to spawn.
    input.read_exact(&mut [0])?;
    let root = PathBuf::from(std::env::var_os(FIXTURE_ROOT).context("missing fixture root")?);
    let install_dir = root.join("install");
    let workspace = install_dir.join(".mesh-llm-update-test");
    let extracted = workspace.join("bundle");
    let missing_manifest = std::env::var_os(FIXTURE_MISSING_MANIFEST).is_some();
    let staged = staged_files(&extracted, missing_manifest)?;
    let exe = install_dir.join(mesh_binary_name());
    let _installed_file = open_denying_moves(&exe)?;
    finish_bundle_install(
        &exe,
        &install_dir,
        &workspace,
        &extracted,
        &workspace.join("backup"),
        &staged,
        PostInstallAction::ExitAfterInstall,
    )?;
    // The parent gives this process a runtime cache of its own.
    std::env::var_os(MESH_NATIVE_RUNTIME_CACHE_DIR_ENV).context("missing runtime cache")?;
    let release = ReleaseInfo::with_assets("v0.81.0", NEW_VERSION, &[]);
    tokio::runtime::Builder::new_current_thread()
        .build()?
        .block_on(install_native_runtime_after_update(
            &install_dir,
            &release,
            &workspace,
            || Ok(Some(fs::read_to_string(root.join(FIXTURE_PIN_FILE))?)),
        ));
    // Keep the process and its file handle alive until the parent closes stdin.
    io::copy(&mut input, &mut io::sink())?;
    Ok(())
}

/// Opens a file as a live executable is: it can be read, not renamed or deleted.
fn open_denying_moves(path: &Path) -> io::Result<fs::File> {
    const FILE_SHARE_READ: u32 = 1;
    fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .open(path)
}

/// The id of a process that has ended, for a script that must not wait.
fn exited_process_id() -> Result<u32> {
    let mut process = UpdateChild(
        Command::new(std::env::current_exe()?)
            .arg("--list")
            .stdout(Stdio::null())
            .spawn()?,
    );
    assert!(process.wait_for_exit()?.success());
    Ok(process.0.id())
}

fn staged_files(extracted: &Path, missing_manifest: bool) -> Result<Vec<String>> {
    let staged = collect_bundle_files(extracted, BinaryFlavor::Cpu)?;
    if missing_manifest {
        // Fail after the host and runtime tree have both moved into place.
        assert_eq!(
            staged.last().map(String::as_str),
            Some(PRODUCT_MANIFEST_NAME)
        );
        fs::remove_file(extracted.join(PRODUCT_MANIFEST_NAME))?;
    }
    Ok(staged)
}

fn assert_manifest_move_failed(stderr: &str) {
    assert!(
        stderr.contains(&format!(
            "Failed to move staged update entry '{PRODUCT_MANIFEST_NAME}'."
        )),
        "{stderr}"
    );
}

fn read_captured_stderr(path: &Path) -> Result<String> {
    // Windows PowerShell can emit localized diagnostics in the console code page.
    Ok(String::from_utf8_lossy(&fs::read(path)?).into_owned())
}

struct UpdateFixture {
    root: TempDir,
    install_dir: PathBuf,
    workspace: PathBuf,
    extracted: PathBuf,
}

impl UpdateFixture {
    fn new() -> Result<Self> {
        // Exercise the path quoting in the generated PowerShell script.
        Self::with_prefix("mesh windows' update ")
    }

    fn with_prefix(prefix: &str) -> Result<Self> {
        let root = tempfile::Builder::new().prefix(prefix).tempdir()?;
        let install_dir = root.path().join("install");
        let workspace = install_dir.join(".mesh-llm-update-test");
        let extracted = workspace.join("bundle");
        write_product(&install_dir, OLD_VERSION)?;
        write_product(&extracted, NEW_VERSION)?;
        fs::write(install_dir.join("user-settings.txt"), "retain")?;
        Ok(Self {
            root,
            install_dir,
            workspace,
            extracted,
        })
    }

    /// Runs the script that updates and starts the node again. cmd.exe stands in
    /// for the version in `stand_in`, to see that it was started. Returns what
    /// the script printed.
    fn run_restarting_handoff(
        &self,
        stand_in: &Path,
        missing_manifest: bool,
    ) -> Result<(String, String)> {
        let cmd = std::env::var_os("ComSpec").context("missing ComSpec")?;
        fs::copy(cmd, stand_in.join(mesh_binary_name()))?;
        let marker = Path::new(".mesh-llm-update-test").join(UPDATE_RECOVERY_MARKER);
        let (stdout, stderr, status) = self.run_script(missing_manifest, |script| {
            let args = script
                .lines()
                .find(|line| line.starts_with("$args = "))
                .expect("script arguments");
            let probe = format!(
                "$args = @('/d', '/c', 'echo started-%MESH_LLM_SELF_UPDATE_ATTEMPTED%& (if exist {} echo marked)& exit 7')",
                marker.display()
            );
            script.replace(args, &probe)
        })?;
        assert_eq!(status.code(), Some(7), "{stderr}");
        Ok((stdout, stderr))
    }

    /// Runs the script of an update that starts the node again, after `edit`.
    fn run_script(
        &self,
        missing_manifest: bool,
        edit: impl FnOnce(&str) -> String,
    ) -> Result<(String, String, ExitStatus)> {
        let staged = staged_files(&self.extracted, missing_manifest)?;
        let update = WindowsUpdate {
            exe: &self.install_dir.join(mesh_binary_name()),
            install_dir: &self.install_dir,
            workspace: &self.workspace,
            extracted: &self.extracted,
            backup: &self.workspace.join("backup"),
            staged_files: &staged,
        };
        let script = update.script(
            PostInstallAction::RestartCurrentProcess,
            exited_process_id()?,
            &[],
        )?;
        let script_path = self.workspace.join("apply-update.ps1");
        write_script(&script_path, &edit(&script))?;
        let stdout_path = self.root.path().join("updater.stdout");
        let stderr_path = self.root.path().join("updater.stderr");
        let status = UpdateChild(
            Command::new("powershell")
                .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
                .arg(&script_path)
                .current_dir(&self.install_dir)
                // Only the script may set it, or the checks prove nothing.
                .env_remove("MESH_LLM_SELF_UPDATE_ATTEMPTED")
                .stdout(fs::File::create(&stdout_path)?)
                .stderr(fs::File::create(&stderr_path)?)
                .spawn()?,
        )
        .wait_for_exit()?;
        Ok((
            read_captured_stderr(&stdout_path)?,
            read_captured_stderr(&stderr_path)?,
            status,
        ))
    }

    fn runtime_cache(&self) -> PathBuf {
        self.root.path().join("cache")
    }

    fn run_live_handoff(&self, missing_manifest: bool) -> Result<String> {
        let (_, module) = module_path!()
            .split_once("::")
            .context("fixture module path")?;
        let stdout_path = self.root.path().join("caller.stdout");
        let stderr_path = self.root.path().join("caller.stderr");
        let mut command = Command::new(std::env::current_exe()?);
        command
            .args(["--ignored", "--exact", &format!("{module}::updater_caller")])
            .env(FIXTURE_ROOT, self.root.path())
            .env(MESH_NATIVE_RUNTIME_CACHE_DIR_ENV, self.runtime_cache())
            .env_remove(FIXTURE_MISSING_MANIFEST)
            .stdin(Stdio::piped())
            .stdout(fs::File::create(&stdout_path)?)
            .stderr(fs::File::create(&stderr_path)?);
        if missing_manifest {
            command.env(FIXTURE_MISSING_MANIFEST, "1");
        }
        let mut caller = UpdateChild(command.spawn()?);
        let job = UpdateJob::new(&caller.0)?;
        let mut input = caller.0.stdin.take().context("fixture stdin")?;
        input.write_all(&[1])?;
        wait_for("updater to wait for the caller", || {
            if let Some(status) = caller.0.try_wait()? {
                let stderr = read_captured_stderr(&stderr_path)?;
                bail!("caller exited before handoff with {status}: {stderr}");
            }
            Ok(fs::read_to_string(&stdout_path)?.contains(WAITING_MESSAGE))
        })?;
        let script = fs::read_to_string(self.workspace.join("apply-update.ps1"))?;
        let expected_wait_pid = format!("$waitPid = {}", caller.0.id());
        assert!(
            script.lines().any(|line| line == expected_wait_pid),
            "handoff did not wait for the process holding the installed executable"
        );
        self.assert_installed_product(OLD_VERSION, NEW_VERSION)?;
        assert!(!self.workspace.join("backup").exists());
        // The caller owns the Windows file lock until it leaves the fixture.
        drop(input);
        assert!(caller.wait_for_exit()?.success());
        job.wait_for_exit()?;
        read_captured_stderr(&stderr_path)
    }

    fn assert_installed_product(&self, present: &str, absent: &str) -> Result<()> {
        for (relative, expected) in product_files(present) {
            let path = self.install_dir.join(relative);
            let bytes = fs::read_to_string(&path)
                .with_context(|| format!("read installed fixture {}", path.display()))?;
            assert_eq!(bytes, expected, "{}", path.display());
        }
        assert!(!self.install_dir.join(runtime_directory(absent)).exists());
        assert_eq!(
            fs::read_to_string(self.install_dir.join("user-settings.txt"))?,
            "retain"
        );
        Ok(())
    }
}

/// A cached runtime of `version`, whose first file by name is `backend.dll`.
fn write_cached_runtime(cache: &Path, version: &str) -> Result<PathBuf> {
    let runtime = cache.join(version).join("runtime");
    fs::create_dir_all(runtime.join("lib"))?;
    fs::write(runtime.join("backend.dll"), version)?;
    Ok(runtime)
}

fn runtime_directory(version: &str) -> PathBuf {
    Path::new(NATIVE_RUNTIMES_DIR_NAME).join(format!("runtime-{version}"))
}

fn runtime_library(directory: &Path, version: &str) -> PathBuf {
    directory
        .join(runtime_directory(version))
        .join("bin")
        .join("ggml.dll")
}

fn product_files(version: &str) -> [(PathBuf, String); 5] {
    let runtime = runtime_directory(version);
    [
        (mesh_binary_name().into(), format!("host {version}")),
        (PRODUCT_MANIFEST_NAME.into(), format!("product {version}")),
        ("host-imports.json".into(), format!("imports {version}")),
        (runtime.join("manifest.json"), format!("runtime {version}")),
        (
            runtime.join("bin").join("ggml.dll"),
            format!("dll {version}"),
        ),
    ]
}

fn write_product(directory: &Path, version: &str) -> Result<()> {
    for (relative, contents) in product_files(version) {
        let path = directory.join(relative);
        fs::create_dir_all(path.parent().expect("fixture file has a parent"))?;
        fs::write(path, contents)?;
    }
    Ok(())
}

struct UpdateChild(Child);

struct UpdateJob(OwnedHandle);

impl UpdateJob {
    fn new(caller: &Child) -> Result<Self> {
        let job = kill_on_close_job().context("create Windows update test job")?;
        // SAFETY: both handles are live, and the caller is waiting for stdin.
        if unsafe { AssignProcessToJobObject(job.as_raw_handle(), caller.as_raw_handle()) } == 0 {
            return Err(io::Error::last_os_error()).context("assign caller to Windows update job");
        }
        Ok(Self(job))
    }

    fn wait_for_exit(&self) -> Result<()> {
        wait_for("Windows update process tree to exit", || {
            let mut accounting = JOBOBJECT_BASIC_ACCOUNTING_INFORMATION::default();
            let size = u32::try_from(std::mem::size_of_val(&accounting))?;
            // SAFETY: the job handle is live and the writable output matches the class.
            let queried = unsafe {
                QueryInformationJobObject(
                    self.0.as_raw_handle(),
                    JobObjectBasicAccountingInformation,
                    (&mut accounting as *mut JOBOBJECT_BASIC_ACCOUNTING_INFORMATION).cast(),
                    size,
                    std::ptr::null_mut(),
                )
            };
            if queried == 0 {
                return Err(io::Error::last_os_error()).context("query Windows update job");
            }
            Ok(accounting.ActiveProcesses == 0)
        })
    }
}

impl Drop for UpdateJob {
    fn drop(&mut self) {
        // SAFETY: the handle owns this test's process tree only.
        let _ = unsafe { TerminateJobObject(self.0.as_raw_handle(), 1) };
        if let Err(error) = self.wait_for_exit() {
            eprintln!("Windows update test process cleanup failed: {error:#}");
        }
    }
}

fn wait_for(description: &str, mut ready: impl FnMut() -> Result<bool>) -> Result<()> {
    let deadline = Instant::now() + HELPER_TIMEOUT;
    while !ready()? {
        if Instant::now() >= deadline {
            bail!("timed out waiting for {description}");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Ok(())
}

impl UpdateChild {
    fn wait_for_exit(&mut self) -> Result<ExitStatus> {
        let deadline = Instant::now() + HELPER_TIMEOUT;
        loop {
            if let Some(status) = self.0.try_wait()? {
                return Ok(status);
            }
            if Instant::now() >= deadline {
                bail!("Windows update test child {} timed out", self.0.id());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

impl Drop for UpdateChild {
    fn drop(&mut self) {
        if self.0.kill().is_ok() {
            let _ = self.0.wait();
        }
    }
}
