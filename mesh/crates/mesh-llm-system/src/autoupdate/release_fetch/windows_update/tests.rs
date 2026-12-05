use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use tempfile::TempDir;

use super::super::{NATIVE_RUNTIMES_DIR_NAME, PRODUCT_MANIFEST_NAME, collect_bundle_files};
use super::{PostInstallAction, WindowsUpdate, mesh_binary_name};
use crate::backend::BinaryFlavor;

const OLD_VERSION: &str = "0.80.0";
const NEW_VERSION: &str = "0.81.0";
const HELPER_TIMEOUT: Duration = Duration::from_secs(60);

#[test]
fn windows_handoff_installs_the_composed_product_and_cleans_up() -> Result<()> {
    let fixture = UpdateFixture::new()?;
    let staged = collect_bundle_files(&fixture.extracted, BinaryFlavor::Cpu)?;

    let status = fixture.launch(&staged)?.wait_for_exit()?;

    assert!(status.success(), "Windows update exited with {status}");
    fixture.assert_installed_product(NEW_VERSION, OLD_VERSION)?;
    assert!(!fixture.workspace.exists());
    Ok(())
}

#[test]
fn windows_handoff_restores_the_previous_product_after_a_partial_swap() -> Result<()> {
    let fixture = UpdateFixture::new()?;
    let staged = collect_bundle_files(&fixture.extracted, BinaryFlavor::Cpu)?;
    // Fail after the host and runtime tree have both moved into place.
    assert_eq!(
        staged.last().map(String::as_str),
        Some(PRODUCT_MANIFEST_NAME)
    );
    fs::remove_file(fixture.extracted.join(PRODUCT_MANIFEST_NAME))?;

    let status = fixture.launch(&staged)?.wait_for_exit()?;

    assert!(
        !status.success(),
        "Windows update accepted a missing manifest"
    );
    fixture.assert_installed_product(OLD_VERSION, NEW_VERSION)?;
    assert!(!fixture.workspace.exists());
    Ok(())
}

struct UpdateFixture {
    _root: TempDir,
    install_dir: PathBuf,
    workspace: PathBuf,
    extracted: PathBuf,
}

impl UpdateFixture {
    fn new() -> Result<Self> {
        // Exercise the path quoting in the generated PowerShell script.
        let root = tempfile::Builder::new()
            .prefix("mesh windows' update ")
            .tempdir()?;
        let install_dir = root.path().join("install");
        let workspace = install_dir.join(".mesh-llm-update-test");
        let extracted = workspace.join("bundle");
        write_product(&install_dir, OLD_VERSION)?;
        write_product(&extracted, NEW_VERSION)?;
        fs::write(install_dir.join("user-settings.txt"), "retain")?;
        Ok(Self {
            _root: root,
            install_dir,
            workspace,
            extracted,
        })
    }

    fn launch(&self, staged_files: &[String]) -> Result<UpdateChild> {
        // The real updater's caller exits before PowerShell starts the swap.
        let mut caller = UpdateChild(
            Command::new(std::env::current_exe()?)
                .arg("--list")
                .stdout(Stdio::null())
                .spawn()?,
        );
        assert!(caller.wait_for_exit()?.success());
        let caller_pid = caller.0.id();
        drop(caller);
        let child = WindowsUpdate {
            exe: &self.install_dir.join(mesh_binary_name()),
            install_dir: &self.install_dir,
            workspace: &self.workspace,
            extracted: &self.extracted,
            backup: &self.workspace.join("backup"),
            staged_files,
        }
        .launch(PostInstallAction::ExitAfterInstall, caller_pid)?;
        Ok(UpdateChild(child))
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

fn runtime_directory(version: &str) -> PathBuf {
    Path::new(NATIVE_RUNTIMES_DIR_NAME).join(format!("runtime-{version}"))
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
