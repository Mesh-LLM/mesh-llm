//! Goose's desktop application, opened by `mesh-llm goose` where it is the
//! goose to use.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

/// What the application is called where it is installed.
pub(super) const NAME: &str = if cfg!(windows) { "Goose" } else { "Goose.app" };

/// The application to open, or `None` to start `goose session` in the terminal.
///
/// On macOS that is `Goose.app` when it is installed. On Windows the `goose`
/// command comes first, and the application is used when there is no such
/// command: neither its installer nor its ZIP adds one to `PATH`.
pub(super) fn to_open() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        if mesh_llm_system::program::is_launchable("goose") {
            return None;
        }
        // Goose registers `goose://` each time it runs, from any folder. Before
        // its first run, only the installer's own folder is known.
        let registered = mesh_llm_system::program::url_scheme_program("goose");
        let installed = dirs::data_local_dir()
            .map(|folder| folder.join("Programs").join("Goose").join("Goose.exe"));
        first_goose([registered, installed])
    }
    #[cfg(not(windows))]
    {
        let app = Path::new("/Applications/Goose.app");
        app.exists().then(|| app.to_path_buf())
    }
}

/// The first of `candidates` that is there and is Goose, not another program
/// that opens `goose://`.
#[cfg(windows)]
fn first_goose(candidates: impl IntoIterator<Item = Option<PathBuf>>) -> Option<PathBuf> {
    candidates.into_iter().flatten().find(|program| {
        program.is_absolute()
            && program
                .file_name()
                .is_some_and(|name| name.eq_ignore_ascii_case("Goose.exe"))
            && program.is_file()
    })
}

/// What to say about the node started for the application, which outlives this
/// launcher. `mesh-llm stop` does not stop a client node like this one.
pub(super) fn node_left_running(pid: u32) -> String {
    let stop = if cfg!(windows) {
        format!("taskkill /F /T /PID {pid}")
    } else {
        format!("kill {pid}")
    };
    format!("mesh-llm node running in background; stop it with `{stop}`")
}

/// Open `app` on the mesh provider with `model`, without waiting for it.
pub(super) fn open(app: &Path, model: &str) -> Result<()> {
    #[cfg(windows)]
    let mut command = {
        let mut command = Command::new(app);
        command
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        command
    };
    // `open` detaches the app, so its exit status is unobservable and no code is
    // propagated; blocking on a GUI app (`open -W`) would pin the terminal for
    // the whole session.
    #[cfg(not(windows))]
    let mut command = {
        let mut command = Command::new("open");
        command.arg("-a").arg(app);
        command
    };
    command
        .env("GOOSE_PROVIDER", "mesh")
        .env("GOOSE_MODEL", model)
        .spawn()
        .with_context(|| format!("open {}", app.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    use super::first_goose;
    use super::node_left_running;

    #[test]
    fn the_node_left_running_comes_with_the_command_that_stops_it() {
        let said = node_left_running(4242);
        assert!(said.contains("4242`"), "{said}");
        assert!(!said.contains("mesh-llm stop"), "{said}");
    }

    #[cfg(windows)]
    #[test]
    fn only_an_existing_goose_program_is_opened() {
        let root = tempfile::tempdir().unwrap();
        let other = root.path().join("browser.exe");
        let goose = root.path().join("goose.EXE");
        for program in [&other, &goose] {
            std::fs::write(program, "").unwrap();
        }
        let removed = root.path().join("removed").join("Goose.exe");

        assert_eq!(first_goose([None, None]), None);
        assert_eq!(first_goose([Some("Goose.exe".into())]), None);
        assert_eq!(
            first_goose([Some(other.clone()), Some(removed.clone())]),
            None
        );
        assert_eq!(
            first_goose([Some(other), Some(removed), Some(goose.clone())]),
            Some(goose)
        );
    }
}
