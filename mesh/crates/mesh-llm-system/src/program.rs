//! Starting a program by its name, the way a shell does.

use std::ffi::{OsStr, OsString};

/// What to give `Command::new` to start `name`.
///
/// On Windows `Command::new("npx")` only looks for `npx.exe`, while tools
/// installed by npm are batch files, which a shell finds through `PATHEXT`.
/// So a bare name that is no `.exe` in the path, but is an `npx.cmd`, becomes
/// the full path of that file. `Command` then runs it through `cmd.exe`, quotes
/// its arguments, and refuses the ones it cannot quote.
///
/// Every other name comes back unchanged. That includes a name `Command`
/// already finds, so the program it starts today stays the same, and a name
/// with a folder: that file is started, never another one beside it.
///
/// `child_path` is the `PATH` set on the command, when it has its own.
pub fn launchable_program(name: &str, child_path: Option<&OsStr>) -> OsString {
    #[cfg(windows)]
    if let Some(script) = windows::find_script(
        name,
        &windows::search_folders(child_path),
        std::env::var_os("PATHEXT").as_deref(),
    ) {
        return script.into();
    }
    #[cfg(not(windows))]
    let _ = child_path;
    name.into()
}

#[cfg(windows)]
mod windows {
    use std::ffi::OsStr;
    use std::path::{Path, PathBuf};

    /// The folders `Command` searches, in its order: the command's own `PATH`,
    /// this program's folder, then our `PATH`.
    pub(super) fn search_folders(child_path: Option<&OsStr>) -> Vec<PathBuf> {
        let ours = std::env::var_os("PATH");
        let program = std::env::current_exe().ok();
        let folders = |paths: &OsStr| std::env::split_paths(paths).collect::<Vec<_>>();
        child_path
            .map(folders)
            .into_iter()
            .flatten()
            .chain(program.as_deref().and_then(Path::parent).map(PathBuf::from))
            .chain(ours.as_deref().map(folders).into_iter().flatten())
            .filter(|folder| !folder.as_os_str().is_empty())
            .collect()
    }

    /// The first `name.cmd`, `name.bat` or `name.com` in `folders`, unless
    /// `Command` finds `name` by itself.
    pub(super) fn find_script(
        name: &str,
        folders: &[PathBuf],
        pathext: Option<&OsStr>,
    ) -> Option<PathBuf> {
        if Path::new(name).file_name() != Some(OsStr::new(name)) {
            return None;
        }
        // `Command` adds `.exe` only to a name without a dot. An app execution
        // alias is a link that cannot be followed, so do not follow it.
        let found_by_command = if name.contains('.') {
            name.to_string()
        } else {
            format!("{name}.exe")
        };
        if folders
            .iter()
            .any(|folder| folder.join(&found_by_command).symlink_metadata().is_ok())
        {
            return None;
        }
        let extensions = script_extensions(pathext);
        folders.iter().find_map(|folder| {
            extensions
                .iter()
                .map(|extension| folder.join(format!("{name}{extension}")))
                .find(|path| path.is_file())
        })
    }

    /// The extensions of `PATHEXT` that `Command` can start. Others, such as
    /// `.js`, need a program of their own.
    fn script_extensions(pathext: Option<&OsStr>) -> Vec<String> {
        let pathext = pathext.map_or_else(
            || ".COM;.EXE;.BAT;.CMD".to_string(),
            |value| value.to_string_lossy().into_owned(),
        );
        pathext
            .split(';')
            .map(|extension| extension.trim().to_ascii_lowercase())
            .filter(|extension| matches!(extension.as_str(), ".com" | ".bat" | ".cmd"))
            .collect()
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::{launchable_program, windows::find_script};
    use std::ffi::OsStr;
    use std::path::PathBuf;
    use std::process::Command;

    /// Two folders of a path, with these files in each.
    fn folders(files: [&[(&str, &str)]; 2]) -> (tempfile::TempDir, Vec<PathBuf>) {
        let root = tempfile::tempdir().unwrap();
        let folders = ["first folder", "second"].map(|name| root.path().join(name));
        for (folder, files) in folders.iter().zip(files) {
            std::fs::create_dir(folder).unwrap();
            for (name, contents) in files {
                std::fs::write(folder.join(name), contents).unwrap();
            }
        }
        (root, folders.to_vec())
    }

    #[test]
    fn a_batch_file_is_started_by_its_bare_name_with_its_arguments() {
        let (_root, folders) = folders([
            &[
                // What npm writes beside the batch file, for other shells.
                ("mesh-test-agent", "#!/bin/sh\n"),
                ("mesh-test-agent.ps1", "exit 1"),
                (
                    "mesh-test-agent.cmd",
                    "@echo off\r\n>\"%~dp0arguments.txt\" echo %*\r\nexit /b 7\r\n",
                ),
            ],
            &[],
        ]);
        let program = launchable_program("mesh-test-agent", Some(folders[0].as_os_str()));
        let settings = r#"{"env":{"URL":"http://127.0.0.1:9337"},"note":"a & b | c > d %PATH%"}"#;
        let status = Command::new(&program)
            .args(["--settings", settings])
            .status()
            .unwrap();
        assert_eq!(status.code(), Some(7));
        let seen = std::fs::read_to_string(folders[0].join("arguments.txt")).unwrap();
        assert_eq!(
            seen.trim_end(),
            format!(r#"--settings "{}""#, settings.replace('"', r#""""#))
        );

        // `cmd.exe` would end the line there: `Command` refuses to start it.
        let error = Command::new(&program)
            .arg("a\r\nb")
            .status()
            .expect_err("a line break cannot be passed to a batch file");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
    }

    #[test]
    fn a_program_that_command_already_finds_stays_the_same() {
        let (_root, folders) = folders([
            &[("tool.cmd", ""), ("runner.v2.cmd", "")],
            &[("tool.exe", ""), ("runner.v2", "")],
        ]);
        assert_eq!(find_script("tool", &folders, None), None);
        assert_eq!(find_script("tool.cmd", &folders, None), None);
        assert_eq!(find_script("runner.v2", &folders, None), None);
        assert_eq!(
            find_script("runner.v2", &folders[..1], None),
            Some(folders[0].join("runner.v2.cmd"))
        );
    }

    #[test]
    fn a_name_with_a_folder_is_never_replaced() {
        let (_root, folders) = folders([&[("tool.cmd", "")], &[]]);
        let path = folders[0].join("tool");
        let path = path.to_str().unwrap();
        assert_eq!(launchable_program(path, None), OsStr::new(path));
        for name in [r".\tool", "./tool", "C:tool", "..", ""] {
            assert_eq!(find_script(name, &folders, None), None, "{name}");
        }
    }

    #[test]
    fn pathext_gives_the_order_and_only_startable_files_count() {
        let (_root, folders) = folders([
            &[("tool.js", ""), ("tool", "")],
            &[("tool.bat", ""), ("tool.cmd", "")],
        ]);
        let find = |pathext: &str| find_script("tool", &folders, Some(OsStr::new(pathext)));
        assert_eq!(
            find(".JS;.EXE;.CMD;.BAT"),
            Some(folders[1].join("tool.cmd"))
        );
        assert_eq!(find(".BAT;.CMD"), Some(folders[1].join("tool.bat")));
        assert_eq!(find(".JS"), None);
        assert_eq!(
            find_script("tool", &folders, None),
            Some(folders[1].join("tool.bat"))
        );
        assert_eq!(find_script("absent", &folders, None), None);
    }
}
