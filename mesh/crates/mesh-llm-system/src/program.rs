//! Starting a program by its name, the way a shell does.

use std::ffi::OsString;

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
/// A `PATH` set on the command itself is not looked at.
pub fn launchable_program(name: &str) -> OsString {
    #[cfg(windows)]
    if let Some(script) = windows::find_script(
        name,
        &windows::search_folders(),
        std::env::var_os("PATHEXT").as_deref(),
    ) {
        return script.into();
    }
    name.into()
}

/// Whether [`launchable_program`] gives something `Command` can start for the
/// bare `name`, without starting it.
#[cfg(windows)]
pub fn is_launchable(name: &str) -> bool {
    windows::is_launchable(
        name,
        &windows::search_folders(),
        std::env::var_os("PATHEXT").as_deref(),
    )
}

/// The program Windows opens the links of `scheme` with, such as `goose` for
/// `goose://`. An application that registers its scheme is found this way in
/// whatever folder it was installed or unpacked.
#[cfg(windows)]
pub fn url_scheme_program(scheme: &str) -> Option<std::path::PathBuf> {
    windows::url_scheme_program(scheme)
}

#[cfg(windows)]
mod windows {
    use std::ffi::{OsStr, OsString};
    use std::os::windows::ffi::OsStringExt;
    use std::path::{Path, PathBuf};
    use windows_sys::Win32::System::SystemInformation::{
        GetSystemDirectoryW, GetWindowsDirectoryW,
    };
    use windows_sys::Win32::UI::Shell::{
        ASSOCF_INIT_IGNOREUNKNOWN, ASSOCSTR_EXECUTABLE, AssocQueryStringW,
    };

    pub(super) fn url_scheme_program(scheme: &str) -> Option<PathBuf> {
        let scheme: Vec<u16> = scheme.encode_utf16().chain([0]).collect();
        let mut program = vec![0_u16; 32_768];
        let mut length = u32::try_from(program.len()).ok()?;
        // SAFETY: `scheme` ends with a NUL, no verb is given, and `program` is
        // writable and holds `length` UTF-16 code units.
        let result = unsafe {
            AssocQueryStringW(
                ASSOCF_INIT_IGNOREUNKNOWN,
                ASSOCSTR_EXECUTABLE,
                scheme.as_ptr(),
                std::ptr::null(),
                program.as_mut_ptr(),
                &mut length,
            )
        };
        if result != 0 {
            return None;
        }
        let end = program.iter().position(|unit| *unit == 0)?;
        (end > 0).then(|| OsString::from_wide(&program[..end]).into())
    }

    pub(super) fn is_launchable(name: &str, folders: &[PathBuf], pathext: Option<&OsStr>) -> bool {
        found_by_command(name, folders) || find_script(name, folders, pathext).is_some()
    }

    /// Whether `Command` finds the bare `name` by itself. It adds `.exe` only
    /// to a name without a dot. An app execution alias is a link that cannot be
    /// followed, so do not follow it.
    fn found_by_command(name: &str, folders: &[PathBuf]) -> bool {
        let program = if name.contains('.') {
            name.to_string()
        } else {
            format!("{name}.exe")
        };
        folders
            .iter()
            .any(|folder| folder.join(&program).symlink_metadata().is_ok())
    }

    /// The folders `Command` searches, in its order: this program's folder, the
    /// two Windows folders, then `PATH`.
    pub(super) fn search_folders() -> Vec<PathBuf> {
        let program = std::env::current_exe().ok();
        let path = std::env::var_os("PATH").unwrap_or_default();
        program
            .as_deref()
            .and_then(Path::parent)
            .map(PathBuf::from)
            .into_iter()
            .chain(windows_folder(GetSystemDirectoryW))
            .chain(windows_folder(GetWindowsDirectoryW))
            .chain(std::env::split_paths(&path))
            .filter(|folder| !folder.as_os_str().is_empty())
            .collect()
    }

    fn windows_folder(ask: unsafe extern "system" fn(*mut u16, u32) -> u32) -> Option<PathBuf> {
        let mut folder = vec![0_u16; 32_768];
        let capacity = u32::try_from(folder.len()).ok()?;
        // SAFETY: the buffer is writable and holds `capacity` UTF-16 code units.
        let length = usize::try_from(unsafe { ask(folder.as_mut_ptr(), capacity) }).ok()?;
        if length == 0 || length >= folder.len() {
            return None;
        }
        Some(OsString::from_wide(&folder[..length]).into())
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
        if found_by_command(name, folders) {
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
    use super::{
        launchable_program, url_scheme_program,
        windows::{find_script, is_launchable, search_folders},
    };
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
        let program = find_script("mesh-test-agent", &folders, None).unwrap();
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
    fn a_program_and_a_batch_file_are_launchable_and_the_rest_is_not() {
        let (_root, folders) = folders([
            &[("program.exe", ""), ("batch.cmd", ""), ("shell-only", "")],
            &[],
        ]);
        assert!(is_launchable("program", &folders, None));
        assert!(is_launchable("batch", &folders, None));
        assert!(!is_launchable("shell-only", &folders, None));
        assert!(!is_launchable("absent", &folders, None));
    }

    /// A URL scheme registered for this user, as Electron registers one.
    struct RegisteredScheme(String);

    impl RegisteredScheme {
        fn new(program: &std::path::Path) -> Self {
            let scheme = Self(format!("mesh-llm-test-{}", std::process::id()));
            scheme.reg("add", &["/v", "URL Protocol", "/d", "", "/f"], "");
            let command = format!(r#""{}" "%1""#, program.display());
            scheme.reg(
                "add",
                &["/ve", "/d", &command, "/f"],
                r"\shell\open\command",
            );
            scheme
        }

        fn reg(&self, action: &str, options: &[&str], subkey: &str) {
            let status = Command::new("reg")
                .arg(action)
                .arg(format!(r"HKCU\Software\Classes\{}{subkey}", self.0))
                .args(options)
                .stdout(std::process::Stdio::null())
                .status()
                .unwrap();
            assert!(status.success(), "reg {action}");
        }
    }

    impl Drop for RegisteredScheme {
        fn drop(&mut self) {
            self.reg("delete", &["/f"], "");
        }
    }

    #[test]
    fn the_program_of_a_url_scheme_is_found_in_a_folder_with_accents() {
        let root = tempfile::tempdir().unwrap();
        let folder = root.path().join("Éric Ōno");
        std::fs::create_dir(&folder).unwrap();
        let program = folder.join("Agent.exe");
        std::fs::write(&program, "").unwrap();

        let scheme = RegisteredScheme::new(&program);
        assert_eq!(url_scheme_program(&scheme.0), Some(program));
        assert_eq!(url_scheme_program("mesh-llm-test-not-registered"), None);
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

    /// `Command` finds `where.exe` even when no folder of `PATH` has it, so a
    /// batch file of that name must not take its place.
    #[test]
    fn the_windows_folders_are_searched_like_command_does() {
        let searched = search_folders();
        let [_program, system, windows, ..] = searched.as_slice() else {
            panic!("folders are missing: {searched:?}");
        };
        assert!(system.join("where.exe").is_file(), "{searched:?}");
        assert_eq!(system.parent(), Some(windows.as_path()));
    }

    #[test]
    fn a_name_with_a_folder_is_never_replaced() {
        let (_root, folders) = folders([&[("tool.cmd", "")], &[]]);
        let path = folders[0].join("tool");
        let path = path.to_str().unwrap();
        assert_eq!(launchable_program(path), OsStr::new(path));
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
