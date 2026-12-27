use super::rotation::discard_rotated_file;
use super::*;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::process::CommandExt;
use std::path::Path;

#[test]
fn refused_rotation_preserves_the_active_name() {
    const FILE_SHARE_READ: u32 = 1;

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("audit.log");
    std::fs::write(&path, b"first").unwrap();
    // On Windows, a file opened without delete sharing cannot be renamed.
    let held = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .open(&path)
        .unwrap();

    assert!(discard_rotated_file(&path).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), b"first");

    drop(held);
    discard_rotated_file(&path).unwrap();
    std::fs::write(&path, b"next").unwrap();
    assert_eq!(std::fs::read(path).unwrap(), b"next");
}

/// Opens `path` as a program that reads it and lets others write it, but
/// not rename it.
fn hold_against_rename(path: &Path) -> std::fs::File {
    const FILE_SHARE_READ_WRITE: u32 = 3;
    std::fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ_WRITE)
        .open(path)
        .unwrap()
}

fn emit(sink: &FileAuditSink, action: &str) {
    sink.emit_audit(&AuditEvent::new(
        AuditCategory::System,
        action,
        AuditOutcome::Success,
    ))
    .unwrap();
}

fn actions(path: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(path).unwrap();
    text.lines()
        .map(|line| serde_json::from_str::<AuditEvent>(line).unwrap().action)
        .collect()
}

/// A sink with three archives, `.1` to `.3`, that rotates before every
/// entry but the first.
fn sink_with_archives(path: &Path) -> FileAuditSink {
    let sink = FileAuditSink::new(FileAuditSinkConfig {
        path: path.to_path_buf(),
        max_file_size: 1,
        max_files: 4,
        ..FileAuditSinkConfig::default()
    })
    .unwrap();
    for action in ["three", "two", "one", "active"] {
        emit(&sink, action);
    }
    for (index, action) in [(1, "one"), (2, "two"), (3, "three")] {
        assert_eq!(actions(&rotated_path(path, index)), [action]);
    }
    sink
}

#[test]
fn a_reader_of_the_active_file_costs_no_archive_and_no_entry() {
    // The warning goes to the output sink that another test may have set.
    let _sink_lock = crate::OUTPUT_SINK_TEST_LOCK
        .lock()
        .expect("output sink test lock");
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("audit.log");
    let sink = sink_with_archives(&path);
    let held = hold_against_rename(&path);
    let refused = || {
        sink.refusal_reported
            .load(std::sync::atomic::Ordering::Relaxed)
    };

    for action in ["a", "b", "c", "d", "e"] {
        emit(&sink, action);
        assert!(refused());
    }
    assert_eq!(actions(&path), ["active", "a", "b", "c", "d", "e"]);
    for (index, action) in [(1, "one"), (2, "two"), (3, "three")] {
        assert_eq!(actions(&rotated_path(&path, index)), [action]);
    }

    drop(held);
    emit(&sink, "f");
    assert!(!refused());
    assert_eq!(actions(&path), ["f"]);
    assert_eq!(
        actions(&rotated_path(&path, 1)),
        ["active", "a", "b", "c", "d", "e"]
    );
    assert_eq!(actions(&rotated_path(&path, 2)), ["one"]);
    assert_eq!(actions(&rotated_path(&path, 3)), ["two"]);
}

#[test]
fn a_reader_of_an_archive_costs_only_the_archive_past_the_limit() {
    // The warning goes to the output sink that another test may have set.
    let _sink_lock = crate::OUTPUT_SINK_TEST_LOCK
        .lock()
        .expect("output sink test lock");
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("audit.log");
    let sink = sink_with_archives(&path);
    let held = hold_against_rename(&rotated_path(&path, 2));

    for action in ["a", "b", "c"] {
        emit(&sink, action);
    }
    // the full log is the third archive kept, until it can have its name
    assert_eq!(actions(&path), ["a", "b", "c"]);
    assert_eq!(actions(&staged_path(&path)), ["active"]);
    assert_eq!(actions(&rotated_path(&path, 1)), ["one"]);
    assert_eq!(actions(&rotated_path(&path, 2)), ["two"]);

    drop(held);
    emit(&sink, "d");
    assert_eq!(actions(&path), ["d"]);
    assert_eq!(actions(&rotated_path(&path, 1)), ["a", "b", "c"]);
    assert_eq!(actions(&rotated_path(&path, 2)), ["active"]);
    assert_eq!(actions(&rotated_path(&path, 3)), ["one"]);
    assert!(!staged_path(&path).exists());
}

#[test]
fn rotation_reuses_names_while_another_sink_holds_the_old_file() {
    for max_files in [1, 2] {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("audit.log");
        let config = FileAuditSinkConfig {
            path: path.clone(),
            max_file_size: 1,
            max_files,
            ..FileAuditSinkConfig::default()
        };
        let idle = FileAuditSink::new(config.clone()).unwrap();
        let writer = FileAuditSink::new(config).unwrap();
        let emit = |sink: &FileAuditSink, action: &str| {
            sink.emit_audit(&AuditEvent::new(
                AuditCategory::System,
                action,
                AuditOutcome::Success,
            ))
            .unwrap();
        };
        emit(&writer, "first");
        let held = std::fs::File::open(&path).unwrap();
        emit(&writer, "second");
        emit(&writer, "third");
        emit(&idle, "fourth");

        let action = |file: std::fs::File| {
            serde_json::from_reader::<_, AuditEvent>(file)
                .unwrap()
                .action
        };
        assert_eq!(action(std::fs::File::open(&path).unwrap()), "fourth");
        if max_files == 2 {
            assert_eq!(
                action(std::fs::File::open(rotated_path(&path, 1)).unwrap()),
                "third"
            );
        }
        assert_eq!(action(held), "first");
        drop(idle);
        drop(writer);
        // The retained generations and the sibling lock are the only entries.
        assert_eq!(
            std::fs::read_dir(directory.path()).unwrap().count(),
            max_files + 1
        );
    }
}

fn grant_everyone_read(path: &Path, directory: bool) {
    let grant = if directory {
        "*S-1-1-0:(OI)(CI)R"
    } else {
        "*S-1-1-0:R"
    };
    let output = std::process::Command::new("icacls")
        .arg(path)
        .args(["/grant", grant])
        .creation_flags(0x0800_0000)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_acl(path, directory, false);
}

fn assert_acl(path: &Path, directory: bool, private: bool) {
    let script = r#"
$ErrorActionPreference = 'Stop'
$path = $env:MESH_LLM_TEST_ACL_PATH
if ($env:MESH_LLM_TEST_ACL_DIRECTORY -eq '1') {
    $acl = [System.IO.Directory]::GetAccessControl($path)
    $inheritance = [System.Security.AccessControl.InheritanceFlags]'ContainerInherit, ObjectInherit'
} else {
    $acl = [System.IO.File]::GetAccessControl($path)
    $inheritance = [System.Security.AccessControl.InheritanceFlags]::None
}
$rules = @($acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]))
if ($env:MESH_LLM_TEST_ACL_PRIVATE -eq '1') {
    $sid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User
    if (-not $acl.AreAccessRulesProtected -or $rules.Count -ne 1 -or
        $rules[0].IdentityReference -ne $sid -or
        $rules[0].AccessControlType -ne [System.Security.AccessControl.AccessControlType]::Allow -or
        $rules[0].FileSystemRights -ne [System.Security.AccessControl.FileSystemRights]::FullControl -or
        $rules[0].InheritanceFlags -ne $inheritance) {
        throw ('Expected one protected current-user FullControl rule: ' + $acl.Sddl)
    }
} elseif (-not ($rules | Where-Object { $_.IdentityReference.Value -eq 'S-1-1-0' })) {
    throw 'Fixture did not grant Everyone access'
}
"#;
    let output = std::process::Command::new("powershell.exe")
        .args([
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            script,
        ])
        .env("MESH_LLM_TEST_ACL_PATH", path)
        .env(
            "MESH_LLM_TEST_ACL_DIRECTORY",
            if directory { "1" } else { "0" },
        )
        .env("MESH_LLM_TEST_ACL_PRIVATE", if private { "1" } else { "0" })
        .creation_flags(0x0800_0000)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
}

#[test]
fn initialization_replaces_explicit_foreign_file_and_directory_grants() {
    let directory = tempfile::tempdir().unwrap();
    let private = directory.path().join("audit's [private] directory");
    std::fs::create_dir(&private).unwrap();
    let path = private.join("audit's [private].log");
    let lock_path = private.join(".audit's [private].log.lock");
    std::fs::write(&path, "").unwrap();
    std::fs::write(&lock_path, "").unwrap();
    grant_everyone_read(&private, true);
    grant_everyone_read(&path, false);
    grant_everyone_read(&lock_path, false);

    let sink = FileAuditSink::new(FileAuditSinkConfig {
        path: path.clone(),
        ..FileAuditSinkConfig::default()
    })
    .unwrap();

    assert_acl(&private, true, true);
    assert_acl(&path, false, true);
    assert_acl(&lock_path, false, true);
    sink.emit_audit(&AuditEvent::new(
        AuditCategory::System,
        "private",
        AuditOutcome::Success,
    ))
    .unwrap();
}

#[test]
fn replacement_removes_explicit_foreign_grants_before_append() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("audit's [private].log");
    let old_path = directory.path().join("external-rotation.log");
    let sink = FileAuditSink::new(FileAuditSinkConfig {
        path: path.clone(),
        ..FileAuditSinkConfig::default()
    })
    .unwrap();
    std::fs::rename(&path, &old_path).unwrap();
    std::fs::write(&path, "").unwrap();
    grant_everyone_read(&path, false);

    sink.emit_audit(&AuditEvent::new(
        AuditCategory::System,
        "private",
        AuditOutcome::Success,
    ))
    .unwrap();

    assert_acl(&path, false, true);
    assert!(std::fs::read_to_string(&path).unwrap().contains("private"));
    assert!(std::fs::read_to_string(old_path).unwrap().is_empty());
}

#[test]
fn private_permissions_reject_a_replaced_path() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("audit.log");
    let file = open_guarded_append_file(&path, true).unwrap();
    std::fs::rename(&path, directory.path().join("old.log")).unwrap();
    std::fs::write(&path, "").unwrap();
    let error = apply_private_file_permissions(&path, &file).unwrap_err();
    assert!(error.to_string().contains("audit path changed"));
}
