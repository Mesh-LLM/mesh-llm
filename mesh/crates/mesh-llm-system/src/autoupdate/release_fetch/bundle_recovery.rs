use std::path::Path;
use std::{fs, io};

use anyhow::{Context, Result};

use super::UPDATE_RECOVERY_MARKER;

pub(super) fn with_rollback(
    install_dir: &Path,
    backup: &Path,
    replace: impl FnOnce(&mut Vec<String>, &mut Vec<String>) -> Result<()>,
) -> Result<()> {
    // Protect originals even if the updater stops between renames.
    let workspace = backup.parent().context("Missing update workspace")?;
    let marker = workspace.join(UPDATE_RECOVERY_MARKER);
    fs::File::create_new(&marker).with_context(|| {
        format!(
            "Failed to create update recovery marker {}",
            marker.display()
        )
    })?;

    let mut backed_up = Vec::new();
    let mut installed = Vec::new();
    let result = replace(&mut backed_up, &mut installed);
    if let Err(error) = &result {
        let failures = rollback(install_dir, backup, &installed, &backed_up);
        if !failures.is_empty() {
            let message = format!(
                "{error}. Rollback incomplete. Recovery files retained in {}. {}",
                backup.display(),
                failures.join(". ")
            );
            return result.context(message);
        }
    }

    if let Err(error) = fs::remove_file(&marker)
        && error.kind() != io::ErrorKind::NotFound
    {
        mesh_llm_events::warn_operator(format!(
            "Failed to clear recovery marker {}: {error}. Keeping the update workspace at {}",
            marker.display(),
            workspace.display()
        ));
    }
    result
}

fn rollback(
    install_dir: &Path,
    backup: &Path,
    installed: &[String],
    backed_up: &[String],
) -> Vec<String> {
    let mut failures = Vec::new();
    for relative in installed.iter().rev() {
        let dest = install_dir.join(relative);
        let removed = match fs::symlink_metadata(&dest) {
            Ok(metadata) if metadata.is_dir() => fs::remove_dir_all(&dest),
            Ok(_) => fs::remove_file(&dest),
            Err(error) => Err(error),
        };
        if let Err(error) = removed
            && error.kind() != io::ErrorKind::NotFound
        {
            failures.push(format!("Failed to remove {}: {error}", dest.display()));
        }
    }
    for relative in backed_up.iter().rev() {
        let dest = install_dir.join(relative);
        if let Err(error) = fs::rename(backup.join(relative), &dest) {
            failures.push(format!("Failed to restore {}: {error}", dest.display()));
        }
    }
    failures
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autoupdate::release_fetch::{
        NATIVE_RUNTIMES_DIR_NAME, STALE_UPDATE_WORKSPACE_SECS, UPDATE_WORKSPACE_PREFIX,
        backup_existing_path, mesh_binary_name, remove_stale_update_workspaces,
        remove_update_workspace, replace_bundle_files, stale_workspace_tests::exited_pid,
    };

    #[test]
    fn incomplete_rollback_keeps_unrestored_files_through_both_cleanups() {
        let dir = tempfile::tempdir().unwrap();
        let install = dir.path();
        let pid = exited_pid();
        let workspace = install.join(format!("{UPDATE_WORKSPACE_PREFIX}{pid}-1"));
        let stale = install.join(format!("{UPDATE_WORKSPACE_PREFIX}{pid}-0"));
        fs::create_dir(&stale).unwrap();
        let backup = workspace.join("backup");
        let binary = mesh_binary_name();
        let runtime = NATIVE_RUNTIMES_DIR_NAME;
        fs::create_dir_all(&backup).unwrap();
        fs::write(install.join(&binary), b"old host").unwrap();
        fs::create_dir(install.join(runtime)).unwrap();
        fs::write(install.join(runtime).join("lib"), b"old runtime").unwrap();
        fs::write(install.join("sidecar"), b"old sidecar").unwrap();

        let error = with_rollback(install, &backup, |backed_up, _| {
            assert!(workspace.join(UPDATE_RECOVERY_MARKER).is_file());
            for name in ["sidecar", &binary, runtime] {
                backup_existing_path(install, &backup, name, backed_up)?;
            }
            // Block both renames. Rollback should still reach the sidecar.
            fs::create_dir(install.join(&binary))?;
            fs::write(install.join(runtime), b"blocker")?;
            anyhow::bail!("Failed to install staged bundle")
        })
        .unwrap_err()
        .to_string();

        assert!(error.contains("Failed to install staged bundle"));
        assert!(error.contains("Rollback incomplete"));
        assert!(error.contains(&backup.display().to_string()));
        assert!(error.contains(&install.join(&binary).display().to_string()));
        assert!(error.contains(&install.join(runtime).display().to_string()));
        assert_eq!(fs::read(install.join("sidecar")).unwrap(), b"old sidecar");

        remove_update_workspace(&workspace);
        assert!(workspace.join(UPDATE_RECOVERY_MARKER).is_file());
        remove_stale_update_workspaces(install, 1 + STALE_UPDATE_WORKSPACE_SECS);
        assert!(!stale.exists());
        assert_eq!(fs::read(backup.join(binary)).unwrap(), b"old host");
        assert_eq!(
            fs::read(backup.join(runtime).join("lib")).unwrap(),
            b"old runtime"
        );
    }

    #[test]
    #[serial_test::serial]
    fn uncleared_marker_keeps_the_backup_after_success() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().join("work");
        let backup = workspace.join("backup");
        let marker = workspace.join(UPDATE_RECOVERY_MARKER);
        fs::create_dir_all(&backup).unwrap();
        fs::write(backup.join(mesh_binary_name()), b"original").unwrap();

        with_rollback(dir.path(), &backup, |_, _| {
            // A directory makes remove_file fail even when running as root.
            fs::remove_file(&marker)?;
            fs::create_dir(&marker)?;
            Ok(())
        })
        .unwrap();

        remove_update_workspace(&workspace);
        assert_eq!(
            fs::read(backup.join(mesh_binary_name())).unwrap(),
            b"original"
        );
    }

    #[test]
    fn marker_creation_failure_leaves_the_install_and_existing_backup_alone() {
        let dir = tempfile::tempdir().unwrap();
        let install = dir.path();
        let workspace = install.join("work");
        let backup = workspace.join("backup");
        let binary = mesh_binary_name();
        fs::create_dir_all(&backup).unwrap();
        fs::write(workspace.join(UPDATE_RECOVERY_MARKER), b"pending").unwrap();
        fs::write(backup.join(&binary), b"previous").unwrap();
        fs::write(install.join(&binary), b"current").unwrap();

        let error = replace_bundle_files(install, &workspace, &backup, &[]).unwrap_err();
        assert!(error.to_string().contains("recovery marker"));
        remove_update_workspace(&workspace);
        assert_eq!(fs::read(install.join(&binary)).unwrap(), b"current");
        assert_eq!(fs::read(backup.join(binary)).unwrap(), b"previous");
    }
}
