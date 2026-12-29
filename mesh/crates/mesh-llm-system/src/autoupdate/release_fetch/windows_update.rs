use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::path::Path;
use std::process::{Child, Command};

use anyhow::{Context, Result};
use skippy_native_runtime::{NativeRuntimeCache, NativeRuntimePruneMode};

use super::{
    PostInstallAction, UPDATE_RECOVERY_MARKER, UPDATE_SCRIPT_PID_FILE, mesh_binary_name,
    parse_update_workspace_name,
};
use crate::powershell::escape_single_quoted;

const UTF8_BOM: [u8; 3] = [0xEF, 0xBB, 0xBF];

/// Windows PowerShell 5.1 reads a script without a byte order mark in the
/// ANSI code page, which garbles non-ASCII install paths.
fn write_script(path: &Path, body: &str) -> Result<()> {
    std::fs::write(path, [UTF8_BOM.as_slice(), body.as_bytes()].concat())
        .with_context(|| format!("Failed to write {}", path.display()))
}

/// Remove the cached native runtimes of every version but `release` and the
/// one the config pins, which a node loads whatever its own version.
///
/// Windows does not delete a library that a running node has loaded, and a
/// removal would stop there with the other files already gone. Such a version
/// stays whole until the next update.
pub(super) fn remove_other_runtimes(
    cache: &NativeRuntimeCache,
    release: &str,
    pinned: Option<&str>,
) -> Result<()> {
    let plan = cache.prune_plan(release, NativeRuntimePruneMode::ActiveOnly)?;
    for dir in plan.remove_dirs {
        // The cache holds one directory per version, named after it.
        if dir.file_name() == pinned.map(OsStr::new) || holds_file_in_use(&dir) {
            continue;
        }
        std::fs::remove_dir_all(&dir)
            .with_context(|| format!("Failed to remove {}", dir.display()))?;
    }
    Ok(())
}

/// Whether something under `dir` cannot be opened for writing, which is so for
/// a loaded library. What cannot be read counts as in use.
fn holds_file_in_use(dir: &Path) -> bool {
    let Ok(mut entries) = std::fs::read_dir(dir) else {
        return true;
    };
    entries.any(|entry| {
        entry.map_or(true, |entry| {
            let path = entry.path();
            if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                holds_file_in_use(&path)
            } else {
                std::fs::OpenOptions::new().write(true).open(path).is_err()
            }
        })
    })
}

pub(super) struct WindowsUpdate<'a> {
    pub(super) exe: &'a Path,
    pub(super) install_dir: &'a Path,
    pub(super) workspace: &'a Path,
    pub(super) extracted: &'a Path,
    pub(super) backup: &'a Path,
    pub(super) staged_files: &'a [String],
}

impl WindowsUpdate<'_> {
    pub(super) fn launch(&self, action: PostInstallAction, wait_pid: u32) -> Result<Child> {
        let script = self.workspace.join("apply-update.ps1");
        let restart_args: Vec<String> = std::env::args_os()
            .skip(1)
            .map(|arg| arg.to_string_lossy().to_string())
            .collect();
        write_script(&script, &self.script(action, wait_pid, &restart_args)?)?;

        let pid_file = self.workspace.join(UPDATE_SCRIPT_PID_FILE);
        // An empty owner record protects the workspace across a failed PID write.
        // Create it before spawning the script so a failed creation aborts safely.
        std::fs::File::create_new(&pid_file)
            .with_context(|| format!("Failed to reserve {}", pid_file.display()))?;
        let child = Command::new("powershell")
            .arg("-NoProfile")
            .arg("-ExecutionPolicy")
            .arg("Bypass")
            .arg("-File")
            .arg(&script)
            .spawn()
            .with_context(|| format!("Failed to launch Windows updater {}", script.display()))?;
        // The child is the script itself. Recording it here, while this updater
        // still runs, leaves no moment where a later update's cleanup sees the
        // workspace unowned; the script writes the same id when it starts.
        if let Err(error) = std::fs::write(&pid_file, child.id().to_string()) {
            tracing::warn!(%error, "Failed to record the Windows updater's process id");
        }

        Ok(child)
    }

    fn script(
        &self,
        action: PostInstallAction,
        wait_pid: u32,
        restart_args: &[String],
    ) -> Result<String> {
        let staged_json = serde_json::to_string(self.staged_files)?;
        let restart_after_update = matches!(action, PostInstallAction::RestartCurrentProcess);
        let args_json = serde_json::to_string(restart_args)?;

        let managed_names: BTreeSet<String> = BTreeSet::from([mesh_binary_name()]);
        let managed_json = serde_json::to_string(&managed_names.into_iter().collect::<Vec<_>>())?;

        let quote = |path: &Path| escape_single_quoted(&path.to_string_lossy());

        let args_json_ps = escape_single_quoted(&args_json);
        let managed_json_ps = escape_single_quoted(&managed_json);
        let staged_json_ps = escape_single_quoted(&staged_json);

        Ok(format!(
            r#"$ErrorActionPreference = 'Stop'
$installDir = '{install_dir}'
$workspace = '{workspace}'
$stagingDir = '{staging_dir}'
$backupDir = '{backup_dir}'
$exePath = '{exe_path}'
$waitPid = {wait_pid}
$restartAfterUpdate = {restart_after_update}
$managedNames = @((ConvertFrom-Json '{managed_json_ps}'))
$stagedNames = @((ConvertFrom-Json '{staged_json_ps}'))
$args = @((ConvertFrom-Json '{args_json_ps}'))
$recoveryMarker = Join-Path $workspace '{recovery_marker}'

# The updater exits before this script finishes, so the script records its
# own PID: a later update's cleanup leaves this workspace alone while it runs.
Set-Content -LiteralPath (Join-Path $workspace '{script_pid_file}') -Value $PID -Encoding ascii

function Ensure-Parent([string]$Path) {{
    $parent = Split-Path -Parent $Path
    if (-not (Test-Path -LiteralPath $parent)) {{
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }}
}}

function Move-ToBackup([string]$Name, [System.Collections.Generic.List[string]]$BackedUp) {{
    $dest = Join-Path $installDir $Name
    if (-not (Test-Path -LiteralPath $dest)) {{
        return
    }}
    $backupPath = Join-Path $backupDir $Name
    Ensure-Parent $backupPath
    # Noted first: when a file in a directory is held, Move-Item stops half way.
    $BackedUp.Add($Name) | Out-Null
    Move-Item -Force -LiteralPath $dest -Destination $backupPath
}}

function Restore-Backups([string[]]$BackedUpNames, [string[]]$InstalledNames) {{
    foreach ($name in $InstalledNames) {{
        $dest = Join-Path $installDir $name
        if (Test-Path -LiteralPath $dest) {{
            Remove-Item -LiteralPath $dest -Recurse -Force
        }}
    }}
    foreach ($name in $BackedUpNames) {{
        $backupPath = Join-Path $backupDir $name
        $dest = Join-Path $installDir $name
        if ((Test-Path -LiteralPath $dest) -and -not (Test-Path -LiteralPath $backupPath)) {{
            # It was held, and never left.
            continue
        }}
        if (-not (Test-Path -LiteralPath $dest -PathType Container)) {{
            Ensure-Parent $dest
            Move-Item -Force -LiteralPath $backupPath -Destination $dest
            continue
        }}
        # The backup stopped half way: put back the files it took.
        $root = (Get-Item -LiteralPath $backupPath -Force).FullName
        foreach ($file in @(Get-ChildItem -LiteralPath $root -Recurse -File -Force)) {{
            $target = Join-Path $dest $file.FullName.Substring($root.Length + 1)
            Ensure-Parent $target
            Move-Item -Force -LiteralPath $file.FullName -Destination $target
        }}
    }}
}}

if (Get-Process -Id $waitPid -ErrorAction SilentlyContinue) {{
    [Console]::Out.WriteLine('Waiting for MeshLLM to exit before installing the update.')
    do {{
        Start-Sleep -Milliseconds 200
    }} while (Get-Process -Id $waitPid -ErrorAction SilentlyContinue)
}}

$backedUp = New-Object System.Collections.Generic.List[string]
$installed = New-Object System.Collections.Generic.List[string]
$preserveWorkspace = $false

try {{
    New-Item -ItemType Directory -Path $backupDir -Force | Out-Null
    # Protect the backups from later cleanup before the first rename.
    Set-Content -LiteralPath $recoveryMarker -Value 'Update recovery may be required.' -Encoding ascii
    $preserveWorkspace = $true

    foreach ($name in $managedNames) {{
        if ($stagedNames -contains $name) {{
            continue
        }}
        Move-ToBackup $name $backedUp
    }}

    foreach ($name in $stagedNames) {{
        Move-ToBackup $name $backedUp
    }}

    foreach ($name in $stagedNames) {{
        $source = Join-Path $stagingDir $name
        $dest = Join-Path $installDir $name
        Ensure-Parent $dest
        # Noted first, so that the rollback removes a directory moved half way.
        $installed.Add($name) | Out-Null
        try {{
            Move-Item -Force -LiteralPath $source -Destination $dest
        }} catch {{
            throw "Failed to move staged update entry '$name'. $($_.Exception.Message)"
        }}
    }}

    if ($restartAfterUpdate) {{
        $env:MESH_LLM_SELF_UPDATE_ATTEMPTED = '1'
        # This script may be ended while the node runs, and the marker would
        # then keep this workspace for good.
        Remove-Item -LiteralPath $recoveryMarker -Force -ErrorAction SilentlyContinue
        & $exePath @args
        $preserveWorkspace = $false
        exit $LASTEXITCODE
    }}
    $preserveWorkspace = $false
    exit 0
}} catch {{
    $updateError = $_
    $restored = $false
    # Gone when the new version could not be started.
    Set-Content -LiteralPath $recoveryMarker -Value 'Update recovery may be required.' -Encoding ascii -ErrorAction SilentlyContinue
    try {{
        Restore-Backups $backedUp.ToArray() $installed.ToArray()
        $preserveWorkspace = $false
        $restored = $true
    }} catch {{
        [Console]::Error.WriteLine("Windows update rollback failed. Recovery files are in '$workspace'. $($_.Exception.Message)")
    }}
    if ($restored -and $restartAfterUpdate) {{
        # The node exited for this update, so nothing else brings it back. The
        # variable keeps the previous version from trying the same update again.
        [Console]::Error.WriteLine("Windows update failed; starting the previous version again. $($updateError.Exception.Message)")
        $env:MESH_LLM_SELF_UPDATE_ATTEMPTED = '1'
        # The node may run until the machine stops, and the marker would then
        # keep this workspace for good. Nothing in it is needed any more.
        Remove-Item -LiteralPath $recoveryMarker -Force -ErrorAction SilentlyContinue
        & $exePath @args
        exit $LASTEXITCODE
    }}
    throw $updateError
}} finally {{
    if (-not $preserveWorkspace) {{
        Remove-Item -LiteralPath $recoveryMarker -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $workspace -Recurse -Force -ErrorAction SilentlyContinue
    }}
}}
"#,
            install_dir = quote(self.install_dir),
            workspace = quote(self.workspace),
            staging_dir = quote(self.extracted),
            backup_dir = quote(self.backup),
            exe_path = quote(self.exe),
            restart_after_update = if restart_after_update {
                "$true"
            } else {
                "$false"
            },
            managed_json_ps = managed_json_ps,
            staged_json_ps = staged_json_ps,
            args_json_ps = args_json_ps,
            script_pid_file = UPDATE_SCRIPT_PID_FILE,
            recovery_marker = UPDATE_RECOVERY_MARKER
        ))
    }
}

/// The id of the update script that `exe`, running as process `updater_pid`,
/// left behind when it exited to update itself; `None` when the script has
/// already finished and cleaned up.
///
/// A service host asks this about a node that may be a newer version than the
/// host, so the names this reads have to stay as they are.
pub fn update_script_left_by(exe: &Path, updater_pid: u32) -> Option<u32> {
    let (_, workspace) = std::fs::read_dir(exe.parent()?)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let (pid, created) = parse_update_workspace_name(entry.file_name().to_str()?)?;
            (pid == updater_pid).then(|| (created, entry.path()))
        })
        .max()?;
    // The script writes its id again when it starts: the file can be empty or
    // held for a moment.
    for _ in 0..20 {
        let script = std::fs::read_to_string(workspace.join(UPDATE_SCRIPT_PID_FILE))
            .ok()
            .and_then(|text| text.trim().parse().ok());
        if script.is_some() {
            return script;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    None
}

#[cfg(test)]
mod tests;
