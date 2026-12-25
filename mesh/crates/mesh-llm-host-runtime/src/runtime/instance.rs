//! Per-instance runtime directory management.
//!
//! Each non-client mesh-llm invocation acquires an `InstanceRuntime` under
//! `~/.mesh-llm/runtime/{pid}/` (overridable via env vars). The directory
//! holds an advisory `flock(2)` lock for the instance's lifetime and an
//! `owner.json` record for local status and `mesh-llm stop`.
//!
//! # Runtime directory layout
//!
//! **ALLOWED** under `runtime_dir/`:
//! - `lock` — `flock(2)` advisory lock file held by the owning mesh-llm
//! - `owner.json` — metadata about the owning instance (pid, version, api_port, started_at)
//! - `logs/` — process-local runtime logs, including embedded skippy/llama.cpp native logs
//!
//! **FORBIDDEN** under `runtime_dir/`:
//! - Application state, configuration, or catalog caches (live elsewhere under `~/.mesh-llm/`)
//! - Unix domain sockets (out of scope — use the API port)
//! - Downloaded model files (live under `~/.mesh-llm/models/`)
//! - Any new file type not explicitly listed above — update this list first
//!
//! A stopped instance's directory, with its logs, is removed by the next node
//! that starts once seven days have passed since its last write, after that
//! node claims the directory's lock (`dead_slots.rs`).
//!
//! # Runtime root resolution
//!
//! The root directory (containing per-instance subdirectories) is resolved via
//! this precedence:
//!
//! 1. `MESH_LLM_RUNTIME_ROOT` environment variable (highest; used by tests)
//! 2. `$XDG_RUNTIME_DIR/mesh-llm/runtime` (systemd services, rootless containers)
//! 3. Platform home directory (`$HOME` on Unix, Windows profile directory on Windows)
//! 4. Fails fast with a clear error if none of the above are set
//!
//! # Liveness detection
//!
//! Primary mechanism: `libc::flock(LOCK_EX | LOCK_NB)` on the `lock` file.
//! Released automatically by the kernel when the owning fd closes (including
//! on `SIGKILL`). Race-free and survives all abnormal terminations.
//!
//! Secondary (PID validation before stopping an instance):
//! - `/proc/{pid}/comm` on Linux (no shell spawn)
//! - `proc_pidinfo` short BSD info on macOS (no shell spawn)
//! - `start_time` tolerance ±2 seconds
//!
//! # Known limitations
//!
//! - **NFS-mounted `$HOME`**: advisory `flock` is unreliable on NFS. Override
//!   `MESH_LLM_RUNTIME_ROOT` to a local path in NFS environments.
//! - **Symlinked `~/.mesh-llm`**: two mesh-llm instances started via different
//!   symlink paths to the same physical directory will still see each other
//!   correctly via `flock`, but may appear as "different" dirs when listed.
//! - **Windows**: `flock` is a no-op. Runtime dirs are still created and
//!   process liveness falls back to best-effort PID checks.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

/// Write UTF-8 text atomically to `path` using a sibling `*.tmp` file.
///
/// Writes to `{path}.tmp`, calls `sync_all()`, then renames to `path`.
/// If writing or renaming fails, removes the tmp file before returning the error.
pub fn write_text_file_atomic(path: &Path, contents: &str) -> Result<()> {
    let tmp_path = tmp_path_for(path);

    let write_result = (|| -> Result<()> {
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        opts.mode(0o600);

        let mut file = opts
            .open(&tmp_path)
            .with_context(|| format!("failed to create tmp file: {}", tmp_path.display()))?;

        use std::io::Write;
        file.write_all(contents.as_bytes())
            .with_context(|| format!("failed to write tmp file: {}", tmp_path.display()))?;
        file.sync_all()
            .with_context(|| format!("failed to sync tmp file: {}", tmp_path.display()))?;

        fs::rename(&tmp_path, path).with_context(|| {
            format!(
                "failed to rename tmp file from {} to {}",
                tmp_path.display(),
                path.display()
            )
        })?;

        Ok(())
    })();

    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }

    write_result
}

fn tmp_path_for(path: &Path) -> PathBuf {
    let extension = path
        .extension()
        .map(|ext| format!("{}.tmp", ext.to_string_lossy()))
        .unwrap_or_else(|| "tmp".to_string());
    path.with_extension(extension)
}

/// Resolve the runtime root directory for this mesh-llm installation.
///
/// Precedence:
/// 1. `MESH_LLM_RUNTIME_ROOT` environment variable (test override / custom deployment)
/// 2. `$XDG_RUNTIME_DIR/mesh-llm/runtime`
/// 3. The platform home directory from [`dirs::home_dir`]
/// 4. [`anyhow::bail!`] - at least one of the above must be set
pub fn runtime_root() -> Result<PathBuf> {
    runtime_root_with_home(dirs::home_dir())
}

/// The runtime root of a process started with this one's environment and
/// `vars` on top, as `mesh-llm service-host` starts `serve`. It reads `vars`
/// as Windows does: a later entry wins, names ignore case, and an empty value
/// hides the inherited one.
pub fn child_runtime_root(vars: &[(String, String)]) -> Result<PathBuf> {
    let value = |name: &str| {
        vars.iter()
            .rfind(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.clone())
            .or_else(|| std::env::var(name).ok())
            .map(std::ffi::OsString::from)
    };
    runtime_root_from(
        value("MESH_LLM_RUNTIME_ROOT"),
        value("XDG_RUNTIME_DIR"),
        dirs::home_dir(),
    )
}

fn runtime_root_with_home(home: Option<PathBuf>) -> Result<PathBuf> {
    // A non-UTF-8 value stays unset, as before.
    runtime_root_from(
        std::env::var("MESH_LLM_RUNTIME_ROOT").ok().map(Into::into),
        std::env::var("XDG_RUNTIME_DIR").ok().map(Into::into),
        home,
    )
}

/// An empty variable (what a systemd `Environment=NAME=` line sets) counts
/// as unset, as XDG specifies, rather than a path relative to the working
/// directory.
fn runtime_root_from(
    runtime_root: Option<std::ffi::OsString>,
    xdg_runtime_dir: Option<std::ffi::OsString>,
    home: Option<PathBuf>,
) -> Result<PathBuf> {
    // 1. Explicit override — always wins (also used by tests to avoid touching ~)
    if let Some(root) = runtime_root.filter(|root| !root.is_empty()) {
        return Ok(PathBuf::from(root));
    }

    // 2. XDG_RUNTIME_DIR (standard on modern Linux)
    if let Some(xdg) = xdg_runtime_dir.filter(|xdg| !xdg.is_empty()) {
        return Ok(PathBuf::from(xdg).join("mesh-llm").join("runtime"));
    }

    // 3. Platform home directory. On Windows this can be available even when
    // HOME is unset in the launching shell.
    if let Some(home) = home {
        return Ok(home.join(".mesh-llm").join("runtime"));
    }

    // 4. Nothing usable - fail fast with a clear message.
    anyhow::bail!(
        "mesh-llm requires a home directory, XDG_RUNTIME_DIR, or MESH_LLM_RUNTIME_ROOT to be set"
    )
}

/// A scoped runtime directory for a single mesh-llm process instance.
///
/// Holds an exclusive `flock(2)` advisory lock on `{dir}/lock` for the duration
/// of the process lifetime. The lock is released automatically when this struct
/// is dropped — the `File` field's `Drop` closes the fd, and the kernel then
/// releases the associated flock.
///
/// Construct via [`InstanceRuntime::acquire`].
#[derive(Debug)]
pub struct InstanceRuntime {
    dir: PathBuf,
    _lock_file: File,
}

impl InstanceRuntime {
    /// Acquire a scoped runtime directory for `pid`.
    ///
    /// Creates the following directories (idempotent):
    /// - `{root}/{pid}/`
    ///
    /// Then opens `{root}/{pid}/lock`. On Unix this also acquires a
    /// **non-blocking exclusive flock** and returns `Err` if the lock cannot be
    /// obtained (i.e. another live process already holds it).
    ///
    /// # Platform notes
    ///
    /// On non-Unix platforms the directories are created and the lock file is
    /// opened, but no flock is attempted (best-effort degraded mode).
    pub fn acquire(pid: u32) -> Result<Self> {
        let root = runtime_root()?;
        fs::create_dir_all(&root).context("failed to create runtime root")?;

        let dir = root.join(pid.to_string());

        // The dead-slot cleanup of another instance may be claiming this
        // directory, left by an earlier process with the same pid, at the
        // moment this one starts. It renames the directory away once claimed,
        // so a short retry creates and opens a fresh slot instead of failing
        // the start.
        let mut attempt = 0;
        let lock_file = loop {
            attempt += 1;
            match open_slot_lock(&dir)? {
                Some(lock_file) => break lock_file,
                None if attempt < SLOT_CLAIM_ATTEMPTS => std::thread::sleep(SLOT_CLAIM_RETRY),
                None => anyhow::bail!(
                    "runtime directory for pid {pid} is already locked \
                     (another live process owns this slot)"
                ),
            }
        };

        // On Unix, harden permissions on the runtime directories so instance
        // metadata is only readable by the owning user.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let private = std::fs::Permissions::from_mode(0o700);
            for d in [&root, &dir] {
                // Best-effort: log but don't fail if we can't set permissions
                // (e.g. on a read-only or network filesystem).
                if let Err(e) = std::fs::set_permissions(d, private.clone()) {
                    tracing::debug!(
                        path = %d.display(),
                        error = %e,
                        "could not set restrictive permissions on runtime directory"
                    );
                }
            }
        }

        Ok(Self {
            dir,
            _lock_file: lock_file,
        })
    }

    /// Returns the runtime directory path (`{root}/{pid}/`).
    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

/// How often [`InstanceRuntime::acquire`] tries a slot that is held, and how
/// long it waits between tries: half a second in all, far longer than the
/// dead-slot cleanup holds a slot it claims.
const SLOT_CLAIM_ATTEMPTS: u32 = 20;
const SLOT_CLAIM_RETRY: std::time::Duration = std::time::Duration::from_millis(25);

/// Create `dir` and open its lock, or `None` when the slot is held right now:
/// by a live process or by a dead-slot cleanup that is claiming it.
fn open_slot_lock(dir: &Path) -> Result<Option<File>> {
    match fs::create_dir_all(dir) {
        Ok(()) => {}
        // A cleanup renamed an old slot of this pid away between `mkdir`
        // finding it and the check that it is a directory: retry.
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::NotFound
            ) =>
        {
            return Ok(None);
        }
        Err(error) => {
            return Err(anyhow::Error::from(error)).context("failed to create runtime directory");
        }
    }
    let lock_path = dir.join("lock");
    // The lock file is opened only to hold a flock — we never write to it.
    // `truncate(false)` is the safe choice: existing locks must not be wiped.
    let lock_file = match fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
    {
        Ok(lock_file) => lock_file,
        // The cleanup holds the lock open exclusively while it claims the
        // slot (sharing violation), or has just renamed the directory away.
        #[cfg(windows)]
        Err(error) if matches!(error.raw_os_error(), Some(32 | 2 | 3)) => return Ok(None),
        #[cfg(unix)]
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(anyhow::Error::from(error))
                .with_context(|| format!("failed to open lock file: {}", lock_path.display()));
        }
    };

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        use std::os::unix::io::AsRawFd;

        let fd = lock_file.as_raw_fd();
        // SAFETY: flock is safe to call with a valid fd
        let ret = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
        if ret != 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EWOULDBLOCK) {
                return Ok(None);
            }
            return Err(anyhow::Error::from(err)).context("flock failed on runtime lock file");
        }
        // A cleanup that claimed the slot first may have renamed it away
        // before releasing the lock this process then took: the lock held is
        // then the removed slot's, not the one at `lock_path`.
        let held = lock_file
            .metadata()
            .context("failed to read the runtime lock")?;
        let still_here = fs::metadata(&lock_path)
            .is_ok_and(|current| current.dev() == held.dev() && current.ino() == held.ino());
        if !still_here {
            return Ok(None);
        }
    }
    Ok(Some(lock_file))
}

/// Probe whether the flock at `lock_path` is currently held by a live process.
///
/// Opens the file and attempts a non-blocking exclusive flock:
/// - Returns `true` if the lock is held (`EWOULDBLOCK`) — the slot is live.
/// - Returns `false` if the lock was acquired — no live holder; probe lock is
///   released immediately before returning.
/// - Returns `false` on any other error (file missing, permission denied, etc.)
///   to treat unknown states as "not locked" (callers must validate independently).
///
/// Only Unix currently supports probing the runtime flock.
#[cfg(all(test, unix))]
pub fn is_locked(lock_path: &Path) -> bool {
    use std::os::unix::io::AsRawFd;

    let file = match fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(lock_path)
    {
        Ok(f) => f,
        Err(_) => return false,
    };

    let fd = file.as_raw_fd();
    // SAFETY: flock is safe to call with a valid fd.
    let ret = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
    if ret != 0 {
        let err = std::io::Error::last_os_error();
        return err.raw_os_error() == Some(libc::EWOULDBLOCK);
    }

    // The probe acquired the lock, so release it explicitly. Dropping the file
    // would also close the fd, but an explicit unlock keeps immediate follow-up
    // probes deterministic in high-parallelism test runs.
    // SAFETY: flock is safe to call with a valid fd.
    let _ = unsafe { libc::flock(fd, libc::LOCK_UN) };
    drop(file);
    false
}

/// Portable process identity validation.
///
/// Reads a process's command name (`comm`) and start time so callers can
/// confirm that a recorded PID still refers to the same process that wrote it
/// (guard against PID reuse).
///
/// # Platform support
///
/// | Platform | `process_comm`             | `process_started_at_unix`           |
/// |----------|----------------------------|-------------------------------------|
/// | Linux    | `/proc/{pid}/comm`         | `/proc/{pid}/stat` field 22 + btime |
/// | macOS    | `proc_pidinfo` `pbsi_comm` | `proc_pidinfo` `pbi_start_tvsec`    |
/// | Other    | `Ok(None)`                 | `Ok(None)`                          |
pub mod validate {
    pub use mesh_llm_system::process::*;
}

/// Snapshot of a co-located mesh-llm instance discovered via the runtime root.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LocalInstanceSnapshot {
    /// PID of the mesh-llm process that owns this runtime directory.
    pub pid: u32,
    /// Console/management API port reported in owner.json, if present.
    pub api_port: Option<u16>,
    /// Version string from owner.json, if present.
    pub version: Option<String>,
    /// Unix timestamp (seconds) when the owner process started.
    pub started_at_unix: i64,
    /// Absolute path to the runtime directory (`{root}/{pid}/`).
    pub runtime_dir: PathBuf,
    /// True iff this snapshot refers to the calling process itself.
    pub is_self: bool,
}

/// Deserialisation target for `owner.json` written by each instance on startup.
#[derive(Deserialize)]
struct OwnerMetadata {
    pid: u32,
    api_port: Option<u16>,
    version: Option<String>,
    started_at_unix: Option<i64>,
    mesh_llm_binary: Option<String>,
}

#[derive(Debug, Clone)]
pub struct RuntimeProcessTarget {
    pub label: String,
    pub pid: u32,
    pub expected_comm: String,
    pub expected_start_time: Option<i64>,
}

pub(super) fn binary_process_name(binary: &str) -> Option<String> {
    let path = Path::new(binary);

    #[cfg(windows)]
    {
        path.file_stem()
            .map(|name| name.to_string_lossy().into_owned())
    }

    #[cfg(not(windows))]
    {
        path.file_name()
            .map(|name| name.to_string_lossy().into_owned())
    }
}

pub fn collect_runtime_stop_targets(root: &Path) -> anyhow::Result<Vec<RuntimeProcessTarget>> {
    if !root.exists() {
        return Ok(Vec::new());
    }

    let mut targets = Vec::new();

    for entry in fs::read_dir(root)
        .with_context(|| format!("failed to read runtime root: {}", root.display()))?
        .flatten()
    {
        let entry_path = entry.path();
        if !entry_path.is_dir() {
            continue;
        }

        let owner_path = entry_path.join("owner.json");
        if !owner_path.exists() {
            continue;
        }

        let owner_json = match fs::read_to_string(&owner_path) {
            Ok(owner_json) => owner_json,
            Err(err) => {
                tracing::warn!(
                    path = %owner_path.display(),
                    error = %err,
                    "failed to read owner.json while collecting stop targets"
                );
                continue;
            }
        };

        let owner: OwnerMetadata = match serde_json::from_str(&owner_json) {
            Ok(owner) => owner,
            Err(err) => {
                tracing::warn!(
                    path = %owner_path.display(),
                    error = %err,
                    "failed to parse owner.json while collecting stop targets"
                );
                continue;
            }
        };

        let expected_comm = owner
            .mesh_llm_binary
            .as_deref()
            .and_then(binary_process_name)
            .unwrap_or_else(|| "mesh-llm".to_string());

        targets.push(RuntimeProcessTarget {
            label: expected_comm.clone(),
            pid: owner.pid,
            expected_comm,
            expected_start_time: owner.started_at_unix,
        });
    }

    Ok(targets)
}

/// Scan `root` for live co-located mesh-llm instances.
///
/// Each subdirectory under `root` represents one instance slot (`{root}/{pid}/`).
/// An instance is considered live if its PID is still alive according to
/// [`validate::process_liveness`]. Stale directories (dead owner) are skipped.
///
/// Returns `Ok(vec![])` immediately if `root` does not exist (first run).
///
/// All blocking filesystem I/O is delegated to [`tokio::task::spawn_blocking`].
pub async fn scan_local_instances(
    root: &Path,
    my_pid: u32,
) -> anyhow::Result<Vec<LocalInstanceSnapshot>> {
    if !root.exists() {
        return Ok(vec![]);
    }

    let root_owned = root.to_owned();
    let snapshots =
        tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<LocalInstanceSnapshot>> {
            let mut snapshots = Vec::new();
            for entry in fs::read_dir(&root_owned)
                .with_context(|| format!("failed to read runtime root: {}", root_owned.display()))?
                .flatten()
            {
                if let Some(snapshot) = scan_local_instance_entry(entry.path(), my_pid) {
                    snapshots.push(snapshot);
                }
            }

            Ok(snapshots)
        })
        .await
        .context("scan_local_instances task panicked")??;

    Ok(snapshots)
}

fn scan_local_instance_entry(entry_path: PathBuf, my_pid: u32) -> Option<LocalInstanceSnapshot> {
    if !entry_path.is_dir() {
        return None;
    }

    let owner_path = entry_path.join("owner.json");
    if !owner_path.exists() {
        return None;
    }

    let meta = read_local_instance_owner_metadata(&owner_path)?;
    if validate::process_liveness(meta.pid) == validate::Liveness::Dead {
        return None;
    }

    Some(LocalInstanceSnapshot {
        pid: meta.pid,
        api_port: meta.api_port,
        version: meta.version,
        started_at_unix: meta.started_at_unix.unwrap_or(0),
        runtime_dir: entry_path,
        is_self: meta.pid == my_pid,
    })
}

fn read_local_instance_owner_metadata(owner_path: &Path) -> Option<OwnerMetadata> {
    let json = match fs::read_to_string(owner_path) {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(
                path = %owner_path.display(),
                error = %e,
                "failed to read owner.json — skipping"
            );
            return None;
        }
    };

    match serde_json::from_str(&json) {
        Ok(meta) => Some(meta),
        Err(e) => {
            tracing::warn!(
                path = %owner_path.display(),
                error = %e,
                "failed to parse owner.json — skipping"
            );
            None
        }
    }
}

/// Spawn a background task that refreshes `shared` every 5 seconds.
///
/// On each iteration the task calls [`scan_local_instances`] and, on success,
/// replaces the shared state atomically (short lock hold — never held across an
/// await point). Errors are logged with [`tracing::warn!`] and the loop continues.
///
/// The returned [`tokio::task::JoinHandle`] may be dropped; the task runs until
/// the process exits.
pub fn spawn_local_instance_scanner(
    root: PathBuf,
    my_pid: u32,
    runtime_data_producer: crate::runtime_data::RuntimeDataProducer,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            match scan_local_instances(&root, my_pid).await {
                Ok(instances) => {
                    publish_local_instance_scan_results(&runtime_data_producer, instances);
                }
                Err(e) => {
                    tracing::warn!("local instance scan failed: {e}");
                }
            }
        }
    })
}

pub(crate) fn publish_local_instance_scan_results(
    runtime_data_producer: &crate::runtime_data::RuntimeDataProducer,
    instances: Vec<LocalInstanceSnapshot>,
) -> bool {
    runtime_data_producer.replace_local_instances_snapshot(instances)
}

#[cfg(test)]
mod scan_tests {
    use super::*;
    use serial_test::serial;
    use tempfile::tempdir;

    fn write_owner_json(
        dir: &Path,
        pid: u32,
        api_port: Option<u16>,
        version: &str,
        started_at: i64,
    ) {
        let meta = serde_json::json!({
            "pid": pid,
            "api_port": api_port,
            "version": version,
            "started_at_unix": started_at,
            "mesh_llm_binary": "/usr/bin/mesh-llm",
        });
        let json = serde_json::to_string_pretty(&meta).expect("serialise owner meta");
        write_text_file_atomic(&dir.join("owner.json"), &json).expect("write owner.json");
    }

    #[tokio::test]
    #[serial]
    async fn scan_returns_empty_when_root_missing() {
        let tmp = tempdir().unwrap();
        let missing = tmp.path().join("nonexistent-runtime-root");
        let result = scan_local_instances(&missing, 1000)
            .await
            .expect("scan should not error for missing root");
        assert!(result.is_empty(), "missing root must yield empty result");
    }

    #[tokio::test]
    #[serial]
    async fn scan_includes_self() {
        let root = tempdir().unwrap();
        let my_pid = std::process::id();
        let instance_dir = root.path().join(my_pid.to_string());
        fs::create_dir_all(&instance_dir).unwrap();
        write_owner_json(&instance_dir, my_pid, Some(3131), "0.99.0-test", 1700000000);

        let result = scan_local_instances(root.path(), my_pid)
            .await
            .expect("scan should succeed");
        assert_eq!(result.len(), 1, "own instance must appear in results");
        assert!(
            result[0].is_self,
            "entry for own pid must have is_self=true"
        );
        assert_eq!(result[0].pid, my_pid);
    }

    #[tokio::test]
    #[serial]
    async fn scan_skips_dead_owners() {
        let root = tempdir().unwrap();
        // PID 999999 is almost certainly dead on any test machine.
        let dead_pid: u32 = 999_999;
        let instance_dir = root.path().join(dead_pid.to_string());
        fs::create_dir_all(&instance_dir).unwrap();
        write_owner_json(&instance_dir, dead_pid, None, "0.99.0-test", 1700000000);

        let result = scan_local_instances(root.path(), std::process::id())
            .await
            .expect("scan should succeed");
        assert!(
            result.is_empty(),
            "dead-owner entry must be skipped, got: {result:?}"
        );
    }

    #[tokio::test]
    #[serial]
    async fn scan_reads_all_fields() {
        let root = tempdir().unwrap();
        let my_pid = std::process::id();
        let instance_dir = root.path().join(my_pid.to_string());
        fs::create_dir_all(&instance_dir).unwrap();
        write_owner_json(&instance_dir, my_pid, Some(3131), "0.42.0", 1700000000);

        let result = scan_local_instances(root.path(), my_pid)
            .await
            .expect("scan should succeed");
        assert_eq!(result.len(), 1);
        let snap = &result[0];
        assert_eq!(snap.pid, my_pid);
        assert_eq!(snap.api_port, Some(3131));
        assert_eq!(snap.version.as_deref(), Some("0.42.0"));
        assert_eq!(snap.started_at_unix, 1700000000);
        assert_eq!(snap.runtime_dir, instance_dir);
        assert!(snap.is_self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;
    use tempfile::tempdir;

    struct EnvGuard {
        key: String,
        original: Option<String>,
    }

    impl EnvGuard {
        fn save_and_remove(key: &str) -> Self {
            let original = std::env::var(key).ok();
            #[allow(deprecated)]
            // SAFETY: the enclosing test contract is `#[serial]`, so this process
            // environment mutation cannot race another test.
            unsafe {
                // SAFETY: every caller is an enclosing `#[serial]` test.
                std::env::remove_var(key)
            };
            Self {
                key: key.to_string(),
                original,
            }
        }

        fn save_and_set(key: &str, value: &str) -> Self {
            let original = std::env::var(key).ok();
            #[allow(deprecated)]
            // SAFETY: the enclosing test contract is `#[serial]`, so this process
            // environment mutation cannot race another test.
            unsafe {
                // SAFETY: every caller is an enclosing `#[serial]` test.
                std::env::set_var(key, value)
            };
            Self {
                key: key.to_string(),
                original,
            }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.original {
                #[allow(deprecated)]
                // SAFETY: the enclosing test contract is `#[serial]`, so this process
                // environment mutation cannot race another test.
                Some(v) => unsafe { std::env::set_var(&self.key, v) },
                #[allow(deprecated)]
                // SAFETY: the enclosing test contract is `#[serial]`, so this process
                // environment mutation cannot race another test.
                None => unsafe { std::env::remove_var(&self.key) },
            }
        }
    }

    #[cfg(unix)]
    fn wait_until_unlocked(lock_path: &Path) -> bool {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while std::time::Instant::now() < deadline {
            if !is_locked(lock_path) {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        !is_locked(lock_path)
    }

    #[test]
    #[serial]
    fn runtime_root_respects_env_override() {
        let dir = tempdir().unwrap();
        let _g = EnvGuard::save_and_set("MESH_LLM_RUNTIME_ROOT", dir.path().to_str().unwrap());

        let root = runtime_root().expect("runtime_root should succeed");
        assert_eq!(root, dir.path());
    }

    #[test]
    #[serial]
    fn runtime_root_falls_back_to_xdg() {
        let dir = tempdir().unwrap();
        let _g_mesh = EnvGuard::save_and_remove("MESH_LLM_RUNTIME_ROOT");
        let _g_xdg = EnvGuard::save_and_set("XDG_RUNTIME_DIR", dir.path().to_str().unwrap());

        let root = runtime_root().expect("runtime_root should succeed with XDG");
        assert_eq!(root, dir.path().join("mesh-llm").join("runtime"));
    }

    #[cfg(not(windows))]
    #[test]
    #[serial]
    fn runtime_root_falls_back_to_home() {
        let dir = tempdir().unwrap();
        let _g_mesh = EnvGuard::save_and_remove("MESH_LLM_RUNTIME_ROOT");
        let _g_xdg = EnvGuard::save_and_remove("XDG_RUNTIME_DIR");
        let _g_home = EnvGuard::save_and_set("HOME", dir.path().to_str().unwrap());

        let root = runtime_root().expect("runtime_root should succeed with HOME");
        assert_eq!(root, dir.path().join(".mesh-llm").join("runtime"));
    }

    #[cfg(windows)]
    #[test]
    #[serial]
    fn runtime_root_falls_back_to_windows_profile_without_home() {
        let _g_mesh = EnvGuard::save_and_remove("MESH_LLM_RUNTIME_ROOT");
        let _g_xdg = EnvGuard::save_and_remove("XDG_RUNTIME_DIR");
        let _g_home = EnvGuard::save_and_remove("HOME");

        let home = dirs::home_dir().expect("Windows profile directory should be available");
        let root = runtime_root().expect("runtime_root should succeed without HOME on Windows");
        assert_eq!(root, home.join(".mesh-llm").join("runtime"));
    }

    #[test]
    fn empty_runtime_root_variables_count_as_unset() {
        let home = PathBuf::from("/home/node");
        let root = runtime_root_from(Some("".into()), Some("".into()), Some(home.clone()));
        assert_eq!(root.unwrap(), home.join(".mesh-llm").join("runtime"));
        let root = runtime_root_from(Some("".into()), Some("/run/user/1000".into()), None);
        assert_eq!(
            root.unwrap(),
            PathBuf::from("/run/user/1000/mesh-llm/runtime")
        );
    }

    #[test]
    #[serial]
    fn a_child_uses_the_runtime_root_of_the_variables_it_is_given() {
        let _g_mesh = EnvGuard::save_and_set("MESH_LLM_RUNTIME_ROOT", "inherited");
        let _g_xdg = EnvGuard::save_and_remove("XDG_RUNTIME_DIR");
        let root = |vars: &[(&str, &str)]| {
            let vars: Vec<(String, String)> = vars
                .iter()
                .map(|&(name, value)| (name.to_string(), value.to_string()))
                .collect();
            child_runtime_root(&vars).unwrap()
        };

        assert_eq!(root(&[("RUST_LOG", "info")]), PathBuf::from("inherited"));
        assert_eq!(
            root(&[
                ("MESH_LLM_RUNTIME_ROOT", "first"),
                ("mesh_llm_runtime_root", "last"),
            ]),
            PathBuf::from("last")
        );
        assert_eq!(
            root(&[("MESH_LLM_RUNTIME_ROOT", ""), ("XDG_RUNTIME_DIR", "xdg")]),
            PathBuf::from("xdg/mesh-llm/runtime")
        );
    }

    #[test]
    #[serial]
    fn runtime_root_bails_when_unset() {
        let _g_mesh = EnvGuard::save_and_remove("MESH_LLM_RUNTIME_ROOT");
        let _g_xdg = EnvGuard::save_and_remove("XDG_RUNTIME_DIR");
        let _g_home = EnvGuard::save_and_remove("HOME");

        let result = runtime_root_with_home(None);
        assert!(
            result.is_err(),
            "runtime_root must bail when no path source is set"
        );
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("HOME")
                || msg.contains("XDG_RUNTIME_DIR")
                || msg.contains("MESH_LLM_RUNTIME_ROOT"),
            "error message should name the missing env vars, got: {msg}"
        );
    }

    #[test]
    #[serial]
    fn acquire_creates_directories() {
        let dir = tempdir().unwrap();
        let _g = EnvGuard::save_and_set("MESH_LLM_RUNTIME_ROOT", dir.path().to_str().unwrap());

        let rt = InstanceRuntime::acquire(1001).expect("acquire should succeed");

        assert!(rt.dir().exists(), "runtime dir must be created");
        assert!(rt.dir().join("lock").exists(), "lock file must be created");
    }

    #[test]
    #[serial]
    #[cfg(unix)]
    fn acquire_holds_flock() {
        let dir = tempdir().unwrap();
        let _g = EnvGuard::save_and_set("MESH_LLM_RUNTIME_ROOT", dir.path().to_str().unwrap());

        let rt = InstanceRuntime::acquire(1002).expect("acquire should succeed");
        let lock_path = rt.dir().join("lock");

        assert!(
            is_locked(&lock_path),
            "lock file must be held while InstanceRuntime is live"
        );

        drop(rt);

        assert!(
            wait_until_unlocked(&lock_path),
            "lock file must be released after InstanceRuntime is dropped"
        );
    }

    #[test]
    #[serial]
    #[cfg(unix)]
    fn acquire_second_time_fails() {
        let dir = tempdir().unwrap();
        let _g = EnvGuard::save_and_set("MESH_LLM_RUNTIME_ROOT", dir.path().to_str().unwrap());

        let _rt = InstanceRuntime::acquire(1003).expect("first acquire should succeed");
        let result = InstanceRuntime::acquire(1003);
        assert!(
            result.is_err(),
            "second acquire of same pid slot must fail while first is held"
        );
    }

    #[test]
    #[serial]
    #[cfg(not(unix))]
    fn acquire_second_time_is_best_effort_without_flock() {
        let dir = tempdir().unwrap();
        let _g = EnvGuard::save_and_set("MESH_LLM_RUNTIME_ROOT", dir.path().to_str().unwrap());

        let _rt = InstanceRuntime::acquire(1003).expect("first acquire should succeed");
        InstanceRuntime::acquire(1003)
            .expect("non-Unix runtime acquisition is best-effort without flock");
    }

    #[test]
    #[serial]
    #[cfg(unix)]
    fn is_locked_returns_true_while_held() {
        let dir = tempdir().unwrap();
        let _g = EnvGuard::save_and_set("MESH_LLM_RUNTIME_ROOT", dir.path().to_str().unwrap());

        let rt = InstanceRuntime::acquire(1004).expect("acquire should succeed");
        let lock_path = rt.dir().join("lock");

        assert!(
            is_locked(&lock_path),
            "is_locked must return true while InstanceRuntime holds the flock"
        );
    }

    #[test]
    #[serial]
    #[cfg(unix)]
    fn is_locked_returns_false_after_drop() {
        let dir = tempdir().unwrap();
        let _g = EnvGuard::save_and_set("MESH_LLM_RUNTIME_ROOT", dir.path().to_str().unwrap());

        let rt = InstanceRuntime::acquire(1005).expect("acquire should succeed");
        let lock_path = rt.dir().join("lock");

        drop(rt);

        assert!(
            wait_until_unlocked(&lock_path),
            "is_locked must return false after InstanceRuntime is dropped"
        );
    }

    #[test]
    fn write_text_file_atomic_cleans_up_tmp_file_on_error() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("owner.json");
        fs::create_dir_all(&path).unwrap();

        let result = write_text_file_atomic(&path, "{}{}");
        assert!(result.is_err(), "rename into directory should fail");

        let tmp_path = super::tmp_path_for(&path);
        assert!(
            !tmp_path.exists(),
            "tmp file should be removed when the atomic write fails"
        );
    }

    #[test]
    fn validate_self_process_comm_returns_something() {
        let pid = std::process::id();
        let result = validate::process_comm(pid).expect("process_comm should not error for self");
        let comm = result.expect("process_comm should return Some for self process");
        assert!(!comm.is_empty(), "comm for self process must be non-empty");
    }

    #[test]
    fn validate_self_process_start_time_is_recent() {
        let pid = std::process::id();
        let t = match validate::process_started_at_unix(pid)
            .expect("process_started_at_unix should not error for self")
        {
            Some(t) => t,
            None => return,
        };
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;
        assert!(t > 0, "start time must be positive");
        assert!(
            now - t < 3600,
            "process must have started within the last hour, got t={t}, now={now}"
        );
    }

    #[test]
    fn validate_nonexistent_pid_is_dead() {
        assert_eq!(
            validate::process_liveness(999999),
            validate::Liveness::Dead,
            "PID 999999 must report Dead liveness"
        );
    }

    #[test]
    fn validate_pid_matches_rejects_wrong_comm() {
        let pid = std::process::id();
        assert!(
            !validate::validate_pid_matches(pid, "definitely-not-this-comm-string", 0),
            "wrong comm must cause validate_pid_matches to return false"
        );
    }

    #[test]
    fn validate_pid_matches_rejects_wrong_start_time() {
        let pid = std::process::id();
        let comm = match validate::process_comm(pid).ok().flatten() {
            Some(c) => c,
            None => return,
        };
        let t = match validate::process_started_at_unix(pid).ok().flatten() {
            Some(t) => t,
            None => return,
        };
        assert!(
            !validate::validate_pid_matches(pid, &comm, t + 60),
            "start time off by 60s must be rejected"
        );
    }

    #[test]
    fn process_name_matches_accepts_comm_match_for_self() {
        let pid = std::process::id();
        let comm = match validate::process_comm(pid).ok().flatten() {
            Some(c) => c,
            None => return,
        };
        assert!(
            validate::process_name_matches(pid, &comm),
            "a matching comm must be accepted even when executable basename differs"
        );
    }

    #[test]
    #[cfg(not(windows))]
    fn validate_pid_matches_accepts_within_tolerance() {
        let pid = std::process::id();
        let comm = match validate::process_comm(pid).ok().flatten() {
            Some(c) => c,
            None => return,
        };
        let t = match validate::process_started_at_unix(pid).ok().flatten() {
            Some(t) => t,
            None => return,
        };
        assert!(
            validate::validate_pid_matches(pid, &comm, t + 1),
            "start time off by 1s must be accepted (tolerance is {}s)",
            validate::START_TIME_TOLERANCE_SECS
        );
    }

    #[test]
    #[cfg(not(windows))]
    fn validate_pid_matches_rejects_outside_tolerance() {
        let pid = std::process::id();
        let comm = match validate::process_comm(pid).ok().flatten() {
            Some(c) => c,
            None => return,
        };
        let t = match validate::process_started_at_unix(pid).ok().flatten() {
            Some(t) => t,
            None => return,
        };
        assert!(
            !validate::validate_pid_matches(pid, &comm, t + 3),
            "start time off by 3s must be rejected (tolerance is {}s)",
            validate::START_TIME_TOLERANCE_SECS
        );
    }

    #[test]
    fn validate_current_process_start_time_is_positive() {
        if let Ok(t) = validate::current_process_start_time_unix() {
            assert!(
                t > 0,
                "current process start time must be positive, got {t}"
            );
        }
    }

    #[test]
    fn validate_liveness_dead_for_nonexistent_pid() {
        assert_eq!(
            validate::process_liveness(999999),
            validate::Liveness::Dead,
            "liveness for nonexistent PID 999999 must be Dead"
        );
    }
}
