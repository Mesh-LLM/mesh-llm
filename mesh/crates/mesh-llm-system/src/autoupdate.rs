use anyhow::{Context, Result, bail};
use mesh_llm_events::{OutputEvent, emit_event};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::backend;
use crate::release_target::ReleaseTarget;

mod attempt_limit;
mod platform_probe;
mod release_fetch;

#[cfg(windows)]
pub use release_fetch::update_script_left_by;
pub use release_fetch::{latest_release_version, version_newer};

use platform_probe::{installed_bundle_flavor, preferred_bundle_flavor_for_current_host};
#[cfg(not(windows))]
use release_fetch::INSTALL_SCRIPT_URL;
use release_fetch::{
    CudaBundleOrder, InstallOutcome, PostInstallAction, RELEASES_URL, ReleaseAssetPreference,
    current_release_target, describe_requested_update, exec_current_binary, host_cuda_bundle_order,
    install_latest_bundle, latest_release_info, mesh_binary_name, path_is_writable,
    platform_has_release_assets, release_asset_candidates, release_has_any_platform_asset,
    resolve_release_asset_name, resolve_release_info,
};

/// Set on the binary the self-updater `exec`s, so the restarted process knows
/// it is a continuation rather than a fresh start and does not update again.
///
/// The value is the version being replaced. It doubles as the only record of
/// where the restart came from: `exec` discards the old process image, so
/// anything that process had queued and not yet flushed is gone, and the new
/// one cannot otherwise know it succeeded an older build.
///
/// Mirrored as `ENV_SELF_UPDATE_MARKER` in `mesh-llm-analytics`, which reads
/// it without depending on this crate. `mesh-llm-commands` tests that the two
/// agree.
pub const SELF_UPDATE_ATTEMPTED_ENV: &str = "MESH_LLM_SELF_UPDATE_ATTEMPTED";

/// Set by the Windows service host on the `serve` it runs. A `serve` that exits
/// to update itself then exits with [`UPDATE_HANDOFF_EXIT_CODE`], so the host
/// does not take it for a node that was stopped.
///
/// A service host can run a node newer than itself, so neither may change.
pub const SERVICE_HOST_ENV: &str = "MESH_LLM_SERVICE_HOST";
pub const UPDATE_HANDOFF_EXIT_CODE: i32 = 75;

/// Set on processes this crate spawns that are not a user action.
///
/// Only the bundle-verification child uses it today: it runs the extracted
/// binary with `--version` before the install commits, and that child must not
/// report, record a version, or count as a command.
///
/// Mirrored as `ENV_INTERNAL_HELPER` in `mesh-llm-analytics`, which reads it.
/// `mesh-llm-commands` tests that the two agree.
pub const INTERNAL_HELPER_ENV: &str = "MESH_LLM_INTERNAL_HELPER";

/// Set by a packager at build time, e.g. "Update mesh-llm with pacman.".
/// The new-version notice shows it, and `mesh-llm update` and
/// `--auto-update` stand down, as rustup's `no-self-update` does.
const BUILD_UPDATE_HINT: Option<&str> = option_env!("MESH_LLM_UPDATE_HINT");

/// The packager's hint; an empty one counts as unset.
fn update_hint() -> Option<&'static str> {
    non_blank(BUILD_UPDATE_HINT)
}

fn non_blank(hint: Option<&str>) -> Option<&str> {
    let hint = hint?.trim();
    (!hint.is_empty()).then_some(hint)
}

struct UpdateTarget {
    exe: PathBuf,
    install_dir: PathBuf,
    release_target: ReleaseTarget,
    bundle_flavor: backend::BinaryFlavor,
}

impl UpdateTarget {
    /// Whether an update can write here. The update stages the new bundle
    /// files into the install directory and renames them over the old ones,
    /// so the directory is what must be writable. `path_is_writable` probes
    /// by creating a file inside the path it is given, so it must not be
    /// given the binary itself: that probe always fails.
    fn install_dir_is_writable(&self) -> bool {
        path_is_writable(&self.install_dir)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AutoUpdateOptions {
    pub auto_update: bool,
    pub plugin_requested: bool,
    pub command_is_update: bool,
    pub llama_flavor: Option<backend::BinaryFlavor>,
    pub current_version: &'static str,
}

#[derive(Clone, Copy, Debug)]
pub struct UpdateCommandOptions<'a> {
    pub flavor: Option<backend::BinaryFlavor>,
    pub detect_flavor: bool,
    pub requested_version: Option<&'a str>,
    pub current_version: &'static str,
}

enum NoticeGuidance<'a> {
    RunUpdateCommand,
    PackageManager,
    Hint(&'a str),
    #[cfg(not(windows))]
    ReinstallScript,
    #[cfg(windows)]
    DownloadReleases,
}

/// A newer-version notice for callers to surface through their own output
/// facility; this crate performs no console I/O of its own.
#[derive(Clone, Debug)]
pub struct UpdateNotice {
    pub message: String,
}

fn notice_message(
    current_version: &str,
    latest_version: &str,
    guidance: NoticeGuidance<'_>,
) -> String {
    match guidance {
        NoticeGuidance::RunUpdateCommand => format!(
            "✨ New version: v{current_version} -> v{latest_version}. Run 'mesh-llm update'."
        ),
        NoticeGuidance::PackageManager => format!(
            "✨ New version: v{current_version} -> v{latest_version}. Update it with your package manager, or as the user who installed it."
        ),
        NoticeGuidance::Hint(hint) => {
            format!("✨ New version: v{current_version} -> v{latest_version}. {hint}")
        }
        #[cfg(not(windows))]
        NoticeGuidance::ReinstallScript => format!(
            "✨ New version: v{current_version} -> v{latest_version}. Reinstall with: curl -fsSL {} | bash",
            release_fetch::INSTALL_SCRIPT_URL
        ),
        #[cfg(windows)]
        NoticeGuidance::DownloadReleases => format!(
            "✨ New version: v{current_version} -> v{latest_version}. Download from {RELEASES_URL}"
        ),
    }
}

/// Checks for a newer release and returns a notice when one is available.
///
/// Returns `None` when the platform has no release assets, no release could be
/// fetched, or the local version is not older than the latest release. Callers
/// are responsible for presenting [`UpdateNotice::message`] through their own
/// output facility.
pub async fn check_for_update(current_version: &str) -> Option<UpdateNotice> {
    if !release_check_applies(update_hint(), platform_has_release_assets()) {
        return None;
    }
    let release = latest_release_info().await?;
    if !version_newer(&release.version, current_version) {
        return None;
    }
    let exe = std::env::current_exe().ok();
    // Before the asset checks: a package manager builds its own binary, so a
    // release without one for this platform still matters to it.
    if let Some(notice) = package_manager_notice(
        update_hint(),
        exe.as_deref(),
        current_version,
        &release.version,
    ) {
        return Some(notice);
    }
    // Determine whether this is a bundle install and, if so, whether the
    // specific installed flavor's asset is present in the new release.
    let bundle_asset = exe.as_deref().and_then(|exe| {
        let (_, flavor) = bundle_install_dir(exe, None)?;
        current_release_target(flavor).and_then(|target| {
            // Presence only: the CUDA bundle order cannot change the answer.
            resolve_release_asset_name(
                &release,
                target,
                ReleaseAssetPreference::StableFirst,
                CudaBundleOrder::Cuda12First,
            )
        })
    });
    let has_matching_bundle_asset = bundle_asset
        .as_ref()
        .is_some_and(|asset| release_fetch::release_has_asset(&release, asset));
    let guidance = if has_matching_bundle_asset {
        NoticeGuidance::RunUpdateCommand
    } else {
        // Either not a bundle install, or the installed flavor's asset is not
        // published in the new release — fall back to generic guidance.
        if !release_has_any_platform_asset(&release, std::env::consts::OS, std::env::consts::ARCH) {
            return None;
        }
        #[cfg(not(windows))]
        {
            NoticeGuidance::ReinstallScript
        }
        #[cfg(windows)]
        {
            NoticeGuidance::DownloadReleases
        }
    };
    Some(UpdateNotice {
        message: notice_message(current_version, &release.version, guidance),
    })
}

/// The notice for a package-managed install: the packager's hint, or, without
/// one, a generic one for a binary its user can't replace (`mesh-llm update`
/// would fail there, and the install script would put a second copy beside it).
fn package_manager_notice(
    hint: Option<&str>,
    exe: Option<&Path>,
    current_version: &str,
    latest_version: &str,
) -> Option<UpdateNotice> {
    let guidance = match hint {
        Some(hint) => NoticeGuidance::Hint(hint),
        None if exe.and_then(Path::parent).is_some_and(dir_closed_to_writes) => {
            NoticeGuidance::PackageManager
        }
        None => return None,
    };
    Some(UpdateNotice {
        message: notice_message(current_version, latest_version, guidance),
    })
}

/// Whether this user can't write to `dir`, asked without writing to it: a
/// passive check must not touch the install directory. Windows installs go to
/// a writable per-user directory, so this only judges Unix.
#[cfg(unix)]
fn dir_closed_to_writes(dir: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let Ok(path) = std::ffi::CString::new(dir.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: `path` is a NUL-terminated string that outlives the call.
    unsafe { libc::access(path.as_ptr(), libc::W_OK) != 0 }
}

#[cfg(not(unix))]
fn dir_closed_to_writes(_dir: &Path) -> bool {
    false
}

/// Whether a release can matter to this build: a packaged build hears about
/// releases even where none ships a binary, as its package builds its own.
fn release_check_applies(hint: Option<&str>, platform_has_assets: bool) -> bool {
    hint.is_some() || platform_has_assets
}

/// `mesh-llm update` on a packaged build: refuse with the packager's hint.
fn refuse_packaged_update(hint: Option<&str>) -> Result<()> {
    match hint {
        Some(hint) => bail!("This mesh-llm is updated by its package manager. {hint}"),
        None => Ok(()),
    }
}

/// Apply a newer release at node startup, when enabled.
///
/// `plugin_gate` is the plugin compatibility check and repair every host
/// upgrade owes the installed plugins (the same one `mesh-llm update` runs).
/// It receives the release version and runs after every other preflight and
/// before the host is replaced; an `Err` keeps the running host and leaves
/// startup to continue on it. The caller reports why through its own output,
/// because it knows what it printed.
///
/// `failed_start` is why this start is about to give up. Such a start checks
/// at most once an hour, and shows that reason before it updates.
///
/// `pinned_runtime` reads the native runtime version the config names, if any:
/// see [`apply_prepared_update`].
pub async fn maybe_auto_update(
    options: AutoUpdateOptions,
    failed_start: Option<&anyhow::Error>,
    plugin_gate: impl AsyncFnOnce(&str) -> Result<()>,
    pinned_runtime: impl FnOnce() -> Result<Option<String>>,
) -> Result<bool> {
    if !auto_update_wanted(options, update_hint()) {
        return Ok(false);
    }
    let Some(target) = discover_update_target(options.llama_flavor) else {
        return Ok(false);
    };
    let release = if failed_start.is_some() {
        let cache_dir = crate::native_runtime_install::mesh_cache_dir();
        attempt_limit::release_for_failed_start(&cache_dir, latest_release_info()).await
    } else {
        latest_release_info().await
    };
    let Some(release) = release else {
        return Ok(true);
    };
    apply_release_if_newer(
        release,
        target,
        PostInstallAction::RestartCurrentProcess,
        options.current_version,
        failed_start,
        plugin_gate,
        async |target, release, asset_name, action| {
            install_latest_bundle(
                &target.exe,
                &target.install_dir,
                release,
                asset_name,
                target.bundle_flavor,
                action,
                pinned_runtime,
            )
            .await
        },
    )
    .await
}

/// An update whose every pre-mutating check has passed: the install target,
/// the release to move to, and the bundle asset that serves it. Preparing
/// makes no changes to the machine, so a caller can run its own work
/// (plugin compatibility repairs, for example) between preparation and
/// [`apply_prepared_update`] knowing the host install itself will not fail
/// on a condition that was already checked.
pub struct PreparedUpdate {
    target: UpdateTarget,
    release: crate::autoupdate::release_fetch::ReleaseInfo,
    asset_name: String,
    requested_version: Option<String>,
}

impl PreparedUpdate {
    /// The host version this update moves to: what plugin compatibility is
    /// judged against.
    pub fn release_version(&self) -> &str {
        &self.release.version
    }
}

/// Resolve and preflight an update: the install target, the release, the
/// bundle asset for this platform, and install-dir writability. `Ok(None)`
/// means there is nothing to do (already up to date); that case prints its
/// own line. Every other failure is an `Err` before anything is touched.
pub async fn prepare_update_command(
    options: UpdateCommandOptions<'_>,
) -> Result<Option<PreparedUpdate>> {
    refuse_packaged_update(update_hint())?;
    let mut console = mesh_llm_events::console_err();
    let target = require_update_target(options.flavor, options.detect_flavor)?;
    let requested_version = options.requested_version;
    let Some(release) = resolve_release_info(requested_version).await? else {
        bail!("Could not check for a release right now. Try again shortly.");
    };
    if requested_version.is_none() && !version_newer(&release.version, options.current_version) {
        writeln!(
            console,
            "mesh-llm is already up to date (v{}).",
            options.current_version
        )?;
        return Ok(None);
    }
    let asset_preference = if requested_version.is_some() {
        ReleaseAssetPreference::VersionedFirst
    } else {
        ReleaseAssetPreference::StableFirst
    };
    let cuda_order = host_cuda_bundle_order(target.release_target);
    let Some(asset_name) = resolve_release_asset_name(
        &release,
        target.release_target,
        asset_preference,
        cuda_order,
    ) else {
        bail!(
            "Release v{} does not include a bundle for this install (tried: {}).",
            release.version,
            release_asset_candidates(
                target.release_target,
                &release.tag,
                asset_preference,
                cuda_order
            )
            .join(", ")
        );
    };
    if !target.install_dir_is_writable() {
        bail!(
            "{} is not writable. If a package manager installed mesh-llm, update it there.",
            target.install_dir.display()
        );
    }
    Ok(Some(PreparedUpdate {
        target,
        release,
        asset_name,
        requested_version: requested_version.map(str::to_string),
    }))
}

/// Download and install a prepared update. Only failures that could not be
/// preflighted (the download, staging verification) can fail here.
///
/// On Windows the update also removes old native runtimes from the cache. It
/// keeps the version `pinned_runtime` returns, and all of them on an error.
pub async fn apply_prepared_update(
    prepared: &PreparedUpdate,
    current_version: &'static str,
    pinned_runtime: impl FnOnce() -> Result<Option<String>>,
) -> Result<()> {
    let mut console = mesh_llm_events::console_err();
    let target = &prepared.target;
    let release = &prepared.release;
    let asset_name = &prepared.asset_name;
    let requested_version = prepared.requested_version.as_deref();

    writeln!(
        console,
        "⬇️ {} mesh-llm v{} -> v{} ({})...",
        describe_requested_update(
            &release.version,
            current_version,
            requested_version.is_some()
        ),
        current_version,
        release.version,
        target.bundle_flavor.suffix()
    )?;
    match install_latest_bundle(
        &target.exe,
        &target.install_dir,
        release,
        asset_name,
        target.bundle_flavor,
        PostInstallAction::ExitAfterInstall,
        pinned_runtime,
    )
    .await
    {
        Ok(InstallOutcome::ExitNow | InstallOutcome::RestartNow) => {
            writeln!(console, "✅ Updated to v{}", release.version)?;
            writeln!(console, "{RUNNING_NODE_NOTE}")?;
            Ok(())
        }
        Ok(InstallOutcome::HandoffAndExit) => {
            writeln!(
                console,
                "✅ Applying update to v{}; exiting so the installer can finish",
                release.version
            )?;
            writeln!(console, "{RUNNING_NODE_NOTE}")?;
            std::process::exit(0);
        }
        Err(err) => Err(err),
    }
}

/// `mesh-llm update` replaces the program on disk and stops no node.
const RUNNING_NODE_NOTE: &str =
    "   A node that is already running keeps its version until you restart it.";

/// A packaged build never replaces itself.
fn auto_update_wanted(options: AutoUpdateOptions, hint: Option<&str>) -> bool {
    hint.is_none() && should_attempt_auto_update(options)
}

fn should_attempt_auto_update(options: AutoUpdateOptions) -> bool {
    options.auto_update
        && !options.plugin_requested
        && !options.command_is_update
        && std::env::var_os(SELF_UPDATE_ATTEMPTED_ENV).is_none()
}

fn discover_update_target(llama_flavor: Option<backend::BinaryFlavor>) -> Option<UpdateTarget> {
    let exe = std::env::current_exe().ok()?;
    let (install_dir, bundle_flavor) = bundle_install_dir(&exe, llama_flavor)?;
    let release_target = current_release_target(bundle_flavor)?;
    Some(UpdateTarget {
        exe,
        install_dir,
        release_target,
        bundle_flavor,
    })
}

fn require_update_target(
    flavor: Option<backend::BinaryFlavor>,
    detect_flavor: bool,
) -> Result<UpdateTarget> {
    if !platform_has_release_assets() {
        bail!(
            "`mesh-llm update` is not supported on this platform. Download the latest release from {RELEASES_URL}."
        );
    }
    if detect_flavor && flavor.is_some() {
        bail!("`mesh-llm update --detect-flavor` cannot be combined with `--flavor`.");
    }

    let exe = std::env::current_exe().context("Cannot determine mesh-llm executable path")?;
    let selected_flavor = if detect_flavor {
        preferred_bundle_flavor_for_current_host()
    } else {
        flavor
    };
    let Some((install_dir, bundle_flavor)) = bundle_install_dir(&exe, selected_flavor) else {
        bail!(
            "`mesh-llm update` only works for release-bundle installs. If a package manager installed mesh-llm, update it there. Current executable: {}",
            exe.display()
        );
    };
    let Some(release_target) = current_release_target(bundle_flavor) else {
        #[cfg(not(windows))]
        bail!(
            "No published release bundle matches this install. Reinstall with {INSTALL_SCRIPT_URL}."
        );
        #[cfg(windows)]
        bail!(
            "No published release bundle matches this install. Download the latest release from {RELEASES_URL}."
        );
    };

    Ok(UpdateTarget {
        exe,
        install_dir,
        release_target,
        bundle_flavor,
    })
}

async fn apply_release_if_newer(
    release: release_fetch::ReleaseInfo,
    target: UpdateTarget,
    action: PostInstallAction,
    current_version: &str,
    failed_start: Option<&anyhow::Error>,
    plugin_gate: impl AsyncFnOnce(&str) -> Result<()>,
    install: impl AsyncFnOnce(
        &UpdateTarget,
        &release_fetch::ReleaseInfo,
        &str,
        PostInstallAction,
    ) -> Result<InstallOutcome>,
) -> Result<bool> {
    if !version_newer(&release.version, current_version) {
        return Ok(true);
    }
    let Some(asset_name) = resolve_release_asset_name(
        &release,
        target.release_target,
        ReleaseAssetPreference::StableFirst,
        host_cuda_bundle_order(target.release_target),
    ) else {
        return Ok(false);
    };
    if !target.install_dir_is_writable() {
        let _ = emit_event(OutputEvent::AutoUpdate {
            message: format!(
                "⚠️  Auto-update skipped: {} is not writable. If a package manager installed mesh-llm, update it there.",
                target.install_dir.display()
            ),
            version: None,
        });
        return Ok(true);
    }

    if let Some(error) = failed_start {
        let _ = emit_event(OutputEvent::AutoUpdate {
            message: format!("⚠️  This start failed: {error:#}"),
            version: None,
        });
    }
    // Same plugin checks and repairs as `mesh-llm update`, before the host
    // is touched: a refusal keeps this running host.
    if let Err(error) = plugin_gate(&release.version).await {
        let _ = emit_event(OutputEvent::AutoUpdate {
            message: format!(
                "⚠️  Auto-update to v{} not applied; staying on v{current_version}: {error:#}",
                release.version
            ),
            version: None,
        });
        return Ok(true);
    }

    let _ = emit_event(OutputEvent::AutoUpdate {
        message: format!(
            "⬇️ Updating mesh-llm v{current_version} -> v{} ({})...",
            release.version,
            target.bundle_flavor.suffix()
        ),
        version: Some(release.version.clone()),
    });
    match install(&target, &release, &asset_name, action).await {
        Ok(outcome @ (InstallOutcome::RestartNow | InstallOutcome::HandoffAndExit)) => {
            let _ = emit_event(OutputEvent::AutoUpdate {
                message: format!("✅ Updated to v{}; restarting", release.version),
                version: Some(release.version.clone()),
            });
            // Messages still queued would end with this process.
            let _ = mesh_llm_events::flush_output().await;
            if matches!(outcome, InstallOutcome::HandoffAndExit) {
                let hosted = std::env::var_os(SERVICE_HOST_ENV).is_some();
                std::process::exit(if hosted { UPDATE_HANDOFF_EXIT_CODE } else { 0 });
            }
            // Carry the outgoing version across the `exec`. The restarted
            // process reports the upgrade; this one cannot, because `exec`
            // replaces it before anything it queued can be flushed.
            exec_current_binary(&target.exe, SELF_UPDATE_ATTEMPTED_ENV, current_version)?;
        }
        Ok(InstallOutcome::ExitNow) => {
            let _ = emit_event(OutputEvent::AutoUpdate {
                message: format!("✅ Updated to v{}", release.version),
                version: Some(release.version.clone()),
            });
        }
        Err(err) => {
            let _ = emit_event(OutputEvent::AutoUpdate {
                message: format!("⚠️  Auto-update failed: {err}"),
                version: None,
            });
        }
    }

    Ok(true)
}

fn bundle_install_dir(
    exe: &Path,
    requested_flavor: Option<backend::BinaryFlavor>,
) -> Option<(PathBuf, backend::BinaryFlavor)> {
    let dir = exe.parent()?;
    let file_name = exe.file_name()?.to_str()?;
    #[cfg(windows)]
    {
        if !file_name.eq_ignore_ascii_case(&mesh_binary_name()) {
            return None;
        }
    }
    #[cfg(not(windows))]
    {
        if file_name != mesh_binary_name() {
            return None;
        }
    }
    let flavor = installed_bundle_flavor(dir, requested_flavor)?;
    Some((dir.to_path_buf(), flavor))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(name: &str) -> PathBuf {
        let unique = format!(
            "mesh-llm-{name}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let path = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    #[serial]
    fn test_should_attempt_auto_update_only_when_flag_is_set() {
        // SAFETY: the enclosing test contract is `#[serial]`, so this process
        // environment mutation cannot race another test.
        unsafe { std::env::remove_var(SELF_UPDATE_ATTEMPTED_ENV) };
        assert!(should_attempt_auto_update(AutoUpdateOptions {
            auto_update: true,
            plugin_requested: false,
            command_is_update: false,
            llama_flavor: None,
            current_version: "0.68.0",
        }));

        assert!(!should_attempt_auto_update(AutoUpdateOptions {
            auto_update: false,
            plugin_requested: false,
            command_is_update: false,
            llama_flavor: None,
            current_version: "0.68.0",
        }));

        assert!(!should_attempt_auto_update(AutoUpdateOptions {
            auto_update: true,
            plugin_requested: false,
            command_is_update: true,
            llama_flavor: None,
            current_version: "0.68.0",
        }));
    }

    #[test]
    #[serial]
    fn test_should_attempt_auto_update_respects_restart_guard() {
        // SAFETY: the enclosing test contract is `#[serial]`, so this process
        // environment mutation cannot race another test.
        unsafe { std::env::set_var(SELF_UPDATE_ATTEMPTED_ENV, "1") };
        assert!(!should_attempt_auto_update(AutoUpdateOptions {
            auto_update: true,
            plugin_requested: false,
            command_is_update: false,
            llama_flavor: None,
            current_version: "0.68.0",
        }));
        // SAFETY: the enclosing test contract is `#[serial]`, so this process
        // environment mutation cannot race another test.
        unsafe { std::env::remove_var(SELF_UPDATE_ATTEMPTED_ENV) };
    }

    #[test]
    fn test_detect_flavor_rejects_explicit_flavor() {
        let err = match require_update_target(Some(backend::BinaryFlavor::Vulkan), true) {
            Ok(_) => panic!("conflicting flavor options should fail before install inspection"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("cannot be combined"),
            "unexpected error: {err:#}"
        );
    }

    fn update_target_in(dir: &Path) -> UpdateTarget {
        let exe = dir.join(mesh_binary_name());
        std::fs::write(&exe, b"binary").unwrap();
        UpdateTarget {
            exe,
            install_dir: dir.to_path_buf(),
            release_target: ReleaseTarget::from_raw("linux", "x86_64", backend::BinaryFlavor::Cpu)
                .unwrap(),
            bundle_flavor: backend::BinaryFlavor::Cpu,
        }
    }

    #[test]
    fn test_an_update_checks_the_install_dir_not_the_binary() {
        let dir = temp_dir("update-target-writable");
        let target = update_target_in(&dir);
        // The probe creates a file inside the path it is given, so the
        // binary's own path never passes; checking it refused every update.
        assert!(!path_is_writable(&target.exe));
        assert!(target.install_dir_is_writable());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_bundle_install_dir_uses_requested_or_detected_flavor() {
        let dir = temp_dir("bundle-install");
        let exe = dir.join(mesh_binary_name());
        std::fs::write(&exe, b"binary").unwrap();
        let detected_flavor = preferred_bundle_flavor_for_current_host().unwrap();

        assert_eq!(
            bundle_install_dir(&exe, None),
            Some((dir.clone(), detected_flavor))
        );
        assert_eq!(
            bundle_install_dir(&exe, Some(backend::BinaryFlavor::Vulkan)),
            Some((dir.clone(), backend::BinaryFlavor::Vulkan))
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_notice_message_run_update_command() {
        assert_eq!(
            notice_message("0.76.0-rc3", "0.99.0", NoticeGuidance::RunUpdateCommand),
            "✨ New version: v0.76.0-rc3 -> v0.99.0. Run 'mesh-llm update'."
        );
    }

    #[cfg(not(windows))]
    #[test]
    fn test_notice_message_reinstall_script() {
        let install_script_url = release_fetch::INSTALL_SCRIPT_URL;
        assert_eq!(
            notice_message("0.75.2", "1.4.0", NoticeGuidance::ReinstallScript),
            format!(
                "✨ New version: v0.75.2 -> v1.4.0. Reinstall with: curl -fsSL {install_script_url} | bash"
            )
        );
    }

    #[cfg(windows)]
    #[test]
    fn test_notice_message_download_releases() {
        assert_eq!(
            notice_message("0.75.2", "1.4.0", NoticeGuidance::DownloadReleases),
            format!("✨ New version: v0.75.2 -> v1.4.0. Download from {RELEASES_URL}")
        );
    }

    #[test]
    fn test_notice_message_package_manager() {
        assert_eq!(
            notice_message("0.81.0", "0.82.0", NoticeGuidance::PackageManager),
            "✨ New version: v0.81.0 -> v0.82.0. Update it with your package manager, or as the user who installed it."
        );
    }

    #[test]
    fn test_a_binary_in_a_writable_dir_gets_the_usual_notice() {
        let dir = temp_dir("notice-writable");
        let exe = dir.join(mesh_binary_name());
        let notice = package_manager_notice(None, Some(&exe), "0.81.0", "0.82.0");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(notice.is_none());
    }

    #[cfg(unix)]
    #[test]
    fn test_a_binary_in_a_dir_that_cannot_be_written_points_at_the_package_manager() {
        // A missing directory can't be written even by root, unlike a
        // read-only one.
        let dir = temp_dir("notice-read-only");
        let exe = dir.join("missing").join(mesh_binary_name());
        let notice = package_manager_notice(None, Some(&exe), "0.81.0", "0.82.0");
        let _ = std::fs::remove_dir_all(&dir);
        let notice = notice.expect("a read-only install gets the package manager notice");
        assert_eq!(
            notice.message,
            "✨ New version: v0.81.0 -> v0.82.0. Update it with your package manager, or as the user who installed it."
        );
    }

    #[test]
    fn test_the_packagers_hint_wins_wherever_the_binary_is() {
        let dir = temp_dir("notice-hint");
        let exe = dir.join(mesh_binary_name());
        let hint = "Update mesh-llm with pacman.";
        let writable = package_manager_notice(Some(hint), Some(&exe), "0.81.0", "0.82.0");
        let unknown = package_manager_notice(Some(hint), None, "0.81.0", "0.82.0");
        let _ = std::fs::remove_dir_all(&dir);
        for notice in [writable, unknown] {
            assert_eq!(
                notice.expect("a hinted build always gets its hint").message,
                "✨ New version: v0.81.0 -> v0.82.0. Update mesh-llm with pacman."
            );
        }
    }

    #[test]
    fn test_a_packaged_build_checks_releases_on_any_platform() {
        assert!(release_check_applies(None, true));
        assert!(!release_check_applies(None, false));
        assert!(release_check_applies(Some("Use apt."), false));
        assert!(release_check_applies(Some("Use apt."), true));
    }

    #[test]
    fn test_a_blank_build_hint_counts_as_unset() {
        assert_eq!(non_blank(None), None);
        assert_eq!(non_blank(Some("")), None);
        assert_eq!(non_blank(Some("  ")), None);
        assert_eq!(non_blank(Some("Use apt.")), Some("Use apt."));
        assert_eq!(non_blank(Some(" Use apt.\n")), Some("Use apt."));
    }

    #[test]
    fn test_the_build_hint_is_what_the_build_set() {
        // Holds with or without MESH_LLM_UPDATE_HINT, so packagers can run
        // the tests in their build.
        assert_eq!(update_hint(), non_blank(BUILD_UPDATE_HINT));
        assert_ne!(update_hint(), Some(""));
    }

    #[test]
    fn test_a_packaged_build_refuses_to_update_itself() {
        let error = refuse_packaged_update(Some("Update mesh-llm with pacman."))
            .expect_err("a hinted build refuses");
        assert_eq!(
            error.to_string(),
            "This mesh-llm is updated by its package manager. Update mesh-llm with pacman."
        );
        assert!(refuse_packaged_update(None).is_ok());
    }

    #[test]
    #[serial]
    fn test_a_packaged_build_never_auto_updates() {
        let _restore = SelfUpdateMarkerGuard::removed();
        let options = AutoUpdateOptions {
            auto_update: true,
            plugin_requested: false,
            command_is_update: false,
            llama_flavor: None,
            current_version: "0.81.0",
        };
        assert!(auto_update_wanted(options, None));
        assert!(!auto_update_wanted(
            options,
            Some("Update mesh-llm with pacman.")
        ));
    }

    /// Removes `SELF_UPDATE_ATTEMPTED_ENV` for one `#[serial]` test and puts
    /// the previous value back on drop, even when an assertion fails.
    struct SelfUpdateMarkerGuard(Option<std::ffi::OsString>);

    impl SelfUpdateMarkerGuard {
        fn removed() -> Self {
            let previous = std::env::var_os(SELF_UPDATE_ATTEMPTED_ENV);
            // SAFETY: the enclosing test contract is `#[serial]`, so this
            // process environment mutation cannot race another test.
            unsafe { std::env::remove_var(SELF_UPDATE_ATTEMPTED_ENV) };
            Self(previous)
        }
    }

    impl Drop for SelfUpdateMarkerGuard {
        fn drop(&mut self) {
            if let Some(previous) = self.0.take() {
                // SAFETY: still inside the `#[serial]` test that removed it.
                unsafe { std::env::set_var(SELF_UPDATE_ATTEMPTED_ENV, previous) };
            }
        }
    }

    #[test]
    fn test_update_notice_carries_complete_user_facing_text() {
        let message = notice_message("0.1.0", "9.9.9", NoticeGuidance::RunUpdateCommand);
        let UpdateNotice { message: carried } = UpdateNotice { message };
        assert!(carried.starts_with("✨ New version: v0.1.0 -> v9.9.9."));
    }

    // The automatic update must run the same plugin gate as `mesh-llm update`
    // and must not replace the host when the gate refuses.
    /// Poll a future that never waits on I/O to completion, so the flow runs
    /// without an async runtime; a pending future is a test bug.
    fn ready_now<T>(future: impl Future<Output = T>) -> T {
        let mut future = std::pin::pin!(future);
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        match future.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(value) => value,
            std::task::Poll::Pending => panic!("future was not immediately ready"),
        }
    }

    fn auto_update_fixture(dir: &Path) -> Option<(UpdateTarget, release_fetch::ReleaseInfo)> {
        let tag = "v99.0.0";
        let (flavor, release_target, assets) =
            backend::BinaryFlavor::ALL.into_iter().find_map(|flavor| {
                let release_target = current_release_target(flavor)?;
                let assets = release_asset_candidates(
                    release_target,
                    tag,
                    ReleaseAssetPreference::StableFirst,
                    host_cuda_bundle_order(release_target),
                );
                (!assets.is_empty()).then_some((flavor, release_target, assets))
            })?;
        let release = release_fetch::ReleaseInfo::with_assets(tag, "99.0.0", &assets);
        let target = UpdateTarget {
            exe: dir.join("mesh-llm"),
            install_dir: dir.to_path_buf(),
            release_target,
            bundle_flavor: flavor,
        };
        Some((target, release))
    }

    /// Keeps the update messages and where they were flushed.
    #[derive(Default)]
    struct RecordingSink(std::sync::Mutex<Vec<String>>);

    impl mesh_llm_events::OutputSink for RecordingSink {
        fn emit_event(&self, event: OutputEvent) -> std::io::Result<()> {
            if let OutputEvent::AutoUpdate { message, .. } = event {
                self.0.lock().unwrap().push(message);
            }
            Ok(())
        }

        fn flush(&self) -> mesh_llm_events::OutputSinkFuture<'_, ()> {
            self.0.lock().unwrap().push("flushed".to_string());
            Box::pin(async { Ok(()) })
        }
    }

    #[test]
    #[serial]
    fn a_failed_start_shows_why_and_writes_it_before_the_restart() {
        let dir = temp_dir("auto-update-failed-start");
        let Some((mut target, release)) = auto_update_fixture(&dir) else {
            return;
        };
        // No system takes this path, so the restart fails and the test goes on.
        target.exe = PathBuf::from("mesh-llm\0");
        let sink = std::sync::Arc::new(RecordingSink::default());
        mesh_llm_events::set_output_sink(sink.clone());
        let restarted = ready_now(apply_release_if_newer(
            release,
            target,
            PostInstallAction::RestartCurrentProcess,
            "0.1.0",
            Some(&anyhow::anyhow!("no such library").context("runtime does not load")),
            async |_| {
                let _ = emit_event(OutputEvent::AutoUpdate {
                    message: "repairing plugins".to_string(),
                    version: None,
                });
                Ok(())
            },
            async |_, _, _, _| Ok(InstallOutcome::RestartNow),
        ));
        mesh_llm_events::clear_output_sink();
        assert!(restarted.is_err());
        let shown = sink.0.lock().unwrap();
        let [failure, repairing, updating, restarting, flushed] = &shown[..] else {
            panic!("{shown:?}");
        };
        assert!(failure.ends_with("runtime does not load: no such library"));
        assert_eq!(repairing, "repairing plugins");
        assert!(updating.contains("Updating mesh-llm v0.1.0 -> v99.0.0"));
        assert!(restarting.contains("Updated to v99.0.0; restarting"));
        assert_eq!(flushed, "flushed");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    #[serial]
    fn auto_update_runs_the_plugin_gate_before_installing() {
        let dir = temp_dir("auto-update-gate-order");
        let Some((target, release)) = auto_update_fixture(&dir) else {
            return;
        };
        let log = std::cell::RefCell::new(Vec::<String>::new());
        let applied = ready_now(apply_release_if_newer(
            release,
            target,
            PostInstallAction::ExitAfterInstall,
            "0.1.0",
            None,
            async |version| {
                log.borrow_mut().push(format!("gate {version}"));
                Ok(())
            },
            async |_, _, _, _| {
                log.borrow_mut().push("install".to_string());
                Ok(InstallOutcome::ExitNow)
            },
        ))
        .unwrap();
        assert!(applied);
        assert_eq!(*log.borrow(), ["gate 99.0.0", "install"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    #[serial]
    fn auto_update_keeps_the_running_host_when_the_plugin_gate_refuses() {
        let dir = temp_dir("auto-update-gate-refuses");
        let Some((target, release)) = auto_update_fixture(&dir) else {
            return;
        };
        let installed = std::cell::Cell::new(false);
        let applied = ready_now(apply_release_if_newer(
            release,
            target,
            PostInstallAction::ExitAfterInstall,
            "0.1.0",
            None,
            async |_| bail!("plugin lexe is incompatible"),
            async |_, _, _, _| {
                installed.set(true);
                Ok(InstallOutcome::ExitNow)
            },
        ))
        .unwrap();
        assert!(applied, "a refused update is not an error");
        assert!(!installed.get(), "host was replaced despite a refused gate");
        let _ = std::fs::remove_dir_all(dir);
    }
}
