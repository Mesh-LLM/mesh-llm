#[cfg(test)]
use std::fs;
use std::{io::Write, path::PathBuf};

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use reqwest::Client;
use sha2::Digest;

mod package;
mod replacement;

#[cfg(test)]
use package::build_installed_metadata;
use package::{compatibility_from_package, retained_surfaces, stage_for_install};
use replacement::install_resolved_plugin;
pub(crate) use replacement::{
    PlacementWithMetadata, PreparedPluginReplacement, prepare_catalog_repair,
};

use crate::{
    catalog::{CatalogEntry, PluginCatalog},
    compatibility::{self as compat, HostCompatibility},
    github::GitHubReleaseAsset,
    source_ref::{
        GitHubPluginSource, PluginInstallRef, PluginVersion, is_valid_name, parse_install_ref,
    },
    store::{InstalledPluginMetadata, PluginStore, default_store_root},
    target::{ArchiveExt, PluginTarget},
};

pub const DEFAULT_CATALOG_URL: &str =
    "https://huggingface.co/datasets/meshllm/plugin-catalog/resolve/main/plugins.jsonl";

/// The HTTP client every catalog read uses. A request timeout so a stalled
/// catalog server can never hang an install, update, or host upgrade.
fn catalog_client() -> Result<Client> {
    Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .context("build plugin catalog client")
}

pub trait PluginProgressReporter {
    fn report(&mut self, event: PluginProgressEvent);
}

impl<F> PluginProgressReporter for F
where
    F: FnMut(PluginProgressEvent),
{
    fn report(&mut self, event: PluginProgressEvent) {
        self(event);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum PluginProgressEvent {
    ResolvingCatalog {
        name: String,
    },
    ResolvingGitHub {
        repo: String,
    },
    SelectingAsset {
        target: String,
    },
    DownloadStarted {
        asset: String,
        total_bytes: Option<u64>,
    },
    DownloadProgress {
        downloaded_bytes: u64,
        total_bytes: Option<u64>,
    },
    DownloadFinished {
        asset: String,
    },
    Extracting {
        asset: String,
    },
    /// A package landed: it is in place and recorded. Emitted before anything
    /// else is attempted, so what `installed` was granted (its manifest's
    /// access requests) can be disclosed even when a later step fails.
    Installed {
        installed: Box<InstalledPluginMetadata>,
    },
    /// Like `Installed`, replacing version `from`.
    Updated {
        installed: Box<InstalledPluginMetadata>,
        from: String,
        /// The metadata the replaced version was installed with, so the
        /// access the operator accepted then can be compared with now.
        previous: Box<InstalledPluginMetadata>,
    },
    AlreadyCurrent {
        name: String,
        version: String,
    },
    /// A condition worth telling the operator about that does not stop the
    /// operation, such as falling back from an unavailable catalog to a
    /// plugin's GitHub releases.
    Warning {
        message: String,
    },
}

#[derive(Debug, Clone)]
pub struct PluginInstallOptions {
    pub store_root: PathBuf,
    pub install_root: PathBuf,
    pub catalog_url: String,
    pub target: PluginTarget,
    /// The MeshLLM host version compatibility is judged against: the plain
    /// release version of the running host, without a build suffix.
    pub host_version: String,
}

impl PluginInstallOptions {
    pub fn from_env() -> Result<Self> {
        let store_root = default_store_root()?;
        let catalog_url = std::env::var("MESH_LLM_PLUGIN_CATALOG_URL")
            .unwrap_or_else(|_| DEFAULT_CATALOG_URL.to_string());
        Ok(Self {
            install_root: store_root.join("installed"),
            store_root,
            catalog_url,
            target: PluginTarget::current()?,
            host_version: mesh_llm_build_info::RELEASE_VERSION.to_string(),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct InstallOutcome {
    pub metadata: InstalledPluginMetadata,
    pub changed: bool,
}

pub async fn install_plugin(
    reference: &str,
    options: &PluginInstallOptions,
    progress: &mut impl PluginProgressReporter,
) -> Result<InstallOutcome> {
    let parsed = parse_install_ref(reference)?;
    let resolved = resolve_install_source(parsed, options, progress).await?;
    install_resolved_plugin(resolved, &options.host_version, options, progress, None).await
}

pub fn install_plugin_archive(
    name: &str,
    version: &str,
    archive_path: &std::path::Path,
    options: &PluginInstallOptions,
    progress: &mut impl PluginProgressReporter,
) -> Result<InstallOutcome> {
    if !is_valid_name(name) {
        bail!(
            "local plugin name must use lowercase ASCII letters, numbers, and single '-' separators"
        );
    }
    if version.trim().is_empty() {
        bail!("local plugin version cannot be empty");
    }
    let archive_path = archive_path
        .canonicalize()
        .with_context(|| format!("open local plugin archive {}", archive_path.display()))?;
    let archive_ext = local_archive_ext(&archive_path)?;
    let asset_name = archive_path
        .file_name()
        .and_then(|value| value.to_str())
        .context("local plugin archive filename must be valid UTF-8")?
        .to_string();

    progress.report(PluginProgressEvent::Extracting {
        asset: asset_name.clone(),
    });
    let store = PluginStore::new(&options.store_root);
    let staged = stage_for_install(
        &archive_path,
        archive_ext,
        name,
        options,
        None,
        &options.host_version,
    )?;
    let lock = store.lock_mutations()?;
    let current = store.load_optional(name)?;
    let (extracted, placement) = staged.place()?;
    let metadata = InstalledPluginMetadata {
        name: name.to_string(),
        source_repository: format!("local:{}", archive_path.display()),
        installed_version: version.to_string(),
        target_triple: options.target.triple().to_string(),
        downloaded_asset_name: asset_name,
        install_path: extracted.install_path,
        enabled: current.as_ref().map(|item| item.enabled).unwrap_or(true),
        default_managed: false,
        host_compatibility: compatibility_from_package(&extracted.plugin_toml, None),
        allowed_surfaces: retained_surfaces(current.as_ref()),
        manifest: extracted.manifest,
        last_protocol_version: None,
        last_status: None,
        last_error: None,
        verified_sha256: None,
    };
    let placed = PlacementWithMetadata::save(&store, metadata.clone(), current, placement)?;
    drop(lock);
    placed.finish_archive();
    progress.report(PluginProgressEvent::Installed {
        installed: Box::new(metadata.clone()),
    });
    Ok(InstallOutcome {
        metadata,
        changed: true,
    })
}

fn local_archive_ext(path: &std::path::Path) -> Result<ArchiveExt> {
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .context("local plugin archive filename must be valid UTF-8")?;
    if name.ends_with(".tar.gz") {
        return Ok(ArchiveExt::TarGz);
    }
    if name.ends_with(".zip") {
        return Ok(ArchiveExt::Zip);
    }
    bail!("local plugin archive must end in .tar.gz or .zip")
}

pub async fn update_plugin(
    name: &str,
    options: &PluginInstallOptions,
    progress: &mut impl PluginProgressReporter,
) -> Result<InstallOutcome> {
    let store = PluginStore::new(&options.store_root);
    let current = store.load(name)?;
    // A catalog entry names the package this install came from, the host
    // versions it works with, and the release and archive it pins, so an
    // explicit update takes exactly that release when it supports this host.
    // A plugin outside the catalog updates from its own repository as before.
    match catalog_update_entry(&current, options).await {
        Ok(Some(entry)) => {
            return update_from_catalog_entry(
                &current,
                &entry,
                &options.host_version,
                options,
                progress,
            )
            .await;
        }
        Ok(None) => {}
        Err(catalog_error) => {
            progress.report(PluginProgressEvent::Warning {
                message: format!(
                    "Catalog unavailable ({catalog_error:#}); updating {name} from its GitHub \
                     repository without a catalog entry"
                ),
            });
        }
    }
    let source = GitHubPluginSource::from_url(&current.source_repository)?;
    let resolved = ResolvedInstallSource {
        plugin_name: current.name.clone(),
        source,
        version: None,
        compatibility: None,
        sha256: None,
        from_catalog: false,
    };
    install_resolved_plugin(
        resolved,
        &options.host_version,
        options,
        progress,
        Some(current),
    )
    .await
}

/// A verified update source for this installed package, not just its name.
/// A missing or different-source entry leaves explicit updates on their own
/// repository; an unavailable catalog is reported separately.
async fn catalog_update_entry(
    current: &InstalledPluginMetadata,
    options: &PluginInstallOptions,
) -> Result<Option<CatalogEntry>> {
    let client = catalog_client()?;
    let catalog = PluginCatalog::fetch(&client, &options.catalog_url).await?;
    Ok(catalog
        .find_exact(&current.name)
        .filter(|entry| source_matches(entry, current))
        .cloned())
}

/// Whether the package `entry` names is the package `installed` came from.
/// A name alone is not identity: a fork or a locally installed archive can
/// carry a catalog plugin's name, and updating it from the catalog would
/// silently replace the operator's package. Only a matching GitHub
/// repository establishes identity; a legacy bundled install of a reviewed
/// legacy default is the one exception, because the retired bundled system
/// associated that name with its release repository itself.
pub(crate) fn source_matches(entry: &CatalogEntry, installed: &InstalledPluginMetadata) -> bool {
    if installed.source_repository.starts_with("bundled:") {
        return crate::legacy_defaults::is_known_legacy_default(&installed.name);
    }
    if installed.source_repository.starts_with("local:") {
        // A locally installed archive has no verifiable update source; it
        // must not be replaced from the catalog by name alone.
        return false;
    }
    let (Ok(installed_source), Ok(entry_source)) = (
        GitHubPluginSource::from_url(&installed.source_repository),
        GitHubPluginSource::from_url(&entry.github_url),
    ) else {
        return false;
    };
    installed_source.is_same_repository(&entry_source)
}

/// Update `current` from `entry`'s repository, refusing when the entry names
/// another package, claims no build for this platform, or does not support
/// `host_version`.
pub(crate) async fn update_from_catalog_entry(
    current: &InstalledPluginMetadata,
    entry: &CatalogEntry,
    host_version: &str,
    options: &PluginInstallOptions,
    progress: &mut impl PluginProgressReporter,
) -> Result<InstallOutcome> {
    if !source_matches(entry, current) {
        bail!(
            "'{}' is installed from {}, which is not the catalog entry's repository {}; \
             refusing to replace a different package by name",
            current.name,
            current.source_repository,
            entry.github_url
        );
    }
    let resolved = catalog_entry_source(entry, host_version, options)?;
    install_resolved_plugin(
        resolved,
        host_version,
        options,
        progress,
        Some(current.clone()),
    )
    .await
}

/// Install a plugin not yet installed from its catalog entry's newest stable
/// release, under the same compatibility checks as an update.
pub async fn install_catalog_entry(
    entry: &CatalogEntry,
    host_version: &str,
    options: &PluginInstallOptions,
    progress: &mut impl PluginProgressReporter,
) -> Result<InstallOutcome> {
    let resolved = catalog_entry_source(entry, host_version, options)?;
    install_resolved_plugin(resolved, host_version, options, progress, None).await
}

/// The resolved catalog source for `entry`: the release and archive the entry
/// pins, refusing a plugin the catalog pins no archive for on this platform and
/// one that does not support `host_version`.
fn catalog_entry_source(
    entry: &CatalogEntry,
    host_version: &str,
    options: &PluginInstallOptions,
) -> Result<ResolvedInstallSource> {
    ensure_compatible_for_host(entry, host_version)?;
    let sha256 = pinned_sha256(entry, options.target.triple())?;
    let version = pinned_version(entry)?;
    let source = GitHubPluginSource::from_url(&entry.github_url)?;
    Ok(ResolvedInstallSource {
        plugin_name: entry.name.clone(),
        source,
        version: Some(version),
        compatibility: entry.compatibility.clone(),
        sha256: Some(sha256),
        from_catalog: true,
    })
}

/// The release tag the entry pins, parsed so a malformed tag is refused with
/// the entry's name rather than failing later in the release lookup.
fn pinned_version(entry: &CatalogEntry) -> Result<PluginVersion> {
    PluginVersion::new(entry.version.clone())
        .with_context(|| format!("catalog entry '{}' pins an invalid version", entry.name))
}

/// Refuse an `@version` that is not the release the entry pins, so a name
/// cannot be talked off its pin. The `v`-prefixed and bare spellings of the
/// same version are both accepted.
fn ensure_requested_version_matches(
    entry: &CatalogEntry,
    requested: Option<&PluginVersion>,
) -> Result<()> {
    let Some(requested) = requested else {
        return Ok(());
    };
    let pinned = pinned_version(entry)?;
    if pinned
        .matching_segments()
        .iter()
        .any(|segment| segment == requested.as_str())
    {
        return Ok(());
    }
    bail!(
        "catalog entry '{}' pins {}, not {requested}; refusing a release the catalog does not pin",
        entry.name,
        entry.version
    )
}

/// Refuse a plugin whose declared compatibility excludes `host_version`.
/// Unknown compatibility is allowed through: the runtime's own checks still
/// guard it, and legacy metadata must not make an install impossible.
pub(crate) fn ensure_compatible_for_host(entry: &CatalogEntry, host_version: &str) -> Result<()> {
    if let Some(compat::Verdict::Incompatible(reason)) = entry
        .compatibility
        .as_ref()
        .map(|declared| compat::evaluate(Some(declared), host_version))
    {
        bail!(
            "catalog entry '{}' does not support MeshLLM {host_version}: {reason}",
            entry.name
        );
    }
    Ok(())
}

/// The archive digest the catalog pins for `target`. The catalog is the
/// authority for an install's bytes: whoever controls the plugin's repository
/// can replace a release and the digest GitHub reports for it, so an install
/// is bound to this digest. An entry that pins nothing for this platform
/// publishes no build for it, and the install is refused before any release
/// lookup.
pub(crate) fn pinned_sha256(entry: &CatalogEntry, target: &str) -> Result<String> {
    entry
        .archive_sha256(target)
        .map(str::to_string)
        .with_context(|| {
            format!(
                "catalog entry '{}' pins no archive for {target}, so the catalog publishes no \
                 build for this platform",
                entry.name
            )
        })
}

struct ResolvedInstallSource {
    plugin_name: String,
    source: GitHubPluginSource,
    /// The release to resolve: the tag the catalog pins, or the `@version` the
    /// operator named, or `None` for that repository's newest stable release
    /// (a reference that names no catalog entry).
    version: Option<PluginVersion>,
    /// The catalog entry's declared host compatibility, retained with the
    /// installed record so upgrades can judge it without re-deriving it from
    /// the catalog. A GitHub reference names no catalog entry, so there is
    /// none.
    compatibility: Option<HostCompatibility>,
    /// The archive digest the catalog pins for this platform. A catalog
    /// install verifies the download against it and refuses any other bytes;
    /// a GitHub reference names no catalog entry, so there is none and GitHub's
    /// reported digest is the only check.
    sha256: Option<String>,
    /// Whether this install came from a catalog entry, which already knows
    /// the plugin name, so its release assets never supply it.
    from_catalog: bool,
}

async fn resolve_install_source(
    parsed: PluginInstallRef,
    options: &PluginInstallOptions,
    progress: &mut impl PluginProgressReporter,
) -> Result<ResolvedInstallSource> {
    match parsed {
        PluginInstallRef::Catalog { name, version } => {
            progress.report(PluginProgressEvent::ResolvingCatalog { name: name.clone() });
            let client = catalog_client()?;
            let catalog = PluginCatalog::fetch(&client, &options.catalog_url).await?;
            let entry = catalog
                .find_exact(&name)
                .with_context(|| format!("plugin '{name}' was not found in the catalog"))?;
            ensure_compatible_for_host(entry, &options.host_version)?;
            ensure_requested_version_matches(entry, version.as_ref())?;
            let sha256 = pinned_sha256(entry, options.target.triple())?;
            let version = pinned_version(entry)?;
            let source = GitHubPluginSource::from_url(&entry.github_url)?;
            Ok(ResolvedInstallSource {
                plugin_name: entry.name.clone(),
                source,
                version: Some(version),
                compatibility: entry.compatibility.clone(),
                sha256: Some(sha256),
                from_catalog: true,
            })
        }
        PluginInstallRef::GitHub { source, version } => Ok(ResolvedInstallSource {
            plugin_name: source.plugin_name().to_string(),
            source,
            version,
            compatibility: None,
            sha256: None,
            from_catalog: false,
        }),
    }
}

/// Download the asset and verify it against `expected_sha256`: the digest the
/// catalog pins for this platform, or, for a reference that names no catalog
/// entry, the digest GitHub reports for the asset. Returns the archive path and
/// the digest the bytes were verified against.
async fn download_asset(
    client: &Client,
    asset: &GitHubReleaseAsset,
    expected_sha256: &str,
    progress: &mut impl PluginProgressReporter,
) -> Result<(PathBuf, String)> {
    progress.report(PluginProgressEvent::DownloadStarted {
        asset: asset.name.clone(),
        total_bytes: asset.size,
    });
    let response = client
        .get(&asset.browser_download_url)
        .header(reqwest::header::USER_AGENT, crate::github::USER_AGENT)
        .send()
        .await
        .with_context(|| format!("download plugin asset {}", asset.name))?;
    let status = response.status();
    if !status.is_success() {
        bail!("plugin asset download failed: {status} {}", asset.name);
    }

    let mut temp = tempfile::Builder::new()
        .prefix("mesh-plugin-asset-")
        .suffix(&format!("-{}", asset.name))
        .tempfile()
        .context("create plugin asset temp file")?;

    let mut downloaded = 0u64;
    let mut hasher = sha2::Sha256::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.with_context(|| format!("read plugin asset {}", asset.name))?;
        downloaded += chunk.len() as u64;
        temp.write_all(&chunk)
            .with_context(|| format!("write plugin asset temp file {}", temp.path().display()))?;
        hasher.update(&chunk);
        progress.report(PluginProgressEvent::DownloadProgress {
            downloaded_bytes: downloaded,
            total_bytes: asset.size,
        });
    }
    temp.flush()
        .with_context(|| format!("flush plugin asset temp file {}", temp.path().display()))?;
    verify_asset_sha256(&asset.name, expected_sha256, hasher)?;
    let (_file, path) = temp.keep().context("persist plugin asset temp path")?;
    progress.report(PluginProgressEvent::DownloadFinished {
        asset: asset.name.clone(),
    });
    Ok((path, expected_sha256.to_string()))
}

/// The digest GitHub reports for an asset, normalized to lowercase hex.
/// GitHub reports it on the same release object as the asset itself, so it
/// catches a corrupted or truncated transfer, and the release owner can
/// change what it describes.
fn reported_asset_sha256(asset: &GitHubReleaseAsset) -> Result<Option<String>> {
    let Some(digest) = asset.digest.as_deref() else {
        return Ok(None);
    };
    let Some(sha256) = digest.trim().strip_prefix("sha256:") else {
        bail!("plugin asset {} digest must use sha256", asset.name);
    };
    let sha256 = sha256.to_ascii_lowercase();
    if sha256.len() != 64 || !sha256.chars().all(|ch| ch.is_ascii_hexdigit()) {
        bail!("plugin asset {} has an invalid sha256 digest", asset.name);
    }
    Ok(Some(sha256))
}

/// Refuse an asset whose GitHub-reported digest is not the catalog-pinned one,
/// before downloading it. The release object that reports the digest is as
/// mutable as the assets beside it, so agreement is a cross-check and the
/// catalog digest stays the authority: an asset that reports nothing is still
/// downloaded and verified against the pinned digest alone.
pub(crate) fn ensure_asset_matches_catalog_sha256(
    asset: &GitHubReleaseAsset,
    pinned: &str,
) -> Result<()> {
    let Some(reported) = reported_asset_sha256(asset)? else {
        return Ok(());
    };
    if reported == pinned {
        return Ok(());
    }
    bail!(
        "plugin asset {} reports sha256 {reported}, not the catalog-pinned {pinned}; refusing \
         bytes the catalog does not pin",
        asset.name
    )
}

fn required_plugin_asset_sha256(asset: &GitHubReleaseAsset) -> Result<String> {
    reported_asset_sha256(asset)?
        .with_context(|| format!("plugin asset {} is missing a GitHub digest", asset.name))
}

fn verify_asset_sha256(asset_name: &str, expected: &str, hasher: sha2::Sha256) -> Result<()> {
    let actual = hex::encode(hasher.finalize());
    if actual != expected {
        bail!("plugin asset checksum mismatch for {asset_name}: expected {expected}, got {actual}");
    }
    Ok(())
}

#[cfg(test)]
mod source_matches_tests {
    use super::*;
    use crate::catalog::PluginCatalog;
    use crate::store::InstalledPluginMetadata;

    fn entry() -> crate::catalog::CatalogEntry {
        PluginCatalog::parse_jsonl(
            r#"{"name":"capsules","description":"Audit","github_url":"https://github.com/Mesh-LLM/capsules","author_email":"m@meshllm.cloud","author_name":"Mesh LLM","version":"v0.1.0","sha256":{"x86_64-unknown-linux-gnu":"abababababababababababababababababababababababababababababababab"}}"#,
        )
        .unwrap()
        .find_exact("capsules")
        .unwrap()
        .clone()
    }

    pub(super) fn installed_from(source: &str) -> InstalledPluginMetadata {
        let store = PluginStore::new(std::env::temp_dir().join("source-matches-test"));
        InstalledPluginMetadata {
            name: "capsules".into(),
            source_repository: source.into(),
            installed_version: "v0.1.0".into(),
            target_triple: "x86_64-unknown-linux-gnu".into(),
            downloaded_asset_name: "capsules.tar.gz".into(),
            install_path: store.root().join("capsules"),
            enabled: true,
            default_managed: false,
            host_compatibility: None,
            allowed_surfaces: None,
            manifest: None,
            last_protocol_version: None,
            last_status: None,
            last_error: None,
            verified_sha256: None,
        }
    }

    #[test]
    fn repository_identity_is_case_insensitive_and_name_alone_is_not_enough() {
        assert!(source_matches(
            &entry(),
            &installed_from("https://github.com/Mesh-LLM/Capsules")
        ));
        assert!(!source_matches(
            &entry(),
            &installed_from("https://github.com/acme/capsules")
        ));
        assert!(!source_matches(
            &entry(),
            &installed_from("local:/tmp/capsules.tar.gz")
        ));
    }

    #[test]
    fn a_renamed_mesh_llm_repository_is_the_same_source_and_a_lookalike_is_not() {
        for (installed, catalog, same) in [
            ("Mesh-LLM/capsules", "mesh-llm/Capsules-Plugin", true),
            ("Mesh-LLM/capsules-plugin", "Mesh-LLM/capsules", true),
            (
                "Mesh-LLM/capsule-emit-mesh-plugin",
                "Mesh-LLM/capsules",
                true,
            ),
            // Another owner's repository, whatever it is called.
            ("acme/capsules", "Mesh-LLM/capsules-plugin", false),
            ("acme/capsules-plugin", "Mesh-LLM/capsules-plugin", false),
            ("acme/capsules", "acme/capsules-plugin", false),
            // The suffix alone is no rename, and neither is a known repository.
            ("Mesh-LLM/moa", "Mesh-LLM/moa-plugin", false),
            ("Mesh-LLM/metrics", "Mesh-LLM/capsules-plugin", false),
        ] {
            let mut entry = entry();
            entry.github_url = format!("https://github.com/{catalog}");
            let installed = installed_from(&format!("https://github.com/{installed}"));
            assert_eq!(
                source_matches(&entry, &installed),
                same,
                "{} and {catalog}",
                installed.source_repository
            );
        }
    }

    #[test]
    fn a_reviewed_legacy_bundled_install_matches_its_associated_entry() {
        let mut legacy = installed_from("bundled:/opt/plugins/capsules-0.1.4.tar.gz");
        legacy.name = "capsules".into();
        assert!(source_matches(&entry(), &legacy));
        let mut other = installed_from("bundled:/opt/plugins/other-1.0.0.tar.gz");
        other.name = "other".into();
        assert!(
            !source_matches(&entry(), &other),
            "a bundled install of an unreviewed name has no catalog association"
        );
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use flate2::{Compression, write::GzEncoder};
    use tempfile::TempDir;

    use super::*;
    use crate::ArchiveExt;
    use crate::archive::extract_plugin_archive;
    use crate::store::{
        InstalledPluginApplyMode, InstalledPluginConditionOperator, InstalledPluginConditionValue,
        InstalledPluginConditionalDisable, InstalledPluginConfigSchema,
        InstalledPluginConflictRule, InstalledPluginConstraint, InstalledPluginControlAvailability,
        InstalledPluginControlAvailabilitySource, InstalledPluginControlBehavior,
        InstalledPluginControlCondition, InstalledPluginDisabledWritePolicy,
        InstalledPluginManifestMetadata, InstalledPluginNumericControl,
        InstalledPluginOptionsSource, InstalledPluginRestartScope, InstalledPluginSettingSchema,
        InstalledPluginTextFormat, InstalledPluginValueKind, InstalledPluginValueSchema,
        InstalledPluginVisibility, InstalledPluginWebUiBundleMetadata,
        InstalledPluginWebUiConfigSectionMetadata, InstalledPluginWebUiMetadata,
        InstalledPluginWebUiPageMetadata, InstalledPluginWebUiPagePlacement,
        InstalledPluginWebUiValidation, InstalledPluginWebUiValidationStatus,
        SUPPORTED_PLUGIN_SCHEMA_VERSION,
    };

    fn write_tar_gz(archive_path: &Path, plugin_name: &str, files: &[(&str, &[u8])]) -> Result<()> {
        let archive_file = fs::File::create(archive_path)?;
        let encoder = GzEncoder::new(archive_file, Compression::default());
        let mut archive = tar::Builder::new(encoder);
        for (relative_path, contents) in files {
            let path = format!("{plugin_name}/{relative_path}");
            let mut header = tar::Header::new_gnu();
            header.set_size(contents.len() as u64);
            header.set_mode(0o755);
            header.set_cksum();
            archive.append_data(&mut header, path, *contents)?;
        }
        archive.finish()?;
        archive.into_inner()?.finish()?;
        Ok(())
    }

    fn packaged_manifest_fixture() -> Vec<u8> {
        serde_json::to_vec_pretty(&InstalledPluginManifestMetadata {
            openai_exchange_hook: None,
            operation_bindings: Vec::new(),
            peer_blocks: false,
            config_schema: Some(InstalledPluginConfigSchema {
                plugin_name: "demo".to_string(),
                schema_version: SUPPORTED_PLUGIN_SCHEMA_VERSION,
                allow_unvalidated_config: false,
                settings: vec![
                    InstalledPluginSettingSchema {
                        key: "retention_days".to_string(),
                        value_schema: InstalledPluginValueSchema {
                            kind: InstalledPluginValueKind::Integer,
                            enum_values: Vec::new(),
                            items: None,
                            object_properties: Vec::new(),
                            allow_additional_properties: false,
                        },
                        required: true,
                        default_json: Some("14".to_string()),
                        constraints: vec![InstalledPluginConstraint::Range {
                            min: Some("1".to_string()),
                            max: Some("365".to_string()),
                        }],
                        apply_mode: InstalledPluginApplyMode::DynamicValidationOnly,
                        restart_scope: InstalledPluginRestartScope::PluginProcess,
                        visibility: InstalledPluginVisibility::User,
                        description: Some("How long to retain entries.".to_string()),
                        presentation: Some(crate::store::InstalledPluginPresentationMetadata {
                            label: Some("Retention days".to_string()),
                            help: Some("How long to retain entries.".to_string()),
                            category_id: Some("retention".to_string()),
                            category_label: Some("Retention".to_string()),
                            category_summary: Some("Retention settings".to_string()),
                            category_order: Some(10),
                            setting_order: Some(20),
                            unit: Some("days".to_string()),
                            placeholder: None,
                            control_hint: Some("number".to_string()),
                            renderer_id: None,
                        }),
                        control_behavior: Some(InstalledPluginControlBehavior {
                            numeric: Some(InstalledPluginNumericControl {
                                min: Some(1.0),
                                max: Some(365.0),
                                step: Some(1.0),
                                soft_min: None,
                                soft_max: None,
                                unit: Some("days".to_string()),
                            }),
                            text_format: Some(InstalledPluginTextFormat::Path),
                            options_source: Some(
                                InstalledPluginOptionsSource::RuntimeInstalledPlugins,
                            ),
                            availability: Some(InstalledPluginControlAvailability {
                                enabled: false,
                                reason: Some("Waiting for runtime discovery".to_string()),
                                note: Some("The current value will be preserved.".to_string()),
                                source: InstalledPluginControlAvailabilitySource::Runtime,
                            }),
                            enable_when: vec![InstalledPluginControlCondition {
                                key: "peer_name".to_string(),
                                operator: InstalledPluginConditionOperator::Present,
                                values: Vec::new(),
                            }],
                            disable_when: vec![InstalledPluginConditionalDisable {
                                condition: InstalledPluginControlCondition {
                                    key: "mode".to_string(),
                                    operator: InstalledPluginConditionOperator::Equals,
                                    values: vec![InstalledPluginConditionValue::String(
                                        "strict".to_string(),
                                    )],
                                },
                                reason: "Strict mode disables retention edits".to_string(),
                                note: None,
                                write_policy: InstalledPluginDisabledWritePolicy::PreserveExisting,
                            }],
                            conflicts: vec![InstalledPluginConflictRule {
                                group: "retention-policy".to_string(),
                                condition: InstalledPluginControlCondition {
                                    key: "legacy_mode".to_string(),
                                    operator: InstalledPluginConditionOperator::Truthy,
                                    values: Vec::new(),
                                },
                                reason: "Legacy mode conflicts with retention controls".to_string(),
                                preferred_key: Some("retention_days".to_string()),
                            }],
                            write_policy: Some(
                                InstalledPluginDisabledWritePolicy::PreserveExisting,
                            ),
                        }),
                    },
                    InstalledPluginSettingSchema {
                        key: "endpoint_url".to_string(),
                        value_schema: InstalledPluginValueSchema {
                            kind: InstalledPluginValueKind::Url,
                            enum_values: Vec::new(),
                            items: None,
                            object_properties: Vec::new(),
                            allow_additional_properties: false,
                        },
                        required: false,
                        default_json: Some("\"https://example.invalid\"".to_string()),
                        constraints: vec![InstalledPluginConstraint::NonEmpty],
                        apply_mode: InstalledPluginApplyMode::DynamicValidationOnly,
                        restart_scope: InstalledPluginRestartScope::PluginProcess,
                        visibility: InstalledPluginVisibility::User,
                        description: Some("Plugin endpoint URL.".to_string()),
                        presentation: None,
                        control_behavior: Some(InstalledPluginControlBehavior {
                            text_format: Some(InstalledPluginTextFormat::Url),
                            ..InstalledPluginControlBehavior::default()
                        }),
                    },
                ],
            }),
            web_ui: Some(InstalledPluginWebUiMetadata {
                pages: vec![InstalledPluginWebUiPageMetadata {
                    id: "dashboard".to_string(),
                    label: "Dashboard".to_string(),
                    icon: None,
                    route: "dashboard".to_string(),
                    bundle_id: "main".to_string(),
                    entry_script: "assets/main.js".to_string(),
                    placement: InstalledPluginWebUiPagePlacement::Auxiliary,
                    host_header: None,
                }],
                config_sections: vec![InstalledPluginWebUiConfigSectionMetadata {
                    id: "settings".to_string(),
                    title: "Settings".to_string(),
                    entry_script: "assets/settings.js".to_string(),
                    parent_tab: Some("integrations".to_string()),
                    bundle_id: "main".to_string(),
                }],
                contributions: Vec::new(),
                bundles: vec![InstalledPluginWebUiBundleMetadata {
                    id: "main".to_string(),
                    root_path: "web-ui".to_string(),
                }],
                asset_root: None,
                validation: InstalledPluginWebUiValidation {
                    status: InstalledPluginWebUiValidationStatus::Invalid,
                    reason: None,
                },
            }),
        })
        .unwrap()
    }

    fn assert_installed_web_ui(store: &PluginStore) {
        let loaded = store.load("demo").unwrap();
        let web_ui = loaded
            .manifest
            .as_ref()
            .and_then(|manifest| manifest.web_ui.as_ref())
            .expect("stored web UI metadata");
        assert_eq!(web_ui.asset_root.as_deref(), Some(Path::new("web-ui")));
        assert_eq!(
            web_ui.validation.status,
            InstalledPluginWebUiValidationStatus::Valid
        );
        assert_eq!(
            loaded.web_ui_asset_root_path(),
            Some(loaded.install_path.join("web-ui"))
        );
    }

    #[test]
    fn install_plugin_schema_roundtrip() {
        let temp = TempDir::new().unwrap();
        let install_root = temp.path().join("installed");
        let store_root = temp.path().join("store");
        let archive_path = temp.path().join("demo.tar.gz");
        let executable_name = format!("demo{}", std::env::consts::EXE_SUFFIX);
        let packaged_manifest = packaged_manifest_fixture();
        write_tar_gz(
            &archive_path,
            "demo",
            &[
                ("plugin.toml", b"name = \"demo\""),
                (executable_name.as_str(), b""),
                ("plugin-manifest.json", packaged_manifest.as_slice()),
                ("web-ui/assets/main.js", b"console.log('main')"),
                ("web-ui/assets/settings.js", b"console.log('settings')"),
            ],
        )
        .unwrap();

        let extracted = extract_plugin_archive(
            &archive_path,
            ArchiveExt::TarGz,
            std::env::consts::EXE_SUFFIX,
            "demo",
            &install_root,
        )
        .expect("archive should extract");
        let resolved = ResolvedInstallSource {
            plugin_name: "demo".to_string(),
            source: GitHubPluginSource::from_url("https://github.com/mesh-llm/demo").unwrap(),
            version: None,
            from_catalog: false,
            compatibility: None,
            sha256: None,
        };
        let asset = GitHubReleaseAsset {
            name: "demo-v1.0.0-aarch64-apple-darwin.tar.gz".to_string(),
            browser_download_url: "https://example.invalid/demo.tar.gz".to_string(),
            size: Some(123),
            digest: None,
        };

        let metadata = build_installed_metadata(
            &resolved,
            "v1.0.0",
            &asset,
            &PluginTarget::from_os_arch("macos", "aarch64").unwrap(),
            extracted,
            None,
            None,
        );
        let store = PluginStore::new(&store_root);
        store.save(&metadata).unwrap();
        let loaded = store.load("demo").unwrap();

        let schema = loaded
            .manifest
            .and_then(|manifest| manifest.config_schema)
            .expect("stored schema");
        assert_eq!(schema.schema_version, SUPPORTED_PLUGIN_SCHEMA_VERSION);
        assert_eq!(schema.settings[0].key, "retention_days");
        assert_eq!(schema.settings[0].default_json.as_deref(), Some("14"));
        assert_eq!(
            schema.settings[0].value_schema.kind,
            InstalledPluginValueKind::Integer
        );
        assert_eq!(
            schema.settings[1].value_schema.kind,
            InstalledPluginValueKind::Url
        );
        assert_eq!(
            schema.settings[0]
                .presentation
                .as_ref()
                .and_then(|presentation| presentation.label.as_deref()),
            Some("Retention days")
        );
        let control_behavior = schema.settings[0]
            .control_behavior
            .as_ref()
            .expect("control behavior should survive install/load");
        assert_eq!(
            control_behavior.text_format,
            Some(InstalledPluginTextFormat::Path)
        );
        assert_eq!(
            control_behavior.options_source,
            Some(InstalledPluginOptionsSource::RuntimeInstalledPlugins)
        );
        assert_eq!(control_behavior.enable_when.len(), 1);
        assert_eq!(control_behavior.disable_when.len(), 1);
        assert_eq!(control_behavior.conflicts.len(), 1);
        assert_eq!(
            schema.settings[1]
                .control_behavior
                .as_ref()
                .and_then(|behavior| behavior.text_format),
            Some(InstalledPluginTextFormat::Url)
        );
        assert_installed_web_ui(&store);
    }

    #[test]
    fn installs_local_archive_through_package_validation_boundary() {
        let temp = TempDir::new().unwrap();
        let archive_path = temp.path().join("demo-local.tar.gz");
        let executable_name = format!("demo{}", std::env::consts::EXE_SUFFIX);
        let manifest = serde_json::json!({
            "web_ui": {
                "pages": [{
                    "id": "overview",
                    "label": "Overview",
                    "route": "overview",
                    "bundle_id": "main",
                    "entry_script": "app.js"
                }],
                "bundles": [{"id": "main", "root_path": "bundle"}]
            }
        })
        .to_string();
        write_tar_gz(
            &archive_path,
            "demo",
            &[
                ("plugin.toml", b"name = \"demo\""),
                (&executable_name, b"executable"),
                ("plugin-manifest.json", manifest.as_bytes()),
                (
                    "bundle/app.js",
                    b"export const registerMeshPluginUi = () => ({ pages: {} });",
                ),
            ],
        )
        .unwrap();
        let options = PluginInstallOptions {
            store_root: temp.path().join("store"),
            install_root: temp.path().join("installed"),
            catalog_url: "unused".to_string(),
            target: PluginTarget::current().unwrap(),
            host_version: "0.90.0".to_string(),
        };
        let mut events = Vec::new();

        let outcome =
            install_plugin_archive("demo", "0.1.0-dev", &archive_path, &options, &mut |event| {
                events.push(event)
            })
            .unwrap();

        assert!(outcome.changed);
        assert_eq!(outcome.metadata.installed_version, "0.1.0-dev");
        assert!(outcome.metadata.source_repository.starts_with("local:"));
        assert_eq!(
            outcome
                .metadata
                .manifest
                .as_ref()
                .and_then(|manifest| manifest.web_ui.as_ref())
                .map(|web_ui| web_ui.validation.status),
            Some(InstalledPluginWebUiValidationStatus::Valid)
        );
        assert!(PluginStore::new(&options.store_root).load("demo").is_ok());
        assert!(matches!(
            events.last(),
            Some(PluginProgressEvent::Installed { installed })
                if installed.name == "demo" && installed.installed_version == "0.1.0-dev"
        ));
    }

    #[test]
    fn modified_plugin_asset_is_rejected_before_extraction() {
        let expected = hex::encode(sha2::Sha256::digest(b"expected plugin archive"));
        let asset = GitHubReleaseAsset {
            name: "demo.tar.gz".to_string(),
            browser_download_url: "https://example.invalid/demo.tar.gz".to_string(),
            size: None,
            digest: Some(format!("sha256:{expected}")),
        };
        let mut hasher = sha2::Sha256::new();
        hasher.update(b"modified plugin archive");

        let error = verify_asset_sha256(&asset.name, &expected, hasher)
            .expect_err("modified plugin asset must fail verification");
        assert!(error.to_string().contains("checksum mismatch"), "{error:?}");
    }

    #[test]
    fn plugin_assets_without_valid_github_digests_are_rejected() {
        let mut asset = GitHubReleaseAsset {
            name: "demo.tar.gz".to_string(),
            browser_download_url: "https://example.invalid/demo.tar.gz".to_string(),
            size: None,
            digest: None,
        };
        let missing = required_plugin_asset_sha256(&asset).unwrap_err();
        assert!(missing.to_string().contains("missing a GitHub digest"));

        asset.digest = Some("sha512:abc".to_string());
        let wrong_algorithm = required_plugin_asset_sha256(&asset).unwrap_err();
        assert!(wrong_algorithm.to_string().contains("must use sha256"));

        asset.digest = Some("sha256:not-a-digest".to_string());
        let malformed = required_plugin_asset_sha256(&asset).unwrap_err();
        assert!(malformed.to_string().contains("invalid sha256"));
    }

    /// Options for installing for `os`/`arch`, which need not be the host.
    fn options_for(root: &Path, os: &str, arch: &str) -> PluginInstallOptions {
        PluginInstallOptions {
            store_root: root.join("store"),
            install_root: root.join("installed"),
            catalog_url: "unused".to_string(),
            target: PluginTarget::from_os_arch(os, arch).unwrap(),
            host_version: "0.90.0".to_string(),
        }
    }

    /// A plugin archive whose only executable is `executable`.
    fn write_archive_with(archive_path: &Path, executable: &str) {
        write_tar_gz(
            archive_path,
            "demo",
            &[("plugin.toml", b"name = \"demo\""), (executable, b"")],
        )
        .unwrap();
    }

    /// Each target with the executable name its build carries, whatever the host.
    const TARGETS: [(&str, &str, &str); 2] = [
        ("windows", "x86_64", "demo.exe"),
        ("linux", "x86_64", "demo"),
    ];

    #[test]
    fn a_local_archive_for_another_target_installs_and_its_executable_is_where_the_host_looks() {
        for (os, arch, executable) in TARGETS {
            let temp = TempDir::new().unwrap();
            let options = options_for(temp.path(), os, arch);
            let archive_path = temp.path().join("demo.tar.gz");
            write_archive_with(&archive_path, executable);

            let outcome =
                install_plugin_archive("demo", "0.1.0", &archive_path, &options, &mut |_| {})
                    .unwrap_or_else(|error| panic!("{os}/{arch}: {error:#}"));

            assert_eq!(
                outcome.metadata.executable_path(),
                outcome.metadata.install_path.join(executable),
                "{os}/{arch}"
            );
            assert!(outcome.metadata.executable_path().is_file(), "{os}/{arch}");
        }
    }

    #[test]
    fn a_plugin_toml_that_names_another_plugin_is_refused() {
        let temp = tempfile::tempdir().unwrap();
        let options = options_for(temp.path(), "linux", "x86_64");
        let archive_path = temp
            .path()
            .join("demo-0.1.0-x86_64-unknown-linux-gnu.tar.gz");
        write_tar_gz(
            &archive_path,
            "demo",
            &[("plugin.toml", b"name = \"other\""), ("demo", b"")],
        )
        .unwrap();
        let error = install_plugin_archive(
            "demo",
            "0.1.0",
            &archive_path,
            &options,
            &mut |_event: PluginProgressEvent| {},
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("names 'other'"), "{error:#}");
        assert!(
            PluginStore::new(&options.store_root)
                .load_optional("demo")
                .unwrap()
                .is_none()
        );
    }

    use std::{
        io::{BufRead, BufReader, Write},
        net::TcpListener,
        thread,
        time::Duration,
    };

    /// The archive digest the catalog pins for the demo plugin's macOS build.
    const PINNED_SHA256: &str = "abababababababababababababababababababababababababababababababab";

    /// A catalog entry that names a repository and pins one platform's archive.
    const CATALOG_LINE: &str = concat!(
        r#"{"name":"demo","description":"Demo","github_url":"https://github.com/mesh-llm/demo","#,
        r#""author_email":"dev@example.com","author_name":"Mesh LLM","version":"v0.1.0","sha256":{"#,
        r#""aarch64-apple-darwin":"abababababababababababababababababababababababababababababababab"}}"#
    );

    /// The same plugin, pinning a release but no archive digest.
    const UNPINNED_CATALOG_LINE: &str = r#"{"name":"demo","description":"Demo","github_url":"https://github.com/mesh-llm/demo","author_email":"dev@example.com","author_name":"Mesh LLM","version":"v0.1.0"}"#;

    /// Serve `body` as the plugin catalog from a one-shot local server, so a
    /// resolution test never reaches the live dataset.
    fn serve_catalog(body: &str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/plugins.jsonl", listener.local_addr().unwrap());
        let body = body.to_string();
        thread::spawn(move || {
            if let Ok((mut socket, _)) = listener.accept() {
                let mut request = BufReader::new(match socket.try_clone() {
                    Ok(clone) => clone,
                    Err(_) => return,
                });
                let mut line = String::new();
                let _ = request.read_line(&mut line);
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/x-ndjson\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(response.as_bytes());
                let _ = socket.flush();
            }
        });
        url
    }

    /// Resolve a bare catalog name against a catalog served from a local
    /// one-shot server, and report what the install would resolve: the plugin
    /// name, the release the operator asked for, and the digest the catalog
    /// pins for this platform. The catalog fetch is the only network call this
    /// makes.
    fn resolve_catalog_name(
        name: &str,
        catalog_body: &str,
        root: &std::path::Path,
    ) -> Result<(String, Option<String>, Option<String>), String> {
        let options = PluginInstallOptions {
            store_root: root.join("store"),
            install_root: root.join("installed"),
            catalog_url: serve_catalog(catalog_body),
            target: PluginTarget::from_os_arch("macos", "aarch64").unwrap(),
            host_version: "0.90.0".to_string(),
        };
        let parsed = parse_install_ref(name).unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let resolved = runtime.block_on(async move {
                resolve_install_source(parsed, &options, &mut |_event| {})
                    .await
                    .map(|resolved| {
                        (
                            resolved.plugin_name,
                            resolved.version.map(|version| version.as_str().to_string()),
                            resolved.sha256,
                        )
                    })
            });
            let _ = sender.send(resolved);
        });
        receiver
            .recv_timeout(Duration::from_secs(30))
            .expect("catalog resolution returned")
            .map_err(|error| format!("{error:#}"))
    }

    #[tokio::test]
    async fn explicit_updates_take_a_catalog_entry_only_for_the_installed_repository() {
        let root = TempDir::new().unwrap();
        for (source, catalog_selected) in [
            ("https://github.com/acme/demo", false),
            ("local:/tmp/demo.tar.gz", false),
            ("https://github.com/MESH-LLM/DEMO", true),
        ] {
            let mut current = super::source_matches_tests::installed_from(source);
            current.name = "demo".into();
            let mut options = options_for(root.path(), "macos", "aarch64");
            options.catalog_url = serve_catalog(CATALOG_LINE);
            let entry = catalog_update_entry(&current, &options).await.unwrap();
            assert_eq!(entry.is_some(), catalog_selected, "{source}");
            assert_eq!(
                current.source_repository, source,
                "the operator's source is retained"
            );
        }
    }

    #[test]
    fn a_named_install_takes_the_release_the_catalog_pins() {
        let temp = TempDir::new().unwrap();
        let (plugin_name, version, sha256) =
            resolve_catalog_name("demo", CATALOG_LINE, temp.path())
                .expect("a catalog entry resolves");

        assert_eq!(plugin_name, "demo");
        assert_eq!(
            version.as_deref(),
            Some("v0.1.0"),
            "the catalog names the release, so the install never resolves releases/latest"
        );
        assert_eq!(
            sha256.as_deref(),
            Some(PINNED_SHA256),
            "the install is bound to the archive the catalog pins"
        );
    }

    #[test]
    fn a_named_install_of_another_release_than_the_catalog_pins_is_refused() {
        let temp = TempDir::new().unwrap();
        let error = resolve_catalog_name("demo@v0.9.9", CATALOG_LINE, temp.path())
            .expect_err("a version the catalog does not pin must be refused");
        assert!(
            error.contains("refusing a release the catalog does not pin"),
            "{error}"
        );
    }

    #[test]
    fn a_named_install_keeps_the_version_the_operator_asked_for() {
        let temp = TempDir::new().unwrap();
        let (plugin_name, version, sha256) =
            resolve_catalog_name("demo@v0.1.0", CATALOG_LINE, temp.path())
                .expect("an explicit version resolves");

        assert_eq!(plugin_name, "demo");
        assert_eq!(version.as_deref(), Some("v0.1.0"));
        assert_eq!(
            sha256.as_deref(),
            Some(PINNED_SHA256),
            "an explicit version is still bound to the pinned archive"
        );
    }

    #[test]
    fn a_named_install_of_a_plugin_with_no_build_for_this_platform_is_refused() {
        // The catalog entry lists a Windows build; this install is for macOS.
        let temp = TempDir::new().unwrap();
        let windows_only = CATALOG_LINE.replace("aarch64-apple-darwin", "x86_64-pc-windows-msvc");
        let error = resolve_catalog_name("demo", &windows_only, temp.path())
            .expect_err("no build for this platform must be refused before any download");
        assert!(
            error.contains("pins no archive for aarch64-apple-darwin"),
            "{error}"
        );
    }

    #[test]
    fn a_named_install_of_an_entry_that_pins_no_archive_is_refused() {
        let temp = TempDir::new().unwrap();
        let error = resolve_catalog_name("demo", UNPINNED_CATALOG_LINE, temp.path())
            .expect_err("an entry with no pinned digest has nothing to verify, so it is refused");
        assert!(error.contains("sha256"), "{error}");
    }

    #[test]
    fn a_pinned_digest_is_cross_checked_against_the_releases_own_digest() {
        let pinned = "ab".repeat(32);
        let mut asset = GitHubReleaseAsset {
            name: "demo-v1.0.0-aarch64-apple-darwin.tar.gz".to_string(),
            browser_download_url: "https://example.invalid/demo.tar.gz".to_string(),
            size: None,
            digest: Some(format!("sha256:{pinned}")),
        };
        ensure_asset_matches_catalog_sha256(&asset, &pinned)
            .expect("the release's own digest matching the pin is the normal case");

        asset.digest = Some(format!("sha256:{}", "cd".repeat(32)));
        let error = ensure_asset_matches_catalog_sha256(&asset, &pinned)
            .expect_err("a release whose digest is not the pinned one is refused before download");
        assert!(
            error.to_string().contains("not the catalog-pinned"),
            "{error:?}"
        );

        asset.digest = None;
        ensure_asset_matches_catalog_sha256(&asset, &pinned).expect(
            "a release that reports no digest is still verified against the pinned one when \
             the bytes land",
        );
    }
}
