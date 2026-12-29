//! The package-validation boundary before an install replaces executable files.

use anyhow::{Result, bail, ensure};

use super::ResolvedInstallSource;
use crate::{
    archive::{ExtractedPluginArchive, StagedPluginArchive, stage_plugin_archive},
    compatibility::{self as compat, HostCompatibility},
    github::GitHubReleaseAsset,
    install::{InstallOutcome, PluginInstallOptions},
    plugin_toml::PluginToml,
    source_ref::GitHubPluginSource,
    store::{InstalledPluginMetadata, PluginStore},
    target::{ArchiveExt, PluginTarget},
};

/// Every install checks the archive's effective host bounds before committing
/// it, so catalog metadata cannot hide an incompatible packaged release.
pub(super) fn stage_for_install(
    archive_path: &std::path::Path,
    archive_ext: ArchiveExt,
    name: &str,
    options: &PluginInstallOptions,
    catalog_compatibility: Option<&HostCompatibility>,
    host_version: &str,
) -> Result<StagedPluginArchive> {
    let staged = stage_plugin_archive(
        archive_path,
        archive_ext,
        options.target.executable_suffix(),
        name,
        &options.install_root,
    )?;
    let compatibility = compatibility_from_package(staged.plugin_toml(), catalog_compatibility);
    if let compat::Verdict::Incompatible(reason) =
        compat::evaluate(compatibility.as_ref(), host_version)
    {
        bail!("plugin '{name}' does not support MeshLLM {host_version}: {reason}");
    }
    Ok(staged)
}

/// Check that the installation still matches the release being replaced, then
/// use the fresh operator state. The caller holds the store mutation lock.
pub(super) fn refresh_install(
    store: &PluginStore,
    name: &str,
    expected: Option<&InstalledPluginMetadata>,
) -> Result<Option<InstalledPluginMetadata>> {
    let latest = store.load_optional(name)?;
    let same_release = match (expected, latest.as_ref()) {
        (None, None) => true,
        (Some(before), Some(after)) => {
            before.source_repository == after.source_repository
                && before.installed_version == after.installed_version
                && before.target_triple == after.target_triple
                && before.install_path == after.install_path
                && before.downloaded_asset_name == after.downloaded_asset_name
                && before.verified_sha256 == after.verified_sha256
        }
        _ => false,
    };
    ensure!(
        same_release,
        "installation for '{name}' changed while preparing the replacement; retry"
    );
    Ok(latest)
}

/// A remote reinstall keeps operator state only for the same repository.
/// Resolve the asset's final plugin name before looking up this record.
pub(super) fn retained_remote_install(
    store: &PluginStore,
    name: &str,
    source: &GitHubPluginSource,
) -> Result<Option<InstalledPluginMetadata>> {
    let current = store.load_optional(name)?;
    if let Some(current) = current.as_ref() {
        let same_source = GitHubPluginSource::from_url(&current.source_repository)
            .is_ok_and(|installed| installed.is_same_repository(source));
        anyhow::ensure!(
            same_source,
            "'{name}' is installed from {}; refusing to replace a different package by name with {}",
            current.source_repository,
            source.url()
        );
    }
    Ok(current)
}

/// A same-tag fast path cannot turn a known incompatible install into success,
/// nor keep an archive that is known not to be the one the catalog pins.
pub(super) fn unchanged_install(
    current: Option<&InstalledPluginMetadata>,
    release_tag: &str,
    pinned_sha256: Option<&str>,
    host_version: &str,
) -> Result<Option<InstallOutcome>> {
    let Some(current) = current.filter(|current| {
        // Older hosts recorded no digest. Installing the same release again
        // because of that would let it pass for a repair.
        let other_archive = current
            .verified_sha256
            .as_deref()
            .zip(pinned_sha256)
            .is_some_and(|(installed, pinned)| installed != pinned);
        current.installed_version == release_tag && !other_archive
    }) else {
        return Ok(None);
    };
    if let compat::Verdict::Incompatible(reason) =
        compat::evaluate(current.host_compatibility.as_ref(), host_version)
    {
        bail!(
            "plugin '{}' is unchanged and incompatible: {reason}",
            current.name
        );
    }
    Ok(Some(InstallOutcome {
        metadata: current.clone(),
        changed: false,
    }))
}

pub(super) fn build_installed_metadata(
    resolved: &ResolvedInstallSource,
    release_tag: &str,
    asset: &GitHubReleaseAsset,
    target: &PluginTarget,
    extracted: ExtractedPluginArchive,
    current: Option<&InstalledPluginMetadata>,
    verified_sha256: Option<String>,
) -> InstalledPluginMetadata {
    InstalledPluginMetadata {
        name: resolved.plugin_name.clone(),
        source_repository: resolved.source.url(),
        installed_version: release_tag.to_string(),
        target_triple: target.triple().to_string(),
        downloaded_asset_name: asset.name.clone(),
        install_path: extracted.install_path,
        enabled: current.map(|metadata| metadata.enabled).unwrap_or(true),
        default_managed: false,
        host_compatibility: compatibility_from_package(
            &extracted.plugin_toml,
            resolved.compatibility.as_ref(),
        ),
        allowed_surfaces: retained_surfaces(current),
        manifest: extracted.manifest,
        // Negotiation and status describe the replaced executable, not this one.
        last_protocol_version: None,
        last_status: None,
        last_error: None,
        verified_sha256,
    }
}

/// Replacing a release never widens the operator's retained surface grants.
pub(super) fn retained_surfaces(current: Option<&InstalledPluginMetadata>) -> Option<Vec<String>> {
    current.and_then(|metadata| match &metadata.allowed_surfaces {
        Some(allowed) => Some(allowed.clone()),
        None if metadata.default_managed => {
            Some(crate::legacy_defaults::migrated_allows_keys(&metadata.name))
        }
        None => None,
    })
}

/// Explicit package bounds take precedence; omitted bounds retain the catalog
/// declaration used to admit the release.
pub(super) fn compatibility_from_package(
    plugin_toml: &PluginToml,
    catalog: Option<&HostCompatibility>,
) -> Option<HostCompatibility> {
    if plugin_toml.min_host_version.is_some() || plugin_toml.max_host_version.is_some() {
        return Some(HostCompatibility {
            min: plugin_toml
                .min_host_version
                .clone()
                .or_else(|| catalog.and_then(|bounds| bounds.min.clone())),
            max: plugin_toml
                .max_host_version
                .clone()
                .or_else(|| catalog.and_then(|bounds| bounds.max.clone())),
        });
    }
    catalog.cloned()
}

#[cfg(test)]
#[path = "package_tests.rs"]
mod tests;
