//! Verify and stage remote packages before committing a replacement.

use anyhow::{Context, Result, bail};
use std::fs;

use super::{
    InstallOutcome, PluginInstallOptions, PluginProgressEvent, PluginProgressReporter,
    ResolvedInstallSource, catalog_entry_source, download_asset,
    ensure_asset_matches_catalog_sha256,
    package::{
        build_installed_metadata, refresh_install, retained_remote_install, stage_for_install,
        unchanged_install,
    },
    required_plugin_asset_sha256, source_matches,
};
use crate::{
    archive::StagedPluginArchive,
    catalog::CatalogEntry,
    github::{GitHubReleaseAsset, GitHubReleaseClient},
    infer_plugin_asset,
    placement::PluginPlacement,
    select_plugin_asset,
    source_ref::PluginVersion,
    store::{InstalledPluginMetadata, PluginStore},
    target::PluginTarget,
};

pub(super) async fn install_resolved_plugin(
    resolved: ResolvedInstallSource,
    host_version: &str,
    options: &PluginInstallOptions,
    progress: &mut impl PluginProgressReporter,
    current: Option<InstalledPluginMetadata>,
) -> Result<InstallOutcome> {
    let prepared =
        prepare_resolved_plugin(resolved, host_version, options, progress, current).await?;
    let prepared = match prepared {
        PreparedInstall::Current(outcome) => return Ok(*outcome),
        PreparedInstall::Replacement(prepared) => prepared,
    };
    let store = PluginStore::new(&options.store_root);
    let lock = store.lock_mutations()?;
    let placed = prepared.place(&store)?;
    drop(lock);
    Ok(placed.finish(progress))
}

enum PreparedInstall {
    Current(Box<InstallOutcome>),
    Replacement(Box<PreparedPluginReplacement>),
}

pub(crate) struct PreparedPluginReplacement {
    resolved: ResolvedInstallSource,
    release_tag: String,
    asset: GitHubReleaseAsset,
    target: PluginTarget,
    verified_sha256: String,
    staged: StagedPluginArchive,
    current: Option<InstalledPluginMetadata>,
}

pub(crate) async fn prepare_catalog_repair(
    current: InstalledPluginMetadata,
    entry: &CatalogEntry,
    host_version: &str,
    options: &PluginInstallOptions,
    progress: &mut impl PluginProgressReporter,
) -> Result<Box<PreparedPluginReplacement>> {
    anyhow::ensure!(
        source_matches(entry, &current),
        "'{}' is installed from {}, which is not the catalog entry's repository {}",
        current.name,
        current.source_repository,
        entry.github_url
    );
    let resolved = catalog_entry_source(entry, host_version, options)?;
    match prepare_resolved_plugin(resolved, host_version, options, progress, Some(current)).await? {
        PreparedInstall::Replacement(replacement) => Ok(replacement),
        PreparedInstall::Current(outcome) => bail!(
            "release {} is unchanged; no compatible replacement was staged",
            outcome.metadata.installed_version
        ),
    }
}

async fn prepare_resolved_plugin(
    resolved: ResolvedInstallSource,
    host_version: &str,
    options: &PluginInstallOptions,
    progress: &mut impl PluginProgressReporter,
    current: Option<InstalledPluginMetadata>,
) -> Result<PreparedInstall> {
    let release_client = GitHubReleaseClient::new()?;
    progress.report(PluginProgressEvent::ResolvingGitHub {
        repo: resolved.source.repo_slug(),
    });
    let release = release_client
        .resolve_release(&resolved.source, resolved.version.as_ref())
        .await?;

    if let Some(outcome) = unchanged_install(
        current.as_ref(),
        &release.tag_name,
        resolved.sha256.as_deref(),
        host_version,
    )? {
        progress.report(PluginProgressEvent::AlreadyCurrent {
            name: outcome.metadata.name.clone(),
            version: outcome.metadata.installed_version.clone(),
        });
        return Ok(PreparedInstall::Current(Box::new(outcome)));
    }

    progress.report(PluginProgressEvent::SelectingAsset {
        target: options.target.triple().to_string(),
    });
    let asset_names = release.asset_names();
    let release_version = PluginVersion::new(release.tag_name.clone())?;
    let mut resolved = resolved;
    let selected = match select_plugin_asset(
        &resolved.plugin_name,
        Some(&release_version),
        &options.target,
        &asset_names,
    ) {
        Ok(selected) => selected,
        // A direct GitHub reference names a repository, and repositories are
        // conventionally `<name>-plugin`. When the release assets carry a
        // different plugin name, take that name from the assets. Catalog and
        // update installs already know the plugin name, so they never infer.
        Err(error) if !resolved.from_catalog && current.is_none() => {
            let Some((name, selected)) =
                infer_plugin_asset(&release_version, &options.target, &asset_names)
            else {
                return Err(error);
            };
            resolved.plugin_name = name;
            selected
        }
        Err(error) => return Err(error),
    };
    let current = match current {
        Some(metadata) => Some(metadata),
        None => retained_remote_install(
            &PluginStore::new(&options.store_root),
            &resolved.plugin_name,
            &resolved.source,
        )?,
    };
    let asset = release
        .asset_by_name(&selected.name)
        .with_context(|| format!("selected asset '{}' missing from release", selected.name))?;
    // The catalog pins the bytes for this platform, so its digest decides what
    // is installed and GitHub's is only a cross-check; a reference that names
    // no catalog entry has nothing but GitHub's digest to verify against.
    let expected_sha256 = match resolved.sha256.as_deref() {
        Some(pinned) => {
            ensure_asset_matches_catalog_sha256(asset, pinned).with_context(|| {
                format!(
                    "release {} of {} does not match the archive the plugin catalog pins",
                    release.tag_name,
                    resolved.source.repo_slug()
                )
            })?;
            pinned.to_string()
        }
        None => required_plugin_asset_sha256(asset)?,
    };
    let (archive_path, verified_sha256) = download_asset(
        release_client.http_client(),
        asset,
        &expected_sha256,
        progress,
    )
    .await?;

    let attestation_target = plugin_attestation_target(&resolved.source);
    let attestation_result = mesh_llm_system::attestation::fetch_and_verify_github_attestation(
        release_client.http_client(),
        &verified_sha256,
        &attestation_target,
        mesh_llm_system::attestation::AttestationPolicy::from_env()?,
    )
    .await;
    if let Err(err) = attestation_result {
        let _ = fs::remove_file(&archive_path);
        return Err(err).with_context(|| {
            format!(
                "verify GitHub attestation for plugin {} ({})",
                resolved.plugin_name,
                resolved.source.repo_slug()
            )
        });
    }

    progress.report(PluginProgressEvent::Extracting {
        asset: asset.name.clone(),
    });
    let staged = stage_for_install(
        &archive_path,
        options.target.archive_ext(),
        &resolved.plugin_name,
        options,
        resolved.compatibility.as_ref(),
        host_version,
    );
    let _ = fs::remove_file(&archive_path);
    Ok(PreparedInstall::Replacement(Box::new(
        PreparedPluginReplacement {
            resolved,
            release_tag: release.tag_name.clone(),
            asset: asset.clone(),
            target: options.target.clone(),
            verified_sha256,
            staged: staged?,
            current,
        },
    )))
}

impl PreparedPluginReplacement {
    /// The caller holds the store mutation lock through placement.
    pub(crate) fn place(self, store: &PluginStore) -> Result<PlacementWithMetadata> {
        let current = refresh_install(store, &self.resolved.plugin_name, self.current.as_ref())?;
        let (extracted, placement) = self.staged.place()?;
        let metadata = build_installed_metadata(
            &self.resolved,
            &self.release_tag,
            &self.asset,
            &self.target,
            extracted,
            current.as_ref(),
            Some(self.verified_sha256),
        );
        PlacementWithMetadata::save(store, metadata, current, placement)
    }
}

pub(crate) struct PlacementWithMetadata {
    metadata: InstalledPluginMetadata,
    previous: Option<InstalledPluginMetadata>,
    placement: PluginPlacement,
}

impl PlacementWithMetadata {
    pub(super) fn save(
        store: &PluginStore,
        metadata: InstalledPluginMetadata,
        previous: Option<InstalledPluginMetadata>,
        placement: PluginPlacement,
    ) -> Result<Self> {
        if let Err(error) = store.save_locked(&metadata) {
            return match placement.rollback() {
                Ok(()) => Err(error),
                Err(rollback) => {
                    Err(error.context(format!("restore previous package: {rollback:#}")))
                }
            };
        }
        Ok(Self {
            metadata,
            previous,
            placement,
        })
    }

    /// Roll back a committed repair with the store mutation lock still held.
    pub(crate) fn rollback(self, store: &PluginStore) -> Result<()> {
        let previous = self
            .previous
            .context("plugin repair must have an installed predecessor")?;
        self.placement.rollback()?;
        store.save_locked(&previous)
    }

    pub(super) fn finish_archive(self) {
        self.placement.finish();
    }

    pub(crate) fn finish(self, progress: &mut impl PluginProgressReporter) -> InstallOutcome {
        self.placement.finish();
        let installed = Box::new(self.metadata.clone());
        if let Some(previous) = self.previous {
            progress.report(PluginProgressEvent::Updated {
                installed,
                from: previous.installed_version.clone(),
                previous: Box::new(previous),
            });
        } else {
            progress.report(PluginProgressEvent::Installed { installed });
        }
        InstallOutcome {
            metadata: self.metadata,
            changed: true,
        }
    }
}

pub(crate) fn plugin_attestation_target(
    source: &crate::source_ref::GitHubPluginSource,
) -> mesh_llm_system::attestation::AttestationTarget {
    mesh_llm_system::attestation::AttestationTarget::repo_any_workflow(source.repo_slug())
        .with_accepted_repo(source.canonical_repo_slug())
}

#[cfg(test)]
mod tests;
