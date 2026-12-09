//! Placing a staged package in the plugin store: the one step of an install
//! that must see the store as it is when the write lands.

use anyhow::Result;

use crate::{
    archive::{ExtractedPluginArchive, StagedPluginArchive},
    store::{InstalledPluginMetadata, PluginStore},
};

/// The offer record already lists the plugin: nothing was installed.
#[derive(Debug, PartialEq, Eq)]
pub struct OfferedMeanwhile;

impl std::fmt::Display for OfferedMeanwhile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("another setup run offered this plugin while it downloaded")
    }
}

impl std::error::Error for OfferedMeanwhile {}

/// Whether an install may replace a plugin that is installed when its
/// package is put in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CommitMode {
    Replace,
    /// Keep a plugin that appeared since the install started.
    CreateOnly,
    /// `CreateOnly`, and leave out a plugin the offer record lists.
    CreateUnlessOffered,
}

#[derive(Debug, PartialEq)]
pub(super) enum Committed {
    /// The staged package is in place and recorded with this metadata.
    Placed(InstalledPluginMetadata),
    /// `CommitMode::CreateOnly` found this plugin installed and left it.
    Kept(InstalledPluginMetadata),
    /// `CommitMode::CreateUnlessOffered` found the plugin offered and left it out.
    Offered,
}

/// Put `staged` in place and record it, under the store's write lock, so no
/// other writer changes `name` between the check and the write.
pub(super) fn commit_staged(
    store: &PluginStore,
    staged: StagedPluginArchive,
    name: &str,
    mode: CommitMode,
    metadata_for: impl FnOnce(ExtractedPluginArchive) -> InstalledPluginMetadata,
) -> Result<Committed> {
    let _lock = match mode {
        CommitMode::CreateUnlessOffered => store.try_lock_writes()?,
        _ => store.lock_writes()?,
    };
    if mode == CommitMode::CreateUnlessOffered
        && crate::offered::read_offered(store.root())?
            .iter()
            .any(|offered| offered == name)
    {
        return Ok(Committed::Offered);
    }
    if mode != CommitMode::Replace
        && let Some(present) = store.load_optional(name)?
    {
        if mode == CommitMode::CreateUnlessOffered {
            crate::offered::record_offered_under_lock(store.root(), name)?;
        }
        return Ok(Committed::Kept(present));
    }
    let metadata = metadata_for(staged.commit()?);
    store.save(&metadata)?;
    if mode == CommitMode::CreateUnlessOffered {
        crate::offered::record_offered_under_lock(store.root(), name)?;
    }
    Ok(Committed::Placed(metadata))
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;
    use crate::ArchiveExt;
    use crate::install::tests::{options_for, write_archive_with};
    use crate::install::{install_plugin_archive, stage_for_install};

    /// A default plugin staged while the operator installed the same plugin:
    /// the operator's package and metadata stay as they are.
    #[test]
    fn a_create_only_commit_keeps_a_plugin_installed_meanwhile() {
        let temp = TempDir::new().unwrap();
        let options = options_for(temp.path(), "linux", "x86_64");
        let archive_path = temp.path().join("demo.tar.gz");
        write_archive_with(&archive_path, "demo");
        let staged = stage_for_install(&archive_path, ArchiveExt::TarGz, "demo", &options).unwrap();

        // The operator's install lands, disabled, while the member was staged.
        install_plugin_archive("demo", "9.9.9", &archive_path, &options, &mut |_| {}).unwrap();
        let store = PluginStore::new(&options.store_root);
        let theirs = store.set_enabled("demo", false).unwrap();
        std::fs::write(theirs.install_path.join("operator-marker"), b"").unwrap();

        let committed = commit_staged(&store, staged, "demo", CommitMode::CreateOnly, |_| {
            panic!("a create-only commit must not build metadata over an installed plugin")
        })
        .unwrap();
        assert_eq!(committed, Committed::Kept(theirs.clone()));
        assert_eq!(store.load("demo").unwrap(), theirs);
        assert!(theirs.install_path.join("operator-marker").is_file());
    }

    /// A plugin the operator removed after another setup offered it is not
    /// put back by a setup that was downloading it meanwhile.
    #[test]
    fn a_commit_unless_offered_leaves_out_a_plugin_offered_meanwhile() {
        let temp = TempDir::new().unwrap();
        let options = options_for(temp.path(), "linux", "x86_64");
        let archive_path = temp.path().join("demo.tar.gz");
        write_archive_with(&archive_path, "demo");
        let staged = stage_for_install(&archive_path, ArchiveExt::TarGz, "demo", &options).unwrap();
        crate::offered::record_offered(&options.store_root, &["demo".to_string()]).unwrap();
        let store = PluginStore::new(&options.store_root);
        let mode = CommitMode::CreateUnlessOffered;
        let committed = commit_staged(&store, staged, "demo", mode, |_| {
            panic!("an offered plugin is not installed")
        })
        .unwrap();
        assert_eq!(committed, Committed::Offered);
        assert!(store.load_optional("demo").unwrap().is_none());
    }

    #[test]
    fn setup_records_a_commit_before_a_concurrent_delete() {
        let temp = TempDir::new().unwrap();
        let options = options_for(temp.path(), "linux", "x86_64");
        let archive = temp.path().join("demo.tar.gz");
        write_archive_with(&archive, "demo");
        let mut metadata = install_plugin_archive("demo", "9.9.9", &archive, &options, &mut |_| {})
            .unwrap()
            .metadata;
        let store = PluginStore::new(&options.store_root);
        store.delete("demo").unwrap();

        let first = stage_for_install(&archive, ArchiveExt::TarGz, "demo", &options).unwrap();
        let second = stage_for_install(&archive, ArchiveExt::TarGz, "demo", &options).unwrap();
        let mode = CommitMode::CreateUnlessOffered;
        let placed = commit_staged(&store, first, "demo", mode, |archive| {
            metadata.install_path = archive.install_path;
            metadata
        })
        .unwrap();
        assert!(matches!(placed, Committed::Placed(_)));
        store.delete("demo").unwrap();

        let result = commit_staged(&store, second, "demo", mode, |_| {
            panic!("another setup must respect the deletion")
        })
        .unwrap();
        assert_eq!(result, Committed::Offered);
        assert!(store.load_optional("demo").unwrap().is_none());
    }

    #[test]
    fn a_replace_commit_puts_the_staged_package_in_place() {
        let temp = TempDir::new().unwrap();
        let options = options_for(temp.path(), "linux", "x86_64");
        let archive_path = temp.path().join("demo.tar.gz");
        write_archive_with(&archive_path, "demo");
        let theirs =
            install_plugin_archive("demo", "9.9.9", &archive_path, &options, &mut |_| {}).unwrap();
        std::fs::write(theirs.metadata.install_path.join("old-marker"), b"").unwrap();
        let staged = stage_for_install(&archive_path, ArchiveExt::TarGz, "demo", &options).unwrap();
        let store = PluginStore::new(&options.store_root);

        let committed = commit_staged(&store, staged, "demo", CommitMode::Replace, |extracted| {
            InstalledPluginMetadata {
                installed_version: "1.0.0".to_string(),
                install_path: extracted.install_path,
                ..theirs.metadata.clone()
            }
        })
        .unwrap();
        let Committed::Placed(placed) = committed else {
            panic!("a replace commit places the package: {committed:?}");
        };
        assert_eq!(store.load("demo").unwrap(), placed);
        assert_eq!(placed.installed_version, "1.0.0");
        assert!(!placed.install_path.join("old-marker").exists());
    }
}
