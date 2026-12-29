use std::path::Path;

use flate2::{Compression, write::GzEncoder};

use super::*;
use crate::{
    source_ref::GitHubPluginSource,
    target::ArchiveExt,
    upgrade::{RepairOutcome, commit_repair_batch},
};

fn stage_repair(
    root: &Path,
    store: &PluginStore,
    name: &str,
) -> (InstalledPluginMetadata, Box<PreparedPluginReplacement>) {
    let target = PluginTarget::from_os_arch("linux", "x86_64").unwrap();
    let install_dir = root.join("installed");
    let install_path = install_dir.join(name);
    fs::create_dir_all(&install_path).unwrap();
    fs::write(install_path.join(name), b"old binary").unwrap();

    let archive_path = root.join(format!("{name}.tar.gz"));
    let mut archive = tar::Builder::new(GzEncoder::new(
        fs::File::create(&archive_path).unwrap(),
        Compression::default(),
    ));
    let package = format!("name = '{name}'\n");
    for (filename, data) in [
        (name, b"replacement binary".as_slice()),
        ("plugin.toml", package.as_bytes()),
    ] {
        let mut header = tar::Header::new_gnu();
        header.set_mode(0o755);
        header.set_size(data.len() as u64);
        header.set_cksum();
        archive
            .append_data(&mut header, format!("{name}/{filename}"), data)
            .unwrap();
    }
    archive.into_inner().unwrap().finish().unwrap();
    let staged = crate::archive::stage_plugin_archive(
        &archive_path,
        ArchiveExt::TarGz,
        "",
        name,
        &install_dir,
    )
    .unwrap();

    let source =
        GitHubPluginSource::from_url(&format!("https://github.com/example/{name}")).unwrap();
    let previous = InstalledPluginMetadata {
        name: name.into(),
        source_repository: source.url(),
        installed_version: "v1.0.0".into(),
        target_triple: target.triple().into(),
        downloaded_asset_name: format!("{name}.tar.gz"),
        install_path,
        enabled: false,
        default_managed: false,
        host_compatibility: None,
        allowed_surfaces: Some(Vec::new()),
        manifest: None,
        last_protocol_version: Some(3),
        last_status: None,
        last_error: None,
        verified_sha256: Some("12".repeat(32)),
    };
    store.save(&previous).unwrap();
    let prepared = PreparedPluginReplacement {
        resolved: ResolvedInstallSource {
            plugin_name: name.into(),
            source,
            version: None,
            from_catalog: false,
            compatibility: None,
            sha256: None,
        },
        release_tag: "v2.0.0".into(),
        asset: GitHubReleaseAsset {
            name: format!("{name}.tar.gz"),
            browser_download_url: "unused".into(),
            size: None,
            digest: None,
        },
        target,
        verified_sha256: "34".repeat(32),
        staged,
        current: Some(previous.clone()),
    };
    (previous, Box::new(prepared))
}

#[test]
fn a_failed_placement_restores_earlier_repairs_in_the_batch() {
    let workspace = tempfile::tempdir().unwrap();
    let store = PluginStore::new(workspace.path().join("store"));
    let (first_before, first) = stage_repair(workspace.path(), &store, "demo");
    let (_, second) = stage_repair(workspace.path(), &store, "other");
    store.delete("other").unwrap();

    let mut outcome = RepairOutcome {
        repaired: Vec::new(),
        failed: Vec::new(),
    };
    commit_repair_batch(
        &store,
        vec![("demo".into(), first), ("other".into(), second)],
        &mut outcome,
        &mut |_| {},
    )
    .unwrap();

    assert!(outcome.repaired.is_empty());
    assert_eq!(outcome.failed.len(), 1, "{outcome:?}");
    assert_eq!(outcome.failed[0].0, "other");
    assert_eq!(store.load("demo").unwrap(), first_before);
    assert_eq!(
        fs::read(first_before.executable_path()).unwrap(),
        b"old binary"
    );
    assert!(store.try_load("other").unwrap().is_none());
}

#[test]
fn reinstalling_from_a_renamed_repository_keeps_the_operator_state() {
    let workspace = tempfile::tempdir().unwrap();
    let store = PluginStore::new(workspace.path().join("store"));
    let (mut before, mut prepared) = stage_repair(workspace.path(), &store, "capsules");
    before.source_repository = "https://github.com/Mesh-LLM/capsules".into();
    store.save(&before).unwrap();
    let renamed =
        GitHubPluginSource::from_url("https://github.com/Mesh-LLM/capsules-plugin").unwrap();
    prepared.current = retained_remote_install(&store, "capsules", &renamed).unwrap();
    prepared.resolved.source = renamed;

    let after = prepared.place(&store).unwrap().finish(&mut |_| {}).metadata;

    assert_eq!(
        after.source_repository,
        "https://github.com/Mesh-LLM/capsules-plugin"
    );
    assert!(!after.enabled);
    assert_eq!(after.allowed_surfaces, before.allowed_surfaces);
    assert!(store.set_enabled("capsules", true).unwrap().enabled);
    store.delete("capsules").unwrap();
    assert!(store.try_load("capsules").unwrap().is_none());
}

#[test]
fn plugin_attestation_target_includes_trusted_rename_and_not_unrelated_repos() {
    let former = GitHubPluginSource::from_url("https://github.com/Mesh-LLM/capsules").unwrap();
    let target = plugin_attestation_target(&former);
    assert_eq!(target.repo, "Mesh-LLM/capsules");
    assert_eq!(
        target.accepted_repos,
        vec!["Mesh-LLM/capsules-plugin".to_string()]
    );

    let unrelated =
        GitHubPluginSource::from_url("https://github.com/Mesh-LLM/blackboard-plugin").unwrap();
    let unrelated_target = plugin_attestation_target(&unrelated);
    assert_eq!(unrelated_target.repo, "Mesh-LLM/blackboard-plugin");
    assert!(unrelated_target.accepted_repos.is_empty());
}
