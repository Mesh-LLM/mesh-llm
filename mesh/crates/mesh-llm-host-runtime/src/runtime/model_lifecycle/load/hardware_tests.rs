//! A load that finds its own source still uses the device and projector of the model's entry.

use super::{
    ResolvedRuntimeModelSource, RuntimeLoadReference, resolve_runtime_model_config,
    resolve_runtime_model_source,
};
use crate::mesh::{Node, NodeRole};
use crate::models::model_ref_for_path;
use anyhow::Result;
use mesh_llm_config::MeshConfig;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// What `mesh-llm load <reference>` opens on a node with this config.
async fn load(config: &str, reference: &Path) -> Result<ResolvedRuntimeModelSource> {
    let config: MeshConfig = toml::from_str(config).unwrap();
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    super::super::with_test_runtime(&node, &config, async |ctx| {
        let reference = reference.to_str().unwrap();
        let (entry, profile) = resolve_runtime_model_config(&config, None, reference, "")?;
        assert_eq!(entry.is_some(), !config.models.is_empty(), "{reference}");
        resolve_runtime_model_source(
            ctx,
            &config,
            RuntimeLoadReference {
                spec: reference,
                config_model_id: None,
                profile: &profile,
                local_only: false,
                restore_name: None,
            },
            entry,
            "instance",
            Instant::now(),
        )
        .await
    })
    .await
}

fn gguf(dir: &tempfile::TempDir, name: &str) -> PathBuf {
    let path = dir.path().join(name);
    std::fs::write(&path, b"GGUF").unwrap();
    path
}

/// An entry for `model` on a node with pinned GPUs.
fn pinned(model: &str, device: &str) -> String {
    format!(
        "[gpu]\nassignment = \"pinned\"\n[[models]]\nmodel = '{model}'\nhardware.device = '{device}'\n"
    )
}

#[tokio::test]
async fn a_load_looks_up_the_pinned_gpu_of_its_entry() {
    let dir = tempfile::tempdir().unwrap();
    let model = gguf(&dir, "model.gguf");
    let config = pinned(model.to_str().unwrap(), "pci:0000:ff:ff.7");

    for reference in [&model, &dir.path().join(".").join("model.gguf")] {
        let error = load(&config, reference)
            .await
            .err()
            .expect("no such GPU: the engine would get an ID it can't read");
        assert!(
            format!("{error:#}").contains("failed pinned GPU preflight"),
            "{error:#}"
        );
    }
}

#[tokio::test]
async fn a_load_gets_the_device_and_projector_of_its_entry() {
    let dir = tempfile::tempdir().unwrap();
    let model = gguf(&dir, "model.gguf");
    let projector = gguf(&dir, "mmproj.gguf");
    let config = pinned(model.to_str().unwrap(), "CPU")
        + &format!("multimodal.mmproj = '{}'\n", projector.display());

    let source = load(&config, &dir.path().join(".").join("model.gguf"))
        .await
        .unwrap();

    let plan = source.prepared.expect("the entry's hardware").plan;
    assert_eq!(plan.gpu_id.as_deref(), Some("CPU"));
    assert_eq!(
        plan.mmproj_path.unwrap().canonicalize().unwrap(),
        projector.canonicalize().unwrap()
    );
}

#[tokio::test]
async fn a_load_without_an_entry_gets_the_default_device() {
    let dir = tempfile::tempdir().unwrap();
    let model = gguf(&dir, "model.gguf");
    let default = "[defaults.hardware]\ndevice = \"CPU\"\n";
    for (config, expected) in [(default, Some("CPU")), ("", None)] {
        let source = load(config, &model).await.unwrap();
        let device = source.prepared.and_then(|prepared| prepared.plan.gpu_id);
        assert_eq!(device.as_deref(), expected);
    }
}

#[tokio::test]
async fn a_load_ignores_a_missing_default_path_that_its_entry_replaces() {
    let dir = tempfile::tempdir().unwrap();
    let model = gguf(&dir, "model.gguf").canonicalize().unwrap();
    let missing = dir.path().join("missing.gguf");
    for policy in ["local-required", "fallback"] {
        let config = format!(
            "{}hardware.model_path = '{}'\nskippy.source_policy = \"{policy}\"\n\
             [defaults.hardware]\nmodel_path = '{}'\n",
            pinned(model.to_str().unwrap(), "CPU"),
            model.display(),
            missing.display()
        );

        let source = load(&config, &model).await.unwrap();

        assert_eq!(source.model_path, model, "{policy}");
        let plan = source.prepared.expect("the entry's hardware").plan;
        assert_eq!(plan.gpu_id.as_deref(), Some("CPU"), "{policy}");
    }
}

#[tokio::test]
async fn a_local_only_entry_never_downloads_its_projector() {
    let dir = tempfile::tempdir().unwrap();
    let model = gguf(&dir, "model.gguf").canonicalize().unwrap();
    // The entry's name is no path, while the load has the file.
    let config =
        pinned(&model_ref_for_path(&model), "CPU") + "skippy.source_policy = \"local-required\"\n";
    let source = load(&config, &model).await.unwrap();
    assert_eq!(source.model_path, model);

    let config = config + "multimodal.mmproj = \"org/model:mmproj.gguf\"\n";
    let error = load(&config, &model)
        .await
        .err()
        .expect("a projector that is not on this machine");
    assert!(
        format!("{error:#}").contains("multimodal projector requires an absolute local"),
        "{error:#}"
    );
}
