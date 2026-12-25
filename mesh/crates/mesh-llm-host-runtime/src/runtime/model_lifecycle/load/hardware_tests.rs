//! A load that finds its own source still uses the device and projector of the model's entry.

use super::{
    ResolvedRuntimeModelSource, RuntimeLoadReference, resolve_runtime_model_config,
    resolve_runtime_model_source,
};
use crate::inference::election::ModelTargets;
use crate::mesh::{Node, NodeRole};
use crate::models::model_ref_for_path;
use crate::runtime::model_lifecycle::model_target_reconciliation_policy;
use crate::runtime::run_auto::{RunAutoRuntimeLoopContext, initialize_run_auto_runtime_state};
use crate::runtime::survey::SurveyTelemetry;
use crate::runtime::{ModelTargetReconciliationState, RuntimeOptions, StartupReadyReporter};
use anyhow::Result;
use mesh_llm_config::MeshConfig;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{mpsc, watch};

/// What `mesh-llm load <reference>` opens on a node with this config.
async fn load(config: &str, reference: &Path) -> Result<ResolvedRuntimeModelSource> {
    let config: MeshConfig = toml::from_str(config).unwrap();
    let options = RuntimeOptions::default();
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let mut state = initialize_run_auto_runtime_state(&options);
    let target_tx = Arc::new(watch::channel(ModelTargets::default()).0);
    let control_tx = mpsc::unbounded_channel().0;
    let runtime_event_tx = mpsc::unbounded_channel().0;
    let startup_ready_reporter = StartupReadyReporter::new(&[], String::new(), None, 0, None);
    let ctx = RunAutoRuntimeLoopContext {
        options: &options,
        config: &config,
        node: &node,
        primary_model_name: "",
        target_tx: &target_tx,
        control_tx: &control_tx,
        runtime_models: &mut state.runtime_models,
        runtime_survey_models: &mut state.runtime_survey_models,
        managed_models: &mut state.managed_models,
        runtime_capacity_ledger: &state.runtime_capacity_ledger,
        next_runtime_instance_sequence: &mut state.next_runtime_instance_sequence,
        runtime_instance_registry: &state.runtime_instance_registry,
        dashboard_processes: &state.dashboard_processes,
        dashboard_context_usage: &state.dashboard_context_usage,
        console_state: None,
        runtime_data_producer: None,
        runtime_event_tx: &runtime_event_tx,
        survey_telemetry: &SurveyTelemetry::disabled(),
        startup_ready_reporter: &startup_ready_reporter,
        openai_guardrail_policy: &state.openai_guardrail_policy,
        model_target_reconciliation_policy: model_target_reconciliation_policy(&config),
        model_target_reconciliation_state: ModelTargetReconciliationState::default(),
        waiting_startup_models: Default::default(),
    };
    let reference = reference.to_str().unwrap();
    let (entry, profile) = resolve_runtime_model_config(&config, None, reference, "")?;
    assert!(entry.is_some(), "{reference} selects no entry");
    resolve_runtime_model_source(
        &ctx,
        &config,
        RuntimeLoadReference {
            spec: reference,
            config_model_id: None,
            profile: &profile,
        },
        entry,
        "instance",
        Instant::now(),
    )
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
