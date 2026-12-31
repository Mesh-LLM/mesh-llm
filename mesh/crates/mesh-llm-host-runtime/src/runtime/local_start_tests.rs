use super::{
    LocalRuntimeModelStartSpec, RuntimeResourcePlanningProfile, openai_guardrail_policy_handle,
    start_runtime_local_model,
};
use crate::{inference::skippy, mesh, plugin, runtime::survey};
use skippy_protocol::FlashAttentionType;
use std::path::Path;

/// A failed `start_runtime_local_model` must not leave behind a
/// served-model descriptor advertising a weights digest -- `gossip.rs`
/// includes `served_model_descriptors` in every announcement, so a
/// descriptor committed before the model actually started serving would
/// let a failed launch advertise a digest for a model no one is serving.
/// The capacity budget is set far below the real on-disk file size so
/// `start_local_openai_model`'s own vram-fit check fails fast, exercising
/// the full function without needing a real skippy/native model load.
#[tokio::test]
async fn failed_local_model_start_leaves_no_served_model_descriptor() {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .unwrap();
    let model_name = "test-model-failed-start";

    let dir = std::env::temp_dir().join(format!(
        "weights-digest-start-fail-test-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("mk temp dir");
    let model_path = dir.join("oversized.gguf");
    std::fs::write(&model_path, vec![0_u8; 10_000_000]).expect("write temp model file");

    let config = plugin::MeshConfig::default();
    let spec = undersized_start_spec(&node, &config, &model_path, 10_000_000);
    let result = start_runtime_local_model(spec, model_name, None).await;
    assert!(
        result.is_err(),
        "test setup: an undersized capacity budget must fail the start"
    );

    let descriptors = node.served_model_descriptors().await;
    assert!(
        descriptors
            .iter()
            .all(|descriptor| descriptor.identity.model_name != model_name),
        "a failed local model start must not leave a served-model descriptor behind"
    );

    skippy::unregister_local_source_policy(model_name, "");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn configured_onnx_launch_registers_policy_under_the_public_id() {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .unwrap();
    let config = plugin::MeshConfig::default();
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("onnx")).unwrap();
    let model_path = dir.path().join("onnx/model.onnx");
    std::fs::write(&model_path, b"fixture").unwrap();
    for sidecar in ["config.json", "tokenizer.json"] {
        std::fs::write(dir.path().join(sidecar), b"{}").unwrap();
    }
    let configured_id = "https://huggingface.co/example/policy-model/resolve/main/onnx/model.onnx";
    let public_id = "example/policy-model@main:onnx/model.onnx";
    let profile = "strict-onnx";
    let spec = LocalRuntimeModelStartSpec {
        config_model_id: Some(configured_id),
        runtime_profile: profile,
        local_source_required: true,
        ..undersized_start_spec(&node, &config, &model_path, 7)
    };

    let error = start_runtime_local_model(spec, public_id, None)
        .await
        .err()
        .expect("the ONNX bundle exceeds the fixture's capacity");
    let public_policy = skippy::local_source_required_for_model(public_id, None);
    let configured_policy = skippy::local_source_required_for_model(configured_id, None);
    skippy::unregister_local_source_policy(public_id, profile);
    skippy::unregister_local_source_policy(configured_id, profile);

    assert!(
        error.to_string().contains("ONNX bundle requires"),
        "{error}"
    );
    assert!(public_policy);
    assert!(!configured_policy);
}

fn undersized_start_spec<'a>(
    node: &'a mesh::Node,
    mesh_config: &'a plugin::MeshConfig,
    model_path: &'a Path,
    model_bytes: u64,
) -> LocalRuntimeModelStartSpec<'a> {
    LocalRuntimeModelStartSpec {
        node,
        mesh_config,
        config_model_id: None,
        runtime_profile: "",
        model_path,
        preindexed_split_package: None,
        model_bytes,
        local_only: false,
        source_version: None,
        recovery: None,
        mmproj_override: None,
        ctx_size_override: None,
        pinned_gpu: None,
        device_override: None,
        capacity_budget_bytes: Some(1),
        cache_type_k_override: None,
        cache_type_v_override: None,
        n_batch_override: None,
        n_ubatch_override: None,
        flash_attention_override: FlashAttentionType::Auto,
        parallel_override: None,
        local_source_required: false,
        split_topology_lock: None,
        return_retry: Default::default(),
        placement: Default::default(),
        planning_profile: RuntimeResourcePlanningProfile::DedicatedLocal,
        openai_guardrail_policy: openai_guardrail_policy_handle(
            skippy_inference_api::GuardrailMode::Disabled,
        ),
        skippy_telemetry: skippy::SkippyTelemetryOptions::off(),
        survey_telemetry: survey::SurveyTelemetry::disabled(),
    }
}
