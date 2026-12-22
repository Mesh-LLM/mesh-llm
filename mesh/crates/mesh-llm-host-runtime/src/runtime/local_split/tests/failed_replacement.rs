//! A replan loads its candidate while the previous generation still serves.
//! When the candidate fails, the coordinator keeps that generation as its
//! active one, so the workers must still run its stages.

use super::*;

/// The stage this node runs, as a worker, for the generation that serves.
/// Its term is one below `candidate`'s, as after a replan.
fn serving_stage(
    package: &skippy::SkippyPackageIdentity,
    coordinator: iroh::EndpointId,
    candidate: &SplitTopologyGeneration,
) -> skippy::StageLoadRequest {
    let mut load = stage_load_request(LoadMode::RuntimeSlice);
    load.topology_id = "serving-topology".to_string();
    load.run_id = "serving-run".to_string();
    load.model_id = "Qwen".to_string();
    load.package_ref = package.package_ref.clone();
    load.manifest_sha256 = package.manifest_sha256.clone();
    load.coordinator_id = Some(coordinator);
    load.coordinator_term = candidate.coordinator_term - 1;
    load
}

fn serving_filter() -> skippy::StageStatusFilter {
    skippy::StageStatusFilter {
        topology_id: Some("serving-topology".to_string()),
        run_id: Some("serving-run".to_string()),
        stage_id: None,
    }
}

fn candidate_generation(local_id: iroh::EndpointId) -> SplitTopologyGeneration {
    let stages = vec![
        local_stage(local_id, 0, 0, 20),
        local_stage(local_id, 1, 20, 40),
    ];
    let admissions = stages
        .iter()
        .map(|stage| skippy::test_stage_admission(stage.layer_start, stage.layer_end))
        .collect();
    SplitTopologyGeneration::new(
        "candidate-topology".into(),
        "candidate-run".into(),
        2,
        vec![SplitParticipant::new(local_id, 24_000_000_000, None)],
        stages,
    )
    .with_admissions(admissions)
    .unwrap()
}

/// Run `test` on a thread with the stack a split load needs in a debug build.
fn run_with_split_load_stack<F>(test: impl FnOnce() -> F + Send + 'static)
where
    F: std::future::Future<Output = ()> + 'static,
{
    std::thread::Builder::new()
        .name("local-split-test".to_owned())
        .stack_size(8 * 1024 * 1024)
        .spawn(|| {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build local split test runtime")
                .block_on(test());
        })
        .expect("spawn local split test thread")
        .join()
        .expect("local split test thread panicked");
}

#[test]
#[serial_test::serial(runtime_event_engine_state)]
fn a_failed_replacement_leaves_the_serving_stage_running() {
    run_with_split_load_stack(a_failed_replacement_leaves_the_serving_stage_running_inner);
}

async fn a_failed_replacement_leaves_the_serving_stage_running_inner() {
    let node = mesh::Node::new_for_tests(NodeRole::Host { http_port: 9337 })
        .await
        .unwrap();
    let local_id = node.id();
    let mut package = package(40);
    let temp_dir = tempfile::tempdir().unwrap();
    let model_path = temp_dir.path().join("qwen.gguf");
    write_fake_gguf_model(&model_path);
    package.source_model_path = model_path.clone();
    let compact_meta =
        crate::models::gguf::scan_gguf_compact_meta(&model_path).expect("synthetic GGUF metadata");
    let candidate = candidate_generation(local_id);

    // The real stage-control loop runs the serving stage. Only the inventory
    // and the candidate's loads are answered here, so claims, stops and
    // statuses take the production path.
    let control = skippy::StageControlHandle::serving_for_tests(
        serving_stage(&package, local_id, &candidate),
        local_id,
    )
    .await;
    let stage_control = control.sender();
    let (control_tx, mut control_rx) =
        tokio::sync::mpsc::unbounded_channel::<skippy::StageControlCommand>();
    node.set_stage_control_sender(control_tx).await;
    tokio::spawn(async move {
        while let Some(command) = control_rx.recv().await {
            match command {
                skippy::StageControlCommand::Execute {
                    request:
                        skippy::StageControlRequest::Load(_) | skippy::StageControlRequest::LoadLocal(_),
                    resp,
                    ..
                } => {
                    let _ = resp.send(Err(anyhow::anyhow!("injected stage load failure")));
                }
                skippy::StageControlCommand::Execute {
                    request: skippy::StageControlRequest::Inventory(inventory),
                    resp,
                    ..
                } => {
                    let _ = resp.send(Ok(skippy::StageControlResponse::Inventory(
                        test_inventory_from_request(&inventory),
                    )));
                }
                command => {
                    let _ = stage_control.send(command);
                }
            }
        }
    });
    let before = node
        .query_local_stage_status(serving_filter())
        .await
        .unwrap();
    assert_eq!(before.len(), 1, "the serving stage runs before the replan");

    let mesh_config = plugin::MeshConfig::default();
    let error = match Box::pin(load_split_runtime_generation(SplitGenerationLoadSpec {
        node: &node,
        mesh_config: &mesh_config,
        model_ref: "Qwen",
        config_model_id: None,
        runtime_profile: "",
        model_path: &model_path,
        package: &package,
        generation: &candidate,
        projector_path: None,
        ctx_size: 4096,
        compact_meta: &compact_meta,
        capacity_budget_bytes: None,
        pinned_gpu: None,
        device_override: None,
        slots: 1,
        cache_type_k_override: None,
        cache_type_v_override: None,
        n_batch_override: None,
        n_ubatch_override: None,
        flash_attention_override: FlashAttentionType::Auto,
        openai_guardrail_policy: openai_guardrail_policy_handle(
            skippy_inference_api::GuardrailMode::Disabled,
        ),
        skippy_telemetry: skippy::SkippyTelemetryOptions::off(),
        survey_telemetry: survey::SurveyTelemetry::disabled(),
        serving_hooks_factory: None,
        local_source_required: false,
    }))
    .await
    {
        Ok(_) => panic!("the candidate load unexpectedly succeeded"),
        Err(error) => format!("{error:#}"),
    };
    assert!(
        error.contains("injected stage load failure"),
        "unexpected error: {error}"
    );

    let after = node
        .query_local_stage_status(serving_filter())
        .await
        .unwrap();
    control.shutdown().await.unwrap();
    assert_eq!(
        after.len(),
        1,
        "the failed replacement stopped the stage of the generation that serves"
    );
}
