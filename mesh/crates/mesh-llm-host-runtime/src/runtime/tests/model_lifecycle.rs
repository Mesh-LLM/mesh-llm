use super::*;
use crate::runtime::model_reconciliation::intent::DesiredModelState;
use std::collections::BTreeSet;
use std::path::PathBuf;

fn reconciliation_target_with_required_bytes(
    required_bytes: Option<u64>,
) -> api::status::ModelTargetPayload {
    api::status::ModelTargetPayload {
        rank: 1,
        model_ref: "org/model@main:model.gguf".to_string(),
        display_name: "Model".to_string(),
        profile: String::new(),
        model_name: Some("Model".to_string()),
        explicit_interest_count: 1,
        request_count: 0,
        last_active_secs_ago: None,
        serving_node_count: 0,
        requested: false,
        wanted: true,
        wanted_reason: Some("explicit_interest"),
        capacity_advice: api::status::ModelTargetCapacityAdvicePayload {
            state: api::status::ModelTargetCapacityAdviceState::SingleNodeFit,
            reason: "single_node_capacity_available",
            required_bytes,
            best_single_node_capacity_bytes: required_bytes,
            aggregate_capacity_bytes: required_bytes.unwrap_or_default(),
            shortfall_bytes: None,
            eligible_node_count: 1,
            missing_capacity_node_count: 0,
            excluded_client_node_count: 0,
            split_capable: Some(false),
        },
    }
}

#[test]
fn model_target_reconciliation_local_fit_requires_current_node_capacity() {
    let target = reconciliation_target_with_required_bytes(Some(10));

    assert!(model_target_reconciliation_local_fit(&target, 10));
    assert!(!model_target_reconciliation_local_fit(&target, 9));
}

#[test]
fn model_target_reconciliation_local_fit_rejects_unknown_required_bytes() {
    let target = reconciliation_target_with_required_bytes(None);

    assert!(!model_target_reconciliation_local_fit(&target, u64::MAX));
}

#[test]
fn explicitly_unloading_a_served_alias_suppresses_its_configured_model() {
    let mut state = ModelTargetReconciliationState::default();
    let candidate = RuntimeUnloadCandidate {
        owner: RuntimeUnloadOwner::Runtime,
        config_model_id: Some("sim://small-1b".to_string()),
        instance_id: "runtime-1".to_string(),
        model_name: "sim-small-1b".to_string(),
        profile: "previous-context".to_string(),
    };
    crate::runtime::model_lifecycle::suppress_desired_for_resolved_unload_candidate(
        &mut state,
        &candidate,
        IntentSource::ApiUnload,
        false,
        None,
    );
    assert!(state.blocks_configured_native_load(&["sim://small-1b"]));
}

/// The sequence from the reported reproduction: an on-demand configured model is
/// unloaded by its served name, then loaded explicitly. The load reports success,
/// so the configured identity must work again — the load's `Present` intent is a
/// one-shot that retires when the load finishes, and the unload it superseded
/// must not win again.
#[test]
fn an_explicit_load_lifts_the_unload_of_the_configured_model_it_follows() {
    let mut state = ModelTargetReconciliationState::default();
    let candidate = RuntimeUnloadCandidate {
        owner: RuntimeUnloadOwner::Runtime,
        config_model_id: Some("sim://small-1b".to_string()),
        instance_id: "runtime-1".to_string(),
        model_name: "sim-small-1b".to_string(),
        profile: "previous-context".to_string(),
    };
    crate::runtime::model_lifecycle::suppress_desired_for_resolved_unload_candidate(
        &mut state,
        &candidate,
        IntentSource::ApiUnload,
        false,
        None,
    );
    assert!(state.blocks_configured_native_load(&["sim://small-1b"]));

    // `mesh-llm load sim://small-1b` succeeds and serves as `sim-small-1b`.
    let load = state.add_desired("sim://small-1b", "", IntentSource::ApiLoad);
    state.record_load_success("sim://small-1b", "");
    state.lift_superseded_unloads(&load, &["sim://small-1b", "sim-small-1b"]);
    state.retire_one_shot_present(&load);

    assert!(
        !state.blocks_configured_native_load(&["sim://small-1b", "sim-small-1b"]),
        "a load that reports success must leave the configured model reachable"
    );

    // A later unload of the served instance blocks the configured name again.
    crate::runtime::model_lifecycle::suppress_desired_for_resolved_unload_candidate(
        &mut state,
        &candidate,
        IntentSource::ApiUnload,
        false,
        None,
    );
    assert!(state.blocks_configured_native_load(&["sim://small-1b"]));
}

const ALIASED_ON_DEMAND_ROW: &str = r#"
[[models]]
model = "sim://small-1b"

[models.advanced.server]
alias = "chat"
"#;

/// The row's served alias addresses the same model as its configured identity,
/// under both the configuration a load reads and the one the residency registry
/// was seeded from — an `apply-config` that renames the alias leaves both live
/// until a restart.
#[test]
fn configured_model_identities_include_the_row_alias_from_both_configurations() {
    let startup: plugin::MeshConfig =
        toml::from_str(ALIASED_ON_DEMAND_ROW).expect("aliased model config parses");
    let mut applied = startup.clone();
    applied.models[0]
        .advanced
        .as_mut()
        .and_then(|advanced| advanced.server.as_mut())
        .expect("the row keeps its server config")
        .alias = Some("chat-next".to_string());

    let identities = crate::runtime::control_loop::configured_model_identities(
        &startup,
        &applied,
        "sim://small-1b",
        "sim://small-1b",
    );

    for identity in ["sim://small-1b", "chat", "chat-next"] {
        assert!(
            identities.iter().any(|known| known == identity),
            "{identity} should address the configured row, got {identities:?}"
        );
    }
}

/// An unload of a model that is not loaded has no instance to be resolved
/// through, so it is recorded under whatever name it was typed with — the alias,
/// in this reproduction. A later explicit load must still lift it, or the alias
/// stays refused until a restart.
#[test]
fn an_explicit_load_lifts_an_unload_recorded_under_the_row_alias() {
    let config: plugin::MeshConfig =
        toml::from_str(ALIASED_ON_DEMAND_ROW).expect("aliased model config parses");
    let identities = crate::runtime::control_loop::configured_model_identities(
        &config,
        &config,
        "sim://small-1b",
        "sim://small-1b",
    );
    let reachable: Vec<&str> = identities.iter().map(String::as_str).collect();

    let mut state = ModelTargetReconciliationState::default();
    // `mesh-llm unload chat` after an idle eviction: stored as typed.
    state.suppress_desired_with_id("chat", "", None, IntentSource::ApiUnload, false, None);
    assert!(state.blocks_configured_native_load(&reachable));

    // `mesh-llm load sim://small-1b` succeeds and serves as `chat`.
    let load = state.add_desired_with_id("sim://small-1b", "", IntentSource::ApiLoad, None);
    state.record_load_success("sim://small-1b", "");
    let lifted: Vec<&str> = reachable.iter().copied().chain(["chat"]).collect();
    state.lift_superseded_unloads(&load, &lifted);
    state.retire_one_shot_present(&load);

    assert!(
        !state.blocks_configured_native_load(&reachable),
        "an explicit load must lift the unload it followed, whatever name that unload was recorded under"
    );
}

const ALIASED_REMOTE_ROW: &str = r#"
[[models]]
model = "unsloth/Qwen3-0.6B-GGUF:Q4_K_M"

[models.advanced.server]
alias = "chat"
"#;

/// The canonical spelling of the row above: the same model, written the other
/// way a load may name it. Row selection resolves it to that row (#3572).
const ALIASED_REMOTE_ROW_SPELLING: &str = "unsloth/Qwen3-0.6B-GGUF@main:Q4_K_M";

/// A load may name a configured row by another spelling of the same model, and
/// row selection still picks that row. The row's alias addresses the same model,
/// so it must be listed too: an unload recorded under the alias is otherwise
/// never lifted by such a load.
#[test]
fn configured_model_identities_include_the_alias_for_another_spelling_of_the_row() {
    let config: plugin::MeshConfig =
        toml::from_str(ALIASED_REMOTE_ROW).expect("aliased model config parses");

    let identities = crate::runtime::control_loop::configured_model_identities(
        &config,
        &config,
        ALIASED_REMOTE_ROW_SPELLING,
        ALIASED_REMOTE_ROW_SPELLING,
    );

    for identity in [
        ALIASED_REMOTE_ROW_SPELLING,
        "unsloth/Qwen3-0.6B-GGUF:Q4_K_M",
        "chat",
    ] {
        assert!(
            identities.iter().any(|known| known == identity),
            "{identity} should address the configured row, got {identities:?}"
        );
    }
}

/// The reported reproduction: `unload chat`, then a load of the row's model
/// under its canonical spelling. The load succeeds, so the alias must work
/// again, exactly as it does for a load of the row's own name.
#[test]
fn an_explicit_load_by_another_spelling_lifts_an_unload_recorded_under_the_row_alias() {
    let config: plugin::MeshConfig =
        toml::from_str(ALIASED_REMOTE_ROW).expect("aliased model config parses");
    let identities = crate::runtime::control_loop::configured_model_identities(
        &config,
        &config,
        ALIASED_REMOTE_ROW_SPELLING,
        ALIASED_REMOTE_ROW_SPELLING,
    );
    let reachable: Vec<&str> = identities.iter().map(String::as_str).collect();

    let mut state = ModelTargetReconciliationState::default();
    // `mesh-llm unload chat` while nothing is loaded: stored as typed.
    state.suppress_desired_with_id("chat", "", None, IntentSource::ApiUnload, false, None);
    assert!(state.blocks_configured_native_load(&reachable));

    // `mesh-llm load unsloth/Qwen3-0.6B-GGUF@main:Q4_K_M` succeeds.
    let load =
        state.add_desired_with_id(ALIASED_REMOTE_ROW_SPELLING, "", IntentSource::ApiLoad, None);
    state.record_load_success(ALIASED_REMOTE_ROW_SPELLING, "");
    state.lift_superseded_unloads(&load, &reachable);
    state.retire_one_shot_present(&load);

    assert!(
        !state.blocks_configured_native_load(&reachable),
        "a load by another spelling of the row's model must lift the unload it followed"
    );
}

#[test]
fn pending_load_rejects_explicit_sizing_and_stacks_default_sizing() {
    let mut state = ModelTargetReconciliationState::default();
    let model_ref = "org/model@main:model.gguf";
    let profile = "low-ctx";
    state.mark_load_started(model_ref, profile);
    for sizing in [
        api::RuntimeLoadSizing {
            ctx_size: Some(8192),
            parallel: None,
        },
        api::RuntimeLoadSizing {
            ctx_size: None,
            parallel: Some(2),
        },
    ] {
        let (rejected_tx, rejected_rx) = tokio::sync::oneshot::channel();
        state.stack_pending_load_completion(model_ref, profile, sizing, rejected_tx);
        let error = rejected_rx.blocking_recv().unwrap().unwrap_err();
        assert!(error.to_string().contains("cannot be applied"));
    }

    let (accepted_tx, accepted_rx) = tokio::sync::oneshot::channel();
    state.stack_pending_load_completion(
        model_ref,
        profile,
        api::RuntimeLoadSizing::default(),
        accepted_tx,
    );
    state.notify_load_success(
        model_ref,
        profile,
        api::RuntimeLoadResponse {
            model_ref: model_ref.to_string(),
            model: "Model".to_string(),
            instance_id: "runtime-1".to_string(),
            profile: profile.to_string(),
            backend: Some("skippy".to_string()),
            context_length: Some(4096),
        },
    );
    assert_eq!(
        accepted_rx.blocking_recv().unwrap().unwrap().instance_id,
        "runtime-1"
    );
}

#[test]
fn startup_load_finished_notifies_stacked_load_callers() {
    // Given: two same-key callers are stacked behind a startup load already in flight.
    let mut state = ModelTargetReconciliationState::default();
    let model_ref = "org/model@main:model.gguf";
    let profile = "low-ctx";
    state.mark_load_started(model_ref, profile);
    let (first_tx, first_rx) = tokio::sync::oneshot::channel();
    let (second_tx, second_rx) = tokio::sync::oneshot::channel();
    state.stack_load_completion(model_ref, profile, first_tx);
    state.stack_load_completion(model_ref, profile, second_tx);
    let response = api::RuntimeLoadResponse {
        model_ref: model_ref.to_string(),
        model: "Model".to_string(),
        instance_id: "runtime-1".to_string(),
        profile: profile.to_string(),
        backend: Some("skippy".to_string()),
        context_length: Some(4096),
    };

    // When: startup reports the load as finished through the reconciliation seam.
    crate::runtime::model_lifecycle::apply_startup_model_load_finished(
        &mut state,
        &ModelTargetReconciliationPolicy::default(),
        model_ref,
        profile,
        Ok(response),
        1,
    );

    // Then: every stacked same-key caller receives the typed runtime load response.
    let first = first_rx
        .blocking_recv()
        .expect("first stacked load caller should receive completion")
        .expect("startup load should succeed");
    let second = second_rx
        .blocking_recv()
        .expect("second stacked load caller should receive completion")
        .expect("startup load should succeed");
    assert_eq!(first.instance_id, "runtime-1");
    assert_eq!(second.profile, "low-ctx");
    assert!(!state.is_load_pending(model_ref, profile));
}

#[test]
fn reconciliation_local_path_load_notifies_stacked_canonical_caller() {
    // Given: reconciliation tracks the canonical catalog identity while executing a local path.
    let mut state = ModelTargetReconciliationState::default();
    let model_ref = "org/model@main:model.gguf";
    let load_spec = "/models/model.gguf";
    let profile = "low-ctx";
    state.mark_load_started(model_ref, profile);
    let (caller_tx, mut caller_rx) = tokio::sync::oneshot::channel();
    state.stack_load_completion(model_ref, profile, caller_tx);
    let response = api::RuntimeLoadResponse {
        model_ref: load_spec.to_string(),
        model: "Model".to_string(),
        instance_id: "runtime-1".to_string(),
        profile: profile.to_string(),
        backend: Some("skippy".to_string()),
        context_length: Some(4096),
    };

    // When: the internal path-keyed load finishes before the canonical reconciliation event.
    state.record_load_success(load_spec, profile);
    state.notify_load_success(load_spec, profile, response.clone());

    // Then: the canonical API/owner caller remains stacked until that stable identity finishes.
    assert!(matches!(
        caller_rx.try_recv(),
        Err(tokio::sync::oneshot::error::TryRecvError::Empty)
    ));
    crate::runtime::model_lifecycle::apply_model_target_reconciliation_load_finished(
        &mut state,
        &ModelTargetReconciliationPolicy::default(),
        model_ref,
        profile,
        Ok(response),
        1,
    )
    .expect("canonical reconciliation result should succeed");
    let caller = caller_rx
        .blocking_recv()
        .expect("stacked canonical caller should receive completion")
        .expect("reconciliation load should succeed");
    assert_eq!(caller.instance_id, "runtime-1");
    assert!(!state.is_load_pending(model_ref, profile));
}

#[test]
fn resolved_unload_of_profiled_load_prevents_reconciliation_reload() {
    // Given: default and low-context intents share a model name, and the low profile has loaded.
    let policy = ModelTargetReconciliationPolicy {
        enabled: true,
        ..ModelTargetReconciliationPolicy::default()
    };
    let mut state = ModelTargetReconciliationState::default();
    state.add_desired("Qwen", "", IntentSource::StartupConfig);
    state.add_desired("Qwen", "low-ctx", IntentSource::StartupConfig);
    state.mark_load_started("Qwen", "low-ctx");
    crate::runtime::model_lifecycle::apply_startup_model_load_finished(
        &mut state,
        &policy,
        "Qwen",
        "low-ctx",
        Ok(api::RuntimeLoadResponse {
            model_ref: "Qwen".to_string(),
            model: "Qwen".to_string(),
            instance_id: "runtime-low".to_string(),
            profile: "low-ctx".to_string(),
            backend: Some("skippy".to_string()),
            context_length: Some(4096),
        }),
        1,
    );
    let resolved = resolve_runtime_unload_target(
        "runtime-low",
        vec![
            RuntimeUnloadCandidate {
                owner: RuntimeUnloadOwner::Runtime,
                config_model_id: None,
                instance_id: "runtime-default".to_string(),
                model_name: "Qwen".to_string(),
                profile: String::new(),
            },
            RuntimeUnloadCandidate {
                owner: RuntimeUnloadOwner::Runtime,
                config_model_id: None,
                instance_id: "runtime-low".to_string(),
                model_name: "Qwen".to_string(),
                profile: "low-ctx".to_string(),
            },
        ],
    )
    .expect("exact loaded profile instance should resolve");

    // When: the resolved loaded profile is unloaded through the desired-state seam.
    crate::runtime::model_lifecycle::suppress_desired_for_resolved_unload_candidate(
        &mut state,
        &resolved,
        IntentSource::ApiUnload,
        false,
        None,
    );

    // Then: the low profile is absent from effective desired state, so it is not reloaded.
    let targets = reconciliation_targets_from_desired(&state);
    let local_interests = local_interests_from_desired(&state);
    let loaded = BTreeSet::new();
    let actions = plan_model_target_reconciliation(
        &policy,
        &mut state,
        ModelTargetReconciliationInput {
            now_secs: 2,
            local_role: mesh::NodeRole::Host { http_port: 9337 },
            local_interest_model_refs: &local_interests,
            loaded_model_refs: &loaded,
            targets: &targets,
        },
    );
    assert_eq!(actions.len(), 1);
    assert_eq!(actions[0].model_ref, "Qwen");
    assert_eq!(actions[0].profile, "");
    assert!(state.is_desired("Qwen", ""));
    assert!(!state.is_desired("Qwen", "low-ctx"));
}

fn local_interests_from_desired(state: &ModelTargetReconciliationState) -> BTreeSet<String> {
    state
        .intent_history()
        .iter()
        .filter(|intent| {
            intent.desired_state == DesiredModelState::Present
                && state.is_effective_intent(
                    &intent.intent_id,
                    &intent.canonical_model_ref,
                    &intent.profile,
                )
        })
        .map(|intent| intent.canonical_model_ref.clone())
        .collect()
}

fn reconciliation_targets_from_desired(
    state: &ModelTargetReconciliationState,
) -> Vec<ModelTargetReconciliationCandidate> {
    state
        .intent_history()
        .iter()
        .filter(|intent| {
            intent.desired_state == DesiredModelState::Present
                && state.is_effective_intent(
                    &intent.intent_id,
                    &intent.canonical_model_ref,
                    &intent.profile,
                )
        })
        .map(|intent| ModelTargetReconciliationCandidate {
            rank: 1,
            model_ref: intent.canonical_model_ref.clone(),
            profile: intent.profile.clone(),
            model_name: Some(intent.canonical_model_ref.clone()),
            wanted: true,
            wanted_reason: Some("explicit_interest"),
            request_count: 0,
            last_active_secs_ago: None,
            serving_node_count: 0,
            capacity_state: ModelTargetReconciliationCapacityState::SingleNodeFit,
            local_path: Some(PathBuf::from(format!(
                "/models/{}.gguf",
                intent.canonical_model_ref
            ))),
        })
        .collect()
}

#[test]
fn runtime_unload_target_requires_instance_id_for_duplicate_models() {
    let err = resolve_runtime_unload_target(
        "Qwen",
        vec![
            RuntimeUnloadCandidate {
                owner: RuntimeUnloadOwner::Runtime,
                config_model_id: None,
                instance_id: "runtime-1".to_string(),
                model_name: "Qwen".to_string(),
                profile: String::new(),
            },
            RuntimeUnloadCandidate {
                owner: RuntimeUnloadOwner::Managed,
                config_model_id: None,
                instance_id: "runtime-2".to_string(),
                model_name: "Qwen".to_string(),
                profile: String::new(),
            },
        ],
    )
    .expect_err("duplicate model-name unload should be ambiguous");

    assert!(err.to_string().contains("multiple loaded instances"));
}

#[test]
fn runtime_unload_target_resolves_exact_instance_before_model_name() {
    let target = resolve_runtime_unload_target(
        "runtime-2",
        vec![
            RuntimeUnloadCandidate {
                owner: RuntimeUnloadOwner::Runtime,
                config_model_id: None,
                instance_id: "runtime-1".to_string(),
                model_name: "runtime-2".to_string(),
                profile: String::new(),
            },
            RuntimeUnloadCandidate {
                owner: RuntimeUnloadOwner::Managed,
                config_model_id: None,
                instance_id: "runtime-2".to_string(),
                model_name: "Qwen".to_string(),
                profile: String::new(),
            },
        ],
    )
    .expect("exact instance id should resolve");

    assert_eq!(target.instance_id, "runtime-2");
    assert_eq!(target.model_name, "Qwen");
    assert_eq!(target.owner, RuntimeUnloadOwner::Managed);
}

#[tokio::test]
async fn register_runtime_instance_preserves_existing_known_descriptor_capabilities() {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("test node should initialize");
    let registry = Arc::new(tokio::sync::Mutex::new(HashMap::new()));
    let vision_model = "Qwen3VL-2B-Instruct-Q4_K_M";
    let text_model = "Qwen3-8B-Q4_K_M";
    let thinking = skippy_inference_api::thinking::ThinkingControls {
        reasoning_parser: Some(true),
        efforts: vec![
            skippy_inference_api::ReasoningEffort::High,
            skippy_inference_api::ReasoningEffort::Low,
        ],
    };
    let vision_capabilities = models::ModelCapabilities {
        multimodal: true,
        vision: models::CapabilityLevel::Supported,
        ..Default::default()
    };

    register_runtime_instance(
        &registry,
        &node,
        RuntimeModelRegistration {
            primary_model_name: vision_model,
            model_name: vision_model,
            instance_id: "runtime-vision",
            context_length: Some(8192),
            thinking: Some(&thinking),
            backend: None,
            task_executor: None,
            port: 0,
            capabilities: vision_capabilities,
            workload_class: mesh::ModelWorkloadClass::CausalGeneration,
            discovery_metadata: None,
            receipts: false,
        },
    )
    .await;
    register_runtime_instance(
        &registry,
        &node,
        RuntimeModelRegistration {
            primary_model_name: vision_model,
            model_name: text_model,
            instance_id: "runtime-text",
            context_length: Some(8192),
            thinking: None,
            backend: None,
            task_executor: None,
            port: 0,
            capabilities: models::ModelCapabilities::default(),
            workload_class: mesh::ModelWorkloadClass::Embedding,
            discovery_metadata: None,
            receipts: false,
        },
    )
    .await;

    let descriptors = node.served_model_descriptors().await;
    let vision = descriptors
        .iter()
        .find(|descriptor| descriptor.identity.model_name == vision_model)
        .expect("vision descriptor should remain registered");
    assert!(vision.capabilities_known);
    assert_eq!(vision.capabilities, vision_capabilities);

    let text = descriptors
        .iter()
        .find(|descriptor| descriptor.identity.model_name == text_model)
        .expect("text descriptor should be registered");
    assert!(text.capabilities_known);
    assert_eq!(text.capabilities, models::ModelCapabilities::default());

    assert_eq!(
        vision.metadata.as_ref().unwrap().thinking_efforts,
        Some(
            thinking
                .efforts
                .iter()
                .map(|effort| effort.as_str().to_string())
                .collect::<Vec<_>>()
        )
    );
    assert_eq!(text.metadata.as_ref().unwrap().thinking_efforts, None);
    assert!(unregister_runtime_instance(&registry, &node, vision_model, "runtime-vision").await);
    assert!(
        node.served_model_descriptors()
            .await
            .iter()
            .all(|descriptor| descriptor.identity.model_name != vision_model)
    );
}

#[tokio::test]
async fn test_runtime_load_unload_regossips_across_nodes() {
    let host = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .unwrap();
    let observer = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .unwrap();

    host.set_role(mesh::NodeRole::Host { http_port: 9337 })
        .await;
    host.set_serving_models(vec!["Primary".into()]).await;
    host.set_hosted_models(vec!["Primary".into()]).await;

    observer.sync_from_peer_for_tests(&host).await;

    wait_for_condition(Duration::from_secs(5), || {
        let observer = observer.clone();
        let host_id = host.id();
        async move {
            observer.peers().await.iter().any(|peer| {
                peer.id == host_id
                    && crate::mesh::routes_model(peer, "Primary")
                    && !crate::mesh::routes_model(peer, "Runtime")
            })
        }
    })
    .await;

    add_serving_assignment(&host, "Primary", "Runtime").await;
    advertise_model_ready(&host, "Primary", "Runtime", "").await;
    observer.sync_from_peer_for_tests(&host).await;

    wait_for_condition(Duration::from_secs(5), || {
        let observer = observer.clone();
        let host_id = host.id();
        async move {
            observer.peers().await.iter().any(|peer| {
                peer.id == host_id
                    && peer.is_assigned_model("Runtime")
                    && crate::mesh::routes_model(peer, "Runtime")
                    && crate::mesh::routable_models(peer)
                        == vec!["Primary".to_string(), "Runtime".to_string()]
            })
        }
    })
    .await;

    remove_serving_assignment(&host, "Runtime").await;
    withdraw_advertised_model(&host, "Runtime", "").await;
    observer.sync_from_peer_for_tests(&host).await;

    wait_for_condition(Duration::from_secs(5), || {
        let observer = observer.clone();
        let host_id = host.id();
        async move {
            observer.peers().await.iter().any(|peer| {
                peer.id == host_id
                    && crate::mesh::routes_model(peer, "Primary")
                    && !peer.is_assigned_model("Runtime")
                    && !crate::mesh::routes_model(peer, "Runtime")
                    && crate::mesh::routable_models(peer) == vec!["Primary".to_string()]
            })
        }
    })
    .await;
}

#[tokio::test]
async fn test_benchmark_result_bandwidth_still_works() {
    let mem_arc = std::sync::Arc::new(tokio::sync::Mutex::new(None));
    let fp32_arc = std::sync::Arc::new(tokio::sync::Mutex::new(None));
    let fp16_arc = std::sync::Arc::new(tokio::sync::Mutex::new(None));
    let result = benchmark::BenchmarkResult {
        mem_bandwidth_gbps: vec![10.5, 20.0],
        compute_tflops_fp32: None,
        compute_tflops_fp16: None,
    };

    store_benchmark_metrics(
        mem_arc.clone(),
        fp32_arc.clone(),
        fp16_arc.clone(),
        Some(&result),
    )
    .await;

    assert_eq!(*mem_arc.lock().await, Some(vec![10.5, 20.0]));
    assert!(fp32_arc.lock().await.is_none());
    assert!(fp16_arc.lock().await.is_none());
}

#[test]
fn runtime_load_ctx_size_uses_model_override_when_cli_is_unset() {
    let options = runtime_options_for_test(&["mesh-llm"]);
    let model = plugin::ModelConfigEntry {
        model: "runtime/model".to_string(),
        ctx_size: Some(16_384),
        ..Default::default()
    };

    assert_eq!(
        runtime_model_ctx_size_override(&options, Some(&model)),
        Some(16_384)
    );
}

#[test]
fn runtime_load_ctx_size_prefers_cli_override_over_model_override() {
    let options = runtime_options_for_test(&["mesh-llm", "--ctx-size", "8192"]);
    let model = plugin::ModelConfigEntry {
        model: "runtime/model".to_string(),
        ctx_size: Some(16_384),
        ..Default::default()
    };

    assert_eq!(
        runtime_model_ctx_size_override(&options, Some(&model)),
        Some(8192)
    );
}

#[test]
fn load_failure_reaches_waiting_callers_with_its_whole_cause_chain() {
    let model = "org/model@main:model.gguf";
    let mut state = ModelTargetReconciliationState::default();
    let (tx, mut rx) = tokio::sync::oneshot::channel();
    state.stack_load_completion(model, "", tx);
    let failure = anyhow::anyhow!("error loading model: tensor data is not within the file bounds")
        .context("load Skippy runtime for model org/model");

    state.notify_load_failure(model, "", &failure);

    let reported = rx
        .try_recv()
        .expect("waiting caller is answered")
        .expect_err("the load failed")
        .to_string();
    assert!(reported.contains("load Skippy runtime"), "{reported}");
    assert!(
        reported.contains("not within the file bounds"),
        "{reported}"
    );
}

/// A configuration with one `[[models]]` row, the shape `apply-config` edits.
fn applied_models_config(ctx_size: u32) -> plugin::MeshConfig {
    plugin::MeshConfig {
        models: vec![plugin::ModelConfigEntry {
            model: "runtime/model".to_string(),
            ctx_size: Some(ctx_size),
            ..Default::default()
        }],
        ..plugin::MeshConfig::default()
    }
}

/// A process-startup snapshot whose settings the schema scopes to `process
/// restart` are deliberately different from what `apply-config` later commits.
fn startup_config() -> plugin::MeshConfig {
    let mut config = applied_models_config(2048);
    config.gpu = plugin::GpuConfig {
        assignment: plugin::GpuAssignment::Pinned,
        parallel: Some(2),
        ..Default::default()
    };
    config.receipts.enabled = false;
    config.models[0].lifecycle.load = mesh_llm_config::managed_models::ModelLoadPolicy::OnDemand;
    let disk = &mut config.runtime.kv_cache.disk;
    disk.mode = Some(mesh_llm_config::KvDiskTierMode::Fixed);
    disk.directory = Some(PathBuf::from("/startup/kv-cache"));
    disk.codec = mesh_llm_config::KvDiskCodec::Native;
    config
}

fn applied_model(applied: &plugin::MeshConfig) -> &plugin::ModelConfigEntry {
    applied
        .models
        .iter()
        .find(|model| model.model == "runtime/model")
        .expect("the applied configuration holds the model")
}

/// The tests install the node's configuration in memory instead of loading it
/// from a file, so a builder's `MESH_LLM_CONFIG`, `MESH_LLM_LIFECYCLE_LOG_PARSER`
/// or any other `MESH_LLM_*` override cannot change what they read.
#[tokio::test]
async fn effective_model_load_config_tracks_an_applied_models_change() {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("test node should start");
    let startup = startup_config();
    node.set_applied_config_for_test(applied_models_config(2048))
        .await;

    let options = runtime_options_for_test(&["mesh-llm"]);
    let applied = effective_model_load_config(&node, &options, &startup).await;
    assert_eq!(applied_model(&applied).ctx_size, Some(2048));
    // The load path turns the applied row into the sizing override the launch
    // reads, so 2048 is the value a load sees before any apply.
    assert_eq!(
        runtime_model_ctx_size_override(&options, Some(applied_model(&applied))),
        Some(2048)
    );

    // `apply-config` replaces the node's applied configuration and leaves the
    // process running; the next load must see 4096.
    node.set_applied_config_for_test(applied_models_config(4096))
        .await;

    let applied = effective_model_load_config(&node, &options, &startup).await;
    assert_eq!(applied_model(&applied).ctx_size, Some(4096));
    assert_eq!(
        runtime_model_ctx_size_override(&options, Some(applied_model(&applied))),
        Some(4096)
    );
}

#[tokio::test]
async fn effective_model_load_config_reapplies_process_level_cli_overrides() {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("test node should start");
    let startup = startup_config();
    let mut committed = applied_models_config(2048);
    committed.gpu.parallel = Some(5);
    node.set_applied_config_for_test(committed).await;

    // `--parallel 8` never reaches the config file, so reading the applied
    // configuration alone would lose it. It wins over both the committed and
    // the startup slot count.
    let mut options = runtime_options_for_test(&["mesh-llm"]);
    options.parallel = Some(8);

    let applied = effective_model_load_config(&node, &options, &startup).await;
    assert_eq!(applied.gpu.parallel, Some(8));
    assert_eq!(applied_model(&applied).ctx_size, Some(2048));
}

/// `--parallel N` is the config file's `[gpu] parallel` spelled on the command
/// line, so it resolves exactly as that value does: it applies to a model with
/// no lane setting of its own and yields to a model's own lane count
/// (`cli_parallel_override_lands_on_the_gpu_default_and_yields_to_a_model_setting`
/// pins that at startup). A cold load resolves the same way, so it cannot
/// diverge from startup.
#[tokio::test]
async fn effective_model_load_config_resolves_a_lane_count_like_startup() {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("test node should start");
    let startup = startup_config();
    let mut options = runtime_options_for_test(&["mesh-llm"]);
    options.parallel = Some(8);

    // A model with its own lane count beats the node-wide `--parallel`.
    let mut tuned = applied_models_config(2048);
    tuned.models[0].parallel = Some(5);
    node.set_applied_config_for_test(tuned).await;
    let effective = effective_model_load_config(&node, &options, &startup).await;
    assert_eq!(
        crate::runtime::startup_models::resolve_model_parallel_override(
            applied_model(&effective).parallel,
            &effective.gpu,
        ),
        Some(5),
        "a model's own lane count beats the node-wide fallback, as it does at startup"
    );

    // A model with no lane setting takes the `--parallel` value.
    node.set_applied_config_for_test(applied_models_config(2048))
        .await;
    let effective = effective_model_load_config(&node, &options, &startup).await;
    assert_eq!(
        crate::runtime::startup_models::resolve_model_parallel_override(
            applied_model(&effective).parallel,
            &effective.gpu,
        ),
        Some(8),
        "a model without its own lane setting takes the CLI value"
    );
}

/// What planning knows of a GGUF model of this architecture.
fn sizing_of(architecture: &str) -> local_package::RuntimeModelSizing {
    local_package::RuntimeModelSizing {
        model_bytes: 1_000,
        compact_meta: Some(models::gguf::GgufCompactMeta {
            architecture: architecture.to_string(),
            ..Default::default()
        }),
        is_onnx: false,
    }
}

/// Sizing of a load that asks for nothing itself, from `row` over `[defaults]`.
fn load_sizing_over_defaults(
    options: &RuntimeOptions,
    row: Option<&plugin::ModelConfigEntry>,
    requested: api::RuntimeLoadSizing,
) -> (Option<u32>, Option<usize>) {
    let mut config = plugin::MeshConfig {
        defaults: Some(plugin::ModelConfigDefaults {
            model_fit: Some(plugin::ModelFitConfig {
                ctx_size: Some(32_768),
                cache_type_k: Some("q8_0".to_string()),
                ..Default::default()
            }),
            throughput: Some(plugin::ThroughputConfig {
                parallel: Some(1),
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..plugin::MeshConfig::default()
    };
    config.gpu.parallel = Some(6);
    let settings = runtime_load_settings(&config, "runtime/model", row, &sizing_of("llama"));
    assert_eq!(settings.cache_type_k.as_deref(), Some("q8_0"));
    resolve_runtime_load_sizing(options, &config, requested, &settings)
}

#[test]
fn a_load_without_its_own_sizing_takes_the_defaults_like_startup() {
    let options = runtime_options_for_test(&["mesh-llm"]);
    let row = plugin::ModelConfigEntry {
        model: "runtime/model".to_string(),
        ..Default::default()
    };
    for row in [None, Some(&row)] {
        assert_eq!(
            load_sizing_over_defaults(&options, row, Default::default()),
            (Some(32_768), Some(1))
        );
    }
}

#[test]
fn a_load_keeps_the_request_the_flag_and_the_row_above_the_defaults() {
    let mut options = runtime_options_for_test(&["mesh-llm"]);
    let row = plugin::ModelConfigEntry {
        model: "runtime/model".to_string(),
        ctx_size: Some(4096),
        parallel: Some(3),
        ..Default::default()
    };
    assert_eq!(
        load_sizing_over_defaults(&options, Some(&row), Default::default()),
        (Some(4096), Some(3))
    );

    options.ctx_size = Some(8192);
    assert_eq!(
        load_sizing_over_defaults(&options, Some(&row), Default::default()),
        (Some(8192), Some(3))
    );

    let requested = api::RuntimeLoadSizing {
        ctx_size: Some(2048),
        parallel: Some(2),
    };
    assert_eq!(
        load_sizing_over_defaults(&options, Some(&row), requested),
        (Some(2048), Some(2))
    );
}

#[test]
fn a_clef_load_leaves_out_defaults_written_for_chat_models() {
    let config: plugin::MeshConfig = toml::from_str(
        r#"
[defaults.model_fit]
ctx_size = 32768
cache_type_k = "auto"
"#,
    )
    .expect("valid defaults");
    let row = plugin::ModelConfigEntry {
        model: "runtime/model".to_string(),
        ctx_size: Some(4096),
        ..Default::default()
    };
    let settings = |row, architecture| {
        runtime_load_settings(&config, "runtime/model", row, &sizing_of(architecture))
    };
    assert_eq!(settings(None, "clef").ctx_size, None);
    assert_eq!(settings(Some(&row), "clef").ctx_size, Some(4096));

    let chat = settings(None, "llama");
    assert_eq!(chat.ctx_size, Some(32_768));
    assert_eq!(chat.cache_type_k, None, "`auto` names no cache type");
}

#[test]
fn a_model_that_takes_no_pinned_gpu_does_not_get_the_startup_one() {
    let mut plan = StartupModelPlan::default();
    assert!(accepts_device(&sizing_of("clef"), &plan));
    plan.pinned_gpu = Some(StartupPinnedGpuTarget {
        unified_memory: false,
        index: 0,
        stable_id: "pci:0000:01:00.0".to_string(),
        backend_device: "CUDA0".to_string(),
        vram_bytes: 12_000_000_000,
        reserved_bytes: None,
    });
    assert!(accepts_device(&sizing_of("llama"), &plan));
    assert!(!accepts_device(&sizing_of("clef"), &plan));
    #[cfg(feature = "onnx-task-runtime")]
    {
        let onnx = local_package::RuntimeModelSizing {
            is_onnx: true,
            ..sizing_of("")
        };
        assert!(!accepts_device(&onnx, &plan));
    }
}

/// A committed change to a setting the schema scopes to `process restart` must
/// wait for a restart: the next load keeps the startup value, while the model
/// row the schema scopes to `model reload` takes the committed value.
#[tokio::test]
async fn effective_model_load_config_keeps_process_restart_settings_from_startup() {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("test node should start");
    let mut startup = startup_config();
    startup.models[0].hardware = Some(plugin::HardwareConfig {
        device: Some("metal:0".to_owned()),
        ..Default::default()
    });

    let mut committed = applied_models_config(4096);
    committed.gpu = plugin::GpuConfig {
        assignment: plugin::GpuAssignment::Auto,
        parallel: Some(7),
        ..Default::default()
    };
    committed.receipts.enabled = true;
    committed.models[0].lifecycle.load = mesh_llm_config::managed_models::ModelLoadPolicy::Startup;
    node.set_applied_config_for_test(committed).await;

    let options = runtime_options_for_test(&["mesh-llm"]);
    let effective = effective_model_load_config(&node, &options, &startup).await;

    // Model reload: the committed model row is what a load uses.
    assert_eq!(applied_model(&effective).ctx_size, Some(4096));
    // Process restart: the load keeps the startup values, no restart having
    // happened.
    assert_eq!(effective.gpu.assignment, plugin::GpuAssignment::Pinned);
    assert_eq!(effective.gpu.parallel, Some(2));
    assert_eq!(
        applied_model(&effective)
            .hardware
            .as_ref()
            .and_then(|hardware| hardware.device.as_deref()),
        Some("metal:0")
    );
    assert!(!effective.receipts.enabled);
    assert_eq!(
        applied_model(&effective).lifecycle.load,
        mesh_llm_config::managed_models::ModelLoadPolicy::OnDemand
    );
    // The committed kv-disk codec is scoped to `process restart` too, so the
    // load keeps the startup value.
    assert_eq!(
        effective.runtime.kv_cache.disk.codec,
        mesh_llm_config::KvDiskCodec::Native
    );
}

/// A staged `runtime.kv_cache.disk` change splits across restart scopes. The
/// `process restart`-scoped `mode`, `directory` and `codec` a load reads (the
/// codec through the Skippy adapter, which builds the stage's prefix cache)
/// keep the startup values until the process restarts, while the dynamically
/// applied `budget_mib` and `minimum_free_mib` take the committed values.
#[tokio::test]
async fn effective_model_load_config_keeps_process_restart_kv_disk_settings() {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("test node should start");
    let startup = startup_config();

    let mut committed = applied_models_config(2048);
    let committed_disk = &mut committed.runtime.kv_cache.disk;
    committed_disk.mode = Some(mesh_llm_config::KvDiskTierMode::Auto);
    committed_disk.directory = Some(PathBuf::from("/committed/kv-cache"));
    committed_disk.codec = mesh_llm_config::KvDiskCodec::CacheGen;
    committed_disk.budget_mib = Some(4096);
    committed_disk.minimum_free_mib = Some(2048);
    node.set_applied_config_for_test(committed).await;

    let options = runtime_options_for_test(&["mesh-llm"]);
    let effective = effective_model_load_config(&node, &options, &startup).await;
    let disk = &effective.runtime.kv_cache.disk;

    assert_eq!(disk.mode, Some(mesh_llm_config::KvDiskTierMode::Fixed));
    assert_eq!(disk.directory, Some(PathBuf::from("/startup/kv-cache")));
    assert_eq!(disk.codec, mesh_llm_config::KvDiskCodec::Native);
    assert_eq!(disk.budget_mib, Some(4096));
    assert_eq!(disk.minimum_free_mib, Some(2048));
}
