use super::*;
use crate::plugin::{BridgeFuture, PluginManager, PluginRpcBridge, RpcResult};
use serial_test::serial;
use std::collections::BTreeMap;
use std::sync::Arc;

const DRAIN: DrainWindow = DrainWindow {
    default_secs: 30,
    max_secs: 600,
};

struct NoRpc;

impl PluginRpcBridge for NoRpc {
    fn handle_request(
        &self,
        _: String,
        _: String,
        _: String,
    ) -> BridgeFuture<Result<RpcResult, proto::ErrorResponse>> {
        Box::pin(async { unreachable!("runtime control needs no plugin RPC") })
    }

    fn handle_notification(&self, _: String, _: String, _: String) -> BridgeFuture<()> {
        Box::pin(async {})
    }
}

/// A manager holding one plugin whose manifest declares `runtime_control.v1`.
async fn declaring_plugin_manager() -> PluginManager {
    let manager = PluginManager::for_test_bridge(&["operator"], Arc::new(NoRpc));
    manager
        .set_test_manifests(BTreeMap::from([(
            "operator".to_string(),
            mesh_llm_plugin::plugin_manifest![mesh_llm_plugin::capability(
                mesh_llm_plugin::host_capabilities::RUNTIME_CONTROL
            )],
        )]))
        .await;
    manager
}

async fn node_with(manager: Option<PluginManager>) -> anyhow::Result<crate::mesh::Node> {
    let node = crate::mesh::Node::new_for_tests(crate::mesh::NodeRole::Worker).await?;
    if let Some(manager) = manager {
        node.set_plugin_manager(manager).await;
    }
    Ok(node)
}

fn read_config_request() -> proto::RuntimeControlRequest {
    proto::RuntimeControlRequest {
        operation: Some(proto::runtime_control_request::Operation::ReadConfig(
            proto::ReadRuntimeConfigRequest::default(),
        )),
    }
}

#[tokio::test]
#[serial]
async fn node_status_is_local_and_requires_the_declared_capability() -> anyhow::Result<()> {
    let node = node_with(Some(declaring_plugin_manager().await)).await?;
    node.set_serving_models(vec!["demo".into()]).await;
    let request = proto::RuntimeControlRequest {
        operation: Some(proto::runtime_control_request::Operation::NodeStatus(
            proto::ReadNodeStatusRequest::default(),
        )),
    };
    assert!(
        handle_request(&node, "other", 0, request.clone())
            .await
            .is_err()
    );
    let answer = handle_request(&node, "operator", 0, request).await.unwrap();
    assert_eq!(answer.status, 200);
    let sample: serde_json::Value = serde_json::from_str(&answer.body_json)?;
    assert_eq!(sample["node_id"], hex::encode(node.id().as_bytes()));
    assert_eq!(sample["role"], "worker");
    assert_eq!(sample["serving_models"][0], "demo");
    assert!(sample.get("config").is_none());
    node.close_endpoint().await;
    Ok(())
}

fn assert_invalid_params(error: proto::ErrorResponse, expected: &str) {
    assert_eq!(error.code, rmcp::model::ErrorCode::INVALID_PARAMS.0);
    assert!(
        error.message.contains(expected),
        "`{}` does not mention `{expected}`",
        error.message
    );
}

/// The next recorded `runtime_control_operation` audit, skipping other
/// codes that concurrent tests in this binary may record.
async fn next_runtime_control_audit(
    audits: &mut tokio::sync::mpsc::UnboundedReceiver<crate::logging::OperationalAuditRecord>,
) -> crate::logging::OperationalAuditRecord {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        let record = tokio::time::timeout_at(deadline.into(), audits.recv())
            .await
            .expect("the operation recorded a runtime control audit in time")
            .expect("the capture channel stays open");
        if record.code() == "runtime_control_operation" {
            return record;
        }
    }
}

#[tokio::test]
#[serial]
async fn every_handled_operation_records_a_runtime_control_audit() -> anyhow::Result<()> {
    let (mut audits, _capture) = crate::mesh::capture_mesh_operational_audits();
    let node = node_with(Some(declaring_plugin_manager().await)).await?;
    let response = handle_request(&node, "operator", 0, read_config_request())
        .await
        .expect("a declaring plugin is allowed through the gate");
    assert_eq!(response.status, 200);

    let record = next_runtime_control_audit(&mut audits).await;
    assert_eq!(record.source(), "mesh");
    assert_eq!(record.code(), "runtime_control_operation");
    let fields = record
        .context()
        .expect("the audit carries context")
        .fields();
    assert_eq!(fields["subject_kind"], "plugin");
    assert_eq!(fields["subject_id"], "operator");
    assert_eq!(fields["operation_id"], "read_config");
    assert_eq!(fields["outcome"], "accepted");
    assert!(fields.get("duration_ms").is_some(), "{fields:?}");
    Ok(())
}

#[tokio::test]
#[serial]
async fn a_refused_operation_records_its_reason() -> anyhow::Result<()> {
    let (mut audits, _capture) = crate::mesh::capture_mesh_operational_audits();
    // No plugin manager at all: nothing can have declared the capability.
    let node = node_with(None).await?;
    let error = handle_request(&node, "operator", 0, read_config_request())
        .await
        .expect_err("runtime control must be refused");
    assert_invalid_params(error, "runtime_control.v1");

    let record = next_runtime_control_audit(&mut audits).await;
    assert_eq!(record.code(), "runtime_control_operation");
    let fields = record
        .context()
        .expect("the audit carries context")
        .fields();
    assert_eq!(fields["subject_kind"], "plugin");
    assert_eq!(fields["subject_id"], "operator");
    assert_eq!(fields["operation_id"], "read_config");
    assert_eq!(fields["outcome"], "refused");
    assert_eq!(fields["reason_code"], "capability_not_declared");
    Ok(())
}

#[test]
fn operation_statuses_map_onto_the_audit_refusal_vocabulary() {
    assert_eq!(
        classify_status("apply_config", 200),
        RuntimeControlOperation::Accepted
    );
    assert_eq!(
        classify_status("apply_config", 409),
        RuntimeControlOperation::Refused(RuntimeControlRefusalReason::RevisionConflict)
    );
    assert_eq!(
        classify_status("kv_cache", 409),
        RuntimeControlOperation::Refused(RuntimeControlRefusalReason::Unavailable)
    );
    assert_eq!(
        classify_status("apply_config", 422),
        RuntimeControlOperation::Refused(RuntimeControlRefusalReason::InvalidConfiguration)
    );
    assert_eq!(
        classify_status("apply_config", 500),
        RuntimeControlOperation::Refused(RuntimeControlRefusalReason::ServerError)
    );
    assert_eq!(
        classify_status("apply_config", 503),
        RuntimeControlOperation::Refused(RuntimeControlRefusalReason::Unavailable)
    );
    assert_eq!(
        classify_status("apply_config", 400),
        RuntimeControlOperation::Refused(RuntimeControlRefusalReason::BadRequest)
    );
}

#[tokio::test]
#[serial]
async fn applying_an_embedded_configuration_updates_live_private_nodes() -> anyhow::Result<()> {
    let node = node_with(Some(declaring_plugin_manager().await)).await?;
    *node.config_state.lock().await =
        crate::runtime::config_state::ConfigState::in_memory(MeshConfig::default());
    let peer = iroh::SecretKey::from_bytes(&[23; 32]).public();
    assert!(!node.private_nodes.contains(&peer));
    let mut config = MeshConfig::default();
    config.private.nodes.push(hex::encode(peer.as_bytes()));
    let request = proto::RuntimeControlRequest {
        operation: Some(proto::runtime_control_request::Operation::ApplyConfig(
            proto::ApplyRuntimeConfigRequest {
                config_json: serde_json::to_string(&config)?,
                expected_revision: 0,
                ..Default::default()
            },
        )),
    };
    let response = handle_request(&node, "operator", 0, request)
        .await
        .map_err(|error| anyhow::anyhow!(error.message))?;
    assert_eq!(response.status, 200, "{}", response.body_json);
    assert!(node.private_nodes.contains(&peer));
    assert!(node.config_state.lock().await.is_in_memory());
    node.endpoint.close().await;
    Ok(())
}

#[tokio::test]
#[serial]
async fn runtime_control_is_refused_without_a_declaring_plugin() -> anyhow::Result<()> {
    // No plugin manager at all: nothing can have declared the capability.
    let node = node_with(None).await?;
    let error = handle_request(&node, "operator", 0, read_config_request())
        .await
        .expect_err("runtime control must be refused");
    assert_invalid_params(error, "runtime_control.v1");

    // A running manager with no such plugin is refused the same way.
    let node = node_with(Some(PluginManager::for_test_summaries(Vec::new()))).await?;
    let error = handle_request(&node, "operator", 0, read_config_request())
        .await
        .expect_err("runtime control must be refused");
    assert_invalid_params(error, "runtime_control.v1");

    // The test bridge's initialized generation is zero. A queued request from
    // another generation cannot use its capability, even under the same name.
    let node = node_with(Some(declaring_plugin_manager().await)).await?;
    let stale = handle_request(&node, "operator", 1, read_config_request())
        .await
        .unwrap_err();
    assert_invalid_params(stale, "no longer current");
    let response = handle_request(&node, "operator", 0, read_config_request())
        .await
        .expect("a declaring plugin is allowed through the gate");
    assert_eq!(response.status, 200);
    Ok(())
}

#[tokio::test]
#[serial]
async fn read_config_redacts_telemetry_headers() -> anyhow::Result<()> {
    let node = node_with(Some(declaring_plugin_manager().await)).await?;
    let directory = tempfile::tempdir()?;
    let config_path = directory.path().join("config.toml");
    std::fs::write(
        &config_path,
        "[telemetry]\nheaders = { Authorization = \"Bearer sk-live-secret\" }\n",
    )?;
    let mut node = node;
    node.config_state = Arc::new(tokio::sync::Mutex::new(
        crate::runtime::config_state::ConfigState::load(&config_path)?,
    ));

    let response = handle_request(&node, "operator", 0, read_config_request())
        .await
        .expect("the declaring plugin may read the config");

    assert_eq!(response.status, 200);
    assert!(
        !response.body_json.contains("sk-live-secret"),
        "the snapshot leaked the telemetry credential: {}",
        response.body_json
    );
    let body: serde_json::Value = serde_json::from_str(&response.body_json)?;
    let scan = inventory_response(
        crate::runtime_data::InventoryScanOutcome {
            disposition: InventoryScanDisposition::Coalesced,
            snapshot: Default::default(),
        },
        config_snapshot(&node).await,
    );
    let inventory: serde_json::Value = serde_json::from_str(&scan.body_json)?;
    assert_eq!(inventory["disposition"], "coalesced");
    assert_eq!(inventory["entries"], serde_json::json!([]));
    assert_eq!(inventory["snapshot"], body);
    assert_eq!(body["revision"], 0);
    assert_eq!(
        body["config"]["telemetry"]["headers"]["Authorization"],
        crate::protocol::config_redaction::REDACTED_TELEMETRY_HEADER_VALUE
    );
    Ok(())
}

#[tokio::test]
#[serial]
async fn apply_config_with_a_stale_revision_reports_the_current_revision() -> anyhow::Result<()> {
    let node = node_with(Some(declaring_plugin_manager().await)).await?;
    let config_json = {
        let state = node.config_state.lock().await;
        serde_json::to_string(state.config())?
    };

    let response = handle_request(
        &node,
        "operator",
        0,
        proto::RuntimeControlRequest {
            operation: Some(proto::runtime_control_request::Operation::ApplyConfig(
                proto::ApplyRuntimeConfigRequest {
                    config_json,
                    expected_revision: 7,
                    plugin_command_approvals_json: String::new(),
                },
            )),
        },
    )
    .await
    .expect("the declaring plugin may apply the config");

    assert_eq!(response.status, 409);
    let body: serde_json::Value = serde_json::from_str(&response.body_json)?;
    assert_eq!(body["error"], "runtime configuration revision changed");
    assert_eq!(body["current_revision"], 0);
    assert_eq!(node.config_state.lock().await.revision(), 0);
    Ok(())
}

#[tokio::test]
async fn kv_cache_operations_must_name_a_known_operation() -> anyhow::Result<()> {
    for operation in [
        proto::kv_cache_control_request::Operation::KvCacheOperationUnspecified as i32,
        99,
    ] {
        let response = kv_cache_operation(proto::KvCacheControlRequest {
            operation,
            params_json: String::new(),
        })
        .await;
        assert_eq!(
            response.status, 400,
            "operation {operation} must be a client error"
        );
        let body: serde_json::Value = serde_json::from_str(&response.body_json)?;
        assert_eq!(body["error"], "Invalid KV cache operation");
    }
    Ok(())
}

/// Mirrors the retired `POST /api/runtime/model-intents` body contract: an
/// unknown field, a missing target, or an out-of-range drain is a 400.
fn intent_rejection(intent_json: &str) -> String {
    let Ok(request) = serde_json::from_str::<IntentRequest>(intent_json) else {
        return "Invalid model intent".to_string();
    };
    match model_intent(request, "intent-1".to_string(), DRAIN) {
        Ok(_) => panic!("expected `{intent_json}` to be rejected"),
        Err(message) => message.to_string(),
    }
}

#[test]
fn model_intents_reject_ambiguous_or_invalid_targets() {
    for (intent_json, expected) in [
        (r#"{"action":"load","model":""}"#, "model must not be empty"),
        (
            r#"{"action":"ensure","instance_id":"runtime-2"}"#,
            "Invalid model intent",
        ),
        (
            r#"{"action":"unload","model":"model/test","instance_id":"runtime-2"}"#,
            "one model or instance_id",
        ),
        (r#"{"action":"drain"}"#, "one model or instance_id"),
        (
            r#"{"action":"drain","model":"model/test","drain_timeout_secs":0}"#,
            "outside the configured range",
        ),
        (
            r#"{"action":"unload","model":"model/test","profile":"low-ctx"}"#,
            "Invalid model intent",
        ),
        (
            r#"{"action":"load","endpoint":"unused","model":"model/test"}"#,
            "Invalid model intent",
        ),
        (
            r#"{"action":"load","model":"model/test","ctx_size":0}"#,
            "'ctx_size' must be a positive integer number of tokens",
        ),
        (
            r#"{"action":"load","model":"model/test","parallel":0}"#,
            "'parallel' must be a positive integer number of lanes",
        ),
    ] {
        let rejection = intent_rejection(intent_json);
        assert!(
            rejection.contains(expected),
            "`{intent_json}` produced `{rejection}`, expected `{expected}`"
        );
    }
}

#[test]
fn model_intents_accept_the_documented_shapes() {
    for intent_json in [
        r#"{"action":"load","model":"org/model","profile":"low-ctx"}"#,
        r#"{"action":"load","model":"org/model","ctx_size":8192,"parallel":1}"#,
        r#"{"action":"ensure","model":"org/model"}"#,
        r#"{"action":"unload","model":"model/test"}"#,
        r#"{"action":"unload","instance_id":"runtime-2"}"#,
        r#"{"action":"drain","model":"model/test","drain_timeout_secs":60}"#,
    ] {
        let request = serde_json::from_str::<IntentRequest>(intent_json).expect(intent_json);
        model_intent(request, "intent-1".to_string(), DRAIN).expect(intent_json);
    }
}

#[tokio::test]
#[serial]
async fn missing_config_at_the_same_revision_reports_a_disk_conflict() -> anyhow::Result<()> {
    let node = node_with(Some(declaring_plugin_manager().await)).await?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("config.toml");
    std::fs::write(&path, "[gpu]\nparallel = 2\n")?;
    node.replace_config_state_for_test(&path).await?;
    std::fs::remove_file(&path)?;

    let response = apply_config(
        &node,
        proto::ApplyRuntimeConfigRequest {
            config_json: serde_json::to_string(&MeshConfig::default())?,
            expected_revision: 0,
            ..Default::default()
        },
    )
    .await;
    assert_eq!(response.status, 409, "{}", response.body_json);
    let body: serde_json::Value = serde_json::from_str(&response.body_json)?;
    assert_eq!(body["current_revision"], 0);
    let message = body["error"].as_str().unwrap();
    assert!(message.contains("changed on disk"));
    assert!(message.contains("restore it if missing"));
    assert!(!path.try_exists()?);
    Ok(())
}
