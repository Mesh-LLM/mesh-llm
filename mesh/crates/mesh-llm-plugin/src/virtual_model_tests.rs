use super::*;
use serde_json::json;

#[test]
fn legacy_host_inference_defaults_to_concrete_only() {
    let request: HostInferenceRequest = serde_json::from_value(json!({
        "model_id": "worker",
        "request": {"messages": []}
    }))
    .unwrap();
    assert!(!request.single_model_only);
    assert!(request.target_node_id.is_none());
    assert!(request.timeout_ms.is_none());
}

#[test]
fn single_model_directive_round_trips_without_losing_placement() {
    let value = json!({
        "model_id": "mesh",
        "single_model_only": true,
        "target_node_id": "physical-worker",
        "request": {"messages": []},
        "timeout_ms": 1500
    });
    let request: HostInferenceRequest = serde_json::from_value(value.clone()).unwrap();
    assert!(request.single_model_only);
    assert_eq!(serde_json::to_value(request).unwrap(), value);
}

#[test]
fn legacy_candidate_snapshot_defaults_specialties_and_system_one() {
    let candidate: VirtualModelCandidate = serde_json::from_value(json!({
        "model_id": "worker"
    }))
    .unwrap();
    assert!(!candidate.supports_system_one);
    assert!(candidate.specialties.is_empty());
}

#[test]
fn candidate_specialties_and_host_decision_request_round_trip() {
    let candidate_json = json!({
        "model_id": "medgemma",
        "target_node_id": "node-1",
        "parameter_count_b": 26.0,
        "deprioritized": false,
        "supports_tools": true,
        "supports_vision": false,
        "supports_audio": false,
        "supports_system_one": true,
        "specialties": [{
            "domain": "medical",
            "scope": "clinical",
            "description": "Clinical reasoning"
        }]
    });
    let candidate: VirtualModelCandidate = serde_json::from_value(candidate_json.clone()).unwrap();
    assert!(candidate.supports_system_one);
    assert_eq!(candidate.specialties.len(), 1);
    assert_eq!(candidate.specialties[0].domain, "medical");
    assert_eq!(serde_json::to_value(candidate).unwrap(), candidate_json);

    let decision_json = json!({
        "model_id": "mesh",
        "request": {
            "input": "prompt",
            "questions": []
        },
        "timeout_ms": 5000
    });
    let decision: HostDecisionRequest = serde_json::from_value(decision_json.clone()).unwrap();
    assert_eq!(decision.model_id.as_deref(), Some("mesh"));
    assert_eq!(serde_json::to_value(decision).unwrap(), decision_json);
}
