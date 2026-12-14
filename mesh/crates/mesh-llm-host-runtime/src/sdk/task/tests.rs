use super::*;
use async_trait::async_trait;
use serde_json::{Value, json};
use skippy_inference_api::generation::{
    GenerationEventStream, GenerationRequest, GenerationResponse,
};
use skippy_inference_api::{
    InferenceBackend, InferenceError, InferenceRequestContext, InferenceResult, ModelObject,
    SystemOneAnswer, SystemOneRequest, SystemOneResponse, SystemOneUsage,
};

fn decision_schema() -> Value {
    json!({
        "type": "object",
        "required": ["allow", "risk", "reason"],
        "additionalProperties": false,
        "properties": {
            "allow": {"type": "boolean", "description": "Whether the action may proceed."},
            "risk": {"type": "string", "enum": ["low", "medium", "high"]},
            "reason": {"type": "string", "oneOf": [{"const": "policy"}, {"const": "safety"}]},
            "retries": {"type": "integer", "minimum": 0, "maximum": 3},
            "nested": {
                "type": "object",
                "required": ["confirm"],
                "properties": {"confirm": {"type": "boolean"}}
            }
        }
    })
}

/// A backend that answers the compiled decision questions by script.
struct DecisionBackend {
    answers: Vec<(String, SystemOneAnswer)>,
    questions: std::sync::Mutex<Option<SystemOneRequest>>,
}

impl DecisionBackend {
    fn answering(answers: Vec<(&str, SystemOneAnswer)>) -> Self {
        Self {
            answers: answers
                .into_iter()
                .map(|(key, answer)| (key.to_string(), answer))
                .collect(),
            questions: std::sync::Mutex::new(None),
        }
    }
}

#[async_trait]
impl InferenceBackend for DecisionBackend {
    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        Ok(vec![ModelObject::new("decider")])
    }

    async fn chat_completion(&self, _: GenerationRequest) -> InferenceResult<GenerationResponse> {
        Err(InferenceError::unsupported("decisions only"))
    }

    async fn chat_completion_stream(
        &self,
        _: GenerationRequest,
        _: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        Err(InferenceError::unsupported("decisions only"))
    }

    async fn system_one(&self, request: SystemOneRequest) -> InferenceResult<SystemOneResponse> {
        *self.questions.lock().unwrap() = Some(request.clone());
        Ok(SystemOneResponse {
            model: request.model,
            answers: self.answers.iter().cloned().collect(),
            usage: SystemOneUsage {
                input_tokens: 1,
                output_tokens: 1,
                cached_tokens: 0,
            },
            readouts: Default::default(),
            readout_usage: None,
        })
    }
}

fn decision(backend: &DecisionBackend, schema: Value) -> anyhow::Result<TaskResponse> {
    let decision = super::decide::Decision {
        model: "decider",
        input: "the action is a refund",
        schema: &schema,
        steps: None,
        samples: None,
        think: None,
    };
    futures_util::FutureExt::now_or_never(decision.run(backend, InferenceRequestContext::new()))
        .expect("a scripted backend resolves immediately")
}

#[test]
fn a_typed_request_carries_bytes_and_survives_json() {
    let request = TaskRequest::Ocr {
        document: TaskUpload::new(vec![1, 2, 3])
            .filename("scan.pdf")
            .content_type("application/pdf"),
        pages: Some("1-10".into()),
        max_pages: None,
    };
    let encoded = serde_json::to_value(&request).unwrap();
    assert_eq!(encoded["task"], "ocr");
    assert_eq!(encoded["document"]["bytes"], "AQID");
    assert_eq!(encoded["document"]["filename"], "scan.pdf");
    let restored: TaskRequest = serde_json::from_value(encoded).unwrap();
    assert_eq!(restored, request);
    assert_eq!(restored.operation(), TaskOperation::Ocr);
}

#[test]
fn a_request_rejects_fields_a_provider_cannot_satisfy() {
    let empty = TaskRequest::Transcribe {
        audio: TaskUpload::default(),
        language: None,
    };
    assert_eq!(
        empty.validate().unwrap_err().kind,
        TaskErrorKind::InvalidRequest
    );
    let both = TaskRequest::Ocr {
        document: TaskUpload::new(vec![0]),
        pages: Some("1-2".into()),
        max_pages: Some(2),
    };
    let error = both.validate().unwrap_err();
    assert!(error.message.contains("use one or the other"));
    let free_text = TaskRequest::Decide {
        input: "context".into(),
        schema: json!({"type": "object", "properties": {"note": {"type": "string"}}}),
        steps: None,
        samples: None,
        think: None,
    };
    assert!(
        free_text
            .validate()
            .unwrap_err()
            .message
            .contains("free text")
    );
    assert!(
        TaskRequest::Embed {
            input: vec!["a".into()]
        }
        .validate()
        .is_ok()
    );
}

#[test]
fn operations_name_one_catalog_entry_and_one_route_each() {
    let mut names = std::collections::BTreeSet::new();
    let mut paths = std::collections::BTreeSet::new();
    for operation in TaskOperation::ALL {
        assert!(names.insert(operation.operation_name()));
        assert!(paths.insert(operation.request_path()));
    }
    assert_eq!(TaskOperation::Embed.operation_name(), "embedding");
    assert_eq!(TaskOperation::Decide.operation_name(), "system_one");
    assert_eq!(TaskOperation::Ocr.request_path(), "/v1/documents/ocr");
}

#[test]
fn the_subset_accepts_the_numbers_it_can_ask() {
    for schema in [
        json!({"type": "object", "properties": {"a": {"type": "boolean"}}}),
        json!({"type": "object", "properties": {"a": {"enum": ["x", "y"]}}}),
        json!({"type": "object", "properties": {"a": {"type": "integer", "minimum": 0, "maximum": 3}}}),
        json!({"type": "object", "properties": {"a": {"type": "number", "enum": [1, 2]}}}),
        json!({"type": "object", "properties": {"a": {"type": "boolean", "enum": [true, false]}}}),
    ] {
        assert!(schema::compile(&schema).is_ok(), "{schema}");
    }
    for schema in [
        json!({"type": "object", "properties": {"a": {"type": "string"}}}),
        json!({"type": "object", "properties": {"a": {"type": "number", "minimum": 0, "maximum": 1}}}),
        json!({"type": "object", "properties": {"a": {"type": "integer"}}}),
        json!({"type": "object", "properties": {}}),
        json!({"$ref": "#/definitions/a"}),
    ] {
        assert!(schema::compile(&schema).is_err(), "{schema}");
    }
}

#[test]
fn validation_holds_the_schema_a_backend_was_asked_for() {
    let schema = decision_schema();
    let conforming = json!({
        "allow": true,
        "risk": "low",
        "reason": "policy",
        "retries": 2,
        "nested": {"confirm": false}
    });
    assert!(schema::validate(&schema, &conforming).is_ok());
    for (label, value) in [
        ("missing", json!({"allow": true, "risk": "low"})),
        (
            "enum",
            json!({"allow": true, "risk": "extreme", "reason": "policy"}),
        ),
        (
            "range",
            json!({"allow": true, "risk": "low", "reason": "policy", "retries": 9}),
        ),
        (
            "type",
            json!({"allow": "yes", "risk": "low", "reason": "policy"}),
        ),
        (
            "extra",
            json!({"allow": true, "risk": "low", "reason": "policy", "other": 1}),
        ),
    ] {
        assert!(
            schema::validate(&schema, &value).is_err(),
            "{label} must be rejected"
        );
    }
}

#[test]
fn a_decision_assembles_one_value_from_its_leaf_answers() {
    let backend = DecisionBackend::answering(vec![
        ("question_0", SystemOneAnswer::Noul { noul: 0.91 }),
        ("question_1", SystemOneAnswer::Noul { noul: 0.2 }),
        (
            "question_2",
            SystemOneAnswer::Choice {
                choice: "policy".into(),
                probabilities: [("policy".to_string(), 0.7)].into_iter().collect(),
                confidence: 0.7,
            },
        ),
        (
            "question_3",
            SystemOneAnswer::Score {
                score: 2.0,
                legend: [("2".to_string(), Value::String("2".into()))]
                    .into_iter()
                    .collect(),
                probabilities: [("2".to_string(), 0.6)].into_iter().collect(),
                confidence: 0.6,
            },
        ),
        (
            "question_4",
            SystemOneAnswer::Choice {
                choice: "low".into(),
                probabilities: [("low".to_string(), 0.8), ("medium".to_string(), 0.2)]
                    .into_iter()
                    .collect(),
                confidence: 0.8,
            },
        ),
    ]);
    let response = decision(&backend, decision_schema()).unwrap();
    let TaskResponse::Decide {
        value,
        confidence,
        probabilities,
    } = response
    else {
        panic!("expected a decision response");
    };
    assert_eq!(value["allow"], json!(true));
    assert_eq!(value["risk"], json!("low"));
    assert_eq!(value["reason"], json!("policy"));
    assert_eq!(value["retries"], json!(2));
    assert_eq!(value["nested"]["confirm"], json!(false));
    assert!(confidence.is_some_and(|confidence| (confidence - 0.6).abs() < 1e-6));
    assert_eq!(probabilities.get("allow"), Some(&0.91_f32));
    assert_eq!(probabilities.get("nested.confirm"), Some(&0.8_f32));

    let asked = backend.questions.lock().unwrap().clone().unwrap();
    assert_eq!(asked.model, "decider");
    assert_eq!(asked.questions.len(), 5);
    assert_eq!(
        asked.state,
        skippy_inference_api::SystemOneJson::from("the action is a refund")
    );
}

#[test]
fn a_decision_that_breaks_its_schema_is_a_typed_violation() {
    let backend = DecisionBackend::answering(vec![(
        "question_0",
        SystemOneAnswer::Choice {
            choice: "unexpected".into(),
            probabilities: [("unexpected".to_string(), 1.0)].into_iter().collect(),
            confidence: 1.0,
        },
    )]);
    let error = decision(
        &backend,
        json!({"type": "object", "properties": {"risk": {"enum": ["low"]}}}),
    )
    .unwrap_err();
    let error = error.downcast::<TaskError>().unwrap();
    assert_eq!(error.kind, TaskErrorKind::Backend);
    assert!(error.message.contains("not one of"));
}

#[test]
fn a_backend_error_is_reported_as_a_backend_failure() {
    let error = TaskError::from_anyhow(anyhow::anyhow!("provider exploded"));
    assert_eq!(error.kind, TaskErrorKind::Backend);
    assert!(error.message.contains("provider exploded"));
    let typed = TaskError::capacity("no room");
    let recovered = TaskError::from_anyhow(anyhow::Error::new(typed.clone()));
    assert_eq!(recovered, typed);
}

#[test]
fn an_unsupported_operation_names_the_model_and_its_operations() {
    let error = TaskError::unsupported_operation(
        "ggml-org/gemma",
        TaskOperation::Ocr,
        vec!["chat".to_string(), "completions".to_string()],
    );
    assert_eq!(error.kind, TaskErrorKind::Unsupported);
    assert_eq!(error.model.as_deref(), Some("ggml-org/gemma"));
    assert_eq!(error.operations, vec!["chat", "completions"]);
    assert!(error.message.contains("chat, completions"));
}
