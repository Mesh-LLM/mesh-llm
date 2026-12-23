use serde::Deserialize;

#[derive(Debug, Default, Deserialize)]
pub(super) struct RequestMetadata {
    #[serde(default)]
    pub(super) model: Option<String>,
    #[serde(default)]
    pub(super) stream: Option<bool>,
    #[serde(default)]
    pub(super) max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub(super) max_tokens: Option<u32>,
    #[serde(default)]
    pub(super) max_output_tokens: Option<u32>,
    #[serde(default)]
    pub(super) n_predict: Option<u32>,
    #[serde(default)]
    pub(super) expected_identity: Option<RequestExpectedIdentity>,
}

#[derive(Debug, Default, Deserialize)]
pub(super) struct RequestExpectedIdentity {
    #[serde(default)]
    pub(super) model_id: Option<String>,
}

/// Recover independent routing observations without changing the forwarded body.
pub(super) fn recover_request_metadata(body: &[u8]) -> Option<RequestMetadata> {
    let value: serde_json::Value = serde_json::from_slice(body).ok()?;
    let fields = value.as_object()?;
    let limit = |name: &str| {
        fields
            .get(name)
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
    };
    Some(RequestMetadata {
        model: fields
            .get("model")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned),
        stream: fields.get("stream").and_then(serde_json::Value::as_bool),
        max_completion_tokens: limit("max_completion_tokens"),
        max_tokens: limit("max_tokens"),
        max_output_tokens: limit("max_output_tokens"),
        n_predict: limit("n_predict"),
        expected_identity: fields
            .get("expected_identity")
            .and_then(|value| serde_json::from_value(value.clone()).ok()),
    })
}

pub(super) fn completion_tokens_from_metadata(metadata: Option<&RequestMetadata>) -> Option<u32> {
    metadata.and_then(|value| {
        value
            .max_completion_tokens
            .or(value.max_tokens)
            .or(value.max_output_tokens)
            .or(value.n_predict)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_keeps_independent_fields_and_limit_precedence() {
        let raw = br#"{"model":"requested-model","stream":true,"max_completion_tokens":32,"max_tokens":16,"n_predict":-1,"expected_identity":{"model_id":"expected-model"}}"#;
        assert!(serde_json::from_slice::<RequestMetadata>(raw).is_err());
        let value = recover_request_metadata(raw).unwrap();
        assert_eq!(value.model.as_deref(), Some("requested-model"));
        assert_eq!(value.stream, Some(true));
        assert_eq!(completion_tokens_from_metadata(Some(&value)), Some(32));
        assert_eq!(
            value.expected_identity.unwrap().model_id.as_deref(),
            Some("expected-model")
        );
    }

    #[test]
    fn recovery_does_not_invent_values_for_malformed_fields() {
        let raw = br#"{"model":7,"stream":"true","max_completion_tokens":-1,"max_tokens":4294967296,"max_output_tokens":"16","n_predict":1.5,"expected_identity":false}"#;
        let value = recover_request_metadata(raw).unwrap();
        assert!(value.model.is_none());
        assert!(value.stream.is_none());
        assert!(completion_tokens_from_metadata(Some(&value)).is_none());
        assert!(value.expected_identity.is_none());
        for raw in [b"not json".as_slice(), b"[]", b"null", b"true"] {
            assert!(recover_request_metadata(raw).is_none());
        }
    }

    #[test]
    fn healthy_typed_metadata_keeps_all_existing_fields() {
        let value: RequestMetadata = serde_json::from_str(
            r#"{"model":"requested-model","stream":false,"max_completion_tokens":32,"max_tokens":16,"max_output_tokens":8,"n_predict":4,"expected_identity":{"model_id":"expected-model"}}"#,
        )
        .unwrap();
        assert_eq!(value.model.as_deref(), Some("requested-model"));
        assert_eq!(value.stream, Some(false));
        assert_eq!(value.max_completion_tokens, Some(32));
        assert_eq!(value.max_tokens, Some(16));
        assert_eq!(value.max_output_tokens, Some(8));
        assert_eq!(value.n_predict, Some(4));
        assert_eq!(
            value.expected_identity.unwrap().model_id.as_deref(),
            Some("expected-model")
        );
    }
}
