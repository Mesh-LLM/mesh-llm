use super::{MeshModelQuery, collect, lookup, query_models};
use anyhow::{Context, Result, bail, ensure};
use mesh_llm_types::models::discovery::query::validate_id;
use std::collections::BTreeMap;

/// Produce Mesh discovery responses on either inference ingress without doing
/// any transport I/O or crossing into the management console.
pub(crate) async fn http_response(
    node: &crate::mesh::Node,
    method: &str,
    path: &str,
) -> Option<(u16, serde_json::Value)> {
    let (path, raw_query) = path.split_once('?').unwrap_or((path, ""));
    if !matches!(path, "/mesh/v1/models" | "/mesh/v1/models/lookup") {
        return None;
    }
    if method != "GET" {
        return Some(error(405, "method not allowed"));
    }
    let params = match parse_params(raw_query) {
        Ok(params) => params,
        Err(err) => return Some(error(400, &err.to_string())),
    };
    let models = match collect(node).await {
        Ok(models) => models,
        Err(err) => {
            tracing::warn!(%err, "mesh model discovery failed");
            return Some(error(503, "model discovery unavailable"));
        }
    };
    if path.ends_with("/lookup") {
        if params.len() != 1 || !params.contains_key("id") {
            return Some(error(400, "lookup requires only id"));
        }
        let id = &params["id"];
        if let Err(err) = validate_id(id) {
            return Some(error(400, &err.to_string()));
        }
        return Some(match lookup(models, id) {
            Ok(model) => (200, serde_json::json!(model)),
            Err(_) => error(404, "model not found"),
        });
    }
    Some(
        match parse_query(params).and_then(|query| query_models(models, query)) {
            Ok(page) => (200, serde_json::json!(page)),
            Err(err) => error(400, &err.to_string()),
        },
    )
}

pub(crate) fn parse_params(raw: &str) -> Result<BTreeMap<String, String>> {
    ensure!(raw.len() <= 8192, "query is too long");
    let bytes = raw.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut offset = 0;
    while offset < bytes.len() {
        if bytes[offset] == b'%' {
            let pair = bytes
                .get(offset + 1..offset + 3)
                .context("invalid percent encoding")?;
            ensure!(
                pair.iter().all(u8::is_ascii_hexdigit),
                "invalid percent encoding"
            );
            let pair = std::str::from_utf8(pair).context("invalid percent encoding")?;
            decoded.push(u8::from_str_radix(pair, 16).context("invalid percent encoding")?);
            offset += 3;
        } else {
            decoded.push(bytes[offset]);
            offset += 1;
        }
    }
    // form_urlencoded otherwise substitutes U+FFFD for malformed UTF-8,
    // potentially turning an invalid lookup into another model's exact ID.
    std::str::from_utf8(&decoded).context("invalid UTF-8 in query")?;
    let mut params = BTreeMap::new();
    for (name, value) in url::form_urlencoded::parse(bytes) {
        ensure!(
            !params.contains_key(name.as_ref()),
            "duplicate query parameter"
        );
        params.insert(name.into_owned(), value.into_owned());
    }
    Ok(params)
}

fn parse_query(params: BTreeMap<String, String>) -> Result<MeshModelQuery> {
    let mut values = serde_json::Map::new();
    for (name, value) in params {
        let value = match name.as_str() {
            "workload_class" => {
                ensure!(
                    matches!(
                        value.as_str(),
                        "causal_generation"
                            | "embedding"
                            | "rerank"
                            | "encoder_decoder"
                            | "speech_synthesis"
                            | "decision"
                            | "speech_recognition"
                            | "document_ocr"
                            | "image_text_similarity"
                            | "depth_estimation"
                            | "image_classification"
                            | "transcription"
                            | "unknown"
                    ),
                    "invalid workload_class"
                );
                serde_json::Value::String(value)
            }
            "kind" => {
                ensure!(
                    matches!(value.as_str(), "llm" | "model" | "virtual"),
                    "invalid kind"
                );
                serde_json::Value::String(value)
            }
            "available" => {
                serde_json::Value::Bool(value.parse().context("available must be true or false")?)
            }
            "limit" => serde_json::json!(value.parse::<usize>().context("invalid limit")?),
            "cursor" => serde_json::Value::String(value),
            _ => bail!("unknown query parameter"),
        };
        values.insert(name, value);
    }
    serde_json::from_value(serde_json::Value::Object(values)).context("invalid model query")
}

fn error(status: u16, message: &str) -> (u16, serde_json::Value) {
    (status, serde_json::json!({"error": {"message": message}}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_decodes_reserved_characters_once_and_rejects_ambiguous_queries() {
        let params = parse_params("id=org%2Fmodel%40revision%23profile%252F").unwrap();
        assert_eq!(params["id"], "org/model@revision#profile%2F");
        assert!(parse_params("id=a&id=b").is_err());
        assert!(parse_params("id=%XY").is_err());
        assert!(parse_params("id=%FF").is_err());
        assert!(parse_params("id=%C3%28").is_err());
        assert_eq!(parse_params("id=%EF%BF%BD").unwrap()["id"], "\u{fffd}");
        assert!(validate_id("").is_err());
        assert!(validate_id("a\0b").is_err());
    }

    #[test]
    fn filters_are_strict_and_native_query_fields_are_typed() {
        for raw in [
            "kind=chat",
            "available=yes",
            "limit=-1",
            "workload_class=not_a_workload",
            "typo=value",
        ] {
            assert!(parse_query(parse_params(raw).unwrap()).is_err(), "{raw}");
        }
        let query = parse_query(
            parse_params("workload_class=document_ocr&available=true&limit=5").unwrap(),
        )
        .unwrap();
        assert_eq!(
            query.workload_class,
            Some(crate::mesh::ModelWorkloadClass::DocumentOcr)
        );
        assert_eq!(query.available, Some(true));
        assert_eq!(query.limit, Some(5));
    }

    #[test]
    fn filters_accept_every_onnx_workload_class() {
        for workload_class in [
            "document_ocr",
            "image_text_similarity",
            "depth_estimation",
            "image_classification",
            "transcription",
            "embedding",
        ] {
            assert!(
                parse_query(parse_params(&format!("workload_class={workload_class}")).unwrap())
                    .is_ok(),
                "{workload_class}"
            );
        }
    }
}
