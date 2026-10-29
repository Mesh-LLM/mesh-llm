//! Explicit benchmark sampling parameters. Absent keeps existing GPU greedy selection.
use crate::engine::sampling::distribution::SamplingParameters;
use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

pub const ENV: &str = "MESH_SPECIALIZE_SAMPLING";

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub min_p: f64,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
    pub seed: u64,
}

impl Request {
    pub fn parameters(&self) -> Result<SamplingParameters> {
        SamplingParameters::new(
            self.temperature,
            self.top_k,
            self.top_p,
            self.min_p,
            self.presence_penalty,
            self.frequency_penalty,
        )
    }
}

fn parse(value: Option<&str>) -> Result<Option<Request>> {
    let Some(value) = value else { return Ok(None) };
    let request: Request = serde_json::from_str(value)?;
    request.parameters()?;
    Ok(Some(request))
}

pub fn current() -> Result<Option<Request>> {
    static REQUEST: OnceLock<Result<Option<Request>, String>> = OnceLock::new();
    match REQUEST.get_or_init(|| match std::env::var(ENV) {
        Ok(value) => parse(Some(&value)).map_err(|e| e.to_string()),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(e.to_string()),
    }) {
        Ok(request) => Ok(request.clone()),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn request_rejects_unknown_and_invalid_fields_before_runtime() {
        assert!(parse(None).unwrap().is_none());
        let valid = r#"{"temperature":0.8,"top_k":20,"top_p":0.9,"min_p":0.05,"presence_penalty":0.1,"frequency_penalty":0.2,"seed":7}"#;
        assert_eq!(parse(Some(valid)).unwrap().unwrap().seed, 7);
        assert!(parse(Some(&valid.replace("0.8", "3.0"))).is_err());
        assert!(
            parse(Some(
                &valid.replace("\"seed\":7", "\"seed\":7,\"unknown\":1")
            ))
            .is_err()
        );
        for bad in ["", "on", "{}", "null"] {
            assert!(parse(Some(bad)).is_err());
        }
    }
}
