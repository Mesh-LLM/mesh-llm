use super::Report;
use anyhow::{Error, Result};
use serde_json::Value;

#[path = "finalization.rs"]
pub(crate) mod finalization;

pub(crate) fn retain(report: &mut Report, primary: Error, evidence: Result<Value>) -> Error {
    if report.first_failure.is_some() {
        return primary;
    }
    match evidence {
        Ok(value) => {
            report.retention_error = value
                .get("retention_error")
                .and_then(Value::as_str)
                .map(str::to_owned);
            report.first_failure = Some(value);
            primary
        }
        Err(error) => {
            report.first_failure = Some(serde_json::json!({"primary": format!("{primary:#}")}));
            report.retention_error = Some(format!("{error:#}"));
            primary
        }
    }
}

#[cfg(test)]
#[path = "retention_tests.rs"]
mod tests;

pub(crate) struct Evidence {
    ordinal: usize,
    bytes: usize,
    arrays: Vec<Value>,
    errors: Vec<String>,
}

impl Evidence {
    pub(crate) fn new(ordinal: usize) -> Self {
        Self {
            ordinal,
            bytes: 0,
            arrays: Vec::new(),
            errors: Vec::new(),
        }
    }

    pub(crate) fn add(&mut self, name: &str, result: Result<Vec<u8>>) {
        match result {
            Ok(bytes) if bytes.len() <= 32 * 1024 * 1024 - self.bytes => {
                self.bytes += bytes.len();
                self.arrays
                    .push(serde_json::json!({"name": name, "bytes": bytes.len(),
                    "sha256": super::hash(&bytes), "little_endian_hex": hex::encode(bytes)}));
            }
            Ok(_) => self
                .errors
                .push(format!("{name}: retention exceeds 32 MiB raw cap")),
            Err(error) => self.errors.push(format!("{name}: {error:#}")),
        }
    }

    pub(crate) fn value(self) -> Value {
        let retention_error = if self.errors.is_empty() {
            None
        } else {
            Some(self.errors.join("; "))
        };
        serde_json::json!({"gdn_ordinal": self.ordinal, "physical_layer": self.ordinal + self.ordinal / 3,
            "raw_bytes": self.bytes, "available_raw": self.arrays, "retention_error": retention_error})
    }
}
