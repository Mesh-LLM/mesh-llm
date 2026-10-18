use crate::kernels::stream_verify_check::recovery_capture_contract::Width;
use anyhow::{Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[path = "behavior.rs"]
pub(crate) mod behavior;

#[path = "failure.rs"]
pub(crate) mod failure;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(crate) enum Status {
    Pass,
    Fail,
    Invalid,
    NotRun,
}

#[derive(Serialize)]
pub(crate) struct Comparison {
    pub(crate) name: String,
    pub(crate) expected: String,
    pub(crate) actual: String,
    pub(crate) bytes: usize,
    pub(crate) passed: bool,
    pub(crate) first_byte: Option<usize>,
}

pub(crate) fn hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[derive(Serialize)]
pub(crate) struct Report {
    pub(crate) status: Status,
    pub(crate) cause: Option<String>,
    pub(crate) required: usize,
    pub(crate) attempted: usize,
    pub(crate) passed: usize,
    pub(crate) failed: usize,
    pub(crate) not_run: usize,
    pub(crate) comparisons: Vec<Comparison>,
    pub(crate) first_failure: Option<Value>,
    pub(crate) resources: Value,
    pub(crate) captured_layers: Vec<Value>,
    pub(crate) retention_error: Option<String>,
    finished: bool,
}

impl Default for Report {
    fn default() -> Self {
        Self {
            status: Status::NotRun,
            cause: None,
            required: 192,
            attempted: 0,
            passed: 0,
            failed: 0,
            not_run: 192,
            comparisons: Vec::new(),
            first_failure: None,
            resources: Value::Null,
            captured_layers: Vec::new(),
            retention_error: None,
            finished: false,
        }
    }
}

impl Report {
    pub(crate) fn for_width(width: Width) -> Self {
        Self {
            required: width.required(),
            not_run: width.required(),
            ..Self::default()
        }
    }

    pub(crate) fn compare_finite(
        &mut self,
        name: String,
        pair: (&[u8], &[u8]),
        width: usize,
    ) -> Result<()> {
        use crate::kernels::stream_verify_check::recovery_capture_contract::finite;
        finite(pair.0, width)?;
        let actual_validation = finite(pair.1, width);
        let comparison = self.compare(name, pair, true);
        match (actual_validation, self.status) {
            (Err(error), Status::Fail) => comparison.map_err(|primary| {
                primary.context(format!("required actual is nonfinite: {error:#}"))
            }),
            (Ok(_), _) | (Err(_), Status::Pass | Status::Invalid | Status::NotRun) => comparison,
        }
    }

    pub(crate) fn compare(
        &mut self,
        name: String,
        pair: (&[u8], &[u8]),
        required: bool,
    ) -> Result<()> {
        ensure!(
            self.status != Status::Fail && self.status != Status::Invalid,
            "comparison after gate stopped"
        );
        let (expected, actual) = pair;
        if required {
            ensure!(self.attempted < self.required, "extra required comparison");
            let prefix = self.attempted / 96 + 1;
            let ordinal = (self.attempted % 96) / 2;
            let physical = ordinal + ordinal / 3;
            let component = if self.attempted.is_multiple_of(2) {
                "state"
            } else {
                "history"
            };
            ensure!(
                name == format!("prefix{prefix}/layer{physical}/{component}"),
                "missing, duplicate or out-of-order required comparison: {name}"
            );
        }
        ensure!(
            expected.len() == actual.len() && !expected.is_empty(),
            "comparison extent mismatch: {name}"
        );
        let first = expected
            .iter()
            .zip(actual)
            .position(|(left, right)| left != right);
        if required {
            self.attempted += 1;
            self.not_run -= 1;
            if first.is_some() {
                self.failed += 1;
            } else {
                self.passed += 1;
            }
        }
        self.comparisons.push(Comparison {
            name: name.clone(),
            expected: hash(expected),
            actual: hash(actual),
            bytes: expected.len(),
            passed: first.is_none(),
            first_byte: first,
        });
        if let Some(index) = first {
            self.status = Status::Fail;
            self.cause = Some(format!("{name}: first differing byte {index}"));
            anyhow::bail!("{name}: first differing byte {index}");
        }
        Ok(())
    }

    pub(crate) fn finish(&mut self, result: Result<()>) {
        if self.finished {
            return;
        }
        self.finished = true;
        match result {
            Ok(())
                if self.passed == self.required
                    && self.attempted == self.required
                    && self.failed == 0
                    && matches!(self.status, Status::NotRun | Status::Pass) =>
            {
                self.status = Status::Pass
            }
            Ok(()) => {
                self.status = Status::Invalid;
                self.cause = Some("incomplete required comparisons".to_owned());
            }
            Err(error) => {
                self.status = match self.status {
                    Status::Fail => Status::Fail,
                    Status::Pass | Status::Invalid | Status::NotRun => {
                        if error
                            .chain()
                            .any(|cause| cause.is::<behavior::ObservedFailure>())
                        {
                            Status::Fail
                        } else {
                            Status::Invalid
                        }
                    }
                };
                self.cause = Some(format!("{error:#}"));
            }
        }
    }

    pub(crate) fn value(&self) -> Value {
        json!({"status": match self.status { Status::Pass => "PASS", Status::Fail => "FAIL", Status::Invalid => "INVALID", Status::NotRun => "NOTRUN" },
            "cause": self.cause, "state_history_comparisons": {"required": self.required, "attempted": self.attempted,
                "pass": self.passed, "fail": self.failed, "NOTRUN": self.not_run},
            "comparisons": self.comparisons, "first_failure": self.first_failure, "resources": self.resources,
            "captured_layers": self.captured_layers,
            "retention_error": self.retention_error,
            "scope": "selected recurrence/history prefix fidelity and attention KV retention/isolation only",
            "passing_arrays_retained": false, "independently_replayable_all_layers": false,
            "native_mtp_admitted": false, "model_quality_qualified": false, "safety_qualified": false,
            "performance_claim": false})
    }
}

pub(crate) fn attach(summary: &mut Value, report: &Report) {
    summary["same_verify_recovery"] = report.value();
}

#[cfg(test)]
#[path = "report_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "repair_tests.rs"]
mod repair_tests;

#[cfg(test)]
#[path = "five_report_tests.rs"]
mod five_tests;
