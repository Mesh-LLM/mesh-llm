use super::{Fixture, STATE, finite, raw};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub(in super::super) struct Recurrence {
    pub(in super::super) state: Vec<u8>,
    pub(in super::super) bf16: Vec<u8>,
    pub(in super::super) fp32: Vec<u8>,
}

impl Recurrence {
    pub(in super::super) fn check(&self, rows: usize) -> Result<()> {
        ensure!(
            self.state.len() == STATE
                && self.bf16.len() == rows * 12288
                && self.fp32.len() == rows * 24576,
            "recurrence result extent mismatch"
        );
        finite(&self.state, 4)?;
        finite(&self.bf16, 2)?;
        finite(&self.fp32, 4)
    }

    pub(in super::super) fn report(&self) -> Value {
        json!({"state_fp32": raw(&self.state), "output_bf16": raw(&self.bf16),
            "output_fp32": raw(&self.fp32)})
    }

    pub(super) fn equal(&self, other: &Self) -> bool {
        self.state == other.state && self.bf16 == other.bf16 && self.fp32 == other.fp32
    }
}

pub(in super::super) struct Results {
    pub(in super::super) ordinary: Recurrence,
    pub(in super::super) first: Recurrence,
    pub(in super::super) partition: Recurrence,
    pub(in super::super) recorded: Recurrence,
    pub(in super::super) prestate: Vec<u8>,
    pub(in super::super) delta: Vec<u8>,
    pub(in super::super) folds: [(Vec<u8>, Vec<u8>); 2],
}

impl Results {
    pub(in super::super) fn report(&self) -> Value {
        json!({"M2": self.ordinary.report(), "O1": self.first.report(),
            "M1_then_M1": self.partition.report(), "recorded_M2": self.recorded.report(),
            "recorded_prestate_fp32": raw(&self.prestate), "recorded_delta_fp32": raw(&self.delta),
            "fold_prefixes": self.folds.iter().map(|(state, history)|
                json!({"state_fp32": raw(state), "history_bf16": raw(history)})).collect::<Vec<_>>()})
    }

    pub(in super::super) fn classify(
        &self,
        fixture: &Fixture,
        endpoints: [&[u8]; 2],
    ) -> Result<Value> {
        fixture.check()?;
        self.ordinary.check(2)?;
        self.first.check(1)?;
        self.partition.check(2)?;
        self.recorded.check(2)?;
        ensure!(
            endpoints
                .into_iter()
                .all(|state| state == self.ordinary.state),
            "scratch M2 does not reproduce B/R recurrent endpoint"
        );
        ensure!(
            self.prestate.len() == STATE && self.delta.len() == 2 * 24576,
            "record extent mismatch"
        );
        finite(&self.prestate, 4)?;
        finite(&self.delta, 4)?;
        let partition = self.ordinary.equal(&self.partition)
            && self.first.bf16 == self.ordinary.bf16[..12288]
            && self.first.fp32 == self.ordinary.fp32[..24576];
        let record = self.ordinary.equal(&self.recorded) && self.prestate == fixture.state;
        let mut fold_equal = [false; 2];
        for (index, (state, history)) in self.folds.iter().enumerate() {
            ensure!(
                state.len() == STATE && history.len() == super::HISTORY,
                "fold extent mismatch"
            );
            finite(state, 4)?;
            finite(history, 2)?;
            let expected = if index == 0 {
                &self.first.state
            } else {
                &self.ordinary.state
            };
            fold_equal[index] =
                state == expected && *history == fixture.prefix_history(index + 1)?;
        }
        let failures: Vec<_> = [
            (!partition, "ordinary-partition"),
            (!record, "record-only"),
            (!fold_equal.into_iter().all(|equal| equal), "fold-only"),
        ]
        .into_iter()
        .filter_map(|(failed, name)| failed.then_some(name))
        .collect();
        Ok(
            json!({"status": if failures.is_empty() { "PASS" } else { "FAIL" },
            "failures": failures, "ordinary_partition_equal": partition,
            "record_equal": record, "fold_prefix_equal": fold_equal}),
        )
    }
}

pub(in super::super) fn guarded(guards: [bool; 4], result: Result<Value>) -> Value {
    if !guards.into_iter().all(|equal| equal) {
        return json!({"status": "INVALID", "endpoint_guards": guards});
    }
    match result {
        Ok(report) => report,
        Err(error) => json!({"status": "INVALID", "error": format!("{error:#}")}),
    }
}
