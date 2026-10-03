use super::inputs::Prepared;
use crate::kernels::cuda::{
    driver::{Buffer, Context, Module},
    resident_native_mtp_forward::{Model, StemCase, stem_reference},
};
use anyhow::Result;
use serde_json::{Value, json};

pub(super) struct Execution<'a, 'w, 'ctx> {
    pub model: &'a Model<'w, 'ctx>,
    pub context: &'ctx Context,
    pub module: &'a Module<'ctx>,
    pub embedding_table: &'a str,
}

impl Execution<'_, '_, '_> {
    pub(super) fn run(&self, prepared: &Prepared<'_>) -> Value {
        let mut cases = Vec::with_capacity(4);
        for rows in [1, 5] {
            for actual in [false, true] {
                let result = self.case(prepared, rows, actual);
                cases.push(match result {
                    Ok(mut report) => {
                        report["fixture"] = json!(if actual {
                            "actual_normalized_target_hidden"
                        } else {
                            "frozen_mixed_bf16_v1"
                        });
                        report
                    }
                    Err(error) => json!({"rows": rows,
                        "fixture": if actual { "actual_normalized_target_hidden" }
                            else { "frozen_mixed_bf16_v1" },
                        "passed": false, "error": format!("{error:#}")}),
                });
            }
        }
        json!({"kind": "native-mtp-independent-stem-diagnostic", "schema_version": 1,
            "all_passed": complete(&cases), "cases": cases,
            "complete_independent_arithmetic": false, "independent_arithmetic_qualified": false,
            "fc": {"status": "unresolved_arithmetic", "certified_words": 0,
                "reason": "missing quantitative MMA rounding/accumulation/subnormal bound; no defensible D_g",
                "scalar_cpu_fc_calculation_performed": false},
            "conditional_inputnorm": "stage-only reference from captured GPU FC, not end-to-end arithmetic evidence",
            "norm_basis": "Rust scalar256 strided/tree sqrt.rn/div.rn schedule only; not Ninfer BF16-pair rsqrtf",
            "target_hidden": "already normalized by inputs.rs; no repeated target final norm",
            "maximum_readback_bytes": 102400,
            "source_arithmetic_qualified": false, "native_mtp_admitted": false,
            "model_executable": false, "timing_claim": false})
    }

    fn case(&self, prepared: &Prepared<'_>, rows: usize, actual: bool) -> Result<Value> {
        let input = Buffer::new(self.context, rows * stem_reference::WIDTH * 2)?;
        if actual {
            input.copy_from_at(0, &prepared.hidden, 0, input.len())?;
        } else {
            let words = stem_reference::mixed(rows)?;
            let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            input.upload(&bytes)?;
        }
        self.model.stem_diagnostic(
            self.context,
            self.module,
            &StemCase {
                tokens: &prepared.tokens[..rows],
                normalized_target_hidden: &input,
                embedding_table: self.embedding_table,
            },
        )
    }
}

fn complete(cases: &[Value]) -> bool {
    cases.len() == 4
        && cases.iter().enumerate().all(|(index, case)| {
            case["rows"] == (if index < 2 { 1 } else { 5 })
                && case["fixture"]
                    == (if index % 2 == 0 {
                        "frozen_mixed_bf16_v1"
                    } else {
                        "actual_normalized_target_hidden"
                    })
                && case["passed"] == true
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_incomplete_diagnostics_when_available_case_passes() {
        let cases = [json!({"rows": 1, "fixture": "frozen_mixed_bf16_v1", "passed": true})];

        let passed = complete(&cases);

        assert!(!passed);
    }

    #[test]
    fn rejects_failed_case_when_all_four_are_present() {
        let cases: Vec<_> = (0..4)
            .map(|index| {
                json!({
                    "rows": if index < 2 { 1 } else { 5 },
                    "fixture": if index % 2 == 0 { "frozen_mixed_bf16_v1" }
                        else { "actual_normalized_target_hidden" },
                    "passed": index != 2,
                })
            })
            .collect();

        let passed = complete(&cases);

        assert!(!passed);
    }
}
