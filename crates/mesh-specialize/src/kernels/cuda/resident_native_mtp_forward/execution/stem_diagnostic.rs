use super::super::{HIDDEN, Model, stem_reference as reference};
use super::{stem, stem_weights};
use crate::kernels::cuda::driver::{Buffer, Context, Module};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub(in crate::kernels::cuda) struct Case<'a> {
    pub tokens: &'a [u32],
    pub normalized_target_hidden: &'a Buffer<'a>,
    pub embedding_table: &'a str,
}

impl Model<'_, '_> {
    pub(in crate::kernels::cuda) fn stem_diagnostic(
        &self,
        context: &Context,
        module: &Module<'_>,
        case: &Case<'_>,
    ) -> Result<Value> {
        let rows = case.tokens.len();
        ensure!(matches!(rows, 1 | 5), "stem diagnostic requires T1 or T5");
        ensure!(
            self.target_owner.belongs_to(context) && module.belongs_to(context),
            "stem diagnostic context mismatch"
        );
        ensure!(
            case.normalized_target_hidden.belongs_to(context)
                && case.normalized_target_hidden.len() == rows * HIDDEN * 2,
            "stem diagnostic target hidden extent/context mismatch"
        );
        let input = download(case.normalized_target_hidden)?;
        let source = stem_weights::read(self, case.tokens, case.embedding_table)?;
        let expected = reference::expected(source.gathered, &input, &source.weights)?;
        let captured = stem::run(
            self,
            context,
            module,
            case.tokens,
            case.normalized_target_hidden,
        )?;
        let stages = vec![
            stage(
                "gathered_embedding",
                &expected.gathered,
                &captured.embedding.residual,
            ),
            stage(
                "embedding_gain1_plus_weight_rust_schedule",
                &expected.embedding,
                &captured.embedding.normalized,
            ),
            stage(
                "hidden_gain1_plus_weight_rust_schedule",
                &expected.hidden,
                &captured.hidden,
            ),
            stage(
                "embedding_first_concatenation",
                &expected.concatenated,
                &captured.concatenated,
            ),
            conditional_inputnorm(&captured, &source.weights.input),
        ];
        let passed = stages.iter().all(|stage| stage["passed"] == true);
        Ok(
            json!({"passed": passed, "tokens": case.tokens, "rows": rows,
            "input_sha256": reference::hash(&input),
            "gathered_sha256": reference::hash(&expected.gathered),
            "fc_input_sha256": reference::hash(&expected.concatenated),
            "offset_plain_discriminating_words": expected.gain_discriminating_words,
            "gain_semantics_observed": passed && expected.gain_discriminating_words.iter().all(|&count| count > 0),
            "native_norm_parents": source.parents, "canonical_embedding_rows": source.embedding_rows,
            "stages": stages, "independent_arithmetic_qualified": false}),
        )
    }
}

fn download(buffer: &Buffer<'_>) -> Result<Vec<u16>> {
    ensure!(
        buffer.len() <= 1_048_576,
        "stem readback exceeds 1MiB bound"
    );
    let mut bytes = vec![0; buffer.len()];
    buffer.download(&mut bytes)?;
    reference::words(&bytes)
}

fn stage(name: &str, expected: &[u16], buffer: &Buffer<'_>) -> Value {
    match download(buffer) {
        Ok(actual) => {
            let comparison = reference::compare(expected, &actual);
            json!({"stage": name, "passed": comparison.passed, "comparison": comparison})
        }
        Err(error) => json!({"stage": name, "passed": false, "error": format!("{error:#}")}),
    }
}

fn conditional_inputnorm(captured: &stem::Output<'_>, weights: &[u16]) -> Value {
    let result = (|| -> Result<Value> {
        let fc = download(&captured.fc)?;
        let expected = reference::normalize(&fc, weights)?;
        let mut report = stage(
            "conditional_inputnorm_from_captured_fc",
            &expected,
            &captured.input_normalized,
        );
        report["captured_fc_sha256"] = json!(reference::hash(&fc));
        report["captured_fc_words"] = json!(fc.len());
        Ok(report)
    })();
    match result {
        Ok(mut report) => {
            report["end_to_end_arithmetic_evidence"] = json!(false);
            report
        }
        Err(error) => json!({"stage": "conditional_inputnorm_from_captured_fc",
            "passed": false, "end_to_end_arithmetic_evidence": false, "error": format!("{error:#}")}),
    }
}
