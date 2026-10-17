#[cfg(target_os = "linux")]
use super::super::operands::Endpoint;
#[cfg(not(target_os = "linux"))]
use super::super::recurrence_operands::Endpoint;
use super::{Fixture, INPUT_ROWS, checks::Results};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub(in super::super) fn endpoints(controls: [&Endpoint; 2], paused: &Endpoint) -> Result<()> {
    ensure!(
        controls.into_iter().all(|control| control == paused),
        "W paused endpoint differs from independent uninterrupted controls"
    );
    super::finite(&paused.hidden, 2)?;
    super::finite(&paused.history, 2)?;
    super::finite(&paused.recurrent, 4)
}

pub(in super::super) fn admit(given: [u32; 2], wrong: &[u32]) -> Result<()> {
    ensure!(
        wrong.len() == 2 && wrong[0] == given[0] && wrong[1] != given[1],
        "suffix control requires equal pending and distinct suffix in exactly two rows"
    );
    Ok(())
}

pub(in super::super) fn compare(
    pair: [(&Fixture, &Results); 2],
    endpoints_valid: bool,
) -> Result<Value> {
    ensure!(endpoints_valid, "suffix endpoint controls invalid");
    for (fixture, result) in pair {
        result.classify(fixture, [&result.ordinary.state; 2])?;
    }
    let [(given, left), (wrong, right)] = pair;
    let mut prepared = Vec::new();
    for (name, equal) in [
        ("S0", given.state == wrong.state),
        ("H0", given.history == wrong.history),
        (
            "projected_p0",
            given.prepared_history[20480..40960] == wrong.prepared_history[20480..40960],
        ),
    ] {
        if !equal {
            prepared.push(name);
        }
    }
    for (index, name) in ["Q", "K", "conv_QKV", "beta", "decay"]
        .into_iter()
        .enumerate()
    {
        if given.inputs[index][..INPUT_ROWS[index]] != wrong.inputs[index][..INPUT_ROWS[index]] {
            prepared.push(name);
        }
    }
    let mut downstream = Vec::new();
    for (name, equal) in [
        (
            "recorded_prestate",
            left.prestate == given.state && right.prestate == wrong.state,
        ),
        (
            "recorded_delta_row0",
            left.delta[..24576] == right.delta[..24576],
        ),
        ("O1_state", left.first.state == right.first.state),
        (
            "ordinary_bf16_row0",
            left.ordinary.bf16[..12288] == right.ordinary.bf16[..12288],
        ),
        (
            "ordinary_fp32_row0",
            left.ordinary.fp32[..24576] == right.ordinary.fp32[..24576],
        ),
        (
            "recorded_bf16_row0",
            left.recorded.bf16[..12288] == right.recorded.bf16[..12288],
        ),
        (
            "recorded_fp32_row0",
            left.recorded.fp32[..24576] == right.recorded.fp32[..24576],
        ),
        (
            "O1_readouts",
            left.first.bf16 == right.first.bf16
                && left.first.fp32 == right.first.fp32
                && pair.into_iter().all(|(_, result)| {
                    result.first.bf16 == result.ordinary.bf16[..12288]
                        && result.first.fp32 == result.ordinary.fp32[..24576]
                        && result.first.bf16 == result.recorded.bf16[..12288]
                        && result.first.fp32 == result.recorded.fp32[..24576]
                }),
        ),
        (
            "prefix1_state",
            left.folds[0].0 == right.folds[0].0
                && left.folds[0].0 == left.first.state
                && right.folds[0].0 == right.first.state,
        ),
        (
            "prefix1_history",
            left.folds[0].1 == right.folds[0].1
                && left.folds[0].1 == given.prefix_history(1)?
                && right.folds[0].1 == wrong.prefix_history(1)?,
        ),
    ] {
        if !equal {
            downstream.push(name);
        }
    }
    let stage = if !prepared.is_empty() {
        "prepared-prefix"
    } else if !downstream.is_empty() {
        "downstream-prefix"
    } else {
        "fixed-fixture-prefix-invariance"
    };
    Ok(
        json!({"status": if prepared.is_empty() && downstream.is_empty() { "PASS" } else { "FAIL" },
        "stage": stage, "prepared_prefix_failures": prepared, "downstream_prefix_failures": downstream}),
    )
}

#[cfg(test)]
#[path = "suffix_tests.rs"]
mod tests;
