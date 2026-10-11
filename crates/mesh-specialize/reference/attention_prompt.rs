//! Predeclared acceptance gates for the NInfer-port BF16 prompt attention.
//! Expected values come only from the existing independent FP64 oracle
//! (`attention_online_reference`): complete logical dots, exact softmax, FP64
//! weighted sums. Nothing here mirrors the kernel's tiles or operation order.
//!
//! Budget rationale: the port rounds probabilities to FP16 before P x V (relative
//! error <= 2^-11 per weight) while normalizing by the FP32 sum, and rounds BF16 V
//! to FP16 (exact for normal-range BF16 values within FP16 range). The per-channel
//! error is therefore bounded by roughly 2^-11 times the visible |V| bound plus FP32
//! accumulation noise; the budgets below allow four times that.
use crate::{
    attention_online_reference as oracle,
    entry_reference::{bf16_to_f32, round_bf16},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub const SCALE: f32 = 0.0625;
pub const ABS_BUDGET: f32 = 1.0e-5;
pub const VALUE_RELATIVE_BUDGET: f32 = 2.0e-3;
pub const HEAD_RELATIVE_L2: f64 = 2.0e-3;

pub fn run(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    rows: usize,
    past: usize,
    capacity: usize,
) -> Result<oracle::Attention> {
    ensure!(
        (1..=2048).contains(&rows),
        "prompt oracle supports M=1..2048"
    );
    oracle::run(
        q,
        k,
        v,
        &oracle::Shape {
            rows,
            past,
            capacity,
            query_heads: 24,
            kv_heads: 4,
            width: 256,
            scale: SCALE,
        },
    )
}

/// Per-component value-relative gate, per-row/head raw FP32 L2 gate, and BF16 == RNE(raw).
pub fn compare(raw: &[f32], bits: &[u16], expected: &oracle::Attention) -> Result<Value> {
    ensure!(
        raw.len() == expected.unrounded.len()
            && bits.len() == raw.len()
            && expected.value_bounds.len() == raw.len()
            && !raw.is_empty()
            && raw.len().is_multiple_of(256),
        "prompt attention output extent mismatch"
    );
    let (mut failures, mut rounding_failures, mut head_failures) = (0, 0, 0);
    let (mut max_abs, mut max_l2) = (0.0_f32, 0.0_f64);
    for head in 0..raw.len() / 256 {
        let (mut square_error, mut square_reference) = (0.0_f64, 0.0_f64);
        for channel in 0..256 {
            let i = head * 256 + channel;
            let reference = expected.unrounded[i];
            let error = (raw[i] - reference).abs();
            let budget = ABS_BUDGET + VALUE_RELATIVE_BUDGET * expected.value_bounds[i];
            if !raw[i].is_finite() || error > budget {
                failures += 1;
            }
            if !bf16_to_f32(bits[i]).is_finite() || bits[i] != round_bf16(raw[i]) {
                rounding_failures += 1;
            }
            max_abs = max_abs.max(error);
            square_error += f64::from(error).powi(2);
            square_reference += f64::from(reference).powi(2);
        }
        let l2 = square_error.sqrt() / square_reference.sqrt().max(1.0e-6);
        if square_reference.sqrt() >= 1.0e-6 && (!l2.is_finite() || l2 > HEAD_RELATIVE_L2) {
            head_failures += 1;
        }
        if l2.is_finite() {
            max_l2 = max_l2.max(l2);
        }
    }
    Ok(json!({
        "all_passed": failures == 0 && rounding_failures == 0 && head_failures == 0,
        "component_failures": failures, "rounding_failures": rounding_failures,
        "head_l2_failures": head_failures, "max_abs_error": max_abs,
        "max_head_relative_l2": max_l2, "abs_budget": ABS_BUDGET,
        "value_relative_budget": VALUE_RELATIVE_BUDGET, "head_relative_l2_budget": HEAD_RELATIVE_L2,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_chunk_with_prefix_has_hand_computed_means() {
        let (rows, past, capacity) = (10, 3, 16);
        let q = vec![0; rows * 24 * 256];
        let mut k = vec![0x7fc0; capacity * 4 * 256];
        let mut v = k.clone();
        for token in 0..past + rows {
            for head in 0..4 {
                for c in 0..256 {
                    let i = (token * 4 + head) * 256 + c;
                    k[i] = 0;
                    v[i] = round_bf16((token * 2 + head * 64) as f32);
                }
            }
        }
        let result = run(&q, &k, &v, rows, past, capacity).unwrap();
        for row in 0..rows {
            for head in 0..24 {
                let expected = (past + row + head / 6 * 64) as f32;
                assert_eq!(result.unrounded[(row * 24 + head) * 256], expected);
            }
        }
        let passed = compare(&result.unrounded, &result.output, &result).unwrap();
        assert_eq!(passed["all_passed"], true);
    }

    #[test]
    fn rejects_out_of_budget_and_misrounded_outputs() {
        let q = vec![round_bf16(0.5); 9 * 24 * 256];
        let k = vec![round_bf16(0.25); 9 * 4 * 256];
        let v = vec![round_bf16(-1.5); 9 * 4 * 256];
        let result = run(&q, &k, &v, 9, 0, 9).unwrap();
        let mut raw = result.unrounded.clone();
        raw[7] += 0.01;
        assert_eq!(
            compare(&raw, &result.output, &result).unwrap()["all_passed"],
            false
        );
        let mut bits = result.output.clone();
        bits[3] ^= 1;
        assert_eq!(
            compare(&result.unrounded, &bits, &result).unwrap()["all_passed"],
            false
        );
        assert!(run(&q, &k, &v, 0, 0, 9).is_err());
    }
}
