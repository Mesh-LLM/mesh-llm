use super::{Encoding, attach, compare, history_mapping, outcome, words};
use serde_json::json;

#[test]
fn bf16_comparison_decodes_words_and_bounds_evidence_when_values_differ() {
    let left = [0_u16, 0x3f80, 0x4000, 0x4040]
        .map(u16::to_le_bytes)
        .concat();
    let right = [0_u16, 0x4000, 0x4000, 0x4080]
        .map(u16::to_le_bytes)
        .concat();
    let report = compare(&left, &right, Encoding::Bf16).unwrap();
    assert_eq!(report["mismatched_words"], 2);
    assert_eq!(report["first_difference"]["index"], 1);
    assert_eq!(report["first_difference"]["left_bits"], 0x3f80);
    assert_eq!(report["finite_max_abs"], 1.0);
    assert_eq!(report["finite_max_relative"], 0.5);
    assert!(report["neighborhood"].as_array().unwrap().len() <= 5);
    assert_eq!(words(&left).unwrap(), [0, 0x3f80, 0x4000, 0x4040]);
}

#[test]
fn fp32_comparison_reports_nonfinite_even_when_bits_match() {
    let left = [1.0_f32, f32::INFINITY, f32::NAN]
        .map(f32::to_le_bytes)
        .concat();
    let right = [1.5_f32, f32::INFINITY, f32::NAN]
        .map(f32::to_le_bytes)
        .concat();
    let report = compare(&left, &right, Encoding::Fp32).unwrap();
    assert_eq!(report["word_bytes"], 4);
    assert_eq!(report["nonfinite_pairs"], 2);
    assert_eq!(report["mismatched_words"], 1);
    assert_eq!(report["finite_max_abs"], 0.5);
    assert!(serde_json::to_string(&report).is_ok());
}

#[test]
fn comparison_rejects_malformed_extents_and_attaches_errors() {
    let error = compare(&[0], &[0], Encoding::Bf16);
    let report = outcome(error);
    assert_eq!(report["status"], "error");
    assert!(report["error"].as_str().unwrap().contains("incomplete"));
    assert!(compare(&[0; 4], &[0; 2], Encoding::Fp32).is_err());
    assert!(words(&[0]).is_err());
    assert_eq!(
        outcome(Ok(json!({"equal_bits": false})))["status"],
        "complete"
    );
}

#[test]
fn history_mapping_matches_retained_rows_and_pending_projection() {
    let base = [10_u16, 11, 20, 21, 30, 31].map(u16::to_le_bytes).concat();
    let one = [20_u16, 21, 30, 31, 40, 41].map(u16::to_le_bytes).concat();
    let mut two = [30_u16, 31, 40, 41, 50, 51].map(u16::to_le_bytes).concat();
    two[4] ^= 1;
    let report = history_mapping([&base, &one, &two], 2).unwrap();
    assert_eq!(report["A.row0_base.row1"]["equal_bits"], true);
    assert_eq!(report["A.row1_base.row2"]["equal_bits"], true);
    assert_eq!(report["B.row0_base.row2"]["equal_bits"], true);
    assert_eq!(report["A.row2_B.row1"]["mismatched_words"], 1);
    assert!(history_mapping([&base, &one, &two], 3).is_err());
}

#[test]
fn diagnostic_success_and_error_preserve_failed_strict_cases() {
    for diagnostic in [
        Ok(json!({"passed": true})),
        Err(anyhow::anyhow!("enqueue failed")),
    ] {
        let mut report = json!({"all_passed": false, "cases": [{"passed": false}]});
        attach(&mut report, diagnostic);
        assert_eq!(report["all_passed"], false);
        assert_eq!(report["cases"], json!([{ "passed": false }]));
        assert!(report["layer00_diagnostic"].is_object());
    }
}
