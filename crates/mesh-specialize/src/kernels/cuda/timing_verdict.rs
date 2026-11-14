//! Verdict of a kernel-only timing report. `xtask`'s `run_probe` fails any report whose
//! `all_passed` is not `true`, so a timing run that measured every arm must say so. A timing
//! report passes when every median is a positive finite number; correctness is the separate
//! exact check of the same entries, never this verdict.

use serde_json::Value;

pub(super) const SCOPE: &str =
    "timing completed: every arm has a positive finite median; correctness is the exact check";

/// `true` when at least one timing exists and every `median_us` is positive and finite.
pub(super) fn medians_valid<'a>(timings: impl IntoIterator<Item = &'a Value>) -> bool {
    let mut any = false;
    for timing in timings {
        any = true;
        if !timing["median_us"]
            .as_f64()
            .is_some_and(|us| us.is_finite() && us > 0.0)
        {
            return false;
        }
    }
    any
}

#[cfg(test)]
mod tests {
    use super::medians_valid;
    use serde_json::json;

    #[test]
    fn requires_a_positive_finite_median_on_every_arm() {
        let good = [json!({"median_us": 1.5}), json!({"median_us": 480.0})];
        assert!(medians_valid(&good));
        assert!(!medians_valid(&[]));
        assert!(!medians_valid(&[json!({"median_us": 0.0})]));
        assert!(!medians_valid(&[json!({"median_us": null})]));
        assert!(!medians_valid(&[good[0].clone(), json!({})]));
    }
}
