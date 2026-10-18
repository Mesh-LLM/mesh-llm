use super::{Report, Status, behavior::observed, failure};
use crate::kernels::stream_verify_check::recovery_capture_contract::finite;
use serde_json::json;

#[test]
fn repair_nonfinite_required_actual_counts_attempted_failure() {
    let mut report = Report::default();
    let expected = 0_f32.to_le_bytes();
    let actual = f32::NAN.to_le_bytes();

    let result = report.compare_finite("prefix1/layer0/state".to_owned(), (&expected, &actual), 4);
    report.finish(result);

    assert_eq!(report.status, Status::Fail);
    assert_eq!(
        (report.attempted, report.failed, report.not_run),
        (1, 1, 191)
    );
}

#[test]
fn repair_observed_behavior_failure_is_not_invalid_admission() {
    let mut report = Report::default();

    report.finish(observed(false, "U/R tokens differ"));

    assert_eq!(report.status, Status::Fail);
    assert_eq!((report.attempted, report.not_run), (0, 192));
}

#[test]
fn repair_invalid_admission_remains_invalid_without_attempts() {
    let mut report = Report::default();

    report.finish(Err(anyhow::anyhow!("unsupported configuration")));

    assert_eq!(report.status, Status::Invalid);
    assert_eq!(
        (report.attempted, report.failed, report.not_run),
        (0, 0, 192)
    );
}

#[test]
fn repair_retention_error_preserves_early_invalid_primary() {
    let mut report = Report::default();
    let primary = finite(&[255; 4], 4).unwrap_err();
    let original = primary.to_string();

    let error = failure::retain(
        &mut report,
        primary,
        Err(anyhow::anyhow!("raw read failed")),
    );
    report.finish(Err(error));

    assert!(report.cause.as_ref().unwrap().contains(&original));
    assert_eq!(report.retention_error.as_deref(), Some("raw read failed"));
    assert_eq!(report.status, Status::Invalid);
}

#[test]
fn repair_nonfinite_history_counts_after_passing_state_and_stops_remaining_work() {
    let mut report = Report::default();
    let state = 0_f32.to_le_bytes();
    report
        .compare_finite("prefix1/layer0/state".to_owned(), (&state, &state), 4)
        .unwrap();

    let result = report.compare_finite(
        "prefix1/layer0/history".to_owned(),
        (&0_u16.to_le_bytes(), &0x7fc0_u16.to_le_bytes()),
        2,
    );
    report.finish(result);

    assert_eq!(report.status, Status::Fail);
    assert_eq!(
        (
            report.attempted,
            report.passed,
            report.failed,
            report.not_run
        ),
        (2, 1, 1, 190)
    );
    assert!(
        report
            .compare("prefix1/layer1/state".to_owned(), (&state, &state), true)
            .is_err()
    );
}

#[test]
fn repair_nonfinite_reference_is_invalid_and_never_attempts_actual() {
    let mut report = Report::default();
    let expected = f32::NAN.to_le_bytes();
    let actual = 0_f32.to_le_bytes();

    let result = report.compare_finite("prefix1/layer0/state".to_owned(), (&expected, &actual), 4);
    report.finish(result);

    assert_eq!(report.status, Status::Invalid);
    assert_eq!(
        (report.attempted, report.failed, report.not_run),
        (0, 0, 192)
    );
}

#[test]
fn repair_all_observed_invariants_use_fail_classification() {
    for boundary in [
        "tokens",
        "export",
        "cursor",
        "base isolation",
        "record consumption",
        "rejection mutation",
        "rejection acceptance",
    ] {
        let mut report = Report::default();

        report.finish(observed(false, boundary));

        assert_eq!(report.status, Status::Fail, "{boundary}");
        assert_eq!(report.not_run, 192);
    }
}

#[test]
fn repair_retention_preserves_first_failure_exactly() {
    let mut report = Report::default();
    let first = json!({"ordinal": 0, "raw": "ffffffff"});
    let primary = failure::retain(&mut report, anyhow::anyhow!("first"), Ok(first.clone()));
    report.finish(Err(primary));

    let secondary = failure::retain(
        &mut report,
        anyhow::anyhow!("later"),
        Ok(json!({"ordinal": 1})),
    );
    report.finish(Err(secondary));

    assert_eq!(report.first_failure, Some(first));
    assert_eq!(report.cause.as_deref(), Some("first"));
}
