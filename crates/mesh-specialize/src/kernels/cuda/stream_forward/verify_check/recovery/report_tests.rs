use super::*;

#[test]
fn incomplete_comparisons_cannot_pass() {
    let mut report = Report::default();
    report
        .compare("prefix1/layer0/state".to_owned(), (&[1], &[1]), true)
        .unwrap();
    report.finish(Ok(()));
    assert_eq!(report.status, Status::Invalid);
    assert_eq!(
        (report.attempted, report.passed, report.not_run),
        (1, 1, 191)
    );
}

#[test]
fn first_bit_difference_stops_required_work_including_signed_zero() {
    let mut report = Report::default();
    let result = report.compare(
        "prefix1/layer0/state".to_owned(),
        (&0_f32.to_le_bytes(), &(-0_f32).to_le_bytes()),
        true,
    );
    report.finish(result);
    assert_eq!(report.status, Status::Fail);
    assert_eq!(
        (report.attempted, report.failed, report.not_run),
        (1, 1, 191)
    );
    assert_eq!(report.comparisons[0].first_byte, Some(3));
    assert!(
        report
            .compare("late".to_owned(), (&[1], &[1]), true)
            .is_err()
    );
}

#[test]
fn invalid_data_suppresses_remaining_comparisons() {
    let mut report = Report::default();
    report.finish(Err(anyhow::anyhow!("wrong state identity")));
    let result = report.compare("late".to_owned(), (&[1], &[1]), true);
    assert!(result.is_err());
    assert_eq!((report.attempted, report.not_run), (0, 192));
    assert!(report.cause.unwrap().contains("wrong state identity"));
}

#[test]
fn attachment_preserves_legacy_failure_and_cli_inputs_for_every_status() {
    for status in [Status::Pass, Status::Fail, Status::Invalid, Status::NotRun] {
        let original = json!({"all_passed": false, "cases": [{"passed": false}], "native_mtp_admitted": false});
        let mut summary = original.clone();
        let report = Report {
            status,
            ..Report::default()
        };
        attach(&mut summary, &report);
        summary
            .as_object_mut()
            .unwrap()
            .remove("same_verify_recovery");
        assert_eq!(summary, original);
    }
}

#[test]
fn all_required_comparisons_are_needed_for_pass() {
    let mut report = Report::default();
    for prefix in [1, 2] {
        for ordinal in 0..48 {
            for component in ["state", "history"] {
                let physical = ordinal + ordinal / 3;
                report
                    .compare(
                        format!("prefix{prefix}/layer{physical}/{component}"),
                        (&[7], &[7]),
                        true,
                    )
                    .unwrap();
            }
        }
    }
    report.finish(Ok(()));
    assert_eq!(report.status, Status::Pass);
    assert_eq!(
        (
            report.attempted,
            report.passed,
            report.failed,
            report.not_run
        ),
        (192, 192, 0, 0)
    );
    assert_eq!(report.value()["passing_arrays_retained"], false);
}

#[test]
fn duplicate_required_layer_cannot_replace_missing_layer() {
    let mut report = Report::default();
    report
        .compare("prefix1/layer0/state".to_owned(), (&[1], &[1]), true)
        .unwrap();
    let result = report.compare("prefix1/layer0/state".to_owned(), (&[1], &[1]), true);
    report.finish(result);
    assert_eq!(report.status, Status::Invalid);
    assert_eq!(report.not_run, 191);
}
