use super::*;

fn names() -> Vec<String> {
    (1..=5)
        .flat_map(|prefix| {
            (0..48).flat_map(move |ordinal| {
                ["state", "history"].map(|component| {
                    format!("prefix{prefix}/layer{}/{component}", ordinal + ordinal / 3)
                })
            })
        })
        .collect()
}

#[test]
fn n5_all_480_ordered_identities_are_required_and_extra_is_invalid() {
    let mut report = Report::for_width(Width::Five);
    for name in names() {
        report.compare(name, (&[1], &[1]), true).unwrap();
    }
    let result = report.compare("prefix6/layer0/state".to_owned(), (&[1], &[1]), true);
    report.finish(result);
    assert_eq!(report.status, Status::Invalid);
    assert_eq!(
        (
            report.required,
            report.attempted,
            report.passed,
            report.not_run
        ),
        (480, 480, 480, 0)
    );
}

#[test]
fn n5_complete_comparisons_pass_without_changing_legacy_fields() {
    let original =
        json!({"cases": [{"passed": false}], "all_passed": false, "native_mtp_admitted": false});
    let mut summary = original.clone();
    let mut report = Report::for_width(Width::Five);
    for name in names() {
        report.compare(name, (&[1], &[1]), true).unwrap();
    }
    report.finish(Ok(()));
    attach(&mut summary, &report);
    assert_eq!(report.status, Status::Pass);
    assert_eq!(report.value()["state_history_comparisons"]["pass"], 480);
    summary
        .as_object_mut()
        .unwrap()
        .remove("same_verify_recovery");
    assert_eq!(summary, original);
}

#[test]
fn n5_each_omission_is_invalid_and_accounts_for_all_remaining_work() {
    let names = names();
    for missing in 0..480 {
        let mut report = Report::for_width(Width::Five);
        let result = names
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != missing)
            .try_for_each(|(_, name)| report.compare(name.clone(), (&[1], &[1]), true));
        report.finish(result);
        assert_eq!(report.status, Status::Invalid);
        assert_eq!((report.attempted, report.not_run), (missing, 480 - missing));
    }
}

#[test]
fn n5_duplicate_and_reordered_identities_are_invalid() {
    for replacement in [
        "prefix1/layer0/state",
        "prefix1/layer1/state",
        "prefix2/layer0/history",
    ] {
        let mut report = Report::for_width(Width::Five);
        report
            .compare("prefix1/layer0/state".to_owned(), (&[1], &[1]), true)
            .unwrap();
        let result = report.compare(replacement.to_owned(), (&[1], &[1]), true);
        report.finish(result);
        assert_eq!(report.status, Status::Invalid);
        assert_eq!(report.not_run, 479);
    }
}

#[test]
fn n5_each_mismatch_or_nonfinite_actual_counts_attempted_failure() {
    let names = names();
    for failed_index in 0..480 {
        let mut report = Report::for_width(Width::Five);
        for name in &names[..failed_index] {
            report.compare(name.clone(), (&[1], &[1]), true).unwrap();
        }
        let actual = if failed_index.is_multiple_of(2) {
            f32::NAN
        } else {
            1.0
        };
        let result = report.compare_finite(
            names[failed_index].clone(),
            (&0_f32.to_le_bytes(), &actual.to_le_bytes()),
            4,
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
            (failed_index + 1, failed_index, 1, 479 - failed_index)
        );
    }
}

#[test]
fn n5_nonfinite_reference_is_invalid_and_finalization_preserves_primary() {
    let mut report = Report::for_width(Width::Five);
    let result = report.compare_finite(
        names()[0].clone(),
        (&f32::NAN.to_le_bytes(), &0_f32.to_le_bytes()),
        4,
    );
    report.finish(result);
    let cause = report.cause.clone();
    report.finish(Ok(()));
    assert_eq!(report.status, Status::Invalid);
    assert_eq!(report.cause, cause);
    assert_eq!((report.attempted, report.not_run), (0, 480));
}
