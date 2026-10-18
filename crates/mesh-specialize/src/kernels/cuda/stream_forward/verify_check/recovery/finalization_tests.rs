use super::*;
use crate::kernels::stream_verify_check::{
    recovery_capture_contract::Width,
    recovery_lease::{can_release, drained},
    recovery_report::{Status, behavior::observed, failure::Evidence},
};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

struct OwnedTrial {
    events: Rc<RefCell<Vec<&'static str>>>,
    stream_fails: bool,
    context_fails: bool,
    record_fails: bool,
    completed: Cell<bool>,
}

impl OwnedTrial {
    fn new(events: &Rc<RefCell<Vec<&'static str>>>) -> Self {
        Self {
            events: Rc::clone(events),
            stream_fails: false,
            context_fails: false,
            record_fails: false,
            completed: Cell::new(false),
        }
    }
}

impl TrialReadback for OwnedTrial {
    fn drain(&self) -> Result<()> {
        self.events
            .borrow_mut()
            .extend(["stream drain", "context drain"]);
        assert!(can_release(!self.stream_fails, !self.context_fails));
        self.completed.set(true);
        drained(
            Ok(()),
            (
                if self.stream_fails {
                    Err(anyhow::anyhow!("stream drain failure"))
                } else {
                    Ok(())
                },
                if self.context_fails {
                    Err(anyhow::anyhow!("context drain failure"))
                } else {
                    Ok(())
                },
            ),
        )
    }

    fn raw_evidence(&self) -> Result<Value> {
        assert!(self.completed.get());
        self.events.borrow_mut().push("raw retention");
        let mut evidence = Evidence::new(0);
        evidence.add("actual_state", Ok(vec![1, 2, 3, 4]));
        evidence.add(
            "production_record_with_padding",
            if self.record_fails {
                Err(anyhow::anyhow!("record unavailable"))
            } else {
                Ok(vec![5, 6])
            },
        );
        Ok(evidence.value())
    }
}

impl Drop for OwnedTrial {
    fn drop(&mut self) {
        self.events.borrow_mut().push("owner release");
    }
}

fn completed_report(width: Width) -> Report {
    let mut report = Report::for_width(width);
    for prefix in 1..=width.rows() {
        for ordinal in 0..48 {
            for component in ["state", "history"] {
                report
                    .compare(
                        format!("prefix{prefix}/layer{}/{component}", ordinal + ordinal / 3),
                        (&[7], &[7]),
                        true,
                    )
                    .unwrap();
            }
        }
    }
    report
}

#[test]
fn trial_finalization_retains_before_release_when_successful_work_has_drain_error() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let mut owner = OwnedTrial::new(&events);
    owner.stream_fails = true;
    let mut completion = Completion::default();
    let mut report = completed_report(Width::Five);

    let result = finish_trial(&mut completion, Ok(()), (&mut report, &owner));
    report.finish(result);
    drop(owner);

    assert_eq!(
        *events.borrow(),
        [
            "stream drain",
            "context drain",
            "raw retention",
            "owner release"
        ]
    );
    assert_eq!(report.status, Status::Fail);
    assert_eq!(
        (
            report.attempted,
            report.passed,
            report.failed,
            report.not_run
        ),
        (480, 480, 0, 0)
    );
    assert_eq!(report.first_failure.unwrap()["raw_bytes"], 6);
    assert!(completion.closed);
}

#[test]
fn trial_finalization_retains_regenerated_forward_error_without_manual_retention() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let owner = OwnedTrial::new(&events);
    let mut completion = Completion::default();
    let mut report = Report::for_width(Width::Five);

    let result = finish_trial(
        &mut completion,
        Err::<(), _>(anyhow::anyhow!("regenerated forward failure")),
        (&mut report, &owner),
    );
    report.finish(result);
    drop(owner);

    assert_eq!(
        *events.borrow(),
        [
            "stream drain",
            "context drain",
            "raw retention",
            "owner release"
        ]
    );
    assert_eq!(report.status, Status::Invalid);
    assert_eq!((report.attempted, report.not_run), (0, 480));
    assert_eq!(
        report.first_failure.unwrap()["available_raw"][0]["little_endian_hex"],
        "01020304"
    );
}

#[test]
fn trial_finalization_preserves_primary_cleanup_and_secondary_read_failure() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let mut owner = OwnedTrial::new(&events);
    owner.context_fails = true;
    owner.record_fails = true;
    let mut completion = Completion::default();
    let mut report = Report::for_width(Width::Five);

    let result = finish_trial(
        &mut completion,
        observed(false, "operation failure"),
        (&mut report, &owner),
    );
    let primary = result.unwrap_err();
    assert_eq!(primary.root_cause().to_string(), "operation failure");
    report.finish(Err(primary));

    assert!(
        report
            .cause
            .as_ref()
            .unwrap()
            .contains("context drain failure")
    );
    assert!(
        !report
            .cause
            .as_ref()
            .unwrap()
            .contains("record unavailable")
    );
    assert!(
        report
            .retention_error
            .as_ref()
            .unwrap()
            .contains("record unavailable")
    );
    assert_eq!(report.first_failure.unwrap()["raw_bytes"], 4);
}

#[test]
fn trial_finalization_does_not_read_or_replace_existing_first_evidence() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let owner = OwnedTrial::new(&events);
    let mut report = Report::for_width(Width::Five);
    report.first_failure = Some(serde_json::json!({"first": "original"}));
    report.retention_error = Some("original read failure".to_owned());
    let before = (report.first_failure.clone(), report.retention_error.clone());
    let mut completion = Completion::default();

    let result = finish_trial(
        &mut completion,
        observed(false, "operation failure"),
        (&mut report, &owner),
    );
    report.finish(result);
    drop(owner);

    assert_eq!((report.first_failure, report.retention_error), before);
    assert_eq!(
        *events.borrow(),
        ["stream drain", "context drain", "owner release"]
    );
}

#[test]
fn trial_finalization_success_has_no_readback_and_preserves_report_fields() {
    for width in [Width::Two, Width::Five] {
        let events = Rc::new(RefCell::new(Vec::new()));
        let owner = OwnedTrial::new(&events);
        let mut report = completed_report(width);
        let before = report.value();
        let mut completion = Completion::default();

        let output = finish_trial(&mut completion, Ok(17), (&mut report, &owner)).unwrap();

        assert_eq!(output, 17);
        assert_eq!(report.value(), before);
        report.finish(Ok(()));
        assert_eq!(report.status, Status::Pass);
        assert_eq!(*events.borrow(), ["stream drain", "context drain"]);
    }
}

#[test]
fn trial_finalization_never_reads_when_both_completion_boundaries_fail() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let mut owner = OwnedTrial::new(&events);
    owner.stream_fails = true;
    owner.context_fails = true;
    let mut completion = Completion::default();
    let mut report = Report::for_width(Width::Five);

    let stopped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        finish_trial(&mut completion, Ok(()), (&mut report, &owner))
    }));

    assert!(stopped.is_err());
    assert_eq!(*events.borrow(), ["stream drain", "context drain"]);
    assert!(report.first_failure.is_none());
    assert!(!completion.closed);
}
