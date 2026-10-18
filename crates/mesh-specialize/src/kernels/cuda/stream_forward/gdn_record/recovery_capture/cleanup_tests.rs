use super::{Completion, drained};
use crate::kernels::stream_verify_check::recovery_report::{Report, Status};
use std::{cell::RefCell, rc::Rc};

struct Owner(Rc<RefCell<Vec<&'static str>>>);

impl Drop for Owner {
    fn drop(&mut self) {
        self.0.borrow_mut().push("release");
    }
}

#[test]
fn repair_successful_operation_propagates_cleanup_failure_before_release() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let owner = Owner(Rc::clone(&events));
    let mut completion = Completion::default();
    let mut report = Report::default();
    for prefix in [1, 2] {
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
    events.borrow_mut().push("stream failed");
    events.borrow_mut().push("context completed");
    let drain = drained(Ok(()), (Err(anyhow::anyhow!("stream failed")), Ok(())));

    let result = completion.finish(Ok(owner), drain);
    report.finish(result.map(drop));

    assert_eq!(report.status, Status::Fail);
    assert!(report.cause.unwrap().contains("stream failed"));
    assert_eq!(
        *events.borrow(),
        ["stream failed", "context completed", "release"]
    );
    assert!(completion.closed);
    assert_eq!(
        (report.attempted, report.passed, report.not_run),
        (192, 192, 0)
    );
}

#[test]
fn repair_operation_and_drain_failures_survive_later_success() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let owner = Owner(Rc::clone(&events));
    let mut completion = Completion::default();
    events
        .borrow_mut()
        .extend(["stream failed", "context completed"]);
    let drain = drained(Ok(()), (Err(anyhow::anyhow!("stream failed")), Ok(())));

    let first = completion.finish::<()>(Err(anyhow::anyhow!("operation failed")), drain);
    let result = drained(first, (Ok(()), Ok(())));
    drop(owner);

    let cause = format!("{:#}", result.unwrap_err());
    assert!(cause.contains("operation failed") && cause.contains("stream failed"));
    assert_eq!(
        *events.borrow(),
        ["stream failed", "context completed", "release"]
    );
}

#[test]
fn n5_each_capture_boundary_keeps_owners_through_drain_and_primary_through_retention() {
    use crate::kernels::stream_verify_check::{
        recovery_capture_contract::{Sequence, Width},
        recovery_report::failure,
    };
    for boundary in 0..192 {
        let mut sequence = Sequence::new(Width::Five);
        for completed in 0..boundary {
            sequence
                .accept(completed / 4, Width::Five.phases()[completed % 4])
                .unwrap();
        }
        let events = Rc::new(RefCell::new(Vec::new()));
        let owner = Owner(Rc::clone(&events));
        let mut completion = Completion::default();
        let mut report = Report::for_width(Width::Five);
        let primary = sequence.complete().unwrap_err();
        let original = primary.to_string();
        events
            .borrow_mut()
            .extend(["stream failed", "context completed"]);
        let result = completion.finish::<()>(
            Err(primary),
            drained(Ok(()), (Err(anyhow::anyhow!("stream failed")), Ok(()))),
        );
        let error = failure::retain(
            &mut report,
            result.unwrap_err(),
            Err(anyhow::anyhow!("raw read failed")),
        );
        report.finish(Err(error));
        drop(owner);
        assert_eq!(
            *events.borrow(),
            ["stream failed", "context completed", "release"]
        );
        assert!(report.cause.as_ref().unwrap().contains(&original));
        assert!(report.cause.as_ref().unwrap().contains("stream failed"));
        assert_eq!(report.retention_error.as_deref(), Some("raw read failed"));
        assert_eq!(report.not_run, 480);
    }
}

#[test]
fn n5_complete_comparisons_still_fail_on_cleanup() {
    use crate::kernels::stream_verify_check::recovery_capture_contract::Width;
    let mut report = Report::for_width(Width::Five);
    for prefix in 1..=5 {
        for ordinal in 0..48 {
            for component in ["state", "history"] {
                report
                    .compare(
                        format!("prefix{prefix}/layer{}/{component}", ordinal + ordinal / 3),
                        (&[1], &[1]),
                        true,
                    )
                    .unwrap();
            }
        }
    }
    let mut completion = Completion::default();
    report.finish(completion.finish(Ok(()), Err(anyhow::anyhow!("context drain failed"))));
    assert_eq!(report.status, Status::Fail);
    assert_eq!(
        (report.attempted, report.passed, report.not_run),
        (480, 480, 0)
    );
}
