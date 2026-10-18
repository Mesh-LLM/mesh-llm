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
