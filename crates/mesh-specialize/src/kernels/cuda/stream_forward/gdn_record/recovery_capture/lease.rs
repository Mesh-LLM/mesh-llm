use anyhow::Result;
use std::cell::RefCell;

#[derive(Default)]
pub(crate) struct Completion {
    pub(crate) closed: bool,
}

impl Completion {
    pub(crate) fn finish<T>(&mut self, operation: Result<T>, completion: Result<()>) -> Result<T> {
        self.closed = true;
        drained(operation, (completion, Ok(())))
    }
}

pub(crate) fn can_release(stream_completed: bool, context_completed: bool) -> bool {
    stream_completed || context_completed
}

pub(crate) fn release<T>(slot: &RefCell<Option<T>>, drained: Result<()>) -> Result<()> {
    slot.borrow_mut().take();
    drained
}

pub(crate) fn drained<T>(operation: Result<T>, drains: (Result<()>, Result<()>)) -> Result<T> {
    let (stream, context) = drains;
    let synchronized = match (stream, context) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(error), Ok(())) => Err(error),
        (Ok(()), Err(error)) => Err(error),
        (Err(error), Err(context)) => {
            Err(error.context(format!("context drain also failed: {context:#}")))
        }
    };
    match (operation, synchronized) {
        (Ok(output), Ok(())) => Ok(output),
        (Err(error), Ok(())) => Err(error),
        (Ok(_), Err(error)) => Err(
            crate::kernels::stream_verify_check::recovery_report::behavior::failed(
                error.context("recovery drain failed"),
            ),
        ),
        (Err(error), Err(drain)) => {
            let behavioral = drain.chain().any(|cause| cause.is::<crate::kernels::stream_verify_check::recovery_report::behavior::ObservedFailure>());
            let combined = error.context(format!("recovery drain also failed: {drain:#}"));
            if behavioral {
                Err(
                    crate::kernels::stream_verify_check::recovery_report::behavior::failed(
                        combined,
                    ),
                )
            } else {
                Err(combined)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn both_failed_drains_forbid_releasing_source_and_capture_owners() {
        let results = [(true, true), (true, false), (false, true), (false, false)]
            .map(|(stream, context)| can_release(stream, context));
        assert_eq!(results, [true, true, true, false]);
    }

    #[test]
    fn drain_results_preserve_operation_and_both_cleanup_causes() {
        let result = drained::<()>(
            Err(anyhow::anyhow!("launch failed")),
            (
                Err(anyhow::anyhow!("stream failed")),
                Err(anyhow::anyhow!("context failed")),
            ),
        );
        let cause = format!("{:#}", result.unwrap_err());
        assert!(
            cause.contains("launch failed")
                && cause.contains("stream failed")
                && cause.contains("context failed")
        );
    }

    #[test]
    fn output_owner_is_released_only_after_drains_on_error() {
        struct Owner<'a>(&'a Cell<bool>);
        impl Drop for Owner<'_> {
            fn drop(&mut self) {
                self.0.set(true);
            }
        }
        let released = Cell::new(false);
        let owner = Owner(&released);
        let stream = {
            assert!(!released.get());
            Err(anyhow::anyhow!("stream"))
        };
        let context = {
            assert!(!released.get());
            Ok(())
        };
        let result = drained(Ok(owner), (stream, context));
        assert!(result.is_err());
        assert!(released.get());
    }

    #[test]
    fn output_owner_remains_live_after_successful_drains() {
        let result = drained(Ok(vec![7]), (Ok(()), Ok(())));
        assert_eq!(result.unwrap(), [7]);
    }

    #[test]
    fn capture_lease_is_cleared_after_success_or_failed_drain() {
        for fails in [false, true] {
            let slot = RefCell::new(Some(vec![7]));
            let drain = if fails {
                Err(anyhow::anyhow!("drain"))
            } else {
                Ok(())
            };
            let result = release(&slot, drain);
            assert_eq!(result.is_err(), fails);
            assert!(slot.borrow().is_none());
        }
    }
}

#[cfg(test)]
#[path = "cleanup_tests.rs"]
mod cleanup_tests;
