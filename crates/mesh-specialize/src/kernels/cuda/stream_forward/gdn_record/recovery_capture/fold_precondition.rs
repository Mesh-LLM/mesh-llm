use anyhow::{Context as _, Result, ensure};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Recorded {
    pub(crate) rows: usize,
    pub(crate) base_past: usize,
    pub(crate) state: u64,
}

pub(crate) fn plan_fold(
    recorded: Option<Recorded>,
    accepted: usize,
    past: usize,
    state: u64,
) -> Result<usize> {
    let recorded = recorded.context("GDN fold requires a preceding recorded verify forward")?;
    ensure!(
        recorded.state == state,
        "GDN fold session differs from the recorded verify session"
    );
    ensure!(
        (1..=recorded.rows).contains(&accepted),
        "GDN fold rows {accepted} must be in 1..={}",
        recorded.rows
    );
    ensure!(
        recorded.base_past.checked_add(recorded.rows) == Some(past),
        "GDN fold cursor {past} differs from the recorded verify end {}",
        recorded.base_past + recorded.rows
    );
    Ok(recorded.base_past + accepted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrong_session_rejection_preserves_marker() {
        let recorded = Some(Recorded {
            rows: 2,
            base_past: 106,
            state: 256,
        });
        let before = recorded;
        let result = plan_fold(recorded, 1, 108, 512);
        assert!(result.is_err());
        assert_eq!(recorded, before);
    }

    #[test]
    fn stale_cursor_rejection_preserves_marker() {
        let recorded = Some(Recorded {
            rows: 2,
            base_past: 106,
            state: 256,
        });
        let before = recorded;
        let result = plan_fold(recorded, 1, 107, 256);
        assert!(result.is_err());
        assert_eq!(recorded, before);
    }

    #[test]
    fn consumed_record_rejects_fold_without_mutation() {
        let result = plan_fold(None, 1, 107, 256);
        assert!(result.is_err());
    }

    #[test]
    fn admitted_original_prefixes_rewind_to_expected_cursor() {
        let recorded = Some(Recorded {
            rows: 2,
            base_past: 106,
            state: 256,
        });
        let results = [1, 2].map(|prefix| plan_fold(recorded, prefix, 108, 256).unwrap());
        assert_eq!(results, [107, 108]);
    }

    #[test]
    fn n5_prefixes_use_full_width_marker_and_reject_wrong_or_stale_sessions() {
        let recorded = Some(Recorded {
            rows: 5,
            base_past: 106,
            state: 256,
        });
        for prefix in 1..=5 {
            assert_eq!(plan_fold(recorded, prefix, 111, 256).unwrap(), 106 + prefix);
        }
        for (prefix, past, state) in [(1, 111, 512), (1, 110, 256), (0, 111, 256), (6, 111, 256)] {
            let before = recorded;
            assert!(plan_fold(recorded, prefix, past, state).is_err());
            assert_eq!(recorded, before);
        }
    }
}
