//! Which plugin's deny answers the caller, and what that caller may read.
//!
//! A plugin's `reason` is written for the operator of the node it runs on, so
//! only that node's own callers read it. A mesh peer gets the host's fixed
//! text: the reason can name the operator's policy settings.

/// The deny that answers for a request when plugins deny it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DenySource {
    /// `403`, or `402` when the caller can satisfy the gate and retry.
    pub status: u16,
    pub plugin: String,
    pub reason: Option<String>,
}

impl DenySource {
    pub(crate) fn new(plugin: &str, status: Option<u16>, reason: Option<String>) -> Self {
        Self {
            status: status.unwrap_or(403),
            plugin: plugin.to_owned(),
            reason: reason.filter(|reason| !reason.trim().is_empty()),
        }
    }

    /// Lower wins: a hard 403 over a 402, then a deny that says why, then the
    /// plugin's name, so the order the plugins answered in does not matter.
    fn rank(&self) -> (bool, bool, &str) {
        (self.status != 403, self.reason.is_none(), &self.plugin)
    }

    pub(crate) fn merge(mine: Option<Self>, theirs: Option<Self>) -> Option<Self> {
        match (mine, theirs) {
            (Some(a), Some(b)) => Some(if b.rank() < a.rank() { b } else { a }),
            (a, b) => a.or(b),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deny(plugin: &str, status: Option<u16>, reason: Option<&str>) -> DenySource {
        DenySource::new(plugin, status, reason.map(str::to_owned))
    }

    fn winner(a: &DenySource, b: &DenySource) -> DenySource {
        let forward = DenySource::merge(Some(a.clone()), Some(b.clone()));
        let backward = DenySource::merge(Some(b.clone()), Some(a.clone()));
        assert_eq!(forward, backward, "answer order must not change the winner");
        forward.expect("two denies leave one")
    }

    #[test]
    fn a_hard_403_outranks_a_402_whatever_either_says() {
        let hard = deny("z", None, None);
        let soft = deny("a", Some(402), Some("pay first"));
        assert_eq!(winner(&hard, &soft), hard);
    }

    #[test]
    fn at_one_status_the_deny_with_a_reason_wins_then_the_lower_name() {
        let said = deny("z", None, Some("over the ceiling"));
        let silent = deny("a", None, None);
        assert_eq!(winner(&said, &silent), said);
        let other = deny("b", None, Some("not on the list"));
        assert_eq!(winner(&said, &other), other);
    }

    #[test]
    fn a_blank_reason_is_no_reason() {
        assert_eq!(deny("a", None, Some("  ")).reason, None);
    }
}
