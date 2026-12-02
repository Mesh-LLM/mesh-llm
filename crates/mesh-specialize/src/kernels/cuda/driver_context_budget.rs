//! Optional target VMM page cap, fixed before the CUDA context has any owners.
use crate::engine::context_budget::ContextBudget;
use anyhow::{Context as _, Result, ensure};
use std::num::NonZeroUsize;

const ENV: &str = "MESH_SPECIALIZE_TARGET_VMM_BUDGET_BYTES";

fn parse(value: Option<&str>, storage: Option<&str>) -> Result<Option<ContextBudget>> {
    let Some(value) = value else {
        return Ok(None);
    };
    ensure!(
        !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()),
        "{ENV} must be a nonzero decimal byte count"
    );
    let bytes: usize = value.parse().with_context(|| format!("invalid {ENV}"))?;
    let bytes = NonZeroUsize::new(bytes).with_context(|| format!("{ENV} must be nonzero"))?;
    ensure!(
        storage == Some("paged"),
        "{ENV} requires MESH_SPECIALIZE_CONTEXT_STORAGE=paged"
    );
    Ok(Some(ContextBudget::new(bytes)))
}

pub(super) fn from_env() -> Result<Option<ContextBudget>> {
    let value = match std::env::var(ENV) {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let storage = match std::env::var("MESH_SPECIALIZE_CONTEXT_STORAGE") {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(error.into()),
    };
    parse(Some(&value), storage.as_deref())
}

impl super::Context {
    pub(in super::super) fn target_vmm_budget(&self) -> Option<&ContextBudget> {
        self.target_vmm_budget.as_ref()
    }

    /// Host-only snapshot of the owning ledger: (limit bytes, used bytes).
    /// None means no target VMM quota was installed, not zero usage.
    pub(in super::super) fn target_vmm_budget_usage(&self) -> Option<(usize, usize)> {
        self.target_vmm_budget
            .as_ref()
            .map(|budget| (budget.limit_bytes(), budget.used_bytes()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_cap_requires_digits_nonzero_and_paged_storage() {
        assert!(parse(None, None).unwrap().is_none());
        for value in ["", "0", " 8", "8 ", "+8", "-8", "off", "8KiB"] {
            assert!(parse(Some(value), Some("paged")).is_err());
        }
        assert!(parse(Some(&format!("{}0", usize::MAX)), Some("paged")).is_err());
        for storage in [None, Some("dense"), Some("other")] {
            assert!(parse(Some("8"), storage).is_err());
        }
        let budget = parse(Some("8"), Some("paged")).unwrap().unwrap();
        assert_eq!((budget.limit_bytes(), budget.used_bytes()), (8, 0));
    }
}
