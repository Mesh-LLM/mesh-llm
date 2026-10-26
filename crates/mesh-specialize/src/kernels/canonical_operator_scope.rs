//! Explicit diagnostic case selection. Never read by inference execution.
use anyhow::{Result, bail};

fn parse(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("full") => Ok(false),
        Some("safety") => Ok(true),
        Some(_) => bail!("MESH_SPECIALIZE_CANONICAL_CHECK_SCOPE must be full or safety"),
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn safety() -> Result<bool> {
    match std::env::var("MESH_SPECIALIZE_CANONICAL_CHECK_SCOPE") {
        Ok(value) => parse(Some(&value)),
        Err(std::env::VarError::NotPresent) => parse(None),
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_coverage_remains_default_and_unknown_scope_is_rejected() {
        assert!(!parse(None).unwrap());
        assert!(!parse(Some("full")).unwrap());
        assert!(parse(Some("safety")).unwrap());
        for invalid in ["", "on", "quick"] {
            assert!(parse(Some(invalid)).is_err());
        }
    }
}
