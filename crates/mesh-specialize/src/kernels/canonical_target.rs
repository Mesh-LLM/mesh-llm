//! Explicit target-verification arithmetic experiment. Default execution is unchanged.
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub const ENV: &str = "MESH_SPECIALIZE_CANONICAL_TARGET";
pub const SHARED_DOWN_ENV: &str = "MESH_SPECIALIZE_CANONICAL_SHARED_DOWN";
pub const SHARED_SWIGLU_ENV: &str = "MESH_SPECIALIZE_CANONICAL_SHARED_SWIGLU";
pub const SHARED_FP8_ENV: &str = "MESH_SPECIALIZE_CANONICAL_SHARED_FP8";

fn parse_shared_fp8(value: Option<&str>, canonical: bool) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") if canonical => Ok(true),
        Some("on") => bail!("{SHARED_FP8_ENV}=on requires {ENV}=on"),
        Some(other) => bail!("{SHARED_FP8_ENV} must be off or on (found {other:?})"),
    }
}

pub fn shared_fp8_enabled() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    match MODE.get_or_init(|| {
        let value = match std::env::var(SHARED_FP8_ENV) {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(error) => return Err(error.to_string()),
        };
        enabled()
            .and_then(|canonical| parse_shared_fp8(value.as_deref(), canonical))
            .map_err(|error| error.to_string())
    }) {
        Ok(mode) => Ok(*mode),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn parse_shared_swiglu(value: Option<&str>, canonical: bool) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") if canonical => Ok(true),
        Some("on") => bail!("{SHARED_SWIGLU_ENV}=on requires {ENV}=on"),
        Some(other) => bail!("{SHARED_SWIGLU_ENV} must be off or on (found {other:?})"),
    }
}

pub fn shared_swiglu_enabled() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    match MODE.get_or_init(|| {
        let value = match std::env::var(SHARED_SWIGLU_ENV) {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(error) => return Err(error.to_string()),
        };
        enabled()
            .and_then(|canonical| parse_shared_swiglu(value.as_deref(), canonical))
            .map_err(|error| error.to_string())
    }) {
        Ok(mode) => Ok(*mode),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn parse_shared_down(value: Option<&str>, canonical: bool) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") if canonical => Ok(true),
        Some("on") => bail!("{SHARED_DOWN_ENV}=on requires {ENV}=on"),
        Some(other) => bail!("{SHARED_DOWN_ENV} must be off or on (found {other:?})"),
    }
}

pub fn shared_down_enabled() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    match MODE.get_or_init(|| {
        let value = match std::env::var(SHARED_DOWN_ENV) {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(error) => return Err(error.to_string()),
        };
        enabled()
            .and_then(|canonical| parse_shared_down(value.as_deref(), canonical))
            .map_err(|error| error.to_string())
    }) {
        Ok(mode) => Ok(*mode),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn parse(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") => Ok(true),
        Some(other) => bail!("{ENV} must be off or on (found {other:?})"),
    }
}

pub fn enabled() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    match MODE.get_or_init(|| match std::env::var(ENV) {
        Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    }) {
        Ok(mode) => Ok(*mode),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

/// The caller supplies the actual forward role, not a row-count approximation.
pub const fn applies(enabled: bool, verify: bool, rows: usize) -> bool {
    enabled && verify && rows >= 2 && rows <= 5
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_role_excludes_prompt_and_singleton_forward() {
        for rows in 1..=2048 {
            assert!(!applies(true, false, rows));
            assert!(!applies(false, true, rows));
            assert_eq!(applies(true, true, rows), (2..=5).contains(&rows));
        }
    }

    #[test]
    fn canonical_selector_defaults_off_and_rejects_unknown() {
        assert!(!parse(None).unwrap());
        assert!(!parse(Some("off")).unwrap());
        assert!(parse(Some("on")).unwrap());
        for value in ["", "true", "1", "ON"] {
            assert!(parse(Some(value)).is_err());
        }
    }

    #[test]
    fn shared_down_requires_explicit_canonical_parent_and_known_value() {
        for canonical in [false, true] {
            assert!(!parse_shared_down(None, canonical).unwrap());
            assert!(!parse_shared_down(Some("off"), canonical).unwrap());
            for value in ["", "true", "ON", "1"] {
                assert!(parse_shared_down(Some(value), canonical).is_err());
            }
        }
        assert!(parse_shared_down(Some("on"), true).unwrap());
        assert!(parse_shared_down(Some("on"), false).is_err());
    }

    #[test]
    fn shared_fp8_requires_canonical_parent_and_known_value() {
        for canonical in [false, true] {
            assert!(!parse_shared_fp8(None, canonical).unwrap());
            assert!(!parse_shared_fp8(Some("off"), canonical).unwrap());
            for value in ["", "true", "ON", "1"] {
                assert!(parse_shared_fp8(Some(value), canonical).is_err());
            }
        }
        assert!(parse_shared_fp8(Some("on"), true).unwrap());
        assert!(parse_shared_fp8(Some("on"), false).is_err());
    }

    #[test]
    fn shared_swiglu_requires_canonical_parent_and_defaults_off() {
        // Given either parent mode, when resolving the child, then require explicit opt-in.
        for canonical in [false, true] {
            assert!(!parse_shared_swiglu(None, canonical).unwrap());
            assert!(!parse_shared_swiglu(Some("off"), canonical).unwrap());
            for value in ["", "true", "ON", "1"] {
                assert!(parse_shared_swiglu(Some(value), canonical).is_err());
            }
        }
        assert!(parse_shared_swiglu(Some("on"), true).unwrap());
        assert!(parse_shared_swiglu(Some("on"), false).is_err());
    }
}
