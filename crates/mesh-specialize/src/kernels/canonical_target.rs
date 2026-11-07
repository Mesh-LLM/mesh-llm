//! Explicit target-verification arithmetic experiment. Default execution is unchanged.
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub const ENV: &str = "MESH_SPECIALIZE_CANONICAL_TARGET";
pub const GDN_INPUT_ENV: &str = "MESH_SPECIALIZE_GDN_CANONICAL_INPUT";
pub const GDN_OUTPUT_ENV: &str = "MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT";
pub const GDN_LAYER0_MLP_ENV: &str = "MESH_SPECIALIZE_GDN_LAYER0_MLP";
pub const GDN_VERIFY_MLP_ENV: &str = "MESH_SPECIALIZE_GDN_VERIFY_MLP";
pub const VERIFY_SHARED_SWIGLU_ENV: &str = "MESH_SPECIALIZE_VERIFY_SHARED_SWIGLU";
pub const GDN_VERIFY_ATTENTION_ENV: &str = "MESH_SPECIALIZE_GDN_VERIFY_ATTENTION";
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

fn parse_gdn_input(value: Option<&std::ffi::OsStr>) -> Result<bool> {
    match value {
        None => Ok(false),
        Some(value) if value == "off" => Ok(false),
        Some(value) if value == "on" => Ok(true),
        Some(value) => bail!("{GDN_INPUT_ENV} must be off or on (found {value:?})"),
    }
}

/// Independent, process-fixed input-only experiment; never enables full canonical.
pub fn gdn_input_enabled() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    MODE.get_or_init(|| {
        parse_gdn_input(std::env::var_os(GDN_INPUT_ENV).as_deref())
            .map_err(|error| error.to_string())
    })
    .clone()
    .map_err(anyhow::Error::msg)
}

fn parse_gdn_output(value: Option<&std::ffi::OsStr>, input: bool) -> Result<bool> {
    match value {
        None => Ok(false),
        Some(value) if value == "off" => Ok(false),
        Some(value) if value == "on" && input => Ok(true),
        Some(value) if value == "on" => {
            bail!("{GDN_OUTPUT_ENV}=on requires {GDN_INPUT_ENV}=on")
        }
        Some(value) => bail!("{GDN_OUTPUT_ENV} must be off or on (found {value:?})"),
    }
}

/// Independent output discriminator; input-only execution remains reproducible.
pub fn gdn_output_enabled() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    MODE.get_or_init(|| {
        gdn_input_enabled()
            .and_then(|input| parse_gdn_output(std::env::var_os(GDN_OUTPUT_ENV).as_deref(), input))
            .map_err(|error| error.to_string())
    })
    .clone()
    .map_err(anyhow::Error::msg)
}

fn parse_layer0_mlp(value: Option<&std::ffi::OsStr>, input: bool) -> Result<bool> {
    match value {
        None => Ok(false),
        Some(value) if value == "off" => Ok(false),
        Some(value) if value == "on" && input => Ok(true),
        Some(value) if value == "on" => {
            bail!("{GDN_LAYER0_MLP_ENV}=on requires {GDN_INPUT_ENV}=on")
        }
        Some(value) => bail!("{GDN_LAYER0_MLP_ENV} must be off or on (found {value:?})"),
    }
}

pub fn layer0_mlp_enabled() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    MODE.get_or_init(|| {
        gdn_input_enabled()
            .and_then(|input| {
                parse_layer0_mlp(std::env::var_os(GDN_LAYER0_MLP_ENV).as_deref(), input)
            })
            .map_err(|error| error.to_string())
    })
    .clone()
    .map_err(anyhow::Error::msg)
}

fn parse_verify_mlp(value: Option<&std::ffi::OsStr>, input: bool, output: bool) -> Result<bool> {
    match value {
        None => Ok(false),
        Some(value) if value == "off" => Ok(false),
        Some(value) if value == "on" && input && output => Ok(true),
        Some(value) if value == "on" => {
            bail!("{GDN_VERIFY_MLP_ENV}=on requires {GDN_INPUT_ENV}=on and {GDN_OUTPUT_ENV}=on")
        }
        Some(value) => bail!("{GDN_VERIFY_MLP_ENV} must be off or on (found {value:?})"),
    }
}

pub fn verify_mlp_enabled() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    MODE.get_or_init(|| {
        (|| {
            parse_verify_mlp(
                std::env::var_os(GDN_VERIFY_MLP_ENV).as_deref(),
                gdn_input_enabled()?,
                gdn_output_enabled()?,
            )
        })()
        .map_err(|error| error.to_string())
    })
    .clone()
    .map_err(anyhow::Error::msg)
}

fn parse_verify_shared_swiglu(
    value: Option<&std::ffi::OsStr>,
    parents: [bool; 3],
    canonical: bool,
) -> Result<bool> {
    match value {
        None => Ok(false),
        Some(value) if value == "off" => Ok(false),
        Some(value) if value == "on" && !canonical && parents.into_iter().all(|on| on) => Ok(true),
        Some(value) if value == "on" => bail!(
            "{VERIFY_SHARED_SWIGLU_ENV}=on requires {GDN_INPUT_ENV}=on, {GDN_OUTPUT_ENV}=on, {GDN_VERIFY_MLP_ENV}=on and {ENV}=off"
        ),
        Some(value) => bail!("{VERIFY_SHARED_SWIGLU_ENV} must be off or on (found {value:?})"),
    }
}

pub fn verify_shared_swiglu_enabled() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    MODE.get_or_init(|| {
        (|| {
            parse_verify_shared_swiglu(
                std::env::var_os(VERIFY_SHARED_SWIGLU_ENV).as_deref(),
                [
                    gdn_input_enabled()?,
                    gdn_output_enabled()?,
                    verify_mlp_enabled()?,
                ],
                enabled()?,
            )
        })()
        .map_err(|error| error.to_string())
    })
    .clone()
    .map_err(anyhow::Error::msg)
}

fn parse_verify_attention(value: Option<&std::ffi::OsStr>, parents: [bool; 3]) -> Result<bool> {
    match value {
        None => Ok(false),
        Some(value) if value == "off" => Ok(false),
        Some(value) if value == "on" && parents.into_iter().all(|on| on) => Ok(true),
        Some(value) if value == "on" => bail!(
            "{GDN_VERIFY_ATTENTION_ENV}=on requires {GDN_INPUT_ENV}=on, {GDN_OUTPUT_ENV}=on and {GDN_VERIFY_MLP_ENV}=on"
        ),
        Some(value) => bail!("{GDN_VERIFY_ATTENTION_ENV} must be off or on (found {value:?})"),
    }
}

pub fn verify_attention_enabled() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    MODE.get_or_init(|| {
        (|| {
            parse_verify_attention(
                std::env::var_os(GDN_VERIFY_ATTENTION_ENV).as_deref(),
                [
                    gdn_input_enabled()?,
                    gdn_output_enabled()?,
                    verify_mlp_enabled()?,
                ],
            )
        })()
        .map_err(|error| error.to_string())
    })
    .clone()
    .map_err(anyhow::Error::msg)
}

/// The caller supplies the actual forward role, not a row-count approximation.
pub const fn applies(enabled: bool, verify: bool, rows: usize) -> bool {
    enabled && verify && rows >= 2 && rows <= 5
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_shared_swiglu_requires_coherent_mlp_and_excludes_global_canonical() {
        use std::ffi::OsStr;
        for bits in 0..8 {
            let parents = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0];
            for canonical in [false, true] {
                assert!(!parse_verify_shared_swiglu(None, parents, canonical).unwrap());
                assert!(
                    !parse_verify_shared_swiglu(Some(OsStr::new("off")), parents, canonical)
                        .unwrap()
                );
                assert_eq!(
                    parse_verify_shared_swiglu(Some(OsStr::new("on")), parents, canonical).is_ok(),
                    bits == 7 && !canonical
                );
                for bad in ["", "ON", "true", "1", " on", "off "] {
                    assert!(
                        parse_verify_shared_swiglu(Some(OsStr::new(bad)), parents, canonical)
                            .is_err()
                    );
                }
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn verify_shared_swiglu_rejects_non_unicode() {
        use std::{ffi::OsStr, os::unix::ffi::OsStrExt};
        assert!(
            parse_verify_shared_swiglu(Some(OsStr::from_bytes(&[0xff])), [true; 3], false).is_err()
        );
    }

    #[test]
    fn verify_attention_defaults_off_and_requires_all_three_parents() {
        use std::ffi::OsStr;
        for bits in 0..8 {
            let parents = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0];
            assert!(!parse_verify_attention(None, parents).unwrap());
            assert!(!parse_verify_attention(Some(OsStr::new("off")), parents).unwrap());
            assert_eq!(
                parse_verify_attention(Some(OsStr::new("on")), parents).is_ok(),
                bits == 7
            );
            for bad in ["", "ON", "true", "1", " on", "off "] {
                assert!(parse_verify_attention(Some(OsStr::new(bad)), parents).is_err());
            }
        }
        assert!(parse_verify_attention(Some(OsStr::new("on")), [true; 3]).unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn verify_attention_rejects_non_unicode() {
        use std::{ffi::OsStr, os::unix::ffi::OsStrExt};
        assert!(parse_verify_attention(Some(OsStr::from_bytes(&[0xff])), [true; 3]).is_err());
    }

    #[test]
    fn verify_mlp_defaults_off_requires_both_parents_and_rejects_unknown() {
        use std::ffi::OsStr;
        for input in [false, true] {
            for output in [false, true] {
                assert!(!parse_verify_mlp(None, input, output).unwrap());
                assert!(!parse_verify_mlp(Some(OsStr::new("off")), input, output).unwrap());
                assert_eq!(
                    parse_verify_mlp(Some(OsStr::new("on")), input, output).is_ok(),
                    input && output
                );
                for bad in ["", "ON", "1", "true", " on", "off "] {
                    assert!(parse_verify_mlp(Some(OsStr::new(bad)), input, output).is_err());
                }
            }
        }
        assert!(parse_verify_mlp(Some(OsStr::new("on")), true, true).unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn verify_mlp_rejects_non_unicode() {
        use std::{ffi::OsStr, os::unix::ffi::OsStrExt};
        assert!(parse_verify_mlp(Some(OsStr::from_bytes(&[0xff])), true, true).is_err());
    }

    #[test]
    fn layer0_mlp_is_default_off_and_requires_input_not_output() {
        use std::ffi::OsStr;
        for input in [false, true] {
            assert!(!parse_layer0_mlp(None, input).unwrap());
            assert!(!parse_layer0_mlp(Some(OsStr::new("off")), input).unwrap());
            assert_eq!(
                parse_layer0_mlp(Some(OsStr::new("on")), input).is_ok(),
                input
            );
            for bad in ["", "ON", "1", "true", " on", "off "] {
                assert!(parse_layer0_mlp(Some(OsStr::new(bad)), input).is_err());
            }
        }
        assert!(parse_layer0_mlp(Some(OsStr::new("on")), true).unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn layer0_mlp_rejects_non_unicode() {
        use std::{ffi::OsStr, os::unix::ffi::OsStrExt};
        assert!(parse_layer0_mlp(Some(OsStr::from_bytes(&[0xff])), true).is_err());
    }

    #[test]
    fn gdn_output_defaults_off_and_requires_explicit_input() {
        use std::ffi::OsStr;
        for input in [false, true] {
            assert!(!parse_gdn_output(None, input).unwrap());
            assert!(!parse_gdn_output(Some(OsStr::new("off")), input).unwrap());
            assert_eq!(
                parse_gdn_output(Some(OsStr::new("on")), input).is_ok(),
                input
            );
            for bad in ["", "true", "1", "ON", " on", "off "] {
                assert!(parse_gdn_output(Some(OsStr::new(bad)), input).is_err());
            }
        }
        assert!(parse_gdn_output(Some(OsStr::new("on")), true).unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn gdn_output_rejects_non_unicode() {
        use std::{ffi::OsStr, os::unix::ffi::OsStrExt};
        assert!(parse_gdn_output(Some(OsStr::from_bytes(&[0xff])), true).is_err());
    }

    #[test]
    fn gdn_input_is_independent_strict_and_default_off() {
        use std::ffi::OsStr;
        assert!(!parse_gdn_input(None).unwrap());
        assert!(!parse_gdn_input(Some(OsStr::new("off"))).unwrap());
        assert!(parse_gdn_input(Some(OsStr::new("on"))).unwrap());
        for bad in ["", "1", "true", "ON", " on", "off "] {
            assert!(parse_gdn_input(Some(OsStr::new(bad))).is_err());
        }
        for enabled in [false, true] {
            for verify in [false, true] {
                for rows in 0..=2048 {
                    assert_eq!(
                        applies(enabled, verify, rows),
                        enabled && verify && (2..=5).contains(&rows)
                    );
                }
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn gdn_input_rejects_non_unicode() {
        use std::{ffi::OsStr, os::unix::ffi::OsStrExt};
        assert!(parse_gdn_input(Some(OsStr::from_bytes(&[0xff]))).is_err());
    }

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
