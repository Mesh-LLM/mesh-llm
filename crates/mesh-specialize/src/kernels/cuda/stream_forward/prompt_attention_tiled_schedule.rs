//! Process-fixed opt-in for the unrolled-staging prompt attention candidate
//! `attention_prompt_bf16_tiled` (same ABI, grid, block and shared bytes as the
//! pipelined kernel). Unset means off; the default prompt path is unchanged.
use anyhow::{Result, anyhow, bail};
use std::{ffi::OsStr, sync::OnceLock};

pub(super) const ENV: &str = "MESH_SPECIALIZE_PROMPT_ATTENTION_TILED";

fn parse(value: Option<&OsStr>) -> Result<bool> {
    match value {
        None => Ok(false),
        Some(value) => match value.to_str() {
            Some("off") => Ok(false),
            Some("on") => Ok(true),
            Some(other) => bail!("{ENV} must be off or on, got {other:?}"),
            None => bail!("{ENV} must be valid Unicode, got {value:?}"),
        },
    }
}

/// Whether the tiled candidate is selected. Fixed for the process, including malformed input.
pub(super) fn current() -> Result<bool> {
    static TILED: OnceLock<Result<bool, String>> = OnceLock::new();
    match TILED
        .get_or_init(|| parse(std::env::var_os(ENV).as_deref()).map_err(|error| error.to_string()))
    {
        Ok(tiled) => Ok(*tiled),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

#[cfg(test)]
mod tests {
    use super::parse;
    use std::ffi::OsStr;

    #[test]
    fn defaults_off_when_unset() {
        assert!(!parse(None).unwrap());
    }

    #[test]
    fn parses_off_and_on() {
        assert!(!parse(Some(OsStr::new("off"))).unwrap());
        assert!(parse(Some(OsStr::new("on"))).unwrap());
    }

    #[test]
    fn rejects_empty_and_unknown_values() {
        for junk in [
            "", "ON", "Off", "on ", " on", "1", "true", "tiled", "default",
        ] {
            assert!(parse(Some(OsStr::new(junk))).is_err(), "{junk:?}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn rejects_non_unicode_values() {
        use std::os::unix::ffi::OsStrExt;
        let value = OsStr::from_bytes(b"o\xffn");
        let error = parse(Some(value)).unwrap_err().to_string();
        assert!(error.contains("valid Unicode"), "{error}");
    }
}
