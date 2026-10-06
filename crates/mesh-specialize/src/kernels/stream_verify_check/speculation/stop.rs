//! `MESH_SPECIALIZE_SPECULATION_STOP=none|eos` for the stream speculative decode.
//!
//! Absent or `none` decodes exactly the requested output, ignoring EOS, as every
//! timed run so far did. `eos` ends both the reference and the speculative decode
//! at the first Qwen EOS token (inclusive), including one accepted mid-round.

use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub const ENV: &str = "MESH_SPECIALIZE_SPECULATION_STOP";

/// Qwen end-of-turn and end-of-text IDs in the 248,320-row target vocabulary.
pub const QWEN_EOS_TOKENS: [u32; 2] = [248_044, 248_046];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    None,
    Eos,
}

impl Stop {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Eos => "eos",
        }
    }

    /// Token IDs that end the decode once emitted.
    pub fn tokens(self) -> &'static [u32] {
        match self {
            Self::None => &[],
            Self::Eos => &QWEN_EOS_TOKENS,
        }
    }
}

fn parse(value: Option<&str>) -> Result<Stop> {
    match value {
        None | Some("none") => Ok(Stop::None),
        Some("eos") => Ok(Stop::Eos),
        Some(other) => bail!("{ENV} must be none or eos (found {other:?})"),
    }
}

/// Read once per process; absent means none.
pub fn current() -> Result<Stop> {
    static VALUE: OnceLock<Result<Stop, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            let parsed = match std::env::var(ENV) {
                Ok(value) => parse(Some(&value)),
                Err(std::env::VarError::NotPresent) => parse(None),
                Err(error) => Err(anyhow!("{ENV} is not valid Unicode: {error}")),
            };
            parsed.map_err(|error| error.to_string())
        })
        .clone()
        .map_err(|message| anyhow!(message))
}

#[cfg(test)]
mod tests {
    use super::{QWEN_EOS_TOKENS, Stop, parse};

    #[test]
    fn absent_and_none_ignore_eos() {
        assert_eq!(parse(None).unwrap(), Stop::None);
        assert_eq!(parse(Some("none")).unwrap(), Stop::None);
        assert!(Stop::None.tokens().is_empty());
    }

    #[test]
    fn eos_selects_the_qwen_stop_ids() {
        assert_eq!(parse(Some("eos")).unwrap(), Stop::Eos);
        assert_eq!(Stop::Eos.tokens(), QWEN_EOS_TOKENS);
    }

    #[test]
    fn unknown_values_are_rejected() {
        for value in ["", "EOS", "off", "eos "] {
            assert!(parse(Some(value)).is_err(), "{value:?}");
        }
    }
}
