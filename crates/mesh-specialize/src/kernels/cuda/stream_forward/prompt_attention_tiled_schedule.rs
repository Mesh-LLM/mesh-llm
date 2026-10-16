//! Process-fixed selection for unrolled-staging prompt attention
//! `attention_prompt_bf16_tiled` (same ABI, grid, block and shared bytes as the
//! pipelined kernel). Unset selects tiled when NInfer and pipeline are enabled;
//! explicit `off` restores the prior path, and explicit `on` requires both.
use super::prompt_attention_schedule::{self, Schedule as PromptSchedule};
use anyhow::{Result, anyhow, bail};
use std::{ffi::OsStr, sync::OnceLock};

pub(super) const ENV: &str = "MESH_SPECIALIZE_PROMPT_ATTENTION_TILED";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Default,
    Off,
    On,
}

impl Schedule {
    pub(super) fn resolve(self, prompt: PromptSchedule, pipeline: bool) -> Result<bool> {
        match self {
            Self::Default => Ok(prompt == PromptSchedule::Ninfer && pipeline),
            Self::Off => Ok(false),
            Self::On => {
                anyhow::ensure!(
                    prompt == PromptSchedule::Ninfer,
                    "{ENV}=on requires {}=ninfer",
                    prompt_attention_schedule::ENV
                );
                anyhow::ensure!(
                    pipeline,
                    "{ENV}=on conflicts with MESH_SPECIALIZE_PROMPT_ATTENTION_PIPELINE=off: the tiled kernel replaces the pipelined one"
                );
                Ok(true)
            }
        }
    }

    pub(super) fn env_value(self) -> Option<&'static str> {
        match self {
            Self::Default => None,
            Self::Off => Some("off"),
            Self::On => Some("on"),
        }
    }
}

fn parse(value: Option<&OsStr>) -> Result<Schedule> {
    match value {
        None => Ok(Schedule::Default),
        Some(value) => match value.to_str() {
            Some("off") => Ok(Schedule::Off),
            Some("on") => Ok(Schedule::On),
            Some(other) => bail!("{ENV} must be off or on, got {other:?}"),
            None => bail!("{ENV} must be valid Unicode, got {value:?}"),
        },
    }
}

/// Requested schedule. Fixed for the process, including malformed input.
pub(super) fn current() -> Result<Schedule> {
    static TILED: OnceLock<Result<Schedule, String>> = OnceLock::new();
    match TILED
        .get_or_init(|| parse(std::env::var_os(ENV).as_deref()).map_err(|error| error.to_string()))
    {
        Ok(tiled) => Ok(*tiled),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

#[cfg(test)]
mod tests {
    use super::{PromptSchedule, Schedule, parse};
    use std::ffi::OsStr;

    #[test]
    fn defaults_to_tiled_when_prerequisites_hold() {
        let schedule = parse(None).unwrap();
        let tiled = schedule.resolve(PromptSchedule::Ninfer, true).unwrap();
        assert!(tiled);
        assert_eq!(schedule.env_value(), None);
    }

    #[test]
    fn defaults_to_prior_path_when_prerequisites_are_incompatible() {
        let schedule = parse(None).unwrap();
        for (prompt, pipeline) in [
            (PromptSchedule::Baseline, true),
            (PromptSchedule::Ninfer, false),
            (PromptSchedule::Baseline, false),
        ] {
            assert!(!schedule.resolve(prompt, pipeline).unwrap());
        }
    }

    #[test]
    fn parses_off_and_on() {
        assert_eq!(parse(Some(OsStr::new("off"))).unwrap(), Schedule::Off);
        assert_eq!(parse(Some(OsStr::new("on"))).unwrap(), Schedule::On);
    }

    #[test]
    fn explicit_off_restores_prior_path() {
        let schedule = parse(Some(OsStr::new("off"))).unwrap();
        let tiled = schedule.resolve(PromptSchedule::Ninfer, true).unwrap();
        assert!(!tiled);
        assert_eq!(schedule.env_value(), Some("off"));
    }

    #[test]
    fn explicit_on_requires_compatible_prerequisites() {
        let schedule = parse(Some(OsStr::new("on"))).unwrap();
        assert!(schedule.resolve(PromptSchedule::Ninfer, true).unwrap());
        assert!(schedule.resolve(PromptSchedule::Baseline, true).is_err());
        assert!(schedule.resolve(PromptSchedule::Ninfer, false).is_err());
        assert!(schedule.resolve(PromptSchedule::Baseline, false).is_err());
        assert_eq!(schedule.env_value(), Some("on"));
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
