//! Process-fixed NVFP4 stream prefill schedule. Absent means the NInfer A4 MMA port; select `wide` for the earlier kernel. Decode is unchanged.
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_NVFP4_PREFILL_SCHEDULE";
pub(super) const KERNEL: &str = "nvfp4_a4_prefill";
pub(super) const SHARED_BYTES: u32 = 82_944;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Wide,
    Ninfer,
}

impl Schedule {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Wide => "wide",
            Self::Ninfer => "ninfer",
        }
    }

    pub(super) fn admits(self, [rows, columns, width]: [usize; 3]) -> bool {
        match self {
            Self::Wide => false,
            Self::Ninfer => {
                (9..=2048).contains(&rows)
                    && matches!((columns, width), (17408, 5120) | (5120, 17408))
            }
        }
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("wide") => Ok(Schedule::Wide),
        None | Some("ninfer") => Ok(Schedule::Ninfer),
        _ => bail!("{ENV} must be wide or ninfer"),
    }
}

pub(super) fn current() -> Result<Schedule> {
    static SCHEDULE: OnceLock<Result<Schedule, String>> = OnceLock::new();
    match SCHEDULE.get_or_init(|| match std::env::var(ENV) {
        Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    }) {
        Ok(schedule) => Ok(*schedule),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

#[cfg(test)]
mod tests {
    use super::{Schedule, parse};

    #[test]
    fn selects_ninfer_when_environment_is_absent() {
        let value = None;
        let selected = parse(value).unwrap();
        assert_eq!(selected, Schedule::Ninfer);
    }

    #[test]
    fn selects_schedule_when_explicit() {
        for (value, expected) in [("wide", Schedule::Wide), ("ninfer", Schedule::Ninfer)] {
            let selected = parse(Some(value)).unwrap();
            assert_eq!(selected, expected);
        }
    }

    #[test]
    fn rejects_junk_when_environment_is_present() {
        for value in ["", "Ninfer", "ninfer ", " wide", "baseline", "1"] {
            let selected = parse(Some(value));
            assert!(selected.is_err(), "{value:?}");
        }
    }

    #[test]
    fn admits_tails_when_model_projection_is_supported() {
        for rows in [9, 17, 255, 256, 257, 513, 2047, 2048] {
            for (columns, width) in [(17408, 5120), (5120, 17408)] {
                let admitted = Schedule::Ninfer.admits([rows, columns, width]);
                assert!(admitted);
            }
        }
    }

    #[test]
    fn falls_back_when_rows_or_geometry_are_unadmitted() {
        for shape in [
            [0, 17408, 5120],
            [1, 17408, 5120],
            [8, 17408, 5120],
            [2049, 17408, 5120],
            [256, 17409, 5120],
            [256, 17408, 5121],
            [256, 128, 128],
            [256, 5120, 5120],
        ] {
            let admitted = Schedule::Ninfer.admits(shape);
            assert!(!admitted, "{shape:?}");
        }
    }

    #[test]
    fn retains_existing_dispatch_when_wide_is_selected() {
        let shape = [256, 17408, 5120];
        let admitted = Schedule::Wide.admits(shape);
        assert!(!admitted);
    }
}
