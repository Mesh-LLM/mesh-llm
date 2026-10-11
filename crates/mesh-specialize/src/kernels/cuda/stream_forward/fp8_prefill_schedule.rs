//! Process-fixed FP8 prefill schedule. Absent means the NInfer A8 MMA port; select `native` for the earlier kernel.
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_SCHEDULE";
pub(super) const KERNEL: &str = "fp8_a8_prefill_ninfer";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Native,
    Ninfer,
}

impl Schedule {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Ninfer => "ninfer",
        }
    }

    pub(super) const fn is_ninfer(self) -> bool {
        match self {
            Self::Native => false,
            Self::Ninfer => true,
        }
    }

    pub(super) fn admits(self, [m, n, k]: [usize; 3], pointers: [u64; 3]) -> bool {
        if !self.is_ninfer()
            || !(9..=2048).contains(&m)
            || pointers.iter().any(|p| !p.is_multiple_of(16))
        {
            return false;
        }
        // Pinned shapes' uses_a8 crossovers; one fixed large tile, not their full autotuning table.
        // Split projections take the crossover of the NInfer fused shape they belong to:
        // attention q/k/v (12288/1024) from 14336, GDN qkv/z (10240/6144) from 16384, gate/up
        // (17408) from 34816.
        match (n, k) {
            (14336 | 12288 | 1024, 5120) => m >= 12,
            (16384 | 10240 | 6144, 5120) => m >= 11,
            (34816 | 17408, 5120) => true,
            (5120, 17408 | 6144) => m >= 25,
            _ => false,
        }
    }
}

pub(super) const MMA_ENV: &str = "MESH_SPECIALIZE_FP8_MMA";

/// MMA instruction of the 64x128 FP8 TMA tile. `Legacy` is `kind::f8f6f4`;
/// `Mxf8f6f4` (default) is the block-scaled form at unit UE8M0 scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mma {
    Legacy,
    Mxf8f6f4,
}

impl Mma {
    /// Kernel symbol for the 64x128 tile under this MMA form.
    pub(super) const fn kernel(self, legacy: &'static str) -> &'static str {
        match self {
            Self::Legacy => legacy,
            Self::Mxf8f6f4 => "fp8_a8_prefill_tma_mxf8",
        }
    }
}

fn parse_mma(value: Option<&str>) -> Result<Mma> {
    match value {
        Some("legacy") => Ok(Mma::Legacy),
        None | Some("mxf8f6f4") => Ok(Mma::Mxf8f6f4),
        Some(other) => bail!("{MMA_ENV} must be legacy or mxf8f6f4 (found {other:?})"),
    }
}

pub(super) fn current_mma() -> Result<Mma> {
    static MMA: OnceLock<Result<Mma, String>> = OnceLock::new();
    match MMA.get_or_init(|| {
        parse_mma(std::env::var(MMA_ENV).ok().as_deref()).map_err(|error| error.to_string())
    }) {
        Ok(mma) => Ok(*mma),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("native") => Ok(Schedule::Native),
        None | Some("ninfer") => Ok(Schedule::Ninfer),
        Some(other) => bail!("{ENV} must be native or ninfer (found {other:?})"),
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
    use super::{Mma, Schedule, parse, parse_mma};

    #[test]
    fn mma_defaults_to_legacy_and_rejects_junk() {
        assert_eq!(parse_mma(None).unwrap(), Mma::Mxf8f6f4);
        assert_eq!(parse_mma(Some("legacy")).unwrap(), Mma::Legacy);
        assert_eq!(parse_mma(Some("mxf8f6f4")).unwrap(), Mma::Mxf8f6f4);
        for junk in ["", "on", "MXF8F6F4", "mxf8"] {
            assert!(parse_mma(Some(junk)).is_err());
        }
    }

    #[test]
    fn selects_ninfer_when_absent() {
        let value = None;
        let schedule = parse(value).unwrap();
        assert_eq!(schedule, Schedule::Ninfer);
    }

    #[test]
    fn selects_requested_schedule_when_explicit() {
        for (value, expected) in [("native", Schedule::Native), ("ninfer", Schedule::Ninfer)] {
            let schedule = parse(Some(value)).unwrap();
            assert_eq!(schedule, expected);
        }
    }

    #[test]
    fn rejects_junk_when_not_a_schedule() {
        for value in ["", "Ninfer", "ninfer ", "a8", "1"] {
            let result = parse(Some(value));
            assert!(result.is_err(), "{value:?}");
        }
    }

    #[test]
    fn admits_tail_rows_when_shape_crosses_a8_threshold() {
        for (n, k, threshold) in [
            (14336, 5120, 12),
            (16384, 5120, 11),
            (34816, 5120, 9),
            (5120, 17408, 25),
            (5120, 6144, 25),
            (12288, 5120, 12),
            (1024, 5120, 12),
            (10240, 5120, 11),
            (6144, 5120, 11),
            (17408, 5120, 9),
        ] {
            for m in [threshold, 63, 65, 2048] {
                let admitted = Schedule::Ninfer.admits([m, n, k], [256; 3]);
                assert!(admitted, "{m}/{n}/{k}");
            }
        }
    }

    #[test]
    fn falls_back_when_outside_row_shape_or_alignment_admission() {
        for shape in [
            [8, 34816, 5120],
            [2049, 34816, 5120],
            [11, 14336, 5120],
            [10, 16384, 5120],
            [24, 5120, 17408],
            [24, 5120, 6144],
            [64, 248320, 5120],
            [64, 14336, 5121],
            [11, 12288, 5120],
            [11, 1024, 5120],
            [10, 10240, 5120],
            [10, 6144, 5120],
            [8, 17408, 5120],
        ] {
            let admitted = Schedule::Ninfer.admits(shape, [256; 3]);
            assert!(!admitted, "{shape:?}");
        }
        for pointers in [[257, 256, 256], [256, 257, 256], [256, 256, 258]] {
            let admitted = Schedule::Ninfer.admits([64, 34816, 5120], pointers);
            assert!(!admitted, "{pointers:?}");
        }
    }

    #[test]
    fn preserves_default_when_shape_is_admissible() {
        let admitted = Schedule::Native.admits([64, 34816, 5120], [256; 3]);
        assert!(!admitted);
    }
}
