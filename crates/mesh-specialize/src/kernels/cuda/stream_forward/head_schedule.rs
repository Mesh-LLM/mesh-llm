//! Process-fixed selector for the stream output-head projection.
//!
//! `mma` is the default, matching NInfer's decode head. `gemv` runs the head
//! through the ordinary FP8 projection path (the `fp8_a16_decode` GEMV under the
//! A16 decode schedule). `mma` launches `fp8_a16_head_mma`, a port of NInfer's FP8 A16 sliced-K Tensor Core schedule
//! for [248320, 5120] at T=1 (e31bc99, `shapes/n248320_k5120.cu`, `launch_tile<8>`).
//! It sums the dot product in a different order (BF16 MMA fragments, a 16-way
//! in-CTA split-K reduction), so its logits are not bit-identical to the GEMV.
//! Projections outside its fixed shape, alignment or single-row admission keep
//! the ordinary path.
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_HEAD_SCHEDULE";
pub(super) const MMA_KERNEL: &str = "fp8_a16_head_mma";
/// Output rows and K compiled into the kernel.
pub(super) const CHANNELS: usize = 248_320;
pub(super) const WIDTH: usize = 5120;
/// `Fp8A16SlicedKMmaSchedule<16, 8, 1>`: 16 rows per CTA, 16 K warps.
pub(super) const ROWS_PER_BLOCK: usize = 16;
pub(super) const THREADS: u32 = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Gemv,
    Mma,
}

/// Device addresses the kernel's vector copies and element stores depend on.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pointers {
    pub(super) input: u64,
    pub(super) weight: u64,
    pub(super) scale: u64,
    pub(super) values: u64,
    pub(super) raw: u64,
}

impl Schedule {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Gemv => "gemv",
            Self::Mma => "mma",
        }
    }

    /// Whether this process resolves the MMA kernel at all.
    pub(super) fn is_mma(self) -> bool {
        match self {
            Self::Gemv => false,
            Self::Mma => true,
        }
    }

    /// Whether the MMA kernel admits this head projection. `cp.async` copies need
    /// 16-byte aligned input and weight bases; outputs and scales need element
    /// alignment.
    pub(super) fn admits(self, [rows, width, channels]: [usize; 3], p: Pointers) -> bool {
        self.is_mma()
            && rows == 1
            && width == WIDTH
            && channels == CHANNELS
            && p.input.is_multiple_of(16)
            && p.weight.is_multiple_of(16)
            && p.scale.is_multiple_of(2)
            && p.values.is_multiple_of(2)
            && p.raw.is_multiple_of(4)
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("gemv") => Ok(Schedule::Gemv),
        None | Some("mma") => Ok(Schedule::Mma),
        Some(other) => bail!("{ENV} must be gemv or mma (found {other:?})"),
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
    use super::{CHANNELS, Pointers, Schedule, WIDTH, parse};

    const ALIGNED: Pointers = Pointers {
        input: 0x1000,
        weight: 0x2000,
        scale: 0x3002,
        values: 0x4002,
        raw: 0x5004,
    };

    #[test]
    fn defaults_to_mma_and_parses_gemv() {
        assert_eq!(parse(None).unwrap(), Schedule::Mma);
        assert_eq!(parse(Some("gemv")).unwrap(), Schedule::Gemv);
        assert_eq!(parse(Some("mma")).unwrap(), Schedule::Mma);
        for schedule in [Schedule::Gemv, Schedule::Mma] {
            assert_eq!(parse(Some(schedule.name())).unwrap(), schedule);
        }
    }

    #[test]
    fn rejects_empty_and_unknown_values() {
        for junk in ["", "MMA", "mma ", "a16", "sliced-k", "1", "GEMV"] {
            assert!(parse(Some(junk)).is_err(), "{junk:?}");
        }
    }

    #[test]
    fn gemv_never_admits_the_mma_kernel() {
        assert!(!Schedule::Gemv.admits([1, WIDTH, CHANNELS], ALIGNED));
        assert!(Schedule::Mma.admits([1, WIDTH, CHANNELS], ALIGNED));
    }

    #[test]
    fn mma_rejects_other_shapes_rows_and_misaligned_copies() {
        let mma = Schedule::Mma;
        assert!(!mma.admits([2, WIDTH, CHANNELS], ALIGNED));
        assert!(!mma.admits([1, 4096, CHANNELS], ALIGNED));
        assert!(!mma.admits([1, WIDTH, CHANNELS - 16], ALIGNED));
        let input = Pointers {
            input: 0x1008,
            ..ALIGNED
        };
        let weight = Pointers {
            weight: 0x2008,
            ..ALIGNED
        };
        let raw = Pointers {
            raw: 0x5002,
            ..ALIGNED
        };
        for pointers in [input, weight, raw] {
            assert!(!mma.admits([1, WIDTH, CHANNELS], pointers));
        }
    }
}
