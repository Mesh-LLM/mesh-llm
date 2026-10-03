//! Process-fixed decode scheduling, independent of the FP8 arithmetic profile.
use super::fp8_profile::Profile;
use anyhow::{Result, anyhow, bail};
#[cfg(any(test, target_os = "linux"))]
use serde_json::{Value, json};
#[cfg(any(test, target_os = "linux"))]
use std::cell::Cell;
use std::sync::OnceLock;

pub const BASELINE_KERNEL: &str = "fp8_linear_exact";
pub const VECTOR16_KERNEL: &str = "fp8_linear_exact_vector16";
pub const A16_KERNEL: &str = "fp8_a16_decode";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    Baseline,
    Vector16,
    A16,
}

/// Why a call actually selected (or did not select) the vector schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selection {
    Baseline,
    Vector16,
    A16,
    OtherProfile,
    OtherRows,
    UnsupportedWidth,
    Unaligned,
}

impl Selection {
    pub fn kernel(self) -> &'static str {
        match self {
            Self::Vector16 => VECTOR16_KERNEL,
            Self::A16 => A16_KERNEL,
            Self::Baseline
            | Self::OtherProfile
            | Self::OtherRows
            | Self::UnsupportedWidth
            | Self::Unaligned => BASELINE_KERNEL,
        }
    }
    pub fn reason(self) -> &'static str {
        match self {
            Self::Baseline => "baseline requested",
            Self::Vector16 => "exact M=1, K multiple of 16, aligned A/W",
            Self::A16 => "M=1, BF16 activation, K % 256 == 0, K and N within A16 kernel bounds",
            Self::OtherProfile => "arithmetic profile is not exact",
            Self::OtherRows => "M is not 1",
            Self::UnsupportedWidth => "K (or N for a16) is outside the kernel's supported range",
            Self::Unaligned => "A or W is not 16-byte aligned",
        }
    }
}

impl Schedule {
    pub fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Vector16 => "vector16",
            Self::A16 => "a16",
        }
    }

    /// Stream-path A16 admission; `select` never returns `A16`, so the resident
    /// path keeps its baseline kernel. The kernel consumes K in whole 256-value
    /// phases and has no K tail; N tails are guarded in the kernel.
    pub fn select_a16(self, rows: usize, width: usize, channels: usize) -> Selection {
        if self != Self::A16 {
            return Selection::Baseline;
        }
        if rows != 1 {
            return Selection::OtherRows;
        }
        if !(1..=32768).contains(&width)
            || !width.is_multiple_of(256)
            || !(1..=262_144).contains(&channels)
        {
            return Selection::UnsupportedWidth;
        }
        Selection::A16
    }

    /// This checks schedule admission only. Callers still own finite-code,
    /// allocation extent/lifetime, scale, and N bounds from the exact contract.
    pub fn select(
        self,
        profile: Profile,
        rows: usize,
        width: usize,
        addresses: [u64; 2],
    ) -> Selection {
        if matches!(self, Self::Baseline | Self::A16) {
            return Selection::Baseline;
        }
        if profile != Profile::Exact {
            return Selection::OtherProfile;
        }
        if rows != 1 {
            return Selection::OtherRows;
        }
        if !(16..=32768).contains(&width) || !width.is_multiple_of(16) {
            return Selection::UnsupportedWidth;
        }
        if addresses.iter().any(|p| *p == 0 || !p.is_multiple_of(16)) {
            return Selection::Unaligned;
        }
        Selection::Vector16
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        None | Some("baseline") => Ok(Schedule::Baseline),
        Some("vector16") => Ok(Schedule::Vector16),
        Some("a16") => Ok(Schedule::A16),
        _ => bail!("MESH_SPECIALIZE_FP8_DECODE_SCHEDULE must be baseline, vector16, or a16"),
    }
}

pub fn current() -> Result<Schedule> {
    static SCHEDULE: OnceLock<Result<Schedule, String>> = OnceLock::new();
    match SCHEDULE.get_or_init(
        || match std::env::var("MESH_SPECIALIZE_FP8_DECODE_SCHEDULE") {
            Ok(value) => parse(Some(&value)).map_err(|e| e.to_string()),
            Err(std::env::VarError::NotPresent) => parse(None).map_err(|e| e.to_string()),
            Err(e) => Err(e.to_string()),
        },
    ) {
        Ok(schedule) => Ok(*schedule),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

/// Counts host schedule decisions, including graph capture, NOT graph replays.
/// Fixed storage keeps the stream enqueue path allocation-free.
#[cfg(any(test, target_os = "linux"))]
#[derive(Default)]
pub(crate) struct Decisions {
    baseline: Cell<usize>,
    vector16: Cell<usize>,
    a16: Cell<usize>,
    width_fallback: Cell<usize>,
    alignment_fallback: Cell<usize>,
    other: Cell<usize>,
}

#[cfg(any(test, target_os = "linux"))]
impl Decisions {
    pub(crate) fn record(&self, selection: Selection) {
        let count = match selection {
            Selection::Baseline => &self.baseline,
            Selection::Vector16 => &self.vector16,
            Selection::A16 => &self.a16,
            Selection::UnsupportedWidth => &self.width_fallback,
            Selection::Unaligned => &self.alignment_fallback,
            Selection::OtherProfile | Selection::OtherRows => &self.other,
        };
        count.set(count.get().saturating_add(1));
    }

    pub(crate) fn report(&self, requested: Schedule) -> Value {
        json!({
            "requested": requested.name(),
            "scope": "exact-profile M=1 resident_fp8 and stream projections; MLP workspace/prepared paths unchanged",
            "counts_are": "host selection decisions, including capture, excluding graph replays; not GPU launch counts",
            "selected_vector16": self.vector16.get(),
            "selected_a16": self.a16.get(),
            "a16_kernel": A16_KERNEL,
            "selected_baseline": self.baseline.get() + self.width_fallback.get() + self.alignment_fallback.get() + self.other.get(),
            "fallback_width": self.width_fallback.get(),
            "fallback_alignment": self.alignment_fallback.get(),
            "ineligible_profile_or_rows": self.other.get(),
            "vector16_kernel": VECTOR16_KERNEL,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_selection_and_safe_fallbacks() {
        assert_eq!(parse(None).unwrap(), Schedule::Baseline);
        assert_eq!(parse(Some("baseline")).unwrap(), Schedule::Baseline);
        assert_eq!(parse(Some("vector16")).unwrap(), Schedule::Vector16);
        assert_eq!(parse(Some("a16")).unwrap(), Schedule::A16);
        assert_eq!(Schedule::A16.name(), "a16");
        assert_eq!(parse(Some(Schedule::A16.name())).unwrap(), Schedule::A16);
        assert!(parse(Some("auto")).is_err());
        let pick = |profile, rows, width, pointers| {
            Schedule::Vector16.select(profile, rows, width, pointers)
        };
        for k in [16, 32, 128, 5120, 6144, 17408, 32768] {
            assert_eq!(pick(Profile::Exact, 1, k, [16, 256]), Selection::Vector16);
        }
        for k in [0, 1, 15, 17, 513, 32769, 32784] {
            assert_eq!(
                pick(Profile::Exact, 1, k, [16, 256]),
                Selection::UnsupportedWidth
            );
        }
        for pointers in [[0, 256], [16, 0], [17, 256], [16, 257]] {
            assert_eq!(pick(Profile::Exact, 1, 16, pointers), Selection::Unaligned);
        }
        for m in [0, 2, 3, 4, 16, 2048] {
            assert_eq!(pick(Profile::Exact, m, 16, [16, 256]), Selection::OtherRows);
        }
        for p in [
            Profile::A16Decode,
            Profile::A16Head,
            Profile::A16HeadGemv,
            Profile::NativePrefill,
            Profile::NativePrefillAudit,
            Profile::NativePrefillShort,
            Profile::NativePrefillShortAudit,
        ] {
            assert_eq!(pick(p, 1, 16, [16, 256]), Selection::OtherProfile);
        }
        assert_eq!(
            Schedule::Baseline.select(Profile::Exact, 1, 16, [16, 256]),
            Selection::Baseline
        );
    }

    #[test]
    fn a16_is_opt_in_single_row_and_never_selected_by_the_resident_path() {
        assert_eq!(parse(None).unwrap(), Schedule::Baseline);
        for (rows, width, channels, expected) in [
            (1, 5120, 6144, Selection::A16),
            (1, 5120, 248_320, Selection::A16),
            (1, 6144, 5120, Selection::A16),
            (1, 17408, 5120, Selection::A16),
            (1, 256, 1, Selection::A16),
            (1, 256, 17, Selection::A16),
            (1, 32768, 262_144, Selection::A16),
            (1, 0, 4, Selection::UnsupportedWidth),
            (1, 1, 1, Selection::UnsupportedWidth),
            (1, 17, 5, Selection::UnsupportedWidth),
            (1, 128, 4, Selection::UnsupportedWidth),
            (1, 255, 4, Selection::UnsupportedWidth),
            (1, 257, 4, Selection::UnsupportedWidth),
            (1, 5376 + 128, 4, Selection::UnsupportedWidth),
            (1, 32769, 4, Selection::UnsupportedWidth),
            (1, 33024, 4, Selection::UnsupportedWidth),
            (1, 256, 0, Selection::UnsupportedWidth),
            (1, 256, 262_145, Selection::UnsupportedWidth),
            (0, 256, 4, Selection::OtherRows),
            (2, 256, 4, Selection::OtherRows),
            (8, 5120, 6144, Selection::OtherRows),
        ] {
            assert_eq!(Schedule::A16.select_a16(rows, width, channels), expected);
        }
        for schedule in [Schedule::Baseline, Schedule::Vector16] {
            assert_eq!(schedule.select_a16(1, 5120, 6144), Selection::Baseline);
        }
        assert_eq!(
            Schedule::A16.select(Profile::Exact, 1, 5120, [16, 256]),
            Selection::Baseline
        );
        assert_eq!(Selection::A16.kernel(), A16_KERNEL);
        assert_eq!(A16_KERNEL, "fp8_a16_decode");
    }

    #[test]
    fn vectors_cover_each_k_once_without_overread_and_integer_bound_is_exact() {
        for k in [16, 32, 128, 496, 512, 528, 5120, 6144, 17408, 32768] {
            let mut seen = vec![0; k];
            for lane in 0..32 {
                for start in (lane * 16..k).step_by(32 * 16) {
                    assert!(start + 16 <= k);
                    for value in &mut seen[start..start + 16] {
                        *value += 1;
                    }
                }
            }
            assert!(seen.iter().all(|v| *v == 1));
        }
        let bound = 32768_i64 * 229376_i64 * 229376_i64;
        assert!(bound < (1_i64 << 51));
    }

    #[test]
    fn records_actual_selection_not_just_requested_schedule() {
        let counts = Decisions::default();
        counts.record(Selection::Vector16);
        counts.record(Selection::UnsupportedWidth);
        counts.record(Selection::Unaligned);
        counts.record(Selection::A16);
        counts.record(Selection::A16);
        let report = counts.report(Schedule::A16);
        assert_eq!(report["requested"], "a16");
        assert_eq!(report["selected_a16"], 2);
        assert_eq!(report["a16_kernel"], A16_KERNEL);
        assert_eq!(report["selected_vector16"], 1);
        assert_eq!(report["selected_baseline"], 2);
        assert_eq!(report["fallback_width"], 1);
        assert_eq!(report["fallback_alignment"], 1);
    }
}
