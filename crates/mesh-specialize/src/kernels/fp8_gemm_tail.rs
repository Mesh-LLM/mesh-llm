//! FP8 GEMM final-wave admission, based on NInfer 2c94555b's 170-CTA schedule.
use anyhow::{Result, bail};
use std::sync::OnceLock;

pub const ENV: &str = "MESH_SPECIALIZE_FP8_GEMM_TAIL";
pub const WAVE: usize = 170;
pub const TILE: usize = 128 * 256;

pub fn parse(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        Some(other) => bail!("{ENV} must be off or on, got {other:?}"),
    }
}

pub fn current() -> Result<bool> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    match VALUE.get_or_init(|| match std::env::var(ENV) {
        Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    }) {
        Ok(value) => Ok(*value),
        Err(error) => bail!("{error}"),
    }
}

pub const MAINLOOP_ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP";

/// Producer-warp 128x256 mainloop (`fp8_gemm_tail_partial_producer`); default on,
/// `off` keeps the single-role entry as the explicit control.
pub fn parse_mainloop(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        Some(other) => bail!("{MAINLOOP_ENV} must be off or on, got {other:?}"),
    }
}

pub fn mainloop() -> Result<bool> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    match VALUE.get_or_init(|| match std::env::var(MAINLOOP_ENV) {
        Ok(value) => parse_mainloop(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => {
            parse_mainloop(None).map_err(|error| error.to_string())
        }
        Err(error) => Err(error.to_string()),
    }) {
        Ok(value) => Ok(*value),
        Err(error) => bail!("{error}"),
    }
}

/// B-2 (`prefill-wave2-20261114`): `on` loads `fp8_gemm_tail_partial_producer_hint`, the
/// producer mainloop with NInfer's suspend-time hint on every mbarrier wait (bit-identical).
/// Default `on` whenever the producer mainloop is selected (lead A/B on 6215e12ea: prefill
/// -0.22% at 32K, -0.16% at 8K, -0.22% at FP8-KV 8K, tokens identical, 0 MiB); unset follows
/// `mainloop` so `MAINLOOP=off` alone stays valid. Explicit `on` needs the producer mainloop
/// (`MAINLOOP_ENV`, default on); `off` keeps `fp8_gemm_tail_partial_producer`.
pub const MAINLOOP_HINT_ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP_HINT";

/// `Some(choice)` when set, `None` when unset (then the hint follows the mainloop).
pub fn parse_mainloop_hint(value: Option<&str>) -> Result<Option<bool>> {
    match value {
        None => Ok(None),
        Some("off") => Ok(Some(false)),
        Some("on") => Ok(Some(true)),
        Some(other) => bail!("{MAINLOOP_HINT_ENV} must be off or on, got {other:?}"),
    }
}

pub fn mainloop_hint() -> Result<Option<bool>> {
    static VALUE: OnceLock<Result<Option<bool>, String>> = OnceLock::new();
    match VALUE.get_or_init(|| match std::env::var(MAINLOOP_HINT_ENV) {
        Ok(value) => parse_mainloop_hint(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => {
            parse_mainloop_hint(None).map_err(|error| error.to_string())
        }
        Err(error) => Err(error.to_string()),
    }) {
        Ok(value) => Ok(*value),
        Err(error) => bail!("{error}"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub full: usize,
    pub tail: usize,
    pub partials: usize,
}

impl Plan {
    pub const fn new(tiles: usize, k: usize) -> Option<Self> {
        let tail = tiles % WAVE;
        let parts = if k / 128 < 4 { k / 128 } else { 4 };
        if tail == 0 || tail > WAVE / 2 || parts < 2 {
            return None;
        }
        let partials = if tail * parts < WAVE {
            tail * parts
        } else {
            WAVE
        };
        Some(Self {
            full: tiles - tail,
            tail,
            partials,
        })
    }

    pub const fn parts(self, tail: usize) -> usize {
        self.partials / self.tail + (tail < self.partials % self.tail) as usize
    }

    pub const fn first(self, tail: usize) -> usize {
        let extra = self.partials % self.tail;
        tail * (self.partials / self.tail) + if tail < extra { tail } else { extra }
    }
}

/// Per-output tolerance: one BF16 ULP or 0.2% relative, whichever is larger.
pub fn tolerance(reference: f64) -> f64 {
    let magnitude = reference.abs();
    let exponent = (magnitude.to_bits() >> 52) & 0x7ff;
    let ulp = if magnitude < f64::from(f32::MIN_POSITIVE) {
        2.0_f64.powi(-133)
    } else {
        2.0_f64.powi(i32::try_from(exponent).unwrap_or_default() - 1023 - 7)
    };
    ulp.max(magnitude * 2.0e-3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_defaults_on_and_rejects_invalid_when_parsed() {
        // Given / When: absent, explicit, and malformed settings cross the boundary.
        let settings = [None, Some("off"), Some("on")].map(parse);
        // Then: explicit off overrides the qualified default.
        assert_eq!(settings.map(Result::unwrap), [true, false, true]);
        for invalid in ["", "ON", "1", "on "] {
            assert!(parse(Some(invalid)).is_err());
        }
    }

    #[test]
    fn mainloop_flag_defaults_on_and_rejects_invalid_when_parsed() {
        // Given / When: absent, explicit, and malformed settings cross the boundary.
        let settings = [None, Some("off"), Some("on")].map(parse_mainloop);
        // Then: the producer-warp mainloop is the default; off is the control.
        assert_eq!(settings.map(Result::unwrap), [true, false, true]);
        for invalid in ["", "ON", "1", "on "] {
            assert!(parse_mainloop(Some(invalid)).is_err());
        }
    }

    #[test]
    fn mainloop_hint_defaults_on_with_the_mainloop_and_rejects_invalid() {
        let settings = [None, Some("off"), Some("on")].map(parse_mainloop_hint);
        assert_eq!(
            settings.map(Result::unwrap),
            [None, Some(false), Some(true)]
        );
        // Unset follows the producer mainloop (default on), so the default is the hint.
        let default = parse_mainloop_hint(None).unwrap();
        assert!(default.unwrap_or(parse_mainloop(None).unwrap()));
        assert!(!default.unwrap_or(parse_mainloop(Some("off")).unwrap()));
        for invalid in ["", "ON", "1", "hint"] {
            assert!(parse_mainloop_hint(Some(invalid)).is_err());
        }
    }

    #[test]
    fn policy_splits_only_underfilled_final_waves_when_grid_has_tail() {
        // Given: measured grids and K=5120.
        let grids = [128, 320, 768, 1024, 1088];
        // When: select the NInfer half-wave policy.
        let plans = grids.map(|tiles| Plan::new(tiles, 5120));
        // Then: earlier full waves survive unchanged; only 4/68-tile tails split.
        assert_eq!(
            plans,
            [
                None,
                None,
                None,
                Some(Plan {
                    full: 1020,
                    tail: 4,
                    partials: 16
                }),
                Some(Plan {
                    full: 1020,
                    tail: 68,
                    partials: 170
                })
            ]
        );
    }

    #[test]
    fn partial_ranges_cover_every_k_tile_once_when_split_is_uneven() {
        // Given: every admissible remainder and model K width.
        for tail in 1..=85 {
            for k in [5120, 6144, 17408] {
                let plan = Plan::new(340 + tail, k).unwrap();
                // When: partition each tail's K128 tiles as the device does.
                let mut total = 0;
                for t in 0..tail {
                    let parts = plan.parts(t);
                    assert_eq!(plan.first(t), total);
                    let ranges: Vec<_> = (0..parts)
                        .map(|p| (k / 128 * p / parts, k / 128 * (p + 1) / parts))
                        .collect();
                    // Then: all slices are nonempty, contiguous, and cover K exactly.
                    assert_eq!(ranges[0].0, 0);
                    assert_eq!(ranges[parts - 1].1, k / 128);
                    assert!(ranges.iter().all(|&(a, b)| a < b));
                    assert!(ranges.windows(2).all(|r| r[0].1 == r[1].0));
                    total += parts;
                }
                assert_eq!(total, plan.partials);
            }
        }
        assert!(Plan::new(170, 5120).is_none());
        assert!(Plan::new(1, 128).is_none());
    }

    #[test]
    fn tolerance_tracks_bf16_binades_when_reference_magnitude_changes() {
        // Given / When: BF16 outputs spanning a binade boundary and zero.
        let tolerances = [0.0, 0.5, 1.0, 2.0].map(tolerance);
        // Then: one representable BF16 step controls the bound.
        assert_eq!(
            tolerances,
            [2.0_f64.powi(-133), 1.0 / 256.0, 1.0 / 128.0, 1.0 / 64.0]
        );
    }
}
