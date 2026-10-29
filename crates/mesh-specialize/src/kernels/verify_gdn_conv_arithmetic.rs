//! Default-off, process-fixed CHANGED verify convolution arithmetic.
#[cfg(any(test, target_os = "linux"))]
use anyhow::ensure;
use anyhow::{Result, bail};
use std::{ffi::OsStr, sync::OnceLock};

pub const ENV: &str = "MESH_SPECIALIZE_VERIFY_GDN_CONV_ARITHMETIC";
pub const KERNEL: &str = "gdn_verify_conv_fp32_window";
pub const BLOCK: usize = 64;

/// Host enqueue counters, including graph capture but excluding graph replays.
static APPLIED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

#[cfg(target_os = "linux")]
pub(crate) fn record_applied(rows: usize) {
    APPLIED[rows - 2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Selection is a request, not evidence of application. Counts are process-local.
pub fn report() -> Result<serde_json::Value> {
    let selected = current()?;
    Ok(serde_json::json!({
        "env": ENV,
        "requested": match selected { Arithmetic::Rounded => "rounded", Arithmetic::Fp32Window => "fp32-window" },
        "classification": "CHANGED",
        "applied_rows_2": APPLIED[0].load(std::sync::atomic::Ordering::Relaxed),
        "applied_rows_3": APPLIED[1].load(std::sync::atomic::Ordering::Relaxed),
        "counts_are": "successful host kernel enqueues, including capture, excluding graph replays",
        "other_rows": "original rounded path",
        "recovery_capture": "original rounded path"
    }))
}

#[cfg(any(test, target_os = "linux"))]
pub(crate) const fn candidate_rows(rows: usize) -> bool {
    rows >= 2 && rows <= 3
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arithmetic {
    Rounded,
    Fp32Window,
}

fn parse(value: Option<&OsStr>) -> Result<Arithmetic> {
    match value {
        None => Ok(Arithmetic::Rounded),
        Some(v) if v == "rounded" => Ok(Arithmetic::Rounded),
        Some(v) if v == "fp32-window" => Ok(Arithmetic::Fp32Window),
        Some(v) => bail!("{ENV} must be rounded or fp32-window (found {v:?})"),
    }
}

pub fn current() -> Result<Arithmetic> {
    static VALUE: OnceLock<Result<Arithmetic, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| parse(std::env::var_os(ENV).as_deref()).map_err(|e| e.to_string()))
        .clone()
        .map_err(anyhow::Error::msg)
}

/// Validate a recorded forward, never treating a fallback as candidate execution.
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn validate(
    rows: usize,
    channels: usize,
    width: usize,
    fused_v2: bool,
    ninfer_silu: bool,
    a16_raw: bool,
) -> Result<()> {
    ensure!(
        candidate_rows(rows) && channels > 0 && channels.is_multiple_of(BLOCK) && width == 128,
        "{ENV}=fp32-window requires 2..=3 verify rows, width 128 and whole 64-channel CTAs"
    );
    ensure!(
        fused_v2,
        "{ENV}=fp32-window requires fused v2 recording without recovery capture"
    );
    ensure!(ninfer_silu, "{ENV}=fp32-window requires ninfer SiLU");
    ensure!(
        a16_raw,
        "{ENV}=fp32-window requires an admitted A16 FP8 projection writing actual FP32 raw QKV"
    );
    Ok(())
}

#[cfg(any(test, target_os = "linux"))]
#[path = "../../reference/gdn_verify_fp32_window.rs"]
pub(crate) mod reference;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_defaults_rounded_and_rejects_unknown_values() {
        assert_eq!(parse(None).unwrap(), Arithmetic::Rounded);
        assert_eq!(
            parse(Some(OsStr::new("rounded"))).unwrap(),
            Arithmetic::Rounded
        );
        assert_eq!(
            parse(Some(OsStr::new("fp32-window"))).unwrap(),
            Arithmetic::Fp32Window
        );
        for value in ["", "on", "FP32-window", "true"] {
            assert!(parse(Some(OsStr::new(value))).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn selector_rejects_non_unicode_values() {
        use std::os::unix::ffi::OsStrExt;
        assert!(parse(Some(OsStr::from_bytes(&[0xff]))).is_err());
    }

    #[test]
    fn candidate_requires_supported_rows_and_actual_projection_contract() {
        for rows in 0..=6 {
            assert_eq!(candidate_rows(rows), (2..=3).contains(&rows));
            assert_eq!(
                validate(rows, 10240, 128, true, true, true).is_ok(),
                (2..=3).contains(&rows)
            );
        }
        for (channels, width, fused, silu, raw) in [
            (0, 128, true, true, true),
            (65, 128, true, true, true),
            (64, 256, true, true, true),
            (64, 128, false, true, true),
            (64, 128, true, false, true),
            (64, 128, true, true, false),
        ] {
            assert!(validate(2, channels, width, fused, silu, raw).is_err());
        }
    }
}
