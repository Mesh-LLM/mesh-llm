//! Process-fixed, default-on GDN verify-round selection and its pure helpers.
#[cfg(target_os = "linux")]
use anyhow::anyhow;
use anyhow::{Result, bail};
use std::ffi::OsStr;
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

pub(crate) const ENV: &str = "MESH_SPECIALIZE_GDN_VERIFY_V2";
#[cfg(target_os = "linux")]
pub(crate) const CONV_KERNEL: &str = "gdn_verify_conv_v2";
#[cfg(target_os = "linux")]
pub(crate) const RECORD_KERNEL: &str = "gdn_recurrent_ninfer_record_v2";
/// Channels per CTA of `gdn_verify_conv_v2`; mirrors `CONV_BLOCK` in `kernels/nvptx/gdn_verify_v2.rs`.
pub(crate) const CONV_BLOCK: usize = 64;
/// Rows of the convolution history.
#[cfg(test)]
pub(crate) const HISTORY_ROWS: usize = 3;
const MIN_ROWS: usize = 2;
const MAX_ROWS: usize = 5;
const WIDTH: usize = 128;

fn parse(value: Option<&OsStr>) -> Result<bool> {
    match value {
        None => Ok(true),
        Some(v) if v == "off" => Ok(false),
        Some(v) if v == "on" => Ok(true),
        Some(v) => bail!("{ENV} must be off or on (found {v:?})"),
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn enabled() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    match MODE.get_or_init(|| {
        let selected = || {
            let value = std::env::var_os(ENV);
            if value.is_none() {
                return Ok(
                    super::decode_codegen::current_silu()? == super::decode_codegen::Silu::Ninfer
                );
            }
            parse(value.as_deref())
        };
        selected().map_err(|e: anyhow::Error| e.to_string())
    }) {
        Ok(mode) => Ok(*mode),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

/// Whether a recorded verify forward of `rows` rows may use the v2 launches.
/// One-row forwards keep the legacy path: they may run the fused projection conv.
pub(crate) const fn admits(rows: usize, channels: usize, width: usize) -> bool {
    rows >= MIN_ROWS && rows <= MAX_ROWS && channels.is_multiple_of(CONV_BLOCK) && width == WIDTH
}

/// One channel's history after `rows` rows: the last three of `[old(3), input(rows)]`.
#[cfg(test)]
pub(crate) fn next_history(old: [u16; HISTORY_ROWS], input: &[u16]) -> [u16; HISTORY_ROWS] {
    let combined: Vec<u16> = old.iter().chain(input).copied().collect();
    let start = input.len();
    [combined[start], combined[start + 1], combined[start + 2]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_defaults_on_and_rejects_unknown_values() {
        assert!(parse(None).unwrap());
        assert!(!parse(Some(OsStr::new("off"))).unwrap());
        assert!(parse(Some(OsStr::new("on"))).unwrap());
        for value in ["", "ON", "true", "1"] {
            assert!(parse(Some(OsStr::new(value))).is_err());
        }
    }

    #[test]
    fn admission_covers_verify_rows_two_to_five_at_qwen_geometry() {
        assert!(!admits(1, 20480, 128));
        for rows in 2..=5 {
            assert!(admits(rows, 20480, 128));
        }
        assert!(!admits(6, 20480, 128));
        assert!(!admits(3, 20481, 128));
        assert!(!admits(3, 20480, 256));
    }

    #[test]
    fn history_keeps_old_rows_until_input_replaces_them() {
        let old = [1, 2, 3];
        assert_eq!(next_history(old, &[10]), [2, 3, 10]);
        assert_eq!(next_history(old, &[10, 11]), [3, 10, 11]);
        assert_eq!(next_history(old, &[10, 11, 12]), [10, 11, 12]);
        assert_eq!(next_history(old, &[10, 11, 12, 13, 14]), [12, 13, 14]);
    }
}
