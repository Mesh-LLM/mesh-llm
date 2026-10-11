//! Process-fixed row ceiling for stream execution.
//!
//! `MESH_SPECIALIZE_STREAM_MAX_ROWS` bounds how many rows one `StreamForward`
//! may prefill per forward. Absent means 2048, matching NInfer's 2048-row
//! prefill chunk; callers still choose their own row count and arena size. `LIMIT` is the hard ceiling every row-bounded kernel on the
//! stream path admits (see the per-kernel decisions in `ops.rs` and `layers.rs`).

use anyhow::{Result, anyhow, ensure};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_STREAM_MAX_ROWS";
pub(super) const DEFAULT: usize = 2048;
pub(super) const LIMIT: usize = 2048;

fn parse(value: Option<&str>) -> Result<usize> {
    let Some(text) = value else {
        return Ok(DEFAULT);
    };
    ensure!(
        !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit()),
        "{ENV} must be a decimal integer in 1..={LIMIT} (found {text:?})"
    );
    let rows: usize = text
        .parse()
        .map_err(|_| anyhow!("{ENV} must be in 1..={LIMIT} (found {text:?})"))?;
    ensure!(
        (1..=LIMIT).contains(&rows),
        "{ENV} must be in 1..={LIMIT} (found {rows})"
    );
    Ok(rows)
}

/// Read once per process; absent means 2048, anything invalid is an error.
pub(super) fn current() -> Result<usize> {
    static VALUE: OnceLock<Result<usize, String>> = OnceLock::new();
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
    use super::{DEFAULT, LIMIT, parse};

    #[test]
    fn absent_value_defaults_to_2048_rows() {
        assert_eq!(parse(None).unwrap(), 2048);
        assert_eq!(DEFAULT, LIMIT);
    }

    #[test]
    fn accepts_every_boundary_of_the_allowed_range() {
        assert_eq!(parse(Some("1")).unwrap(), 1);
        assert_eq!(parse(Some("512")).unwrap(), 512);
        assert_eq!(parse(Some("513")).unwrap(), 513);
        assert_eq!(parse(Some("2048")).unwrap(), LIMIT);
    }

    #[test]
    fn rejects_out_of_range_and_malformed_values() {
        for bad in [
            "",
            "0",
            "2049",
            "4096",
            "-1",
            "+512",
            " 512",
            "512 ",
            "512.0",
            "0x200",
            "abc",
            "１２",
            "99999999999999999999999",
        ] {
            assert!(parse(Some(bad)).is_err(), "{bad:?} must be rejected");
        }
    }
}
