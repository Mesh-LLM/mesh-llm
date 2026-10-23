//! Target-chunk interleaving without changing draft arithmetic or row partitions.
use anyhow::{Result, bail};
use std::ffi::OsStr;

pub(crate) const ENV: &str = "MESH_SPECIALIZE_MTP_DRAFT_PREFILL_FUSED";

fn parse(value: Option<&OsStr>) -> Result<bool> {
    match value.and_then(OsStr::to_str) {
        None if value.is_none() => Ok(false),
        Some("off") => Ok(false),
        Some("on") => Ok(true),
        _ => bail!("{ENV} must be Unicode off or on"),
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn enabled() -> Result<bool> {
    static VALUE: std::sync::OnceLock<Result<bool, String>> = std::sync::OnceLock::new();
    VALUE
        .get_or_init(|| parse(std::env::var_os(ENV).as_deref()).map_err(|e| e.to_string()))
        .clone()
        .map_err(anyhow::Error::msg)
}

/// Keep exactly the separate pass's 1..=5-row final forward.
pub(crate) fn head(rows: usize) -> usize {
    rows - ((rows - 1) % 5 + 1)
}

/// Next original draft chunk, only once all its target rows have been exported.
/// Waiting rather than splitting preserves the C4/C8 choice for short chunks.
pub(crate) fn ready(first: usize, available: usize, head: usize, width: usize) -> Option<usize> {
    let count = width.min(head.checked_sub(first)?);
    (count > 0 && first + count <= available).then_some(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_defaults_off_and_rejects_unknown_values() {
        assert!(!parse(None).unwrap());
        assert!(!parse(Some(OsStr::new("off"))).unwrap());
        assert!(parse(Some(OsStr::new("on"))).unwrap());
        for word in ["", "ON", "true", "1", "on "] {
            assert!(parse(Some(OsStr::new(word))).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_is_an_error() {
        use std::os::unix::ffi::OsStrExt;
        assert!(parse(Some(OsStr::from_bytes(&[255]))).is_err());
    }

    #[test]
    fn target_chunks_preserve_every_original_draft_range() {
        for rows in [1, 5, 6, 512, 2048, 2049, 2051, 8192, 32767] {
            for width in [6, 64, 2048] {
                let expected: Vec<_> = (0..head(rows))
                    .step_by(width)
                    .map(|first| (first, width.min(head(rows) - first)))
                    .collect();
                for target in [1, 5, 127, 512, 2048] {
                    let mut actual = Vec::new();
                    let mut first = 0;
                    for start in (0..rows).step_by(target) {
                        let available = (start + target).min(rows);
                        while let Some(count) = ready(first, available, head(rows), width) {
                            actual.push((first, count));
                            first += count;
                        }
                    }
                    assert_eq!(actual, expected);
                    assert!((1..=5).contains(&(rows - first)));
                }
            }
        }
    }
}
