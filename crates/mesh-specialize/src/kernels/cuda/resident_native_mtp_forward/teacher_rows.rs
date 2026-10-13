//! Native MTP teacher rows: the 2..=4-row draft forward that advances the draft
//! over the rows accepted in a speculative round.
//!
//! `MESH_SPECIALIZE_MTP_TEACHER_ROWS=batched` (default) runs all rows in one pass
//! of the draft block: T5 Q8 kernels in one masked five-token window and one
//! multi-row attention launch. `serial` runs the draft block once per row with T1
//! kernels and copies each row's hidden into the output. Batched columns may round
//! differently from T1 launches; the target verifies every emitted token, so only
//! draft proposals (acceptance) can change. w66 measured identical tokens and
//! acceptance and a 0.25 ms shorter teacher phase per round. One and five rows
//! always take the single-pass path and are unaffected.

use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

const ENV: &str = "MESH_SPECIALIZE_MTP_TEACHER_ROWS";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Serial,
    Batched,
}

fn parse(value: Option<&str>) -> Result<Mode> {
    match value {
        Some("serial") => Ok(Mode::Serial),
        None | Some("batched") => Ok(Mode::Batched),
        Some(other) => bail!("{ENV} must be serial or batched (found {other:?})"),
    }
}

/// Process-fixed teacher-row mode.
pub(super) fn mode() -> Result<Mode> {
    static VALUE: OnceLock<Result<Mode, String>> = OnceLock::new();
    let parsed = VALUE.get_or_init(|| match std::env::var(ENV) {
        Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
        Err(error) => Err(format!("{ENV}: {error}")),
    });
    parsed.clone().map_err(|error| anyhow!(error))
}

#[cfg(test)]
mod tests {
    use super::{Mode, parse};

    #[test]
    fn teacher_rows_default_to_batched() {
        assert_eq!(parse(None).unwrap(), Mode::Batched);
        assert_eq!(parse(Some("batched")).unwrap(), Mode::Batched);
    }

    #[test]
    fn teacher_rows_accept_serial() {
        assert_eq!(parse(Some("serial")).unwrap(), Mode::Serial);
    }

    #[test]
    fn teacher_rows_reject_other_values() {
        for junk in ["", "Batched", "serial ", "on", "5"] {
            assert!(parse(Some(junk)).is_err(), "{junk:?} must be rejected");
        }
    }
}
