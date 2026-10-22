//! Device-resident control block of a native-MTP speculative round.
//!
//! `MESH_SPECIALIZE_MTP_DEVICE_ROUND=off` (default) keeps the host decision: the
//! verify forward downloads every row's greedy record and the host scans for the
//! accepted prefix. `on` runs `mtp_round_control` (kernels/nvptx/mtp_round_control.rs)
//! after the verify head, in the same stream submission or graph replay, and the host
//! reads one 16-byte block `[accepted, correction, rollback_rows, stop_index]`.
//! `check` does both and fails the round if the device decision differs from the host
//! oracle `decide`, so the argmax chain stays independently checked.

use super::longest_accepted_prefix;
use anyhow::{Context as _, Result, bail, ensure};
use std::sync::OnceLock;

pub(in crate::kernels::cuda) const ENV: &str = "MESH_SPECIALIZE_MTP_DEVICE_ROUND";
pub(in crate::kernels::cuda) const CONTROL_BYTES: usize = 16;
/// Stop-token table width; unused entries hold `u32::MAX`, which no token equals.
pub(in crate::kernels::cuda) const MAX_STOPS: usize = 16;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kernels::cuda) enum Mode {
    Off,
    On,
    Check,
}

impl Mode {
    pub(in crate::kernels::cuda) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Check => "check",
        }
    }
}

fn parse(value: Option<&str>) -> Result<Mode> {
    match value {
        None | Some("off") => Ok(Mode::Off),
        Some("on") => Ok(Mode::On),
        Some("check") => Ok(Mode::Check),
        Some(other) => bail!("{ENV} must be off, on or check (found {other:?})"),
    }
}

/// Read once per process; absent means off, anything invalid is an error.
pub(in crate::kernels::cuda) fn current() -> Result<Mode> {
    static VALUE: OnceLock<Result<Mode, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            let parsed = match std::env::var(ENV) {
                Ok(value) => parse(Some(&value)),
                Err(std::env::VarError::NotPresent) => parse(None),
                Err(error) => Err(anyhow::anyhow!("{ENV} is not valid Unicode: {error}")),
            };
            parsed.map_err(|error| error.to_string())
        })
        .clone()
        .map_err(|message| anyhow::anyhow!(message))
}

/// One round's greedy acceptance outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kernels::cuda) struct Decision {
    pub(in crate::kernels::cuda) accepted: usize,
    pub(in crate::kernels::cuda) correction: u32,
    /// GDN rows to fold: 0 on full acceptance, `accepted + 1` otherwise.
    pub(in crate::kernels::cuda) rollback_rows: usize,
    /// First emitted index (`0..=accepted`) holding a stop token.
    pub(in crate::kernels::cuda) stop_index: Option<usize>,
}

/// What the kernel wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kernels::cuda) enum Control {
    Decided(Decision),
    /// A greedy record was not a finite in-vocabulary selection (or the row count
    /// was out of range); the host re-reads the records for the exact error.
    Rejected {
        row: u32,
    },
}

/// Parse and cross-validate the 16-byte block of a `rows`-row verify forward.
pub(in crate::kernels::cuda) fn parse_control(
    bytes: &[u8; CONTROL_BYTES],
    rows: usize,
    vocabulary: usize,
) -> Result<Control> {
    let words: [u32; 4] = std::array::from_fn(|index| {
        u32::from_le_bytes([
            bytes[index * 4],
            bytes[index * 4 + 1],
            bytes[index * 4 + 2],
            bytes[index * 4 + 3],
        ])
    });
    if words[0] == NONE {
        return Ok(Control::Rejected { row: words[1] });
    }
    let accepted = usize::try_from(words[0]).context("device accepted length overflows usize")?;
    let rollback_rows = usize::try_from(words[2]).context("device rollback overflows usize")?;
    ensure!(
        rows >= 2 && accepted < rows,
        "device accepted length {accepted} is outside {rows} verify rows"
    );
    ensure!(
        usize::try_from(words[1]).is_ok_and(|token| token < vocabulary),
        "device correction token is outside the vocabulary"
    );
    let expected = if accepted == rows - 1 {
        0
    } else {
        accepted + 1
    };
    ensure!(
        rollback_rows == expected,
        "device rollback rows {rollback_rows} disagree with accepted length {accepted}"
    );
    let stop_index = if words[3] == NONE {
        None
    } else {
        let index = usize::try_from(words[3]).context("device stop index overflows usize")?;
        ensure!(
            index <= accepted,
            "device stop index is past the emitted tokens"
        );
        Some(index)
    };
    Ok(Control::Decided(Decision {
        accepted,
        correction: words[1],
        rollback_rows,
        stop_index,
    }))
}

/// Host oracle with the kernel's semantics, over `proposals` and every verify row's
/// selected token.
pub(in crate::kernels::cuda) fn decide(
    proposals: &[u32],
    selected: &[u32],
    stops: &[u32],
) -> Result<Decision> {
    let accepted = longest_accepted_prefix(proposals, selected)?;
    let stop_index = selected[..=accepted]
        .iter()
        .position(|token| stops.contains(token));
    Ok(Decision {
        accepted,
        correction: selected[accepted],
        rollback_rows: if accepted == proposals.len() {
            0
        } else {
            accepted + 1
        },
        stop_index,
    })
}

/// The argmax chain implied by a decision when the records were not downloaded:
/// accepted proposals, then the correction.
pub(in crate::kernels::cuda) fn implied_chain(proposals: &[u32], decision: &Decision) -> Vec<u32> {
    let mut chain = proposals[..decision.accepted].to_vec();
    chain.push(decision.correction);
    chain
}

#[cfg(test)]
mod tests {
    use super::{Control, Decision, Mode, decide, implied_chain, parse, parse_control};

    fn block(words: [u32; 4]) -> [u8; 16] {
        let mut bytes = [0; 16];
        for (chunk, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn switch_defaults_off_and_rejects_other_spellings() {
        assert_eq!(parse(None).unwrap(), Mode::Off);
        assert_eq!(parse(Some("on")).unwrap(), Mode::On);
        assert_eq!(parse(Some("check")).unwrap(), Mode::Check);
        for bad in ["", "ON", "1", "true", "auto"] {
            assert!(parse(Some(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn rejection_at_every_draft_position_rolls_back_accepted_plus_one() {
        let proposals = [10, 11, 12, 13];
        for reject in 0..proposals.len() {
            let mut selected = vec![10, 11, 12, 13, 99];
            selected[reject] = 77;
            let decision = decide(&proposals, &selected, &[]).unwrap();
            assert_eq!(decision.accepted, reject);
            assert_eq!(decision.correction, 77);
            assert_eq!(decision.rollback_rows, reject + 1);
        }
    }

    #[test]
    fn full_acceptance_takes_the_bonus_row_and_folds_nothing() {
        let decision = decide(&[5, 6], &[5, 6, 9], &[]).unwrap();
        assert_eq!(
            decision,
            Decision {
                accepted: 2,
                correction: 9,
                rollback_rows: 0,
                stop_index: None
            }
        );
        assert_eq!(implied_chain(&[5, 6], &decision), [5, 6, 9]);
    }

    #[test]
    fn stop_index_is_the_first_emitted_stop_and_ignores_rejected_rows() {
        let decision = decide(&[5, 8, 7], &[5, 8, 3, 8], &[8, 2]).unwrap();
        assert_eq!(decision.accepted, 2);
        assert_eq!(decision.stop_index, Some(1));
        let beyond = decide(&[5, 6], &[5, 4, 8], &[8]).unwrap();
        assert_eq!(beyond.accepted, 1);
        assert_eq!(beyond.stop_index, None);
        let correction = decide(&[5], &[6, 8], &[6]).unwrap();
        assert_eq!(correction.stop_index, Some(0));
    }

    #[test]
    fn control_block_round_trips_the_oracle() {
        let decision = decide(&[5, 9, 7], &[5, 4, 1, 1], &[4]).unwrap();
        let bytes = block([1, 4, 2, 1]);
        assert_eq!(
            parse_control(&bytes, 4, 248_320).unwrap(),
            Control::Decided(decision)
        );
    }

    #[test]
    fn control_block_validation_catches_inconsistent_words() {
        let vocabulary = 248_320;
        assert_eq!(
            parse_control(&block([u32::MAX, 3, 0, u32::MAX]), 4, vocabulary).unwrap(),
            Control::Rejected { row: 3 }
        );
        for words in [
            [4, 1, 0, u32::MAX],
            [1, 248_320, 2, u32::MAX],
            [1, 1, 0, u32::MAX],
            [3, 1, 4, u32::MAX],
            [1, 1, 2, 2],
        ] {
            assert!(
                parse_control(&block(words), 4, vocabulary).is_err(),
                "{words:?}"
            );
        }
        assert!(parse_control(&block([3, 1, 0, u32::MAX]), 4, vocabulary).is_ok());
    }
}
