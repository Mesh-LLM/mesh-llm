//! Process-fixed selector and pure planning for multi-row verify graph replay.
//!
//! Absent (`auto`, default) captures verify forwards (`Head::EveryRow`, 2..=5
//! rows) as CUDA graphs when the attention profile and KV dtype admit device
//! positions, and stays eager otherwise. `off` keeps every verify eager. `on`
//! requires an admissible stack.
//!
//! One executable exists per row count and recording flag. Like the M=1 decode
//! graph, every per-forward value is read from device memory: the tokens and
//! `past` are uploaded to a 24-byte ingress buffer before each launch, the graph
//! copies the tokens into the arena token slot, RoPE uses base tables offset on
//! device, and KV append, exact attention and the split partial read `past`
//! through a pointer. The split grid and workspace stride already cover the
//! session capacity for every past. Only a different session state allocation
//! or capacity changes node parameters; that re-captures and updates the
//! executable in place, falling back to re-instantiation. Captured kernels and
//! arguments are the eager ones except for the position variants, which run the
//! same device bodies, so replay arithmetic equals eager arithmetic.

use super::{
    decode_graph::{Counters, Mode, ensure_position_attention},
    program::VERIFY_ROWS,
    verify::MIN_VERIFY_ROWS,
};
use crate::kernels::{attention_profile::Profile, kv_dtype::KvDtype};
use anyhow::{Result, anyhow, bail, ensure};
use serde_json::{Value, json};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_VERIFY_GRAPH";

/// Verify row counts with an executable: `MIN_VERIFY_ROWS..=VERIFY_ROWS`.
pub(super) const ROW_COUNTS: usize = VERIFY_ROWS - MIN_VERIFY_ROWS + 1;
/// Executables per bank: one per row count and recording mode.
pub(super) const KEYS: usize = ROW_COUNTS * 2;
/// `[token u32; VERIFY_ROWS] | past u32`; unused token words are zero.
pub(super) const INGRESS_BYTES: usize = (VERIFY_ROWS + 1) * 4;
/// Byte offset of `past` in the ingress buffer (`VERIFY_ROWS * 4`).
pub(super) const PAST_OFFSET: u64 = 20;

fn parse(value: Option<&str>) -> Result<Mode> {
    match value {
        None | Some("auto") => Ok(Mode::Auto),
        Some("off") => Ok(Mode::Off),
        Some("on") => Ok(Mode::On),
        Some(other) => bail!("{ENV} must be auto, off or on (found {other:?})"),
    }
}

/// Read once per process; absent means auto, anything else invalid is an error.
pub(super) fn current() -> Result<Mode> {
    static VALUE: OnceLock<Result<Mode, String>> = OnceLock::new();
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

/// Same admission as the decode graph: exact or split-decode attention (both
/// have multi-row device-position variants) and BF16 KV storage.
pub(super) fn admit(attention: Profile, kv: KvDtype) -> Result<()> {
    ensure_position_attention(attention)?;
    crate::kernels::kv_dtype::ensure_graph_kv(kv, attention == Profile::SplitDecode, ENV)
}

/// Which executable a verify forward replays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Key {
    rows: usize,
    recording: bool,
    alternate: bool,
}

impl Key {
    pub(super) fn new(rows: usize, recording: bool) -> Result<Self> {
        ensure!(
            (MIN_VERIFY_ROWS..=VERIFY_ROWS).contains(&rows),
            "verify graph rows must be in {MIN_VERIFY_ROWS}..={VERIFY_ROWS}"
        );
        Ok(Self {
            rows,
            recording,
            alternate: false,
        })
    }

    pub(super) fn with_alternate(mut self, alternate: bool) -> Self {
        self.alternate = alternate;
        self
    }

    pub(super) fn rows(self) -> usize {
        self.rows
    }

    pub(super) fn alternate(self) -> bool {
        self.alternate
    }

    /// Dense index in `0..KEYS`.
    pub(super) fn index(self) -> usize {
        self.row_index() * 2 + usize::from(self.recording)
    }

    /// Dense row-count index in `0..ROW_COUNTS`.
    pub(super) fn row_index(self) -> usize {
        self.rows - MIN_VERIFY_ROWS
    }
}

/// Host tokens and past, in the ingress layout the captured graphs read.
pub(super) fn ingress_bytes(tokens: &[u32], past: usize) -> Result<[u8; INGRESS_BYTES]> {
    ensure!(
        tokens.len() <= VERIFY_ROWS,
        "verify graph ingress holds at most {VERIFY_ROWS} tokens"
    );
    let mut bytes = [0; INGRESS_BYTES];
    for (word, token) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(tokens) {
        word.copy_from_slice(&token.to_le_bytes());
    }
    bytes[VERIFY_ROWS * 4..].copy_from_slice(&u32::try_from(past)?.to_le_bytes());
    Ok(bytes)
}

/// `verify_graph` report field when the graph is constructed.
pub(super) fn report(
    counters: &Counters,
    launches_by_rows: &[usize; ROW_COUNTS],
    split: bool,
) -> Value {
    let by_rows: serde_json::Map<String, Value> = launches_by_rows
        .iter()
        .enumerate()
        .map(|(index, launches)| ((index + MIN_VERIFY_ROWS).to_string(), json!(launches)))
        .collect();
    json!({
        "mode": Mode::On.name(),
        "captures": counters.captures,
        "replays": counters.replays,
        "updates": counters.updates,
        "update_fallback_instantiations": counters.update_fallbacks,
        "instantiations": counters.instantiations,
        "launches": counters.launches,
        "launches_by_rows": by_rows,
        "keys": if split {
            "one executable per verify row count (2..=5), recording flag, and current GDN bank"
        } else {
            "one executable per verify row count (2..=5) and recording flag"
        },
        "scope": "verify only: ingress DtoD token copy, embedding, all layers (GDN record when recording), per-row head and GPU greedy, recorded per-prefix hidden export",
        "per_forward": "one 24-byte HtoD ingress upload, one cuGraphLaunch, one stream synchronize, rows*16-byte selection readback",
        "replays_are": "launches that reused the executable without capture",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_is_auto_and_off_and_on_parse() {
        assert_eq!(parse(None).unwrap(), Mode::Auto);
        assert_eq!(parse(Some("auto")).unwrap(), Mode::Auto);
        assert_eq!(parse(Some("off")).unwrap(), Mode::Off);
        assert_eq!(parse(Some("on")).unwrap(), Mode::On);
        for bad in ["", "ON", "true", "1", " off", "graph"] {
            assert!(parse(Some(bad)).is_err(), "{bad:?} must be rejected");
        }
    }

    #[test]
    fn admits_position_attention_with_bf16_kv_only() {
        assert!(admit(Profile::SplitDecode, KvDtype::Bf16).is_ok());
        assert!(admit(Profile::Exact, KvDtype::Bf16).is_ok());
        assert!(admit(Profile::Exact, KvDtype::Fp8).is_err());
        for profile in [
            Profile::Online,
            Profile::OnlineAudit,
            Profile::WarpFp64,
            Profile::UnrolledFp64,
            Profile::StagedFp64,
        ] {
            assert!(admit(profile, KvDtype::Bf16).is_err(), "{profile:?}");
        }
    }

    #[test]
    fn keys_cover_verify_rows_with_distinct_dense_indices() {
        let mut seen = [[false; 8]; 2];
        for rows in MIN_VERIFY_ROWS..=VERIFY_ROWS {
            for recording in [false, true] {
                for alternate in [false, true] {
                    let key = Key::new(rows, recording).unwrap().with_alternate(alternate);
                    assert_eq!(key.rows(), rows);
                    assert!(key.row_index() < ROW_COUNTS);
                    assert_eq!(key.alternate(), alternate);
                    let bank = &mut seen[usize::from(alternate)];
                    assert!(!bank[key.index()], "{key:?}");
                    bank[key.index()] = true;
                }
            }
        }
        assert_eq!(KEYS, 8);
        assert!(seen.into_iter().flatten().all(|used| used));
        assert!(Key::new(1, true).is_err());
        assert!(Key::new(VERIFY_ROWS + 1, false).is_err());
    }

    #[test]
    fn ingress_is_padded_tokens_then_past_little_endian() {
        let bytes = ingress_bytes(&[0x0102_0304, 7], 9).unwrap();
        assert_eq!(&bytes[..8], [4, 3, 2, 1, 7, 0, 0, 0]);
        assert!(bytes[8..20].iter().all(|&byte| byte == 0));
        assert_eq!(&bytes[20..], [9, 0, 0, 0]);
        assert_eq!(PAST_OFFSET, u64::try_from(VERIFY_ROWS * 4).unwrap());
        assert!(ingress_bytes(&[0; VERIFY_ROWS + 1], 0).is_err());
        assert!(ingress_bytes(&[1, 2], usize::MAX).is_err());
    }

    #[test]
    fn report_lists_launches_per_row_count() {
        let counters = Counters {
            captures: 4,
            launches: 9,
            ..Counters::default()
        };
        let value = report(&counters, &[1, 2, 3, 3], false);
        assert_eq!(value["launches_by_rows"]["2"], 1);
        assert_eq!(value["launches_by_rows"]["5"], 3);
        assert_eq!(value["captures"], 4);
    }
}
