//! Stream multi-row verify, GDN restore, cursor rewind and replay check.
//!
//! One prefilled base session is forked per accepted count `a` in `0..=depth`.
//! A reference session advances by M=1 stream decodes and supplies greedy tokens
//! `g1..g(depth+1)` and the state every candidate must reach. For each `a` the
//! candidate verifies `[pending, g1..ga, wrong..]` (`depth + 1` rows), restores
//! its GDN snapshot, rewinds to the prompt length and replays `[pending, g1..ga]`;
//! it must then match the reference after `a + 1` decodes in GDN bytes,
//! committed K/V bytes, every other region, and cursor.

use super::{StreamForward, gdn_snapshot::GdnSnapshot};
use crate::kernels::{
    cuda::{
        driver::{Context, Module},
        resident_model::Session,
        resident_weights::ResidentWeights,
    },
    kv_dtype::{self, KvDtype},
    stream_verify_check::StreamVerifyLoadRequest,
};
use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

mod layer00_comparison;
mod layer00_diagnostic;
mod recovery;

const PROFILE_ENV_PREFIX: &str = "MESH_SPECIALIZE_";

pub(in crate::kernels) fn run(request: StreamVerifyLoadRequest<'_>) -> Result<Value> {
    ensure!(
        request.ptx.contains(".target sm_120a"),
        "stream verify check requires SM120a PTX"
    );
    let kv = kv_dtype::current()?;
    ensure!(
        kv == KvDtype::Bf16,
        "stream verify check requires {}=bf16 (found {})",
        kv_dtype::ENV,
        kv.name()
    );
    let depth = request.depth.get();
    let capacity = crate::kernels::stream_verify_check::required_capacity(
        request.tokens.len(),
        request.depth,
    )?;
    ensure!(
        request.config.capacity >= capacity,
        "stream verify check needs capacity {capacity}"
    );
    let context = Context::new(request.device)?;
    let info = context.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "stream verify check requires SM120"
    );
    let module = Module::load(&context, request.ptx)?;
    let weights = ResidentWeights::load(&context, request.artifact, request.objects)?;
    let max_rows = request.tokens.len().max(super::program::VERIFY_ROWS);
    let mut stream = StreamForward::new(&weights, &module, request.config, max_rows)?;
    stream.enable_gdn_record()?;
    let shape = &request.config.attention_shape;
    let harness = Harness {
        context: &context,
        stream: &stream,
        prompt: request.tokens.len(),
        kv_row_bytes: shape.kv_heads * shape.head_width * 2,
        vocabulary: request.config.vocabulary,
    };
    let mut base = Session::new(&context, request.config)?;
    context.synchronize()?;
    let pending = stream.forward(request.tokens, &mut base, false)?.token;
    let mut reference = base.fork(&context)?;
    let mut snapshot = GdnSnapshot::new(&context, &base)?;
    context.synchronize()?;
    let base_gdn = harness.digests(&base)?;
    let mut decoded = Decoded::default();
    let mut cases = Vec::with_capacity(depth + 1);
    for accepted in 0..=depth {
        let input = decoded.tokens.last().copied().unwrap_or(pending);
        decoded.push(stream.forward(&[input], &mut reference, true)?)?;
        let case = Case {
            accepted,
            depth,
            pending,
        };
        let fixed = Fixed {
            decoded: &decoded,
            base: &base,
            base_gdn: &base_gdn,
            reference: &reference,
        };
        cases.push(harness.case(&case, &fixed, &mut snapshot)?);
    }
    let mut result = report(Summary {
        info: serde_json::to_value(info)?,
        stream: stream.report(),
        record_bytes: stream.gdn_record_bytes(),
        snapshot: json!({"bytes": snapshot.bytes(), "regions": snapshot.regions().count()}),
        depth,
        prompt: request.tokens,
        pending,
        decoded: &decoded,
        cases,
    });
    layer00_comparison::attach(
        &mut result,
        (|| {
            let wrong = Case {
                accepted: 0,
                depth: 1,
                pending,
            }
            .verify_input(&decoded.tokens, harness.vocabulary)?;
            layer00_diagnostic::run(&stream, &base, ([pending, decoded.tokens[0]], &wrong))
        })(),
    );
    drop(reference);
    drop(snapshot);
    recovery::attach(&mut result, &stream, &base);
    Ok(result)
}

/// Reference M=1 decodes: greedy token and top-2 BF16 logit margin per step.
#[derive(Default)]
struct Decoded {
    tokens: Vec<u32>,
    margins: Vec<Option<f32>>,
}

impl Decoded {
    fn push(&mut self, output: super::StreamOutput) -> Result<()> {
        let logits = output.logits.context("reference decode omitted logits")?;
        self.tokens.push(output.token);
        self.margins.push(top2_margin(&logits));
        Ok(())
    }
}

/// Inputs every case reads but none modifies.
struct Fixed<'a, 'ctx> {
    decoded: &'a Decoded,
    base: &'a Session<'ctx>,
    base_gdn: &'a Digests,
    reference: &'a Session<'ctx>,
}

struct Case {
    accepted: usize,
    depth: usize,
    pending: u32,
}

impl Case {
    /// `[pending, g1..ga]` followed by tokens that differ from `g(a+1)`.
    fn verify_input(&self, greedy: &[u32], vocabulary: usize) -> Result<Vec<u32>> {
        let next = *greedy
            .get(self.accepted)
            .context("reference greedy does not cover the accepted count")?;
        let wrong = u32::try_from((usize::try_from(next)? + 1) % vocabulary)?;
        let mut input = vec![self.pending];
        input.extend_from_slice(&greedy[..self.accepted]);
        input.resize(self.depth + 1, wrong);
        Ok(input)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Gdn,
    Kv,
    Other,
}

fn kind(name: &str) -> Kind {
    if name.ends_with(".gdn.recurrent") || name.ends_with(".gdn.history") {
        Kind::Gdn
    } else if kv_dtype::is_kv_region(name) {
        Kind::Kv
    } else {
        Kind::Other
    }
}

struct Harness<'a, 'm, 'w, 'ctx> {
    context: &'ctx Context,
    stream: &'a StreamForward<'m, 'w, 'ctx>,
    prompt: usize,
    kv_row_bytes: usize,
    vocabulary: usize,
}

type Digests = Vec<(String, Kind, String)>;

impl Harness<'_, '_, '_, '_> {
    /// SHA-256 of every region; K/V regions cover only committed rows `0..past`.
    fn digests(&self, session: &Session<'_>) -> Result<Digests> {
        let past = session.cursor.past();
        let mut digests = Vec::with_capacity(session.state.layout().regions.len());
        for region in &session.state.layout().regions {
            let kind = kind(&region.name);
            let length = match kind {
                Kind::Kv => past * self.kv_row_bytes,
                Kind::Gdn | Kind::Other => usize::try_from(region.length)?,
            };
            let mut bytes = vec![0_u8; length];
            session.state.read_region_at(&region.name, 0, &mut bytes)?;
            let digest = hex::encode(Sha256::digest(&bytes));
            digests.push((region.name.clone(), kind, digest));
        }
        Ok(digests)
    }

    /// Verify, restore, rewind and replay the accepted prefix: row tokens, cursor
    /// and restored GDN bytes must match the incremental reference, and state
    /// bytes must match whenever the replay dispatches the reference's M=1
    /// decode path.
    ///
    /// The state byte comparison is enforced only when no row is rejected
    /// (`a == 0`): the replay is then a single-token `forward`, the same
    /// dispatch as the reference's incremental decodes. For `a >= 1` the replay
    /// runs the multi-row verify schedule (`replay`: exact-token SIMT kernels
    /// for 2..=4 rows, sliced-K otherwise) while the reference decodes one token
    /// at a time, and `verify_schedule.rs` documents that those kernels are not
    /// bit-identical to `baseline`. The byte facts are still recorded, but
    /// expected schedule divergence does not fail the case.
    fn case(
        &self,
        case: &Case,
        fixed: &Fixed<'_, '_>,
        snapshot: &mut GdnSnapshot<'_>,
    ) -> Result<Value> {
        let Fixed {
            decoded,
            base,
            base_gdn,
            reference,
        } = *fixed;
        let a = case.accepted;
        let greedy = &decoded.tokens;
        let input = case.verify_input(greedy, self.vocabulary)?;
        let mut candidate = base.fork(self.context)?;
        self.context.synchronize()?;
        snapshot.capture(&candidate)?;
        let verify = self.stream.forward_verify(&input, &mut candidate)?;
        let hidden = self.hidden_export(input.len(), a)?;
        let rows_equal: Vec<bool> = (0..=a).map(|r| verify.tokens[r] == greedy[r]).collect();
        snapshot.restore(&mut candidate)?;
        let restored = compare(base_gdn, &self.digests(&candidate)?, Some(Kind::Gdn));
        candidate.cursor.rewind(self.prompt)?;
        let replay = self.replay(&input[..=a], &mut candidate)?;
        let replay_mismatches = replay
            .iter()
            .zip(greedy)
            .filter(|(left, right)| left != right)
            .count();
        let state = compare(&self.digests(reference)?, &self.digests(&candidate)?, None);
        let state_schedules_coincide = a == 0;
        let fold = self.fold_case(base, &input, a)?;
        let cursor_equal = candidate.cursor.past() == reference.cursor.past()
            && !candidate.cursor.is_poisoned()
            && !reference.cursor.is_poisoned();
        let passed = rows_equal.iter().all(|&equal| equal)
            && replay_mismatches == 0
            && restored.mismatched.is_empty()
            && (state.mismatched.is_empty() || !state_schedules_coincide)
            && cursor_equal
            && hidden["passed"] == true
            && fold["passed"] == true;
        Ok(json!({
            "accepted": a,
            "verify_input": input,
            "verify_tokens": verify.tokens,
            "verify_past": verify.past,
            "reference_tokens": &greedy[..=a],
            "per_row_tokens_equal": rows_equal,
            "verify_row_token_equal": verify.tokens[a] == greedy[a],
            "replay_tokens": replay,
            "replay_token_mismatches": replay_mismatches,
            "gdn_restore_equal": restored.mismatched.is_empty(),
            "gdn_state_bytes_equal": state.gdn,
            "kv_committed_bytes_equal": state.kv,
            "other_state_bytes_equal": state.other,
            "mismatched_regions": state.mismatched,
            "state_schedules_coincide": state_schedules_coincide,
            "cursor_equal": cursor_equal,
            "candidate_past": candidate.cursor.past(),
            "reference_past": reference.cursor.past(),
            "hidden_export": hidden,
            "fold": fold,
            "reference_top2_margins": (!passed).then_some(&decoded.margins[..=a]),
            "passed": passed,
        }))
    }

    /// Record+fold: verify `input` recorded on a fork of `base`, fold `a + 1` rows,
    /// and compare with a fresh forward of exactly the accepted rows (no verify,
    /// no snapshot): cursor and row tokens must match, and state bytes must match
    /// whenever both sides dispatch the same projection schedule.
    ///
    /// The byte comparison is enforced when every row is accepted
    /// (`rows == input.len()`): the folded `input.len()`-row verify and the fresh
    /// replay of the same rows dispatch the same verify schedule. When a row is
    /// rejected, the fresh side follows the row-count-dependent schedule (`replay`:
    /// M=1 decode `forward` for one token, exact-token SIMT kernels for 2..=4 rows,
    /// sliced-K otherwise) while the folded side always runs the full
    /// `input.len()`-row verify, and `verify_schedule.rs` documents that those
    /// kernels are not bit-identical. The byte facts are still recorded, but
    /// expected schedule divergence does not fail the case.
    fn fold_case(&self, base: &Session<'_>, input: &[u32], a: usize) -> Result<Value> {
        let rows = a + 1;
        let schedules_coincide = rows == input.len();
        let mut folded = base.fork(self.context)?;
        self.context.synchronize()?;
        let verify = self.stream.forward_verify_recorded(input, &mut folded)?;
        let kept = self.stream.fold_gdn(&mut folded, rows)?;
        let mut fresh = base.fork(self.context)?;
        self.context.synchronize()?;
        let fresh_tokens = self.replay(&input[..rows], &mut fresh)?;
        let state = compare(&self.digests(&fresh)?, &self.digests(&folded)?, None);
        let cursor_equal = folded.cursor.past() == fresh.cursor.past()
            && kept == self.prompt + rows
            && !folded.cursor.is_poisoned();
        let rows_equal = verify.tokens[..rows] == fresh_tokens[..];
        let passed =
            cursor_equal && rows_equal && (state.mismatched.is_empty() || !schedules_coincide);
        Ok(json!({
            "rows": rows,
            "schedules_coincide": schedules_coincide,
            "gdn_state_bytes_equal": state.gdn,
            "kv_committed_bytes_equal": state.kv,
            "other_state_bytes_equal": state.other,
            "mismatched_regions": state.mismatched,
            "cursor_equal": cursor_equal,
            "verify_rows_equal_fresh_tokens": rows_equal,
            "passed": passed,
        }))
    }

    /// Replay the accepted prefix: M=1 through `forward`, otherwise one verify forward.
    fn replay(&self, tokens: &[u32], session: &mut Session<'_>) -> Result<Vec<u32>> {
        if let [token] = tokens {
            return Ok(vec![self.stream.forward(&[*token], session, false)?.token]);
        }
        Ok(self.stream.forward_verify(tokens, session)?.tokens)
    }

    /// Exported rows must equal the arena's final-residual rows, whole and at row `a`.
    fn hidden_export(&self, rows: usize, a: usize) -> Result<Value> {
        let width = self.stream.hidden_width();
        let mut equal = Vec::with_capacity(2);
        for (first, count) in [(0, rows), (a, 1)] {
            let exported = self.stream.export_hidden(first, count)?;
            let mut bytes = vec![0_u8; exported.len()];
            exported.download(&mut bytes)?;
            equal.push(bytes == self.stream.read_hidden(first, count)?);
        }
        Ok(json!({
            "shape": [rows, width],
            "dtype": "bf16",
            "all_rows_equal": equal[0],
            "accepted_row_equal": equal[1],
            "passed": equal.iter().all(|&e| e),
        }))
    }
}

struct Comparison {
    gdn: bool,
    kv: bool,
    other: bool,
    mismatched: Vec<String>,
}

/// Compare two digest lists from one layout, optionally restricted to `only`.
fn compare(left: &Digests, right: &Digests, only: Option<Kind>) -> Comparison {
    let mismatched: Vec<(String, Kind)> = left
        .iter()
        .zip(right)
        .filter(|(l, _)| only.is_none_or(|kind| l.1 == kind))
        .filter(|(l, r)| l != r)
        .map(|(l, _)| (l.0.clone(), l.1))
        .collect();
    let equal = |kind: Kind| !mismatched.iter().any(|(_, k)| *k == kind);
    let lengths_differ = left.len() != right.len();
    Comparison {
        gdn: equal(Kind::Gdn) && !lengths_differ,
        kv: equal(Kind::Kv) && !lengths_differ,
        other: equal(Kind::Other) && !lengths_differ,
        mismatched: mismatched
            .into_iter()
            .map(|(name, _)| name)
            .chain(lengths_differ.then(|| "<layout length>".to_owned()))
            .collect(),
    }
}

/// Difference between the largest and second-largest finite BF16 logits.
fn top2_margin(logits: &[u16]) -> Option<f32> {
    let mut best = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    for value in logits
        .iter()
        .map(|&bits| f32::from_bits(u32::from(bits) << 16))
    {
        if !value.is_finite() {
            continue;
        }
        if value > best {
            second = best;
            best = value;
        } else if value > second {
            second = value;
        }
    }
    second.is_finite().then_some(best - second)
}

struct Summary<'a> {
    info: Value,
    stream: Value,
    snapshot: Value,
    record_bytes: usize,
    depth: usize,
    prompt: &'a [u32],
    pending: u32,
    decoded: &'a Decoded,
    cases: Vec<Value>,
}

pub(super) fn profile_env() -> BTreeMap<String, String> {
    std::env::vars_os()
        .filter_map(|(key, value)| {
            let key = key.into_string().ok()?;
            key.starts_with(PROFILE_ENV_PREFIX)
                .then(|| (key, value.to_string_lossy().into_owned()))
        })
        .collect()
}

fn report(summary: Summary<'_>) -> Value {
    let field = |name: &str| -> Vec<Value> {
        summary
            .cases
            .iter()
            .map(|case| case[name].clone())
            .collect()
    };
    let replay_mismatches: u64 = summary
        .cases
        .iter()
        .filter_map(|case| case["replay_token_mismatches"].as_u64())
        .sum();
    let all_passed = summary.cases.len() == summary.depth + 1
        && summary.cases.iter().all(|case| case["passed"] == true);
    json!({
        "schema_version": 1,
        "kind": "stream-native-mtp-verify-check",
        "fold_record_bytes": summary.record_bytes,
        "device": summary.info,
        "profile_env": profile_env(),
        "kv_dtype": KvDtype::Bf16.name(),
        "depth": summary.depth,
        "verify_rows": summary.depth + 1,
        "prompt_tokens": summary.prompt.len(),
        "prompt_token_ids": summary.prompt,
        "pending_token": summary.pending,
        "reference_greedy": summary.decoded.tokens,
        "per_row_tokens_equal": field("per_row_tokens_equal"),
        "replay_token_mismatch": replay_mismatches,
        "gdn_restore_equal": field("gdn_restore_equal"),
        "gdn_state_bytes_equal": field("gdn_state_bytes_equal"),
        "kv_committed_bytes_equal": field("kv_committed_bytes_equal"),
        "cursor_equal": field("cursor_equal"),
        "hidden_export": field("hidden_export"),
        "fold_state_bytes_equal_fresh": field("fold"),
        "gdn_snapshot": summary.snapshot,
        "stream_forward": summary.stream,
        "cases": summary.cases,
        "all_passed": all_passed,
        "native_mtp_admitted": false,
        "timing_claim": false,
    })
}

#[cfg(test)]
mod tests {
    use super::{Case, Kind, compare, kind, top2_margin};

    #[test]
    fn verify_input_keeps_accepted_greedy_then_rejects_the_next_one() {
        let case = Case {
            accepted: 2,
            depth: 4,
            pending: 9,
        };
        assert_eq!(
            case.verify_input(&[3, 4, 7, 1, 2], 8).unwrap(),
            [9, 3, 4, 0, 0]
        );
        let full = Case {
            accepted: 4,
            ..case
        };
        assert_eq!(
            full.verify_input(&[3, 4, 7, 1, 2], 8).unwrap(),
            [9, 3, 4, 7, 1]
        );
    }

    #[test]
    fn regions_are_classified_by_suffix() {
        assert_eq!(kind("layers.00.gdn.recurrent"), Kind::Gdn);
        assert_eq!(kind("layers.00.gdn.history"), Kind::Gdn);
        assert_eq!(kind("layers.03.attention.k"), Kind::Kv);
        assert_eq!(kind("layers.03.something"), Kind::Other);
    }

    #[test]
    fn comparison_reports_only_differing_kinds() {
        let left = vec![
            ("g".to_owned(), Kind::Gdn, "a".to_owned()),
            ("k".to_owned(), Kind::Kv, "b".to_owned()),
        ];
        let mut right = left.clone();
        right[1].2 = "c".to_owned();
        let all = compare(&left, &right, None);
        assert!(all.gdn && !all.kv && all.other);
        assert_eq!(all.mismatched, ["k"]);
        assert!(
            compare(&left, &right, Some(Kind::Gdn))
                .mismatched
                .is_empty()
        );
    }

    #[test]
    fn margin_is_top_two_finite_difference() {
        assert_eq!(top2_margin(&[0x3f80, 0x4000, 0x7fc0, 0x4040]), Some(1.0));
        assert_eq!(top2_margin(&[0x3f80]), None);
    }
}
