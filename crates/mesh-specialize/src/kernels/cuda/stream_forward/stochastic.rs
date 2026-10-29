//! Correctness diagnostic: actual M=1 target logits and sampled native MTP q.
//! No graphs, target speculation, cursor rewinds, or throughput claims.
use super::StreamForward;
use crate::{
    engine::{
        sampling::distribution::{self, Distribution, SequenceRng, Verification},
        session::Cursor,
    },
    kernels::{
        DecoderConfig,
        cuda::{
            driver::{Buffer, Context},
            resident_model, resident_mtp,
            resident_native_mtp_forward::{self, drain_chain_context},
            resident_state::ResidentState,
        },
        sampling_request,
    },
};
use anyhow::{Context as _, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};

const VOCABULARY: usize = 248_320;
const PROPOSAL_ROWS: usize = 131_072;

/// Group request arguments instead of exceeding the function argument lint.
pub(in crate::kernels::cuda) struct Request<'a> {
    pub(in crate::kernels::cuda) config: &'a DecoderConfig,
    pub(in crate::kernels::cuda) prompt: &'a [u32],
    pub(in crate::kernels::cuda) outputs: usize,
    pub(in crate::kernels::cuda) depth: usize,
    pub(in crate::kernels::cuda) sampling: &'a sampling_request::Request,
}

/// Retire context-wide BEFORE dropping the value, on success, error, or unwind.
/// Each temporary GPU owner gets its own wrapper, not just an outer guard.
struct Retired<'ctx, T> {
    value: T,
    context: &'ctx Context,
}

impl<'ctx, T> Retired<'ctx, T> {
    const fn new(value: T, context: &'ctx Context) -> Self {
        Self { value, context }
    }
}

impl<T> Drop for Retired<'_, T> {
    fn drop(&mut self) {
        if let Err(error) = drain_chain_context(self.context) {
            tracing::error!(%error, "stochastic diagnostic could not retire CUDA owners");
            std::process::exit(70);
        }
    }
}

#[derive(Default, Serialize)]
struct Counts {
    target_forwards: usize,
    target_rows: usize,
    draft_forwards: usize,
    draft_rows: usize,
    draft_head_forwards: usize,
    rebuilds: usize,
    rebuild_rows: usize,
    target_normalizations: usize,
    hidden_exports: usize,
    hidden_copy_bytes: usize,
    target_logit_downloads: usize,
    draft_logit_downloads: usize,
    logit_download_bytes: usize,
    proposal_draws: usize,
    verification_draws: usize,
    target_draws: usize,
    teacher_rows: usize,
    reused_draft_rounds: usize,
}

struct State<'ctx> {
    target: resident_model::Session<'ctx>,
    /// True target residuals, normalized with the target norm, one per consumed ID.
    hidden: Vec<Buffer<'ctx>>,
    /// Exact prompt plus emitted tokens, including one unconsumed pending token.
    history: Vec<u32>,
    generated: Vec<u32>,
    rng: SequenceRng,
    counts: Counts,
    rounds: Vec<Value>,
    retained_draft: Option<Retired<'ctx, DraftState<'ctx>>>,
    reuse_draft: bool,
}

/// Parent must construct `draft.with_host_selection()` and register this module.
/// Returns fixed-count generation; EOS has no special treatment in this diagnostic.
pub(in crate::kernels::cuda) fn run<'ctx>(
    stream: &StreamForward<'_, '_, 'ctx>,
    draft: &resident_native_mtp_forward::Model<'_, 'ctx>,
    request: &Request<'_>,
) -> Result<Value> {
    let reserved = validate(stream, request)?;
    let reuse_draft = match std::env::var("MESH_SPECIALIZE_STOCHASTIC_REUSE") {
        Err(std::env::VarError::NotPresent) => false,
        Ok(value) if value == "off" => false,
        Ok(value) if value == "on" => true,
        _ => anyhow::bail!("MESH_SPECIALIZE_STOCHASTIC_REUSE must be off or on"),
    };
    let parameters = request.sampling.parameters()?;
    let map = draft.proposal_tokens();
    ensure!(
        map.len() == PROPOSAL_ROWS,
        "native proposal map extent mismatch"
    );
    let ids = (0..map.len())
        .map(|row| {
            map.target_id(row)
                .map(|id| id.value())
                .context("proposal map row missing")
        })
        .collect::<Result<Vec<_>>>()?;
    validate_map(&ids, VOCABULARY)?;
    let cursor = Cursor::new(request.config.capacity)?;
    drain_chain_context(stream.context)?;
    let target = resident_model::Session {
        state: ResidentState::new_with_format(
            stream.context,
            &request.config.state_layout,
            stream.v_format.clone(),
        )?,
        cursor,
    };
    let mut state = Retired::new(
        State {
            target,
            hidden: Vec::with_capacity(reserved),
            history: Vec::with_capacity(reserved),
            generated: Vec::with_capacity(request.outputs),
            rng: SequenceRng::new(request.sampling.seed),
            counts: Counts::default(),
            rounds: Vec::new(),
            retained_draft: None,
            reuse_draft,
        },
        stream.context,
    );
    let state = &mut state.value;
    let mut last_logits = None;
    for &token in request.prompt {
        last_logits = Some(advance(stream, draft, state, token)?);
        state.history.push(token);
    }
    let initial = Distribution::from_bf16(
        &last_logits.context("prompt produced no target logits")?,
        &parameters,
        &state.history,
    )?
    .sample_seeded(&mut state.rng);
    state.counts.target_draws += 1;
    emit(state, initial);
    while state.generated.len() < request.outputs {
        round(stream, draft, request, &ids, state)?;
    }
    ensure!(
        state.generated.len() == request.outputs,
        "output budget invariant failed"
    );
    ensure!(
        state.target.cursor.past() == state.history.len() - 1,
        "target must end before the last pending token"
    );
    drain_chain_context(stream.context)?;
    Ok(json!({
        "diagnostic":"actual_cuda_stochastic_native_mtp_serial",
        "tokens":state.generated, "request":request.sampling,
        "prompt_tokens":request.prompt.len(), "outputs":request.outputs, "depth":request.depth,
        "capacity":request.config.capacity, "reserved_capacity":reserved,
        "target_past":state.target.cursor.past(), "history_tokens":state.history.len(),
        "retained_true_target_hidden_rows":state.hidden.len(),
        "draft_final_past":null, "draft_retirement":"fresh session per proposal round; retired before return",
        "mapping":{"rows":ids.len(),"target_vocabulary":VOCABULARY,"injective":true},
        "counts":state.counts, "rounds":state.rounds,
        "draft_reuse":state.reuse_draft,
        "rng_schedule":"initial target; interleaved proposal then two verification draws; target bonus after full acceptance",
        "unused_proposal_draws":0, "target_execution":"eager serial M=1 including prompt",
        "draft_execution":"host logits; serial true-hidden rebuild every proposal round",
        "retirement":"whole-context fence before every owned GPU temporary/session release; failure exits without unwind",
        "counter_scope":"successful API-level forwards, hidden exports, normalizations and logit readbacks; excludes internal kernel traffic",
        "scope":"diagnostic only; no ordinary/MTP same-seed path, runtime parity, or performance claim"
    }))
}

fn validate(stream: &StreamForward<'_, '_, '_>, request: &Request<'_>) -> Result<usize> {
    ensure!(
        (2..=256).contains(&request.outputs),
        "outputs must be 2..=256"
    );
    ensure!(matches!(request.depth, 1 | 4), "depth must be 1 or 4");
    ensure!(
        (1..=32_767).contains(&request.prompt.len()),
        "prompt must be 1..=32767"
    );
    ensure!(
        request.config.vocabulary == VOCABULARY
            && stream.shapes.vocabulary == VOCABULARY
            && request.config.hidden == 5120
            && stream.hidden_width() == 5120,
        "stochastic native MTP requires checked target geometry"
    );
    ensure!(
        request.prompt.iter().all(|&id| (id as usize) < VOCABULARY),
        "prompt ID outside vocabulary"
    );
    ensure!(
        stream.decode_graph.is_none() && stream.verify_graph.is_none(),
        "stochastic diagnostic requires an eager-only stream with both graphs disabled"
    );
    let reserved = request
        .prompt
        .len()
        .checked_add(request.outputs)
        .and_then(|n| n.checked_add(request.depth + 1))
        .context("capacity reservation overflow")?;
    ensure!(
        reserved <= request.config.capacity && reserved <= stream.rope.positions,
        "stochastic diagnostic reservation exceeds session or stream RoPE capacity"
    );
    Ok(reserved)
}

fn emit(state: &mut State<'_>, token: u32) {
    state.generated.push(token);
    state.history.push(token);
}

/// Only committed/pending target IDs enter this call. Rejected proposals never do.
fn advance<'ctx>(
    stream: &StreamForward<'_, '_, 'ctx>,
    draft: &resident_native_mtp_forward::Model<'_, 'ctx>,
    state: &mut State<'ctx>,
    token: u32,
) -> Result<Vec<u16>> {
    let output = stream.forward(&[token], &mut state.target, true)?;
    state.counts.target_forwards += 1;
    state.counts.target_rows += 1;
    let logits = output.logits.context("M=1 target logits missing")?;
    ensure!(logits.len() == VOCABULARY, "target logit extent mismatch");
    state.counts.target_logit_downloads += 1;
    state.counts.logit_download_bytes += logits.len() * 2;
    let raw = Retired::new(stream.export_hidden(0, 1)?, stream.context);
    state.counts.hidden_exports += 1;
    state.counts.hidden_copy_bytes += raw.value.len();
    let mut normalized = Retired::new(
        Some(draft.target_hidden(stream.context, stream.module, &raw.value, 1)?),
        stream.context,
    );
    state.counts.target_normalizations += 1;
    drain_chain_context(stream.context)?;
    state.hidden.push(
        normalized
            .value
            .take()
            .context("normalized target hidden missing")?,
    );
    ensure!(
        state.hidden.len() == state.target.cursor.past(),
        "true target hidden alignment lost"
    );
    Ok(logits)
}

struct DraftState<'ctx> {
    session: resident_mtp::Session<'ctx>,
    output: Option<resident_native_mtp_forward::Output<'ctx>>,
}

/// Fresh KV, with row i receiving true target h[i] and committed successor c[i+1].
/// At the last row c[i+1] is pending. No speculative hidden survives a rebuild.
fn rebuild<'ctx>(
    stream: &StreamForward<'_, '_, 'ctx>,
    draft: &resident_native_mtp_forward::Model<'_, 'ctx>,
    config: &DecoderConfig,
    state: &mut State<'ctx>,
) -> Result<Retired<'ctx, DraftState<'ctx>>> {
    ensure!(
        state.history.len() == state.hidden.len() + 1,
        "shifted rebuild prefix mismatch"
    );
    let mut rebuilt = Retired::new(
        DraftState {
            session: resident_mtp::Session::new(stream.context, config)?,
            output: None,
        },
        stream.context,
    );
    state.counts.rebuilds += 1;
    for (row, hidden) in state.hidden.iter().enumerate() {
        let token = state.history[row + 1];
        if row + 1 == state.hidden.len() {
            let output = draft.forward(
                stream.context,
                stream.module,
                &[token],
                hidden,
                &mut rebuilt.value.session,
            )?;
            rebuilt.value.output = Some(output);
            state.counts.draft_head_forwards += 1;
            state.counts.draft_logit_downloads += 1;
            state.counts.logit_download_bytes += PROPOSAL_ROWS * 2;
        } else {
            let temporary = Retired::new(
                draft.forward_hidden(
                    stream.context,
                    stream.module,
                    &[token],
                    hidden,
                    &mut rebuilt.value.session,
                )?,
                stream.context,
            );
            ensure!(
                temporary.value.1 == row + 1,
                "draft rebuild cursor mismatch"
            );
        }
        state.counts.draft_forwards += 1;
        state.counts.draft_rows += 1;
        state.counts.rebuild_rows += 1;
    }
    ensure!(
        rebuilt.value.session.cursor.past() == state.hidden.len(),
        "draft rebuild end mismatch"
    );
    let output = rebuilt
        .value
        .output
        .as_ref()
        .context("draft rebuild has no output")?;
    ensure!(
        output.logits.len() == PROPOSAL_ROWS,
        "native stochastic driver requires with_host_selection and full host logits"
    );
    Ok(rebuilt)
}

fn round<'ctx>(
    stream: &StreamForward<'_, '_, 'ctx>,
    draft: &resident_native_mtp_forward::Model<'_, 'ctx>,
    request: &Request<'_>,
    ids: &[u32],
    state: &mut State<'ctx>,
) -> Result<()> {
    let parameters = request.sampling.parameters()?;
    let count = request
        .depth
        .min(request.outputs - state.generated.len() - 1);
    let base = state.target.cursor.past();
    let mut trace = Vec::with_capacity(count);
    if count == 0 {
        let pending = *state.history.last().context("missing pending token")?;
        let logits = advance(stream, draft, state, pending)?;
        let p = Distribution::from_bf16(&logits, &parameters, &state.history)?;
        let bonus = distribution::full_accept_bonus(&p, state.rng.next_uniform());
        state.counts.target_draws += 1;
        emit(state, bonus);
        state
            .rounds
            .push(json!({"base":base,"proposals":0,"accepted":0,"bonus":bonus}));
        return Ok(());
    }
    let mut rebuilt = match state.retained_draft.take() {
        Some(retained) => {
            ensure!(
                retained.value.session.cursor.past() == base,
                "retained draft prefix mismatch"
            );
            state.counts.reused_draft_rounds += 1;
            retained
        }
        None => rebuild(stream, draft, request.config, state)?,
    };
    let mut accepted = 0;
    let mut replacement = None;
    for index in 0..count {
        let output = rebuilt
            .value
            .output
            .as_ref()
            .context("draft output missing")?;
        let q = mapped_distribution(
            &output.logits,
            ids,
            VOCABULARY,
            request.sampling,
            &state.history,
        )?;
        let proposed = q.sample_seeded(&mut state.rng);
        state.counts.proposal_draws += 1;
        let pending = *state.history.last().context("pending token missing")?;
        let logits = advance(stream, draft, state, pending)?;
        let p = Distribution::from_bf16(&logits, &parameters, &state.history)?;
        let acceptance = state.rng.next_uniform();
        let residual = state.rng.next_uniform();
        state.counts.verification_draws += 2;
        let decision = distribution::verify(&p, &q, proposed, acceptance, residual)?;
        trace.push(json!({"position":state.history.len(),"proposed":proposed,
            "p":p.probabilities()[proposed as usize],"q":q.probabilities()[proposed as usize],
            "accepted":matches!(decision, Verification::Accepted(_)),
            "q_support":q.probabilities().iter().filter(|&&mass| mass > 0.0).count()}));
        match decision {
            Verification::Replaced(token) => {
                emit(state, token);
                replacement = Some(token);
                break;
            }
            Verification::Accepted(token) => {
                emit(state, token);
                accepted += 1;
                if index + 1 < count {
                    recurse(stream, draft, &mut rebuilt.value, token, &mut state.counts)?;
                }
            }
        }
    }
    let draft_past = rebuilt.value.session.cursor.past();
    let bonus = if replacement.is_none() {
        let pending = *state.history.last().context("bonus pending missing")?;
        let logits = advance(stream, draft, state, pending)?;
        let p = Distribution::from_bf16(&logits, &parameters, &state.history)?;
        let token = distribution::full_accept_bonus(&p, state.rng.next_uniform());
        state.counts.target_draws += 1;
        emit(state, token);
        Some(token)
    } else {
        None
    };
    ensure!(
        state.target.cursor.past() == state.history.len() - 1,
        "round target alignment lost"
    );
    if state.reuse_draft && state.generated.len() < request.outputs {
        // Native draft owns only K/V. Rows below base have not changed; replay
        // every appended teacher row using true target hidden before reuse.
        drain_chain_context(stream.context)?;
        rebuilt.value.session.cursor.rewind(base)?;
        for row in base..state.hidden.len() {
            let output = draft.forward(
                stream.context,
                stream.module,
                &[state.history[row + 1]],
                &state.hidden[row],
                &mut rebuilt.value.session,
            )?;
            drain_chain_context(stream.context)?;
            ensure!(
                output.logits.len() == PROPOSAL_ROWS,
                "retained teacher host logits missing"
            );
            rebuilt.value.output = Some(output);
            state.counts.teacher_rows += 1;
            state.counts.draft_forwards += 1;
            state.counts.draft_rows += 1;
            state.counts.draft_head_forwards += 1;
            state.counts.draft_logit_downloads += 1;
            state.counts.logit_download_bytes += PROPOSAL_ROWS * 2;
        }
        ensure!(
            rebuilt.value.session.cursor.past() == state.target.cursor.past(),
            "teacher draft cursor mismatch"
        );
        state.retained_draft = Some(rebuilt);
    } else {
        drop(rebuilt);
    }
    state.rounds.push(
        json!({"base":base,"proposals":trace.len(),"accepted":accepted,
        "replacement":replacement,"bonus":bonus,"verification":trace,
        "draft_past_before_retirement":draft_past,"target_past":state.target.cursor.past()}),
    );
    Ok(())
}

fn recurse<'ctx>(
    stream: &StreamForward<'_, '_, 'ctx>,
    draft: &resident_native_mtp_forward::Model<'_, 'ctx>,
    state: &mut DraftState<'ctx>,
    token: u32,
    counts: &mut Counts,
) -> Result<()> {
    let previous = state
        .output
        .as_ref()
        .context("recursive draft hidden missing")?;
    let next = Retired::new(
        Some(draft.forward(
            stream.context,
            stream.module,
            &[token],
            &previous.hidden,
            &mut state.session,
        )?),
        stream.context,
    );
    // Complete before replacing/dropping previous hidden, including selector failures.
    drain_chain_context(stream.context)?;
    let mut next = next;
    let output = next
        .value
        .take()
        .context("recursive draft output missing")?;
    state.output = Some(output);
    counts.draft_forwards += 1;
    counts.draft_rows += 1;
    counts.draft_head_forwards += 1;
    let output = state
        .output
        .as_ref()
        .context("recursive draft output lost")?;
    ensure!(
        output.logits.len() == PROPOSAL_ROWS,
        "recursive host logits missing"
    );
    counts.draft_logit_downloads += 1;
    counts.logit_download_bytes += output.logits.len() * 2;
    Ok(())
}

fn validate_map(ids: &[u32], vocabulary: usize) -> Result<()> {
    ensure!(
        !ids.is_empty() && vocabulary > 0 && vocabulary <= 262_144,
        "invalid mapped vocabulary"
    );
    let mut seen = vec![false; vocabulary];
    for &id in ids {
        let slot = seen
            .get_mut(id as usize)
            .context("proposal target ID outside vocabulary")?;
        ensure!(!*slot, "proposal map is not injective");
        *slot = true;
    }
    Ok(())
}

/// Independently transform shortlist scores in TARGET ID space; never fabricate
/// BF16 infinities or round penalty-adjusted scores back into BF16.
fn mapped_distribution(
    logits: &[u16],
    ids: &[u32],
    vocabulary: usize,
    request: &sampling_request::Request,
    history: &[u32],
) -> Result<Distribution> {
    request.parameters()?;
    validate_map(ids, vocabulary)?;
    ensure!(
        logits.len() == ids.len(),
        "proposal logits/map extent mismatch"
    );
    let mut counts = vec![0_u32; vocabulary];
    for &id in history {
        let count = counts
            .get_mut(id as usize)
            .context("history ID outside target vocabulary")?;
        *count = count.checked_add(1).context("history count overflow")?;
    }
    let mut ranked = Vec::with_capacity(ids.len());
    for (&bits, &id) in logits.iter().zip(ids) {
        let logit = f64::from(f32::from_bits(u32::from(bits) << 16));
        ensure!(logit.is_finite(), "nonfinite proposal logit");
        let count = counts[id as usize];
        let presence = if count == 0 {
            0.0
        } else {
            request.presence_penalty
        };
        let score = logit - presence - request.frequency_penalty * f64::from(count);
        ranked.push((id, score + 0.0));
    }
    let compare = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    let keep = if request.temperature == 0.0 {
        1
    } else if request.top_k == 0 {
        20
    } else {
        request.top_k
    }
    .min(ranked.len());
    if ranked.len() > keep {
        ranked.select_nth_unstable_by(keep, compare);
        ranked.truncate(keep);
    }
    ranked.sort_by(compare);
    let mut weights = vec![0.0; vocabulary];
    if request.temperature == 0.0 {
        weights[ranked[0].0 as usize] = 1.0;
        return Distribution::from_weights(&weights);
    }
    ranked.truncate(if request.top_k == 0 {
        20
    } else {
        request.top_k
    });
    let maximum = ranked[0].1;
    for (_, score) in &mut ranked {
        *score = ((*score - maximum) / request.temperature).exp();
    }
    let total: f64 = ranked.iter().map(|(_, weight)| weight).sum();
    let minimum = request.min_p * ranked[0].1;
    let mut cumulative = 0.0;
    for &(id, weight) in &ranked {
        if weight >= minimum {
            weights[id as usize] = weight;
        }
        cumulative += weight;
        if request.top_p < 1.0 && cumulative >= request.top_p * total {
            break;
        }
    }
    Distribution::from_weights(&weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> sampling_request::Request {
        sampling_request::Request {
            temperature: 1.0,
            top_k: 20,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 42,
        }
    }

    fn close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (&a, &b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 1e-14, "{a} != {b}");
        }
    }

    #[test]
    fn nonidentity_map_preserves_analytic_mass_and_zero_support() {
        let q = mapped_distribution(&[0x3f80, 0], &[3, 1], 5, &request(), &[]).unwrap();
        let high = 1.0 / (1.0 + (-1.0_f64).exp());
        close(q.probabilities(), &[0.0, 1.0 - high, 0.0, high, 0.0]);
    }

    #[test]
    fn penalties_count_target_ids_and_allow_unmapped_history() {
        let mut r = request();
        r.presence_penalty = 0.5;
        r.frequency_penalty = 0.25;
        // Target 3: 1 - .5 - 2*.25 = 0. Target 1: zero, unseen.
        let q = mapped_distribution(&[0x3f80, 0], &[3, 1], 5, &r, &[3, 4, 3, 4]).unwrap();
        close(q.probabilities(), &[0.0, 0.5, 0.0, 0.5, 0.0]);
        r.temperature = 0.0;
        close(
            mapped_distribution(&[0x3f80, 0], &[3, 1], 5, &r, &[3, 3])
                .unwrap()
                .probabilities(),
            &[0.0, 1.0, 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn signed_zero_ties_use_target_id_not_shortlist_order() {
        let mut r = request();
        r.top_k = 1;
        close(
            mapped_distribution(&[0, 0x8000], &[3, 1], 5, &r, &[])
                .unwrap()
                .probabilities(),
            &[0.0, 1.0, 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn nucleus_crossing_and_minimum_are_inclusive() {
        let mut r = request();
        r.top_k = 2;
        r.top_p = 0.5;
        r.min_p = 1.0;
        // Top-k has two equal masses; exact crossing keeps lowest target ID.
        close(
            mapped_distribution(&[0, 0, 0], &[4, 2, 0], 5, &r, &[])
                .unwrap()
                .probabilities(),
            &[1.0, 0.0, 0.0, 0.0, 0.0],
        );
        r.top_p = 0.6;
        close(
            mapped_distribution(&[0, 0, 0], &[4, 2, 0], 5, &r, &[])
                .unwrap()
                .probabilities(),
            &[0.5, 0.0, 0.5, 0.0, 0.0],
        );
        r.top_p = 0.0;
        close(
            mapped_distribution(&[0, 0], &[4, 2], 5, &r, &[])
                .unwrap()
                .probabilities(),
            &[0.0, 0.0, 1.0, 0.0, 0.0],
        );
    }

    #[test]
    fn invalid_maps_logits_history_and_parameters_fail() {
        let r = request();
        for ids in [&[1, 1][..], &[1, 5], &[]] {
            assert!(mapped_distribution(&[0, 0], ids, 5, &r, &[]).is_err());
        }
        for bits in [0x7f80, 0xff80, 0x7fc0] {
            assert!(mapped_distribution(&[0, bits], &[3, 1], 5, &r, &[]).is_err());
        }
        assert!(mapped_distribution(&[0], &[1], 5, &r, &[5]).is_err());
        assert!(mapped_distribution(&[0], &[1], 0, &r, &[]).is_err());
        let mut invalid = r;
        invalid.top_k = 21;
        assert!(mapped_distribution(&[0], &[1], 5, &invalid, &[]).is_err());
    }

    #[test]
    fn finite_extremes_and_tiny_temperature_retain_real_support() {
        let mut r = request();
        r.temperature = f64::from_bits(1);
        r.top_k = 0;
        close(
            mapped_distribution(&[0xff7f, 0x7f7f], &[3, 1], 5, &r, &[])
                .unwrap()
                .probabilities(),
            &[0.0, 1.0, 0.0, 0.0, 0.0],
        );
        close(
            mapped_distribution(&[1, 1], &[3, 1], 5, &r, &[])
                .unwrap()
                .probabilities(),
            &[0.0, 0.5, 0.0, 0.5, 0.0],
        );
    }

    #[test]
    fn seeded_mapped_sampling_replays_despite_another_sequence() {
        let q = mapped_distribution(&[0, 0], &[3, 1], 5, &request(), &[]).unwrap();
        let mut a = SequenceRng::new(42);
        let mut replay = SequenceRng::new(42);
        let mut other = SequenceRng::new(99);
        for _ in 0..32 {
            q.sample_seeded(&mut other);
            assert_eq!(q.sample_seeded(&mut a), q.sample_seeded(&mut replay));
        }
    }

    #[test]
    fn top_k_zero_resolves_to_twenty_in_target_tie_order() {
        let mut r = request();
        r.top_k = 0;
        let ids: Vec<_> = (0..21).rev().collect();
        let q = mapped_distribution(&[0; 21], &ids, 22, &r, &[]).unwrap();
        close(&q.probabilities()[..20], &[0.05; 20]);
        assert_eq!(&q.probabilities()[20..], &[0.0, 0.0]);
    }

    #[test]
    fn mapped_q_drives_acceptance_and_target_only_residual() {
        let q = mapped_distribution(&[0, 0], &[3, 1], 5, &request(), &[]).unwrap();
        // q[1]=q[3]=1/2, p[1]=1/4, p[4]=3/4. Acceptance of 1 is 1/2;
        // the positive residual lies wholly at unmapped target ID 4.
        let p = Distribution::from_weights(&[0.0, 1.0, 0.0, 0.0, 3.0]).unwrap();
        let uniform = |value| distribution::Uniform::new(value).unwrap();
        assert_eq!(
            distribution::verify(&p, &q, 1, uniform(0.25), uniform(0.9)).unwrap(),
            Verification::Accepted(1)
        );
        for replacement in [0.0, 0.5, 0.999] {
            assert_eq!(
                distribution::verify(&p, &q, 1, uniform(0.5), uniform(replacement)).unwrap(),
                Verification::Replaced(4)
            );
        }
        assert_eq!(distribution::full_accept_bonus(&p, uniform(0.5)), 4);
    }
}
