//! The audit of one turn the VRF drew: open the claimed model, challenge
//! the peer within the window, check its opening, and say what that came
//! to ([`Verdict`]).
//!
//! By the time a turn is here, its receipt is the peer's own, bound to
//! this request's key and id, and names the file the request asked for
//! (`intake`). What can still go wrong is told apart by whose doing it is:
//! this node's (the claimed model does not open, the window passed while it
//! opened) is no audit; the peer's is a strike or a failure.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;
use skippy_receipt_audit::chat_reply::ChatReply;
use skippy_receipt_audit::claimed_file::{HfFile, NoSuchFile, NotOnBranch};
use skippy_receipt_audit::claimed_model::ClaimedModel;
use skippy_receipt_audit::turn_audit::{self, AuditOptions, ClaimedSetup, ReceivedTurn};
use skippy_receipts::coverage;
use skippy_receipts::wire::Receipt;

use super::answer_limits::AnswerLimits;
use super::claimed_models::{self, ClaimedModels, MODEL_IDLE};
use super::collector::{MAX_TEXT, Reply};
use super::enforcement::Subject;
use super::opener::{
    BUSY_WINDOW, CHALLENGE_WINDOW, Late, ROWS_ASKED, ROWS_WAIT, Transport, TunnelTransport,
    WindowedOpener,
};
use super::outcome_detail::NoAuditReason;
use super::peer_text::shown_error;
use super::verdict::Verdict;
use super::worker::Runner;
use super::{Asked, QueuedPeerGuard, WatchedTurn};
use crate::network::peer_blocks::now_ms;

/// The longest the peer can make one audit hold a worker: it is busy for
/// as long as it is asked again and opens the challenge sent then, is
/// busy again for as long as the rows are asked for, and answers the
/// rows request sent then at the end of its wait. Time past it is
/// this node's own: opening the claimed model, which reads it from
/// Hugging Face the first time, and checking the turn. Neither has a
/// bound here, so an audit that takes longer says so ([`held_too_long`]).
pub(super) const PEER_HOLD: Duration = BUSY_WINDOW
    .saturating_add(ROWS_ASKED)
    .saturating_add(ROWS_WAIT);

/// What the log says of an audit that held its worker for `held`, when
/// that is past what the peer can make it take ([`PEER_HOLD`]); turns
/// drawn meanwhile waited behind it.
fn held_too_long(held: Duration) -> Option<String> {
    (held > PEER_HOLD).then(|| {
        format!(
            "receipt audit: one audit held an audit worker for {} s, past the {} s a peer can make it take; turns drawn meanwhile waited behind it (opening a claimed model the first time reads it from Hugging Face)",
            held.as_secs(),
            PEER_HOLD.as_secs()
        )
    })
}

/// A drawn turn, as the audit needs it.
pub(super) struct DrawnTurn<'a> {
    pub(super) asked: &'a Asked,
    pub(super) reply: &'a Reply,
    pub(super) receipt: &'a Receipt,
    /// The claimed file: the one the request's model name stands for, at
    /// the commit the receipt names.
    pub(super) file: &'a HfFile,
    /// When the request named no commit, the branch the commit must be on.
    pub(super) branch: Option<&'a str>,
    /// When the response, and the receipt with it, arrived.
    pub(super) received: Instant,
}

/// The text of the tokens the receipt says were sampled, without the
/// tokens that end generation, as the text check reads it.
fn sampled_text(receipt: &Receipt, model: &dyn ClaimedModel) -> Result<String> {
    let mut sampled = receipt.sampled_tokens();
    while let Some(&last) = sampled.last() {
        if !model.is_end_of_generation(last)? {
            break;
        }
        sampled.pop();
    }
    model.detokenize(&sampled)
}

/// Markers a model's output parser removes that the plain `<think>` text
/// check does not know. Derived solely from the claimed model's own sampled
/// tokens, never from peer-supplied JSON fields like `reasoning_content`.
fn has_unknown_control_markers(sampled: &str) -> bool {
    sampled.contains("<|")
        || sampled.contains("[THINK]")
        || sampled.contains("[/THINK]")
        || sampled.contains("<thought>")
        || sampled.contains("</thought>")
}

/// Normalizes text for prompt comparison, matching `skippy-receipt-audit`'s
/// `token_check::comparable`.
fn comparable_prompt(text: &str) -> String {
    text.replace("<think>", "")
        .replace("</think>", "")
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect()
}

/// Verifies that `prompt` appears at the end of the turn's prompt tokens
/// (plus opened prefix tokens for cached-prefix turns), independently of
/// whether output-text checking ran.
fn check_prompt_present(
    model: &dyn ClaimedModel,
    receipt: &Receipt,
    evidence: Option<&skippy_receipts::evidence::Evidence>,
    prompt: &str,
) -> Result<bool> {
    if prompt.is_empty() {
        return Ok(true);
    }
    let split = receipt
        .generation_start
        .saturating_sub(receipt.position_start) as usize;
    let turn_tokens = receipt.tokens.get(..split).unwrap_or(&receipt.tokens);
    let turn_text = model.detokenize(turn_tokens)?;
    let prefix_text = if receipt.position_start > 0 {
        let prefix_tokens: Vec<i32> = evidence
            .and_then(|e| e.opening_bytes().ok())
            .and_then(|bytes| serde_json::from_slice::<skippy_receipts::wire::Opening>(&bytes).ok())
            .and_then(|opening| {
                opening
                    .stages
                    .into_iter()
                    .find_map(|s| (!s.prefix_tokens.is_empty()).then_some(s.prefix_tokens))
            })
            .unwrap_or_default();
        model.detokenize(&prefix_tokens)?
    } else {
        String::new()
    };
    let all = format!(
        "{}{}",
        comparable_prompt(&prefix_text),
        comparable_prompt(&turn_text)
    );
    let target = comparable_prompt(prompt);
    if target.is_empty() {
        return Ok(true);
    }
    let Some(start) = all.rfind(&target) else {
        return Ok(false);
    };
    let end = start + target.len();
    Ok(all[end..].chars().count() <= 128)
}

/// Why the answered text need not be the sampled tokens' text although the
/// node is honest, when it need not: the request says so, or the claimed
/// model's own sampled text holds markers a node's output parser removes
/// that the text check does not know.
fn text_unavailable(turn: &DrawnTurn<'_>, setup: &ClaimedSetup) -> Option<&'static str> {
    // an answer of another shape reaches an audit only when its request
    // allowed it (`intake::contradiction`)
    let known = turn
        .asked
        .text_unavailable
        .or(turn.reply.shape.and(turn.asked.shaped_answer));
    if known.is_some() {
        return known;
    }
    let Ok(sampled) = sampled_text(turn.receipt, setup.model.as_ref()) else {
        return Some("the sampled tokens' text could not be read here");
    };
    if has_unknown_control_markers(&sampled) {
        Some("the sampled tokens hold control markers")
    } else {
        None
    }
}

/// Checks whether a peer-side text overflow or unread frame prevented text
/// verification on a turn whose output text was otherwise checkable.
fn peer_overflow_verdict(turn: &DrawnTurn<'_>, setup: &ClaimedSetup) -> Option<Verdict> {
    if !turn.reply.unread && turn.reply.text_unavailable.is_none() {
        return None;
    }
    let sampled_len = sampled_text(turn.receipt, setup.model.as_ref())
        .map(|text| text.len())
        .unwrap_or(usize::MAX);
    if sampled_len < MAX_TEXT {
        Some(Verdict::strike(
            "the response held unreadable or oversized text compared with its sampled tokens",
        ))
    } else {
        Some(Verdict::no_audit(
            NoAuditReason::ChecksCouldNotRun,
            turn.reply
                .text_unavailable
                .unwrap_or("part of the response was too large to read"),
        ))
    }
}

/// Audits `turn` against `setup`, the claimed model, already open.
fn audit_against(
    turn: &DrawnTurn<'_>,
    setup: &ClaimedSetup,
    transport: &dyn Transport,
    clock: &dyn Fn() -> Instant,
) -> (Verdict, bool) {
    // what the receipt says this node cannot audit, before anything is
    // asked: told apart from a plain no audit (`auditability`)
    let runtime = setup.model.runtime();
    if let Some(why) = coverage::unauditable(turn.receipt, &setup.weights, &runtime) {
        return (
            Verdict::unauditable(
                NoAuditReason::BackendOrWeightsUnsupported,
                why,
                &turn.asked.model,
            ),
            false,
        );
    }
    let limits = match AnswerLimits::of(&setup.weights, turn.receipt) {
        Ok(limits) => limits,
        Err(error) => {
            let why = shown_error(&error);
            return (
                Verdict::no_audit(NoAuditReason::ChecksCouldNotRun, why),
                false,
            );
        }
    };
    let asked = turn.asked;
    let opener = WindowedOpener::new(transport, &asked.model, &limits, turn.received, clock);
    let reply = ChatReply {
        model: asked.model.clone(),
        content: turn.reply.content.clone(),
        reasoning: turn.reply.reasoning.clone(),
        cut_short: turn.reply.cut_short,
    };
    let unavailable = text_unavailable(turn, setup);
    if let Some(why) = unavailable {
        tracing::debug!("receipt audit: the text is not checked: {why}");
    } else if let Some(overflow_verdict) = peer_overflow_verdict(turn, setup) {
        return (overflow_verdict, true);
    }
    // a prompt this node does not check is found in any text
    let prompt = asked.prompt.as_deref().unwrap_or_default();
    let received = ReceivedTurn {
        receipt: turn.receipt.clone(),
        key: &asked.key,
        response: unavailable.is_none().then_some((prompt, &reply)),
        sampling: asked.sampling.clone(),
        // the intake held the receipt to an id this node asked under
        asked_id: Some(turn.receipt.receipt_id.as_str()),
    };
    let audit = turn_audit::audit_turn(setup, received, &opener, &AuditOptions::default());
    let prompt_ok = if unavailable.is_some() && !prompt.is_empty() {
        let evidence = match &audit {
            turn_audit::TurnAudit::Audited { evidence, .. } => evidence.as_deref(),
            _ => None,
        };
        check_prompt_present(setup.model.as_ref(), turn.receipt, evidence, prompt)
    } else {
        Ok(true)
    };
    let mut verdict = Verdict::of(audit, opener.late());
    if matches!(verdict, Verdict::Passed) {
        match prompt_ok {
            Ok(true) => {}
            Ok(false) => {
                verdict = Verdict::strike(
                    "failed checks only this node saw: prompt against the receipt's tokens",
                );
            }
            Err(error) => {
                verdict = Verdict::no_audit(
                    NoAuditReason::ChecksCouldNotRun,
                    format!(
                        "could not verify the prompt against the receipt's tokens: {}",
                        shown_error(&error)
                    ),
                );
            }
        }
    }
    (verdict, true)
}

/// Audits `turn`: opens its claimed model with `models`, then challenges
/// the peer over `transport`.
#[cfg(test)]
pub(super) fn audit<O: Fn(&HfFile) -> Result<ClaimedSetup>>(
    turn: &DrawnTurn<'_>,
    models: &mut ClaimedModels<O>,
    transport: &dyn Transport,
    clock: &dyn Fn() -> Instant,
) -> Verdict {
    audit_with_coverage(turn, models, transport, clock).0
}

fn audit_with_coverage<O: Fn(&HfFile) -> Result<ClaimedSetup>>(
    turn: &DrawnTurn<'_>,
    models: &mut ClaimedModels<O>,
    transport: &dyn Transport,
    clock: &dyn Fn() -> Instant,
) -> (Verdict, bool) {
    // a turn that waited in the queue past the window is not worth opening
    // a model for
    let waited = clock().saturating_duration_since(turn.received);
    if waited > CHALLENGE_WINDOW {
        return (
            Verdict::no_audit(
                NoAuditReason::ChallengeWindowPassed,
                Late::Challenge(waited).to_string(),
            ),
            false,
        );
    }
    // opening the model may take long the first time; the window is
    // checked again when the challenge is sent
    let setup = match models.get(turn.file, turn.branch, clock()) {
        Ok(setup) => setup,
        // the peer served a commit that is not of the model asked for
        Err(error) if NotOnBranch::caused(&error) => {
            return (Verdict::strike(shown_error(&error)), false);
        }
        // the peer chose the commit, of a repo this node just read the
        // history of, and the file it claims to serve is not in it
        Err(error) if turn.branch.is_some() && NoSuchFile::caused(&error) => {
            return (
                Verdict::strike(format!(
                    "the commit the peer named does not hold the file: {}",
                    shown_error(&error)
                )),
                false,
            );
        }
        Err(error) => {
            return (
                Verdict::no_audit(
                    NoAuditReason::ClaimedModelNotOpened,
                    format!(
                        "this node could not open the claimed model: {}",
                        shown_error(&error)
                    ),
                ),
                false,
            );
        }
    };
    audit_against(turn, setup, transport, clock)
}

/// A drawn turn waiting for the audit worker.
pub(super) struct Job {
    pub(super) turn: WatchedTurn,
    pub(super) reply: Reply,
    pub(super) receipt: Receipt,
    pub(super) file: HfFile,
    pub(super) branch: Option<String>,
    pub(super) received: Instant,
    pub(super) runtime: tokio::runtime::Handle,
    pub(super) _queued_guard: QueuedPeerGuard,
}

impl Job {
    pub(super) fn subject(&self) -> Subject {
        Subject::of(
            self.turn.asked.host,
            &self.receipt.receipt_id,
            &self.receipt.model,
        )
    }
}

/// Runs the audits of a node on its worker thread, against the claimed
/// models it keeps open there.
pub(super) struct AuditRunner {
    models: ClaimedModels<claimed_models::Opener>,
    /// The node is shutting down: turns still queued are not audited.
    stopping: Arc<AtomicBool>,
}

impl AuditRunner {
    /// A runner that opens claimed models with `open`.
    pub(super) fn new(stopping: Arc<AtomicBool>, open: claimed_models::Opener) -> Self {
        Self {
            models: ClaimedModels::opened_by(open),
            stopping,
        }
    }

    /// Audits `turn`; a panic in the audit is this node's fault, so its
    /// turn is no audit, and the models it may have left half-made are
    /// released.
    fn audit_contained(
        &mut self,
        turn: &DrawnTurn<'_>,
        transport: &dyn Transport,
    ) -> (Verdict, bool) {
        let audited = catch_unwind(AssertUnwindSafe(|| {
            audit_with_coverage(turn, &mut self.models, transport, &Instant::now)
        }));
        audited.unwrap_or_else(|_| {
            self.models.release_all();
            if !skippy_runtime::native_runtime_loaded() {
                // a `client` started without `[receipts] audit` or `require`
                tracing::error!(
                    "receipt audit: the turn is not audited: this node has no native runtime loaded, which an audit runs on; set [receipts] audit = true so it loads at startup"
                );
                return (
                    Verdict::no_audit(
                        NoAuditReason::ChecksCouldNotRun,
                        "this node has no native runtime loaded",
                    ),
                    false,
                );
            }
            tracing::error!("receipt audit: the audit of a turn panicked; the turn is not audited");
            let why = "the audit panicked on this node";
            (
                Verdict::no_audit(NoAuditReason::ChecksCouldNotRun, why),
                false,
            )
        })
    }
}

impl Runner for AuditRunner {
    type Job = Job;

    fn run(&mut self, job: Job) {
        let subject = job.subject();
        let (verdict, passed_coverage) = if self.stopping.load(Ordering::Acquire) {
            let why = "this node is shutting down";
            (Verdict::no_audit(NoAuditReason::ShuttingDown, why), false)
        } else {
            let transport = TunnelTransport {
                node: job.turn.node.clone(),
                host: job.turn.asked.host,
                runtime: job.runtime.clone(),
            };
            let turn = DrawnTurn {
                asked: &job.turn.asked,
                reply: &job.reply,
                receipt: &job.receipt,
                file: &job.file,
                branch: job.branch.as_deref(),
                received: job.received,
            };
            let started = Instant::now();
            let result = self.audit_contained(&turn, &transport);
            if let Some(warning) = held_too_long(started.elapsed()) {
                tracing::warn!("{warning}");
            }
            result
        };
        if passed_coverage
            && matches!(
                verdict,
                Verdict::Passed | Verdict::Failed { .. } | Verdict::Strike(_)
            )
        {
            // the audit ran past coverage: the peer is auditable
            job.turn
                .node
                .receipt_audits
                .auditability
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .audited(job.turn.asked.host, &job.turn.asked.model, now_ms());
        }
        drop(job._queued_guard);
        job.turn.conclude(&subject, verdict, Some(&job.runtime));
    }

    fn idle(&mut self) {
        self.models.release_idle(Instant::now(), MODEL_IDLE);
    }

    fn recover(&mut self) {
        // a model a panic interrupted may be half-loaded
        self.models.release_all();
    }
}

#[cfg(test)]
mod tests {
    use super::{Duration, PEER_HOLD, held_too_long};

    #[test]
    fn an_audit_that_holds_the_worker_past_what_a_peer_can_make_it_take_says_so() {
        assert_eq!(PEER_HOLD, Duration::from_secs(48));
        assert_eq!(held_too_long(PEER_HOLD), None);
        let warning = held_too_long(Duration::from_secs(90)).expect("said");
        assert!(warning.contains("90 s, past the 48 s"), "{warning}");
    }
}
