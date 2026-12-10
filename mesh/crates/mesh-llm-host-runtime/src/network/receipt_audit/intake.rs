//! What a watched turn's response says before anything is asked of the
//! peer: whether it carried a receipt this node can hold the peer to, and
//! whether the VRF drew the turn for an audit.
//!
//! A peer that advertises receipts owes one for every turn it serves, so a
//! turn without a usable one is a strike, drawn or not: were it no audit, a
//! peer would leave out the receipt of every turn it cheated on. An answer
//! with status 200 that reports an error owes one too. Usable means, in
//! the order checked ([`sort`]):
//!
//! 1. the response carries a receipt;
//! 2. the receipt is signed by the identity key of the peer the request
//!    was sent to, which is the key a serving node signs with, and not by a
//!    key the receipt itself chooses;
//! 3. it decodes, is bound to the VRF key this request named, and its
//!    signature of the turn root verifies;
//! 4. it is for the receipt id this node sent (`x-receipt-id`), or, from a
//!    peer that does not know that header, for the request's own id.
//!
//! A receipt this node cannot audit for a reason in the receipt itself
//! (another version, a cache type or backend no audit covers, a model
//! named at a branch or not on Hugging Face) is no audit, and the peer
//! stops satisfying the `receipts` tier here for a day (`auditability`).
//!
//! A receipt that names another model than the request asked for is a
//! strike when the request named the repo and a commit itself: the peer
//! signed that it ran something else. A name that pins no bytes, a stem or
//! a branch, may stand for another file on the peer, so such a receipt is
//! no audit; under a policy that requires receipts, one of another repo
//! demotes the peer from the tier too.
//!
//! Then the VRF decides. A turn it does not draw is not audited, and says
//! so to a plugin that waits for its verdict ([`Verdict::NotDrawn`]). A
//! drawn turn whose model this node cannot tie to a Hugging Face file is no
//! audit. A
//! drawn turn whose answer has a shape its request did not allow (tool
//! calls, several choices, another end) contradicts the request, which is a
//! strike. Everything here runs on the request path, so it reads no file
//! and waits for nothing; the audit of a drawn turn goes to the worker.

use std::time::Instant;

use sha2::Digest;
use skippy_receipt_audit::claimed_file::HfFile;
use skippy_receipt_audit::turn_audit;
use skippy_receipts::cache_types;
use skippy_receipts::rounding_profiles::BackendFamily;
use skippy_receipts::turn;
use skippy_receipts::wire::{RECEIPT_VERSION, Receipt};

use super::collector::{Collected, Reply};
use super::commit_budget::COMMITS_PER_DAY;
use super::drawn_turn::{AuditRunner, Job};
use super::enforcement::Subject;
use super::outcome_detail::NoAuditReason;
use super::peer_text::shown;
use super::requested_model::{self, Catalog, Claim, RequestedModel};
use super::verdict::Verdict;
use super::worker::Refused;
use super::{Asked, QueuedPeerGuard, WatchedTurn};
use crate::network::peer_blocks::{now_ms, peer_key};

/// What the response of a watched turn came to.
pub(super) enum Sorted {
    /// Nothing more is asked of the peer: the verdict stands.
    Settled(Verdict),
    /// The VRF drew the turn: audit it against `file`, whose commit must
    /// be on `branch` when the request named no commit.
    Drawn {
        receipt: Box<Receipt>,
        file: HfFile,
        branch: Option<String>,
    },
}

/// The id a receipt as it arrived says it has, for a log line.
fn stated_id(receipt: Option<&serde_json::Value>) -> &str {
    receipt
        .and_then(|receipt| receipt["receipt_id"].as_str())
        .unwrap_or("(none)")
}

/// A receipt the peer owes and did not give: a strike against a peer that
/// advertises receipts, and nothing about one that does not.
fn owed(asked: &Asked, defect: String) -> Sorted {
    Sorted::Settled(match asked.advertised {
        true => Verdict::strike(defect),
        false => Verdict::no_audit(
            NoAuditReason::PeerAdvertisesNoReceipts,
            format!("the peer advertises no receipts for this model, and {defect}"),
        ),
    })
}

/// The receipt as it arrived, decoded, when it is the peer's own and of
/// the version this node audits; else what it came to.
fn own_receipt(asked: &Asked, value: serde_json::Value) -> Result<Receipt, Sorted> {
    // the signer first: nothing else of a receipt is read before it is the
    // peer's
    let signer = value["binding"]["node_key"].as_str();
    let peer = peer_key(&asked.host);
    if let Some(signer) = signer.filter(|key| !key.eq_ignore_ascii_case(&peer)) {
        return Err(owed(
            asked,
            format!(
                "its receipt is signed by the key {}, which is not the peer's identity key",
                shown(signer)
            ),
        ));
    }
    if let Some(version) = value["version"]
        .as_u64()
        .filter(|v| *v != u64::from(RECEIPT_VERSION))
    {
        if signer.is_none() {
            return Err(owed(
                asked,
                "its receipt is not bound to this request's key and signed".into(),
            ));
        }
        return Err(Sorted::Settled(Verdict::unauditable(
            NoAuditReason::ReceiptVersion,
            format!(
                "the receipt is version {version}, and this node audits version {RECEIPT_VERSION}"
            ),
            &asked.model,
        )));
    }
    let receipt: Receipt = serde_json::from_value(value).map_err(|error| {
        owed(
            asked,
            format!("its receipt does not decode: {}", shown(&error.to_string())),
        )
    })?;
    if receipt.binding.is_none() {
        return Err(owed(
            asked,
            "its receipt is not bound to this request's key and signed".into(),
        ));
    }
    Ok(receipt)
}

/// Whether `id`, the id a receipt is for, is one this node asked under:
/// the receipt id it chose, or the request's own id, which a peer that
/// does not know `x-receipt-id` uses. A request without one id of its own
/// lets such a peer name its own.
fn asked_under(asked: &Asked, id: &str) -> bool {
    id == asked.id || asked.request_id.as_deref().is_none_or(|own| own == id)
}

/// Why no audit covers `receipt`, for a reason the receipt itself states
/// and this node can tell without the claimed model: a cache type no audit
/// covers, or a backend whose rounding no profile models. The runtime and
/// the weight types are checked when the turn is drawn.
fn stated_unauditable(receipt: &Receipt) -> Option<String> {
    let audited = |name: &str| {
        (0..64).any(|id| cache_types::audited(id).is_some() && cache_types::name(id) == name)
    };
    receipt.stages.iter().find_map(|stage| {
        if let Some(cache) = stage.cache_types.iter().find(|name| !audited(name)) {
            return Some(format!(
                "stage {} stored KV rows of type {}, which no audit covers",
                stage.stage_index,
                shown(cache)
            ));
        }
        BackendFamily::of(&stage.backend).is_none().then(|| {
            format!(
                "stage {} ran on backend {}, whose rounding no audit models",
                stage.stage_index,
                shown(&stage.backend)
            )
        })
    })
}

/// A receipt of another model than `requested` stands for: a strike when
/// the request pinned the bytes, else no audit; under a policy that
/// requires receipts, one of another repo demotes the peer from the tier.
fn another_model(
    asked: &Asked,
    requested: &RequestedModel,
    receipt_model: &str,
    why: String,
) -> Verdict {
    if requested.pinned() {
        return Verdict::strike(why);
    }
    let why = format!("{why}; the request's name does not pin a repo and commit");
    match asked.tier && requested.names_another_repo(receipt_model) {
        true => Verdict::AnotherModel(
            NoAuditReason::ReceiptNamesAnotherModel,
            super::peer_text::Shown::of(&why),
        ),
        false => Verdict::no_audit(NoAuditReason::ReceiptNamesAnotherModel, why),
    }
}

/// Sorts the response of a watched turn: `receipt` is what it carried,
/// `unread` whether part of it was too large to read. `rate` is the share
/// of turns the VRF draws.
pub(super) fn sort(
    asked: &Asked,
    catalog: Catalog<'_>,
    receipt: Option<serde_json::Value>,
    unread: bool,
    rate: f64,
) -> Sorted {
    let Some(value) = receipt else {
        let defect = match unread {
            true => "its response held no receipt this node could read: a part of it was too large",
            false => "its response carried no receipt",
        };
        return owed(asked, defect.into());
    };
    let receipt = match own_receipt(asked, value) {
        Ok(receipt) => receipt,
        Err(sorted) => return sorted,
    };
    if let Err(error) = turn::verify(&receipt, Some(&asked.key.public())) {
        let defect = format!(
            "its receipt does not verify: {}",
            shown(&format!("{error:#}"))
        );
        return owed(asked, defect);
    }
    if !asked_under(asked, &receipt.receipt_id) {
        let defect = format!(
            "its receipt is for the request {}, and this node asked under {}",
            shown(&receipt.receipt_id),
            asked.id
        );
        return owed(asked, defect);
    }
    // Check model identity before `stated_unauditable`: a seller serving a
    // different model must not dodge a pinned-model strike by also reporting
    // an unsupported backend or KV cache type.
    let requested = RequestedModel::of(&asked.model, catalog);
    if let Ok(requested) = &requested
        && let Claim::Another(why) = requested.claimed(&receipt.model)
    {
        return Sorted::Settled(another_model(asked, requested, &receipt.model, why));
    }
    if let Some(why) = stated_unauditable(&receipt) {
        return Sorted::Settled(Verdict::unauditable(
            NoAuditReason::BackendOrWeightsUnsupported,
            why,
            &asked.model,
        ));
    }
    // what the request's model name stands for, by this node's own word
    let requested = match requested {
        Ok(requested) => requested,
        Err(why) => {
            return Sorted::Settled(Verdict::no_audit(NoAuditReason::ModelNameNotAuditable, why));
        }
    };
    let (file, branch) = match requested.claimed(&receipt.model) {
        Claim::Same(file, branch) => (file, branch),
        Claim::Another(why) => {
            return Sorted::Settled(another_model(asked, &requested, &receipt.model, why));
        }
        Claim::Unnamed(code, why) => {
            return Sorted::Settled(Verdict::unauditable(code, why, &asked.model));
        }
    };
    if !turn_audit::audit_drawn(&receipt, &asked.key, rate) {
        return Sorted::Settled(Verdict::NotDrawn);
    }
    Sorted::Drawn {
        receipt: Box::new(receipt),
        file,
        branch,
    }
}

/// How the answer of a drawn turn contradicts its request, when it does:
/// tool calls, several choices or another end, to a request that offered
/// no tools and asked for one choice. An honest node answers such a
/// request with one choice of plain text, so this is a strike; the text
/// check would otherwise not run, and the peer could answer anything.
pub(super) fn contradiction(asked: &Asked, reply: &Reply) -> Option<String> {
    let shape = reply.shape?;
    match asked.shaped_answer {
        Some(allowed) => {
            tracing::debug!("receipt audit: the text is not checked: {shape}, and {allowed}");
            None
        }
        None => Some(format!(
            "{shape}, though the request offered no tools and asked for one choice"
        )),
    }
}

/// A verdict being acted on off the request path, for whoever waits for it.
pub(super) type Settling = Option<tokio::task::JoinHandle<()>>;

/// Takes the response of a watched turn from the collector: settles it, or
/// queues its audit. Called on the request path.
pub(super) fn receive(mut turn: WatchedTurn, collected: Collected) -> Settling {
    let received = Instant::now();
    let host = turn.asked.host;
    let mut reply = match collected {
        Collected::Reply(reply) => reply,
        Collected::InvalidFraming(why) => {
            let subject = Subject::of(host, "(none)", &turn.asked.model);
            let Sorted::Settled(verdict) = owed(&turn.asked, why) else {
                unreachable!("invalid framing is settled");
            };
            return settle(turn, subject, verdict);
        }
        Collected::NotATurn(why) => {
            let subject = Subject::of(host, "(none)", &turn.asked.model);
            let verdict = Verdict::no_audit(NoAuditReason::ResponseNotWhole, why);
            return settle(turn, subject, verdict);
        }
    };
    let carried = reply.receipt.take();
    if let Some(value) = carried.as_ref() {
        turn.receipt_digest = reply.receipt_digest.take().or_else(|| {
            serde_json::to_vec(value)
                .ok()
                .map(|bytes| hex::encode(sha2::Sha256::digest(&bytes)))
        });
        turn.receipt_version = value["version"]
            .as_u64()
            .and_then(|v| u32::try_from(v).ok());
    }
    let id = stated_id(carried.as_ref()).to_owned();
    let subject = Subject::of(host, &id, &turn.asked.model);
    if reply.errored && carried.is_none() {
        let defect = "its answer reported an error with status 200, and carried no receipt";
        let Sorted::Settled(verdict) = owed(&turn.asked, defect.into()) else {
            unreachable!("a missing receipt is settled");
        };
        return settle(turn, subject, verdict);
    }
    let sorted = sort(
        &turn.asked,
        &requested_model::node_catalog,
        carried,
        reply.unread,
        turn.asked.rate,
    );
    match sorted {
        Sorted::Settled(verdict) => settle(turn, subject, verdict),
        Sorted::Drawn {
            receipt,
            file,
            branch,
        } => {
            turn.drawn = true;
            if let Some(why) = contradiction(&turn.asked, &reply) {
                return settle(turn, subject, Verdict::strike(why));
            }
            // Only unpinned requests (where the peer chose the commit on a
            // branch) consume commit budget; pinned commits were requested by
            // this node.
            let newly_charged = if branch.is_some() {
                match admit_commit(&turn, &file) {
                    Some(newly) => newly,
                    None => {
                        let why = format!(
                            "the peer named a commit of this model this node has not fetched, and this node fetches at most {COMMITS_PER_DAY} commits per peer and model a day"
                        );
                        let verdict = Verdict::unsettled(NoAuditReason::CommitBudgetSpent, why);
                        return settle(turn, subject, verdict);
                    }
                }
            } else {
                false
            };
            queue(turn, reply, *receipt, file, branch, received, newly_charged)
        }
    }
}

/// Whether this node may open the commit `file` names for `turn`'s audit
/// (`commit_budget`).
fn admit_commit(turn: &WatchedTurn, file: &HfFile) -> Option<bool> {
    turn.node
        .receipt_audits
        .commits
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .admit_tracking(turn.asked.host, &turn.asked.model, &file.revision, now_ms())
}

fn refund_commit(turn: &WatchedTurn, file: &HfFile) {
    turn.node
        .receipt_audits
        .commits
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .refund(turn.asked.host, &turn.asked.model, &file.revision);
}

fn queue(
    turn: WatchedTurn,
    reply: Reply,
    receipt: Receipt,
    file: HfFile,
    branch: Option<String>,
    received: Instant,
    newly_charged_commit: bool,
) -> Settling {
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        if newly_charged_commit {
            refund_commit(&turn, &file);
        }
        let subject = Subject::of(turn.asked.host, &receipt.receipt_id, &receipt.model);
        let why = "the response ended outside the node's runtime";
        let verdict = Verdict::no_audit(NoAuditReason::ChecksCouldNotRun, why);
        return settle(turn, subject, verdict);
    };
    let audits = turn.node.receipt_audits.clone();
    let host = turn.asked.host;
    let opener = audits.claimed_opener();
    // Snapshot peer network wait before acquiring the guard and submitting.
    let peer_waiting = audits.waiting_on_peer(&host);
    let queued_guard = QueuedPeerGuard::acquire(audits.clone(), host);
    let job = Job {
        turn,
        reply,
        receipt,
        file,
        branch,
        received,
        runtime,
        _queued_guard: queued_guard,
    };
    let (job, verdict) = match audits
        .workers
        .submit(job, audits.threads(), move |stopping| {
            AuditRunner::new(stopping, opener)
        }) {
        Ok(()) => return None,
        Err(Refused::Busy(job)) => {
            let skipped = audits
                .busy
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                + 1;
            tracing::warn!(
                "receipt audit: a drawn turn of {} is not audited: every audit worker is busy ({skipped} drawn turns not audited for that since this node started; [receipts] audit_threads sets how many workers run)",
                job.turn.asked.host.fmt_short()
            );
            // Only blame the peer when an audit worker is actively blocked
            // waiting on that peer's network response, not during local HF
            // model opens or CPU checks.
            let verdict = match peer_waiting {
                true => Verdict::unsettled(
                    NoAuditReason::WorkersBusy,
                    "every audit worker is busy while waiting on this peer's audit responses",
                ),
                false => {
                    Verdict::no_audit(NoAuditReason::WorkersBusy, "every audit worker is busy")
                }
            };
            (job, verdict)
        }
        Err(Refused::ShutDown(job)) => {
            let why = "this node is shutting down";
            (job, Verdict::no_audit(NoAuditReason::ShuttingDown, why))
        }
        Err(Refused::Disabled(job)) => {
            let why = "this node's audit workers are off";
            (job, Verdict::no_audit(NoAuditReason::WorkersOff, why))
        }
    };
    if newly_charged_commit {
        refund_commit(&job.turn, &job.file);
    }
    let subject = job.subject();
    drop(job._queued_guard);
    settle(job.turn, subject, verdict)
}

/// Acts on a verdict reached on the request path. A strike may block the
/// peer, which writes the block store, so it runs on a blocking thread;
/// the other verdicts only log.
fn settle(turn: WatchedTurn, subject: Subject, verdict: Verdict) -> Settling {
    let runtime = tokio::runtime::Handle::try_current().ok();
    match (&verdict, runtime) {
        (
            Verdict::Strike(_) | Verdict::Failed { .. } | Verdict::Unauditable { .. },
            Some(runtime),
        ) => {
            let handle = runtime.clone();
            Some(runtime.spawn_blocking(move || {
                turn.conclude(&subject, verdict, Some(&handle));
            }))
        }
        (_, runtime) => {
            turn.conclude(&subject, verdict, runtime.as_ref());
            None
        }
    }
}

#[cfg(test)]
#[path = "intake_tests.rs"]
mod tests;
