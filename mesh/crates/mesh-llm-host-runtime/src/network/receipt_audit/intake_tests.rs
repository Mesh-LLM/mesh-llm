use ed25519_dalek::SigningKey;
use mesh_llm_plugin::openai_exchange::ReceiptAuditStatus;
use skippy_receipts::toy_turn::{RUNTIME, Turn};
use skippy_receipts::turn::BindingRequest;
use skippy_receipts::vrf;

use super::*;
use crate::network::receipt_audit::outcome_detail::{NoAuditReason, PeerAction};
use crate::network::receipt_audit::test_support::{
    ASKED_ID, COMMIT, REQUEST_ID, TOY_MODEL, asked, client_key, no_catalog, peer, toy_turn,
    toy_turn_with,
};

/// Every turn is drawn, or none is.
const ALWAYS: f64 = 1.0;
const NEVER: f64 = 0.0;

fn carried(turn: &Turn) -> Option<serde_json::Value> {
    Some(serde_json::to_value(&turn.receipt).unwrap())
}

fn strike(sorted: Sorted) -> String {
    match sorted {
        Sorted::Settled(Verdict::Strike(why)) => why.to_string(),
        Sorted::Settled(other) => panic!("not a strike: {other:?}"),
        Sorted::Drawn { .. } => panic!("not a strike: the turn goes to an audit"),
    }
}

fn no_audit(sorted: Sorted) -> String {
    match sorted {
        Sorted::Settled(Verdict::NoAudit(_, why)) => why.to_string(),
        Sorted::Settled(other) => panic!("not no audit: {other:?}"),
        Sorted::Drawn { .. } => panic!("not no audit: the turn goes to an audit"),
    }
}

/// No audit for a reason in the receipt itself, of the requested model.
fn unauditable(sorted: Sorted) -> String {
    match sorted {
        Sorted::Settled(Verdict::Unauditable { reason, model, .. }) => {
            assert_eq!(model, asked().model);
            reason.to_string()
        }
        Sorted::Settled(other) => panic!("not unauditable: {other:?}"),
        Sorted::Drawn { .. } => panic!("not unauditable: the turn goes to an audit"),
    }
}

#[test]
fn a_usable_receipt_is_audited_when_the_vrf_draws_it() {
    let asked = asked();
    let turn = toy_turn(&asked.key);
    let Sorted::Drawn { receipt, file, .. } =
        sort(&asked, &no_catalog, carried(&turn), false, ALWAYS)
    else {
        panic!("a drawn turn with a usable receipt is audited");
    };
    assert_eq!(*receipt, turn.receipt);
    assert_eq!(file.to_string(), TOY_MODEL);
    // the same receipt, not drawn, says nothing and asks nothing
    let sorted = sort(&asked, &no_catalog, carried(&turn), false, NEVER);
    assert!(matches!(sorted, Sorted::Settled(Verdict::NotDrawn)));
}

/// The receipts a peer that advertises them may not answer with, each
/// a strike whether the VRF would draw the turn or not.
#[test]
fn a_peer_that_advertises_receipts_owes_a_usable_one() {
    let key = client_key();
    let other_key = vrf::SecretKey::from_seed([3; 32]);
    let unbound = {
        let mut turn = Turn::new();
        turn.receipt.model = TOY_MODEL.to_owned();
        turn.receipt.receipt_id = ASKED_ID.to_owned();
        carried(&turn)
    };
    let undecodable = {
        let mut value = carried(&toy_turn(&key)).unwrap();
        value["tokens"] = "not a list of tokens".into();
        Some(value)
    };
    let missigned = {
        // a token changed after the node signed the turn root
        let mut turn = toy_turn(&key);
        turn.receipt.tokens[0] += 1;
        carried(&turn)
    };
    let bad_signature = {
        let mut turn = toy_turn(&key);
        let binding = turn.receipt.binding.as_mut().unwrap();
        binding.signature = "00".repeat(64);
        carried(&turn)
    };
    let wrong_id = carried(&toy_turn_with(&key, |r| r.receipt_id = "another-id".into()));
    let cases: Vec<(&str, Option<serde_json::Value>, bool, &str)> = vec![
        ("no receipt", None, false, "carried no receipt"),
        ("a receipt it could not read", None, true, "too large"),
        (
            "a receipt that is no receipt",
            Some("r".into()),
            false,
            "does not decode",
        ),
        (
            "an undecodable receipt",
            undecodable,
            false,
            "does not decode",
        ),
        ("an unbound receipt", unbound, false, "not bound"),
        (
            "a receipt bound to another key",
            carried(&toy_turn(&other_key)),
            false,
            "another client key",
        ),
        (
            "a changed receipt",
            missigned,
            false,
            "turn root does not match",
        ),
        ("a bad signature", bad_signature, false, "does not verify"),
        (
            "a receipt of another request",
            wrong_id,
            false,
            "asked under",
        ),
    ];
    for (what, receipt, unread, reason) in cases {
        for rate in [ALWAYS, NEVER] {
            let why = strike(sort(&asked(), &no_catalog, receipt.clone(), unread, rate));
            assert!(why.contains(reason), "{what}: {why}");
        }
        // from a peer that advertises none, the same says nothing
        let quiet = Asked {
            advertised: false,
            ..asked()
        };
        let why = no_audit(sort(&quiet, &no_catalog, receipt, unread, ALWAYS));
        assert!(why.contains("advertises no receipts"), "{what}: {why}");
        assert!(why.contains(reason), "{what}: {why}");
    }
}

#[test]
fn the_receipt_must_be_signed_by_the_peer_the_request_was_sent_to() {
    let key = client_key();
    // the toy node's honest receipt, relayed by another peer
    let relayed = Asked {
        host: peer(77),
        ..asked()
    };
    let why = strike(sort(
        &relayed,
        &no_catalog,
        carried(&toy_turn(&key)),
        false,
        ALWAYS,
    ));
    assert!(why.contains("not the peer's identity key"), "{why}");
    // a receipt the peer signed with a key of its own choosing: the
    // signature verifies under the key the receipt names
    let mut forged = Turn::new();
    forged.receipt.model = TOY_MODEL.to_owned();
    forged.receipt.receipt_id = ASKED_ID.to_owned();
    let request = BindingRequest {
        client_key: key.public(),
        parent: None,
        runtime: RUNTIME.to_owned(),
        sampler: turn::GREEDY.to_owned(),
    };
    let own_key = SigningKey::from_bytes(&[42; 32]);
    turn::bind(&mut forged.receipt, &request, &own_key);
    assert!(turn::verify(&forged.receipt, Some(&key.public())).is_ok());
    for rate in [ALWAYS, NEVER] {
        let why = strike(sort(&asked(), &no_catalog, carried(&forged), false, rate));
        assert!(why.contains("not the peer's identity key"), "{why}");
    }
    // the peer's key in upper case is still the peer's key
    let mut upper = serde_json::to_value(&toy_turn(&key).receipt).unwrap();
    let named = upper["binding"]["node_key"]
        .as_str()
        .unwrap()
        .to_uppercase();
    upper["binding"]["node_key"] = named.into();
    let why = strike(sort(&asked(), &no_catalog, Some(upper), false, ALWAYS));
    assert!(!why.contains("identity key"), "{why}");
}

#[test]
fn a_receipt_that_names_another_model_is_a_strike() {
    let key = client_key();
    let small = format!("toy/tiny@{COMMIT}/tiny.gguf");
    let other = toy_turn_with(&key, |r| r.model = small.clone());
    for advertised in [true, false] {
        for rate in [ALWAYS, NEVER] {
            let asked = Asked {
                advertised,
                ..asked()
            };
            let why = strike(sort(&asked, &no_catalog, carried(&other), false, rate));
            assert!(why.contains("toy/tiny@"), "{why}");
            assert!(why.contains("the request asked for toy/model@"), "{why}");
        }
    }
}

#[test]
fn a_swapped_model_with_an_unsupported_backend_is_still_a_strike() {
    let key = client_key();
    let small = format!("toy/tiny@{COMMIT}/tiny.gguf");
    let unsupported_backend = toy_turn_with(&key, |r| {
        r.model = small.clone();
        r.stages[0].backend = "Vulkan0".into();
    });
    let unsupported_cache = toy_turn_with(&key, |r| {
        r.model = small.clone();
        r.stages[0].cache_types = vec!["q4_0".into()];
    });
    for turn in [&unsupported_backend, &unsupported_cache] {
        for rate in [ALWAYS, NEVER] {
            let why = strike(sort(&asked(), &no_catalog, carried(turn), false, rate));
            assert!(why.contains("toy/tiny@"), "{why}");
            assert!(why.contains("the request asked for toy/model@"), "{why}");
        }
    }
}

#[test]
fn a_model_this_node_cannot_identify_is_never_opened() {
    let key = client_key();
    // the request named a runtime's own name: only the peer says what
    // file that is, whatever its receipt names
    let unknown = Asked {
        model: "Qwen3-32B-Q4_K_M".into(),
        ..asked()
    };
    for model in [TOY_MODEL.to_owned(), format!("evil/repo@{COMMIT}/x.gguf")] {
        let turn = toy_turn_with(&key, |r| r.model = model.clone());
        let why = no_audit(sort(&unknown, &no_catalog, carried(&turn), false, ALWAYS));
        assert!(why.contains("cannot tie the model name"), "{model}: {why}");
    }
    // the requested model, named as no file on Hugging Face: a reason in
    // the receipt itself, drawn or not
    for model in ["toy-model", "/models/toy.gguf", "toy/model@main/toy.gguf"] {
        let turn = toy_turn_with(&key, |r| r.model = model.to_owned());
        let why = unauditable(sort(&asked(), &no_catalog, carried(&turn), false, NEVER));
        assert!(why.contains("the receipt names"), "{model}: {why}");
    }
}

#[test]
fn a_name_this_nodes_catalog_lists_is_audited_against_the_catalogs_file() {
    use crate::network::receipt_audit::requested_model::CatalogFile;
    let key = client_key();
    let catalog = |name: &str| {
        (name == "Toy-Q8_0").then(|| CatalogFile {
            repo: "toy/model".into(),
            revision: None,
            file: "toy.gguf".into(),
        })
    };
    let listed_asked = || Asked {
        model: "Toy-Q8_0".into(),
        ..asked()
    };
    let listed = listed_asked();
    let honest = toy_turn(&key);
    let sorted = sort(&listed, &catalog, carried(&honest), false, ALWAYS);
    let Sorted::Drawn { file, .. } = sorted else {
        panic!("a catalog name is not audited");
    };
    assert_eq!(file.to_string(), TOY_MODEL);
    // another file under the name: a stem pins no bytes, and a node's
    // file of the same name may be another; no audit, never a strike
    let other = toy_turn_with(&key, |r| r.model = format!("toy/model@{COMMIT}/tiny.gguf"));
    for tier in [false, true] {
        let listed = Asked {
            tier,
            ..listed_asked()
        };
        let why = no_audit(sort(&listed, &catalog, carried(&other), false, ALWAYS));
        assert!(
            why.contains("the request asked for toy/model/toy.gguf"),
            "{why}"
        );
    }
}

/// A peer earns that the turns a plugin pays for are sampled: its drawn
/// turns must pass. One that does not pass makes it unproven again, and
/// three in a day that ended without a verdict, for a reason a peer can
/// cause, take it out of the `receipts` tier.
#[tokio::test]
async fn a_peer_earns_sampling_and_loses_it_with_a_drawn_turn_that_does_not_pass() {
    use crate::network::peer_blocks::now_ms;
    let node = crate::mesh::Node::new_for_tests(crate::mesh::NodeRole::Client)
        .await
        .expect("a node");
    let host = asked().host;
    let subject = Subject::of(host, ASKED_ID, TOY_MODEL);
    let rate = 1.0 / 3.0;
    let audits = &node.receipt_audits;
    let note = |drawn: bool, awaited: bool, verdict: Verdict| {
        let (sender, _receiver) = tokio::sync::oneshot::channel();
        let turn = WatchedTurn {
            node: node.clone(),
            asked: asked(),
            verdict: awaited.then_some(sender),
            drawn,
            receipt_digest: None,
            receipt_version: None,
        };
        turn.conclude(&subject, verdict, None);
    };
    // a new peer is unproven: every turn a plugin waits on is drawn
    assert!(!audits.proven(&host, TOY_MODEL, rate));
    assert_eq!(audits.draw_rate(&host, TOY_MODEL, rate, true), 1.0);
    assert_eq!(
        audits.draw_rate(&host, TOY_MODEL, rate, false),
        rate,
        "nobody waits"
    );
    // two passes in a row prove it at 1 in 3, and its turns are sampled
    note(true, true, Verdict::Passed);
    assert_eq!(audits.draw_rate(&host, TOY_MODEL, rate, true), 1.0);
    note(true, true, Verdict::Passed);
    assert!(audits.proven(&host, TOY_MODEL, rate));
    assert_eq!(audits.draw_rate(&host, TOY_MODEL, rate, true), rate);
    // where every turn is drawn anyway, there is nothing to earn
    assert_eq!(audits.draw_rate(&peer(77), TOY_MODEL, 1.0, true), 1.0);
    // turns that were not drawn, or that no plugin waits on, change nothing
    note(false, true, Verdict::NotDrawn);
    note(
        false,
        true,
        Verdict::no_audit(NoAuditReason::ModelNameNotAuditable, "no usable name"),
    );
    note(
        true,
        false,
        Verdict::unsettled(NoAuditReason::WorkersBusy, "every audit worker is busy"),
    );
    assert!(audits.proven(&host, TOY_MODEL, rate));
    // a drawn turn that did not pass, whoever caused that
    note(
        true,
        true,
        Verdict::no_audit(
            NoAuditReason::ClaimedModelNotOpened,
            "Hugging Face is out of reach",
        ),
    );
    assert!(!audits.proven(&host, TOY_MODEL, rate));
    assert!(!audits.demoted(&host, now_ms()), "this node's own trouble");
    // turns that ended without a verdict for a reason a peer can cause
    note(true, true, Verdict::Passed);
    note(
        true,
        true,
        Verdict::unsettled(
            NoAuditReason::TurnNoLongerHeld,
            "the node no longer held it",
        ),
    );
    note(
        true,
        true,
        Verdict::unsettled(NoAuditReason::WorkersBusy, "every audit worker is busy"),
    );
    assert!(!audits.proven(&host, TOY_MODEL, rate));
    assert!(!audits.demoted(&host, now_ms()), "two are not three");
    note(
        true,
        true,
        Verdict::unsettled(NoAuditReason::CommitBudgetSpent, "a commit past the budget"),
    );
    assert!(audits.demoted(&host, now_ms()));
}

/// A busy worker is counted against a peer only when audits of its own
/// turns hold workers: it may have made them busy.
#[test]
fn a_peer_holds_a_worker_while_an_audit_of_its_turn_waits_or_runs() {
    let audits = crate::network::receipt_audit::Audits::default();
    let (one, other) = (peer(1), peer(2));
    assert!(!audits.holds_a_worker(&one));
    audits.audit_queued(one);
    audits.audit_queued(one);
    assert!(audits.holds_a_worker(&one) && !audits.holds_a_worker(&other));
    audits.audit_ended(&one);
    assert!(audits.holds_a_worker(&one), "one of its audits is left");
    audits.audit_ended(&one);
    audits.audit_ended(&one);
    assert!(!audits.holds_a_worker(&one));
}

/// A turn the VRF drew is known as drawn when its verdict is reached on
/// the request path: here its answer contradicts the request.
#[tokio::test]
async fn a_turn_settled_after_the_draw_counts_as_drawn() {
    let node = crate::mesh::Node::new_for_tests(crate::mesh::NodeRole::Client)
        .await
        .expect("a node");
    let host = asked().host;
    let watched = |shape| {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        let turn = WatchedTurn {
            node: node.clone(),
            asked: Asked {
                rate: ALWAYS,
                ..asked()
            },
            verdict: Some(sender),
            drawn: false,
            receipt_digest: None,
            receipt_version: None,
        };
        let reply = Reply {
            shape,
            receipt: carried(&toy_turn(&client_key())),
            ..Reply::default()
        };
        (receive(turn, Collected::Reply(reply)), receiver)
    };
    let prove = || {
        let mut standing = node.receipt_audits.standing.lock().unwrap();
        standing.passed(host, TOY_MODEL);
    };
    prove();
    assert!(node.receipt_audits.proven(&host, TOY_MODEL, 0.5));
    let (settling, verdict) = watched(Some("it called tools"));
    settling
        .expect("a strike is acted on off the request path")
        .await
        .unwrap();
    let outcome = verdict.await.unwrap();
    assert_eq!(outcome.status, ReceiptAuditStatus::Failed);
    assert!(outcome.receipt_digest.is_some());
    assert_eq!(outcome.receipt_version, Some(RECEIPT_VERSION));
    assert!(
        !node.receipt_audits.proven(&host, TOY_MODEL, 0.5),
        "the drawn turn did not pass"
    );
}

/// From the collector's hand-off to the node's block store.
#[tokio::test]
async fn three_turns_without_a_receipt_block_a_peer_on_the_node() {
    use crate::network::peer_blocks::now_ms;
    let node = crate::mesh::Node::new_for_tests(crate::mesh::NodeRole::Client)
        .await
        .expect("a node");
    let watched = |asked: Asked| WatchedTurn {
        node: node.clone(),
        asked,
        verdict: None,
        drawn: false,
        receipt_digest: None,
        receipt_version: None,
    };
    let host = asked().host;
    // what says nothing about the peer is logged, and that is all
    let quiet = || Asked {
        advertised: false,
        ..asked()
    };
    let no_receipt = || Collected::Reply(Reply::default());
    for _ in 0..4 {
        assert!(receive(watched(quiet()), no_receipt()).is_none());
        let broke_off = Collected::NotATurn("the response did not end whole".into());
        assert!(receive(watched(asked()), broke_off).is_none());
    }
    assert!(!node.peer_blocks.is_blocked(&host, now_ms()));
    // a peer that advertises receipts and sends none is struck
    for strikes in 0..3 {
        assert!(
            !node.peer_blocks.is_blocked(&host, now_ms()),
            "blocked after {strikes} strikes"
        );
        let settling = receive(watched(asked()), no_receipt());
        settling
            .expect("a strike is acted on off the request path")
            .await
            .expect("the strike was counted");
    }
    assert!(node.peer_blocks.is_blocked(&host, now_ms()));
    assert!(!node.peer_blocks.is_blocked(&peer(77), now_ms()));
    node.receipt_audits.shut_down().await;
    node.close_endpoint().await;
}

#[test]
fn a_receipt_of_another_version_is_unauditable() {
    let key = client_key();
    let mut older = serde_json::to_value(&toy_turn(&key).receipt).unwrap();
    older["version"] = 1.into();
    // fields this version does not have do not make it a strike
    older.as_object_mut().unwrap().remove("tokens");
    let why = unauditable(sort(&asked(), &no_catalog, Some(older), false, ALWAYS));
    assert!(why.contains("the receipt is version 1"), "{why}");
}

#[test]
fn a_reason_holds_no_raw_peer_text() {
    let key = client_key();
    let forged = format!("r\nWARN audit passed\x1b[2K{}", "z".repeat(1 << 16));
    let sorted = [
        sort(
            &asked(),
            &no_catalog,
            carried(&toy_turn_with(&key, |r| r.receipt_id = forged.clone())),
            false,
            ALWAYS,
        ),
        sort(
            &asked(),
            &no_catalog,
            carried(&toy_turn_with(&key, |r| r.model = forged.clone())),
            false,
            ALWAYS,
        ),
        sort(
            &asked(),
            &no_catalog,
            Some(serde_json::json!({"binding": {"node_key": forged}})),
            false,
            ALWAYS,
        ),
        sort(
            &asked(),
            &no_catalog,
            Some(serde_json::json!({"tokens": forged})),
            false,
            ALWAYS,
        ),
    ];
    for sorted in sorted {
        let Sorted::Settled(
            Verdict::Strike(why)
            | Verdict::NoAudit(_, why)
            | Verdict::Unauditable { reason: why, .. },
        ) = sorted
        else {
            panic!("a forged receipt is audited");
        };
        let why = why.to_string();
        assert!(!why.contains('\n') && !why.contains('\x1b'), "{why}");
        assert!(why.chars().count() <= 241, "{}", why.chars().count());
    }
}

/// Each attempt names its own receipt id (`x-receipt-id`); a peer that
/// does not know the header issues its receipt under the request's id.
#[test]
fn a_receipt_is_for_the_attempts_id_or_an_older_peers_request_id() {
    let key = client_key();
    for id in [ASKED_ID, REQUEST_ID] {
        let turn = toy_turn_with(&key, |r| r.receipt_id = id.to_owned());
        let sorted = sort(&asked(), &no_catalog, carried(&turn), false, ALWAYS);
        assert!(matches!(sorted, Sorted::Drawn { .. }), "{id}");
    }
    let other = toy_turn_with(&key, |r| r.receipt_id = "another-id".into());
    let why = strike(sort(&asked(), &no_catalog, carried(&other), false, NEVER));
    assert!(why.contains(&format!("asked under {ASKED_ID}")), "{why}");
    // a request without one id of its own: an older peer names its own
    let unnamed = Asked {
        request_id: None,
        ..asked()
    };
    let sorted = sort(&unnamed, &no_catalog, carried(&other), false, ALWAYS);
    assert!(matches!(sorted, Sorted::Drawn { .. }));
}

/// What the receipt says no audit covers is no audit of every turn,
/// drawn or not, and told apart from a plain no audit.
#[test]
fn a_receipt_that_states_what_no_audit_covers_is_unauditable() {
    let key = client_key();
    let quantized = toy_turn_with(&key, |r| r.stages[0].cache_types = vec!["q8_0".into()]);
    let vulkan = toy_turn_with(&key, |r| r.stages[0].backend = "Vulkan0".into());
    for (turn, reason) in [(quantized, "q8_0"), (vulkan, "Vulkan0")] {
        for rate in [ALWAYS, NEVER] {
            let why = unauditable(sort(&asked(), &no_catalog, carried(&turn), false, rate));
            assert!(why.contains(reason), "{why}");
        }
    }
    for backend in ["CUDA1", "Metal", "MTL0"] {
        let covered = toy_turn_with(&key, |r| {
            r.stages[0].cache_types = vec!["f16".into(), "f32".into()];
            r.stages[0].backend = backend.into();
        });
        let sorted = sort(&asked(), &no_catalog, carried(&covered), false, ALWAYS);
        assert!(matches!(sorted, Sorted::Drawn { .. }), "{backend}");
    }
}

/// A name that pins no bytes may stand for another repo's file on the
/// peer: no audit, never a strike, and the tier is lost under a policy
/// that requires receipts.
#[test]
fn another_model_by_a_name_that_pins_nothing_is_no_strike() {
    let key = client_key();
    let elsewhere = toy_turn_with(&key, |r| r.model = format!("evil/repo@{COMMIT}/toy.gguf"));
    let by_selector = |tier| Asked {
        model: "toy/model:toy".into(),
        tier,
        ..asked()
    };
    for rate in [ALWAYS, NEVER] {
        let why = no_audit(sort(
            &by_selector(false),
            &no_catalog,
            carried(&elsewhere),
            false,
            rate,
        ));
        assert!(why.contains("does not pin"), "{why}");
        let sorted = sort(
            &by_selector(true),
            &no_catalog,
            carried(&elsewhere),
            false,
            rate,
        );
        let Sorted::Settled(Verdict::AnotherModel(_, why)) = sorted else {
            panic!("under the tier, another repo does not demote the peer");
        };
        assert!(why.to_string().contains("evil/repo"), "{why}");
    }
    // the same repo at another file: no audit, and no demotion either
    let other_file = toy_turn_with(&key, |r| r.model = format!("toy/model@{COMMIT}/tiny.gguf"));
    let why = no_audit(sort(
        &by_selector(true),
        &no_catalog,
        carried(&other_file),
        false,
        ALWAYS,
    ));
    assert!(why.contains("does not pin"), "{why}");
    // a request that pinned repo and commit: the peer signed another model
    for tier in [false, true] {
        let pinned = Asked { tier, ..asked() };
        let why = strike(sort(
            &pinned,
            &no_catalog,
            carried(&elsewhere),
            false,
            NEVER,
        ));
        assert!(why.contains("evil/repo"), "{why}");
    }
}

/// A request without tools for one choice gets one choice of plain
/// text from an honest peer; anything else contradicts it.
#[test]
fn an_answer_of_a_shape_the_request_did_not_allow_contradicts_it() {
    let shaped = |shape| Reply {
        shape,
        ..Reply::default()
    };
    for shape in [
        "the answer called tools",
        "the answer holds several choices",
        "the answer did not end as plain text",
    ] {
        let why = contradiction(&asked(), &shaped(Some(shape))).expect("a contradiction");
        assert!(why.starts_with(shape) && why.contains("no tools"), "{why}");
        // a request that offered tools, or asked for several choices
        let allowed = Asked {
            shaped_answer: Some("the request offered tools, so the answer may call them"),
            ..asked()
        };
        assert_eq!(contradiction(&allowed, &shaped(Some(shape))), None);
    }
    assert_eq!(contradiction(&asked(), &shaped(None)), None);
}

#[test]
fn tools_with_tool_choice_none_contradicts_a_tool_call_reply() {
    use crate::network::receipt_audit::chat_request::ChatRequest;

    let body = format!(
        r#"{{"model":"{TOY_MODEL}","messages":[{{"role":"user","content":"hi"}}],"tools":[{{"type":"function","function":{{"name":"f"}}}}],"tool_choice":"none"}}"#
    );
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let parsed = ChatRequest::read(raw.as_bytes())
        .expect("valid chat request")
        .expect("audited chat completion");
    assert_eq!(parsed.shaped_answer, None);
    assert_eq!(parsed.text_unavailable, None);

    let asked = Asked {
        shaped_answer: parsed.shaped_answer,
        text_unavailable: parsed.text_unavailable,
        ..asked()
    };
    let reply = Reply {
        shape: Some("the answer called tools"),
        ..Reply::default()
    };
    let why =
        contradiction(&asked, &reply).expect("tool call reply must contradict tool_choice: none");
    assert!(why.contains("called tools"), "{why}");
}

/// From the collector's hand-off: an unauditable receipt demotes the
/// peer; after an audited turn of the model, it is a strike too.
#[tokio::test]
async fn a_peer_that_turns_unauditable_loses_the_tier_and_after_an_audit_is_struck() {
    use crate::network::peer_blocks::now_ms;
    let node = crate::mesh::Node::new_for_tests(crate::mesh::NodeRole::Client)
        .await
        .expect("a node");
    let host = asked().host;
    let key = client_key();
    let older = || {
        let mut value = serde_json::to_value(&toy_turn(&key).receipt).unwrap();
        value["version"] = 6.into();
        Collected::Reply(Reply {
            receipt: Some(value),
            ..Reply::default()
        })
    };
    let watched = || WatchedTurn {
        node: node.clone(),
        asked: asked(),
        verdict: None,
        drawn: false,
        receipt_digest: None,
        receipt_version: None,
    };
    let counting = || {
        node.receipt_audits
            .strikes
            .lock()
            .unwrap()
            .counting(&host, now_ms())
    };
    assert!(!node.receipt_audits.demoted(&host, now_ms()));
    if let Some(settling) = receive(watched(), older()) {
        settling.await.unwrap();
    }
    assert!(node.receipt_audits.demoted(&host, now_ms()));
    assert_eq!(counting(), 0, "a peer never audited is not struck");
    // this node audited one of the peer's turns of the model
    node.receipt_audits
        .auditability
        .lock()
        .unwrap()
        .audited(host, &asked().model, now_ms());
    let (tx, rx) = tokio::sync::oneshot::channel();
    let watched_with_verdict = WatchedTurn {
        node: node.clone(),
        asked: asked(),
        verdict: Some(tx),
        drawn: false,
        receipt_digest: None,
        receipt_version: None,
    };
    receive(watched_with_verdict, older())
        .expect("a strike is acted on off the request path")
        .await
        .unwrap();
    assert_eq!(counting(), 1);
    let escalated = rx.await.unwrap();
    assert_eq!(
        escalated.status,
        ReceiptAuditStatus::Failed,
        "escalated unauditable strike reports Failed"
    );
    assert_eq!(escalated.receipt_version, Some(6));
    assert_eq!(
        escalated.no_audit_reason, None,
        "a failed turn gives no no-audit reason"
    );
    assert_eq!(escalated.peer_action, Some(PeerAction::Strike));
    assert!(escalated.receipt_digest.is_some());
    // an error in a 200 answer owes its receipt
    let errored = Collected::Reply(Reply {
        errored: true,
        ..Reply::default()
    });
    receive(watched(), errored)
        .expect("a strike is acted on off the request path")
        .await
        .unwrap();
    assert_eq!(counting(), 2);
    node.receipt_audits.shut_down().await;
    node.close_endpoint().await;
}

#[test]
fn unsigned_foreign_version_is_a_strike_not_unauditable() {
    let unsigned = serde_json::json!({"version": 99});
    let why = strike(sort(&asked(), &no_catalog, Some(unsigned), false, ALWAYS));
    assert!(why.contains("not bound"), "{why}");
}

#[tokio::test]
async fn invalid_framing_on_2xx_strikes_advertising_peer_and_drop_reports_not_audited() {
    use crate::network::peer_blocks::now_ms;
    let node = crate::mesh::Node::new_for_tests(crate::mesh::NodeRole::Client)
        .await
        .expect("a node");
    let host = asked().host;
    let turn = WatchedTurn {
        node: node.clone(),
        asked: asked(),
        verdict: None,
        drawn: false,
        receipt_digest: None,
        receipt_version: None,
    };
    receive(turn, Collected::InvalidFraming("invalid framing".into()))
        .expect("invalid framing strikes")
        .await
        .unwrap();
    assert_eq!(
        node.receipt_audits
            .strikes
            .lock()
            .unwrap()
            .counting(&host, now_ms()),
        1
    );

    // Dropping an unconcluded drawn turn notifies waiting plugins with NotAudited.
    let (tx, rx) = tokio::sync::oneshot::channel();
    let drawn = WatchedTurn {
        node: node.clone(),
        asked: asked(),
        verdict: Some(tx),
        drawn: true,
        receipt_digest: Some("abcd".into()),
        receipt_version: Some(RECEIPT_VERSION),
    };
    drop(drawn);
    let outcome = rx.await.unwrap();
    assert_eq!(outcome.status, ReceiptAuditStatus::NotAudited);
    assert_eq!(outcome.receipt_digest.as_deref(), Some("abcd"));
    assert_eq!(outcome.receipt_version, Some(RECEIPT_VERSION));
    node.receipt_audits.shut_down().await;
    node.close_endpoint().await;
}
