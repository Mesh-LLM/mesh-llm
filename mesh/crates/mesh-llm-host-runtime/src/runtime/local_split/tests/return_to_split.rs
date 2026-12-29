//! When a local fallback hands the model back to the split.

use super::*;
use crate::mesh::Node;

const MODEL: &str = "test/model";
const FIRST_STAY: Duration = Duration::from_secs(5 * 60);

/// The coordinator of a 40-layer split that `node` runs with peer 2, which
/// holds layers 20 to 40. `gate` is the model task's.
fn split_on(
    node: &Node,
    gate: &ReturnRetryGate,
    event_tx: tokio::sync::mpsc::Sender<SplitCoordinatorEvent>,
) -> SplitTopologyCoordinator {
    SplitTopologyCoordinator {
        node: node.clone(),
        mesh_config: Default::default(),
        model_name: MODEL.to_string(),
        model_path: PathBuf::from("/models/qwen.gguf"),
        model_ref: MODEL.to_string(),
        config_model_id: None,
        runtime_profile: String::new(),
        package: package(40),
        compact_meta: Default::default(),
        active: SplitTopologyGeneration::new(
            "topology-a".to_string(),
            "run-a".to_string(),
            1,
            snapshot(node, 2).participants,
            vec![
                local_stage(node.id(), 0, 0, 20),
                local_stage(make_id(2), 1, 20, 40),
            ],
        ),
        projector_path: None,
        ctx_size: 65_536,
        topology_resources: SplitTopologyResourceInputs {
            native_context_length: 65_536,
            kv_bytes_per_token: 64 * 1024,
            recurrent_bytes_per_sequence_by_layer: Vec::new(),
            ctx_size_override: None,
            parallel_override: None,
            placement: Default::default(),
            final_stage_reserve_bytes: 0,
            final_stage_kv_bytes_per_token: 0,
            pairwise_rtt: None,
        },
        cache_type_k_override: None,
        cache_type_v_override: None,
        n_batch_override: None,
        n_ubatch_override: None,
        flash_attention_override: FlashAttentionType::Auto,
        openai_guardrail_policy: openai_guardrail_policy_handle(
            skippy_inference_api::GuardrailMode::Disabled,
        ),
        capacity_budget_bytes: None,
        pinned_gpu: None,
        device_override: None,
        slots: 1,
        skippy_telemetry: skippy::SkippyTelemetryOptions::off(),
        survey_telemetry: survey::SurveyTelemetry::disabled(),
        event_tx,
        stage_loss_first_seen: None,
        previously_unavailable_stage_nodes: Vec::new(),
        topology_locked: false,
        local_source_required: false,
        health_interval: Duration::from_secs(30),
        auto_balance: None,
        fallen_back: false,
        return_retry: gate.clone(),
        split_started_at: tokio::time::Instant::now(),
    }
}

/// `node` and one peer answer the inventory, with every layer available.
fn snapshot(node: &Node, peer: u8) -> SplitParticipantSnapshot {
    SplitParticipantSnapshot {
        participants: vec![
            SplitParticipant::new(node.id(), 48_000_000_000, None),
            participant(peer),
        ],
        excluded: Vec::new(),
        paused: Vec::new(),
        pairwise_rtt: Default::default(),
    }
}

/// A runtime loop that falls back and relaunches the split when asked. Counts
/// the relaunches, and checks that `gate` knew of each one when it was asked,
/// and which layers it may bring back.
fn runtime_loop(
    gate: &ReturnRetryGate,
) -> (
    tokio::sync::mpsc::Sender<SplitCoordinatorEvent>,
    tokio::task::JoinHandle<u32>,
) {
    let (event_tx, mut events) = tokio::sync::mpsc::channel(1);
    let gate = gate.clone();
    let task = tokio::spawn(async move {
        let mut relaunches = 0;
        while let Some(event) = events.recv().await {
            match event {
                SplitCoordinatorEvent::LocalFallback(event) => {
                    let _ = event.ack.send(SplitCoordinatorAck::Accepted);
                }
                SplitCoordinatorEvent::Drain(event) => {
                    let _ = event.ack.send(None);
                }
                SplitCoordinatorEvent::ReturnToSplit(event) => {
                    relaunches += 1;
                    assert!(!gate.allows(true), "the return is recorded first");
                    let with_peer = |seed| [stage(1, 0, 0, 20), stage(seed, 1, 20, 40)];
                    assert!(gate.relaunch_keeps_layers(&with_peer(2), make_id(1)));
                    assert!(!gate.relaunch_keeps_layers(&with_peer(3), make_id(1)));
                    let _ = event.ack.send(SplitCoordinatorAck::Accepted);
                }
                _ => panic!("unexpected event"),
            }
        }
        relaunches
    });
    (event_tx, task)
}

/// The split comes back with a new coordinator and loses its peer again 35 s
/// later. That coordinator knows of the return before it: the local model stays
/// until the peer has been there for five minutes.
#[tokio::test(start_paused = true)]
async fn a_split_lost_soon_after_a_return_keeps_the_local_model() {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let gate = ReturnRetryGate::default();
    let (event_tx, runtime) = runtime_loop(&gate);
    let back = snapshot(&node, 2);

    let mut first = split_on(&node, &gate, event_tx.clone());
    assert!(first.publish_local_fallback("test", vec![make_id(2)]).await);
    assert!(first.return_plan_ready("test", &back), "at once");
    assert!(!first.return_to_split("test", async { true }).await);

    let mut second = split_on(&node, &gate, event_tx);
    tokio::time::advance(Duration::from_secs(35)).await;
    assert!(
        second
            .publish_local_fallback("test", vec![make_id(2)])
            .await
    );
    assert!(!second.return_plan_ready("test", &back));
    tokio::time::advance(FIRST_STAY).await;
    assert!(second.return_plan_ready("test", &back));

    drop((first, second));
    assert_eq!(runtime.await.unwrap(), 1);
}

/// A peer reports every layer it may still download as available. Peer 3 never
/// ran a stage of this split, so its files may be missing: the local model
/// keeps serving instead of waiting for them.
#[tokio::test]
async fn a_peer_that_never_ran_the_split_does_not_bring_it_back() {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let gate = ReturnRetryGate::default();
    let split = split_on(&node, &gate, tokio::sync::mpsc::channel(1).0);
    assert!(!split.return_plan_ready("test", &snapshot(&node, 3)));
    assert!(split.return_plan_ready("test", &snapshot(&node, 2)));
}

/// Peer 3 joined since the split was lost. It is closer than peer 2, but too
/// small for the context the split had. The operator set no context, so a
/// relaunch would take peer 3 with a shorter one, and peer 3 has never run a
/// stage: the local model keeps serving until peer 3 is gone.
#[tokio::test]
async fn a_closer_peer_a_relaunch_would_take_keeps_the_local_model() {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let gate = ReturnRetryGate::default();
    let mut split = split_on(&node, &gate, tokio::sync::mpsc::channel(1).0);
    split.package.source_model_bytes = 18_000_000_000;
    split.ctx_size = 131_072;
    split.topology_resources.native_context_length = 131_072;
    let peers = [(2, 20, 3), (3, 8, 1)].map(|(seed, gb, rtt)| {
        let peer = SplitParticipant::new(make_id(seed), gb * 1_000_000_000, None);
        (peer, rtt)
    });
    let with = |peers: &[(SplitParticipant, u32)]| {
        let mut back = snapshot(&node, 2);
        back.participants = vec![SplitParticipant::new(node.id(), 24_000_000_000, None)];
        for (peer, rtt) in peers {
            back.participants.push(*peer);
            back.pairwise_rtt
                .insert(&node.id().to_string(), &peer.node_id.to_string(), *rtt);
        }
        if let [(a, _), (b, _)] = peers {
            back.pairwise_rtt
                .insert(&a.node_id.to_string(), &b.node_id.to_string(), 3);
        }
        back
    };

    let lost = split.relaunch_stages("test", &with(&peers[..1])).unwrap();
    split.active.stages = lost;
    assert!(split.return_plan_ready("test", &with(&peers[..1])));

    let relaunched = split.relaunch_stages("test", &with(&peers)).unwrap();
    assert_eq!(relaunched[1].node_id, make_id(3));
    assert!(!split.return_plan_ready("test", &with(&peers)));
}

#[test]
fn a_peer_comes_back_only_to_layers_it_ran() {
    let (local, peer) = (make_id(1), make_id(2));
    let ran = [stage(1, 0, 0, 20), stage(2, 1, 20, 40)];
    let keeps = |boundary| {
        let planned = [
            local_stage(local, 0, 0, boundary),
            local_stage(peer, 1, boundary, 40),
        ];
        split_peers_keep_their_layers(&ran, &planned, local)
    };
    assert!(keeps(20));
    assert!(keeps(30), "the local node holds the whole model");
    assert!(!keeps(19), "layer 19 is not on the peer's disk");
}

/// A (local, 32 GB) serves the model locally after a fallback. B (24 GB)
/// is back and passes the inventory check. C (48 GB) refuses downloads, so
/// the return check's snapshot leaves it out, but it is still a member: a
/// relaunch would elect C, and A keeps its local model instead.
#[test]
fn a_return_that_would_elect_another_coordinator_keeps_the_local_model() {
    let local = SplitParticipant::new(make_id(1), 32_000_000_000, None);
    let back = SplitParticipant::new(make_id(2), 24_000_000_000, None);
    let refuses_downloads = SplitParticipant::new(make_id(3), 48_000_000_000, None);

    assert_eq!(split_elects_another(local.node_id, &[local, back]), None);
    assert_eq!(
        split_elects_another(local.node_id, &[local, back, refuses_downloads]),
        Some(refuses_downloads.node_id)
    );
}

/// Same nodes with the model required on every disk. C's copy differs: the
/// relaunch verifies copies before it elects, so C does not hold A back. A C
/// that was only unreachable still does.
#[test]
fn a_larger_node_with_another_copy_of_the_model_does_not_hold_the_return() {
    let local = SplitParticipant::new(make_id(1), 32_000_000_000, None);
    let back = SplitParticipant::new(make_id(2), 24_000_000_000, None);
    let larger = SplitParticipant::new(make_id(3), 48_000_000_000, None);
    let elects_another = |reason, local_source_required| {
        let excluded = [SplitParticipantExclusion {
            node_id: larger.node_id,
            reason,
        }];
        let electorate =
            relaunch_electorate(vec![local, back, larger], &excluded, local_source_required);
        split_elects_another(local.node_id, &electorate)
    };

    let mismatch = SplitParticipantExclusionReason::PackageManifestMismatch;
    let unverified = SplitParticipantExclusionReason::UnverifiedLocalSource;
    let unreachable = SplitParticipantExclusionReason::StageControlUnreachable;
    assert_eq!(elects_another(mismatch, true), None);
    assert_eq!(elects_another(unverified, true), None);
    assert_eq!(elects_another(unreachable, true), Some(larger.node_id));
    assert_eq!(elects_another(mismatch, false), Some(larger.node_id));
}

/// A paused peer with more memory elects itself, so the coordinator leaves the
/// next plan to it, as it does for any larger peer.
#[tokio::test]
async fn a_replan_yields_to_a_larger_peer_that_is_paused() {
    let mut node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    node.vram_bytes = 48_000_000_000;
    let (event_tx, _events) = tokio::sync::mpsc::channel(1);
    let split = split_on(&node, &ReturnRetryGate::default(), event_tx);
    let mut seen = snapshot(&node, 2);
    assert!(split.replan_candidate("test", &seen, &[]).is_some());

    seen.paused = vec![SplitParticipant::new(make_id(3), 96_000_000_000, None)];
    assert!(split.replan_candidate("test", &seen, &[]).is_none());
}

/// Moving layers would load a new stage on the paused peer, and the time its
/// host took would count in the next measure.
#[tokio::test]
async fn auto_balance_starts_a_new_window_after_a_stage_peer_was_paused() {
    use super::super::auto_balance::{
        AutoBalanceController, AutoBalanceDecision, AutoBalanceSample,
    };

    let mut node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    node.vram_bytes = 48_000_000_000;
    let (event_tx, _events) = tokio::sync::mpsc::channel(1);
    let mut split = split_on(&node, &ReturnRetryGate::default(), event_tx);
    let sample = AutoBalanceSample {
        at: std::time::Instant::now(),
        stages: Vec::new(),
        decode_tokens: 0,
    };
    let mut peer = split_test_peer(2, MODEL, true);
    node.insert_test_peer(peer.clone()).await;

    for (state, why) in [
        (None, "window not yet full"),
        (
            Some(crate::proto::node::InferenceAdmissionState::RemotePaused),
            "first sample after a pause",
        ),
    ] {
        peer.inference_admission_state = state;
        node.insert_test_peer(peer.clone()).await;
        let mut controller = AutoBalanceController::new(Default::default());
        controller.observe(sample.clone());
        split.auto_balance = Some(controller);
        split.evaluate_auto_balance().await;
        let decision = split.auto_balance.as_mut().unwrap().observe(sample.clone());
        assert_eq!(decision, AutoBalanceDecision::Hold { why });
    }
}
