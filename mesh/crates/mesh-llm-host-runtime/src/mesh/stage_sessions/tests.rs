use super::*;
use crate::inference::skippy::spawn_stage_control_with_sessions;
use crate::mesh::{
    NodeRole,
    tests::{identity_test_claim, make_test_node, stage_load_request, wait_for_peer},
};
use crate::plugin::stage_session::test_stage_session_manager;
use base64::Engine as _;
use mesh_llm_plugin::stage_session::{StageOutcome, StageSessionEvent as Event};
use skippy_serving::{
    stage_coordinator::{StageCoordinator, StageOutcome as Outcome},
    stage_session::{StageSessions, StageWork},
};
use tokio::sync::mpsc::UnboundedReceiver;
use wire::{Open, Reply, Update};

const ID: StageAttempt = StageAttempt {
    request_id: 17,
    session_id: 42,
};

pub(crate) struct Peer {
    pub(crate) node: Node,
    registry: SessionRegistry,
    events: UnboundedReceiver<Event>,
}

impl Peer {
    fn register(
        &self,
        load: &StageLoadRequest,
        buyer: EndpointId,
    ) -> Result<Arc<dyn StageSessions>> {
        Ok(self.registry.register(self.registry.prepare(load, buyer)?))
    }

    pub(crate) async fn start(limit: u64) -> Result<Self> {
        Self::start_with_plugin(limit, Some("stage-session")).await
    }

    pub(crate) async fn start_with_plugin(limit: u64, plugin: Option<&str>) -> Result<Self> {
        let node = make_test_node(NodeRole::Worker).await?;
        node.set_mesh_id("stage-session-test".into()).await;
        let (manager, events) = test_stage_session_manager(limit).await;
        node.set_plugin_manager(manager).await;
        let registry = SessionRegistry::new(node.id(), plugin.unwrap_or_default().into());
        node.set_stage_control_handle(spawn_stage_control_with_sessions(
            Default::default(),
            plugin.map(|_| registry.clone()),
            Default::default(),
        ))
        .await;
        node.start_accepting();
        Ok(Self {
            node,
            registry,
            events,
        })
    }

    pub(crate) async fn join(&self, other: &Peer) -> Result<()> {
        let invite = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(serde_json::to_vec(&other.node.endpoint.addr())?);
        tokio::time::timeout(Duration::from_secs(15), self.node.join(&invite)).await??;
        wait_for_peer(&self.node, other.node.id()).await;
        wait_for_peer(&other.node, self.node.id()).await;
        Ok(())
    }

    fn buyer_reports(&mut self) -> Vec<(Option<StageUsage>, StageOutcome)> {
        std::iter::from_fn(|| self.events.try_recv().ok())
            .filter_map(|event| match event {
                Event::Finish {
                    session,
                    usage,
                    outcome,
                } if session.role == StageRole::Buyer => Some((usage, outcome)),
                _ => None,
            })
            .collect()
    }

    pub(crate) async fn shutdown(self) {
        self.node.shutdown_control_listener().await;
        self.node.plugin_manager().await.unwrap().shutdown().await;
        self.node.close_endpoint().await;
    }
}

fn load(nodes: &[&Peer], index: usize) -> StageLoadRequest {
    let mut load = stage_load_request();
    load.manifest_sha256 = "a5".repeat(32);
    load.coordinator_id = Some(nodes[0].node.id());
    load.topology_stages = nodes
        .iter()
        .enumerate()
        .map(|(i, peer)| {
            let stage_index = u32::try_from(i).unwrap();
            StageTopologyStageDescriptor {
                stage_id: format!("stage-{i}"),
                stage_index,
                node_id: peer.node.id(),
                layer_start: 4 * stage_index,
                layer_end: 4 * (stage_index + 1),
                bind_addr: String::new(),
            }
        })
        .collect();
    let stage = &load.topology_stages[index];
    load.stage_id.clone_from(&stage.stage_id);
    load.stage_index = stage.stage_index;
    load.layer_start = stage.layer_start;
    load.layer_end = stage.layer_end;
    load
}

fn assert_worker_report(
    peer: &mut Peer,
    buyer: EndpointId,
    expected: StageUsage,
    outcome: StageOutcome,
) {
    let report = peer.events.try_recv().unwrap();
    let Event::Finish {
        session,
        usage,
        outcome: actual,
    } = report
    else {
        panic!("expected terminal report")
    };
    assert_eq!(session.role, StageRole::Worker);
    assert_eq!(session.buyer_id, buyer.to_string());
    assert_eq!(session.worker_id, peer.node.id().to_string());
    assert_eq!(actual, outcome);
    assert_eq!(usage, Some(expected));
    assert!(peer.events.try_recv().is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mismatched_stage_session_modes_reject_the_load_before_execution() -> Result<()> {
    use crate::inference::skippy::{StageControlRequest, StageControlResponse};

    let mut metered = Peer::start(256).await?;
    let mut plain = Peer::start_with_plugin(256, None).await?;
    plain.join(&metered).await?;
    for (buyer, worker, reason) in [
        (
            &plain,
            &metered,
            "worker requires a coordinator with stage sessions enabled",
        ),
        (
            &metered,
            &plain,
            "coordinator requires a worker with stage sessions enabled",
        ),
    ] {
        let mut request = load(&[buyer, worker], 1);
        request.load_mode = skippy_protocol::LoadMode::LayerPackage;
        let response = tokio::time::timeout(
            Duration::from_secs(5),
            buyer
                .node
                .send_stage_control(worker.node.id(), StageControlRequest::Load(request)),
        )
        .await??;
        let StageControlResponse::Ready(ready) = response else {
            panic!("expected a load rejection");
        };
        assert!(!ready.accepted && !ready.removed_running_stage);
        assert_eq!(ready.error.as_deref(), Some(reason));
    }
    assert!(plain.events.try_recv().is_err() && metered.events.try_recv().is_err());
    tokio::join!(plain.shutdown(), metered.shutdown());
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn incompatible_takeover_cannot_fence_the_current_coordinator() -> Result<()> {
    use crate::inference::skippy::{StageControlRequest, StageControlResponse};

    let metered = Peer::start(256).await?;
    let plain = Peer::start_with_plugin(256, None).await?;
    plain.join(&metered).await?;
    for (worker, candidate) in [(&metered, &plain), (&plain, &metered)] {
        let claim = StageControlRequest::Claim(identity_test_claim(worker.node.id(), 1));
        let incumbent = || worker.node.send_local_stage_control(claim.clone());
        assert!(
            matches!(incumbent().await?, StageControlResponse::ClaimAccepted(ack) if ack.accepted)
        );
        let takeover = StageControlRequest::Claim(identity_test_claim(candidate.node.id(), 2));
        let StageControlResponse::ClaimAccepted(rejected) = candidate
            .node
            .send_stage_control(worker.node.id(), takeover)
            .await?
        else {
            panic!("expected a claim rejection");
        };
        assert!(!rejected.accepted);
        assert!(rejected.error.unwrap().contains("stage sessions enabled"));
        // A rejected higher term must not advance the worker's fence.
        assert!(
            matches!(incumbent().await?, StageControlResponse::ClaimAccepted(ack) if ack.accepted)
        );
    }
    tokio::join!(plain.shutdown(), metered.shutdown());
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_missing_plugin_blocks_a_claim_even_when_both_nodes_require_sessions() -> Result<()> {
    use crate::inference::skippy::{StageControlRequest, StageControlResponse};

    let buyer = Peer::start(256).await?;
    let worker = Peer::start_with_plugin(256, Some("missing-plugin")).await?;
    worker.join(&buyer).await?;
    let claim = StageControlRequest::Claim(identity_test_claim(buyer.node.id(), 1));
    let response = buyer
        .node
        .send_stage_control(worker.node.id(), claim)
        .await?;
    let StageControlResponse::ClaimAccepted(ack) = response else {
        panic!("expected a claim rejection");
    };
    assert!(!ack.accepted);
    assert_eq!(
        ack.error.as_deref(),
        Some("stage session plugin unavailable")
    );
    tokio::join!(buyer.shutdown(), worker.shutdown());
    Ok(())
}

#[test]
fn only_a_dropped_session_stream_suggests_an_older_worker() {
    use iroh::endpoint::{ReadExactError, WriteError};

    let worker = iroh::SecretKey::from_bytes(&[0x31; 32]).public();
    for error in [
        anyhow::Error::new(ReadExactError::FinishedEarly(0)),
        anyhow::Error::new(WriteError::Stopped(0u32.into())),
    ] {
        let message = control_error(worker, error).to_string();
        assert!(message.contains("may not support stage sessions"));
        assert!(message.contains(&worker.fmt_short().to_string()));
        assert!(!message.contains("stream finished early"));
    }
    for error in [
        anyhow::Error::new(ReadExactError::FinishedEarly(2)),
        anyhow::Error::new(WriteError::Stopped(1u32.into())),
    ] {
        let expected = error.to_string();
        assert_eq!(control_error(worker, error).to_string(), expected);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn buyer_logs_the_cause_of_begin_and_authorization_failures() -> Result<()> {
    // Tracing caches interest across threads. Install the subscriber only
    // when the test binary is running this test alone.
    let path = concat!(
        module_path!(),
        "::buyer_logs_the_cause_of_begin_and_authorization_failures"
    );
    let (_, test) = path.split_once("::").unwrap();
    let args = ["--exact", test];
    if !std::env::args_os().skip(1).eq(args) {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(args)
            .output()?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("test result: ok. 1 passed"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return Ok(());
    }
    let log = tempfile::NamedTempFile::new()?;
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .without_time()
        .with_ansi(false)
        .with_writer(std::sync::Mutex::new(log.reopen()?))
        .finish();
    tracing::subscriber::set_global_default(subscriber)?;

    let buyer = Peer::start(0).await?;
    let request = load(&[&buyer], 0);
    let missing = coordinator::Coordinator::new(
        buyer.node.clone(),
        SessionRegistry::new(buyer.node.id(), "missing-plugin".into()),
        &request,
    )?;
    let denied =
        coordinator::Coordinator::new(buyer.node.clone(), buyer.registry.clone(), &request)?;
    tokio::task::spawn_blocking(move || -> Result<()> {
        assert!(missing.begin(ID, None).is_err());
        let attempt = denied.begin(ID, None)?;
        assert!(attempt.authorize(1).is_err());
        attempt.finish(Outcome::Failed);
        Ok(())
    })
    .await??;
    let warnings = std::fs::read_to_string(log.path())?;
    assert!(warnings.contains("missing-plugin"));
    assert!(warnings.contains("configured stage session plugin is unavailable"));
    assert!(warnings.contains("stage-0"));
    assert!(warnings.contains("stage session plugin refused the request"));
    buyer.shutdown().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finish_returns_before_remote_work_drains_and_reports_it_once() -> Result<()> {
    let mut buyer = Peer::start(256).await?;
    let mut worker = Peer::start(256).await?;
    worker.join(&buyer).await?;
    let nodes = [&buyer, &worker];
    let stage = worker.register(&load(&nodes, 1), buyer.node.id())?;
    let coordinator = coordinator::Coordinator::new(
        buyer.node.clone(),
        buyer.registry.clone(),
        &load(&nodes, 0),
    )?;
    let attempt = tokio::task::spawn_blocking(move || -> Result<_> {
        let attempt = coordinator.begin(ID, None)?;
        attempt.authorize(0)?;
        attempt.authorize(1)?;
        Ok(attempt)
    })
    .await??;
    // The worker cannot send its final report until this reservation settles.
    let pending = stage.session(ID)?.reserve(StageWork::Decode(1))?;
    let finish = tokio::task::spawn_blocking(move || {
        attempt.finish(Outcome::Completed);
        attempt.finish(Outcome::Failed);
    });
    tokio::time::timeout(Duration::from_secs(5), finish).await??;
    assert_eq!(stage.session(ID)?.usage().reserved, 1);
    pending.complete();
    tokio::time::timeout(Duration::from_secs(5), buyer.registry.drained()).await?;
    let usage = StageUsage {
        decode_tokens: 1,
        ..Default::default()
    };
    assert!(matches!(worker.events.try_recv()?, Event::Authorize { .. }));
    assert_worker_report(&mut worker, buyer.node.id(), usage, StageOutcome::Completed);
    assert_eq!(
        buyer.buyer_reports(),
        [(Some(usage), StageOutcome::Completed)]
    );
    tokio::join!(buyer.shutdown(), worker.shutdown());
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn buyer_checks_report_against_requested_work_inside_a_grant_window() -> Result<()> {
    let mut buyer = Peer::start(256).await?;
    let worker = Peer::start(256).await?;
    worker.join(&buyer).await?;
    let nodes = [&buyer, &worker];
    let stage = worker.register(&load(&nodes, 1), buyer.node.id())?;
    let coordinator = coordinator::Coordinator::new(
        buyer.node.clone(),
        buyer.registry.clone(),
        &load(&nodes, 0),
    )?;
    let usage = StageUsage {
        decode_tokens: 10,
        ..Default::default()
    };
    for (count, expected) in [
        (10, (Some(usage), StageOutcome::Completed)),
        (11, (None, StageOutcome::Unknown)),
        (256, (None, StageOutcome::Unknown)),
    ] {
        let id = StageAttempt {
            request_id: count,
            ..ID
        };
        let attempt = tokio::task::block_in_place(|| -> Result<_> {
            let attempt = coordinator.begin(id, None)?;
            attempt.authorize(0)?;
            attempt.authorize(10)?;
            attempt.authorize(1)?;
            Ok(attempt)
        })?;
        stage
            .session(id)?
            .reserve(StageWork::Decode(count))?
            .complete();
        attempt.finish(Outcome::Completed);
        tokio::time::timeout(Duration::from_secs(5), buyer.registry.drained()).await?;
        assert_eq!(buyer.buyer_reports(), [expected]);
    }
    tokio::join!(buyer.shutdown(), worker.shutdown());
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_worker_must_extend_and_settles_its_own_partial_work() -> Result<()> {
    let mut buyer = Peer::start(512).await?;
    let mut middle = Peer::start(512).await?;
    let mut last = Peer::start(256).await?;
    middle.join(&buyer).await?;
    last.join(&buyer).await?;
    let nodes = [&buyer, &middle, &last];
    let buyer_id = buyer.node.id();
    let coordinator = coordinator::Coordinator::new(
        buyer.node.clone(),
        buyer.registry.clone(),
        &load(&nodes, 0),
    )?;
    let stage1 = middle.register(&load(&nodes, 1), buyer_id)?;
    let stage2 = last.register(&load(&nodes, 2), buyer_id)?;
    let active = (stage1.clone(), stage2.clone());
    tokio::task::spawn_blocking(move || -> Result<()> {
        let attempt = coordinator.begin(ID, None)?;
        let first = attempt.authorize(0)?;
        assert!(Arc::ptr_eq(&first, &attempt.authorize(256)?));
        first.reserve(StageWork::Prefill(256))?.complete();
        stage1
            .session(ID)?
            .reserve(StageWork::Prefill(240))?
            .complete();
        stage2
            .session(ID)?
            .reserve(StageWork::Decode(1))?
            .complete();
        assert!(attempt.authorize(257).is_err());
        assert!(attempt.authorize(1).is_err());
        attempt.finish(Outcome::Failed);
        assert!(first.reserve(StageWork::Decode(1)).is_err());
        Ok(())
    })
    .await??;
    tokio::time::timeout(Duration::from_secs(5), buyer.registry.drained()).await?;
    assert!(active.0.session(ID).is_err() && active.1.session(ID).is_err());
    let usage1 = StageUsage {
        prefill_tokens: 240,
        ..Default::default()
    };
    let usage2 = StageUsage {
        decode_tokens: 1,
        ..Default::default()
    };
    for (peer, usage) in [(&mut middle, usage1), (&mut last, usage2)] {
        for limit in [256, 512] {
            assert!(
                matches!(peer.events.try_recv()?, Event::Authorize { work_limit, .. } if work_limit == limit)
            );
        }
        assert_worker_report(peer, buyer_id, usage, StageOutcome::Failed);
    }
    let reports: Vec<_> = std::iter::from_fn(|| buyer.events.try_recv().ok())
        .filter_map(|event| match event {
            Event::Finish {
                session,
                usage,
                outcome: StageOutcome::Failed,
            } => Some((session.role, usage)),
            _ => None,
        })
        .collect();
    assert_eq!(reports.len(), 3);
    assert!(reports.contains(&(StageRole::Buyer, Some(usage1))));
    assert!(reports.contains(&(StageRole::Buyer, Some(usage2))));
    assert!(reports.contains(&(
        StageRole::Worker,
        Some(StageUsage {
            prefill_tokens: 256,
            ..Default::default()
        })
    )));
    tokio::join!(buyer.shutdown(), middle.shutdown(), last.shutdown());
    Ok(())
}

#[tokio::test]
async fn loaded_stage_checks_authenticated_buyer_revision_run_and_layers() -> Result<()> {
    let buyer = Peer::start(512).await?;
    let mut worker = Peer::start(512).await?;
    let load = load(&[&buyer, &worker], 1);
    let buyer_id = buyer.node.id();
    let stage = worker.register(&load, buyer_id)?;
    let mut open = Open {
        binding: Binding::new(&load, &load.topology_stages[1])?,
        request_id: ID.request_id,
        session_id: ID.session_id,
        work_limit: 5,
    };
    assert!(worker.registry.claim(worker.node.id(), &open).is_err());
    for change in [
        |b: &mut Binding| b.model_revision.push('x'),
        |b: &mut Binding| b.run_id.push('x'),
        |b: &mut Binding| b.topology_id.push('x'),
        |b: &mut Binding| b.stage_id.push('x'),
        |b: &mut Binding| b.layer_start += 1,
        |b: &mut Binding| b.layer_end += 1,
    ] {
        let original = open.binding.clone();
        change(&mut open.binding);
        assert!(worker.registry.claim(buyer_id, &open).is_err());
        open.binding = original;
    }
    let claim = worker.registry.claim(buyer_id, &open)?;
    assert!(worker.registry.claim(buyer_id, &open).is_err());
    assert!(stage.session(ID)?.reserve(StageWork::Decode(1)).is_err());
    drop(claim);
    assert!(worker.registry.claim(buyer_id, &open).is_err());
    assert!(worker.events.try_recv().is_err());
    tokio::join!(buyer.shutdown(), worker.shutdown());
    Ok(())
}

#[tokio::test]
async fn duplicate_and_stale_grants_do_not_add_credit_and_close_waits_for_inflight_work()
-> Result<()> {
    let buyer = Peer::start(512).await?;
    let mut worker = Peer::start(512).await?;
    worker.join(&buyer).await?;
    let load = load(&[&buyer, &worker], 1);
    let stage = worker.register(&load, buyer.node.id())?;
    let (mut send, mut recv) = open_attempt(&buyer, &worker, &load, ID, 1).await?;
    let allowance = stage.session(ID)?;
    allowance.reserve(StageWork::Decode(1))?.complete();
    for limit in [2, 2, 1] {
        wire::send(&mut send, &Update::Extend { work_limit: limit }).await?;
        assert!(matches!(
            wire::read(&mut recv).await?,
            Reply::Granted { work_limit: 2 }
        ));
    }
    let pending = allowance.reserve(StageWork::Verify(1))?;
    assert!(allowance.reserve(StageWork::Decode(1)).is_err());
    wire::send(
        &mut send,
        &Update::Finish {
            outcome: StageOutcome::Cancelled,
        },
    )
    .await?;
    for limit in [1, 2] {
        assert!(
            matches!(worker.events.try_recv()?, Event::Authorize{work_limit, ..} if work_limit==limit)
        );
    }
    let reply = wire::read(&mut recv);
    tokio::pin!(reply);
    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut reply)
            .await
            .is_err()
    );
    pending.complete();
    let expected = StageUsage {
        decode_tokens: 1,
        verify_tokens: 1,
        prefill_tokens: 0,
    };
    assert!(
        matches!(reply.await?, Reply::Finished {usage, outcome: StageOutcome::Cancelled} if usage == expected)
    );
    assert_worker_report(
        &mut worker,
        buyer.node.id(),
        expected,
        StageOutcome::Cancelled,
    );
    tokio::join!(buyer.shutdown(), worker.shutdown());
    Ok(())
}

type TestStream = (iroh::endpoint::SendStream, iroh::endpoint::RecvStream);

async fn open_attempt(
    buyer: &Peer,
    worker: &Peer,
    load: &StageLoadRequest,
    id: StageAttempt,
    work_limit: u64,
) -> Result<TestStream> {
    let (mut send, mut recv) = buyer
        .node
        .open_mesh_subprotocol_stream(worker.node.id(), PROTOCOL, MAJOR)
        .await?;
    wire::send(
        &mut send,
        &Open {
            binding: Binding::new(load, &load.topology_stages[1])?,
            request_id: id.request_id,
            session_id: id.session_id,
            work_limit,
        },
    )
    .await?;
    assert!(matches!(
        wire::read(&mut recv).await?,
        Reply::Granted { work_limit: actual } if actual == work_limit
    ));
    Ok((send, recv))
}

async fn complete_decode((mut send, mut recv): TestStream, count: u64) -> Result<()> {
    wire::send(
        &mut send,
        &Update::Finish {
            outcome: StageOutcome::Completed,
        },
    )
    .await?;
    let Reply::Finished { usage, outcome } = wire::read(&mut recv).await? else {
        panic!("expected terminal usage");
    };
    assert_eq!(outcome, StageOutcome::Completed);
    assert_eq!(usage.decode_tokens, count);
    Ok(())
}

#[tokio::test]
async fn losing_control_stream_isolates_concurrent_work_and_the_retry() -> Result<()> {
    let buyer = Peer::start(512).await?;
    let mut worker = Peer::start(512).await?;
    worker.join(&buyer).await?;
    let load = load(&[&buyer, &worker], 1);
    let stage = worker.register(&load, buyer.node.id())?;
    let other = StageAttempt {
        request_id: 18,
        session_id: 43,
    };
    let retry = StageAttempt {
        request_id: 19,
        ..ID
    };
    let ((mut send, mut recv), sibling) = tokio::try_join!(
        open_attempt(&buyer, &worker, &load, ID, 4),
        open_attempt(&buyer, &worker, &load, other, 2),
    )?;
    let pending = stage.session(other)?.reserve(StageWork::Decode(1))?;
    let lost = stage.session(ID)?;
    lost.reserve(StageWork::Prefill(4))?.complete();
    for _ in 0..2 {
        wire::send(&mut send, &Update::Extend { work_limit: 5 }).await?;
        assert!(matches!(
            wire::read(&mut recv).await?,
            Reply::Granted { work_limit: 5 }
        ));
    }
    lost.reserve(StageWork::Prefill(1))?.complete();
    assert!(lost.reserve(StageWork::Decode(1)).is_err());
    drop((send, recv));

    // Two opens, one effective extension, and exactly one failure report.
    let mut grants = Vec::new();
    let failed = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match worker.events.recv().await.unwrap() {
                Event::Authorize { work_limit, .. } => grants.push(work_limit),
                Event::Finish {
                    session,
                    usage,
                    outcome,
                } => {
                    assert_eq!(outcome, StageOutcome::Failed);
                    assert_eq!(usage.unwrap().prefill_tokens, 5);
                    break session.attempt_id;
                }
            }
        }
    })
    .await?;
    grants.sort_unstable();
    assert_eq!(grants, [2, 4, 5]);
    assert!(lost.reserve(StageWork::Decode(1)).is_err());

    // A new request may reuse the same runtime session, never its grant.
    let fresh = open_attempt(&buyer, &worker, &load, retry, 1).await?;
    assert!(lost.extend(6).is_err());
    let replacement = stage.session(retry)?;
    replacement.reserve(StageWork::Decode(1))?.complete();
    assert!(replacement.reserve(StageWork::Decode(1)).is_err());
    pending.complete();
    stage
        .session(other)?
        .reserve(StageWork::Decode(1))?
        .complete();
    tokio::try_join!(complete_decode(sibling, 2), complete_decode(fresh, 1))?;

    assert!(matches!(
        worker.events.try_recv()?,
        Event::Authorize { work_limit: 1, .. }
    ));
    let mut attempts = std::collections::HashSet::from([failed]);
    for _ in 0..2 {
        let Event::Finish {
            session,
            outcome: StageOutcome::Completed,
            ..
        } = worker.events.try_recv()?
        else {
            panic!("expected completion for sibling or retry");
        };
        assert!(attempts.insert(session.attempt_id));
    }
    assert!(worker.events.try_recv().is_err());
    tokio::join!(buyer.shutdown(), worker.shutdown());
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn co_located_worker_requires_approval_and_settles_once_without_a_network_hop() -> Result<()>
{
    let mut buyer = Peer::start(512).await?;
    let nodes = [&buyer, &buyer];
    let stage = buyer.register(&load(&nodes, 1), buyer.node.id())?;
    let coordinator = coordinator::Coordinator::new(
        buyer.node.clone(),
        buyer.registry.clone(),
        &load(&nodes, 0),
    )?;
    tokio::task::spawn_blocking(move || -> Result<()> {
        let attempt = coordinator.begin(ID, None)?;
        attempt.authorize(0)?;
        attempt
            .authorize(257)?
            .reserve(StageWork::Prefill(257))?
            .complete();
        stage
            .session(ID)?
            .reserve(StageWork::Prefill(250))?
            .complete();
        attempt.finish(Outcome::Completed);
        attempt.finish(Outcome::Failed);
        assert!(attempt.authorize(258).is_err());
        assert!(stage.session(ID).is_err());
        Ok(())
    })
    .await??;
    tokio::time::timeout(Duration::from_secs(5), buyer.registry.drained()).await?;
    let mut counts = Vec::new();
    while let Ok(event) = buyer.events.try_recv() {
        if let Event::Finish {
            session,
            usage,
            outcome,
        } = event
        {
            assert_eq!(session.role, StageRole::Worker);
            assert_eq!(outcome, StageOutcome::Completed);
            counts.push(usage.unwrap().prefill_tokens);
        }
    }
    counts.sort_unstable();
    assert_eq!(counts, [250, 257]);
    buyer.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn worker_shutdown_flushes_usage_before_closing_the_endpoint() -> Result<()> {
    let buyer = Peer::start(8).await?;
    let worker = Peer::start(8).await?;
    worker.join(&buyer).await?;
    let load = load(&[&buyer, &worker], 1);
    let stage = worker.register(&load, buyer.node.id())?;
    let stream = open_attempt(&buyer, &worker, &load, ID, 1).await?;
    stage.session(ID)?.reserve(StageWork::Decode(1))?.complete();

    // The buyer may collect its report only after the worker has exited.
    worker.shutdown().await;
    assert!(stage.session(ID).is_err());
    let (usage, outcome) = tokio::time::timeout(
        Duration::from_secs(5),
        coordinator::finish_stream(stream, StageOutcome::Cancelled),
    )
    .await??;
    assert_eq!(usage.decode_tokens, 1);
    assert_eq!(outcome, StageOutcome::Failed);
    buyer.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn worker_shutdown_waits_for_usage_and_keeps_a_half_closed_report() -> Result<()> {
    let buyer = Peer::start(8).await?;
    let mut worker = Peer::start(8).await?;
    worker.join(&buyer).await?;
    let load = load(&[&buyer, &worker], 1);
    let stage = worker.register(&load, buyer.node.id())?;
    let stream = open_attempt(&buyer, &worker, &load, ID, 2).await?;
    assert!(matches!(worker.events.try_recv()?, Event::Authorize { .. }));
    let allowance = stage.session(ID)?;
    let pending = allowance.reserve(StageWork::Decode(1))?;
    let node = worker.node.clone();
    let stopping = node.shutdown_control_listener();
    tokio::pin!(stopping);
    // Wait for admission to close without relying on scheduling delays.
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::select! {
            _ = &mut stopping => panic!("shutdown raced the pending decode"),
            _ = async {
                while allowance.extend(2).is_ok() {
                    tokio::task::yield_now().await;
                }
            } => {}
        }
    })
    .await?;
    assert!(worker.registry.track().is_err());
    assert!(node.stage_session_hooks(&load, None).await.is_err());
    pending.complete();
    tokio::time::timeout(Duration::from_secs(5), stopping).await?;
    let usage = StageUsage {
        decode_tokens: 1,
        ..Default::default()
    };
    assert_worker_report(&mut worker, buyer.node.id(), usage, StageOutcome::Failed);
    // The worker has already sent Finished and stopped reading. The buyer
    // must still collect that usage even though it cannot write Finish.
    tokio::time::timeout(Duration::from_secs(5), stream.0.stopped()).await??;
    let report = tokio::time::timeout(
        Duration::from_secs(5),
        coordinator::finish_stream(stream, StageOutcome::Cancelled),
    )
    .await??;
    assert_eq!(report, (usage, StageOutcome::Failed));
    tokio::join!(buyer.shutdown(), worker.shutdown());
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn coordinator_shutdown_waits_for_its_terminal_call_and_rejects_more_work() -> Result<()> {
    let mut buyer = Peer::start(256).await?;
    let nodes = [&buyer, &buyer];
    let _stage = buyer.register(&load(&nodes, 1), buyer.node.id())?;
    let coordinator = coordinator::Coordinator::new(
        buyer.node.clone(),
        buyer.registry.clone(),
        &load(&nodes, 0),
    )?;
    let attempt = tokio::task::spawn_blocking(move || -> Result<_> {
        let attempt = coordinator.begin(ID, None)?;
        attempt
            .authorize(1)?
            .reserve(StageWork::Decode(1))?
            .complete();
        Ok(attempt)
    })
    .await??;
    let mut draining = buyer.registry.track()?;
    let node = buyer.node.clone();
    let stopped = tokio::spawn(async move { node.shutdown_control_listener().await });
    tokio::time::timeout(Duration::from_secs(5), draining.changed()).await??;
    drop(draining);
    tokio::task::spawn_blocking(move || {
        assert!(attempt.authorize(2).is_err());
        attempt.finish(Outcome::Cancelled);
    })
    .await?;
    tokio::time::timeout(Duration::from_secs(5), stopped).await??;
    let mut counts = std::iter::from_fn(|| buyer.events.try_recv().ok())
        .filter_map(|event| match event {
            Event::Finish {
                outcome: StageOutcome::Cancelled,
                usage: Some(usage),
                ..
            } => Some(usage.decode_tokens),
            _ => None,
        })
        .collect::<Vec<_>>();
    counts.sort_unstable();
    assert_eq!(counts, [0, 1]);
    buyer.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn session_free_nodes_keep_their_existing_serving_hooks() -> Result<()> {
    let node = Node::new_for_tests(NodeRole::Worker).await?;
    node.set_stage_control_handle(spawn_stage_control_with_sessions(
        Default::default(),
        None,
        Default::default(),
    ))
    .await;
    assert!(
        node.stage_session_hooks(&stage_load_request(), None)
            .await?
            .is_none()
    );
    node.shutdown_control_listener().await;
    node.close_endpoint().await;
    Ok(())
}

#[test]
fn buyer_rejects_inconsistent_or_overflowing_worker_reports() {
    use StageOutcome::{Cancelled, Completed, Failed, Unknown};
    use coordinator::validate_report;
    let usage = StageUsage {
        prefill_tokens: 250,
        decode_tokens: 4,
        verify_tokens: 2,
    };
    assert!(validate_report(256, Completed, usage, Completed).is_ok());
    assert!(validate_report(255, Completed, usage, Completed).is_err());
    assert!(validate_report(256, Cancelled, usage, Completed).is_err());
    assert!(validate_report(256, Completed, usage, Failed).is_ok());
    assert!(validate_report(256, Completed, usage, Unknown).is_err());
    let overflowing = StageUsage {
        prefill_tokens: u64::MAX,
        ..usage
    };
    assert!(validate_report(u64::MAX, Completed, overflowing, Completed).is_err());
}
