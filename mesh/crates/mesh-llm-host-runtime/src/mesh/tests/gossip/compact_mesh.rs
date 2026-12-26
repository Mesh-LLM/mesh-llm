//! Whole meshes of product nodes over simulated time: churn, crashes,
//! partitions, and nodes that predate the peer index.

use super::*;
use mesh_llm_membership::peer_index::PeerEntry;
use rand::{RngExt, SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::collections::BTreeSet;
use std::num::NonZeroUsize;

/// As `select_heartbeat_gossip_peers` picks in each cycle.
const GOSSIP_K: usize = 5;
/// The nodes take turns: each acts in one of these steps. A cycle takes a little
/// over a minute, as the real one does, which waits a minute between two rounds.
const STEPS_PER_CYCLE: usize = 6;
/// No multiple of this is within 2 seconds of a limit in the code (30 seconds,
/// 3, 5, 6, 10, and 15 minutes, 1 hour), so the real time of a step can't
/// decide on which side of a limit an age falls.
const STEP: Duration = Duration::from_secs(11);
/// Failed heartbeats before a node declares a peer dead.
const FAILURES_UNTIL_DEAD: u32 = 3;
/// A peer without news for this long is no longer relayed.
const RELAY_CUTOFF: Duration = Duration::from_secs(180);
/// How many nodes a leaving node still tells about it.
const TOLD_OF_EXIT: usize = 3;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Versions {
    AllOld,
    AllNew,
    /// Every other node is old.
    Mixed,
}

struct Mesh {
    nodes: Vec<SimNode>,
    alive: Vec<bool>,
    /// Nodes only reach others in the same part.
    part: Vec<u8>,
    failures: BTreeMap<(usize, usize), u32>,
    rng: StdRng,
    cycle: u32,
    /// Time that passed in the mesh.
    elapsed: Duration,
    /// Real time up to here isn't part of any age.
    settled: Instant,
    /// When the partition began, and each death declared since.
    cut_at: Option<Duration>,
    declared: Vec<Declared>,
    /// Since the cut: how a node last heard of a peer, by indexes.
    heard: BTreeMap<(usize, usize), Heard>,
    /// The longest any live node went without news of another live node.
    longest_gap: Duration,
}

/// What last moved `last_mentioned`.
#[derive(Clone, Copy, Debug)]
enum Heard {
    /// A signed or unsigned copy.
    Copy,
    /// An index entry of the held record.
    Entry,
    /// An index entry of an older record.
    OlderEntry,
}

/// A death as the declaring node saw it. Ages are in seconds.
#[derive(Clone, Copy)]
struct Declared {
    after_cut: Duration,
    /// `None` if no mention arrived since the cut.
    kept_by: Option<Heard>,
    mention_age: u64,
    record_age: Option<u64>,
}

impl std::fmt::Debug for Declared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?} after the cut, last heard by {:?} {} s ago, record {:?} s old",
            self.after_cut, self.kept_by, self.mention_age, self.record_age
        )
    }
}

impl Mesh {
    /// A mesh in which every node has met node 0.
    async fn new(size: usize, versions: Versions, strict: bool, seed: u64) -> Self {
        let mut nodes = Vec::new();
        for index in 0..size {
            let old = match versions {
                Versions::AllOld => true,
                Versions::AllNew => false,
                Versions::Mixed => index % 2 == 1,
            };
            nodes.push(SimNode::new(index as u16 + 1, old).await);
        }
        if strict {
            let _ = require_signed_gossip(&nodes).await;
        }
        let mut mesh = Self {
            alive: vec![true; size],
            part: vec![0; size],
            nodes,
            failures: BTreeMap::new(),
            rng: StdRng::seed_from_u64(seed),
            cycle: 0,
            elapsed: Duration::ZERO,
            settled: Instant::now(),
            cut_at: None,
            declared: Vec::new(),
            heard: BTreeMap::new(),
            longest_gap: Duration::ZERO,
        };
        for index in 1..size {
            exchange(&mesh.nodes[index], &mesh.nodes[0]).await;
            mesh.take_back_real_time().await;
        }
        mesh
    }

    /// Undoes the real time since the last call. Without this, a slow run ages
    /// peers and ends the blocks of departed ones earlier than a fast one.
    async fn take_back_real_time(&mut self) {
        let now = Instant::now();
        let real = Duration::from_millis((now - self.settled).as_millis() as u64);
        self.settled += real;
        move_instants(&self.nodes, |at| (at + real).min(now)).await;
        test_clock::advance_ms(-(real.as_millis() as i64));
    }

    fn index_of(&self, id: EndpointId) -> usize {
        self.nodes.iter().position(|sim| sim.id() == id).unwrap()
    }

    async fn peers_of(&self, index: usize) -> BTreeSet<usize> {
        let state = self.nodes[index].node.state.lock().await;
        state.peers.keys().map(|id| self.index_of(*id)).collect()
    }

    fn reachable(&self, from: usize, to: usize) -> bool {
        self.alive[to] && self.part[from] == self.part[to]
    }

    async fn heartbeat(&mut self, index: usize) {
        let mut peers: Vec<_> = self.peers_of(index).await.into_iter().collect();
        peers.shuffle(&mut self.rng);
        peers.truncate(GOSSIP_K);
        for peer in peers {
            if self.reachable(index, peer) {
                self.failures.remove(&(index, peer));
                self.exchange(index, peer).await;
                continue;
            }
            let failures = self.failures.entry((index, peer)).or_default();
            *failures += 1;
            if *failures == FAILURES_UNTIL_DEAD {
                self.declare_dead(index, peer).await;
            }
        }
        let node = &self.nodes[index].node;
        node.prune_stale_heartbeat_peers().await;
        node.gc_heartbeat_state().await;
    }

    async fn exchange(&mut self, from: usize, to: usize) {
        let started = Instant::now();
        let frames = exchange(&self.nodes[from], &self.nodes[to]).await;
        if self.cut_at.is_some() {
            self.note_mentions(from, &[&frames.reply], started).await;
            let push = frames.push.unwrap_or_default();
            self.note_mentions(to, &[&frames.first, &push], started)
                .await;
        }
    }

    /// Notes how `reader` heard of the peers mentioned since `started`.
    async fn note_mentions(&mut self, reader: usize, frames: &[&Vec<u8>], started: Instant) {
        let frames: Vec<_> = frames
            .iter()
            .map(|frame| crate::proto::node::GossipFrame::decode(frame.as_slice()).unwrap())
            .collect();
        self.nodes[reader].use_clock();
        let state = self.nodes[reader].node.state.lock().await;
        let mentioned = |(_, peer): &(_, &PeerInfo)| peer.last_mentioned >= started;
        for (id, _) in state.peers.iter().filter(mentioned) {
            let has_copy = frames.iter().any(|frame| {
                let is_peer = |bytes: &[u8]| bytes.starts_with(id.as_bytes());
                frame.peers.iter().any(|peer| is_peer(&peer.endpoint_id))
                    || frame.signed_records.iter().any(|it| is_peer(&it.signed))
            });
            let is_exact = || {
                let held = state.node_records.fresh(id, current_time_unix_ms())?;
                let held = PeerEntry::new(held, 0, None);
                let indexes = frames.iter().filter_map(|it| it.peer_index.as_deref());
                let mut indexes = indexes.filter_map(PeerIndex::decode);
                Some(indexes.any(|index| {
                    let entry = index.find(&held);
                    entry.is_some_and(|entry| entry.names_same_record(&held))
                }))
            };
            let heard = match has_copy {
                true => Heard::Copy,
                false if is_exact() == Some(true) => Heard::Entry,
                false => Heard::OlderEntry,
            };
            let peer = self.nodes.iter().position(|sim| sim.id() == *id).unwrap();
            self.heard.insert((reader, peer), heard);
        }
    }

    async fn note_death(&mut self, index: usize, peer: usize) {
        let Some(cut_at) = self.cut_at else {
            return;
        };
        self.nodes[index].use_clock();
        let state = self.nodes[index].node.state.lock().await;
        let id = self.nodes[peer].id();
        let now = current_time_unix_ms();
        self.declared.push(Declared {
            after_cut: self.elapsed - cut_at,
            kept_by: self.heard.get(&(index, peer)).copied(),
            mention_age: state.peers[&id].last_mentioned.elapsed().as_secs(),
            record_age: state
                .node_records
                .fresh(&id, now)
                .map(|held| now.saturating_sub(held.header().issued_at_unix_ms) / 1_000),
        });
    }

    /// `index` tells everyone it reaches, and each of them then finds that
    /// `peer` doesn't answer either.
    async fn declare_dead(&mut self, index: usize, peer: usize) {
        self.note_death(index, peer).await;
        let id = self.nodes[peer].id();
        for listener in 0..self.nodes.len() {
            let hears = self.alive[listener] && self.part[listener] == self.part[index];
            if hears && self.nodes[listener].knows(id).await {
                self.failures.remove(&(listener, peer));
                self.nodes[listener].node.handle_peer_death(id).await;
            }
        }
    }

    /// Each node heartbeats once, and one in `churn` nodes signs a new record.
    async fn run_cycle(&mut self, churn: u32) {
        self.cycle += 1;
        for step in 0..STEPS_PER_CYCLE {
            for index in (step..self.nodes.len()).step_by(STEPS_PER_CYCLE) {
                if !self.alive[index] {
                    continue;
                }
                if self.rng.random_range(0..churn) == 0 {
                    let model = format!("model-{index}-{}", self.cycle);
                    self.nodes[index].node.set_serving_models(vec![model]).await;
                }
                self.heartbeat(index).await;
                self.take_back_real_time().await;
            }
            self.elapsed += STEP;
            advance(&self.nodes, STEP).await;
            self.measure_gaps().await;
            self.take_back_real_time().await;
        }
    }

    async fn measure_gaps(&mut self) {
        for (index, sim) in self
            .nodes
            .iter()
            .enumerate()
            .filter(|(i, _)| self.alive[*i])
        {
            let state = sim.node.state.lock().await;
            for (id, peer) in &state.peers {
                if self.reachable(index, self.index_of(*id)) {
                    let gap = peer.last_seen.max(peer.last_mentioned).elapsed();
                    self.longest_gap = self.longest_gap.max(gap);
                }
            }
        }
    }

    /// Every live node that another live node in its part doesn't list.
    async fn missing(&self) -> Vec<(usize, usize)> {
        let mut missing = Vec::new();
        for index in (0..self.nodes.len()).filter(|index| self.alive[*index]) {
            let peers = self.peers_of(index).await;
            missing.extend(
                (0..self.nodes.len())
                    .filter(|other| {
                        *other != index && self.reachable(index, *other) && !peers.contains(other)
                    })
                    .map(|other| (index, other)),
            );
        }
        missing
    }

    /// Some cycles in which no node may lose a live one that it can reach.
    async fn run_without_loss(&mut self, cycles: u32) {
        for _ in 0..cycles {
            self.run_cycle(4).await;
            let missing = self.missing().await;
            assert_eq!(missing, [], "false eviction after {:?}", self.elapsed);
        }
    }

    async fn listing(&self, gone: usize) -> usize {
        let mut count = 0;
        for index in (0..self.nodes.len()).filter(|index| self.alive[*index]) {
            count += usize::from(self.peers_of(index).await.contains(&gone));
        }
        count
    }

    /// How many minutes the mesh takes to reach `goal`.
    async fn minutes_until(&mut self, goal: Goal, limit: f64) -> f64 {
        let started = self.elapsed;
        loop {
            let done = match goal {
                Goal::EveryoneKnown => self.missing().await.is_empty(),
                Goal::Forgotten(gone) => self.listing(gone).await == 0,
            };
            let minutes = in_minutes(self.elapsed - started);
            assert!(minutes <= limit, "not {goal:?} within {limit} minutes");
            if done {
                return minutes;
            }
            self.run_cycle(4).await;
        }
    }

    /// Checks that `gone` stays forgotten for longer than a dead peer is
    /// remembered, while no live node loses another one.
    async fn stays_forgotten(&mut self, gone: usize) {
        for _ in 0..6 {
            self.run_without_loss(1).await;
            assert_eq!(self.listing(gone).await, 0, "{gone} came back");
        }
    }

    /// `index` leaves and says so to a few nodes, as over its connections.
    async fn leave(&mut self, index: usize) {
        self.alive[index] = false;
        let mut told: Vec<_> = (0..self.nodes.len()).filter(|it| self.alive[*it]).collect();
        told.shuffle(&mut self.rng);
        let reason = crate::mesh::operational_logging::MeshPeerRemovalReason::CleanShutdown;
        let id = self.nodes[index].id();
        for listener in told.into_iter().take(TOLD_OF_EXIT) {
            let node = &self.nodes[listener].node;
            node.handle_peer_death_with_reason(id, reason).await;
        }
    }
}

fn in_minutes(time: Duration) -> f64 {
    time.as_secs_f64() / 60.0
}

#[derive(Clone, Copy, Debug)]
enum Goal {
    EveryoneKnown,
    Forgotten(usize),
}

/// What a mesh did in `live_through`, to compare across versions.
#[derive(Debug)]
struct Outcome {
    longest_gap: Duration,
    minutes_until_crash_forgotten: f64,
    minutes_until_exit_forgotten: f64,
    minutes_until_rejoined: f64,
    /// The first and the last death declared in the partition.
    declared: Option<(Declared, Declared)>,
    /// Counted from when the last peer declared dead may be learned again.
    minutes_from_unblocked_to_rejoined: f64,
}

/// `DEPARTED_PEER_TRANSITIVE_BLOCK_TTL`
const BLOCKED: Duration = Duration::from_secs(3_600);

/// In this time, both sides of a partition give up on each other. Each node
/// probes five peers per cycle, so that takes longer in a larger mesh.
fn long_partition_cycles(size: usize) -> u32 {
    10.max(size as u32 / 3)
}

/// Joins, a quiet phase, a crash, a clean exit, a partition, and a rejoin, with
/// new records all along.
async fn live_through(
    size: usize,
    versions: Versions,
    strict: bool,
    partition_cycles: u32,
    seed: u64,
) -> Outcome {
    let mut mesh = Mesh::new(size, versions, strict, seed).await;
    mesh.minutes_until(Goal::EveryoneKnown, 3.0).await;
    mesh.run_without_loss(4).await;

    let crashed = size - 1;
    mesh.alive[crashed] = false;
    let minutes_until_crash_forgotten = mesh.minutes_until(Goal::Forgotten(crashed), 12.0).await;
    mesh.stays_forgotten(crashed).await;

    let left = size - 2;
    mesh.leave(left).await;
    let minutes_until_exit_forgotten = mesh.minutes_until(Goal::Forgotten(left), 12.0).await;
    mesh.stays_forgotten(left).await;

    for (index, part) in mesh.part.iter_mut().enumerate() {
        *part = u8::from(index % 4 >= 2);
    }
    let cut_at = mesh.elapsed;
    mesh.cut_at = Some(cut_at);
    mesh.run_without_loss(partition_cycles).await;
    let healed_after = mesh.elapsed - cut_at;
    if partition_cycles >= long_partition_cycles(size) {
        let peers = mesh.peers_of(0).await;
        assert!(peers.iter().all(|peer| mesh.part[*peer] == 0));
    }
    mesh.part.fill(0);
    // Each node of the far side redials its bootstrap node.
    for index in (0..size).filter(|index| index % 4 >= 2 && mesh.alive[*index]) {
        exchange(&mesh.nodes[index], &mesh.nodes[0]).await;
    }
    mesh.take_back_real_time().await;
    let minutes_until_rejoined = mesh.minutes_until(Goal::EveryoneKnown, 75.0).await;
    let declared = mesh
        .declared
        .first()
        .copied()
        .zip(mesh.declared.last().copied());
    let unblocked_after = declared.map_or(Duration::ZERO, |(_, last)| last.after_cut + BLOCKED);
    Outcome {
        longest_gap: mesh.longest_gap,
        minutes_until_crash_forgotten,
        minutes_until_exit_forgotten,
        minutes_until_rejoined,
        declared,
        minutes_from_unblocked_to_rejoined: in_minutes(healed_after) + minutes_until_rejoined
            - in_minutes(unblocked_after),
    }
}

#[tokio::test(start_paused = true)]
async fn a_mesh_lives_through_churn_a_crash_an_exit_and_a_short_partition() {
    for strict in [false, true] {
        for versions in [Versions::AllNew, Versions::Mixed] {
            let outcome = live_through(8, versions, strict, 2, 3131).await;
            assert!(
                outcome.longest_gap < RELAY_CUTOFF,
                "{versions:?}, strict: {strict}, {outcome:?}"
            );
        }
    }
}

/// Otherwise the slower of two meshes would seem to forget and rejoin earlier.
#[tokio::test(start_paused = true)]
async fn the_real_time_of_a_simulation_is_not_part_of_any_age() {
    let mut mesh = Mesh::new(2, Versions::AllNew, false, 0).await;
    let wall_clock = current_time_unix_ms();
    mesh.nodes[0].node.handle_peer_death(mesh.nodes[1].id()).await;
    mesh.take_back_real_time().await;

    let real = Duration::from_secs(3);
    std::thread::sleep(real);
    mesh.take_back_real_time().await;

    let state = mesh.nodes[0].node.state.lock().await;
    assert!(state.departed_peers[&mesh.nodes[1].id()].elapsed() < real);
    drop(state);
    let state = mesh.nodes[1].node.state.lock().await;
    assert!(state.peers[&mesh.nodes[0].id()].last_seen.elapsed() < real);
    assert!(current_time_unix_ms().abs_diff(wall_clock) < real.as_millis() as u64);
}

#[tokio::test(start_paused = true)]
#[should_panic(expected = "not EveryoneKnown within 1 minutes")]
async fn a_goal_reached_after_its_limit_is_too_late() {
    let mut mesh = Mesh::new(3, Versions::AllNew, false, 0).await;
    // It takes one cycle, which is 66 seconds.
    mesh.minutes_until(Goal::EveryoneKnown, 1.0).await;
}

/// Compares runs with the same seeds. Later by a minute on average is the
/// limit. If twice the standard error is over a minute, the runs can't tell,
/// and a single run never can.
fn compare(what: &str, old: &[f64], new: &[f64]) -> String {
    let differences: Vec<f64> = new.iter().zip(old).map(|(new, old)| new - old).collect();
    let count = differences.len() as f64;
    let mean = differences.iter().sum::<f64>() / count;
    let squares: f64 = differences.iter().map(|it| (it - mean).powi(2)).sum();
    let spread = 2.0 * (squares / (count - 1.0) / count).sqrt();
    let verdict = match mean {
        _ if mean > 1.0 => "WORSE",
        _ if spread <= 1.0 => "passed",
        _ => "UNDECIDED",
    };
    format!("{verdict}: {what}: {mean:.2} +- {spread:.2} minutes, per seed {differences:.2?}")
}

#[test]
fn a_single_seed_decides_nothing() {
    assert!(compare("one seed", &[1.0], &[1.0]).starts_with("UNDECIDED"));
    assert!(compare("two seeds", &[1.0; 2], &[1.0; 2]).starts_with("passed"));
}

#[derive(Clone, Copy)]
struct Run {
    size: usize,
    strict: bool,
    versions: Versions,
    seed: u64,
}

impl Run {
    fn outcome(self) -> Outcome {
        let mut runtime = tokio::runtime::Builder::new_current_thread();
        let runtime = runtime.enable_all().start_paused(true).build().unwrap();
        runtime.block_on(live_through(
            self.size,
            self.versions,
            self.strict,
            long_partition_cycles(self.size),
            self.seed,
        ))
    }
}

/// Runs each of these on one of `threads`. The simulated clocks are per thread.
fn outcomes(runs: &[Run], threads: usize) -> Vec<Outcome> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(BTreeMap::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while let Some((index, run)) = {
                    let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    runs.get(index).map(|run| (index, run))
                } {
                    let started = Instant::now();
                    let outcome = run.outcome();
                    println!(
                        "{} nodes, strict: {}, {:?}, seed {}: {outcome:?}, took {:?}",
                        run.size,
                        run.strict,
                        run.versions,
                        run.seed,
                        started.elapsed()
                    );
                    done.lock().unwrap().insert(index, outcome);
                }
            });
        }
    });
    done.into_inner().unwrap().into_values().collect()
}

/// When a mesh forgets a crash and rejoins depends on who picks whom, so one
/// run proves little. This compares several seeds.
///
/// `MESH_SIM=12x10,60x2 MESH_SIM_THREADS=6 cargo test --release --locked
/// -p mesh-llm-host-runtime --lib a_larger_mesh_does_no_worse -- --ignored --nocapture`
///
/// simulates 12 nodes with 10 seeds and 60 nodes with 2, which is the default.
#[test]
#[ignore = "simulates hours, which takes minutes even in a release build"]
fn a_larger_mesh_does_no_worse_than_one_without_the_index() {
    let meshes = std::env::var("MESH_SIM").unwrap_or_else(|_| "12x10,60x2".into());
    let threads = std::env::var("MESH_SIM_THREADS")
        .map_or(4, |threads| threads.parse::<NonZeroUsize>().unwrap().get());
    let mut failures = Vec::new();
    for mesh in meshes.split(',') {
        let (size, seeds) = mesh.split_once('x').unwrap();
        let (size, seeds): (usize, u64) = (size.parse().unwrap(), seeds.parse().unwrap());
        let mut runs = Vec::new();
        for strict in [false, true] {
            for versions in [Versions::AllOld, Versions::AllNew, Versions::Mixed] {
                runs.extend((0..seeds).map(|seed| Run {
                    size,
                    strict,
                    versions,
                    seed,
                }));
            }
        }
        let outcomes = outcomes(&runs, threads);
        for (outcome, run) in outcomes.iter().zip(&runs) {
            let late = outcome.minutes_from_unblocked_to_rejoined > 3.0;
            if late || outcome.longest_gap >= RELAY_CUTOFF {
                failures.push(format!("{:?}, seed {}: {outcome:?}", run.versions, run.seed));
            }
        }
        for (outcomes, runs) in outcomes
            .chunks(3 * seeds as usize)
            .zip(runs.chunks(3 * seeds as usize))
        {
            failures.extend(compare_versions(outcomes, runs, seeds as usize));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Compares the outcomes of new and mixed meshes with those of old ones, which
/// come first. Returns what isn't as good.
fn compare_versions(outcomes: &[Outcome], runs: &[Run], seeds: usize) -> Vec<String> {
    type Minutes = fn(&Outcome) -> f64;
    let phases: [(&str, Minutes); 4] = [
        ("crash forgotten", |it| it.minutes_until_crash_forgotten),
        ("exit forgotten", |it| it.minutes_until_exit_forgotten),
        ("last declared", |it| {
            let (_, last) = it.declared.expect("the parts give up on each other");
            in_minutes(last.after_cut)
        }),
        ("rejoined", |it| it.minutes_until_rejoined),
    ];
    let mut failures = Vec::new();
    for (phase, minutes) in phases {
        let of = |outcomes: &[Outcome]| outcomes.iter().map(minutes).collect::<Vec<_>>();
        let old = of(&outcomes[..seeds]);
        for start in [seeds, 2 * seeds] {
            let Run {
                size,
                strict,
                versions,
                ..
            } = runs[start];
            let what = format!("{size} nodes, strict: {strict}, {versions:?}, {phase}");
            let result = compare(&what, &old, &of(&outcomes[start..start + seeds]));
            println!("{result}");
            if !result.starts_with("passed") {
                failures.push(result);
            }
        }
    }
    failures
}
