//! Closed-loop layer rebalancing for `--auto-balance` splits.
//!
//! Every token passes through every stage, so over a window each stage does
//! the same logical work and the stage with the most compute-busy time paces
//! the pipeline. A stage's measured rate — the weight bytes it scans divided
//! by its busy time — is the speed the planner balances, which captures what
//! a bandwidth estimate misses (host overheads on the stage-0 node, thermal
//! throttling, other work on the machine).
//!
//! The controller only decides. It proposes a rebalance after a sustained
//! imbalance under real load, then judges the move by the decode throughput
//! that follows, rolling back a move that made things worse. The coordinator
//! owns planning and the drain/re-cut/resume.

use super::coordinator::SplitTopologyGeneration;
use crate::inference::skippy;
use crate::mesh::StageRuntimeStatus;
use skippy_serving::compute_meter::StageComputeSnapshot;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct AutoBalanceControllerConfig {
    /// Shortest window a decision is made on.
    pub(super) min_window: Duration,
    /// Decode throughput below which the split is treated as idle.
    pub(super) min_decode_tokens_per_second: f64,
    /// Busy-share gap between the busiest and least busy stage that counts as
    /// imbalance, in 0..1 of wall time.
    pub(super) imbalance_threshold: f64,
    /// Consecutive imbalanced windows required before proposing a move.
    pub(super) required_windows: u32,
    /// Quiet period after a move is accepted or rolled back.
    pub(super) cooldown: Duration,
    /// Fractional throughput drop, relative to the pre-move baseline, that
    /// rolls a move back. Set above run-to-run noise.
    pub(super) rollback_margin: f64,
}

impl AutoBalanceControllerConfig {
    /// Defaults, with the window and cooldown overridable for experiments via
    /// `MESH_LLM_AUTO_BALANCE_WINDOW_SECS` and `MESH_LLM_AUTO_BALANCE_COOLDOWN_SECS`.
    pub(super) fn from_env() -> Self {
        let secs = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|value| value.trim().parse::<u64>().ok())
                .filter(|secs| *secs > 0)
                .map(Duration::from_secs)
        };
        let defaults = Self::default();
        Self {
            min_window: secs("MESH_LLM_AUTO_BALANCE_WINDOW_SECS").unwrap_or(defaults.min_window),
            cooldown: secs("MESH_LLM_AUTO_BALANCE_COOLDOWN_SECS").unwrap_or(defaults.cooldown),
            ..defaults
        }
    }
}

impl Default for AutoBalanceControllerConfig {
    fn default() -> Self {
        Self {
            min_window: Duration::from_secs(60),
            min_decode_tokens_per_second: 1.0,
            // Sustained runs vary about +/-15% window to window; act only on
            // imbalance and gains well above that.
            imbalance_threshold: 0.20,
            required_windows: 3,
            cooldown: Duration::from_secs(300),
            rollback_margin: 0.10,
        }
    }
}

/// Cumulative counters for one stage at one instant.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct StageBusy {
    layer_start: u32,
    layer_end: u32,
    /// Weight bytes read per decode step, excluding the input lookup table.
    decode_bytes: u64,
    /// Cumulative compute-busy nanoseconds.
    busy_nanos: u64,
}

/// One observation of the running split, stage order preserved.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct AutoBalanceSample {
    at: Instant,
    generation: u64,
    stages: Vec<StageBusy>,
    /// Cumulative decode tokens produced by the split.
    decode_tokens: u64,
}

/// Only exact layer weights identify where the lookup table was charged.
/// Keep the projection on the final stage, including for tied embeddings.
pub(super) fn input_lookup_bytes(package: &skippy::SkippyPackageIdentity) -> u64 {
    let weights = &package.layer_weight_bytes;
    if weights.len() < 2 || weights.len() != package.layer_count as usize || weights.contains(&0) {
        return 0;
    }
    let lookup = skippy_api::package::input_lookup_bytes(package);
    if lookup <= weights[0] { lookup } else { 0 }
}

impl AutoBalanceSample {
    /// Every remote counter must come from this refresh of the active cut.
    pub(super) fn capture(
        active: &SplitTopologyGeneration,
        stage0: StageComputeSnapshot,
        observed: &[StageRuntimeStatus],
        input_lookup_bytes: u64,
    ) -> Option<Self> {
        let mut stages = active.stages.iter().collect::<Vec<_>>();
        stages.sort_by_key(|stage| stage.stage_index);
        let mut busy = Vec::with_capacity(stages.len());
        for stage in stages {
            let (busy_nanos, decode_bytes) = if stage.stage_index == 0 {
                (
                    stage0.busy_nanos,
                    stage.parameter_bytes.checked_sub(input_lookup_bytes)?,
                )
            } else {
                let status = observed.iter().find(|status| {
                    status.state == skippy::StageRuntimeState::Ready
                        && status.topology_id == active.topology_id
                        && status.run_id == active.run_id
                        && status.shutdown_generation == active.generation
                        && status.node_id == Some(stage.node_id)
                        && status.stage_id == stage.stage_id
                        && status.stage_index == stage.stage_index
                        && status.layer_start == stage.layer_start
                        && status.layer_end == stage.layer_end
                })?;
                (status.compute_busy_nanos, stage.parameter_bytes)
            };
            busy.push(StageBusy {
                layer_start: stage.layer_start,
                layer_end: stage.layer_end,
                decode_bytes,
                busy_nanos,
            });
        }
        Some(Self {
            at: Instant::now(),
            generation: active.generation,
            stages: busy,
            decode_tokens: stage0.decode_tokens,
        })
    }
}

/// What the measured window says about the split.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct WindowMeasurement {
    pub(super) seconds: f64,
    pub(super) decode_tokens_per_second: f64,
    /// Busy share of wall time per stage.
    pub(super) utilization: Vec<f64>,
    /// Measured decode rate per stage in weight bytes per busy second.
    pub(super) bytes_per_second: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum AutoBalanceDecision {
    /// Keep sampling; `why` is for logs.
    Hold { why: &'static str },
    /// Re-plan layer boundaries with these measured per-stage rates.
    Rebalance { measurement: WindowMeasurement },
    /// The last move held up; keep it.
    Accept { baseline: f64, observed: f64 },
    /// The last move cost throughput; restore these boundaries.
    Rollback {
        boundaries: Vec<(u32, u32)>,
        baseline: f64,
        observed: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
struct Trial {
    generation: u64,
    baseline_tokens_per_second: f64,
    previous_boundaries: Vec<(u32, u32)>,
    /// Windows skipped because the load was too low to judge the move.
    deferred_windows: u32,
}

/// A trial window must reach this fraction of the baseline decode rate to be
/// judged; below it the window is mostly idle and the verdict would measure
/// the idle share, not the move.
const TRIAL_JUDGE_LOAD_FRACTION: f64 = 0.5;

/// Judge the trial anyway after this many partial-load windows, so a move
/// cannot sit unjudged forever under a permanently reduced load.
const TRIAL_MAX_DEFERRED_WINDOWS: u32 = 3;

/// A slow serial request can occupy several stages in succession without
/// any single one computing for half the window. Count the work across
/// the pipeline, but never judge a window containing only prefill.
fn busy_trial_window(measurement: &WindowMeasurement) -> bool {
    measurement.decode_tokens_per_second > 0.0 && measurement.utilization.iter().sum::<f64>() >= 0.5
}

#[derive(Debug)]
pub(super) struct AutoBalanceController {
    config: AutoBalanceControllerConfig,
    last: Option<AutoBalanceSample>,
    /// The bottleneck stage and the number of consecutive windows it paced.
    imbalance: Option<(usize, u32)>,
    cooldown_until: Option<Instant>,
    trial: Option<Trial>,
}

impl AutoBalanceController {
    pub(super) fn new(config: AutoBalanceControllerConfig) -> Self {
        Self {
            config,
            last: None,
            imbalance: None,
            cooldown_until: None,
            trial: None,
        }
    }

    /// Require two fresh endpoints before measuring again. A missing sample
    /// alone says nothing about the success of a pending trial.
    pub(super) fn note_sample_gap(&mut self) {
        self.last = None;
        self.imbalance = None;
    }

    /// Feed the latest cumulative counters and get a decision.
    pub(super) fn observe(&mut self, sample: AutoBalanceSample) -> AutoBalanceDecision {
        // A peer can disappear between cutover and the first sample. Bind
        // rollback to the generation that actually received the move, even
        // when its replacement happens to have identical layer boundaries.
        let superseded = self.trial.as_ref().is_some_and(|trial| {
            trial.generation != sample.generation
                || trial.previous_boundaries.len() != sample.stages.len()
        });
        if superseded
            || self
                .last
                .as_ref()
                .is_some_and(|last| !same_shape(last, &sample))
        {
            self.last = Some(sample);
            self.trial = None;
            self.imbalance = None;
            return AutoBalanceDecision::Hold {
                why: "topology changed; new window",
            };
        }
        let Some(last) = self.last.as_ref() else {
            self.last = Some(sample);
            return AutoBalanceDecision::Hold {
                why: "first sample",
            };
        };
        let elapsed = sample.at.saturating_duration_since(last.at);
        if elapsed < self.config.min_window {
            return AutoBalanceDecision::Hold {
                why: "window not yet full",
            };
        }
        let measurement = measure(last, &sample, elapsed);
        // A lookup-only first stage has no streamed weights to time. Its
        // token throughput can still judge a move, but cannot price a new cut.
        let lookup_only_trial = self.trial.is_some()
            && sample
                .stages
                .first()
                .is_some_and(|stage| stage.decode_bytes == 0);
        let at = sample.at;
        self.last = Some(sample);

        if measurement.decode_tokens_per_second < self.config.min_decode_tokens_per_second
            && !(self.trial.is_some() && busy_trial_window(&measurement))
        {
            self.imbalance = None;
            return AutoBalanceDecision::Hold { why: "idle" };
        }
        if measurement.utilization.contains(&0.0) {
            self.imbalance = None;
            return AutoBalanceDecision::Hold {
                why: "a stage reported no busy time",
            };
        }
        let rates = &measurement.bytes_per_second[usize::from(lookup_only_trial)..];
        if rates.contains(&0) {
            self.imbalance = None;
            return AutoBalanceDecision::Hold {
                why: "a stage has no measured weight rate",
            };
        }

        if let Some(trial) = self.trial.as_mut() {
            let observed = measurement.decode_tokens_per_second;
            let judge_floor = trial.baseline_tokens_per_second * TRIAL_JUDGE_LOAD_FRACTION;
            if observed < judge_floor && trial.deferred_windows < TRIAL_MAX_DEFERRED_WINDOWS {
                // A partially loaded window measures the idle share, not the
                // move: a 21 tok/s baseline judged over 30s idle + 30s busy
                // reads ~10.5 and would roll back a move whose steady state
                // is better. Defer to the next full window.
                trial.deferred_windows += 1;
                return AutoBalanceDecision::Hold {
                    why: "trial window partially loaded; deferring judgment",
                };
            }
            self.imbalance = None;
            let baseline = trial.baseline_tokens_per_second;
            if observed < baseline * (1.0 - self.config.rollback_margin) {
                // The coordinator only calls note_rolled_back after a successful
                // cutover. A failed attempt leaves the trial open for reassessment.
                return AutoBalanceDecision::Rollback {
                    boundaries: trial.previous_boundaries.clone(),
                    baseline,
                    observed,
                };
            }
            self.trial = None;
            self.cooldown_until = Some(at + self.config.cooldown);
            return AutoBalanceDecision::Accept { baseline, observed };
        }

        if self.cooldown_until.is_some_and(|until| at < until) {
            return AutoBalanceDecision::Hold {
                why: "cooling down after a move",
            };
        }
        let Some(bottleneck) =
            imbalanced_stage(&measurement.utilization, self.config.imbalance_threshold)
        else {
            self.imbalance = None;
            return AutoBalanceDecision::Hold { why: "balanced" };
        };
        let windows = match self.imbalance {
            Some((stage, count)) if stage == bottleneck => count + 1,
            _ => 1,
        };
        if windows < self.config.required_windows {
            self.imbalance = Some((bottleneck, windows));
            return AutoBalanceDecision::Hold {
                why: "imbalance not yet sustained",
            };
        }
        self.imbalance = None;
        AutoBalanceDecision::Rebalance { measurement }
    }

    /// The coordinator applied a move proposed by `Rebalance`. The next full
    /// window is judged against `baseline` and may roll back to `previous`.
    pub(super) fn note_moved(&mut self, generation: u64, baseline: f64, previous: Vec<(u32, u32)>) {
        self.trial = Some(Trial {
            generation,
            baseline_tokens_per_second: baseline,
            previous_boundaries: previous,
            deferred_windows: 0,
        });
        self.last = None;
    }

    /// The coordinator declined or failed to apply a proposed move.
    pub(super) fn note_not_moved(&mut self, at: Instant) {
        self.cooldown_until = Some(at + self.config.cooldown);
    }

    /// A rollback was applied; wait out the cooldown before trying again.
    pub(super) fn note_rolled_back(&mut self, at: Instant) {
        self.trial = None;
        self.last = None;
        self.cooldown_until = Some(at + self.config.cooldown);
    }
}

fn same_shape(left: &AutoBalanceSample, right: &AutoBalanceSample) -> bool {
    left.generation == right.generation
        && left.stages.len() == right.stages.len()
        && left
            .stages
            .iter()
            .zip(&right.stages)
            .all(|(a, b)| a.layer_start == b.layer_start && a.layer_end == b.layer_end)
        && right.decode_tokens >= left.decode_tokens
        && left
            .stages
            .iter()
            .zip(&right.stages)
            .all(|(a, b)| b.busy_nanos >= a.busy_nanos)
}

fn measure(
    last: &AutoBalanceSample,
    now: &AutoBalanceSample,
    elapsed: Duration,
) -> WindowMeasurement {
    let seconds = elapsed.as_secs_f64().max(f64::MIN_POSITIVE);
    let tokens = now.decode_tokens - last.decode_tokens;
    let decode_tokens_per_second = tokens as f64 / seconds;
    let (utilization, bytes_per_second) = last
        .stages
        .iter()
        .zip(&now.stages)
        .map(|(before, after)| {
            let busy = after.busy_nanos - before.busy_nanos;
            let utilization = busy as f64 / 1e9 / seconds;
            let rate = if busy == 0 {
                0
            } else {
                ((u128::from(after.decode_bytes) * u128::from(tokens))
                    .saturating_mul(1_000_000_000)
                    / u128::from(busy))
                .min(u128::from(u64::MAX)) as u64
            };
            (utilization, rate)
        })
        .unzip();
    WindowMeasurement {
        seconds,
        decode_tokens_per_second,
        utilization,
        bytes_per_second,
    }
}

fn imbalanced_stage(utilization: &[f64], threshold: f64) -> Option<usize> {
    let (index, &max) = utilization
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))?;
    let min = utilization.iter().copied().reduce(f64::min)?;
    (max - min >= threshold).then_some(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAYER_BYTES: u64 = 130_000_000;

    fn config() -> AutoBalanceControllerConfig {
        AutoBalanceControllerConfig {
            min_window: Duration::from_secs(60),
            cooldown: Duration::from_secs(300),
            imbalance_threshold: 0.15,
            required_windows: 2,
            ..AutoBalanceControllerConfig::default()
        }
    }

    /// Two stages; `busy_share` is each stage's busy fraction of wall time.
    fn sample(
        at: Instant,
        cut: u32,
        seconds_elapsed: u64,
        busy_share: (f64, f64),
        tokens_per_second: f64,
    ) -> AutoBalanceSample {
        let nanos = |share: f64| (share * seconds_elapsed as f64 * 1e9) as u64;
        AutoBalanceSample {
            at,
            generation: 1,
            stages: vec![
                StageBusy {
                    layer_start: 0,
                    layer_end: cut,
                    decode_bytes: u64::from(cut) * LAYER_BYTES,
                    busy_nanos: nanos(busy_share.0),
                },
                StageBusy {
                    layer_start: cut,
                    layer_end: 36,
                    decode_bytes: u64::from(36 - cut) * LAYER_BYTES,
                    busy_nanos: nanos(busy_share.1),
                },
            ],
            decode_tokens: (tokens_per_second * seconds_elapsed as f64) as u64,
        }
    }

    #[test]
    fn capture_requires_a_current_worker_and_measures_only_scanned_weights() {
        use super::super::test_support::{runtime_status_for_stage, stage};
        let unit = 1_000_000;
        let mut input = stage(1, 0, 0, 1);
        input.parameter_bytes += 6 * unit;
        let active = SplitTopologyGeneration::new(
            "topology".into(),
            "run".into(),
            3,
            vec![],
            vec![input, stage(2, 1, 1, 7)],
        );
        let mut worker =
            runtime_status_for_stage(&active, &active.stages[1], skippy::StageRuntimeState::Ready);
        let capture = |seconds: u64, replies: &[StageRuntimeStatus]| {
            let meter = StageComputeSnapshot {
                busy_nanos: seconds * 1_000_000_000,
                decode_tokens: seconds * 3,
                ..Default::default()
            };
            AutoBalanceSample::capture(&active, meter, replies, 6 * unit)
        };
        let before = capture(0, std::slice::from_ref(&worker)).unwrap();
        worker.compute_busy_nanos = 6_000_000_000;
        let after = capture(4, std::slice::from_ref(&worker)).unwrap();
        let measured = measure(&before, &after, Duration::from_secs(10));
        assert_eq!(measured.bytes_per_second, [3 * unit, 12 * unit]);
        assert_eq!(active.stages[0].parameter_bytes, 7 * unit);

        // The health cache can still say Ready when this tick timed out.
        assert!(capture(4, &[]).is_none());
        worker.shutdown_generation -= 1;
        assert!(capture(4, std::slice::from_ref(&worker)).is_none());
        worker.shutdown_generation += 1;
        worker.node_id = Some(active.stages[0].node_id);
        assert!(capture(4, std::slice::from_ref(&worker)).is_none());
        worker.node_id = Some(active.stages[1].node_id);
        worker.state = skippy::StageRuntimeState::Stopped;
        assert!(capture(4, &[worker]).is_none());
    }

    #[test]
    fn a_single_layer_keeps_its_tied_output_projection() {
        let dir = tempfile::tempdir().unwrap();
        skippy::write_test_package_v2_fixture_with_layers(
            dir.path(),
            "fixture/tied",
            &[
                ("input", "shared/input.gguf", "token_embd.weight"),
                ("layer-0", "layers/layer-000.gguf", "blk.0.attn_norm.weight"),
            ],
            1,
            0,
        )
        .unwrap();
        let package = skippy_api::package::identity_from_package_v2(dir.path(), None).unwrap();
        assert_eq!(package.layer_weight_bytes, [8]);
        assert_eq!(skippy_api::package::input_lookup_bytes(&package), 4);
        assert_eq!(input_lookup_bytes(&package), 0);
    }

    #[test]
    fn lookup_only_layer_keeps_its_memory_but_contributes_no_scanned_bytes() {
        use super::super::test_support::{runtime_status_for_stage, stage};
        let dir = tempfile::tempdir().unwrap();
        skippy::write_test_package_v2_fixture(
            dir.path(),
            "fixture/lookup",
            &[
                ("input", "shared/input.gguf", "token_embd.weight"),
                ("layer-0", "layers/layer-000.gguf", "blk.0.attn_norm.weight"),
                ("layer-1", "layers/layer-001.gguf", "blk.1.attn_norm.weight"),
            ],
        )
        .unwrap();
        let mut package = skippy_api::package::identity_from_package_v2(dir.path(), None).unwrap();
        // The fixture stores four bytes per tensor. Vary the first layer's
        // resident budget independently of the embedding in the catalog.
        assert_eq!(input_lookup_bytes(&package), 4);
        package.layer_weight_bytes = vec![4];
        assert_eq!(input_lookup_bytes(&package), 0);
        package.layer_weight_bytes = vec![3, 8];
        assert_eq!(input_lookup_bytes(&package), 0);
        package.layer_weight_bytes = vec![4, 8];
        let lookup = input_lookup_bytes(&package);
        assert_eq!(lookup, 4);
        let mut stages = vec![stage(1, 0, 0, 1), stage(2, 1, 1, 2)];
        for (stage, bytes) in stages.iter_mut().zip(&package.layer_weight_bytes) {
            stage.parameter_bytes = *bytes;
        }
        let active =
            SplitTopologyGeneration::new("topology".into(), "run".into(), 3, vec![], stages);
        let worker =
            runtime_status_for_stage(&active, &active.stages[1], skippy::StageRuntimeState::Ready);
        let captured =
            AutoBalanceSample::capture(&active, Default::default(), &[worker], lookup).unwrap();
        assert_eq!(active.stages[0].parameter_bytes, 4);
        assert_eq!(captured.stages[0].decode_bytes, 0);
        assert_eq!(
            captured.stages[1].decode_bytes,
            active.stages[1].parameter_bytes
        );
    }

    #[test]
    fn lookup_only_stage_can_finish_a_trial_without_supplying_a_planning_rate() {
        let start = Instant::now();
        let window = |seconds, busy, tps| {
            let mut reading = sample(start + Duration::from_secs(seconds), 1, seconds, busy, tps);
            reading.stages[0].decode_bytes = 0;
            reading
        };
        let mut controller = AutoBalanceController::new(config());
        controller.observe(window(0, (0.0, 0.0), 0.0));
        for seconds in [60, 120] {
            assert_eq!(
                controller.observe(window(seconds, (0.2, 0.9), 12.0)),
                AutoBalanceDecision::Hold {
                    why: "a stage has no measured weight rate"
                }
            );
        }

        let judge = |tps| {
            let mut controller = AutoBalanceController::new(config());
            controller.note_moved(1, 21.0, vec![(0, 18), (18, 36)]);
            controller.observe(window(0, (0.0, 0.0), 0.0));
            assert_eq!(
                controller.observe(window(60, (0.2, 0.0), tps)),
                AutoBalanceDecision::Hold {
                    why: "a stage reported no busy time"
                }
            );
            controller.observe(window(120, (0.2, 0.4), tps))
        };
        assert_eq!(
            judge(12.0),
            AutoBalanceDecision::Rollback {
                boundaries: vec![(0, 18), (18, 36)],
                baseline: 21.0,
                observed: 12.0,
            }
        );
        assert_eq!(
            judge(31.0),
            AutoBalanceDecision::Accept {
                baseline: 21.0,
                observed: 31.0
            }
        );
    }

    #[test]
    fn a_gap_discards_the_window_and_the_imbalance_streak() {
        let start = Instant::now();
        let mut controller = AutoBalanceController::new(config());
        let next = |seconds| {
            sample(
                start + Duration::from_secs(seconds),
                18,
                seconds,
                (0.90, 0.30),
                15.0,
            )
        };
        controller.observe(next(0));
        controller.observe(next(60));
        controller.note_sample_gap();
        assert_eq!(
            controller.observe(next(180)),
            AutoBalanceDecision::Hold {
                why: "first sample"
            }
        );
        assert!(matches!(
            controller.observe(next(240)),
            AutoBalanceDecision::Hold { .. }
        ));
        assert!(matches!(
            controller.observe(next(300)),
            AutoBalanceDecision::Rebalance { .. }
        ));
    }

    #[test]
    fn alternating_bottlenecks_do_not_count_as_sustained_imbalance() {
        let start = Instant::now();
        let mut controller = AutoBalanceController::new(config());
        let at = |s| start + Duration::from_secs(s);
        controller.observe(sample(start, 18, 0, (0.0, 0.0), 0.0));
        // The first window is 90%/30%, the second and third 30%/90%.
        controller.observe(sample(at(60), 18, 60, (0.90, 0.30), 15.0));
        assert_eq!(
            controller.observe(sample(at(120), 18, 120, (0.60, 0.60), 15.0)),
            AutoBalanceDecision::Hold {
                why: "imbalance not yet sustained"
            },
        );
        assert!(matches!(
            controller.observe(sample(at(180), 18, 180, (0.50, 0.70), 15.0)),
            AutoBalanceDecision::Rebalance { .. },
        ));
    }

    #[test]
    fn sustained_imbalance_proposes_a_rebalance_with_measured_rates() {
        // The 18/18 profile: stage 0 (M1) 93% busy, stage 1 (M4) 51% busy.
        let t0 = Instant::now();
        let mut controller = AutoBalanceController::new(config());
        let at = |s| t0 + Duration::from_secs(s);
        assert!(matches!(
            controller.observe(sample(at(0), 18, 0, (0.93, 0.51), 21.0)),
            AutoBalanceDecision::Hold { .. }
        ));
        assert!(matches!(
            controller.observe(sample(at(60), 18, 60, (0.93, 0.51), 21.0)),
            AutoBalanceDecision::Hold {
                why: "imbalance not yet sustained"
            }
        ));
        let AutoBalanceDecision::Rebalance { measurement } =
            controller.observe(sample(at(120), 18, 120, (0.93, 0.51), 21.0))
        else {
            panic!("expected a rebalance after two imbalanced windows");
        };
        // Same weight on both stages, so the rate ratio is the busy ratio.
        let ratio = measurement.bytes_per_second[1] as f64 / measurement.bytes_per_second[0] as f64;
        assert!((ratio - 0.93 / 0.51).abs() < 0.01, "{ratio}");
        assert!((measurement.decode_tokens_per_second - 21.0).abs() < 0.5);
    }

    #[test]
    fn balanced_or_idle_splits_hold() {
        let t0 = Instant::now();
        let mut controller = AutoBalanceController::new(config());
        controller.observe(sample(t0, 12, 0, (0.0, 0.0), 0.0));
        assert_eq!(
            controller.observe(sample(
                t0 + Duration::from_secs(60),
                12,
                60,
                (0.90, 0.85),
                30.0
            )),
            AutoBalanceDecision::Hold { why: "balanced" }
        );
        assert_eq!(
            controller.observe(sample(
                t0 + Duration::from_secs(120),
                12,
                120,
                (0.90, 0.85),
                15.0 * 0.0
            )),
            AutoBalanceDecision::Hold {
                why: "topology changed; new window"
            },
            "counters going backwards restart the window"
        );
        let mut idle = AutoBalanceController::new(config());
        idle.observe(sample(t0, 12, 0, (0.0, 0.0), 0.0));
        assert_eq!(
            idle.observe(sample(
                t0 + Duration::from_secs(60),
                12,
                60,
                (0.01, 0.30),
                0.2
            )),
            AutoBalanceDecision::Hold { why: "idle" }
        );
    }

    #[test]
    fn a_move_that_holds_is_accepted_and_one_that_hurts_rolls_back() {
        let t0 = Instant::now();
        let at = |s| t0 + Duration::from_secs(s);

        let mut good = AutoBalanceController::new(config());
        good.note_moved(1, 21.0, vec![(0, 18), (18, 36)]);
        good.observe(sample(at(0), 12, 0, (0.0, 0.0), 0.0));
        assert!(matches!(
            good.observe(sample(at(60), 12, 60, (0.88, 0.86), 31.0)),
            AutoBalanceDecision::Accept { .. }
        ));
        assert_eq!(
            good.observe(sample(at(120), 12, 120, (0.95, 0.60), 31.0)),
            AutoBalanceDecision::Hold {
                why: "cooling down after a move"
            }
        );

        let mut bad = AutoBalanceController::new(config());
        bad.note_moved(1, 21.0, vec![(0, 18), (18, 36)]);
        bad.observe(sample(at(0), 30, 0, (0.0, 0.0), 0.0));
        assert_eq!(
            bad.observe(sample(at(60), 30, 60, (0.99, 0.10), 12.0)),
            AutoBalanceDecision::Rollback {
                boundaries: vec![(0, 18), (18, 36)],
                baseline: 21.0,
                observed: 12.0,
            }
        );
    }

    #[test]
    fn failed_rollback_is_retried_until_the_coordinator_confirms_cutover() {
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        let mut controller = AutoBalanceController::new(config());
        let previous = vec![(0, 18), (18, 36)];
        controller.note_moved(1, 21.0, previous.clone());
        controller.observe(sample(start, 30, 0, (0.0, 0.0), 0.0));
        for seconds in [60, 300] {
            if seconds == 300 {
                // A failed drain consumed three whole windows. Resume
                // admission and sample afresh before attempting another.
                controller.note_sample_gap();
                assert_eq!(
                    controller.observe(sample(at(240), 30, 240, (0.99, 0.10), 12.0)),
                    AutoBalanceDecision::Hold {
                        why: "first sample"
                    }
                );
            }
            assert_eq!(
                controller.observe(sample(at(seconds), 30, seconds, (0.99, 0.10), 12.0)),
                AutoBalanceDecision::Rollback {
                    boundaries: previous.clone(),
                    baseline: 21.0,
                    observed: 12.0,
                }
            );
        }
        controller.note_rolled_back(at(300));
        controller.observe(sample(at(300), 18, 0, (0.0, 0.0), 0.0));
        assert_eq!(
            controller.observe(sample(at(360), 18, 60, (0.99, 0.10), 12.0)),
            AutoBalanceDecision::Hold {
                why: "cooling down after a move"
            }
        );
    }

    #[test]
    fn a_short_window_waits() {
        let t0 = Instant::now();
        let mut controller = AutoBalanceController::new(config());
        controller.observe(sample(t0, 18, 0, (0.0, 0.0), 0.0));
        assert_eq!(
            controller.observe(sample(
                t0 + Duration::from_secs(30),
                18,
                30,
                (0.93, 0.51),
                21.0
            )),
            AutoBalanceDecision::Hold {
                why: "window not yet full"
            }
        );
    }

    #[test]
    fn a_busy_trial_below_the_idle_threshold_still_rolls_back() {
        let start = Instant::now();
        let mut controller = AutoBalanceController::new(config());
        let previous = vec![(0, 18), (18, 36)];
        controller.note_moved(1, 1.6, previous.clone());
        controller.observe(sample(start, 30, 0, (0.0, 0.0), 0.0));
        // Neither prefill alone nor a trickle of work is evidence of a
        // sustained slowdown. Neither should consume a trial deferral.
        let mut window = sample(start + Duration::from_secs(60), 30, 60, (0.98, 0.30), 0.0);
        assert_eq!(
            controller.observe(window.clone()),
            AutoBalanceDecision::Hold { why: "idle" }
        );
        window.at += Duration::from_secs(60);
        window.decode_tokens += 42;
        for stage in &mut window.stages {
            stage.busy_nanos += 1_000_000_000;
        }
        assert_eq!(
            controller.observe(window.clone()),
            AutoBalanceDecision::Hold { why: "idle" }
        );
        for elapsed in 0..=TRIAL_MAX_DEFERRED_WINDOWS {
            window.at += Duration::from_secs(60);
            window.decode_tokens += 42;
            // Serial work across two 45% busy stages is still active.
            for stage in &mut window.stages {
                stage.busy_nanos += 27_000_000_000;
            }
            let expected = if elapsed < TRIAL_MAX_DEFERRED_WINDOWS {
                AutoBalanceDecision::Hold {
                    why: "trial window partially loaded; deferring judgment",
                }
            } else {
                AutoBalanceDecision::Rollback {
                    boundaries: previous.clone(),
                    baseline: 1.6,
                    observed: 0.7,
                }
            };
            assert_eq!(controller.observe(window.clone()), expected);
        }
    }

    #[test]
    fn a_partially_loaded_trial_window_defers_judgment() {
        let t0 = Instant::now();
        let at = |s| t0 + Duration::from_secs(s);
        let mut controller = AutoBalanceController::new(config());
        controller.note_moved(1, 21.0, vec![(0, 18), (18, 36)]);
        controller.observe(sample(at(0), 12, 0, (0.0, 0.0), 0.0));
        // Half the window idle: the 21 tok/s baseline judged over 30s idle
        // plus 30s busy reads ~9 tok/s and must not roll back the move.
        assert_eq!(
            controller.observe(sample(at(60), 12, 60, (0.90, 0.30), 9.0)),
            AutoBalanceDecision::Hold {
                why: "trial window partially loaded; deferring judgment"
            }
        );
        // The next window at full load judges the move on its merits.
        assert!(matches!(
            controller.observe(sample(at(120), 12, 120, (0.90, 0.30), 31.0)),
            AutoBalanceDecision::Accept { .. }
        ));
    }

    #[test]
    fn replacement_before_first_sample_never_rolls_back_the_old_generation() {
        let start = Instant::now();
        for previous in [vec![(0, 12), (12, 24), (24, 36)], vec![(0, 18), (18, 36)]] {
            let mut controller = AutoBalanceController::new(config());
            controller.note_moved(1, 21.0, previous);
            let replacement = |seconds| AutoBalanceSample {
                generation: 2,
                ..sample(
                    start + Duration::from_secs(seconds),
                    24,
                    seconds,
                    (0.90, 0.30),
                    12.0,
                )
            };
            controller.observe(replacement(0));
            assert_eq!(
                controller.observe(replacement(60)),
                AutoBalanceDecision::Hold {
                    why: "imbalance not yet sustained"
                }
            );
            assert!(matches!(
                controller.observe(replacement(120)),
                AutoBalanceDecision::Rebalance { .. }
            ));
        }
    }

    #[test]
    fn identical_boundaries_do_not_share_a_window_across_generations() {
        let start = Instant::now();
        let mut controller = AutoBalanceController::new(config());
        controller.observe(sample(start, 24, 0, (0.0, 0.0), 0.0));
        let mut next = sample(start + Duration::from_secs(60), 24, 60, (0.90, 0.30), 12.0);
        next.generation += 1;
        assert_eq!(
            controller.observe(next),
            AutoBalanceDecision::Hold {
                why: "topology changed; new window"
            }
        );
    }

    #[test]
    fn a_topology_change_mid_trial_cancels_the_trial() {
        let t0 = Instant::now();
        let at = |s| t0 + Duration::from_secs(s);
        let mut controller = AutoBalanceController::new(config());
        controller.note_moved(1, 21.0, vec![(0, 18), (18, 36)]);
        // First post-move sample starts the trial window on the new shape.
        controller.observe(sample(at(0), 30, 0, (0.0, 0.0), 0.0));
        // An unrelated replan changes the topology while the trial is open.
        assert_eq!(
            controller.observe(sample(at(60), 24, 60, (0.90, 0.30), 4.0)),
            AutoBalanceDecision::Hold {
                why: "topology changed; new window"
            }
        );
        // The next window is judged on the new generation, not against the
        // cancelled trial: a poor measurement must not roll back to the old
        // boundaries of a move that no longer exists.
        assert_eq!(
            controller.observe(sample(at(120), 24, 120, (0.90, 0.30), 5.0)),
            AutoBalanceDecision::Hold {
                why: "imbalance not yet sustained"
            }
        );
    }
}
