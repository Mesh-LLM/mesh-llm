//! Bounded in-memory routing outcome and local routing pressure metrics for
//! operator/API surfaces.

use serde::Serialize;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg(test)]
use mesh_llm_membership::advertised_throughput::MAX_ADVERTISED_MODEL_NAME_BYTES;

pub(crate) use mesh_llm_membership::advertised_throughput::{
    MAX_ADVERTISED_MODEL_THROUGHPUT_HINTS, MAX_ADVERTISED_THROUGHPUT_SAMPLES,
    MAX_ADVERTISED_TPS_MILLI, ModelThroughputHint, PrefillMeasurement, THROUGHPUT_SCALE_MILLI,
    ThroughputMeasurement, ThroughputMeasurementKind, sanitize_model_throughput_hints,
};

#[path = "metrics/throughput_window.rs"]
mod throughput_window;
use throughput_window::{RecentThroughput, ThroughputWindow};

const METRICS_TTL: Duration = Duration::from_secs(60 * 60);
const MAX_TRACKED_MODELS: usize = 128;
const MAX_TARGETS_PER_MODEL: usize = 16;
const DEFAULT_MODEL_SHARDS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MetricLayer {
    Runtime,
    Information,
    Strategy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MetricScope {
    LocalOnly,
    PeerAdvertised,
    MeshDerived,
}

const METRIC_LAYER_VOCAB: [MetricLayer; 3] = [
    MetricLayer::Runtime,
    MetricLayer::Information,
    MetricLayer::Strategy,
];
const METRIC_SCOPE_VOCAB: [MetricScope; 3] = [
    MetricScope::LocalOnly,
    MetricScope::PeerAdvertised,
    MetricScope::MeshDerived,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MetricGroupMetadata {
    pub(crate) name: &'static str,
    pub(crate) layer: MetricLayer,
    pub(crate) scope: MetricScope,
    pub(crate) api_surface: &'static str,
    pub(crate) description: &'static str,
}

pub(crate) const ROUTING_METRIC_GROUPS: [MetricGroupMetadata; 5] = [
    MetricGroupMetadata {
        name: "routing_metrics",
        layer: MetricLayer::Information,
        scope: MetricScope::LocalOnly,
        api_surface: "/api/status",
        description: "Current-node routing outcome summary for operator/API inspection.",
    },
    MetricGroupMetadata {
        name: "routing_metrics.local_node",
        layer: MetricLayer::Runtime,
        scope: MetricScope::LocalOnly,
        api_surface: "/api/status",
        description: "Current-node routing pressure and lightweight utilization proxies.",
    },
    MetricGroupMetadata {
        name: "routing_metrics.pressure",
        layer: MetricLayer::Information,
        scope: MetricScope::LocalOnly,
        api_surface: "/api/status",
        description: "Current-node service mix summary for locally fronted traffic.",
    },
    MetricGroupMetadata {
        name: "mesh_models[].routing_metrics",
        layer: MetricLayer::Information,
        scope: MetricScope::LocalOnly,
        api_surface: "/api/models",
        description: "Per-model routing outcome summary observed on the current node.",
    },
    MetricGroupMetadata {
        name: "mesh_models[].routing_metrics.targets[]",
        layer: MetricLayer::Runtime,
        scope: MetricScope::LocalOnly,
        api_surface: "/api/models",
        description: "Per-target routing outcome memory observed on the current node.",
    },
];

fn metric_group(name: &str) -> &'static MetricGroupMetadata {
    ROUTING_METRIC_GROUPS
        .iter()
        .find(|group| group.name == name)
        .expect("routing metric group metadata must stay in sync with exported API groups")
}

fn metric_vocabulary_is_complete() -> bool {
    METRIC_LAYER_VOCAB.len() == 3 && METRIC_SCOPE_VOCAB.len() == 3
}

/// Local-only current-node routing outcome summary exposed on `/api/status`.
///
/// These counters are measured on the current node only and do not represent a
/// mesh-wide aggregate.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct RoutingMetricsStatusSnapshot {
    pub request_count: u64,
    pub successful_requests: u64,
    pub success_rate: f64,
    pub retry_count: u64,
    pub failover_count: u64,
    /// Requests whose committed stream was finished by another target.
    pub resumed_requests: u64,
    pub attempt_timeout_count: u64,
    pub attempt_unavailable_count: u64,
    pub attempt_context_overflow_count: u64,
    pub attempt_reject_count: u64,
    pub avg_queue_wait_ms: f64,
    pub avg_attempt_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub avg_tokens_per_second: Option<f64>,
    pub completion_tokens_observed: u64,
    pub throughput_samples: u64,
    /// Current-node routing pressure and lightweight utilization proxies.
    pub local_node: LocalNodePressureSnapshot,
    /// Current-node service mix for requests fronted by this node.
    pub pressure: RoutingPressureSnapshot,
}

impl Default for RoutingMetricsStatusSnapshot {
    fn default() -> Self {
        Self {
            request_count: 0,
            successful_requests: 0,
            success_rate: 0.0,
            retry_count: 0,
            failover_count: 0,
            resumed_requests: 0,
            attempt_timeout_count: 0,
            attempt_unavailable_count: 0,
            attempt_context_overflow_count: 0,
            attempt_reject_count: 0,
            avg_queue_wait_ms: 0.0,
            avg_attempt_ms: 0.0,
            avg_tokens_per_second: None,
            completion_tokens_observed: 0,
            throughput_samples: 0,
            local_node: LocalNodePressureSnapshot::default(),
            pressure: RoutingPressureSnapshot::default(),
        }
    }
}

/// Current-node routing pressure and lightweight utilization proxies.
///
/// These values are measured locally and intentionally avoid claiming to be a
/// complete node utilization model.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct LocalNodePressureSnapshot {
    pub current_inflight_requests: u64,
    pub peak_inflight_requests: u64,
    pub local_attempt_count: u64,
    pub remote_attempt_count: u64,
    pub endpoint_attempt_count: u64,
    pub avg_queue_wait_ms: f64,
    pub avg_attempt_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub avg_tokens_per_second: Option<f64>,
    pub completion_tokens_observed: u64,
    pub throughput_samples: u64,
}

/// Current-node service mix summary for requests fronted by this node.
///
/// These shares are derived from local routing outcomes and are not mesh-wide
/// demand or serving totals.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct RoutingPressureSnapshot {
    pub fronted_request_count: u64,
    pub locally_served_request_count: u64,
    pub remotely_served_request_count: u64,
    pub endpoint_request_count: u64,
    pub local_service_share: f64,
    pub remote_service_share: f64,
    pub endpoint_service_share: f64,
}

/// Local-only per-model routing outcome summary exposed on `/api/models`.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct ModelRoutingMetricsSnapshot {
    pub request_count: u64,
    pub successful_requests: u64,
    pub success_rate: f64,
    pub retry_count: u64,
    pub failover_count: u64,
    /// Requests whose committed stream was finished by another target.
    pub resumed_requests: u64,
    pub attempt_timeout_count: u64,
    pub attempt_unavailable_count: u64,
    pub attempt_context_overflow_count: u64,
    pub attempt_reject_count: u64,
    pub avg_queue_wait_ms: f64,
    pub avg_attempt_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub avg_tokens_per_second: Option<f64>,
    pub completion_tokens_observed: u64,
    pub throughput_samples: u64,
    /// Local-only per-target routing outcome memory for this model.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub targets: Vec<TargetRoutingMetricsSnapshot>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct RoutingCollectorSnapshot {
    pub status: RoutingMetricsStatusSnapshot,
    pub models: HashMap<String, ModelRoutingMetricsSnapshot>,
}

/// Local-only per-target routing outcome memory exposed on `/api/models`.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct TargetRoutingMetricsSnapshot {
    pub target: String,
    pub kind: String,
    pub attempt_count: u64,
    pub success_count: u64,
    pub success_rate: f64,
    pub timeout_rate: f64,
    pub timeout_count: u64,
    pub unavailable_count: u64,
    pub context_overflow_count: u64,
    pub reject_count: u64,
    pub avg_queue_wait_ms: f64,
    pub avg_attempt_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub avg_tokens_per_second: Option<f64>,
    pub completion_tokens_observed: u64,
    pub throughput_samples: u64,
    pub last_updated_secs_ago: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum AttemptTarget {
    Local(String),
    Remote(String),
    Endpoint(String),
}

impl AttemptTarget {
    fn key(&self) -> TargetKey {
        match self {
            Self::Local(label) => TargetKey {
                kind: TargetKind::Local,
                label: label.clone(),
            },
            Self::Remote(label) => TargetKey {
                kind: TargetKind::Remote,
                label: label.clone(),
            },
            Self::Endpoint(label) => TargetKey {
                kind: TargetKind::Endpoint,
                label: label.clone(),
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttemptOutcome {
    Success,
    Timeout,
    Unavailable,
    ContextOverflow,
    Rejected,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RequestService {
    Local,
    Remote,
    Endpoint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RequestOutcome {
    Success(RequestService),
    /// A committed stream broke and another target finished the answer
    /// (#2998). The caller got a complete answer, so it counts as successful,
    /// and is also counted on its own in `resumed_requests`.
    Resumed(RequestService),
    Rejected(RequestService),
    Unavailable,
}

pub(crate) trait RoutingTelemetrySink: Send + Sync {
    fn observe_inflight_requests(&self, current: u64);

    fn record_model_request(&self, model: Option<&str>, attempts: usize, outcome: RequestOutcome);

    fn record_route_attempt(
        &self,
        model: Option<&str>,
        target: &AttemptTarget,
        outcome: AttemptOutcome,
        attempt_ms: f64,
    );

    fn record_prompt_shape(
        &self,
        _model: Option<&str>,
        _prompt_tokens: Option<u64>,
        _completion_tokens: Option<u64>,
        _outcome: RequestOutcome,
    ) {
    }
}

#[derive(Clone)]
pub struct RoutingMetrics {
    globals: Arc<GlobalMetrics>,
    shards: Arc<Vec<Mutex<ModelShard>>>,
    config: MetricsConfig,
}

impl RoutingMetrics {
    pub fn new() -> Self {
        Self::with_metrics_config(MetricsConfig::default())
    }

    fn with_metrics_config(config: MetricsConfig) -> Self {
        let shard_count = config.shard_count.max(1);
        let mut shards = Vec::with_capacity(shard_count);
        for _ in 0..shard_count {
            shards.push(Mutex::new(ModelShard::default()));
        }
        Self {
            globals: Arc::new(GlobalMetrics::default()),
            shards: Arc::new(shards),
            config,
        }
    }

    #[cfg(test)]
    fn with_config(ttl: Duration, max_models: usize, max_targets_per_model: usize) -> Self {
        Self::with_config_and_shards(ttl, max_models, max_targets_per_model, 1)
    }

    #[cfg(test)]
    fn with_config_and_shards(
        ttl: Duration,
        max_models: usize,
        max_targets_per_model: usize,
        shard_count: usize,
    ) -> Self {
        Self::with_metrics_config(MetricsConfig::new(
            ttl,
            max_models,
            max_targets_per_model,
            shard_count,
        ))
    }

    pub fn observe_inflight(&self, current: u64) {
        self.globals.observe_inflight(current);
    }

    pub fn record_attempt(
        &self,
        model: Option<&str>,
        target: AttemptTarget,
        queue_wait: Duration,
        attempt_time: Duration,
        outcome: AttemptOutcome,
        completion_tokens: Option<u64>,
    ) {
        self.record_attempt_at(
            Instant::now(),
            model,
            target,
            queue_wait,
            attempt_time,
            outcome,
            completion_tokens,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn record_attempt_at(
        &self,
        now: Instant,
        model: Option<&str>,
        target: AttemptTarget,
        queue_wait: Duration,
        attempt_time: Duration,
        outcome: AttemptOutcome,
        completion_tokens: Option<u64>,
    ) {
        let queue_wait_ms = duration_millis(queue_wait);
        let attempt_ms = duration_millis(attempt_time);
        let target_key = target.key();
        let target_kind = target_key.kind;
        self.globals.record_attempt(
            target_kind,
            queue_wait_ms,
            attempt_ms,
            outcome,
            completion_tokens,
            attempt_time,
        );

        if let Some(model) = normalized_model_name(model) {
            let shard_index = self.shard_index(model);
            let mut shard = self.shards[shard_index].lock().unwrap();
            shard.record_attempt(
                model,
                AttemptRecord {
                    now,
                    target: target_key,
                    queue_wait_ms,
                    attempt_ms,
                    outcome,
                    completion_tokens,
                    config: &self.config,
                },
            );
        }
    }

    pub fn record_request(&self, model: Option<&str>, attempts: usize, outcome: RequestOutcome) {
        self.globals.record_request(attempts, outcome);
        if let Some(model) = normalized_model_name(model) {
            let now = Instant::now();
            let shard_index = self.shard_index(model);
            let mut shard = self.shards[shard_index].lock().unwrap();
            shard.record_request(model, now, attempts, outcome, &self.config);
        }
    }

    pub fn status_snapshot(&self, current_inflight_requests: u64) -> RoutingMetricsStatusSnapshot {
        self.globals.status_snapshot(current_inflight_requests)
    }

    pub fn model_snapshots(&self) -> HashMap<String, ModelRoutingMetricsSnapshot> {
        let now = Instant::now();
        let mut snapshots = HashMap::new();
        for shard in self.shards.iter() {
            let mut shard = shard.lock().unwrap();
            shard.compact(now, &self.config);
            snapshots.extend(
                shard
                    .models
                    .iter()
                    .map(|(name, metrics)| (name.clone(), metrics.snapshot(now))),
            );
        }
        snapshots
    }

    pub fn collector_snapshot(&self, current_inflight_requests: u64) -> RoutingCollectorSnapshot {
        RoutingCollectorSnapshot {
            status: self.status_snapshot(current_inflight_requests),
            models: self.model_snapshots(),
        }
    }

    /// Cheap per-model throughput lookup for routing decisions.
    ///
    /// Model-wide `(avg_tokens_per_second, throughput_samples)` over every
    /// target's samples still inside the evidence window, `None` if the model
    /// is unknown or no token-bearing attempt is recent enough. Routing does
    /// not weigh a placement by this: it mixes this node's own serving with
    /// what it observed while routing to other hosts (see
    /// `advertisable_model_throughput` and `throughput_hint_for_target`).
    #[cfg(test)]
    fn tps_for_model_at(&self, model: &str, now: Instant) -> Option<(f64, u64)> {
        let shard_index = self.shard_index(model);
        let shard = self.shards[shard_index].lock().unwrap();
        let metrics = shard.models.get(model)?;
        let recent = metrics.recent_throughput.recent(now);
        let tps = average_milli(recent.tps_milli_sum, recent.samples)?;
        Some((tps, recent.samples))
    }

    /// Return bounded local-throughput hints that this node can safely advertise.
    ///
    /// Only local targets for currently hosted models are included. Remote and
    /// endpoint observations are measurements this node made while routing, not
    /// proof of this node's serving speed, so they are intentionally excluded.
    /// Only samples still inside the evidence window count.
    pub(crate) fn advertisable_model_throughput(
        &self,
        hosted_models: &[String],
    ) -> Vec<ModelThroughputHint> {
        let now_unix_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(duration_millis)
            .unwrap_or_default();
        self.advertisable_model_throughput_at(hosted_models, Instant::now(), now_unix_ms)
    }

    /// `now` and `now_unix_ms` are the same moment on the monotonic and the
    /// wall clock; the newest sample's wall time is derived from their gap.
    fn advertisable_model_throughput_at(
        &self,
        hosted_models: &[String],
        now: Instant,
        now_unix_ms: u64,
    ) -> Vec<ModelThroughputHint> {
        let mut seen = HashSet::new();
        let mut hints = Vec::new();

        for model in hosted_models {
            let model = model.trim();
            if model.is_empty() || !seen.insert(model.to_string()) {
                continue;
            }

            let shard_index = self.shard_index(model);
            let mut shard = self.shards[shard_index].lock().unwrap();
            shard.compact(now, &self.config);
            let Some(metrics) = shard.models.get(model) else {
                continue;
            };

            let recent = metrics
                .targets
                .iter()
                .filter(|(target, _)| target.kind == TargetKind::Local)
                .map(|(_, target_metrics)| target_metrics.recent_throughput.recent(now))
                .fold(RecentThroughput::default(), RecentThroughput::add);
            let Some(avg_tokens_per_second_milli) =
                average_milli_raw(recent.tps_milli_sum, recent.samples)
            else {
                continue;
            };
            // Dated by the newest sample, valid until the oldest sample in the
            // average expires: the window is what remains of the oldest one's
            // evidence age. When nothing remains — the span has already
            // reached the evidence age — the hint is kept but undated instead
            // of being advertised with a bogus window: an undated hint
            // survives sanitization yet is never fresh, so no receiver can
            // accept evidence past the oldest sample's last valid instant.
            let measurement = recent
                .newest
                .zip(recent.oldest)
                .and_then(|(newest, oldest)| {
                    let remaining = throughput_window::THROUGHPUT_EVIDENCE_MAX_AGE
                        .saturating_sub(newest.saturating_duration_since(oldest));
                    // Less than a whole millisecond left counts as nothing
                    // left: rounding it up to 1 ms would outlive the sample.
                    let window_ms = duration_millis(remaining);
                    if window_ms == 0 {
                        return None;
                    }
                    Some(ThroughputMeasurement {
                        observed_at_unix_ms: now_unix_ms
                            .saturating_sub(duration_millis(now.saturating_duration_since(newest))),
                        window_ms,
                        kind: ThroughputMeasurementKind::EndToEndAttempt,
                    })
                });
            hints.push(ModelThroughputHint {
                model_name: model.to_string(),
                avg_tokens_per_second_milli: avg_tokens_per_second_milli
                    .min(MAX_ADVERTISED_TPS_MILLI),
                throughput_samples: recent.samples.min(MAX_ADVERTISED_THROUGHPUT_SAMPLES),
                measurement,
                prefill: None,
            });
            if hints.len() >= MAX_ADVERTISED_MODEL_THROUGHPUT_HINTS {
                break;
            }
        }

        sanitize_model_throughput_hints(hints)
    }

    /// This node's own observation of `target` for `model`, over the samples
    /// still inside the evidence window.
    pub(crate) fn throughput_hint_for_target(
        &self,
        model: &str,
        target: AttemptTarget,
    ) -> Option<ModelThroughputHint> {
        self.throughput_hint_for_target_at(model, target, Instant::now())
    }

    fn throughput_hint_for_target_at(
        &self,
        model: &str,
        target: AttemptTarget,
        now: Instant,
    ) -> Option<ModelThroughputHint> {
        let shard_index = self.shard_index(model);
        let mut shard = self.shards[shard_index].lock().unwrap();
        shard.compact(now, &self.config);
        let metrics = shard.models.get(model)?;
        let target = target.key();
        let recent = metrics.targets.get(&target)?.recent_throughput.recent(now);
        let avg_tokens_per_second_milli = average_milli_raw(recent.tps_milli_sum, recent.samples)?;
        Some(ModelThroughputHint {
            model_name: model.to_string(),
            avg_tokens_per_second_milli,
            throughput_samples: recent.samples,
            // Local observation, read straight from the window: no wire age.
            measurement: None,
            prefill: None,
        })
    }

    fn shard_index(&self, model: &str) -> usize {
        let mut hasher = DefaultHasher::new();
        model.hash(&mut hasher);
        (hasher.finish() as usize) % self.config.shard_count
    }

    #[cfg(test)]
    fn age_model_for_test(&self, model: &str, age: Duration) {
        let shard_index = self.shard_index(model);
        let mut shard = self.shards[shard_index].lock().unwrap();
        if let Some(metrics) = shard.models.get_mut(model) {
            metrics.last_updated = Instant::now() - age;
        }
    }
}

impl Default for RoutingMetrics {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy)]
struct MetricsConfig {
    ttl: Duration,
    max_targets_per_model: usize,
    shard_count: usize,
    max_models_per_shard: usize,
}

impl MetricsConfig {
    fn new(
        ttl: Duration,
        max_models: usize,
        max_targets_per_model: usize,
        shard_count: usize,
    ) -> Self {
        let shard_count = shard_count.max(1);
        let max_models = max_models.max(1);
        let max_targets_per_model = max_targets_per_model.max(1);
        let max_models_per_shard = max_models.div_ceil(shard_count).max(1);
        Self {
            ttl,
            max_targets_per_model,
            shard_count,
            max_models_per_shard,
        }
    }
}

impl Default for MetricsConfig {
    fn default() -> Self {
        Self::new(
            METRICS_TTL,
            MAX_TRACKED_MODELS,
            MAX_TARGETS_PER_MODEL,
            DEFAULT_MODEL_SHARDS,
        )
    }
}

#[derive(Default)]
struct GlobalMetrics {
    request_count: AtomicU64,
    successful_requests: AtomicU64,
    retry_count: AtomicU64,
    failover_count: AtomicU64,
    resumed_requests: AtomicU64,
    attempt_count: AtomicU64,
    attempt_timeout_count: AtomicU64,
    attempt_unavailable_count: AtomicU64,
    attempt_context_overflow_count: AtomicU64,
    attempt_reject_count: AtomicU64,
    queue_wait_ms_total: AtomicU64,
    attempt_ms_total: AtomicU64,
    completion_tokens_observed: AtomicU64,
    throughput_tps_milli_sum: AtomicU64,
    throughput_samples: AtomicU64,
    locally_served_request_count: AtomicU64,
    remotely_served_request_count: AtomicU64,
    endpoint_request_count: AtomicU64,
    local_attempt_count: AtomicU64,
    remote_attempt_count: AtomicU64,
    endpoint_attempt_count: AtomicU64,
    peak_inflight_requests: AtomicU64,
}

impl GlobalMetrics {
    fn observe_inflight(&self, current: u64) {
        self.peak_inflight_requests
            .fetch_max(current, Ordering::Relaxed);
    }

    fn record_attempt(
        &self,
        target_kind: TargetKind,
        queue_wait_ms: u64,
        attempt_ms: u64,
        outcome: AttemptOutcome,
        completion_tokens: Option<u64>,
        attempt_time: Duration,
    ) {
        self.attempt_count.fetch_add(1, Ordering::Relaxed);
        self.queue_wait_ms_total
            .fetch_add(queue_wait_ms, Ordering::Relaxed);
        self.attempt_ms_total
            .fetch_add(attempt_ms, Ordering::Relaxed);
        match target_kind {
            TargetKind::Local => {
                self.local_attempt_count.fetch_add(1, Ordering::Relaxed);
            }
            TargetKind::Remote => {
                self.remote_attempt_count.fetch_add(1, Ordering::Relaxed);
            }
            TargetKind::Endpoint => {
                self.endpoint_attempt_count.fetch_add(1, Ordering::Relaxed);
            }
        }
        match outcome {
            AttemptOutcome::Success => {
                if let Some(tokens) = completion_tokens {
                    self.completion_tokens_observed
                        .fetch_add(tokens, Ordering::Relaxed);
                    if let Some(tps_milli) = tokens_per_second_milli(tokens, attempt_time) {
                        self.throughput_tps_milli_sum
                            .fetch_add(tps_milli, Ordering::Relaxed);
                        self.throughput_samples.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            AttemptOutcome::Timeout => {
                self.attempt_timeout_count.fetch_add(1, Ordering::Relaxed);
            }
            AttemptOutcome::Unavailable => {
                self.attempt_unavailable_count
                    .fetch_add(1, Ordering::Relaxed);
            }
            AttemptOutcome::ContextOverflow => {
                self.attempt_context_overflow_count
                    .fetch_add(1, Ordering::Relaxed);
            }
            AttemptOutcome::Rejected => {
                self.attempt_reject_count.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn record_request(&self, attempts: usize, outcome: RequestOutcome) {
        self.request_count.fetch_add(1, Ordering::Relaxed);
        self.retry_count
            .fetch_add(attempts.saturating_sub(1) as u64, Ordering::Relaxed);
        if attempts > 1 {
            self.failover_count.fetch_add(1, Ordering::Relaxed);
        }
        match outcome {
            RequestOutcome::Success(service) => {
                self.successful_requests.fetch_add(1, Ordering::Relaxed);
                self.record_service_request(service);
            }
            RequestOutcome::Resumed(service) => {
                self.successful_requests.fetch_add(1, Ordering::Relaxed);
                self.resumed_requests.fetch_add(1, Ordering::Relaxed);
                self.record_service_request(service);
            }
            RequestOutcome::Rejected(service) => {
                if attempts > 0 {
                    self.record_service_request(service);
                }
            }
            RequestOutcome::Unavailable => {}
        }
    }

    fn record_service_request(&self, service: RequestService) {
        match service {
            RequestService::Local => {
                self.locally_served_request_count
                    .fetch_add(1, Ordering::Relaxed);
            }
            RequestService::Remote => {
                self.remotely_served_request_count
                    .fetch_add(1, Ordering::Relaxed);
            }
            RequestService::Endpoint => {
                self.endpoint_request_count.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn status_snapshot(&self, current_inflight_requests: u64) -> RoutingMetricsStatusSnapshot {
        debug_assert!(metric_vocabulary_is_complete());
        debug_assert_eq!(
            metric_group("routing_metrics").scope,
            MetricScope::LocalOnly
        );
        debug_assert_eq!(
            metric_group("routing_metrics.local_node").scope,
            MetricScope::LocalOnly
        );
        debug_assert_eq!(
            metric_group("routing_metrics.pressure").scope,
            MetricScope::LocalOnly
        );
        let request_count = load_u64(&self.request_count);
        let successful_requests = load_u64(&self.successful_requests);
        let attempt_count = load_u64(&self.attempt_count);
        let completion_tokens_observed = load_u64(&self.completion_tokens_observed);
        let throughput_samples = load_u64(&self.throughput_samples);
        let avg_queue_wait_ms = average(load_u64(&self.queue_wait_ms_total), attempt_count);
        let avg_attempt_ms = average(load_u64(&self.attempt_ms_total), attempt_count);
        let avg_tokens_per_second =
            average_milli(load_u64(&self.throughput_tps_milli_sum), throughput_samples);
        let local_node = LocalNodePressureSnapshot {
            current_inflight_requests,
            peak_inflight_requests: load_u64(&self.peak_inflight_requests),
            local_attempt_count: load_u64(&self.local_attempt_count),
            remote_attempt_count: load_u64(&self.remote_attempt_count),
            endpoint_attempt_count: load_u64(&self.endpoint_attempt_count),
            avg_queue_wait_ms,
            avg_attempt_ms,
            avg_tokens_per_second,
            completion_tokens_observed,
            throughput_samples,
        };
        let fronted_request_count = request_count;
        let pressure = RoutingPressureSnapshot {
            fronted_request_count,
            locally_served_request_count: load_u64(&self.locally_served_request_count),
            remotely_served_request_count: load_u64(&self.remotely_served_request_count),
            endpoint_request_count: load_u64(&self.endpoint_request_count),
            local_service_share: ratio(
                load_u64(&self.locally_served_request_count),
                fronted_request_count,
            ),
            remote_service_share: ratio(
                load_u64(&self.remotely_served_request_count),
                fronted_request_count,
            ),
            endpoint_service_share: ratio(
                load_u64(&self.endpoint_request_count),
                fronted_request_count,
            ),
        };

        RoutingMetricsStatusSnapshot {
            request_count,
            successful_requests,
            success_rate: ratio(successful_requests, request_count),
            retry_count: load_u64(&self.retry_count),
            failover_count: load_u64(&self.failover_count),
            resumed_requests: load_u64(&self.resumed_requests),
            attempt_timeout_count: load_u64(&self.attempt_timeout_count),
            attempt_unavailable_count: load_u64(&self.attempt_unavailable_count),
            attempt_context_overflow_count: load_u64(&self.attempt_context_overflow_count),
            attempt_reject_count: load_u64(&self.attempt_reject_count),
            avg_queue_wait_ms,
            avg_attempt_ms,
            avg_tokens_per_second,
            completion_tokens_observed,
            throughput_samples,
            local_node,
            pressure,
        }
    }
}

#[derive(Default)]
struct ModelShard {
    models: HashMap<String, ModelMetrics>,
}

struct AttemptRecord<'a> {
    now: Instant,
    target: TargetKey,
    queue_wait_ms: u64,
    attempt_ms: u64,
    outcome: AttemptOutcome,
    completion_tokens: Option<u64>,
    config: &'a MetricsConfig,
}

impl ModelShard {
    fn record_attempt(&mut self, model: &str, record: AttemptRecord<'_>) {
        let inserted = !self.models.contains_key(model);
        if inserted && self.models.len() >= record.config.max_models_per_shard {
            self.compact(record.now, record.config);
        }
        let metrics = self.models.entry(model.to_string()).or_default();
        metrics.last_updated = record.now;
        metrics.record_attempt(record);
    }

    fn record_request(
        &mut self,
        model: &str,
        now: Instant,
        attempts: usize,
        outcome: RequestOutcome,
        config: &MetricsConfig,
    ) {
        let inserted = !self.models.contains_key(model);
        if inserted && self.models.len() >= config.max_models_per_shard {
            self.compact(now, config);
        }
        let metrics = self.models.entry(model.to_string()).or_default();
        metrics.last_updated = now;
        metrics.record_request(attempts, outcome);
    }

    fn compact(&mut self, now: Instant, config: &MetricsConfig) {
        self.models
            .retain(|_, metrics| now.duration_since(metrics.last_updated) <= config.ttl);
        while self.models.len() > config.max_models_per_shard {
            let Some(oldest_key) = self
                .models
                .iter()
                .min_by_key(|(_, metrics)| metrics.last_updated)
                .map(|(name, _)| name.clone())
            else {
                break;
            };
            self.models.remove(&oldest_key);
        }
    }
}

struct ModelMetrics {
    last_updated: Instant,
    request_count: u64,
    successful_requests: u64,
    retry_count: u64,
    failover_count: u64,
    resumed_requests: u64,
    attempt_count: u64,
    attempt_timeout_count: u64,
    attempt_unavailable_count: u64,
    attempt_context_overflow_count: u64,
    attempt_reject_count: u64,
    queue_wait_ms_total: u64,
    attempt_ms_total: u64,
    completion_tokens_observed: u64,
    throughput_tps_milli_sum: u64,
    throughput_samples: u64,
    /// What routing reads; the two cumulative fields above stay diagnostic.
    recent_throughput: ThroughputWindow,
    targets: HashMap<TargetKey, TargetMetrics>,
}

impl Default for ModelMetrics {
    fn default() -> Self {
        Self {
            last_updated: Instant::now(),
            request_count: 0,
            successful_requests: 0,
            retry_count: 0,
            failover_count: 0,
            resumed_requests: 0,
            attempt_count: 0,
            attempt_timeout_count: 0,
            attempt_unavailable_count: 0,
            attempt_context_overflow_count: 0,
            attempt_reject_count: 0,
            queue_wait_ms_total: 0,
            attempt_ms_total: 0,
            completion_tokens_observed: 0,
            throughput_tps_milli_sum: 0,
            throughput_samples: 0,
            recent_throughput: ThroughputWindow::default(),
            targets: HashMap::new(),
        }
    }
}

impl ModelMetrics {
    fn record_attempt(&mut self, record: AttemptRecord<'_>) {
        self.last_updated = record.now;
        self.attempt_count += 1;
        self.queue_wait_ms_total = self
            .queue_wait_ms_total
            .saturating_add(record.queue_wait_ms);
        self.attempt_ms_total = self.attempt_ms_total.saturating_add(record.attempt_ms);
        match record.outcome {
            AttemptOutcome::Success => {
                if let Some(tokens) = record.completion_tokens {
                    self.completion_tokens_observed =
                        self.completion_tokens_observed.saturating_add(tokens);
                    if let Some(tps_milli) =
                        tokens_per_second_milli(tokens, Duration::from_millis(record.attempt_ms))
                    {
                        self.throughput_tps_milli_sum =
                            self.throughput_tps_milli_sum.saturating_add(tps_milli);
                        self.throughput_samples += 1;
                        self.recent_throughput.record(record.now, tps_milli);
                    }
                }
            }
            AttemptOutcome::Timeout => self.attempt_timeout_count += 1,
            AttemptOutcome::Unavailable => self.attempt_unavailable_count += 1,
            AttemptOutcome::ContextOverflow => self.attempt_context_overflow_count += 1,
            AttemptOutcome::Rejected => self.attempt_reject_count += 1,
        }

        let inserted = !self.targets.contains_key(&record.target);
        if inserted && self.targets.len() >= record.config.max_targets_per_model {
            self.compact_targets(record.now, record.config);
        }
        let metrics = self.targets.entry(record.target).or_default();
        metrics.last_updated = record.now;
        metrics.record(
            record.now,
            record.queue_wait_ms,
            record.attempt_ms,
            record.outcome,
            record.completion_tokens,
        );
    }

    fn record_request(&mut self, attempts: usize, outcome: RequestOutcome) {
        self.request_count += 1;
        self.retry_count += attempts.saturating_sub(1) as u64;
        if attempts > 1 {
            self.failover_count += 1;
        }
        if matches!(
            outcome,
            RequestOutcome::Success(_) | RequestOutcome::Resumed(_)
        ) {
            self.successful_requests += 1;
        }
        if matches!(outcome, RequestOutcome::Resumed(_)) {
            self.resumed_requests += 1;
        }
    }

    fn compact_targets(&mut self, now: Instant, config: &MetricsConfig) {
        self.targets
            .retain(|_, metrics| now.duration_since(metrics.last_updated) <= config.ttl);
        while self.targets.len() > config.max_targets_per_model {
            let Some(oldest_key) = self
                .targets
                .iter()
                .min_by_key(|(_, metrics)| metrics.last_updated)
                .map(|(target, _)| target.clone())
            else {
                break;
            };
            self.targets.remove(&oldest_key);
        }
    }

    fn snapshot(&self, now: Instant) -> ModelRoutingMetricsSnapshot {
        debug_assert!(metric_vocabulary_is_complete());
        debug_assert_eq!(
            metric_group("mesh_models[].routing_metrics").scope,
            MetricScope::LocalOnly
        );
        debug_assert_eq!(
            metric_group("mesh_models[].routing_metrics.targets[]").scope,
            MetricScope::LocalOnly
        );
        let mut targets = self
            .targets
            .iter()
            .map(|(target, metrics)| TargetRoutingMetricsSnapshot {
                target: target.redacted_label(),
                kind: target.kind.label().to_string(),
                attempt_count: metrics.attempt_count,
                success_count: metrics.success_count,
                success_rate: ratio(metrics.success_count, metrics.attempt_count),
                timeout_rate: ratio(metrics.timeout_count, metrics.attempt_count),
                timeout_count: metrics.timeout_count,
                unavailable_count: metrics.unavailable_count,
                context_overflow_count: metrics.context_overflow_count,
                reject_count: metrics.reject_count,
                avg_queue_wait_ms: average(metrics.queue_wait_ms_total, metrics.attempt_count),
                avg_attempt_ms: average(metrics.attempt_ms_total, metrics.attempt_count),
                avg_tokens_per_second: average_milli(
                    metrics.throughput_tps_milli_sum,
                    metrics.throughput_samples,
                ),
                completion_tokens_observed: metrics.completion_tokens_observed,
                throughput_samples: metrics.throughput_samples,
                last_updated_secs_ago: now.duration_since(metrics.last_updated).as_secs(),
            })
            .collect::<Vec<_>>();
        targets.sort_by(|a, b| {
            b.attempt_count
                .cmp(&a.attempt_count)
                .then_with(|| a.kind.cmp(&b.kind))
                .then_with(|| a.target.cmp(&b.target))
        });

        ModelRoutingMetricsSnapshot {
            request_count: self.request_count,
            successful_requests: self.successful_requests,
            success_rate: ratio(self.successful_requests, self.request_count),
            retry_count: self.retry_count,
            failover_count: self.failover_count,
            resumed_requests: self.resumed_requests,
            attempt_timeout_count: self.attempt_timeout_count,
            attempt_unavailable_count: self.attempt_unavailable_count,
            attempt_context_overflow_count: self.attempt_context_overflow_count,
            attempt_reject_count: self.attempt_reject_count,
            avg_queue_wait_ms: average(self.queue_wait_ms_total, self.attempt_count),
            avg_attempt_ms: average(self.attempt_ms_total, self.attempt_count),
            avg_tokens_per_second: average_milli(
                self.throughput_tps_milli_sum,
                self.throughput_samples,
            ),
            completion_tokens_observed: self.completion_tokens_observed,
            throughput_samples: self.throughput_samples,
            targets,
        }
    }
}

struct TargetMetrics {
    last_updated: Instant,
    attempt_count: u64,
    success_count: u64,
    timeout_count: u64,
    unavailable_count: u64,
    context_overflow_count: u64,
    reject_count: u64,
    queue_wait_ms_total: u64,
    attempt_ms_total: u64,
    completion_tokens_observed: u64,
    throughput_tps_milli_sum: u64,
    throughput_samples: u64,
    /// What routing reads; the two cumulative fields above stay diagnostic.
    recent_throughput: ThroughputWindow,
}

impl Default for TargetMetrics {
    fn default() -> Self {
        Self {
            last_updated: Instant::now(),
            attempt_count: 0,
            success_count: 0,
            timeout_count: 0,
            unavailable_count: 0,
            context_overflow_count: 0,
            reject_count: 0,
            queue_wait_ms_total: 0,
            attempt_ms_total: 0,
            completion_tokens_observed: 0,
            throughput_tps_milli_sum: 0,
            throughput_samples: 0,
            recent_throughput: ThroughputWindow::default(),
        }
    }
}

impl TargetMetrics {
    fn record(
        &mut self,
        now: Instant,
        queue_wait_ms: u64,
        attempt_ms: u64,
        outcome: AttemptOutcome,
        completion_tokens: Option<u64>,
    ) {
        self.attempt_count += 1;
        self.queue_wait_ms_total = self.queue_wait_ms_total.saturating_add(queue_wait_ms);
        self.attempt_ms_total = self.attempt_ms_total.saturating_add(attempt_ms);
        match outcome {
            AttemptOutcome::Success => {
                self.success_count += 1;
                if let Some(tokens) = completion_tokens {
                    self.completion_tokens_observed =
                        self.completion_tokens_observed.saturating_add(tokens);
                    if let Some(tps_milli) =
                        tokens_per_second_milli(tokens, Duration::from_millis(attempt_ms))
                    {
                        self.throughput_tps_milli_sum =
                            self.throughput_tps_milli_sum.saturating_add(tps_milli);
                        self.throughput_samples += 1;
                        self.recent_throughput.record(now, tps_milli);
                    }
                }
            }
            AttemptOutcome::Timeout => self.timeout_count += 1,
            AttemptOutcome::Unavailable => self.unavailable_count += 1,
            AttemptOutcome::ContextOverflow => self.context_overflow_count += 1,
            AttemptOutcome::Rejected => self.reject_count += 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum TargetKind {
    Local,
    Remote,
    Endpoint,
}

impl TargetKind {
    fn label(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Remote => "remote",
            Self::Endpoint => "endpoint",
        }
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct TargetKey {
    kind: TargetKind,
    label: String,
}

impl TargetKey {
    /// Return the label safe to serialize across a network boundary.
    ///
    /// The `Endpoint` label is the plugin endpoint address, which can embed
    /// credentials in an HTTP URL (`user:pass@` userinfo or `?api_key=...`
    /// query). The routing-metrics snapshot is served by the management API,
    /// which can bind a non-loopback interface, so the raw label would leak
    /// those credentials on an unauthenticated read. Redact HTTP(S) endpoint
    /// labels; local/remote labels (`127.0.0.1:port`, short peer ids) carry no
    /// URL credentials and pass through verbatim.
    fn redacted_label(&self) -> String {
        if matches!(self.kind, TargetKind::Endpoint)
            && crate::logging::policy::is_http_url(&self.label)
        {
            crate::logging::policy::redact_url_query(&self.label)
        } else {
            self.label.clone()
        }
    }
}

fn normalized_model_name(model: Option<&str>) -> Option<&str> {
    model.filter(|model| !model.is_empty() && *model != "auto")
}

fn load_u64(value: &AtomicU64) -> u64 {
    value.load(Ordering::Relaxed)
}

fn duration_millis(duration: Duration) -> u64 {
    duration.as_millis().min(u64::MAX as u128) as u64
}

fn ratio(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

fn average(total: u64, count: u64) -> f64 {
    if count == 0 {
        0.0
    } else {
        total as f64 / count as f64
    }
}

fn average_milli(total_milli: u64, count: u64) -> Option<f64> {
    average_milli_raw(total_milli, count)
        .map(|avg_milli| avg_milli as f64 / THROUGHPUT_SCALE_MILLI as f64)
}

fn average_milli_raw(total_milli: u64, count: u64) -> Option<u64> {
    (count != 0).then(|| total_milli / count)
}

fn tokens_per_second_milli(tokens: u64, elapsed: Duration) -> Option<u64> {
    let secs = elapsed.as_secs_f64();
    if tokens == 0 || secs <= 0.0 {
        None
    } else {
        let scaled = (tokens as f64 / secs) * THROUGHPUT_SCALE_MILLI as f64;
        Some(scaled.max(0.0).min(u64::MAX as f64) as u64)
    }
}

#[cfg(test)]
mod tests;
