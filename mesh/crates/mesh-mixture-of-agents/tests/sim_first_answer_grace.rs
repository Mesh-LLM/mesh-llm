//! Pin `first_answer_grace` collection timing on answer turns:
//! 1. Peers finishing within `first_answer_grace` after a slow (>grace) first
//!    answer still reach synthesis, while hung stragglers are cut off promptly.
//! 2. Non-stacking regression guard: a fast small answer already held across
//!    `strong_patience` (> `first_answer_grace`) releases when patience lapses,
//!    without stacking a second grace window after it.
//! 3. Multi-draft refinement gates (`min_grace_answers = N - 1`) anchor on the
//!    first qualifying answer rather than the `(N - 1)`-th worker.

use async_trait::async_trait;
use mesh_mixture_of_agents as moa;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use tokio::sync::watch;
use tokio::time::Instant;

struct FirstWorkerAndReducer {
    first_delay: Duration,
    first_text: &'static str,
    reducer_text: &'static str,
    calls: AtomicUsize,
    first_landed: watch::Sender<bool>,
}

#[async_trait]
impl moa::ModelBackend for FirstWorkerAndReducer {
    async fn chat_completion(
        &self,
        _model: &str,
        _messages: &[Value],
        _tools: Option<&Value>,
        _max_tokens: u32,
        _timeout: Duration,
        _sampling: moa::SamplingParams,
    ) -> Result<Value, String> {
        let call_idx = self.calls.fetch_add(1, Ordering::Relaxed);
        if call_idx == 0 {
            tokio::time::sleep(self.first_delay).await;
            let _ = self.first_landed.send(true);
            Ok(json!({
                "choices": [{"message": {"content": self.first_text}, "finish_reason": "stop"}]
            }))
        } else {
            Ok(json!({
                "choices": [{"message": {"content": self.reducer_text}, "finish_reason": "stop"}]
            }))
        }
    }
}

struct FollowAfterFirst {
    first_landed: watch::Receiver<bool>,
    extra_delay: Duration,
    text: &'static str,
    reducer_text: &'static str,
    calls: AtomicUsize,
}

#[async_trait]
impl moa::ModelBackend for FollowAfterFirst {
    async fn chat_completion(
        &self,
        _model: &str,
        _messages: &[Value],
        _tools: Option<&Value>,
        _max_tokens: u32,
        _timeout: Duration,
        _sampling: moa::SamplingParams,
    ) -> Result<Value, String> {
        let call_idx = self.calls.fetch_add(1, Ordering::Relaxed);
        let content = if call_idx == 0 {
            let mut rx = self.first_landed.clone();
            let _ = rx.wait_for(|&landed| landed).await;
            tokio::time::sleep(self.extra_delay).await;
            self.text
        } else {
            self.reducer_text
        };
        Ok(json!({
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}]
        }))
    }
}

struct DelayedBackend {
    delay: Duration,
    text: &'static str,
}

#[async_trait]
impl moa::ModelBackend for DelayedBackend {
    async fn chat_completion(
        &self,
        _model: &str,
        _messages: &[Value],
        _tools: Option<&Value>,
        _max_tokens: u32,
        _timeout: Duration,
        _sampling: moa::SamplingParams,
    ) -> Result<Value, String> {
        tokio::time::sleep(self.delay).await;
        Ok(json!({
            "choices": [{"message": {"content": self.text}, "finish_reason": "stop"}]
        }))
    }
}

struct RefinableWorker {
    round1_delay: Duration,
    round1_text: &'static str,
    refined_text: &'static str,
    calls: AtomicUsize,
}

#[async_trait]
impl moa::ModelBackend for RefinableWorker {
    async fn chat_completion(
        &self,
        _model: &str,
        _messages: &[Value],
        _tools: Option<&Value>,
        _max_tokens: u32,
        _timeout: Duration,
        _sampling: moa::SamplingParams,
    ) -> Result<Value, String> {
        let call_idx = self.calls.fetch_add(1, Ordering::Relaxed);
        let text = if call_idx == 0 {
            tokio::time::sleep(self.round1_delay).await;
            self.round1_text
        } else {
            self.refined_text
        };
        Ok(json!({
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}]
        }))
    }
}

fn user_turn(prompt: &str) -> Value {
    json!({
        "model": "mesh",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 128,
    })
}

fn response_text(result: &moa::TurnResult) -> &str {
    result
        .response_body
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_default()
}

#[tokio::test(start_paused = true)]
async fn same_tier_committee_collects_peers_inside_grace_after_slow_first_answer() {
    let (first_tx, first_rx) = watch::channel(false);
    let grace = Duration::from_millis(600);

    // Worker 0 finishes at 750ms (> 600ms grace), simulating any capable model
    // whose generation exceeds the public-mesh 1500ms grace window. Workers 1
    // and 2 finish 30-50ms after Worker 0; Worker 3 hangs for 30s.
    let w0 = Arc::new(FirstWorkerAndReducer {
        first_delay: Duration::from_millis(750),
        first_text: "Draft A: inspect WAL checkpoint lag",
        reducer_text: "SYNTHESIZED-COMMITTEE",
        calls: AtomicUsize::new(0),
        first_landed: first_tx,
    });
    let w1 = Arc::new(FollowAfterFirst {
        first_landed: first_rx.clone(),
        extra_delay: Duration::from_millis(30),
        text: "Draft B: check pg_stat_wal",
        reducer_text: "SYNTHESIZED-COMMITTEE",
        calls: AtomicUsize::new(0),
    });
    let w2 = Arc::new(FollowAfterFirst {
        first_landed: first_rx,
        extra_delay: Duration::from_millis(50),
        text: "Draft C: verify archive_command",
        reducer_text: "SYNTHESIZED-COMMITTEE",
        calls: AtomicUsize::new(0),
    });
    let w3_hung = Arc::new(DelayedBackend {
        delay: Duration::from_secs(30),
        text: "Draft D: never arrives in time",
    });

    let config = moa::GatewayConfig {
        backends: vec![w0, w1, w2, w3_hung],
        models: vec![
            moa::ModelEntry::new("Qwen3.5-27B", 0),
            moa::ModelEntry::new("Qwen3.5-35B-A3B", 1),
            moa::ModelEntry::new("Nemotron-30B", 2),
            moa::ModelEntry::new("GLM-4.7-32B", 3),
        ],
        worker_timeout: Duration::from_secs(30),
        hedge_delay: Duration::from_millis(200),
        reducer_timeout: Duration::from_secs(5),
        first_answer_grace: grace,
        strong_patience: Duration::from_secs(8),
        enable_thinking: Some(false),
        actor_candidates: Vec::new(),
        reference_policy: moa::ReferencePolicy::default(),
        refinement_policy: moa::RefinementPolicy::default(),
    };

    let started = Instant::now();
    let result = moa::handle_turn(&config, &user_turn("Diagnose replication lag.")).await;
    let elapsed = started.elapsed();

    let succeeded = result
        .worker_summaries
        .iter()
        .filter(|w| w.succeeded)
        .count();
    assert!(
        elapsed >= Duration::from_millis(1350) && elapsed < Duration::from_millis(1400),
        "grace (~1350ms expected) must cut off the hung fourth peer without stacking an extra window; took {elapsed:?}"
    );
    assert_eq!(
        succeeded, 3,
        "peers finishing within first_answer_grace after worker #1 must not be aborted; summaries={:?}",
        result.worker_summaries
    );
    assert!(
        result.reducer_used,
        "committee drafts must reach synthesis instead of collapsing to a single worker"
    );
    assert_eq!(
        response_text(&result),
        "SYNTHESIZED-COMMITTEE",
        "unexpected response body: {}",
        result.response_body
    );
}

#[tokio::test(start_paused = true)]
async fn mixed_pool_patience_expiry_releases_held_lone_answer_promptly() {
    // Lone fast small worker lands at 20ms while both remaining peers (one small,
    // one strong) hang for 30s. `gate_holding` blocks answer grace until
    // `strong_patience` (1.6s) lapses; by then the 1.5s grace measured from the
    // small answer's arrival (20ms) has already elapsed, so the turn releases at
    // ~1.6s. Anchoring the floor at patience expiry instead would stack a second
    // window and end at ~3.1s.
    let small_fast = Arc::new(DelayedBackend {
        delay: Duration::from_millis(20),
        text: "Sydney",
    });
    let small_hung = Arc::new(DelayedBackend {
        delay: Duration::from_secs(30),
        text: "Melbourne",
    });
    let strong_hung = Arc::new(DelayedBackend {
        delay: Duration::from_secs(30),
        text: "Canberra",
    });

    let config = moa::GatewayConfig {
        backends: vec![small_fast, small_hung, strong_hung],
        models: vec![
            moa::ModelEntry::new("qwen-3b", 0),
            moa::ModelEntry::new("qwen-8b", 1),
            moa::ModelEntry::new("MiniMax-M2.5", 2),
        ],
        worker_timeout: Duration::from_secs(30),
        hedge_delay: Duration::from_millis(200),
        reducer_timeout: Duration::from_secs(2),
        first_answer_grace: Duration::from_millis(1500),
        strong_patience: Duration::from_millis(1600),
        enable_thinking: Some(false),
        actor_candidates: Vec::new(),
        reference_policy: moa::ReferencePolicy::default(),
        refinement_policy: moa::RefinementPolicy::default(),
    };

    let started = Instant::now();
    let result = moa::handle_turn(&config, &user_turn("Capital of Australia? One word.")).await;
    let elapsed = started.elapsed();

    let succeeded = result
        .worker_summaries
        .iter()
        .filter(|w| w.succeeded)
        .count();
    assert!(
        elapsed >= Duration::from_millis(1600) && elapsed < Duration::from_millis(1650),
        "lone small answer held by strong_patience must release at patience expiry (~1.6s) without stacking another grace window (~3.1s); took {elapsed:?}"
    );
    assert_eq!(
        succeeded, 1,
        "hung peers must be cancelled once patience and grace have both elapsed; summaries={:?}",
        result.worker_summaries
    );
    assert!(
        !result.reducer_used,
        "a single surviving answer has nothing to synthesize"
    );
    assert_eq!(
        response_text(&result),
        "Sydney",
        "unexpected response body: {}",
        result.response_body
    );
}

#[tokio::test(start_paused = true)]
async fn refinement_pool_does_not_stack_extra_grace_after_slow_quorum() {
    // Homogeneous 4-worker pool (`RefinementPolicy::Always` => `min_grace_answers = 3`).
    // Worker 0 finishes at 20ms (`first_qualifying_at = 20ms`), Workers 1 and 2
    // finish at 1350ms (past the 1200ms grace since Worker 0), and Worker 3 hangs
    // for 30s on Round 1. Because `first_answer_grace` is measured from Worker 0's
    // arrival (not Worker 2's), Round 1 stops waiting for Worker 3 as soon as the
    // N-1 quorum lands at ~1350ms rather than waiting until 2550ms.
    let w0 = Arc::new(RefinableWorker {
        round1_delay: Duration::from_millis(20),
        round1_text: "Draft 0: check disk pressure",
        refined_text: "REFINED-OUTCOME",
        calls: AtomicUsize::new(0),
    });
    let w1 = Arc::new(RefinableWorker {
        round1_delay: Duration::from_millis(1350),
        round1_text: "Draft 1: check memory cgroup",
        refined_text: "REFINED-OUTCOME",
        calls: AtomicUsize::new(0),
    });
    let w2 = Arc::new(RefinableWorker {
        round1_delay: Duration::from_millis(1350),
        round1_text: "Draft 2: check socket backlog",
        refined_text: "REFINED-OUTCOME",
        calls: AtomicUsize::new(0),
    });
    let w3_round1_hung = Arc::new(RefinableWorker {
        round1_delay: Duration::from_secs(30),
        round1_text: "Draft 3: hung on round 1",
        refined_text: "REFINED-OUTCOME",
        calls: AtomicUsize::new(0),
    });

    let config = moa::GatewayConfig {
        backends: vec![w0, w1, w2, w3_round1_hung],
        models: vec![
            moa::ModelEntry::new("Qwen3-32B", 0),
            moa::ModelEntry::new("Qwen3-32B", 1),
            moa::ModelEntry::new("Qwen3-32B", 2),
            moa::ModelEntry::new("Qwen3-32B", 3),
        ],
        worker_timeout: Duration::from_secs(10),
        hedge_delay: Duration::from_millis(200),
        reducer_timeout: Duration::from_secs(2),
        first_answer_grace: Duration::from_millis(1200),
        strong_patience: Duration::ZERO,
        enable_thinking: Some(false),
        actor_candidates: Vec::new(),
        reference_policy: moa::ReferencePolicy::default(),
        refinement_policy: moa::RefinementPolicy::Always,
    };

    let started = Instant::now();
    let result = moa::handle_turn(&config, &user_turn("Why are requests queueing?")).await;
    let elapsed = started.elapsed();

    assert!(
        elapsed >= Duration::from_millis(1350) && elapsed < Duration::from_millis(1400),
        "Round 1 must release immediately once N-1 quorum lands past first_answer_grace (expected ~1350ms, not >=2550ms); took {elapsed:?}"
    );
    assert_eq!(
        response_text(&result),
        "REFINED-OUTCOME",
        "unexpected response body: {}",
        result.response_body
    );
}
