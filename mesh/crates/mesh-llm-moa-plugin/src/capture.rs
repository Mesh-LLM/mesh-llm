//! Opt-in capture of committee turns as local distillation pairs.
//!
//! A node that runs the `MoA` committee sees, for every synthesized answer turn,
//! the workers' drafts *and* the synthesized answer the caller received. That
//! pairing is the training signal for a node that learns from its own traffic
//! (`mesh-llm#2575`).
//!
//! Capture is off unless `MESH_MOA_CAPTURE_PATH` names a non-empty file path.
//! Records are appended as JSON lines, raw and unredacted, to that file only
//! (`0600` when created on Unix, with `O_NOFOLLOW` on the final path component;
//! parent directories must not be writable by other users). Nothing is gossiped
//! or sent to a peer; redaction and filtering belong to whatever consumes the
//! file.

use mesh_mixture_of_agents as moa;
use serde_json::{Value, json};
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

/// Environment variable naming the local JSONL file for opt-in turn capture.
pub const CAPTURE_PATH_ENV: &str = "MESH_MOA_CAPTURE_PATH";

/// Cap queued capture writes so stalled disk I/O cannot exhaust Tokio's shared
/// blocking pool (needed by model loading and other host work).
const MAX_PENDING_CAPTURES: usize = 32;

static CAPTURE_WRITE_LOCK: Mutex<()> = Mutex::new(());
static PENDING_CAPTURES: AtomicUsize = AtomicUsize::new(0);

struct PendingCaptureGuard;

impl PendingCaptureGuard {
    fn try_acquire() -> Option<Self> {
        let mut current = PENDING_CAPTURES.load(Ordering::Acquire);
        loop {
            if current >= MAX_PENDING_CAPTURES {
                return None;
            }
            match PENDING_CAPTURES.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(Self),
                Err(observed) => current = observed,
            }
        }
    }
}

impl Drop for PendingCaptureGuard {
    fn drop(&mut self) {
        PENDING_CAPTURES.fetch_sub(1, Ordering::Release);
    }
}

fn parse_capture_path(raw: Option<OsString>) -> Option<PathBuf> {
    raw.filter(|value| !value.is_empty()).map(PathBuf::from)
}

fn capture_path() -> Option<&'static Path> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| parse_capture_path(std::env::var_os(CAPTURE_PATH_ENV)))
        .as_deref()
}

/// Build one capture record for a reducer-synthesized answer turn, or `None`
/// for turns that are not synthesized answers (single-survivor passthrough,
/// tool turns, tool-result turns, reducer failure / uncertainty fallbacks, or
/// error responses).
pub(crate) fn record(request: &Value, result: &moa::TurnResult) -> Option<Value> {
    if !result.synthesized
        || result.drafts.is_empty()
        || crate::is_failure_body(&result.response_body)
    {
        return None;
    }
    let final_message = result
        .response_body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("message"))
        .cloned()?;
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default();
    Some(json!({
        "ts": ts,
        "messages": request.get("messages").cloned().unwrap_or(Value::Array(Vec::new())),
        "drafts": result.drafts.iter().map(|draft| json!({
            "model": draft.model,
            "role": draft.role.label(),
            "confidence": draft.confidence,
            "text": draft.text,
        })).collect::<Vec<_>>(),
        "final": final_message,
        "synthesized": result.synthesized,
        "refined": result.refined,
        "reducer_used": result.reducer_used,
        "turn_kind": result.turn_kind.label(),
        "elapsed_ms": result.elapsed_ms,
        "workers": result.worker_summaries.iter().map(|w| json!({
            "model": w.model,
            "role": w.role.label(),
            "succeeded": w.succeeded,
            "elapsed_ms": w.elapsed_ms,
        })).collect::<Vec<_>>(),
    }))
}

/// Queue the turn for local JSONL capture when capture is enabled.
///
/// Builds the record on the caller's path and runs file I/O on Tokio's
/// blocking pool so slow disk writes never block the committee turn. Capture
/// errors are logged via `tracing::warn!` and never fail the turn.
pub(crate) fn capture_turn(request: &Value, result: &moa::TurnResult) {
    capture_turn_with(capture_path(), request, result, |job| {
        tokio::task::spawn_blocking(job);
    });
}

fn capture_turn_with(
    path: Option<&Path>,
    request: &Value,
    result: &moa::TurnResult,
    spawn: impl FnOnce(Box<dyn FnOnce() + Send + 'static>),
) {
    let Some(path) = path else {
        return;
    };
    let Some(entry) = record(request, result) else {
        return;
    };
    let Some(permit) = PendingCaptureGuard::try_acquire() else {
        tracing::warn!(
            path = %path.display(),
            limit = MAX_PENDING_CAPTURES,
            "moa capture: pending write limit reached; dropping turn"
        );
        return;
    };
    let path = path.to_path_buf();
    spawn(Box::new(move || {
        let _permit = permit;
        if let Err(error) = append_line(&path, &entry) {
            tracing::warn!(path = %path.display(), %error, "moa capture: append failed");
        }
    }));
}

fn open_capture_file(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.create(true).read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .append(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW);
    }
    #[cfg(not(unix))]
    {
        // On Windows, `append(true)` omits `FILE_WRITE_DATA`, so `File::set_len`
        // fails with access denied during partial-write rollback. Open with
        // `write(true)` instead and seek to EOF under `CAPTURE_WRITE_LOCK`.
        options.write(true);
    }
    options.open(path)
}

fn ends_with_newline(file: &mut File, len: u64) -> std::io::Result<bool> {
    if len == 0 {
        return Ok(true);
    }
    file.seek(SeekFrom::End(-1))?;
    let mut last = [0_u8; 1];
    file.read_exact(&mut last)?;
    Ok(last[0] == b'\n')
}

fn append_line(path: &Path, entry: &Value) -> std::io::Result<()> {
    let mut line = serde_json::to_vec(entry)?;
    line.push(b'\n');
    let _guard = CAPTURE_WRITE_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let mut file = open_capture_file(path)?;
    let original_len = file.metadata()?.len();
    if !ends_with_newline(&mut file, original_len)? {
        line.insert(0, b'\n');
    }
    #[cfg(not(unix))]
    file.seek(SeekFrom::End(0))?;
    if let Err(error) = file.write_all(&line) {
        if let Err(rollback) = file.set_len(original_len) {
            tracing::warn!(
                path = %path.display(),
                %rollback,
                "moa capture: rollback after partial write failed; file may contain a truncated line"
            );
        }
        return Err(error);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use mesh_mixture_of_agents::{
        Draft, GatewayConfig, ModelBackend, ModelEntry, ReferencePolicy, RefinementPolicy,
        SamplingParams, TurnKind, TurnResult, WorkerSummary,
    };
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    fn turn(drafts: Vec<Draft>, synthesized: bool) -> TurnResult {
        TurnResult {
            response_body: json!({
                "choices": [{"message": {"role": "assistant", "content": "synthesized"}}]
            }),
            worker_summaries: vec![WorkerSummary {
                model: "small".into(),
                role: moa::WorkerRole::Generalist,
                succeeded: true,
                elapsed_ms: 10,
                output_kind: None,
                confidence: None,
            }],
            reducer_used: synthesized,
            reducer_attempts: u32::from(synthesized),
            turn_kind: TurnKind::Fanout,
            elapsed_ms: 42,
            synthesized,
            refined: false,
            drafts,
        }
    }

    struct ScriptedBackend {
        replies: Vec<Result<String, String>>,
        calls: AtomicUsize,
    }

    impl ScriptedBackend {
        fn new(replies: Vec<Result<String, String>>) -> Arc<Self> {
            Arc::new(Self {
                replies,
                calls: AtomicUsize::new(0),
            })
        }
    }

    #[async_trait]
    impl ModelBackend for ScriptedBackend {
        async fn chat_completion(
            &self,
            _model: &str,
            _messages: &[Value],
            _tools: Option<&Value>,
            _max_tokens: u32,
            _timeout: Duration,
            _sampling: SamplingParams,
        ) -> Result<Value, String> {
            let idx = self.calls.fetch_add(1, Ordering::Relaxed);
            let reply = self
                .replies
                .get(idx)
                .or_else(|| self.replies.last())
                .cloned()
                .unwrap_or_else(|| Err("no scripted reply".into()));
            reply.map(|content| {
                json!({
                    "choices": [{"message": {"role": "assistant", "content": content}}]
                })
            })
        }
    }

    fn two_worker_config(
        first_backend: Arc<dyn ModelBackend>,
        second_backend: Arc<dyn ModelBackend>,
        refinement_policy: RefinementPolicy,
    ) -> GatewayConfig {
        GatewayConfig {
            backends: vec![first_backend, second_backend],
            models: vec![
                ModelEntry::new("large-a", 0).with_parameter_count_b(Some(32.0)),
                ModelEntry::new("large-b", 1).with_parameter_count_b(Some(14.0)),
            ],
            worker_timeout: Duration::from_secs(5),
            reducer_timeout: Duration::from_secs(5),
            hedge_delay: Duration::from_secs(5),
            first_answer_grace: Duration::from_secs(5),
            strong_patience: Duration::from_secs(5),
            enable_thinking: Some(false),
            actor_candidates: vec![0, 1],
            reference_policy: ReferencePolicy::Never,
            refinement_policy,
        }
    }

    #[test]
    fn answer_turn_pairs_drafts_with_final() {
        let request = json!({"messages": [{"role": "user", "content": "hi"}]});
        let result = turn(
            vec![Draft {
                model: "small".into(),
                role: moa::WorkerRole::Generalist,
                text: "draft".into(),
                confidence: 0.5,
            }],
            true,
        );
        let entry = record(&request, &result).expect("record");
        assert_eq!(entry["drafts"][0]["text"], "draft");
        assert_eq!(entry["final"]["content"], "synthesized");
        assert_eq!(entry["messages"][0]["content"], "hi");
        assert_eq!(entry["synthesized"], true);
        assert_eq!(entry["refined"], false);
        assert_eq!(entry["reducer_used"], true);
        assert_eq!(entry["turn_kind"], "fanout");
    }

    #[test]
    fn turns_without_drafts_or_synthesis_are_skipped() {
        let request = json!({"messages": []});
        assert!(record(&request, &turn(Vec::new(), true)).is_none());
        let non_synthesized = turn(
            vec![Draft {
                model: "small".into(),
                role: moa::WorkerRole::Generalist,
                text: "raw survivor".into(),
                confidence: 0.5,
            }],
            false,
        );
        assert!(record(&request, &non_synthesized).is_none());
    }

    #[test]
    fn failure_body_is_skipped_even_when_marked_synthesized() {
        let request = json!({"messages": [{"role": "user", "content": "hi"}]});
        let mut result = turn(
            vec![Draft {
                model: "small".into(),
                role: moa::WorkerRole::Generalist,
                text: "draft".into(),
                confidence: 0.5,
            }],
            true,
        );
        result.response_body = json!({
            "error": {"message": "failed", "type": "moa_failure", "code": "no_usable_answer"},
            "choices": [{"message": {"role": "assistant", "content": "failed"}, "finish_reason": "error"}]
        });
        assert!(record(&request, &result).is_none());
    }

    #[test]
    fn parse_capture_path_treats_unset_and_empty_as_disabled() {
        assert!(parse_capture_path(None).is_none());
        assert!(parse_capture_path(Some(OsString::new())).is_none());
        assert_eq!(
            parse_capture_path(Some(OsString::from("/tmp/moa.jsonl"))),
            Some(PathBuf::from("/tmp/moa.jsonl"))
        );
    }

    #[tokio::test]
    async fn reducer_failure_fallback_is_not_captured() {
        let first = ScriptedBackend::new(vec![
            Ok("Draft from worker A".into()),
            Err("reducer candidate A failed".into()),
        ]);
        let second = ScriptedBackend::new(vec![
            Ok("Draft from worker B".into()),
            Err("reducer candidate B failed".into()),
        ]);
        let config = two_worker_config(first, second, RefinementPolicy::Never);
        let request = json!({"messages": [{"role": "user", "content": "Explain Rust."}]});

        let result = moa::handle_turn(&config, &request).await;
        assert_eq!(result.drafts.len(), 2);
        assert!(!result.synthesized);
        assert!(!result.reducer_used);
        assert!(record(&request, &result).is_none());
    }

    #[tokio::test]
    async fn reducer_uncertainty_fallback_is_not_captured() {
        let first = ScriptedBackend::new(vec![
            Ok("Draft from worker A".into()),
            Ok("I don't know the answer to that.".into()),
        ]);
        let second = ScriptedBackend::new(vec![Ok("Draft from worker B".into())]);
        let config = two_worker_config(first, second, RefinementPolicy::Never);
        let request = json!({"messages": [{"role": "user", "content": "Explain Rust."}]});

        let result = moa::handle_turn(&config, &request).await;
        assert_eq!(result.drafts.len(), 2);
        assert!(result.reducer_used);
        assert!(!result.synthesized);
        assert!(record(&request, &result).is_none());
    }

    #[tokio::test]
    async fn single_survivor_passthrough_is_not_captured() {
        let first = ScriptedBackend::new(vec![Ok("Only survivor answer".into())]);
        let second = ScriptedBackend::new(vec![Err("worker B down".into())]);
        let config = two_worker_config(first, second, RefinementPolicy::Never);
        let request = json!({"messages": [{"role": "user", "content": "Explain Rust."}]});

        let result = moa::handle_turn(&config, &request).await;
        assert_eq!(result.drafts.len(), 1);
        assert!(!result.synthesized);
        assert!(record(&request, &result).is_none());
    }

    #[tokio::test]
    async fn synthesized_turn_captures_drafts_and_refined_flag() {
        let first = ScriptedBackend::new(vec![
            Ok("Draft A explains ownership.".into()),
            Ok("Synthesized final answer combining ownership and lifetimes.".into()),
        ]);
        let second = ScriptedBackend::new(vec![Ok("Draft B explains borrowing.".into())]);
        let config = two_worker_config(first, second, RefinementPolicy::Never);
        let request = json!({"messages": [{"role": "user", "content": "Explain Rust."}]});

        let result = moa::handle_turn(&config, &request).await;
        assert!(result.synthesized);
        assert!(!result.refined);
        let entry = record(&request, &result).expect("synthesized turn must capture");
        assert_eq!(entry["drafts"].as_array().map(Vec::len), Some(2));
        assert_eq!(entry["synthesized"], true);
        assert_eq!(entry["refined"], false);
        assert_eq!(
            entry["final"]["content"],
            "Synthesized final answer combining ownership and lifetimes."
        );
    }

    #[tokio::test]
    async fn refined_turn_sets_refined_flag_in_capture_record() {
        let first = ScriptedBackend::new(vec![
            Ok("Round 1 draft A: Rust prevents data races at compile time.".into()),
            Ok("Round 2 refined A: Rust prevents data races via ownership and borrowing.".into()),
            Ok("Synthesized refined answer on Rust ownership and thread safety.".into()),
        ]);
        let second = ScriptedBackend::new(vec![
            Ok("Round 1 draft B: Ownership controls memory without garbage collection.".into()),
            Ok("Round 2 refined B: Ownership and lifetimes control memory safely.".into()),
        ]);
        let config = two_worker_config(first, second, RefinementPolicy::Always);
        let request = json!({"messages": [{"role": "user", "content": "Explain Rust."}]});

        let result = moa::handle_turn(&config, &request).await;
        assert!(result.synthesized);
        assert!(result.refined);
        let entry = record(&request, &result).expect("refined synthesized turn must capture");
        assert_eq!(entry["refined"], true);
        assert_eq!(entry["synthesized"], true);
        let drafts = entry["drafts"].as_array().expect("refined drafts array");
        assert_eq!(drafts.len(), 2);
        assert!(drafts.iter().all(|draft| {
            draft["text"]
                .as_str()
                .is_some_and(|text| text.starts_with("Round 2 refined "))
        }));
    }

    #[test]
    fn append_line_prefixes_newline_when_existing_file_lacks_one() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("turns.jsonl");
        std::fs::write(&path, r#"{"existing":true}"#).expect("seed without newline");

        append_line(&path, &json!({"turn": 1})).expect("first append");
        append_line(&path, &json!({"turn": 2})).expect("second append");

        let content = std::fs::read_to_string(&path).expect("read back");
        let parsed: Vec<Value> = content
            .lines()
            .map(|line| serde_json::from_str(line).expect("valid json line"))
            .collect();
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0]["existing"], true);
        assert_eq!(parsed[1]["turn"], 1);
        assert_eq!(parsed[2]["turn"], 2);
    }

    #[cfg(unix)]
    #[test]
    fn append_line_creates_private_file_and_refuses_symlinks() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("private.jsonl");
        append_line(&path, &json!({"turn": 1})).expect("create capture file");

        let mode = std::fs::metadata(&path)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);

        let target = dir.path().join("target.txt");
        std::fs::write(&target, "untouched").expect("seed target");
        let link = dir.path().join("link.jsonl");
        symlink(&target, &link).expect("symlink");

        let err = append_line(&link, &json!({"turn": 2})).expect_err("symlink must fail");
        assert!(err.raw_os_error().is_some());
        assert_eq!(
            std::fs::read_to_string(&target).expect("read target"),
            "untouched"
        );
    }

    static PENDING_CAPTURES_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn pending_capture_guard_bounds_in_flight_writes_and_releases_on_drop() {
        let _serial = PENDING_CAPTURES_TEST_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut guards = Vec::new();
        for _ in 0..MAX_PENDING_CAPTURES {
            guards.push(PendingCaptureGuard::try_acquire().expect("permit under cap"));
        }
        assert!(
            PendingCaptureGuard::try_acquire().is_none(),
            "cap must drop excess pending writes"
        );
        guards.pop();
        let next = PendingCaptureGuard::try_acquire().expect("slot freed after drop");
        drop(next);
        drop(guards);
        assert_eq!(PENDING_CAPTURES.load(Ordering::Acquire), 0);
    }

    #[test]
    fn open_capture_file_supports_rollback_truncation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("rollback.jsonl");
        append_line(&path, &json!({"turn": 1})).expect("seed valid line");
        let original_len = std::fs::metadata(&path).expect("metadata").len();

        let mut file = open_capture_file(&path).expect("open capture file");
        #[cfg(not(unix))]
        file.seek(SeekFrom::End(0)).expect("seek to eof");
        file.write_all(b"{\"truncated\":")
            .expect("simulate partial write");
        file.set_len(original_len)
            .expect("capture handle must allow set_len rollback on all platforms");
        drop(file);

        let content = std::fs::read_to_string(&path).expect("read back");
        assert_eq!(content.lines().count(), 1);
        let parsed: Value = serde_json::from_str(content.trim()).expect("valid json line");
        assert_eq!(parsed["turn"], 1);
    }

    #[test]
    fn disabled_or_unsynthesized_capture_never_spawns_work() {
        let _serial = PENDING_CAPTURES_TEST_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let request = json!({"messages": [{"role": "user", "content": "hi"}]});
        let draft = Draft {
            model: "small".into(),
            role: moa::WorkerRole::Generalist,
            text: "draft".into(),
            confidence: 0.7,
        };

        capture_turn_with(None, &request, &turn(vec![draft.clone()], true), |_| {
            panic!("disabled capture must not spawn");
        });

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("skipped.jsonl");
        capture_turn_with(
            Some(&path),
            &request,
            &turn(vec![draft.clone()], false),
            |_| {
                panic!("unsynthesized turn must not spawn");
            },
        );
        assert!(!path.exists());

        let mut spawned = false;
        capture_turn_with(Some(&path), &request, &turn(vec![draft], true), |job| {
            spawned = true;
            job();
        });
        assert!(spawned, "enabled synthesized turn must spawn capture job");
        assert!(path.exists());
    }
}
