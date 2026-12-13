//! Opt-in capture of committee turns as local distillation pairs.
//!
//! A node that runs the `MoA` committee sees, for every synthesized answer turn,
//! the workers' drafts *and* the synthesized answer the caller received. That
//! pairing is the training signal for a node that learns from its own traffic
//! (`mesh-llm#2575`).
//!
//! Capture is off unless `MESH_MOA_CAPTURE_PATH` names a non-empty file path.
//! The path must reside inside a private directory owned by the service account
//! (`0700` on Unix; an owner-only folder ACL on Windows, where newly created
//! files inherit their DACL from the parent directory). Records are appended as
//! JSON lines, raw and unredacted, to that regular file only: on Unix the file
//! is opened with `O_NOFOLLOW | O_NONBLOCK`, created with mode `0600`, and
//! rejected on the opened handle if it is not a regular file, is owned by
//! another user, or grants any group or world permissions
//! (`mode & 0o077 != 0`); on Windows reparse points
//! and non-regular handles are rejected; and every append holds an exclusive OS
//! file lock across length measurement, write, and partial-write rollback.
//! Nothing is gossiped or sent to a peer; redaction and filtering belong to
//! whatever consumes the file.

use mesh_mixture_of_agents as moa;
use serde_json::{Value, json};
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Environment variable naming the local JSONL file for opt-in turn capture.
pub const CAPTURE_PATH_ENV: &str = "MESH_MOA_CAPTURE_PATH";

/// Cap queued capture writes so stalled disk I/O cannot exhaust Tokio's shared
/// blocking pool (needed by model loading and other host work).
const MAX_PENDING_CAPTURES: usize = 32;

/// How long an append waits for another process to release the capture file
/// before dropping the turn, so a foreign lock holder can't pin blocking-pool
/// threads or stall runtime shutdown.
const CAPTURE_LOCK_WAIT: Duration = Duration::from_secs(2);

/// Queues this process's writers in order; the bounded `try_lock` poll alone
/// would let them race each other and drop turns nobody else is blocking.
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
    PATH.get_or_init(|| {
        let path = parse_capture_path(std::env::var_os(CAPTURE_PATH_ENV));
        if let Some(path) = &path {
            // A variable left in a service environment would otherwise record
            // raw prompts silently until an append fails.
            tracing::warn!(
                path = %path.display(),
                "moa capture: recording raw synthesized turns"
            );
        }
        path
    })
    .as_deref()
}

fn eligible_final_message(result: &moa::TurnResult) -> Option<&Value> {
    if !result.synthesized
        || result.drafts.is_empty()
        || crate::is_failure_body(&result.response_body)
    {
        return None;
    }
    let choice = result
        .response_body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())?;
    if choice.get("finish_reason").and_then(Value::as_str) != Some("stop") {
        return None;
    }
    let message = choice.get("message")?;
    let non_blank = message
        .get("content")
        .and_then(Value::as_str)
        .is_some_and(|text| !text.trim().is_empty());
    non_blank.then_some(message)
}

/// Build one capture record for a completed reducer-synthesized answer turn,
/// moving owned request `messages` and `result.drafts` into the record, or
/// returning `None` for ineligible turns (single-survivor passthrough, tool
/// turns, tool-result turns, reducer failure / uncertainty fallbacks, blank or
/// token-limit-truncated reducer outputs, or error responses).
pub(crate) fn take_record(request: &mut Value, result: &mut moa::TurnResult) -> Option<Value> {
    let final_message = eligible_final_message(result)?.clone();
    let messages = request
        .as_object_mut()
        .and_then(|obj| obj.remove("messages"))
        .filter(Value::is_array)
        .unwrap_or_else(|| Value::Array(Vec::new()));
    let drafts = std::mem::take(&mut result.drafts)
        .into_iter()
        .map(|draft| {
            json!({
                "model": draft.model,
                "role": draft.role.label(),
                "confidence": draft.confidence,
                "truncated": draft.truncated,
                "text": draft.text,
            })
        })
        .collect::<Vec<_>>();
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default();
    Some(json!({
        "ts": ts,
        "messages": messages,
        "drafts": drafts,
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
/// Checks eligibility and reserves a pending-write slot before consuming the
/// request messages and drafts, then runs file I/O on Tokio's blocking pool so
/// slow disk writes never block the committee turn. Capture errors are logged
/// via `tracing::warn!` and never fail the turn.
pub(crate) fn capture_turn(request: &mut Value, result: &mut moa::TurnResult) {
    capture_turn_with(capture_path(), request, result, |job| {
        tokio::task::spawn_blocking(job);
    });
}

fn capture_turn_with(
    path: Option<&Path>,
    request: &mut Value,
    result: &mut moa::TurnResult,
    spawn: impl FnOnce(Box<dyn FnOnce() + Send + 'static>),
) {
    let Some(path) = path else {
        return;
    };
    if eligible_final_message(result).is_none() {
        return;
    }
    let Some(permit) = PendingCaptureGuard::try_acquire() else {
        tracing::warn!(
            path = %path.display(),
            limit = MAX_PENDING_CAPTURES,
            "moa capture: pending write limit reached; dropping turn"
        );
        return;
    };
    let Some(entry) = take_record(request, result) else {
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

fn validate_open_capture_handle(file: &File) -> std::io::Result<std::fs::Metadata> {
    let metadata = file.metadata()?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        if metadata.file_type().is_symlink()
            || metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "capture destination must not be a symlink or reparse point",
            ));
        }
    }
    if !metadata.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "capture destination must be a regular file",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        // SAFETY: `geteuid` has no preconditions and cannot fail.
        let euid = unsafe { libc::geteuid() };
        check_capture_owner(metadata.uid(), euid)?;
        let mode = metadata.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "capture file mode {mode:04o} allows group or other access; expected owner-only permissions"
                ),
            ));
        }
    }
    Ok(metadata)
}

/// A root node with the capture path in a shared directory must not append
/// to a `0600` file another local user planted there.
#[cfg(unix)]
fn check_capture_owner(file_uid: u32, euid: u32) -> std::io::Result<()> {
    if file_uid == euid {
        return Ok(());
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::PermissionDenied,
        format!("capture file is owned by uid {file_uid}, not this process (uid {euid})"),
    ))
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
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        // On Windows, `append(true)` omits `FILE_WRITE_DATA`, so `File::set_len`
        // fails with access denied during partial-write rollback. Open with
        // `write(true)` instead and seek to EOF while holding the OS file lock.
        options
            .write(true)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    #[cfg(not(any(unix, windows)))]
    {
        options.write(true);
    }
    let file = options.open(path)?;
    validate_open_capture_handle(&file)?;
    Ok(file)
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

fn write_locked_record(
    file: &mut File,
    path: &Path,
    mut line: Vec<u8>,
    write_fn: impl FnOnce(&mut File, &[u8]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let original_len = validate_open_capture_handle(file)?.len();
    if !ends_with_newline(file, original_len)? {
        line.insert(0, b'\n');
    }
    #[cfg(not(unix))]
    file.seek(SeekFrom::End(0))?;
    if let Err(error) = write_fn(file, &line) {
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

fn lock_capture_file(file: &File, wait: Duration) -> std::io::Result<()> {
    let deadline = Instant::now() + wait;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(()),
            Err(std::fs::TryLockError::WouldBlock) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(std::fs::TryLockError::WouldBlock) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WouldBlock,
                    "capture file stayed locked by another process; dropping this turn",
                ));
            }
            Err(std::fs::TryLockError::Error(error)) => return Err(error),
        }
    }
}

fn append_line(path: &Path, entry: &Value) -> std::io::Result<()> {
    let mut line = serde_json::to_vec(entry)?;
    line.push(b'\n');
    let _guard = CAPTURE_WRITE_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let mut file = open_capture_file(path)?;
    lock_capture_file(&file, CAPTURE_LOCK_WAIT)?;
    write_locked_record(&mut file, path, line, Write::write_all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use mesh_mixture_of_agents::{
        Draft, GatewayConfig, ModelBackend, ModelEntry, ReferencePolicy, RefinementPolicy,
        SamplingParams, TurnKind, TurnResult, WorkerSummary,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, PoisonError};
    use std::time::Duration;

    fn turn(drafts: Vec<Draft>, synthesized: bool) -> TurnResult {
        TurnResult {
            response_body: json!({
                "choices": [{
                    "message": {"role": "assistant", "content": "synthesized"},
                    "finish_reason": "stop"
                }]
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

    #[derive(Clone)]
    struct ScriptedReply {
        content: String,
        finish_reason: &'static str,
    }

    struct ScriptedBackend {
        replies: Vec<Result<ScriptedReply, String>>,
        calls: AtomicUsize,
    }

    impl ScriptedBackend {
        fn new(replies: Vec<Result<String, String>>) -> Arc<Self> {
            Arc::new(Self {
                replies: replies
                    .into_iter()
                    .map(|item| {
                        item.map(|content| ScriptedReply {
                            content,
                            finish_reason: "stop",
                        })
                    })
                    .collect(),
                calls: AtomicUsize::new(0),
            })
        }

        fn with_finish_reasons(replies: Vec<Result<(String, &'static str), String>>) -> Arc<Self> {
            Arc::new(Self {
                replies: replies
                    .into_iter()
                    .map(|item| {
                        item.map(|(content, finish_reason)| ScriptedReply {
                            content,
                            finish_reason,
                        })
                    })
                    .collect(),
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
            reply.map(|item| {
                json!({
                    "choices": [{
                        "message": {"role": "assistant", "content": item.content},
                        "finish_reason": item.finish_reason
                    }]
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
        let mut request = json!({"messages": [{"role": "user", "content": "hi"}]});
        let mut result = turn(
            vec![Draft {
                model: "small".into(),
                role: moa::WorkerRole::Generalist,
                text: "draft".into(),
                confidence: 0.5,
                truncated: false,
            }],
            true,
        );
        let entry = take_record(&mut request, &mut result).expect("record");
        assert_eq!(entry["drafts"][0]["text"], "draft");
        assert_eq!(entry["final"]["content"], "synthesized");
        assert_eq!(entry["messages"][0]["content"], "hi");
        assert_eq!(entry["synthesized"], true);
        assert_eq!(entry["refined"], false);
        assert_eq!(entry["reducer_used"], true);
        assert_eq!(entry["turn_kind"], "fanout");
        assert!(request.get("messages").is_none(), "messages moved out");
        assert!(result.drafts.is_empty(), "drafts moved out");
    }

    #[tokio::test]
    async fn token_limited_worker_drafts_are_marked_truncated_in_the_record() {
        let first = ScriptedBackend::with_finish_reasons(vec![
            Ok(("Draft A explains ownership but stops mid-".into(), "length")),
            Ok(("Synthesized final answer on ownership.".into(), "stop")),
        ]);
        let second = ScriptedBackend::with_finish_reasons(vec![Ok((
            "Draft B explains borrowing.".into(),
            "stop",
        ))]);
        let config = two_worker_config(first, second, RefinementPolicy::Never);
        let mut request = json!({"messages": [{"role": "user", "content": "Explain Rust."}]});

        let mut result = moa::handle_turn(&config, &request).await;
        assert!(result.synthesized);
        let entry = take_record(&mut request, &mut result).expect("synthesized turn must capture");
        let flags: Vec<(String, bool)> = entry["drafts"]
            .as_array()
            .expect("drafts array")
            .iter()
            .map(|draft| {
                (
                    draft["text"].as_str().unwrap_or_default().to_owned(),
                    draft["truncated"].as_bool().expect("truncated is a bool"),
                )
            })
            .collect();
        assert!(
            flags.contains(&("Draft A explains ownership but stops mid-".to_owned(), true)),
            "token-limited draft must be marked truncated: {flags:?}"
        );
        assert!(
            flags.contains(&("Draft B explains borrowing.".to_owned(), false)),
            "complete draft must not be marked truncated: {flags:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn capture_file_owned_by_another_user_is_refused() {
        assert!(check_capture_owner(1000, 1000).is_ok());
        let err = check_capture_owner(1001, 0).expect_err("root must not append to a planted file");
        assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn turns_without_drafts_or_synthesis_are_skipped() {
        let mut request = json!({"messages": []});
        assert!(take_record(&mut request, &mut turn(Vec::new(), true)).is_none());
        let mut non_synthesized = turn(
            vec![Draft {
                model: "small".into(),
                role: moa::WorkerRole::Generalist,
                text: "raw survivor".into(),
                confidence: 0.5,
                truncated: false,
            }],
            false,
        );
        assert!(take_record(&mut request, &mut non_synthesized).is_none());
    }

    #[test]
    fn failure_body_is_skipped_even_when_marked_synthesized() {
        let mut request = json!({"messages": [{"role": "user", "content": "hi"}]});
        let mut result = turn(
            vec![Draft {
                model: "small".into(),
                role: moa::WorkerRole::Generalist,
                text: "draft".into(),
                confidence: 0.5,
                truncated: false,
            }],
            true,
        );
        result.response_body = json!({
            "error": {"message": "failed", "type": "moa_failure", "code": "no_usable_answer"},
            "choices": [{"message": {"role": "assistant", "content": "failed"}, "finish_reason": "error"}]
        });
        assert!(take_record(&mut request, &mut result).is_none());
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
        let mut request = json!({"messages": [{"role": "user", "content": "Explain Rust."}]});

        let mut result = moa::handle_turn(&config, &request).await;
        assert_eq!(result.drafts.len(), 2);
        assert!(!result.synthesized);
        assert!(!result.reducer_used);
        assert!(take_record(&mut request, &mut result).is_none());
    }

    #[tokio::test]
    async fn reducer_uncertainty_fallback_is_not_captured() {
        let first = ScriptedBackend::new(vec![
            Ok("Draft from worker A".into()),
            Ok("I don't know the answer to that.".into()),
        ]);
        let second = ScriptedBackend::new(vec![Ok("Draft from worker B".into())]);
        let config = two_worker_config(first, second, RefinementPolicy::Never);
        let mut request = json!({"messages": [{"role": "user", "content": "Explain Rust."}]});

        let mut result = moa::handle_turn(&config, &request).await;
        assert_eq!(result.drafts.len(), 2);
        assert!(result.reducer_used);
        assert!(!result.synthesized);
        assert!(take_record(&mut request, &mut result).is_none());
    }

    #[tokio::test]
    async fn single_survivor_passthrough_is_not_captured() {
        let first = ScriptedBackend::new(vec![Ok("Only survivor answer".into())]);
        let second = ScriptedBackend::new(vec![Err("worker B down".into())]);
        let config = two_worker_config(first, second, RefinementPolicy::Never);
        let mut request = json!({"messages": [{"role": "user", "content": "Explain Rust."}]});

        let mut result = moa::handle_turn(&config, &request).await;
        assert_eq!(result.drafts.len(), 1);
        assert!(!result.synthesized);
        assert!(take_record(&mut request, &mut result).is_none());
    }

    #[tokio::test]
    async fn blank_or_token_limit_truncated_reducer_output_is_not_captured() {
        // 1. Blank or whitespace-only final message (e.g. emptied after thinking removal).
        for blank in ["", "   \n\t  "] {
            let mut request = json!({"messages": [{"role": "user", "content": "hi"}]});
            let mut result = turn(
                vec![Draft {
                    model: "small".into(),
                    role: moa::WorkerRole::Generalist,
                    text: "draft".into(),
                    confidence: 0.7,
                    truncated: false,
                }],
                true,
            );
            result.response_body = json!({
                "choices": [{
                    "message": {"role": "assistant", "content": blank},
                    "finish_reason": "stop"
                }]
            });
            assert!(take_record(&mut request, &mut result).is_none());
        }

        // 2. End-to-end reducer hit the token limit (`finish_reason == "length"`).
        let first = ScriptedBackend::with_finish_reasons(vec![
            Ok(("Draft A explains ownership.".into(), "stop")),
            Ok(("Synthesized answer cut off mid-sent".into(), "length")),
        ]);
        let second = ScriptedBackend::with_finish_reasons(vec![Ok((
            "Draft B explains borrowing.".into(),
            "stop",
        ))]);
        let config = two_worker_config(first, second, RefinementPolicy::Never);
        let mut request = json!({"messages": [{"role": "user", "content": "Explain Rust."}]});

        let mut result = moa::handle_turn(&config, &request).await;
        assert!(result.synthesized);
        assert_eq!(
            result
                .response_body
                .pointer("/choices/0/finish_reason")
                .and_then(Value::as_str),
            Some("length")
        );
        assert!(
            take_record(&mut request, &mut result).is_none(),
            "truncated reducer output must not be saved as a training target"
        );
    }

    #[tokio::test]
    async fn synthesized_turn_captures_drafts_and_refined_flag() {
        let first = ScriptedBackend::new(vec![
            Ok("Draft A explains ownership.".into()),
            Ok("Synthesized final answer combining ownership and lifetimes.".into()),
        ]);
        let second = ScriptedBackend::new(vec![Ok("Draft B explains borrowing.".into())]);
        let config = two_worker_config(first, second, RefinementPolicy::Never);
        let mut request = json!({"messages": [{"role": "user", "content": "Explain Rust."}]});

        let mut result = moa::handle_turn(&config, &request).await;
        assert!(result.synthesized);
        assert!(!result.refined);
        let entry = take_record(&mut request, &mut result).expect("synthesized turn must capture");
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
        let mut request = json!({"messages": [{"role": "user", "content": "Explain Rust."}]});

        let mut result = moa::handle_turn(&config, &request).await;
        assert!(result.synthesized);
        assert!(result.refined);
        let entry =
            take_record(&mut request, &mut result).expect("refined synthesized turn must capture");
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
        {
            let mut seed = open_capture_file(&path).expect("create private capture file");
            seed.write_all(br#"{"existing":true}"#)
                .expect("seed without newline");
        }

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
    fn append_line_creates_private_file_and_refuses_symlinks_loose_modes_and_fifos() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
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

        // Existing or rotated files that expose permissions to group/other must be rejected.
        for bad_mode in [0o644, 0o640, 0o604] {
            let loose = dir.path().join(format!("loose-{bad_mode:o}.jsonl"));
            std::fs::write(&loose, "{\"seed\":true}\n").expect("seed loose file");
            std::fs::set_permissions(&loose, std::fs::Permissions::from_mode(bad_mode))
                .expect("chmod loose");
            let err = append_line(&loose, &json!({"turn": 2}))
                .expect_err("group/world-accessible capture file must be rejected");
            assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);
            assert_eq!(
                std::fs::read_to_string(&loose).expect("read loose"),
                "{\"seed\":true}\n"
            );
        }

        // Symlinks must be rejected without touching the target.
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

        // A readerless FIFO must be rejected immediately via O_NONBLOCK + is_file() without blocking.
        let fifo = dir.path().join("pipe.jsonl");
        let c_fifo = CString::new(fifo.as_os_str().as_bytes()).expect("cstr");
        // SAFETY: `c_fifo` points to a valid NUL-terminated path buffer for the duration of the call.
        let rc = unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed");
        let fifo_err = append_line(&fifo, &json!({"turn": 3})).expect_err("fifo must fail");
        assert_eq!(fifo_err.kind(), std::io::ErrorKind::InvalidInput);
    }

    #[test]
    fn append_line_rejects_directory_destination() {
        let dir = tempfile::tempdir().expect("tempdir");
        assert!(append_line(dir.path(), &json!({"turn": 1})).is_err());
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

        // When saturated, `capture_turn_with` reserves a slot before consuming messages or drafts.
        let mut held = Vec::new();
        for _ in 0..MAX_PENDING_CAPTURES {
            held.push(PendingCaptureGuard::try_acquire().expect("saturate cap"));
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("dropped.jsonl");
        let mut request = json!({"messages": [{"role": "user", "content": "preserve on drop"}]});
        let mut result = turn(
            vec![Draft {
                model: "small".into(),
                role: moa::WorkerRole::Generalist,
                text: "draft".into(),
                confidence: 0.8,
                truncated: false,
            }],
            true,
        );
        capture_turn_with(Some(&path), &mut request, &mut result, |_| {
            panic!("saturated queue must drop before spawning");
        });
        assert!(
            request.get("messages").is_some(),
            "backed-up drop must not consume or clone transcript"
        );
        assert_eq!(result.drafts.len(), 1);
        drop(held);
    }

    #[test]
    fn cross_handle_lock_prevents_concurrent_overlap_and_rollback_truncation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("rollback.jsonl");
        append_line(&path, &json!({"turn": 1})).expect("seed first line");

        // A second independent handle (simulating another process) acquires the OS file lock.
        let mut first_handle = open_capture_file(&path).expect("open first handle");
        first_handle.lock().expect("lock first handle");

        let mut second_handle = open_capture_file(&path).expect("open second handle");
        assert!(
            matches!(
                second_handle.try_lock(),
                Err(std::fs::TryLockError::WouldBlock)
            ),
            "OS file lock must exclude another open file description"
        );

        // First handle commits a second record and releases its OS lock.
        write_locked_record(
            &mut first_handle,
            &path,
            b"{\"turn\":2}\n".to_vec(),
            Write::write_all,
        )
        .expect("commit second line under lock");
        first_handle.unlock().expect("unlock first handle");
        drop(first_handle);

        // Second handle now acquires the OS lock, measures post-lock length, writes partial bytes,
        // and fails: rollback must preserve both turn 1 and turn 2 intact.
        second_handle
            .lock()
            .expect("lock second handle after release");
        let err = write_locked_record(
            &mut second_handle,
            &path,
            b"{\"turn\":3}\n".to_vec(),
            |f, _buf| {
                f.write_all(b"{\"truncated\":")?;
                Err(std::io::Error::other("simulated disk full"))
            },
        )
        .expect_err("simulated write failure must propagate");
        assert!(err.to_string().contains("simulated disk full"));
        drop(second_handle);

        let content = std::fs::read_to_string(&path).expect("read back");
        let parsed: Vec<Value> = content
            .lines()
            .map(|line| serde_json::from_str(line).expect("valid json line"))
            .collect();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0]["turn"], 1);
        assert_eq!(parsed[1]["turn"], 2);
    }

    #[test]
    fn lock_wait_is_bounded_when_another_handle_holds_the_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("held.jsonl");
        append_line(&path, &json!({"turn": 1})).expect("seed");

        let holder = open_capture_file(&path).expect("open holder");
        holder.lock().expect("holder takes the lock");
        let waiter = open_capture_file(&path).expect("open waiter");
        let started = std::time::Instant::now();
        let err = lock_capture_file(&waiter, Duration::from_millis(100))
            .expect_err("a held lock must time out");
        assert_eq!(err.kind(), std::io::ErrorKind::WouldBlock);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "waited {:?}",
            started.elapsed()
        );

        holder.unlock().expect("holder releases");
        lock_capture_file(&waiter, Duration::from_millis(100)).expect("free lock is taken");
        waiter.unlock().expect("waiter releases");

        // A lock released partway through the wait is picked up, not dropped.
        holder.lock().expect("holder locks again");
        let release = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            holder.unlock().expect("holder releases mid-wait");
        });
        lock_capture_file(&waiter, Duration::from_secs(5)).expect("lock freed mid-wait is taken");
        release.join().expect("release thread");
    }

    #[test]
    fn disabled_or_unsynthesized_capture_never_spawns_work() {
        let _serial = PENDING_CAPTURES_TEST_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let draft = Draft {
            model: "small".into(),
            role: moa::WorkerRole::Generalist,
            text: "draft".into(),
            confidence: 0.7,
            truncated: false,
        };

        let mut req_disabled = json!({"messages": [{"role": "user", "content": "hi"}]});
        let mut turn_disabled = turn(vec![draft.clone()], true);
        capture_turn_with(None, &mut req_disabled, &mut turn_disabled, |_| {
            panic!("disabled capture must not spawn");
        });

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("skipped.jsonl");
        let mut req_unsynth = json!({"messages": [{"role": "user", "content": "hi"}]});
        let mut turn_unsynth = turn(vec![draft.clone()], false);
        capture_turn_with(Some(&path), &mut req_unsynth, &mut turn_unsynth, |_| {
            panic!("unsynthesized turn must not spawn");
        });
        assert!(!path.exists());

        let mut spawned = false;
        let mut req_ok = json!({"messages": [{"role": "user", "content": "hi"}]});
        let mut turn_ok = turn(vec![draft], true);
        capture_turn_with(Some(&path), &mut req_ok, &mut turn_ok, |job| {
            spawned = true;
            job();
        });
        assert!(spawned, "enabled synthesized turn must spawn capture job");
        assert!(path.exists());
    }
}
