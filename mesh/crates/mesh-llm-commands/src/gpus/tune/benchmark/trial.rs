// Trial execution and lifecycle management.

use super::streaming;
use super::trial_config;
use super::{
    TuneBenchmarkCandidate, TuneBenchmarkRunRequest, TuneBenchmarkTimingStats, TuneBenchmarkTrial,
    TuneBenchmarkTrialStatus,
};
use crate::gpus::tune_apply::PreparedTunePlan;
#[cfg(unix)]
use nix::sys::signal::{Signal, kill};
#[cfg(unix)]
use nix::unistd::Pid;

const MAX_TRIAL_PORT_RETRIES: usize = 3;
const PORT_BIND_ERROR_HINTS: [&str; 6] = [
    "address already in use",
    "failed to bind",
    "os error 98",
    "os error 10048",
    "address in use",
    "could not bind",
];

/// Model ref the benchmark tune trial request sends to the trial child.
///
/// The trial child serves exactly one model, registered under
/// [`crate::gpus::tune_apply::appended_model_ref`]. The request must name that
/// concrete model rather than the `model:auto` directive: the mesh host's
/// auto-routing path force-injects `mesh_hooks: true` for auto-routed chat
/// requests (`build_mesh_request_plan`: `if is_auto_request {
/// inject_skippy_hooks_flag(raw, true) }`), and that hook injection enables
/// generation hooks, which stand down the batched native-MTP verify path
/// (skippy-serving admits the batched MTP span only while
/// `!generation_hooks_active`). Naming the concrete model keeps the request
/// off that path so an MTP sweep measures the intended MTP implementation
/// instead of the serial fallback (issue #2192).
pub(crate) fn trial_chat_request_model(prepared: &PreparedTunePlan) -> String {
    crate::gpus::tune_apply::appended_model_ref(&prepared.target)
}

pub(crate) fn run_trial(
    request: &TuneBenchmarkRunRequest<'_>,
    prepared: &PreparedTunePlan,
    index: usize,
    candidate: TuneBenchmarkCandidate,
) -> TuneBenchmarkTrial {
    match run_trial_inner(request, prepared, index, &candidate) {
        Ok(success) => success,
        Err(error) => TuneBenchmarkTrial {
            candidate,
            status: TuneBenchmarkTrialStatus::Failed,
            completion_tokens: None,
            elapsed_ms: None,
            decode_tok_s: None,
            ttft_ms: None,
            decode_only_tok_s: None,
            prefill: None,
            timings: None,
            log_path: None,
            error: Some(error.to_string()),
        },
    }
}

/// Client for the trial child's API on 127.0.0.1, with the settings of
/// `local_http_client_builder` (async only): no TLS roots, so no CA bundle is
/// needed, no proxy, no redirects.
pub(crate) fn trial_http_client(
    timeout: std::time::Duration,
) -> reqwest::Result<reqwest::blocking::Client> {
    reqwest::blocking::Client::builder()
        .tls_certs_only([])
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .timeout(timeout)
        .build()
}

pub(crate) fn run_trial_inner(
    request: &TuneBenchmarkRunRequest<'_>,
    prepared: &PreparedTunePlan,
    index: usize,
    candidate: &TuneBenchmarkCandidate,
) -> anyhow::Result<TuneBenchmarkTrial> {
    anyhow::ensure!(
        request.max_tokens > 0,
        "--max-tokens must be greater than zero"
    );
    let mut timings = TrialTimingRecorder::new();
    let setup_started = std::time::Instant::now();
    let trial_dir = create_trial_dir(prepared, index)?;
    let config_path = trial_dir.join("config.toml");
    let log_path = trial_dir.join("serve.log");
    std::fs::write(
        &config_path,
        trial_config(request.config, prepared, candidate)?,
    )?;

    let request_timeout = std::time::Duration::from_secs(request.request_timeout_secs.max(1));
    let client = trial_http_client(request_timeout)?;
    timings.setup_ms = elapsed_ms_since(setup_started);

    let mut attempts = 0;
    loop {
        let port = reserve_local_port()?;
        let console = reserve_local_port()?;
        let mut child = TrialChild::spawn(
            &config_path,
            &log_path,
            port,
            console,
            request.debug_telemetry,
        )?;

        let readiness_started = std::time::Instant::now();
        let readiness_result = wait_for_trial_ready(TrialReadinessWait {
            client: &client,
            child: &mut child,
            log_path: &log_path,
            port,
            prompt: request.prompt,
            startup_timeout_secs: request.startup_timeout_secs,
            request_timeout,
            readiness_attempts: &mut timings.readiness_attempts,
        });
        timings.readiness_ms = elapsed_ms_since(readiness_started);
        if let Err(error) = readiness_result {
            if should_retry_with_new_ports(error.as_ref(), &log_path)
                && attempts + 1 < MAX_TRIAL_PORT_RETRIES
            {
                record_shutdown(&mut child, &mut timings);
                attempts += 1;
                continue;
            }
            return Ok(finish_failed_trial(
                candidate,
                &log_path,
                &mut timings,
                &mut child,
                error,
            ));
        }

        let request_model = trial_chat_request_model(prepared);
        let started = std::time::Instant::now();
        let response_result = send_chat_request_with_watchdog(
            &client,
            &mut child,
            port,
            &request_model,
            request.prompt,
            request.max_tokens,
            request_timeout,
        );
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        timings.request_ms = Some(elapsed_ms);
        let outcome = match response_result {
            Ok(outcome) => outcome,
            Err(error) => {
                return Ok(finish_failed_trial(
                    candidate,
                    &log_path,
                    &mut timings,
                    &mut child,
                    error,
                ));
            }
        };
        let completion_tokens = outcome.completion_tokens;
        if completion_tokens == 0 {
            return Ok(finish_failed_trial(
                candidate,
                &log_path,
                &mut timings,
                &mut child,
                anyhow::anyhow!("chat completion returned zero completion tokens"),
            ));
        }
        let decode_tok_s = completion_tokens as f64 / (elapsed_ms / 1000.0);
        let decode_only_tok_s =
            streaming::decode_only_tok_s(completion_tokens, elapsed_ms, outcome.ttft_ms);
        record_shutdown(&mut child, &mut timings);

        return Ok(TuneBenchmarkTrial {
            candidate: candidate.clone(),
            status: TuneBenchmarkTrialStatus::Succeeded,
            completion_tokens: Some(completion_tokens),
            elapsed_ms: Some(elapsed_ms),
            decode_tok_s: Some(decode_tok_s),
            ttft_ms: outcome.ttft_ms,
            decode_only_tok_s,
            prefill: outcome.prefill,
            timings: Some(timings.snapshot()),
            log_path: Some(log_path.display().to_string()),
            error: None,
        });
    }
}

pub(crate) struct TrialTimingRecorder {
    trial_started: std::time::Instant,
    setup_ms: f64,
    readiness_ms: f64,
    request_ms: Option<f64>,
    shutdown_ms: Option<f64>,
    readiness_attempts: u32,
}

impl TrialTimingRecorder {
    fn new() -> Self {
        Self {
            trial_started: std::time::Instant::now(),
            setup_ms: 0.0,
            readiness_ms: 0.0,
            request_ms: None,
            shutdown_ms: None,
            readiness_attempts: 0,
        }
    }

    fn snapshot(&self) -> TuneBenchmarkTimingStats {
        TuneBenchmarkTimingStats {
            total_ms: elapsed_ms_since(self.trial_started),
            setup_ms: self.setup_ms,
            readiness_ms: self.readiness_ms,
            request_ms: self.request_ms,
            shutdown_ms: self.shutdown_ms,
            readiness_attempts: self.readiness_attempts,
        }
    }
}

pub(crate) fn elapsed_ms_since(started: std::time::Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

pub(crate) fn record_shutdown(child: &mut TrialChild, timings: &mut TrialTimingRecorder) {
    let shutdown_started = std::time::Instant::now();
    child.shutdown();
    timings.shutdown_ms = Some(elapsed_ms_since(shutdown_started));
}

pub(crate) fn finish_failed_trial(
    candidate: &TuneBenchmarkCandidate,
    log_path: &std::path::Path,
    timings: &mut TrialTimingRecorder,
    child: &mut TrialChild,
    error: impl std::fmt::Display,
) -> TuneBenchmarkTrial {
    record_shutdown(child, timings);
    failed_trial_with_evidence(candidate, log_path, timings.snapshot(), error)
}

pub(crate) fn failed_trial_with_evidence(
    candidate: &TuneBenchmarkCandidate,
    log_path: &std::path::Path,
    timings: TuneBenchmarkTimingStats,
    error: impl std::fmt::Display,
) -> TuneBenchmarkTrial {
    TuneBenchmarkTrial {
        candidate: candidate.clone(),
        status: TuneBenchmarkTrialStatus::Failed,
        completion_tokens: None,
        elapsed_ms: timings.request_ms,
        decode_tok_s: None,
        ttft_ms: None,
        decode_only_tok_s: None,
        prefill: None,
        timings: Some(timings),
        log_path: Some(log_path.display().to_string()),
        error: Some(error.to_string()),
    }
}

pub(crate) struct TrialChild {
    child: std::process::Child,
}

impl TrialChild {
    fn spawn(
        config_path: &std::path::Path,
        log_path: &std::path::Path,
        port: u16,
        console: u16,
        debug_telemetry: bool,
    ) -> anyhow::Result<Self> {
        let exe = std::env::current_exe()?;
        let log = std::fs::File::create(log_path)?;
        let stderr = log.try_clone()?;
        let child = build_trial_child_command(&exe, config_path, port, console, debug_telemetry)
            .stdout(std::process::Stdio::from(log))
            .stderr(std::process::Stdio::from(stderr))
            .spawn()?;
        Ok(Self { child })
    }

    fn shutdown(&mut self) {
        terminate_child(&mut self.child);
    }
}

impl Drop for TrialChild {
    fn drop(&mut self) {
        terminate_child(&mut self.child);
    }
}

pub(crate) fn build_trial_child_command(
    exe: &std::path::Path,
    config_path: &std::path::Path,
    port: u16,
    console: u16,
    debug_telemetry: bool,
) -> std::process::Command {
    let mut command = std::process::Command::new(exe);
    // A tune sweep spawns one full `serve` per candidate — up to
    // MAX_BENCHMARK_TRIALS_PER_TARGET of them on one machine — so without
    // this a single `gpus tune` would report hundreds of node sessions,
    // hardware profiles and model loads that nobody started. These children
    // are measurement apparatus, not nodes. `MESH_LLM_ANALYTICS` is the
    // documented top-precedence control, which is exactly what it is for.
    command.env("MESH_LLM_ANALYTICS", "0");
    // A trial is a private node. With the saved key, the first one after a
    // public run would rotate the identity: delete the node key, the Nostr key
    // and the mesh membership of the user's own node.
    command.env("MESH_LLM_EPHEMERAL_KEY", "1");
    // A later trial would restore the prompt an earlier one saved to disk.
    command.env("MESH_LLM_KV_CACHE_DISK", "off");
    if debug_telemetry {
        command.arg("--debug").env("SKIPPY_TELEMETRY_STDERR", "1");
    }
    command
        .arg("--config")
        .arg(config_path)
        .arg("--port")
        .arg(port.to_string())
        .arg("--console")
        .arg(console.to_string())
        .arg("--log-format")
        .arg("json")
        .arg("--headless")
        .arg("serve");
    command
}

pub(crate) fn terminate_child(child: &mut std::process::Child) {
    if matches!(child.try_wait(), Ok(Some(_))) {
        return;
    }
    #[cfg(unix)]
    {
        if let Ok(pid) = i32::try_from(child.id()) {
            let pid = Pid::from_raw(pid);
            if kill(pid, Signal::SIGTERM).is_err() {
                let _ = child.kill();
            }
        } else {
            let _ = child.kill();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = child.kill();
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while std::time::Instant::now() < deadline {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    let _ = child.kill();
    let _ = child.wait();
}

pub(crate) struct TrialReadinessWait<'a> {
    client: &'a reqwest::blocking::Client,
    child: &'a mut TrialChild,
    log_path: &'a std::path::Path,
    port: u16,
    prompt: &'a str,
    startup_timeout_secs: u64,
    request_timeout: std::time::Duration,
    readiness_attempts: &'a mut u32,
}

/// As large as the measured prompt but with a different first character, so that
/// request doesn't restore this one (issue #2194). `cached_tokens` shows if some was.
fn warmup_prompt(prompt: &str) -> String {
    let marker = if prompt.trim_start().starts_with('(') {
        "warmup:"
    } else {
        "(warmup)"
    };
    format!("{marker} {prompt}")
}

pub(crate) fn wait_for_trial_ready(wait: TrialReadinessWait<'_>) -> anyhow::Result<()> {
    let deadline = std::time::Instant::now()
        + std::time::Duration::from_secs(wait.startup_timeout_secs.max(1));
    let mut last_error = String::new();
    let prompt = warmup_prompt(wait.prompt);
    while std::time::Instant::now() < deadline {
        if let Some(status) = wait.child.child.try_wait()? {
            if let Some(error) = trial_startup_failure_from_log(wait.log_path) {
                anyhow::bail!("trial startup failed: {error}");
            }
            anyhow::bail!("trial server exited before readiness: {status}");
        }
        if let Some(error) = trial_startup_failure_from_log(wait.log_path) {
            anyhow::bail!("trial startup failed: {error}");
        }
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        let attempt_timeout = std::cmp::min(wait.request_timeout, remaining);
        *wait.readiness_attempts += 1;
        match send_chat_request_with_watchdog(
            wait.client,
            wait.child,
            wait.port,
            "auto",
            &prompt,
            1,
            attempt_timeout,
        ) {
            Ok(_) => return Ok(()),
            Err(error) => last_error = error.to_string(),
        }
        if let Some(error) = trial_startup_failure_from_log(wait.log_path) {
            anyhow::bail!("trial startup failed: {error}");
        }
        std::thread::sleep(std::time::Duration::from_secs(2));
    }
    anyhow::bail!("trial server did not become ready: {last_error}");
}

pub(crate) fn trial_startup_failure_from_log(log_path: &std::path::Path) -> Option<String> {
    let contents = std::fs::read_to_string(log_path).ok()?;
    contents
        .lines()
        .rev()
        .take(200)
        .find_map(trial_startup_failure_from_log_line)
}

pub(crate) fn trial_startup_failure_from_log_line(line: &str) -> Option<String> {
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(line)
        && let Some(message) = value.get("message").and_then(|value| value.as_str())
        && names_startup_failure(message)
    {
        return Some(message.to_string());
    }
    names_startup_failure(line).then(|| line.trim().to_string())
}

/// A trial runs alone, so a node that waits for a peer never becomes ready.
fn names_startup_failure(message: &str) -> bool {
    message.contains("Failed to start model")
        || message.contains(mesh_llm_events::WAITING_FOR_SPLIT_PEER)
}

pub(crate) fn send_chat_request_with_watchdog(
    client: &reqwest::blocking::Client,
    child: &mut TrialChild,
    port: u16,
    model: &str,
    prompt: &str,
    max_tokens: u32,
    timeout: std::time::Duration,
) -> anyhow::Result<streaming::TrialChatOutcome> {
    let client = client.clone();
    let prompt = prompt.to_string();
    let model = model.to_string();
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(streaming::send_chat_request(
            &client, port, &model, &prompt, max_tokens,
        ));
    });

    match receiver.recv_timeout(timeout.max(std::time::Duration::from_secs(1))) {
        Ok(result) => result,
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            child.shutdown();
            anyhow::bail!(
                "chat completion exceeded request timeout of {}s",
                timeout.as_secs().max(1)
            );
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            anyhow::bail!("chat completion worker exited without a response")
        }
    }
}

fn should_retry_with_new_ports(
    error: &(dyn std::error::Error + 'static),
    log_path: &std::path::Path,
) -> bool {
    if error_string_is_port_bind_error(&error.to_string()) {
        return true;
    }
    trial_startup_failure_from_log(log_path)
        .is_some_and(|line| error_string_is_port_bind_error(&line))
}

fn error_string_is_port_bind_error(value: &str) -> bool {
    let lower = value.to_ascii_lowercase();
    PORT_BIND_ERROR_HINTS
        .iter()
        .any(|hint| lower.contains(hint))
}

pub(crate) fn create_trial_dir(
    prepared: &PreparedTunePlan,
    index: usize,
) -> anyhow::Result<std::path::PathBuf> {
    let base = std::env::temp_dir().join("mesh-llm-tune");
    let mut dir = base.join(sanitize_path_component(
        &prepared.target.canonical_model_ref,
    ));
    dir.push(format!(
        "{}-{}-{index}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos(),
        std::process::id(),
    ));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

pub(crate) fn reserve_local_port() -> anyhow::Result<u16> {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0))?;
    Ok(listener.local_addr()?.port())
}

pub(crate) fn sanitize_path_component(value: &str) -> String {
    value
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '.' | '-' | '_') {
                character
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};

    /// Answers `requests` chat completions and returns the prompts they sent.
    fn serve_chat_completions(listener: std::net::TcpListener, requests: usize) -> Vec<String> {
        (0..requests)
            .map(|_| {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream);
                let mut body_len = 0;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line.trim().is_empty() {
                        break;
                    }
                    let line = line.to_ascii_lowercase();
                    if let Some(value) = line.strip_prefix("content-length:") {
                        body_len = value.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; body_len];
                reader.read_exact(&mut body).unwrap();
                let events = r#"data: {"choices":[],"usage":{"completion_tokens":1}}"#;
                write!(
                    reader.get_mut(),
                    "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{events}",
                    events.len()
                )
                .unwrap();
                let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
                body["messages"][0]["content"].as_str().unwrap().to_string()
            })
            .collect()
    }

    #[test]
    fn warmup_prompt_never_starts_like_the_measured_prompt() {
        for prompt in [
            "Write a paragraph.",
            "warmup: write a paragraph.",
            "(warmup) Write a paragraph.",
            "(warmup) (warmup) (warmup)",
            " (chat templates may trim this)",
        ] {
            let warmup = warmup_prompt(prompt);
            assert_ne!(
                warmup.chars().next(),
                prompt.trim_start().chars().next(),
                "{warmup:?} starts like {prompt:?}"
            );
            assert!(warmup.ends_with(prompt));
        }
    }

    #[test]
    fn readiness_leaves_the_measured_prompt_out_of_the_prefix_cache() {
        // An argument, because the environment can be inherited. The test runner
        // takes it for one more test name, which matches nothing.
        const CHILD: &str = "stand-in-for-a-running-serve";
        if std::env::args().any(|arg| arg == CHILD) {
            // Runs until the parent kills it.
            let _ = std::io::stdin().read_to_end(&mut Vec::new());
            return;
        }
        let mut child = TrialChild {
            child: std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "gpus::tune::benchmark::trial::tests::readiness_leaves_the_measured_prompt_out_of_the_prefix_cache",
                    CHILD,
                ])
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::null())
                .spawn()
                .unwrap(),
        };
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || serve_chat_completions(listener, 2));
        let client = reqwest::blocking::Client::builder()
            .no_proxy()
            .tls_certs_only([])
            .build()
            .unwrap();
        let timeout = std::time::Duration::from_secs(60);
        let prompt = "Write a concise paragraph about distributed GPU inference.";

        wait_for_trial_ready(TrialReadinessWait {
            client: &client,
            child: &mut child,
            log_path: std::path::Path::new("no-such-log"),
            port,
            prompt,
            startup_timeout_secs: 60,
            request_timeout: timeout,
            readiness_attempts: &mut 0,
        })
        .unwrap();
        send_chat_request_with_watchdog(&client, &mut child, port, "model", prompt, 8, timeout)
            .unwrap();

        let prompts = server.join().unwrap();
        assert_eq!(prompts[1], prompt);
        let shared = prompts[0]
            .chars()
            .zip(prompts[1].chars())
            .take_while(|(left, right)| left == right)
            .count();
        assert_eq!(
            shared, 0,
            "readiness sent {:?}, so {shared} characters of the measured prompt were already cached",
            prompts[0]
        );
        assert!(
            prompts[0].len() >= prompt.len(),
            "readiness must still warm up a prompt of the measured size"
        );
    }
}
