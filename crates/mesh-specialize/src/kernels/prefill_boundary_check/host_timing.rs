//! Opt-in host-time attribution for the boundary check. The recorder is
//! thread-local, only exists while a caller has begun a case, and never touches
//! the report value; the caller prints the returned line to stderr.
use anyhow::{Result, bail};
use serde_json::{Value, json};
use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::time::Instant;

pub const ENV: &str = "MESH_SPECIALIZE_BOUNDARY_HOST_TIMING";
/// CUDA `CU_CTX_SCHED_BLOCKING_SYNC`.
pub const CU_CTX_SCHED_BLOCKING_SYNC: u32 = 0x04;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    On,
    BlockingSync,
}

impl Mode {
    pub const fn enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
    /// `cuCtxCreate_v2` flags. `Off` and `On` keep the existing default (0).
    pub const fn context_flags(self) -> u32 {
        match self {
            Self::BlockingSync => CU_CTX_SCHED_BLOCKING_SYNC,
            Self::Off | Self::On => 0,
        }
    }
    const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::BlockingSync => "blocking-sync",
        }
    }
}

pub fn parse(value: Result<String, std::env::VarError>) -> Result<Mode> {
    match value.as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("off") => Ok(Mode::Off),
        Ok("on") => Ok(Mode::On),
        Ok("blocking-sync") => Ok(Mode::BlockingSync),
        _ => bail!("{ENV} must be off, on or blocking-sync"),
    }
}

/// The process mode, read from the environment exactly once.
pub fn mode() -> Result<Mode> {
    static MODE: OnceLock<Result<Mode, String>> = OnceLock::new();
    MODE.get_or_init(|| parse(std::env::var(ENV)).map_err(|error| format!("{error:#}")))
        .clone()
        .map_err(anyhow::Error::msg)
}

#[derive(Clone, Copy)]
struct Usage {
    utime: f64,
    stime: f64,
}

/// `None` where `/proc` does not exist (non-Linux).
fn usage(path: &str) -> Option<Usage> {
    parse_stat(&std::fs::read_to_string(path).ok()?)
}

/// Fields 14/15 of `/proc/<..>/stat`, in USER_HZ, which the Linux ABI fixes at 100.
fn parse_stat(text: &str) -> Option<Usage> {
    let fields = text
        .rsplit_once(')')?
        .1
        .split_whitespace()
        .collect::<Vec<_>>();
    let seconds = |index: usize| {
        let ticks = fields.get(index)?.parse::<u64>().ok()?;
        Some(ticks as f64 / 100.0)
    };
    Some(Usage {
        utime: seconds(11)?,
        stime: seconds(12)?,
    })
}

struct Mark {
    at: Instant,
    thread: Option<Usage>,
    process: Option<Usage>,
}

impl Mark {
    fn now() -> Self {
        Self {
            at: Instant::now(),
            thread: usage("/proc/thread-self/stat"),
            process: usage("/proc/self/stat"),
        }
    }

    fn split(&self, name: &str) -> Value {
        let wall = self.at.elapsed().as_secs_f64();
        let end = Self::now();
        let delta = |start: Option<Usage>, end: Option<Usage>, field: fn(Usage) -> f64| {
            start.zip(end).map(|(start, end)| field(end) - field(start))
        };
        json!({
            "name": name,
            "wall_s": wall,
            "thread_utime_s": delta(self.thread, end.thread, |u| u.utime),
            "thread_stime_s": delta(self.thread, end.thread, |u| u.stime),
            "process_utime_s": delta(self.process, end.process, |u| u.utime),
            "process_stime_s": delta(self.process, end.process, |u| u.stime),
        })
    }
}

#[derive(Default)]
struct Observe {
    count: u64,
    wall_s: f64,
    sync_s: f64,
    d2h_s: f64,
    d2h_bytes: u64,
}

struct Trial {
    policy: &'static str,
    splits: Vec<Value>,
    observe: Observe,
}

struct Recorder {
    mode: Mode,
    splits: Vec<Value>,
    trials: Vec<Trial>,
    in_trial: bool,
}

impl Recorder {
    fn into_json(self) -> Value {
        let trials = self.trials.into_iter().map(|trial| {
            let o = trial.observe;
            json!({
                "policy": trial.policy,
                "splits": trial.splits,
                "observe": {
                    "count": o.count, "wall_s": o.wall_s, "sync_s": o.sync_s,
                    "d2h_s": o.d2h_s, "persist_s": o.wall_s - o.sync_s - o.d2h_s,
                    "d2h_bytes": o.d2h_bytes,
                },
            })
        });
        json!({
            "schema": "boundary-host-timing-v1",
            "mode": self.mode.name(),
            "ctx_sched_flags": self.mode.context_flags(),
            "usage_source": cfg!(target_os = "linux")
                .then_some("/proc/thread-self/stat and /proc/self/stat, USER_HZ=100"),
            "splits": self.splits,
            "trials": trials.collect::<Vec<_>>(),
        })
    }
}

thread_local! {
    static ACTIVE: RefCell<Option<Recorder>> = const { RefCell::new(None) };
    /// Running (sync seconds, D2H seconds, D2H bytes); observe takes deltas.
    static COUNTERS: Cell<(f64, f64, u64)> = const { Cell::new((0.0, 0.0, 0)) };
}

fn active() -> bool {
    ACTIVE.with_borrow(Option::is_some)
}

fn record(update: impl FnOnce(&mut Recorder)) {
    ACTIVE.with_borrow_mut(|active| {
        if let Some(recorder) = active.as_mut() {
            update(recorder);
        }
    });
}

/// Start recording a case on this thread when the process mode is enabled.
pub fn begin_case() -> Result<()> {
    let mode = mode()?;
    if mode.enabled() {
        begin_case_with(mode);
    }
    Ok(())
}

fn begin_case_with(mode: Mode) {
    ACTIVE.set(Some(Recorder {
        mode,
        splits: Vec::new(),
        trials: Vec::new(),
        in_trial: false,
    }));
}

/// The finished case line, or `None` when no case was being recorded.
pub fn take_case() -> Option<Value> {
    ACTIVE.take().map(Recorder::into_json)
}

/// Time `run` (wall plus usage deltas) into the current trial, or the case.
/// Spans may nest; every value is inclusive of nested spans.
pub fn span<T>(name: &'static str, run: impl FnOnce() -> T) -> T {
    if !active() {
        return run();
    }
    let mark = Mark::now();
    let value = run();
    let split = mark.split(name);
    record(|recorder| match recorder.trials.last_mut() {
        Some(trial) if recorder.in_trial => trial.splits.push(split),
        _ => recorder.splits.push(split),
    });
    value
}

pub struct TrialGuard {
    _private: (),
}

impl Drop for TrialGuard {
    fn drop(&mut self) {
        record(|recorder| recorder.in_trial = false);
    }
}

/// Spans and observes until the guard drops belong to a new `policy` trial.
#[must_use]
pub fn trial(policy: &'static str) -> TrialGuard {
    record(|recorder| {
        recorder.trials.push(Trial {
            policy,
            splits: Vec::new(),
            observe: Observe::default(),
        });
        recorder.in_trial = true;
    });
    TrialGuard { _private: () }
}

fn counted<T>(run: impl FnOnce() -> T, add: impl FnOnce(&mut (f64, f64, u64), f64)) -> T {
    if !active() {
        return run();
    }
    let at = Instant::now();
    let value = run();
    let mut counters = COUNTERS.get();
    add(&mut counters, at.elapsed().as_secs_f64());
    COUNTERS.set(counters);
    value
}

/// Host wait for device completion before a snapshot.
pub fn sync<T>(run: impl FnOnce() -> T) -> T {
    counted(run, |counters, seconds| counters.0 += seconds)
}

/// One device-to-host snapshot read of `bytes`.
pub fn d2h<T>(bytes: usize, run: impl FnOnce() -> T) -> T {
    let bytes = u64::try_from(bytes).unwrap_or(u64::MAX);
    counted(run, |counters, seconds| {
        counters.1 += seconds;
        counters.2 = counters.2.saturating_add(bytes);
    })
}

/// One boundary observation; aggregated per trial. `persist_s` is the rest of
/// its wall time: SHA-256, chunk dedupe/write and manifests.
pub fn observe<T>(run: impl FnOnce() -> T) -> T {
    if !active() {
        return run();
    }
    let before = COUNTERS.get();
    let at = Instant::now();
    let value = run();
    let wall = at.elapsed().as_secs_f64();
    let after = COUNTERS.get();
    record(|recorder| {
        if recorder.in_trial
            && let Some(trial) = recorder.trials.last_mut()
        {
            let o = &mut trial.observe;
            o.count += 1;
            o.wall_s += wall;
            o.sync_s += after.0 - before.0;
            o.d2h_s += after.1 - before.1;
            o.d2h_bytes = o.d2h_bytes.saturating_add(after.2 - before.2);
        }
    });
    value
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::prefill_boundary_check::{
        BoundaryCheckRequest, Failure, Graph, Kv, Path, compare, qualify,
    };

    #[test]
    fn env_parser_accepts_only_off_on_and_blocking_sync() {
        use std::env::VarError;
        assert_eq!(parse(Err(VarError::NotPresent)).unwrap(), Mode::Off);
        assert_eq!(parse(Ok("off".into())).unwrap(), Mode::Off);
        assert_eq!(parse(Ok("on".into())).unwrap(), Mode::On);
        assert_eq!(
            parse(Ok("blocking-sync".into())).unwrap(),
            Mode::BlockingSync
        );
        assert_eq!(Mode::Off.context_flags(), 0);
        assert_eq!(Mode::On.context_flags(), 0);
        assert_eq!(Mode::BlockingSync.context_flags(), 0x04);
        for invalid in ["", "1", "ON", "true", "blocking_sync", " on"] {
            assert!(parse(Ok(invalid.into())).is_err(), "{invalid:?}");
        }
        assert!(parse(Err(VarError::NotUnicode("x".into()))).is_err());
    }

    #[test]
    fn proc_stat_times_skip_a_parenthesized_command_name() {
        let usage = parse_stat("42 (we) ird) S 1 2 3 4 5 6 7 8 9 10 250 50 0").unwrap();
        assert_eq!((usage.utime, usage.stime), (2.5, 0.5));
        assert!(parse_stat("42 (x) S 1").is_none());
    }

    #[test]
    fn report_bytes_do_not_depend_on_an_active_recorder() {
        let request = BoundaryCheckRequest {
            tokens: vec![7; 2049],
            chunk_rows: 2048,
            capacity: 40960,
            output_tokens: 16,
            path: Path::Fresh,
            depth: 4,
            graph: Graph::Auto,
            kv: Kv::Bf16,
            stop_tokens: Vec::new(),
            failure: Failure::None,
        };
        let trial_value = || -> Result<crate::kernels::prefill_boundary_check::Trial> {
            Ok(crate::kernels::prefill_boundary_check::Trial {
                boundaries: vec![],
                continuation: None,
                failure: None,
                retained_primed: false,
                draft_chunk_rows: 2048,
            })
        };
        let off = serde_json::to_vec(&qualify(&request, |_| trial_value()).unwrap()).unwrap();
        assert!(take_case().is_none());
        begin_case_with(Mode::On);
        let on = qualify(&request, |policy| {
            let _trial = trial(compare::policy_name(policy));
            span("prefill", || observe(|| d2h(3, trial_value)))
        })
        .unwrap();
        let line = take_case().unwrap();
        assert_eq!(off, serde_json::to_vec(&on).unwrap());
        assert_eq!(line["mode"], "on");
        assert_eq!(line["trials"][0]["policy"], "run");
        assert_eq!(line["trials"][1]["policy"], "skip");
        assert_eq!(line["trials"][1]["splits"][0]["name"], "prefill");
        assert_eq!(line["trials"][1]["observe"]["count"], 1);
        assert_eq!(line["trials"][1]["observe"]["d2h_bytes"], 3);
        assert_eq!(line["splits"][0]["name"], "compare");
    }
}
