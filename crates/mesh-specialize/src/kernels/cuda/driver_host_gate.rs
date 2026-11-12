//! Diagnostic ordered host gate; callback never calls CUDA or waits on GPU work.
//! Keep GateFlight with backend owners. Release before every drain; the external
//! supervisor must bound a stuck/error context by terminating the isolated child.

use super::Context;
use anyhow::{Result, ensure};
use std::{
    cell::Cell,
    ffi::c_void,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Condvar, Mutex, MutexGuard},
    time::Duration,
};

#[derive(Default)]
struct Flags {
    submitted: bool,
    entered: bool,
    released: bool,
    returned: bool,
    watchdog: WatchdogReport,
}

#[derive(Default)]
struct State {
    flags: Mutex<Flags>,
    changed: Condvar,
}

impl State {
    fn lock(&self) -> MutexGuard<'_, Flags> {
        self.flags.lock().unwrap_or_else(|error| error.into_inner())
    }

    fn release(&self) {
        let mut flags = self.lock();
        flags.released = true;
        flags.watchdog.release_cause.get_or_insert("controller");
        drop(flags);
        self.changed.notify_all();
    }

    fn fail(&self, cause: &'static str) {
        let mut flags = self.lock();
        if flags.watchdog.failure.is_none() {
            flags.watchdog.failure = Some(cause);
            flags.watchdog.release_cause = Some(cause);
        }
        flags.released = true;
        drop(flags);
        self.changed.notify_all();
    }

    fn check(&self) -> Result<()> {
        let report = self.lock().watchdog;
        ensure!(
            report.failure.is_none(),
            "host watchdog released after failure: failure={:?}, release_cause={:?}, armed={}, retired={}, joined={}",
            report.failure,
            report.release_cause,
            report.armed,
            report.retired,
            report.joined
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub(in super::super) struct WatchdogReport {
    pub armed: bool,
    pub retired: bool,
    pub joined: bool,
    pub release_cause: Option<&'static str>,
    pub failure: Option<&'static str>,
}

#[derive(Clone, Copy)]
enum Supervision {
    Retired,
    Failed(&'static str),
}

pub(in super::super) struct Watchdog {
    state: Arc<State>,
    command: Option<std::sync::mpsc::Sender<Supervision>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

fn supervision_outcome(state: &State, outcome: Supervision) {
    match outcome {
        Supervision::Retired => state.lock().watchdog.retired = true,
        Supervision::Failed(cause) => state.fail(cause),
    }
}

fn supervise(
    state: Arc<State>,
    command: std::sync::mpsc::Receiver<Supervision>,
    armed: std::sync::mpsc::Sender<()>,
    deadline: Duration,
) {
    state.lock().watchdog.armed = true;
    if armed.send(()).is_err() {
        state.fail("arming_failed");
        return;
    }
    let outcome = match command.recv_timeout(deadline) {
        Ok(outcome) => outcome,
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Supervision::Failed("deadline"),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            Supervision::Failed("controller_disconnected")
        }
    };
    supervision_outcome(&state, outcome);
}

impl Watchdog {
    fn start(
        state: Arc<State>,
        spawn: impl FnOnce(
            Arc<State>,
            std::sync::mpsc::Receiver<Supervision>,
            std::sync::mpsc::Sender<()>,
        ) -> std::io::Result<std::thread::JoinHandle<()>>,
    ) -> Result<Self> {
        let (command, receiver) = std::sync::mpsc::channel();
        let (armed, acknowledgement) = std::sync::mpsc::channel();
        let worker = match spawn(Arc::clone(&state), receiver, armed) {
            Ok(worker) => worker,
            Err(error) => {
                state.fail("spawn_failed");
                return Err(error.into());
            }
        };
        let mut watchdog = Self {
            state,
            command: Some(command),
            worker: Some(worker),
        };
        if acknowledgement
            .recv_timeout(Duration::from_secs(5))
            .is_err()
        {
            watchdog.stop(Supervision::Failed("arming_failed"));
            anyhow::bail!("host watchdog did not acknowledge arming");
        }
        watchdog.state.check()?;
        Ok(watchdog)
    }

    fn stop(&mut self, outcome: Supervision) {
        if let Supervision::Failed(cause) = outcome {
            self.state.fail(cause);
        }
        if let Some(command) = self.command.take()
            && command.send(outcome).is_err()
        {
            self.state.fail("worker_disconnected");
        }
        if let Some(worker) = self.worker.take() {
            let result = worker.join();
            self.state.lock().watchdog.joined = true;
            if result.is_err() {
                self.state.fail("worker_panicked");
            }
        }
    }

    /// Called only after physical event/context retirement, never merely release.
    pub(in super::super) fn retired(&mut self) -> Result<WatchdogReport> {
        ensure!(self.worker.is_some(), "watchdog already joined");
        self.stop(Supervision::Retired);
        self.state.check()?;
        let report = self.state.lock().watchdog;
        ensure!(
            report.armed && report.retired && report.joined,
            "incomplete watchdog retirement"
        );
        Ok(report)
    }

    /// Fail and release before error cleanup can wait for CUDA readers.
    pub(in super::super) fn abort(&mut self, cause: &'static str) {
        self.stop(Supervision::Failed(cause));
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        if self.worker.is_some() {
            self.abort("controller_dropped");
        }
    }
}

/// Sendable host state only: no stream, context, CUDA pointers, or driver calls.
pub(in super::super) struct ReleaseHandle(Arc<State>);

impl ReleaseHandle {
    pub(in super::super) fn arm_watchdog(&self, deadline: Duration) -> Result<Watchdog> {
        ensure!(!deadline.is_zero(), "watchdog deadline must be positive");
        Watchdog::start(Arc::clone(&self.0), move |state, command, armed| {
            std::thread::Builder::new()
                .name("cuda-gate-release".into())
                .spawn(move || supervise(state, command, armed, deadline))
        })
    }

    pub(in super::super) fn check_watchdog(&self) -> Result<()> {
        self.0.check()
    }

    #[cfg(test)]
    fn watchdog_report(&self) -> WatchdogReport {
        self.0.lock().watchdog
    }

    pub(in super::super) fn release(&self) {
        self.0.release();
    }

    /// Bounded condition-variable subscription, not a sleep or GPU poll.
    pub(in super::super) fn wait_entered(&self, timeout: Duration) -> Result<()> {
        let (flags, _) = self
            .0
            .changed
            .wait_timeout_while(self.0.lock(), timeout, |flags| !flags.entered)
            .unwrap_or_else(|error| error.into_inner());
        let entered = flags.entered;
        drop(flags);
        if !entered {
            self.release();
        }
        ensure!(entered, "host gate callback did not enter before deadline");
        self.check_watchdog()
    }

    /// Callback's last host-state action, not authority to free userdata. The
    /// context drain in GateFlight remains the physical retirement authority.
    pub(in super::super) fn returned(&self) -> bool {
        self.0.lock().returned
    }
}

impl Drop for ReleaseHandle {
    fn drop(&mut self) {
        self.release();
    }
}

pub(in super::super) struct HostGate(Arc<State>);

impl HostGate {
    pub(in super::super) fn new() -> (Self, ReleaseHandle) {
        let state = Arc::new(State::default());
        (Self(Arc::clone(&state)), ReleaseHandle(state))
    }

    pub(in super::super) fn prepare<'ctx>(
        &self,
        context: &'ctx Context,
    ) -> Result<GateFlight<'ctx>> {
        let mut flags = self.0.lock();
        ensure!(!flags.submitted, "host gate may be submitted only once");
        flags.submitted = true;
        drop(flags);
        // The flight owns this raw Arc, not the callback: a context error can
        // skip callback entirely. Never reconstruct ownership in the trampoline.
        let userdata = Arc::into_raw(Arc::clone(&self.0));
        Ok(GateFlight {
            context,
            userdata,
            claimed: Cell::new(false),
        })
    }
}

impl Drop for HostGate {
    fn drop(&mut self) {
        self.0.release();
    }
}

/// Owns the raw callback reference and borrows only its thread-bound context.
/// No self-reference to a movable backend/stream; retirement drains the context.
pub(in super::super) struct GateFlight<'ctx> {
    context: &'ctx Context,
    userdata: *const State,
    claimed: Cell<bool>,
}

impl GateFlight<'_> {
    pub(super) fn context(&self) -> &Context {
        self.context
    }

    pub(super) fn claim(&self) -> Result<*mut c_void> {
        ensure!(
            !self.userdata.is_null() && !self.claimed.replace(true),
            "host gate flight may be enqueued only once"
        );
        Ok(self.userdata.cast_mut().cast())
    }

    pub(in super::super) fn release(&self) {
        if !self.userdata.is_null() {
            // SAFETY: this flight owns a raw Arc reference until retirement.
            unsafe { &*self.userdata }.release();
        }
    }

    pub(in super::super) fn retire(&mut self) -> Result<()> {
        retire_raw(&mut self.userdata, || self.context.synchronize())
    }
}

/// The same retirement operation is exercised without a CUDA stream in tests.
fn retire_raw(userdata: &mut *const State, drain: impl FnOnce() -> Result<()>) -> Result<()> {
    if userdata.is_null() {
        return Ok(());
    }
    // SAFETY: caller owns the raw Arc and retains it if drain fails.
    unsafe { &**userdata }.release();
    drain()?;
    // SAFETY: successful drain proves callback cannot access this reference;
    // this is its single matching from_raw, even if callback was never invoked.
    unsafe { drop(Arc::from_raw(*userdata)) };
    *userdata = std::ptr::null();
    Ok(())
}

impl Drop for GateFlight<'_> {
    fn drop(&mut self) {
        // Never unwind/free stream or backend owners without proven retirement.
        if !matches!(catch_unwind(AssertUnwindSafe(|| self.retire())), Ok(Ok(()))) {
            std::process::abort();
        }
    }
}

pub(super) unsafe extern "C" fn callback(userdata: *mut c_void) {
    if catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: GateFlight retains this allocation through confirmed drain.
        let state = unsafe { &*userdata.cast::<State>() };
        let mut flags = state.lock();
        flags.entered = true;
        state.changed.notify_all();
        flags = state
            .changed
            .wait_while(flags, |flags| !flags.released)
            .unwrap_or_else(|error| error.into_inner());
        flags.returned = true;
        state.changed.notify_all();
    }))
    .is_err()
    {
        std::process::abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, thread};

    fn exercise(early_release: bool) {
        let (gate, release) = HostGate::new();
        let mut raw = Arc::into_raw(Arc::clone(&gate.0));
        let callback_ref = Arc::clone(&gate.0);
        let (done, completed) = mpsc::channel();
        if early_release {
            release.release();
            release.release();
        }
        let worker = thread::spawn(move || {
            // SAFETY: the test retains both raw and owned Arc until join.
            unsafe { callback(Arc::as_ptr(&callback_ref).cast_mut().cast()) };
            done.send(()).unwrap();
        });
        release.wait_entered(Duration::from_secs(2)).unwrap();
        if !early_release {
            assert!(!release.returned());
            assert!(matches!(
                completed.try_recv(),
                Err(mpsc::TryRecvError::Empty)
            ));
        }
        release.release();
        completed.recv_timeout(Duration::from_secs(2)).unwrap();
        worker.join().unwrap();
        assert!(release.returned());
        retire_raw(&mut raw, || Ok(())).unwrap();
        assert!(raw.is_null());
        drop(release);
        assert_eq!(Arc::strong_count(&gate.0), 1);
    }

    #[test]
    fn callback_entry_release_and_return_are_signalled() {
        exercise(false);
    }

    #[test]
    fn early_idempotent_release_cannot_strand_callback() {
        exercise(true);
    }

    #[test]
    fn skipped_callback_and_failed_drain_retain_userdata() {
        let (gate, release) = HostGate::new();
        let mut raw = Arc::into_raw(Arc::clone(&gate.0));
        drop(release);
        assert!(!gate.0.lock().entered);
        assert!(retire_raw(&mut raw, || Err(anyhow::anyhow!("drain failed"))).is_err());
        assert!(!raw.is_null());
        assert_eq!(Arc::strong_count(&gate.0), 2);
        retire_raw(&mut raw, || Ok(())).unwrap();
        assert!(raw.is_null());
        assert_eq!(Arc::strong_count(&gate.0), 1);
    }

    #[test]
    fn missing_callback_deadline_releases_gate_without_claiming_entry() {
        let (gate, release) = HostGate::new();
        assert!(release.wait_entered(Duration::ZERO).is_err());
        assert!(gate.0.lock().released);
        assert!(!release.returned());
    }
    #[test]
    fn watchdog_is_armed_before_use_and_ordinary_release_does_not_disarm() {
        let (gate, release) = HostGate::new();
        let mut watchdog = release.arm_watchdog(Duration::from_secs(30)).unwrap();
        assert!(release.watchdog_report().armed);
        assert!(!gate.0.lock().released);
        release.release();
        release.release();
        assert!(watchdog.worker.is_some());
        assert!(!release.watchdog_report().retired);
        let report = watchdog.retired().unwrap();
        assert!(report.armed && report.retired && report.joined);
        assert_eq!(report.release_cause, Some("controller"));
        assert!(report.failure.is_none());
    }

    #[test]
    fn watchdog_disconnect_releases_without_callback_or_submit_return() {
        let (gate, release) = HostGate::new();
        let mut watchdog = release.arm_watchdog(Duration::from_secs(30)).unwrap();
        watchdog.command.take();
        watchdog.worker.take().unwrap().join().unwrap();
        let flags = gate.0.lock();
        assert!(flags.released && !flags.entered);
        assert_eq!(flags.watchdog.failure, Some("controller_disconnected"));
        drop(flags);
        assert!(release.check_watchdog().is_err());
    }

    #[test]
    fn injected_deadline_or_explicit_failure_is_sticky_after_correct_retirement() {
        for cause in ["deadline", "enqueue_failed"] {
            let (gate, release) = HostGate::new();
            let mut watchdog = release.arm_watchdog(Duration::from_secs(30)).unwrap();
            supervision_outcome(&gate.0, Supervision::Failed(cause));
            assert!(gate.0.lock().released);
            assert!(watchdog.retired().is_err());
            let report = release.watchdog_report();
            assert!(report.armed && report.retired && report.joined);
            assert_eq!(report.failure, Some(cause));
            assert_eq!(report.release_cause, Some(cause));
            assert!(release.check_watchdog().is_err());
        }
    }

    #[test]
    fn watchdog_spawn_and_arming_failures_release_before_admission() {
        let (gate, release) = HostGate::new();
        assert!(
            Watchdog::start(Arc::clone(&gate.0), |_, _, _| {
                Err(std::io::Error::other("spawn rejected"))
            })
            .is_err()
        );
        assert_eq!(release.watchdog_report().failure, Some("spawn_failed"));
        assert!(gate.0.lock().released);
        let (gate, release) = HostGate::new();
        let result = Watchdog::start(Arc::clone(&gate.0), |_, _, acknowledgement| {
            std::thread::Builder::new().spawn(move || drop(acknowledgement))
        });
        assert!(result.is_err());
        let report = release.watchdog_report();
        assert!(!report.armed && report.joined);
        assert_eq!(report.failure, Some("arming_failed"));
        assert!(gate.0.lock().released);
    }

    #[test]
    fn watchdog_drop_releases_and_joins_while_retaining_failure() {
        let (gate, release) = HostGate::new();
        let watchdog = release.arm_watchdog(Duration::from_secs(30)).unwrap();
        drop(watchdog);
        let report = release.watchdog_report();
        assert!(report.armed && report.joined && !report.retired);
        assert_eq!(report.failure, Some("controller_dropped"));
        assert!(gate.0.lock().released);
    }
}
