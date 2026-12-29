use super::service_host::{
    parse_service_host_record, parse_service_root_record, render_service_host_record,
    render_service_root_record,
};
use super::service_supervisor::{
    Backoff, ConsoleHost, FIRST_RESTART_DELAY, HostOutcome, MAX_RESTARTS, RestartDecision,
    RunningServe, STABLE_RUN, ServeExit, ServeLauncher, supervise,
};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::io;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Duration;

const QUICK: Duration = Duration::from_secs(1);

/// A fixed absolute Unicode home: these tests do no I/O, and the temp dir
/// may be relative or not Unicode.
fn fixed_home() -> PathBuf {
    if cfg!(windows) {
        PathBuf::from(r"C:\Users\mesh")
    } else {
        PathBuf::from("/home/mesh")
    }
}

fn backoff() -> Backoff {
    Backoff::new(FIRST_RESTART_DELAY, MAX_RESTARTS, STABLE_RUN)
}

fn restart_after(seconds: u64, restart: u32) -> RestartDecision {
    RestartDecision::RestartAfter {
        delay: Duration::from_secs(seconds),
        restart,
    }
}

#[test]
fn the_service_host_record_round_trips_and_rejects_anything_else() {
    let record = render_service_host_record(4321, 1_790_000_000);
    assert_eq!(
        parse_service_host_record(&record),
        Some((4321, 1_790_000_000))
    );
    assert_eq!(parse_service_host_record(""), None);
    assert_eq!(parse_service_host_record("4321"), None);
    assert_eq!(parse_service_host_record("4321 now"), None);
    assert_eq!(parse_service_host_record("4321 1790000000 extra"), None);
}

#[test]
fn the_root_record_names_the_host_and_an_absolute_root() {
    let home = fixed_home();
    let root = home.join("mesh root");
    let record = render_service_root_record(4321, 1_790_000_000, &root, &home).unwrap();
    assert_eq!(
        parse_service_root_record(&record),
        Some((4321, 1_790_000_000, root))
    );
    // Cut short while the host wrote it.
    assert_eq!(parse_service_root_record(&record[..record.len() - 4]), None);
    // The host record alone, a missing root, a relative root.
    assert_eq!(parse_service_root_record("4321 1790000000\n"), None);
    assert_eq!(parse_service_root_record("4321 1790000000\n\n"), None);
    assert_eq!(parse_service_root_record("4321 1790000000\nstate\n"), None);
    assert_eq!(parse_service_root_record("4321\n/x\n"), None);
}

/// The service host starts `serve` in the home directory, so a relative
/// MESH_LLM_RUNTIME_ROOT is a directory under home there, whatever directory
/// `stop` later runs from.
#[test]
fn a_relative_root_is_recorded_from_the_nodes_working_directory() {
    let home = fixed_home().join("service-home");

    let record = render_service_root_record(4321, 1_790_000_000, "state".as_ref(), &home).unwrap();

    assert_eq!(
        parse_service_root_record(&record).map(|(_, _, root)| root),
        Some(home.join("state"))
    );
}

#[test]
fn backoff_doubles_from_five_seconds_then_gives_up() {
    let mut backoff = backoff();
    let failure = ServeExit::Failure(Some(1));

    let decisions: Vec<_> = (0..6).map(|_| backoff.after_exit(failure, QUICK)).collect();

    assert_eq!(
        decisions,
        vec![
            restart_after(5, 1),
            restart_after(10, 2),
            restart_after(20, 3),
            restart_after(40, 4),
            restart_after(80, 5),
            RestartDecision::GiveUp,
        ]
    );
}

#[test]
fn backoff_counts_afresh_after_a_stable_run() {
    let mut backoff = backoff();
    let failure = ServeExit::Failure(None);
    for _ in 0..3 {
        backoff.after_exit(failure, QUICK);
    }

    assert_eq!(backoff.after_exit(failure, STABLE_RUN), restart_after(5, 1));
}

#[test]
fn backoff_stops_on_a_clean_exit() {
    let mut backoff = backoff();
    backoff.after_exit(ServeExit::Failure(Some(1)), QUICK);

    assert_eq!(
        backoff.after_exit(ServeExit::Success, QUICK),
        RestartDecision::Stop
    );
}

/// A serve that exits with `exit` after `polls` checks, or never.
struct FakeServe {
    polls: Option<usize>,
    exit: ServeExit,
    stopped: Rc<Cell<bool>>,
}

impl RunningServe for FakeServe {
    fn try_exit(&mut self) -> io::Result<Option<ServeExit>> {
        match &mut self.polls {
            Some(0) => Ok(Some(self.exit)),
            Some(polls) => {
                *polls -= 1;
                Ok(None)
            }
            None => Ok(None),
        }
    }

    fn stop(&mut self) {
        self.stopped.set(true);
    }
}

#[derive(Default)]
struct FakeLauncher {
    /// Launches that fail to start before `runs` begin.
    failed_starts: usize,
    runs: VecDeque<(Option<usize>, ServeExit)>,
    launches: usize,
    stopped: Rc<Cell<bool>>,
}

impl FakeLauncher {
    fn exiting(exits: impl IntoIterator<Item = ServeExit>) -> Self {
        Self {
            runs: exits.into_iter().map(|exit| (Some(0), exit)).collect(),
            ..Self::default()
        }
    }
}

impl ServeLauncher for FakeLauncher {
    type Running = FakeServe;

    fn launch(&mut self) -> io::Result<FakeServe> {
        self.launches += 1;
        if self.failed_starts > 0 {
            self.failed_starts -= 1;
            return Err(io::Error::from(io::ErrorKind::PermissionDenied));
        }
        let (polls, exit) = self
            .runs
            .pop_front()
            .expect("the test planned every launch");
        Ok(FakeServe {
            polls,
            exit,
            stopped: Rc::clone(&self.stopped),
        })
    }
}

/// Records each wait; reports the console host gone from wait `gone_from` on.
#[derive(Default)]
struct FakeHost {
    gone_from: Option<usize>,
    waits: RefCell<Vec<Duration>>,
}

impl ConsoleHost for FakeHost {
    fn gone_within(&self, timeout: Duration) -> bool {
        let mut waits = self.waits.borrow_mut();
        waits.push(timeout);
        self.gone_from.is_some_and(|from| waits.len() > from)
    }
}

#[test]
fn supervise_restarts_a_failing_serve_until_it_exits_cleanly() {
    let failure = ServeExit::Failure(Some(1));
    let mut launcher = FakeLauncher::exiting([failure, failure, ServeExit::Success]);
    let host = FakeHost::default();
    let mut log = Vec::new();

    let outcome = supervise(&mut launcher, &host, &mut backoff(), &mut log).expect("supervise");

    assert_eq!(outcome, HostOutcome::ServeExited);
    assert_eq!(launcher.launches, 3);
    assert_eq!(
        *host.waits.borrow(),
        vec![Duration::from_secs(5), Duration::from_secs(10)]
    );
    let log = String::from_utf8(log).expect("log is UTF-8");
    assert!(log.contains("mesh-llm serve exited with code 1; restarting in 5 s (restart 1 of 5)"));
    assert!(log.contains("mesh-llm serve exited with code 1; restarting in 10 s (restart 2 of 5)"));
    assert!(log.contains("mesh-llm serve exited cleanly"));
}

#[test]
fn supervise_retries_a_serve_that_could_not_be_started() {
    let mut launcher = FakeLauncher {
        failed_starts: 1,
        ..FakeLauncher::exiting([ServeExit::Success])
    };
    let host = FakeHost::default();
    let mut log = Vec::new();

    let outcome = supervise(&mut launcher, &host, &mut backoff(), &mut log).expect("supervise");

    assert_eq!(outcome, HostOutcome::ServeExited);
    assert_eq!(launcher.launches, 2);
    assert_eq!(*host.waits.borrow(), vec![Duration::from_secs(5)]);
    let log = String::from_utf8(log).expect("log is UTF-8");
    assert!(log.contains("could not start mesh-llm serve: permission denied"));
    assert!(
        log.contains("mesh-llm serve could not be started; restarting in 5 s (restart 1 of 5)")
    );
}

#[test]
fn supervise_gives_up_on_a_serve_that_never_starts() {
    let mut launcher = FakeLauncher {
        failed_starts: 6,
        ..FakeLauncher::default()
    };
    let host = FakeHost::default();
    let mut log = Vec::new();

    let outcome = supervise(&mut launcher, &host, &mut backoff(), &mut log).expect("supervise");

    assert_eq!(outcome, HostOutcome::GaveUp(ServeExit::NotStarted));
    assert_eq!(launcher.launches, 6);
}

#[test]
fn supervise_gives_up_after_the_restart_limit() {
    let failure = ServeExit::Failure(Some(101));
    let mut launcher = FakeLauncher::exiting([failure; 6]);
    let host = FakeHost::default();
    let mut log = Vec::new();

    let outcome = supervise(&mut launcher, &host, &mut backoff(), &mut log).expect("supervise");

    assert_eq!(outcome, HostOutcome::GaveUp(failure));
    assert_eq!(launcher.launches, 6);
    let log = String::from_utf8(log).expect("log is UTF-8");
    assert!(log.contains("exited with code 101; giving up after 5 restarts in a row"));
}

#[test]
fn supervise_stops_serve_when_the_task_ends() {
    let mut launcher = FakeLauncher {
        runs: VecDeque::from([(None, ServeExit::Success)]),
        ..FakeLauncher::default()
    };
    let host = FakeHost {
        gone_from: Some(2),
        ..FakeHost::default()
    };
    let mut log = Vec::new();

    let outcome = supervise(&mut launcher, &host, &mut backoff(), &mut log).expect("supervise");

    assert_eq!(outcome, HostOutcome::TaskEnded);
    assert!(launcher.stopped.get(), "the running serve must be stopped");
    assert_eq!(launcher.launches, 1);
    assert!(
        String::from_utf8(log)
            .expect("log is UTF-8")
            .contains("the scheduled task ended; stopped mesh-llm serve")
    );
}

#[test]
fn supervise_does_not_restart_once_the_task_ended_during_the_backoff() {
    let mut launcher = FakeLauncher::exiting([ServeExit::Failure(Some(1))]);
    let host = FakeHost {
        gone_from: Some(0),
        ..FakeHost::default()
    };
    let mut log = Vec::new();

    let outcome = supervise(&mut launcher, &host, &mut backoff(), &mut log).expect("supervise");

    assert_eq!(outcome, HostOutcome::TaskEnded);
    assert_eq!(launcher.launches, 1);
    assert_eq!(*host.waits.borrow(), vec![Duration::from_secs(5)]);
}
