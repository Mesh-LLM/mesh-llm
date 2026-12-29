//! Windows host activity: user input and full-screen apps, read from the
//! interactive session the node runs in.
//!
//! Three signals make the host `Active`:
//! - another program keeping the GPU busy (the `GPU Engine` performance
//!   counters Task Manager reads), the node's own process and everything it
//!   started (a plugin's inference engine, for one) left out;
//! - keyboard or mouse input since the previous sample (`GetLastInputInfo`);
//! - a full-screen app in the foreground (`SHQueryUserNotificationState`:
//!   exclusive Direct3D, a borderless full-screen window, or presentation
//!   mode). A game driven by a gamepad does not reset the last-input time, so
//!   input alone would call the host idle in the middle of a match.
//!
//! A process in session 0 (started over SSH, or by a service wrapper) has no
//! user input to read, so there the GPU signal answers alone: `Idle` when it was
//! read and nothing else was busy, `Unknown` when it could not be read.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use super::{HostActivity, HostActivityDetector, PriorityController, PriorityFailure};
use crate::process_lifetime::{ProcessEntry, processes};

/// Input this recent counts as activity on the first sample, before there is a
/// previous sample to measure from.
const FIRST_SAMPLE_WINDOW: Duration = Duration::from_secs(1);

/// Upper bound on the "since the previous sample" window, so a long gap between
/// samples (a suspended machine, a stalled poller) can't turn old input into
/// current activity.
const MAX_SAMPLE_WINDOW: Duration = Duration::from_secs(60);

/// Utilisation, in percent of one engine, that another process must reach for
/// the GPU to count as in use. A game measured on an RTX 4070 Ti held 42-70 %
/// of its 3D engine.
const OTHER_GPU_BUSY_PERCENT: f64 = 15.0;

/// Engine types that carry real work: games draw on 3D, inference runtimes run
/// on Compute or Cuda. Copy and video engines are left out.
const BUSY_ENGINE_PREFIXES: [&str; 4] = ["3D", "Compute", "Cuda", "Graphics"];

/// What the shell says about the foreground, reduced to what matters here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ForegroundState {
    /// A full-screen app, an exclusive Direct3D app or presentation mode.
    FullScreen,
    /// Anything else, including the lock screen and quiet time.
    Normal,
    /// The shell could not answer.
    Unknown,
}

#[derive(Debug, Default)]
pub struct WindowsHostActivityDetector {
    previous_sample: Option<Instant>,
    /// Opened on the first sample and again after a failed read; each is read
    /// from the next sample on (see `read_since_previous`).
    gpu: Option<imp::GpuQuery>,
}

impl HostActivityDetector for WindowsHostActivityDetector {
    fn sample(&mut self) -> HostActivity {
        let now = Instant::now();
        let window = sample_window(self.previous_sample.map(|at| now.duration_since(at)));
        self.previous_sample = Some(now);

        let other_on_gpu = self.other_on_gpu();
        let session = imp::in_interactive_session()
            .then(|| classify(imp::input_idle(), window, imp::foreground_state()));
        with_gpu(session, other_on_gpu)
    }
}

/// Adds the GPU to what the session says. `session` is `None` in session 0,
/// `other_on_gpu` when there is no reading.
///
/// A quiet reading in session 0 is `Idle`, not `Unknown`: the monitor applies
/// `Unknown` at once, so a loading screen would end a pause in mid-game, while
/// `Idle` has to last.
fn with_gpu(session: Option<HostActivity>, other_on_gpu: Option<bool>) -> HostActivity {
    match (session, other_on_gpu) {
        (_, Some(true)) => HostActivity::Active,
        (Some(session), _) => session,
        (None, Some(false)) => HostActivity::Idle,
        (None, None) => HostActivity::Unknown,
    }
}

impl WindowsHostActivityDetector {
    /// Whether another program keeps the GPU busy, `None` when the counters
    /// cannot be read or were only just opened.
    fn other_on_gpu(&mut self) -> Option<bool> {
        let samples = read_since_previous(
            &mut self.gpu,
            imp::GpuQuery::open,
            imp::GpuQuery::engine_utilisation,
        )?;
        let own_pid = std::process::id();
        let busy = busy_gpu_pids(
            own_pid,
            samples
                .iter()
                .map(|(name, percent)| (name.as_str(), *percent)),
        );
        if busy.is_empty() {
            return Some(false);
        }
        // Only now walk the process list: a busy engine may belong to a
        // process the node started, which is the node's own work, or to a
        // browser or an animated wallpaper, which is not the owner playing.
        // Without the list, the work may be the node's own.
        let processes = processes().unwrap_or_default();
        Some(another_program_is_busy(
            own_pid,
            &busy,
            &processes,
            imp::started_at,
        ))
    }
}

/// What `query` measured since the previous sample. `None` when there is no
/// query yet or its read failed: a new one is opened, for the next sample to
/// read. Read right after opening, it would cover a millisecond or two, where
/// one short burst from any program passes for a busy GPU.
fn read_since_previous<Q, T>(
    query: &mut Option<Q>,
    open: impl FnOnce() -> Option<Q>,
    read: impl FnOnce(&mut Q) -> Option<T>,
) -> Option<T> {
    let samples = query.as_mut().and_then(read);
    if samples.is_none() {
        *query = open();
    }
    samples
}

/// Parses a `GPU Engine` instance name such as
/// `pid_1234_luid_0x00000000_0x0000D1E5_phys_0_eng_0_engtype_3D` into the pid
/// and the engine type.
fn parse_gpu_engine_instance(name: &str) -> Option<(u32, &str)> {
    let rest = name.strip_prefix("pid_")?;
    let (pid, rest) = rest.split_once('_')?;
    let engine = rest.rsplit_once("_engtype_")?.1;
    Some((pid.parse().ok()?, engine))
}

/// Processes other than `own_pid` holding a busy engine at or above the
/// threshold. Engines are not summed: the busiest one decides, as Task Manager
/// shows it.
fn busy_gpu_pids<'a>(own_pid: u32, samples: impl IntoIterator<Item = (&'a str, f64)>) -> Vec<u32> {
    let mut pids: Vec<u32> = samples
        .into_iter()
        .filter_map(|(instance, percent)| {
            let (pid, engine) = parse_gpu_engine_instance(instance)?;
            (pid != own_pid
                && percent >= OTHER_GPU_BUSY_PERCENT
                && BUSY_ENGINE_PREFIXES
                    .iter()
                    .any(|prefix| engine.starts_with(prefix)))
            .then_some(pid)
        })
        .collect();
    pids.sort_unstable();
    pids.dedup();
    pids
}

/// Programs that keep a GPU engine busy without the owner playing: browsers
/// (video, WebGL), animated wallpapers, which render behind an empty desktop,
/// and the compositor, which draws the frames of both. A tray using the same
/// 15 % reading unloaded its models for Wallpaper Engine 5 times and Chrome
/// twice in a day with no game open. Browser use also moves the mouse, so input
/// still marks the owner active.
const NOT_GAMES: [&str; 10] = [
    "dwm.exe",
    "chrome.exe",
    "msedge.exe",
    "msedgewebview2.exe",
    "firefox.exe",
    "brave.exe",
    "opera.exe",
    "wallpaper32.exe",
    "wallpaper64.exe",
    "lively.exe",
];

/// Whether a busy pid belongs to a program outside the node's process tree that
/// may be a game. A pid missing from the snapshot exited since the reading, so
/// it no longer counts.
fn another_program_is_busy(
    own_pid: u32,
    busy: &[u32],
    processes: &[ProcessEntry],
    started_at: impl Fn(u32) -> Option<u64>,
) -> bool {
    let own = process_tree(own_pid, processes, started_at);
    processes.iter().any(|process| {
        busy.contains(&process.pid)
            && !own.contains(&process.pid)
            && !NOT_GAMES.contains(&process.name.to_ascii_lowercase().as_str())
    })
}

/// `root` and every process descended from it. Each pid is walked once, so a
/// reused id cannot loop.
///
/// Windows keeps a parent id after the parent exits and may give that id to a
/// new process. Explorer's parent exits at sign-in, so a node that got its id
/// would own the whole desktop, games included. A child therefore does not
/// count when it started before its parent. When a start time cannot be read it
/// does: the node must not pause itself for its own work.
fn process_tree(
    root: u32,
    processes: &[ProcessEntry],
    started_at: impl Fn(u32) -> Option<u64>,
) -> HashSet<u32> {
    let is_child = |parent, pid| match (started_at(parent), started_at(pid)) {
        (Some(parent_start), Some(start)) => start >= parent_start,
        _ => true,
    };
    let mut tree = HashSet::from([root]);
    let mut frontier = vec![root];
    while let Some(parent) = frontier.pop() {
        for process in processes {
            let pid = process.pid;
            if process.parent == parent && !tree.contains(&pid) && is_child(parent, pid) {
                tree.insert(pid);
                frontier.push(pid);
            }
        }
    }
    tree
}

/// How far back input still counts as "since the previous sample".
fn sample_window(since_previous: Option<Duration>) -> Duration {
    since_previous
        .unwrap_or(FIRST_SAMPLE_WINDOW)
        .clamp(FIRST_SAMPLE_WINDOW, MAX_SAMPLE_WINDOW)
}

/// `input_idle` is the time since the last keyboard or mouse input, `None`
/// when it could not be read.
fn classify(
    input_idle: Option<Duration>,
    window: Duration,
    foreground: ForegroundState,
) -> HostActivity {
    if foreground == ForegroundState::FullScreen {
        return HostActivity::Active;
    }
    match input_idle {
        Some(idle) if idle <= window => HostActivity::Active,
        // Without the foreground state, idle input alone can't rule out a
        // gamepad game, so the answer is unknown rather than idle.
        Some(_) if foreground == ForegroundState::Unknown => HostActivity::Unknown,
        Some(_) => HostActivity::Idle,
        None => HostActivity::Unknown,
    }
}

/// Lowers the node's process to `BELOW_NORMAL_PRIORITY_CLASS` while it serves
/// as a background guest, and puts back the class it had before.
///
/// Only the CPU scheduler sees this: it gives the user's apps the CPU first and
/// does nothing for the GPU. Child processes started after the change inherit
/// the lower class; ones already running keep theirs.
#[derive(Debug, Default)]
pub struct WindowsPriorityController {
    original_class: Option<u32>,
}

impl PriorityController for WindowsPriorityController {
    fn reduce_priority(&mut self) -> Result<(), PriorityFailure> {
        if self.original_class.is_some() {
            return Ok(());
        }
        let current = imp::priority_class().ok_or(PriorityFailure::ApplyFailed)?;
        let target = reduced_class(current);
        if target != current {
            imp::set_priority_class(target).map_err(|()| PriorityFailure::ApplyFailed)?;
        }
        self.original_class = Some(current);
        Ok(())
    }

    fn restore_priority(&mut self) -> Result<(), PriorityFailure> {
        let Some(original) = self.original_class else {
            return Ok(());
        };
        imp::set_priority_class(original).map_err(|()| PriorityFailure::RestoreFailed)?;
        self.original_class = None;
        Ok(())
    }
}

/// The class to run at while deprioritized. A process the user already put at
/// idle or below normal stays where it is: lowering must never raise it.
fn reduced_class(current: u32) -> u32 {
    match current {
        imp::IDLE_PRIORITY_CLASS | imp::BELOW_NORMAL_PRIORITY_CLASS => current,
        _ => imp::BELOW_NORMAL_PRIORITY_CLASS,
    }
}

mod imp {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};
    use std::time::Duration;

    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Performance::{
        PDH_CSTATUS_NEW_DATA, PDH_CSTATUS_VALID_DATA, PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_DOUBLE,
        PDH_HCOUNTER, PDH_HQUERY, PDH_MORE_DATA, PdhAddEnglishCounterW, PdhCloseQuery,
        PdhCollectQueryData, PdhGetFormattedCounterArrayW, PdhOpenQueryW,
    };
    use windows_sys::Win32::System::RemoteDesktop::ProcessIdToSessionId;
    use windows_sys::Win32::System::SystemInformation::GetTickCount;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentProcessId, GetPriorityClass, OpenProcess,
        PROCESS_QUERY_LIMITED_INFORMATION, SetPriorityClass,
    };
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetLastInputInfo, LASTINPUTINFO};
    use windows_sys::Win32::UI::Shell::{
        QUNS_BUSY, QUNS_PRESENTATION_MODE, QUNS_RUNNING_D3D_FULL_SCREEN,
        SHQueryUserNotificationState,
    };

    use super::ForegroundState;
    use crate::process_lifetime::creation_time;

    pub(super) use windows_sys::Win32::System::Threading::{
        BELOW_NORMAL_PRIORITY_CLASS, IDLE_PRIORITY_CLASS,
    };

    /// A PDH query on `\GPU Engine(*)\Utilization Percentage`.
    #[derive(Debug)]
    pub(super) struct GpuQuery {
        query: PDH_HQUERY,
        counter: PDH_HCOUNTER,
    }

    // SAFETY: the handles are only used through `&mut self`, so never from two
    // threads at once, and PDH does not tie a query to the thread that opened it.
    unsafe impl Send for GpuQuery {}

    impl GpuQuery {
        pub(super) fn open() -> Option<Self> {
            let path: Vec<u16> = r"\GPU Engine(*)\Utilization Percentage"
                .encode_utf16()
                .chain(Some(0))
                .collect();
            let mut query: PDH_HQUERY = std::ptr::null_mut();
            // SAFETY: out-parameter call; a null data source means live data.
            if unsafe { PdhOpenQueryW(std::ptr::null(), 0, &mut query) } != 0 {
                return None;
            }
            let mut counter: PDH_HCOUNTER = std::ptr::null_mut();
            // SAFETY: `query` is open and `path` is NUL-terminated.
            let added = unsafe { PdhAddEnglishCounterW(query, path.as_ptr(), 0, &mut counter) };
            let this = Self { query, counter };
            // A rate counter needs a first collection before it has a value.
            // SAFETY: `query` is open.
            if added != 0 || unsafe { PdhCollectQueryData(this.query) } != 0 {
                return None; // `this` closes the query on drop
            }
            Some(this)
        }

        /// Every engine instance with its utilisation since the previous call,
        /// or `None` when the counters could not be read.
        pub(super) fn engine_utilisation(&mut self) -> Option<Vec<(String, f64)>> {
            // SAFETY: `self.query` is open.
            if unsafe { PdhCollectQueryData(self.query) } != 0 {
                return None;
            }
            let mut size = 0u32;
            let mut count = 0u32;
            // SAFETY: a null buffer with size 0 asks for the size needed.
            let status = unsafe {
                PdhGetFormattedCounterArrayW(
                    self.counter,
                    PDH_FMT_DOUBLE,
                    &mut size,
                    &mut count,
                    std::ptr::null_mut(),
                )
            };
            if status != PDH_MORE_DATA {
                // No GPU engine instance at all reads as an empty list.
                return (status == 0).then(Vec::new);
            }
            // u64 elements keep the buffer aligned for the items it receives.
            let mut buffer = vec![0u64; (size as usize).div_ceil(8)];
            let items = buffer.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
            // SAFETY: `buffer` holds at least `size` bytes, aligned for the items.
            let status = unsafe {
                PdhGetFormattedCounterArrayW(
                    self.counter,
                    PDH_FMT_DOUBLE,
                    &mut size,
                    &mut count,
                    items,
                )
            };
            if status != 0 {
                return None;
            }
            let mut samples = Vec::with_capacity(count as usize);
            for index in 0..count as usize {
                // SAFETY: PDH wrote `count` items at the start of `buffer`, and
                // their names point into the same buffer, which is still alive.
                let item = unsafe { &*items.add(index) };
                let valid = matches!(
                    item.FmtValue.CStatus,
                    PDH_CSTATUS_VALID_DATA | PDH_CSTATUS_NEW_DATA
                );
                if !valid || item.szName.is_null() {
                    continue;
                }
                // SAFETY: a valid item has a NUL-terminated name.
                let name = unsafe { wide_to_string(item.szName) };
                // SAFETY: PDH_FMT_DOUBLE fills the double member.
                let percent = unsafe { item.FmtValue.Anonymous.doubleValue };
                samples.push((name, percent));
            }
            Some(samples)
        }
    }

    impl Drop for GpuQuery {
        fn drop(&mut self) {
            // SAFETY: the query is open and closed only here.
            unsafe { PdhCloseQuery(self.query) };
        }
    }

    /// # Safety
    /// `text` must point to a NUL-terminated UTF-16 string.
    unsafe fn wide_to_string(text: *const u16) -> String {
        let mut len = 0;
        // SAFETY: the caller guarantees a terminating NUL.
        while unsafe { *text.add(len) } != 0 {
            len += 1;
        }
        // SAFETY: `len` units before the NUL are readable.
        String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(text, len) })
    }

    /// Session 0 holds services and has no desktop or user input.
    pub(super) fn in_interactive_session() -> bool {
        let mut session = 0u32;
        // SAFETY: plain out-parameter call on the current process id.
        let ok = unsafe { ProcessIdToSessionId(GetCurrentProcessId(), &mut session) };
        ok != 0 && session != 0
    }

    pub(super) fn input_idle() -> Option<Duration> {
        let mut info = LASTINPUTINFO {
            cbSize: std::mem::size_of::<LASTINPUTINFO>() as u32,
            dwTime: 0,
        };
        // SAFETY: `info` is a properly sized LASTINPUTINFO.
        if unsafe { GetLastInputInfo(&mut info) } == 0 {
            return None;
        }
        // SAFETY: no arguments, no preconditions.
        let now = unsafe { GetTickCount() };
        Some(super::tick_delta(now, info.dwTime))
    }

    pub(super) fn foreground_state() -> ForegroundState {
        let mut state = 0;
        // SAFETY: plain out-parameter call.
        if unsafe { SHQueryUserNotificationState(&mut state) } != 0 {
            return ForegroundState::Unknown;
        }
        match state {
            QUNS_BUSY | QUNS_RUNNING_D3D_FULL_SCREEN | QUNS_PRESENTATION_MODE => {
                ForegroundState::FullScreen
            }
            _ => ForegroundState::Normal,
        }
    }

    pub(super) fn priority_class() -> Option<u32> {
        // SAFETY: the pseudo handle of the current process is always valid.
        let class = unsafe { GetPriorityClass(GetCurrentProcess()) };
        (class != 0).then_some(class)
    }

    /// When a process started, in 100 ns ticks, `None` when it is gone or
    /// cannot be opened.
    pub(super) fn started_at(pid: u32) -> Option<u64> {
        // SAFETY: plain call; the null return is checked.
        let process = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if process.is_null() {
            return None;
        }
        // SAFETY: `process` is a fresh handle owned from here on.
        let process = unsafe { OwnedHandle::from_raw_handle(process as RawHandle) };
        creation_time(process.as_raw_handle() as HANDLE).ok()
    }

    pub(super) fn set_priority_class(class: u32) -> Result<(), ()> {
        // SAFETY: the pseudo handle of the current process is always valid.
        if unsafe { SetPriorityClass(GetCurrentProcess(), class) } != 0 {
            Ok(())
        } else {
            Err(())
        }
    }
}

/// Milliseconds from `then` to `now` on the 32-bit tick counter, which wraps
/// every 49.7 days.
fn tick_delta(now: u32, then: u32) -> Duration {
    Duration::from_millis(u64::from(now.wrapping_sub(then)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const NORMAL_CLASS: u32 = 0x20;
    const HIGH_CLASS: u32 = 0x80;

    /// Start times in pid order.
    fn by_pid(pid: u32) -> Option<u64> {
        Some(u64::from(pid))
    }

    fn secs(value: u64) -> Duration {
        Duration::from_secs(value)
    }

    #[test]
    fn input_since_the_previous_sample_is_activity() {
        let window = secs(5);
        assert_eq!(
            classify(Some(secs(3)), window, ForegroundState::Normal),
            HostActivity::Active
        );
        assert_eq!(
            classify(Some(secs(5)), window, ForegroundState::Normal),
            HostActivity::Active
        );
        assert_eq!(
            classify(Some(secs(6)), window, ForegroundState::Normal),
            HostActivity::Idle
        );
    }

    #[test]
    fn a_full_screen_app_is_activity_without_any_input() {
        // A gamepad game leaves the keyboard and mouse untouched for minutes.
        assert_eq!(
            classify(Some(secs(600)), secs(5), ForegroundState::FullScreen),
            HostActivity::Active
        );
        assert_eq!(
            classify(None, secs(5), ForegroundState::FullScreen),
            HostActivity::Active
        );
    }

    #[test]
    fn a_missing_signal_is_unknown_rather_than_idle() {
        assert_eq!(
            classify(None, secs(5), ForegroundState::Normal),
            HostActivity::Unknown
        );
        assert_eq!(
            classify(Some(secs(600)), secs(5), ForegroundState::Unknown),
            HostActivity::Unknown
        );
        // Fresh input still answers on its own.
        assert_eq!(
            classify(Some(secs(1)), secs(5), ForegroundState::Unknown),
            HostActivity::Active
        );
    }

    #[test]
    fn the_window_follows_the_poll_gap_within_bounds() {
        assert_eq!(sample_window(None), FIRST_SAMPLE_WINDOW);
        assert_eq!(sample_window(Some(secs(5))), secs(5));
        assert_eq!(
            sample_window(Some(Duration::from_millis(10))),
            FIRST_SAMPLE_WINDOW
        );
        assert_eq!(sample_window(Some(secs(3600))), MAX_SAMPLE_WINDOW);
    }

    #[test]
    fn a_gpu_query_is_never_read_as_soon_as_it_is_opened() {
        // The fake query is the time it last collected at; reading it gives the
        // time the reading covers.
        let now = std::cell::Cell::new(0);
        let open = || Some(now.get());
        let read = |last: &mut u32| Some(now.get() - std::mem::replace(last, now.get()));
        let mut query = None;
        assert_eq!(read_since_previous(&mut query, open, read), None);
        now.set(5);
        assert_eq!(read_since_previous(&mut query, open, read), Some(5));
        now.set(10);
        assert_eq!(read_since_previous(&mut query, open, |_| None::<u32>), None);
        // The query opened after the failure has had a whole interval too.
        now.set(15);
        assert_eq!(read_since_previous(&mut query, open, read), Some(5));
    }

    #[test]
    fn gpu_engine_instance_names_parse() {
        assert_eq!(
            parse_gpu_engine_instance(
                "pid_1234_luid_0x00000000_0x0000D1E5_phys_0_eng_0_engtype_3D"
            ),
            Some((1234, "3D"))
        );
        assert_eq!(
            parse_gpu_engine_instance(
                "pid_8_luid_0x00000000_0x0000D1E5_phys_0_eng_12_engtype_VideoDecode"
            ),
            Some((8, "VideoDecode"))
        );
        assert_eq!(parse_gpu_engine_instance("_Total"), None);
        assert_eq!(parse_gpu_engine_instance("pid_x_luid_engtype_3D"), None);
    }

    #[test]
    fn another_program_on_the_gpu_counts_but_the_node_and_the_desktop_do_not() {
        let game = "pid_200_luid_0x0_0x1_phys_0_eng_0_engtype_3D";
        let node = "pid_100_luid_0x0_0x1_phys_0_eng_1_engtype_Compute";
        let desktop = "pid_300_luid_0x0_0x1_phys_0_eng_0_engtype_3D";
        let video = "pid_400_luid_0x0_0x1_phys_0_eng_4_engtype_VideoDecode";
        // The node's own inference never pauses the node.
        assert!(busy_gpu_pids(100, [(node, 95.0), (desktop, 1.5)]).is_empty());
        // A game measured at 42-70 %.
        assert_eq!(busy_gpu_pids(100, [(node, 95.0), (game, 42.0)]), [200]);
        // Video playback runs on its own engine.
        assert!(busy_gpu_pids(100, [(video, 60.0)]).is_empty());
        assert_eq!(busy_gpu_pids(100, [(game, OTHER_GPU_BUSY_PERCENT)]), [200]);
        assert!(busy_gpu_pids(100, [(game, OTHER_GPU_BUSY_PERCENT - 0.1)]).is_empty());
        // Two engines of one process name it once.
        let game_compute = "pid_200_luid_0x0_0x1_phys_0_eng_2_engtype_Compute";
        assert_eq!(
            busy_gpu_pids(100, [(game, 50.0), (game_compute, 50.0)]),
            [200]
        );
    }

    fn entry(pid: u32, parent: u32, name: &str) -> ProcessEntry {
        ProcessEntry {
            pid,
            parent,
            name: name.into(),
        }
    }

    #[test]
    fn browsers_wallpapers_and_the_compositor_are_not_the_owner_playing() {
        let processes = [
            entry(100, 4, "mesh-llm.exe"),
            entry(200, 4, "wallpaper64.exe"),
            entry(300, 4, "Chrome.exe"),
            entry(350, 4, "dwm.exe"),
            entry(400, 4, "crosvm.exe"),
        ];
        let other = |busy: &[u32]| another_program_is_busy(100, busy, &processes, by_pid);
        assert!(!other(&[200, 300, 350]));
        // An Android game in Google Play Games runs in crosvm.
        assert!(other(&[200, 400]));
        // A pid that exited since the reading may have been a child of the node.
        assert!(!other(&[999]));
    }

    #[test]
    fn processes_the_node_started_are_its_own() {
        // 100 is the node; 110 a plugin it started; 120 an engine the plugin
        // started; 200 a game started by the shell (4); 300 a stranger.
        let processes = [
            entry(4, 0, "explorer.exe"),
            entry(100, 4, "mesh-llm.exe"),
            entry(110, 100, "plugin.exe"),
            entry(120, 110, "engine.exe"),
            entry(200, 4, "game.exe"),
            entry(300, 1, "stranger.exe"),
        ];
        let own = HashSet::from([100, 110, 120]);
        assert_eq!(process_tree(100, &processes, by_pid), own);
        // Start times that cannot be read keep the node's work its own, and do
        // not hide a game, which has no link to the node.
        assert_eq!(process_tree(100, &processes, |_| None), own);
        assert!(!another_program_is_busy(100, &[120], &processes, |_| None));
        assert!(another_program_is_busy(100, &[200], &processes, |_| None));
        // A reused id that points back into the tree does not loop.
        let looped = [
            entry(100, 120, "mesh-llm.exe"),
            entry(110, 100, "plugin.exe"),
            entry(120, 110, "engine.exe"),
        ];
        assert_eq!(process_tree(100, &looped, by_pid), own);
    }

    #[test]
    fn a_reused_parent_id_does_not_make_the_desktop_the_node_s_own() {
        // Explorer (50) names 100 as its parent, a process that exited long
        // before the node got the same id. 200 is a game started from it.
        let processes = [
            entry(100, 4, "mesh-llm.exe"),
            entry(50, 100, "explorer.exe"),
            entry(200, 50, "game.exe"),
            entry(110, 100, "skippy.exe"),
        ];
        let started = |pid| match pid {
            50 => Some(10),
            100 => Some(500),
            110 => Some(600),
            200 => Some(700),
            _ => None,
        };
        let other = |pid| another_program_is_busy(100, &[pid], &processes, started);
        assert!(other(200));
        assert!(!other(110));
    }

    #[test]
    fn a_quiet_gpu_in_session_0_is_idle_and_no_reading_is_unknown() {
        use HostActivity::{Active, Idle, Unknown};
        assert_eq!(with_gpu(None, Some(true)), Active);
        assert_eq!(with_gpu(None, Some(false)), Idle);
        assert_eq!(with_gpu(None, None), Unknown);
        // On the desktop, a GPU that is not busy leaves the answer to the session.
        assert_eq!(with_gpu(Some(Idle), Some(true)), Active);
        for session in [Active, Idle, Unknown] {
            assert_eq!(with_gpu(Some(session), Some(false)), session);
            assert_eq!(with_gpu(Some(session), None), session);
        }
    }

    #[test]
    fn a_child_process_is_in_this_process_s_tree() {
        let mut child = std::process::Command::new("ping")
            .args(["-n", "30", "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .spawn()
            .expect("start a child");
        let processes = processes().expect("snapshot the processes");
        let tree = process_tree(std::process::id(), &processes, imp::started_at);
        child.kill().expect("stop the child");
        child.wait().expect("reap the child");
        assert!(tree.contains(&child.id()));
    }

    #[test]
    fn the_tick_counter_wraps_around() {
        assert_eq!(tick_delta(1_500, 500), secs(1));
        assert_eq!(tick_delta(499, u32::MAX - 500), secs(1));
    }

    #[test]
    fn lowering_never_raises_the_class() {
        assert_eq!(
            reduced_class(NORMAL_CLASS),
            imp::BELOW_NORMAL_PRIORITY_CLASS
        );
        assert_eq!(reduced_class(HIGH_CLASS), imp::BELOW_NORMAL_PRIORITY_CLASS);
        assert_eq!(
            reduced_class(imp::IDLE_PRIORITY_CLASS),
            imp::IDLE_PRIORITY_CLASS
        );
        assert_eq!(
            reduced_class(imp::BELOW_NORMAL_PRIORITY_CLASS),
            imp::BELOW_NORMAL_PRIORITY_CLASS
        );
    }

    #[test]
    fn reducing_then_restoring_puts_the_class_back() {
        let before = imp::priority_class().expect("read the priority class");
        let mut controller = WindowsPriorityController::default();
        controller.reduce_priority().expect("reduce");
        assert_eq!(imp::priority_class(), Some(reduced_class(before)));
        // A second reduce keeps the class captured the first time.
        controller.reduce_priority().expect("reduce again");
        controller.restore_priority().expect("restore");
        assert_eq!(imp::priority_class(), Some(before));
        // Nothing left to restore.
        controller.restore_priority().expect("restore again");
        assert_eq!(imp::priority_class(), Some(before));
    }
}
