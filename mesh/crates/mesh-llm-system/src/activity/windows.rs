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
//! A process in session 0 (a Windows service) has no user input to read, so
//! there only the GPU signal can answer; otherwise the detector reports
//! `Unknown` rather than a permanent `Idle`.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use super::{HostActivity, HostActivityDetector, PriorityController, PriorityFailure};

/// Input this recent counts as activity on the first sample, before there is a
/// previous sample to measure from.
const FIRST_SAMPLE_WINDOW: Duration = Duration::from_secs(1);

/// Upper bound on the "since the previous sample" window, so a long gap between
/// samples (a suspended machine, a stalled poller) can't turn old input into
/// current activity.
const MAX_SAMPLE_WINDOW: Duration = Duration::from_secs(60);

/// Utilisation, in percent of one engine, that another process must reach for
/// the GPU to count as in use. The desktop compositor stays under 2 %; a game
/// measured on an RTX 4070 Ti held 42-70 % of its 3D engine.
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

        let gpu = self.gpu_use();
        let session = if imp::in_interactive_session() {
            classify(imp::input_idle(), window, imp::foreground_state())
        } else {
            HostActivity::Unknown
        };
        with_gpu_use(session, gpu)
    }
}

/// Who keeps the GPU busy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuUse {
    /// A program that is not the node's.
    Other,
    /// Nobody, the node itself, or a program known not to be a game. Also when
    /// the counters cannot be read or were only just opened: the other signals
    /// then decide.
    NotOther,
    /// A process that may or may not be one the node started.
    Unknown,
}

/// Adds the GPU to what the session says. Not knowing whose work it is does not
/// make the host active, and does not let it pass for idle either.
fn with_gpu_use(session: HostActivity, gpu: GpuUse) -> HostActivity {
    match (gpu, session) {
        (GpuUse::Other, _) => HostActivity::Active,
        (GpuUse::Unknown, HostActivity::Idle) => HostActivity::Unknown,
        (_, session) => session,
    }
}

impl WindowsHostActivityDetector {
    fn gpu_use(&mut self) -> GpuUse {
        let Some(samples) = read_since_previous(
            &mut self.gpu,
            imp::GpuQuery::open,
            imp::GpuQuery::engine_utilisation,
        ) else {
            return GpuUse::NotOther;
        };
        let own_pid = std::process::id();
        let busy = busy_gpu_pids(
            own_pid,
            samples
                .iter()
                .map(|(name, percent)| (name.as_str(), *percent)),
        );
        if busy.is_empty() {
            return GpuUse::NotOther;
        }
        // Only now walk the process list: a busy engine may belong to a
        // process the node started, which is the node's own work, or to a
        // browser or an animated wallpaper, which is not the owner playing.
        match imp::processes() {
            Some(processes) => whose_gpu_use(own_pid, &busy, &processes, imp::started_at),
            None => GpuUse::Unknown,
        }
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
/// (video, WebGL) and animated wallpapers, which render behind an empty
/// desktop. A tray using the same 15 % reading unloaded its models for
/// Wallpaper Engine 5 times and Chrome twice in a day with no game open.
/// Browser use also moves the mouse, so input still marks the owner active.
const NOT_GAMES: [&str; 9] = [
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

/// One process from a snapshot: its id, its parent's id, its file name.
#[derive(Clone, Debug)]
struct ProcessEntry {
    pid: u32,
    parent: u32,
    name: String,
}

/// `Other` when a busy pid belongs to neither the node's process tree nor a
/// program known not to be a game. A pid missing from the snapshot (it exited
/// between the two reads) still counts.
fn whose_gpu_use(
    own_pid: u32,
    busy: &[u32],
    processes: &[ProcessEntry],
    started_at: impl Fn(u32) -> Option<u64>,
) -> GpuUse {
    let parents: Vec<(u32, u32)> = processes.iter().map(|p| (p.pid, p.parent)).collect();
    let own = process_tree(own_pid, &parents, &started_at, UnreadableStart::LeftOut);
    let maybe_own = process_tree(own_pid, &parents, &started_at, UnreadableStart::Kept);
    let is_game = |pid: u32| {
        !processes
            .iter()
            .any(|p| p.pid == pid && NOT_GAMES.contains(&p.name.to_ascii_lowercase().as_str()))
    };
    let mut result = GpuUse::NotOther;
    for &pid in busy {
        if own.contains(&pid) || !is_game(pid) {
            continue;
        }
        if !maybe_own.contains(&pid) {
            return GpuUse::Other;
        }
        result = GpuUse::Unknown;
    }
    result
}

/// What `process_tree` does with a child when its start time or its parent's
/// cannot be read, as when a launcher exits just after the snapshot.
#[derive(Clone, Copy, PartialEq, Eq)]
enum UnreadableStart {
    /// Only processes that are certainly in the tree.
    LeftOut,
    /// Those that may be in it as well.
    Kept,
}

/// `root` and every process descended from it, from `(pid, parent pid)`
/// pairs. Each pid is walked once, so a reused id cannot loop.
///
/// Windows keeps a parent id after the parent exits and may give that id to a
/// new process. Explorer's parent exits at sign-in, so a node that got its id
/// would own the whole desktop, games included. A child therefore only counts
/// when it started no earlier than its parent.
fn process_tree(
    root: u32,
    parents: &[(u32, u32)],
    started_at: impl Fn(u32) -> Option<u64>,
    unreadable: UnreadableStart,
) -> HashSet<u32> {
    let is_child = |parent, pid| match (started_at(parent), started_at(pid)) {
        (Some(parent_start), Some(start)) => start >= parent_start,
        _ => unreadable == UnreadableStart::Kept,
    };
    let mut tree = HashSet::from([root]);
    let mut frontier = vec![root];
    while let Some(parent) = frontier.pop() {
        for &(pid, parent_pid) in parents {
            if parent_pid == parent && !tree.contains(&pid) && is_child(parent, pid) {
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

    use windows_sys::Win32::Foundation::{FILETIME, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
        TH32CS_SNAPPROCESS,
    };

    use windows_sys::Win32::System::Performance::{
        PDH_CSTATUS_NEW_DATA, PDH_CSTATUS_VALID_DATA, PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_DOUBLE,
        PDH_HCOUNTER, PDH_HQUERY, PDH_MORE_DATA, PdhAddEnglishCounterW, PdhCloseQuery,
        PdhCollectQueryData, PdhGetFormattedCounterArrayW, PdhOpenQueryW,
    };
    use windows_sys::Win32::System::RemoteDesktop::ProcessIdToSessionId;
    use windows_sys::Win32::System::SystemInformation::GetTickCount;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentProcessId, GetPriorityClass, GetProcessTimes, OpenProcess,
        PROCESS_QUERY_LIMITED_INFORMATION, SetPriorityClass,
    };
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetLastInputInfo, LASTINPUTINFO};
    use windows_sys::Win32::UI::Shell::{
        QUNS_BUSY, QUNS_PRESENTATION_MODE, QUNS_RUNNING_D3D_FULL_SCREEN,
        SHQueryUserNotificationState,
    };

    use super::ForegroundState;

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

    /// Every process with its parent and file name, from a ToolHelp snapshot.
    pub(super) fn processes() -> Option<Vec<super::ProcessEntry>> {
        // SAFETY: a process snapshot takes values only; the invalid return is checked.
        let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
        if snapshot == INVALID_HANDLE_VALUE {
            return None;
        }
        // SAFETY: `snapshot` is a fresh handle owned from here on.
        let snapshot = unsafe { OwnedHandle::from_raw_handle(snapshot as RawHandle) };
        let mut entry = PROCESSENTRY32W {
            dwSize: u32::try_from(std::mem::size_of::<PROCESSENTRY32W>()).ok()?,
            ..Default::default()
        };
        let mut parents = Vec::new();
        // SAFETY: `entry.dwSize` is set and the entry outlives each call.
        let mut found = unsafe { Process32FirstW(snapshot.as_raw_handle() as HANDLE, &mut entry) };
        while found != 0 {
            let len = entry
                .szExeFile
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(entry.szExeFile.len());
            parents.push(super::ProcessEntry {
                pid: entry.th32ProcessID,
                parent: entry.th32ParentProcessID,
                name: String::from_utf16_lossy(&entry.szExeFile[..len]),
            });
            // SAFETY: as above.
            found = unsafe { Process32NextW(snapshot.as_raw_handle() as HANDLE, &mut entry) };
        }
        Some(parents)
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
        let mut created = FILETIME::default();
        let mut unused = [FILETIME::default(); 3];
        let [exited, kernel, user] = &mut unused;
        // SAFETY: the handle is open and every out pointer is valid.
        let ok = unsafe {
            GetProcessTimes(
                process.as_raw_handle() as HANDLE,
                &mut created,
                exited,
                kernel,
                user,
            )
        };
        (ok != 0)
            .then(|| u64::from(created.dwHighDateTime) << 32 | u64::from(created.dwLowDateTime))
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

    #[test]
    fn browsers_and_wallpapers_do_not_count_as_the_owner_playing() {
        let entry = |pid, parent, name: &str| ProcessEntry {
            pid,
            parent,
            name: name.into(),
        };
        let processes = [
            entry(100, 4, "mesh-llm.exe"),
            entry(200, 4, "wallpaper64.exe"),
            entry(300, 4, "Chrome.exe"),
            entry(400, 4, "crosvm.exe"),
        ];
        let whose = |busy: &[u32]| whose_gpu_use(100, busy, &processes, by_pid);
        assert_eq!(whose(&[200, 300]), GpuUse::NotOther);
        // An Android game in Google Play Games runs in crosvm.
        assert_eq!(whose(&[200, 400]), GpuUse::Other);
        // A pid that exited between the two reads still counts.
        assert_eq!(whose(&[999]), GpuUse::Other);
    }

    #[test]
    fn processes_the_node_started_are_its_own() {
        // 100 is the node; 110 a plugin it started; 120 an engine the plugin
        // started; 200 a game started by the shell (4); 300 a stranger.
        let parents = [(4, 0), (100, 4), (110, 100), (120, 110), (200, 4), (300, 1)];
        let own = process_tree(100, &parents, by_pid, UnreadableStart::LeftOut);
        assert_eq!(own, HashSet::from([100, 110, 120]));
        // A reused id that points back into the tree does not loop.
        let looped = [(100, 120), (110, 100), (120, 110)];
        assert_eq!(
            process_tree(100, &looped, by_pid, UnreadableStart::Kept),
            HashSet::from([100, 110, 120])
        );
    }

    #[test]
    fn a_reused_parent_id_does_not_make_the_desktop_the_node_s_own() {
        // Explorer (50) names 100 as its parent, a process that exited long
        // before the node got the same id. 200 is a game started from it.
        let entry = |pid, parent, name: &str| ProcessEntry {
            pid,
            parent,
            name: name.into(),
        };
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
        let whose = |pid| whose_gpu_use(100, &[pid], &processes, started);
        assert_eq!(whose(200), GpuUse::Other);
        assert_eq!(whose(110), GpuUse::NotOther);
    }

    #[test]
    fn work_that_may_be_the_node_s_own_is_neither_active_nor_idle() {
        // 110 is a launcher the node started, gone since the snapshot, and 120
        // the engine it left running. 200 is a game started by the shell.
        let entry = |pid, parent| ProcessEntry {
            pid,
            parent,
            name: format!("{pid}.exe"),
        };
        let processes = [
            entry(100, 4),
            entry(110, 100),
            entry(120, 110),
            entry(200, 4),
        ];
        let started = |pid: u32| (pid != 110).then_some(u64::from(pid));
        let whose = |busy: &[u32]| whose_gpu_use(100, busy, &processes, started);
        assert_eq!(whose(&[120]), GpuUse::Unknown);
        // A game settles it, in whichever order the two come.
        assert_eq!(whose(&[120, 200]), GpuUse::Other);
        assert_eq!(whose(&[200, 120]), GpuUse::Other);
        // The game has no link to the node, so its own start time is not needed.
        assert_eq!(
            whose_gpu_use(100, &[200], &processes, |_| None),
            GpuUse::Other
        );

        use HostActivity::{Active, Idle, Unknown};
        assert_eq!(with_gpu_use(Idle, GpuUse::Unknown), Unknown);
        assert_eq!(with_gpu_use(Active, GpuUse::Unknown), Active);
        assert_eq!(with_gpu_use(Idle, GpuUse::NotOther), Idle);
        // A service has no session to read: only the GPU answers there.
        assert_eq!(with_gpu_use(Unknown, GpuUse::Other), Active);
        assert_eq!(with_gpu_use(Unknown, GpuUse::NotOther), Unknown);
    }

    #[test]
    fn a_child_process_is_in_this_process_s_tree() {
        let mut child = std::process::Command::new("ping")
            .args(["-n", "30", "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .spawn()
            .expect("start a child");
        let parents: Vec<(u32, u32)> = imp::processes()
            .expect("snapshot the processes")
            .iter()
            .map(|p| (p.pid, p.parent))
            .collect();
        let tree = process_tree(
            std::process::id(),
            &parents,
            imp::started_at,
            UnreadableStart::LeftOut,
        );
        let found = tree.contains(&child.id());
        child.kill().expect("stop the child");
        child.wait().expect("reap the child");
        assert!(found);
    }

    /// Reads the real signals once; run by hand with `--ignored --nocapture`
    /// from a desktop session.
    #[test]
    #[ignore = "reads the live machine state"]
    fn live_sample() {
        let mut gpu = imp::GpuQuery::open().expect("open the GPU query");
        std::thread::sleep(Duration::from_millis(1500));
        let mut busy: Vec<_> = gpu
            .engine_utilisation()
            .expect("read the GPU engines")
            .into_iter()
            .filter(|(_, percent)| *percent > 0.5)
            .collect();
        busy.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!("interactive session: {}", imp::in_interactive_session());
        println!("input idle: {:?}", imp::input_idle());
        println!("foreground: {:?}", imp::foreground_state());
        println!("busy GPU engines: {busy:?}");
        let processes = imp::processes().expect("snapshot the processes");
        let parents: Vec<(u32, u32)> = processes.iter().map(|p| (p.pid, p.parent)).collect();
        println!(
            "processes: {}, own tree: {:?}",
            processes.len(),
            process_tree(
                std::process::id(),
                &parents,
                imp::started_at,
                UnreadableStart::LeftOut
            )
        );
        let mut detector = WindowsHostActivityDetector::default();
        println!("detector, first sample: {:?}", detector.sample());
        std::thread::sleep(Duration::from_millis(1500));
        println!("detector: {:?}", detector.sample());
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
