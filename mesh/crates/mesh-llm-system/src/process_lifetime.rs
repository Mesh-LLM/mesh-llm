//! Tie a process tree's lifetime to one process, on Windows.
//!
//! Windows does not end a process's children when the process ends, and a
//! scheduled task that is ended only loses its own process. The Windows
//! background service host uses two pieces to stop the node with the
//! task: a kill-on-close job that takes its children down when it exits, and
//! a watch on the console host that started it. Each node it starts also has a
//! job of its own, and a process that a node left behind can be followed.

use std::io;
use std::os::windows::io::{AsRawHandle, FromRawHandle, IntoRawHandle, OwnedHandle, RawHandle};
use std::os::windows::process::ExitStatusExt;
use std::process::{Child, ExitStatus};
use std::time::Duration;
use windows_sys::Win32::Foundation::{
    ERROR_INVALID_PARAMETER, FILETIME, HANDLE, INVALID_HANDLE_VALUE, WAIT_OBJECT_0,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, IsProcessInJob, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
    SetInformationJobObject,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetExitCodeProcess, GetProcessTimes, OpenProcess,
    PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE, SetProcessShutdownParameters,
    WaitForSingleObject,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    FindWindowExW, GetWindowThreadProcessId, PostMessageW, WM_CLOSE,
};

/// The class of the window that a node opens to be asked to stop.
pub const STOP_WINDOW_CLASS: windows_sys::core::PCWSTR = windows_sys::w!("MeshLlmStop");

/// Puts the current process in a kill-on-close job, so its children, which
/// inherit the job, end when it does, however it ends.
///
/// The job handle stays open until this process exits: closing it earlier
/// would end this process as well, since it is in the job. The handle is not
/// inheritable, so no child keeps the job open after this process.
pub fn end_children_with_current_process() -> io::Result<()> {
    let job = kill_on_close_job()?;
    // SAFETY: the job handle is owned and valid; the current-process
    // pseudo-handle needs no closing.
    if unsafe { AssignProcessToJobObject(job.as_raw_handle() as HANDLE, GetCurrentProcess()) } == 0
    {
        return Err(io::Error::last_os_error());
    }
    // Left to the process exit to close, as documented above.
    let _ = job.into_raw_handle();
    Ok(())
}

/// Has Windows end this process after its children when it shuts down, restarts
/// or signs the user out. A child that is asked to stop then still has the
/// process whose job it is in.
pub fn end_after_children_at_session_end() -> io::Result<()> {
    // Every process starts at 0x280, whatever its parent is at, and the highest
    // go first. 0x200 is in the range that Windows leaves to applications.
    // SAFETY: the call only takes plain values.
    if unsafe { SetProcessShutdownParameters(0x200, 0) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// A child and everything it starts, which all end when this is dropped.
pub struct ChildJob(OwnedHandle);

impl ChildJob {
    pub fn new() -> io::Result<Self> {
        Ok(Self(kill_on_close_job()?))
    }

    /// Adds `child`, and with it whatever `child` starts from now on.
    pub fn add(&self, child: &mut Child) -> io::Result<()> {
        // SAFETY: both handles are owned by their borrowed owners.
        let added = unsafe {
            AssignProcessToJobObject(
                self.0.as_raw_handle() as HANDLE,
                child.as_raw_handle() as HANDLE,
            )
        };
        if added != 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        // A process that has already exited cannot join a job.
        match child.try_wait()? {
            Some(_) => Ok(()),
            None => Err(error),
        }
    }

    /// Opens process `id`, which this job holds; `None` when it has already
    /// exited.
    ///
    /// An id is reused once its process has exited, so a process outside the job
    /// is another one.
    pub fn open(&self, id: u32) -> io::Result<Option<LeftProcess>> {
        let Some(process) = open_process(id)? else {
            return Ok(None);
        };
        let mut held = 0;
        // SAFETY: both handles are owned by their borrowed owners and `held`
        // outlives the call.
        let asked = unsafe {
            IsProcessInJob(
                process.as_raw_handle() as HANDLE,
                self.0.as_raw_handle() as HANDLE,
                &mut held,
            )
        };
        if asked == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok((held != 0).then_some(LeftProcess(process)))
    }

    /// Asks the node that this job holds to stop. False when nothing here
    /// listens for that, as with an older node: it can only be ended.
    ///
    /// Straight to its window: `taskkill` would be one more console program,
    /// and Windows starts none while it shuts down.
    pub fn ask_to_stop(&self) -> bool {
        let none = std::ptr::null_mut();
        let mut asked = false;
        let mut window = none;
        loop {
            // SAFETY: null means "none" for the parent and the title, and the
            // class name is static.
            window = unsafe { FindWindowExW(none, window, STOP_WINDOW_CLASS, std::ptr::null()) };
            if window.is_null() {
                return asked;
            }
            let mut owner = 0;
            // SAFETY: `owner` outlives the call, which allows a closed window.
            unsafe { GetWindowThreadProcessId(window, &mut owner) };
            if matches!(self.open(owner), Ok(Some(_))) {
                // SAFETY: the message carries plain values.
                asked |= unsafe { PostMessageW(window, WM_CLOSE, 0, 0) } != 0;
            }
        }
    }
}

pub(crate) fn kill_on_close_job() -> io::Result<OwnedHandle> {
    // SAFETY: null attributes and name create an unnamed, non-inheritable job;
    // the null return is checked before use.
    let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
    if job.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `job` is a fresh handle owned from here on.
    let job = unsafe { OwnedHandle::from_raw_handle(job as RawHandle) };
    let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    let size = u32::try_from(std::mem::size_of_val(&limits))
        .map_err(|_| io::Error::other("job limits do not fit in u32"))?;
    // SAFETY: the structure matches the information class and outlives the call.
    let set = unsafe {
        SetInformationJobObject(
            job.as_raw_handle() as HANDLE,
            JobObjectExtendedLimitInformation,
            (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            size,
        )
    };
    if set == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(job)
}

/// The process that started the current one.
pub struct ParentProcess(OwnedHandle);

impl ParentProcess {
    /// Opens the parent for waiting; `None` when it has already exited.
    pub fn open() -> io::Result<Option<Self>> {
        // SAFETY: a plain query of the current process id.
        let parent_id = parent_process_id(unsafe { GetCurrentProcessId() })?;
        let Some(parent) = open_process(parent_id)?.map(Self) else {
            return Ok(None);
        };
        // An id is reused once its process has exited, so a process created
        // after this one is not the parent.
        // SAFETY: the current-process pseudo-handle is always valid.
        let own_start = creation_time(unsafe { GetCurrentProcess() })?;
        if creation_time(parent.0.as_raw_handle() as HANDLE)? > own_start {
            return Ok(None);
        }
        Ok(Some(parent))
    }

    /// Waits up to `timeout`; true once the parent has exited.
    pub fn gone_within(&self, timeout: Duration) -> bool {
        // INFINITE is u32::MAX, so a longer wait is capped just below it.
        let millis = u32::try_from(timeout.as_millis()).unwrap_or(u32::MAX - 1);
        // SAFETY: the handle is owned by `self` and carries SYNCHRONIZE.
        unsafe { WaitForSingleObject(self.0.as_raw_handle() as HANDLE, millis) == WAIT_OBJECT_0 }
    }
}

/// A process that a child of this one started and left running, opened with
/// [`ChildJob::open`].
pub struct LeftProcess(OwnedHandle);

impl LeftProcess {
    /// The exit status, once the process has exited.
    pub fn try_wait(&self) -> io::Result<Option<ExitStatus>> {
        let process = self.0.as_raw_handle() as HANDLE;
        // SAFETY: the handle is owned by `self` and carries SYNCHRONIZE.
        if unsafe { WaitForSingleObject(process, 0) } != WAIT_OBJECT_0 {
            return Ok(None);
        }
        let mut code = 0;
        // SAFETY: the handle carries query rights and `code` outlives the call.
        if unsafe { GetExitCodeProcess(process, &mut code) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Some(ExitStatus::from_raw(code)))
    }
}

/// Opens a process for waiting; `None` when no process has that id any more.
fn open_process(id: u32) -> io::Result<Option<OwnedHandle>> {
    // SAFETY: opening by id takes values only; the null return is checked.
    let handle = unsafe {
        OpenProcess(
            PROCESS_SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION,
            0,
            id,
        )
    };
    if handle.is_null() {
        let error = io::Error::last_os_error();
        return if error.raw_os_error() == Some(ERROR_INVALID_PARAMETER as i32) {
            Ok(None)
        } else {
            Err(error)
        };
    }
    // SAFETY: `handle` is a fresh handle owned from here on.
    Ok(Some(unsafe {
        OwnedHandle::from_raw_handle(handle as RawHandle)
    }))
}

fn parent_process_id(own_id: u32) -> io::Result<u32> {
    processes()?
        .into_iter()
        .find(|process| process.pid == own_id)
        .map(|process| process.parent)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                "the current process is missing from the process snapshot",
            )
        })
}

/// One process from a snapshot: its id, its parent's id, its file name.
#[derive(Clone, Debug)]
pub(crate) struct ProcessEntry {
    pub(crate) pid: u32,
    pub(crate) parent: u32,
    pub(crate) name: String,
}

/// Every running process, from a ToolHelp snapshot.
pub(crate) fn processes() -> io::Result<Vec<ProcessEntry>> {
    // SAFETY: a process snapshot takes values only; the invalid return is checked.
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if snapshot == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `snapshot` is a fresh handle owned from here on.
    let snapshot = unsafe { OwnedHandle::from_raw_handle(snapshot as RawHandle) };
    let mut entry = PROCESSENTRY32W {
        dwSize: u32::try_from(std::mem::size_of::<PROCESSENTRY32W>())
            .map_err(|_| io::Error::other("PROCESSENTRY32W does not fit in u32"))?,
        ..Default::default()
    };
    let mut processes = Vec::new();
    // SAFETY: `entry.dwSize` is set and the entry outlives each call.
    let mut found = unsafe { Process32FirstW(snapshot.as_raw_handle() as HANDLE, &mut entry) };
    while found != 0 {
        let name = entry.szExeFile.split(|&unit| unit == 0).next();
        processes.push(ProcessEntry {
            pid: entry.th32ProcessID,
            parent: entry.th32ParentProcessID,
            name: String::from_utf16_lossy(name.unwrap_or_default()),
        });
        // SAFETY: as above.
        found = unsafe { Process32NextW(snapshot.as_raw_handle() as HANDLE, &mut entry) };
    }
    Ok(processes)
}

/// Creation time in 100-nanosecond ticks, finer than the seconds
/// `process_started_at_unix` reports.
pub(crate) fn creation_time(process: HANDLE) -> io::Result<u64> {
    let mut created = FILETIME::default();
    let mut exited = FILETIME::default();
    let mut kernel = FILETIME::default();
    let mut user = FILETIME::default();
    // SAFETY: the handle carries query rights and the out-pointers outlive the call.
    let ok = unsafe { GetProcessTimes(process, &mut created, &mut exited, &mut kernel, &mut user) };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};

    #[test]
    fn the_parent_process_is_watched_and_still_running() {
        let parent = ParentProcess::open()
            .expect("open the parent")
            .expect("the test runner's parent is running");

        assert!(!parent.gone_within(Duration::ZERO));
    }

    // The child is this test again, with a window that Windows closes, and the
    // process with it, on request.
    #[test]
    fn only_what_the_job_holds_is_asked_to_stop() {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            CreateWindowExW, DefWindowProcW, DispatchMessageW, GetMessageW, IsWindow, MSG,
            RegisterClassW, WNDCLASSW,
        };
        const OPENED: &str = "MESH_LLM_PROCESS_LIFETIME_WINDOW_FILE";
        if let Some(opened) = std::env::var_os(OPENED) {
            let (class, none) = (STOP_WINDOW_CLASS, std::ptr::null_mut());
            let no_data = std::ptr::null();
            // SAFETY: the class name is static, null means "none", and the
            // message is a plain structure that Windows fills in.
            unsafe {
                let mut kind: WNDCLASSW = std::mem::zeroed();
                kind.lpfnWndProc = Some(DefWindowProcW);
                kind.lpszClassName = class;
                RegisterClassW(&kind);
                let window =
                    CreateWindowExW(0, class, class, 0, 0, 0, 0, 0, none, none, none, no_data);
                std::fs::write(opened, "").expect("say that the window is open");
                let mut message: MSG = std::mem::zeroed();
                while IsWindow(window) != 0 && GetMessageW(&mut message, none, 0, 0) > 0 {
                    DispatchMessageW(&message);
                }
            }
            return;
        }
        let temp = tempfile::tempdir().expect("tempdir");
        let opened = temp.path().join("opened");
        let mut child = Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "--exact",
                "process_lifetime::tests::only_what_the_job_holds_is_asked_to_stop",
            ])
            .env(OPENED, &opened)
            .stdout(Stdio::null())
            .spawn()
            .expect("run this test in a child process");
        while !opened.exists() {
            assert_eq!(child.try_wait().expect("child status"), None);
            std::thread::sleep(Duration::from_millis(20));
        }
        let job = ChildJob::new().expect("create a job");

        assert!(!job.ask_to_stop(), "the job does not hold it yet");
        job.add(&mut child).expect("add the child to the job");
        assert!(job.ask_to_stop());
        assert!(child.wait().expect("wait for the child").success());
        assert!(!job.ask_to_stop(), "nothing is left to ask");
    }

    // A child process puts itself in the job and starts a long grandchild;
    // once the child exits, the grandchild must be gone too. Done in a child
    // so that the test runner itself never joins a kill-on-close job. The pid
    // travels through a file, not a pipe: the grandchild inherits every
    // inheritable handle, so a pipe would stay open as long as it lives.
    #[test]
    fn ending_the_job_holder_ends_its_children() {
        if let Some(pid_file) = std::env::var_os("MESH_LLM_PROCESS_LIFETIME_PID_FILE") {
            end_children_with_current_process().expect("join the job");
            let grandchild = Command::new("ping")
                .args(["-n", "60", "127.0.0.1"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn the grandchild");
            let pid = grandchild.id();
            // Dropped, never waited on: it has to outlive this process for
            // the job to be what ends it.
            drop(grandchild);
            std::fs::write(pid_file, pid.to_string()).expect("write the pid");
            return;
        }
        let temp = tempfile::tempdir().expect("tempdir");
        let pid_file = temp.path().join("grandchild.pid");
        let status = Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "--exact",
                "process_lifetime::tests::ending_the_job_holder_ends_its_children",
                "--test-threads=1",
            ])
            .env("MESH_LLM_PROCESS_LIFETIME_PID_FILE", &pid_file)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("run the job holder");
        assert!(status.success(), "the job holder failed: {status}");
        let grandchild: u32 = std::fs::read_to_string(&pid_file)
            .expect("the job holder wrote the grandchild pid")
            .trim()
            .parse()
            .expect("a pid");

        // Matching the image name keeps a reused id from passing for the
        // grandchild.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while crate::process::process_name_matches(grandchild, "PING") {
            assert!(
                std::time::Instant::now() < deadline,
                "the grandchild {grandchild} outlived the job holder"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}
