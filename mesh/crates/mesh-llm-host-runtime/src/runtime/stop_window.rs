//! A window that nobody sees, for what Windows only asks through a window.
//!
//! - The session ends: Windows shuts down, restarts, or signs the user out. A
//!   console program hears it as `CTRL_SHUTDOWN_EVENT` or `CTRL_LOGOFF_EVENT`,
//!   unless it loads `user32.dll`, as this one does through the libraries it
//!   links.
//! - `taskkill` without `/F`, which `mesh-llm stop` tries first, asks the
//!   windows of a program to close. One without a window can only be killed.
//!   The background service asks its node the same way.

use mesh_llm_system::process_lifetime::STOP_WINDOW_CLASS;
use std::time::Duration;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DispatchMessageW, GWLP_USERDATA, GetMessageW,
    GetWindowLongPtrW, MSG, RegisterClassW, SetWindowLongPtrW, WM_CLOSE, WM_ENDSESSION, WNDCLASSW,
};

/// How long to hold the end of the session while the node stops. Windows ends a
/// program that takes more than 5 seconds.
const PATIENCE: Duration = Duration::from_secs(if cfg!(test) { 0 } else { 4 });

pub(super) struct StopWindow {
    asked: UnboundedReceiver<&'static str>,
}

impl StopWindow {
    /// Listens from now on. Best effort: a node without the window ends with
    /// the session as it would in a power cut.
    pub(super) fn open() -> Self {
        let (ask, asked) = unbounded_channel();
        if open_window(ask).is_none() {
            tracing::debug!("no window for Windows to ask this process to stop with");
        }
        Self { asked }
    }

    /// The name of what Windows asked. Never returns without a window.
    pub(super) async fn recv(&mut self) -> &'static str {
        match self.asked.recv().await {
            Some(signal) => signal,
            None => std::future::pending().await,
        }
    }
}

/// Opens the window on a thread of its own, which its messages come to, and
/// returns its handle.
fn open_window(ask: UnboundedSender<&'static str>) -> Option<isize> {
    let (opened_tx, opened_rx) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("stop-window".to_owned())
        .spawn(move || {
            let class = STOP_WINDOW_CLASS;
            let none = std::ptr::null_mut();
            // SAFETY: the class name is static, null means "none" for every
            // handle here, and `on_message` has the signature Windows expects.
            // Registering the class again fails and leaves the first in place.
            let window = unsafe {
                let mut kind: WNDCLASSW = std::mem::zeroed();
                kind.lpfnWndProc = Some(on_message);
                kind.lpszClassName = class;
                RegisterClassW(&kind);
                let no_data = std::ptr::null();
                CreateWindowExW(0, class, class, 0, 0, 0, 0, 0, none, none, none, no_data)
            };
            if window.is_null() {
                let _ = opened_tx.send(None);
                return;
            }
            // SAFETY: the window is ours. It keeps the sender for as long as it
            // exists, which is as long as the process does.
            unsafe {
                SetWindowLongPtrW(window, GWLP_USERDATA, Box::into_raw(Box::new(ask)) as isize)
            };
            let _ = opened_tx.send(Some(window as isize));
            // SAFETY: `message` is a plain structure that Windows fills in.
            unsafe {
                let mut message: MSG = std::mem::zeroed();
                while GetMessageW(&mut message, none, 0, 0) > 0 {
                    DispatchMessageW(&message);
                }
            }
        })
        .ok()?;
    opened_rx.recv().ok().flatten()
}

unsafe extern "system" fn on_message(
    window: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let signal = match message {
        // By default the window would go away and the node stay.
        WM_CLOSE => "CLOSE-REQUEST",
        // Zero when another program refused and the session goes on.
        WM_ENDSESSION if wparam != 0 => "SESSION-END",
        // SAFETY: what Windows gave this window goes back to it unchanged.
        _ => return unsafe { DefWindowProcW(window, message, wparam, lparam) },
    };
    let ask = unsafe { GetWindowLongPtrW(window, GWLP_USERDATA) as *const UnboundedSender<_> };
    // SAFETY: null, or the sender that `open_window` left there for good.
    if let Some(ask) = unsafe { ask.as_ref() }
        && ask.send(signal).is_ok()
        && message == WM_ENDSESSION
    {
        // The node stops meanwhile, and this thread ends with the process.
        std::thread::sleep(PATIENCE);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::UI::WindowsAndMessaging::{SendMessageW, WM_QUERYENDSESSION};

    #[tokio::test]
    async fn a_request_to_close_and_the_end_of_the_session_are_heard() {
        let (ask, asked) = unbounded_channel();
        let window = open_window(ask).expect("a window nobody sees");
        let mut stop_window = StopWindow { asked };
        // SAFETY: the window lives as long as the process.
        let send = |message, wparam| unsafe { SendMessageW(window as HWND, message, wparam, 0) };

        send(WM_CLOSE, 0);
        assert_ne!(send(WM_QUERYENDSESSION, 0), 0, "agree to the end");
        send(WM_ENDSESSION, 0); // another program refused it
        send(WM_ENDSESSION, 1);
        assert_eq!(stop_window.recv().await, "CLOSE-REQUEST");
        assert_eq!(stop_window.recv().await, "SESSION-END");
        assert!(stop_window.asked.is_empty());
    }
}
