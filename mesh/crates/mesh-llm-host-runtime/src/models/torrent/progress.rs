//! Terminal and TUI progress rendering for BitTorrent model transfers.

use std::io::Write;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use mesh_llm_events::terminal_progress::{
    clear_stderr_line, ratio_complete_u64, render_inline_progress_bar,
};
use mesh_llm_events::{ModelProgressStatus, OutputEvent, emit_event, interactive_tui_active};
use mesh_llm_torrent::TorrentDownloadProgress;

use crate::models::DownloadTransferStats;

const PROGRESS_BAR_WIDTH: u16 = 32;

pub(super) fn render_torrent_progress(
    label: &str,
    snap: &TorrentDownloadProgress,
    last_draw: &Mutex<Option<Instant>>,
) {
    let now = Instant::now();
    let complete = snap.total_bytes > 0 && snap.bytes_completed >= snap.total_bytes;
    if let Ok(mut guard) = last_draw.lock() {
        if !complete
            && guard.is_some_and(|prev| now.duration_since(prev) < Duration::from_millis(200))
        {
            return;
        }
        *guard = Some(now);
    }

    if interactive_tui_active() {
        let _ = emit_event(OutputEvent::ModelDownloadProgress {
            label: label.to_string(),
            file: Some(format!("{label} (BitTorrent · {} peers)", snap.live_peers)),
            downloaded_bytes: Some(snap.bytes_completed),
            total_bytes: (snap.total_bytes > 0).then_some(snap.total_bytes),
            status: if complete {
                ModelProgressStatus::Ready
            } else {
                ModelProgressStatus::Downloading
            },
        });
        return;
    }

    let mut err = mesh_llm_events::console_err();
    if complete {
        let _ = clear_stderr_line();
        return;
    }
    let ratio = if snap.total_bytes == 0 {
        0.0
    } else {
        ratio_complete_u64(snap.bytes_completed, snap.total_bytes)
    };
    let bar = render_inline_progress_bar(ratio, PROGRESS_BAR_WIDTH);
    let pct = (ratio * 100.0).min(100.0);
    let speed = if snap.download_bytes_per_sec > 0.0 {
        format!(" · {}/s", format_bytes(snap.download_bytes_per_sec as u64))
    } else {
        String::new()
    };
    let _ = write!(
        err,
        "\r\x1b[KDownloading (BT · {} peers)  {:>5.1}%  {}  {} / {}{}",
        snap.live_peers,
        pct,
        bar,
        format_bytes(snap.bytes_completed),
        format_bytes(snap.total_bytes),
        speed,
    );
    let _ = err.flush();
}

pub(super) fn transfer_stats_from_download(
    bytes: u64,
    elapsed: Duration,
) -> Option<DownloadTransferStats> {
    if bytes == 0 {
        return None;
    }
    let secs = elapsed.as_secs_f64();
    let bytes_per_sec = (secs > 0.0).then_some(bytes as f64 / secs);
    Some(DownloadTransferStats {
        bytes,
        elapsed,
        bytes_per_sec,
    })
}

fn format_bytes(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1}GB", bytes as f64 / 1e9)
    } else if bytes >= 1_000_000 {
        format!("{:.0}MB", bytes as f64 / 1e6)
    } else if bytes >= 1_000 {
        format!("{:.0}KB", bytes as f64 / 1e3)
    } else {
        format!("{bytes}B")
    }
}
