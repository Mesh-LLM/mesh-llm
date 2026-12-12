//! Setup's attended plugin picker: one multi-select
//! instead of a question per plugin. Every disclosed plugin starts checked —
//! installing them is the default — and space toggles, enter confirms.
//!
//! Raw keys come from crossterm: arrows (or j/k) move, space toggles, enter
//! submits, Esc and Ctrl-C abort. Redraws erase the exact rows the previous
//! frame occupied — wrapping included — with only cursor-up and erase-line,
//! which every terminal honors; save/restore-cursor is deliberately avoided
//! because embedded terminals often ignore it. A terminal that cannot go
//! raw, and a piped stdin, return `None`; the caller treats that as "install
//! nothing", the same as today's declined prompts, and setup offers the
//! plugins again later.

use std::io::{self, IsTerminal, Write};

use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use unicode_width::UnicodeWidthStr;

/// The picker's question, shown above the rows while selecting.
pub(crate) const PICKER_MESSAGE: &str =
    "Recommended plugins — space toggles, enter installs the checked ones";

/// The checked state the picker starts from: everything disclosed is checked,
/// so pressing enter without touching anything installs all of it.
pub(crate) fn initial_checks(row_count: usize) -> Vec<bool> {
    vec![true; row_count]
}

/// Ask which rows to keep. Returns the checked state per row in the order
/// given, or `None` when the operator aborted or no terminal is attached.
pub(crate) fn multi_select(message: &str, rows: &[String]) -> Option<Vec<bool>> {
    if rows.is_empty() || !io::stdin().is_terminal() || !io::stderr().is_terminal() {
        return None;
    }
    let mut checks = initial_checks(rows.len());
    let mut cursor = 0usize;
    crossterm::terminal::enable_raw_mode().ok()?;
    let mut err = mesh_llm_events::console_err();
    let _ = crossterm::execute!(err, crossterm::cursor::Hide);
    let frame = render_frame(message, rows, &checks, cursor);
    let _ = write_frame(&mut err, &frame);
    let mut drawn_rows = frame_rows(&frame, terminal_columns());
    let picked = loop {
        let Ok(Event::Key(key)) = event::read() else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        match (key.code, key.modifiers.contains(KeyModifiers::CONTROL)) {
            (KeyCode::Char('c'), true) | (KeyCode::Esc, _) => break None,
            (KeyCode::Up | KeyCode::Char('k'), _) if cursor > 0 => cursor -= 1,
            (KeyCode::Down | KeyCode::Char('j'), _) if cursor + 1 < rows.len() => cursor += 1,
            (KeyCode::Char(' '), _) => checks[cursor] = !checks[cursor],
            (KeyCode::Enter, _) => break Some(std::mem::take(&mut checks)),
            _ => continue,
        }
        let frame = render_frame(message, rows, &checks, cursor);
        let _ = erase_frame(&mut err, drawn_rows);
        let _ = write_frame(&mut err, &frame);
        drawn_rows = frame_rows(&frame, terminal_columns());
    };
    let _ = erase_frame(&mut err, drawn_rows);
    let _ = crossterm::terminal::disable_raw_mode();
    let _ = crossterm::execute!(err, crossterm::cursor::Show);
    picked
}

/// One frame of the picker: the question, then each row with its cursor and
/// checkbox. Lines join with `\r\n` because raw mode does no line ending of
/// its own.
fn render_frame(message: &str, rows: &[String], checks: &[bool], cursor: usize) -> String {
    let mut lines = vec![format!("◆  {message}")];
    for (index, row) in rows.iter().enumerate() {
        let pointer = if index == cursor { "❯" } else { " " };
        let checkbox = if checks[index] { "◉" } else { "◯" };
        lines.push(format!("│  {pointer} {checkbox} {row}"));
    }
    lines.join("\r\n")
}

/// Terminal width in columns, for wrap math; 80 when it cannot be read.
fn terminal_columns() -> usize {
    crossterm::terminal::size()
        .map(|(columns, _)| columns as usize)
        .unwrap_or(80)
        .max(1)
}

/// How many terminal rows `frame` occupies at `columns`: a line wider than
/// the terminal wraps onto several rows, and a redraw has to clear every one
/// of them. Counting logical lines instead leaves the wrapped tail behind
/// and marches the frame down the screen on every keypress.
fn frame_rows(frame: &str, columns: usize) -> usize {
    frame
        .lines()
        .map(|line| line.width().div_ceil(columns).max(1))
        .sum()
}

/// Erase a frame of `row_count` terminal rows, ending at the frame's first
/// row. Only cursor-up and erase-line are used: they work in every terminal,
/// unlike save/restore-cursor, which embedded terminals often ignore.
fn erase_frame(err: &mut impl Write, row_count: usize) -> io::Result<()> {
    if row_count == 0 {
        return Ok(());
    }
    write!(err, "\r\x1b[2K")?;
    for _ in 1..row_count {
        write!(err, "\x1b[1A\x1b[2K")?;
    }
    err.flush()
}

/// Write the frame at the cursor; the caller erases the previous frame first.
fn write_frame(err: &mut impl Write, frame: &str) -> io::Result<()> {
    write!(err, "{frame}")?;
    err.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> Vec<String> {
        vec![
            "capsules   v0.1.26  Keeps a signed, digest-only record.".to_string(),
            "flash-moe  v0.1.2   Connects mesh-llm to a Flash-MoE endpoint.".to_string(),
        ]
    }

    #[test]
    fn the_picker_starts_with_every_plugin_checked() {
        assert_eq!(initial_checks(3), vec![true, true, true]);
    }

    #[test]
    fn the_frame_shows_the_question_and_one_marked_row_per_plugin() {
        let frame = render_frame(PICKER_MESSAGE, &rows(), &[true, false], 1);
        let lines: Vec<&str> = frame.split("\r\n").collect();
        assert_eq!(lines.len(), 3, "{frame}");
        assert_eq!(lines[0], format!("◆  {PICKER_MESSAGE}"));
        assert_eq!(
            lines[1],
            "│    ◉ capsules   v0.1.26  Keeps a signed, digest-only record."
        );
        assert_eq!(
            lines[2],
            "│  ❯ ◯ flash-moe  v0.1.2   Connects mesh-llm to a Flash-MoE endpoint."
        );
    }

    #[test]
    fn the_cursor_and_the_checkbox_move_independently() {
        let frame = render_frame(PICKER_MESSAGE, &rows(), &[false, true], 0);
        let lines: Vec<&str> = frame.split("\r\n").collect();
        assert_eq!(
            lines[1],
            "│  ❯ ◯ capsules   v0.1.26  Keeps a signed, digest-only record."
        );
        assert_eq!(
            lines[2],
            "│    ◉ flash-moe  v0.1.2   Connects mesh-llm to a Flash-MoE endpoint."
        );
    }

    #[test]
    fn the_frame_counts_wrapped_rows_not_logical_lines() {
        let fits = "x".repeat(70);
        let wraps = "y".repeat(100);
        let frame = format!("{fits}\r\n{wraps}\r\n{fits}");
        assert_eq!(frame_rows(&frame, 80), 4, "1 + 2 wrapped + 1");
        assert_eq!(frame_rows(&"z".repeat(160), 80), 2, "exact multiple");
        assert_eq!(frame_rows("", 80), 0, "an empty frame occupies no rows");
        assert_eq!(frame_rows(&wraps, 1), 100);
    }

    #[test]
    fn the_redraw_erases_every_row_the_previous_frame_occupied() {
        let mut buf = Vec::new();
        erase_frame(&mut buf, 0).unwrap();
        assert!(buf.is_empty(), "the first frame erases nothing");

        let mut buf = Vec::new();
        erase_frame(&mut buf, 3).unwrap();
        assert_eq!(buf, b"\r\x1b[2K\x1b[1A\x1b[2K\x1b[1A\x1b[2K");
    }
}
