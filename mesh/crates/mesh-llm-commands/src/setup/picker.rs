//! The attended plugin picker behind `--plugin-disclosure`: one multi-select
//! instead of a question per plugin. Every disclosed plugin starts checked —
//! installing them is the default — and space toggles, enter confirms.
//!
//! Raw keys come from crossterm: arrows (or j/k) move, space toggles, enter
//! submits, Esc and Ctrl-C abort. A terminal that cannot go raw, and a piped
//! stdin, return `None`; the caller treats that as "install nothing", the
//! same as today's declined prompts, and setup offers the plugins again
//! later.

use std::io::{self, IsTerminal, Write};

use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};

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
    let _ = draw(&mut err, &render_frame(message, rows, &checks, cursor), 0);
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
        let _ = draw(
            &mut err,
            &render_frame(message, rows, &checks, cursor),
            rows.len() + 1,
        );
    };
    let _ = crossterm::terminal::disable_raw_mode();
    let _ = crossterm::execute!(err, crossterm::cursor::Show);
    let _ = erase(&mut err, rows.len() + 1);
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

/// Clear `line_count` lines upward and write `frame` at the top of them.
fn draw(err: &mut impl Write, frame: &str, line_count: usize) -> io::Result<()> {
    erase(err, line_count)?;
    write!(err, "{frame}")?;
    err.flush()
}

/// Move the cursor to the start of a block of `line_count` lines, clearing
/// each one.
fn erase(err: &mut impl Write, line_count: usize) -> io::Result<()> {
    write!(err, "\r\x1b[2K")?;
    for _ in 1..line_count {
        write!(err, "\x1b[1A\x1b[2K")?;
    }
    if line_count > 0 {
        err.flush()?;
    }
    Ok(())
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
}
