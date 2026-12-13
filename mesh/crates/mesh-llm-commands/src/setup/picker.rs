//! Setup's attended plugin picker: one multi-select instead of a question per
//! plugin. Every disclosed plugin starts checked — installing them is the
//! default — and space toggles, enter confirms.
//!
//! The frame is rendered by ratatui on an inline viewport, the same terminal
//! stack the dashboard uses: ratatui owns the redraw (buffer diffs, absolute
//! cursor addressing, wrap-aware rows) and nothing here hand-rolls erase
//! math. Keys come from crossterm: arrows (or j/k) move, space toggles,
//! enter submits, Esc and Ctrl-C abort. A terminal that cannot go raw, a
//! piped stdin, a JSON sink that owns the console, or a terminal that never
//! answers the inline viewport's cursor-position query report
//! [`PickerOutcome::Unavailable`]; the caller then falls back to the
//! unattended shape — disclose, install what setup recommends — rather than
//! reading a terminal's limits as the operator declining. An abort keeps
//! nothing, and either way setup offers the plugins again later.

use std::io::{self, IsTerminal};

use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::{
    Frame, Terminal, TerminalOptions, Viewport,
    backend::CrosstermBackend,
    text::{Line, Text},
    widgets::{Clear, Paragraph, Widget, Wrap},
};

/// The picker's question, shown above the rows while selecting.
pub(crate) const PICKER_MESSAGE: &str =
    "Recommended plugins — space toggles, enter installs the checked ones";

/// The checked state the picker starts from: everything disclosed is checked,
/// so pressing enter without touching anything installs all of it.
pub(crate) fn initial_checks(row_count: usize) -> Vec<bool> {
    vec![true; row_count]
}

/// What the operator's turn at the picker produced. "Nothing kept" and "no
/// picker could run here" are deliberately different: the first is a choice
/// setup records, the second is a terminal setup has to work around.
pub(crate) enum PickerOutcome {
    /// The checked state per row, in the order given.
    Kept(Vec<bool>),
    /// The operator backed out (Esc or Ctrl-C): keep nothing.
    Aborted,
    /// No picker could run here — no terminal, a JSON sink, an active
    /// dashboard, a terminal that cannot go raw, or one that never answered
    /// the cursor-position query the inline viewport needs.
    Unavailable,
}

/// Ask which rows to keep. Returns the checked state per row in the order
/// given, or why there is none.
pub(crate) fn multi_select(message: &str, rows: &[String]) -> PickerOutcome {
    if rows.is_empty()
        || !io::stdin().is_terminal()
        || !io::stderr().is_terminal()
        || mesh_llm_events::json_mode_enabled()
        || mesh_llm_events::interactive_tui_active()
    {
        return PickerOutcome::Unavailable;
    }
    if crossterm::terminal::enable_raw_mode().is_err() {
        return PickerOutcome::Unavailable;
    }
    let picked = run_picker(message, rows);
    let _ = crossterm::terminal::disable_raw_mode();
    picked
}

/// The picker's terminal: ratatui's inline viewport over crossterm on the
/// dashboard's own console writer.
type PickerTerminal = Terminal<CrosstermBackend<mesh_llm_events::ConsoleWriter>>;

/// Open the inline viewport at `height`. The inline viewport asks the terminal
/// for its cursor position and gives up when nothing answers, leaving nothing
/// to draw into; the caller reports that as [`PickerOutcome::Unavailable`].
fn open_picker_terminal(height: u16) -> io::Result<PickerTerminal> {
    Terminal::with_options(
        CrosstermBackend::new(mesh_llm_events::console_err()),
        TerminalOptions {
            viewport: Viewport::Inline(height),
        },
    )
}

fn run_picker(message: &str, rows: &[String]) -> PickerOutcome {
    let mut checks = initial_checks(rows.len());
    let mut cursor = 0usize;
    let mut columns = terminal_columns();
    let Ok(mut terminal) = open_picker_terminal(viewport_height(message, rows, columns)) else {
        return PickerOutcome::Unavailable;
    };
    if terminal
        .draw(|frame| render(frame, message, rows, &checks, cursor))
        .is_err()
    {
        return PickerOutcome::Unavailable;
    }

    let picked = loop {
        let key = match event::read() {
            Ok(Event::Key(key)) => key,
            Ok(Event::Resize(next_columns, _)) => {
                if next_columns.max(1) != columns {
                    columns = next_columns.max(1);
                    // The viewport height was sized for the old width; a
                    // narrower terminal wraps the same rows into more of them
                    // and the fixed inline height would clip the tail. Rebuild
                    // at the new width so ratatui re-wraps into a viewport that
                    // still fits, carrying the selection across.
                    if !rebuild_picker_terminal(
                        &mut terminal,
                        message,
                        rows,
                        &checks,
                        cursor,
                        columns,
                    ) {
                        break PickerOutcome::Unavailable;
                    }
                }
                continue;
            }
            // Focus, mouse and paste events carry nothing for the picker.
            Ok(_) => continue,
            // The terminal went away (hangup, a closed pty): `event::read`
            // keeps returning the same error, so retrying would spin at full
            // CPU. Report that there is no picker rather than looping.
            Err(_) => break PickerOutcome::Unavailable,
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        match (key.code, key.modifiers.contains(KeyModifiers::CONTROL)) {
            (KeyCode::Char('c'), true) | (KeyCode::Esc, _) => break PickerOutcome::Aborted,
            (KeyCode::Up | KeyCode::Char('k'), _) if cursor > 0 => cursor -= 1,
            (KeyCode::Down | KeyCode::Char('j'), _) if cursor + 1 < rows.len() => cursor += 1,
            (KeyCode::Char(' '), _) => checks[cursor] = !checks[cursor],
            (KeyCode::Enter, _) => break PickerOutcome::Kept(std::mem::take(&mut checks)),
            _ => continue,
        }
        if terminal
            .draw(|frame| render(frame, message, rows, &checks, cursor))
            .is_err()
        {
            break PickerOutcome::Unavailable;
        }
    };
    close_picker_terminal(&mut terminal);
    picked
}

/// Replace the inline viewport with one sized for `columns`, after erasing and
/// parking the cursor at the current viewport's origin so the new viewport
/// anchors where the old one was. Returns whether the picker may continue.
fn rebuild_picker_terminal(
    terminal: &mut PickerTerminal,
    message: &str,
    rows: &[String],
    checks: &[bool],
    cursor: usize,
    columns: u16,
) -> bool {
    close_picker_terminal(terminal);
    match open_picker_terminal(viewport_height(message, rows, columns)) {
        Ok(next) => {
            *terminal = next;
            terminal
                .draw(|frame| render(frame, message, rows, checks, cursor))
                .is_ok()
        }
        Err(_) => false,
    }
}

/// Blank the viewport out and park the cursor at its first row, where the
/// caller prints the record. ratatui addresses every cell absolutely, so this
/// erases exactly the rows the picker occupied — wrapping included — with no
/// line counting of our own. `Frame::set_cursor_position` is absolute on the
/// backend, so anchor to the viewport's own origin rather than Position::ORIGIN,
/// which is the top of the screen.
fn close_picker_terminal(terminal: &mut PickerTerminal) {
    let _ = terminal.draw(|frame| {
        Clear.render(frame.area(), frame.buffer_mut());
        frame.set_cursor_position(frame.area().as_position());
    });
}

/// Draw one frame of the picker: the question, then each row with its cursor
/// and checkbox. Paragraph wraps rows wider than the viewport, so no width
/// math lives in the render path.
fn render(frame: &mut Frame, message: &str, rows: &[String], checks: &[bool], cursor: usize) {
    let lines: Vec<Line<'_>> = picker_lines(message, rows, checks, cursor);
    Paragraph::new(Text::from(lines))
        .wrap(Wrap { trim: false })
        .render(frame.area(), frame.buffer_mut());
}

/// The picker's logical lines: the question, then each row with its cursor
/// and checkbox. The drawn frame and the viewport height both come from this
/// one place, so they can never disagree about what the picker contains.
fn picker_lines<'a>(
    message: &'a str,
    rows: &'a [String],
    checks: &'a [bool],
    cursor: usize,
) -> Vec<Line<'a>> {
    let mut lines = vec![Line::from(format!("◆  {message}"))];
    for (index, row) in rows.iter().enumerate() {
        let pointer = if index == cursor { "❯" } else { " " };
        let checkbox = if checks[index] { "◉" } else { "◯" };
        lines.push(Line::from(format!("│  {pointer} {checkbox} {row}")));
    }
    lines
}

/// Terminal width in columns, for the viewport height; 80 when it cannot be
/// read.
fn terminal_columns() -> u16 {
    crossterm::terminal::size()
        .map(|(columns, _)| columns)
        .unwrap_or(80)
        .max(1)
}

/// How many terminal rows the picker needs. It comes from ratatui's own word
/// wrapping (`Paragraph::line_count`, the same code that draws the frame), not
/// from a width estimate: word wrap breaks only at spaces, so a wide line with
/// a short last word needs more rows than `width ÷ columns` suggests — sizing
/// the viewport that way clipped the final wrapped row.
fn viewport_height(message: &str, rows: &[String], columns: u16) -> u16 {
    let checks = initial_checks(rows.len());
    let lines = picker_lines(message, rows, &checks, 0);
    let paragraph = Paragraph::new(Text::from(lines)).wrap(Wrap { trim: false });
    u16::try_from(paragraph.line_count(columns.max(1))).unwrap_or(u16::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::{backend::TestBackend, layout::Rect};

    fn rows() -> Vec<String> {
        vec![
            "capsules   v0.1.26  Keeps a signed, digest-only record.".to_string(),
            "flash-moe  v0.1.2   Connects mesh-llm to a Flash-MoE endpoint.".to_string(),
        ]
    }

    /// The text a `TestBackend` shows on one row, trailing blanks trimmed.
    fn row_text(backend: &TestBackend, y: u16) -> String {
        let buffer = backend.buffer();
        let mut line = String::new();
        for x in 0..buffer.area().width {
            line.push_str(buffer[(x, y)].symbol());
        }
        line.trim_end().to_string()
    }

    #[test]
    fn the_picker_starts_with_every_plugin_checked() {
        assert_eq!(initial_checks(3), vec![true, true, true]);
    }

    #[test]
    fn the_frame_shows_the_question_and_one_marked_row_per_plugin() {
        let backend = TestBackend::new(100, 4);
        let mut terminal = Terminal::with_options(
            backend,
            TerminalOptions {
                viewport: Viewport::Fixed(Rect::new(0, 0, 100, 4)),
            },
        )
        .unwrap();
        terminal
            .draw(|frame| render(frame, PICKER_MESSAGE, &rows(), &[true, false], 1))
            .unwrap();

        assert_eq!(
            row_text(terminal.backend(), 0),
            format!("◆  {PICKER_MESSAGE}")
        );
        assert_eq!(
            row_text(terminal.backend(), 1),
            "│    ◉ capsules   v0.1.26  Keeps a signed, digest-only record."
        );
        assert_eq!(
            row_text(terminal.backend(), 2),
            "│  ❯ ◯ flash-moe  v0.1.2   Connects mesh-llm to a Flash-MoE endpoint."
        );
        assert_eq!(
            row_text(terminal.backend(), 3),
            "",
            "one spare row stays blank"
        );
    }

    #[test]
    fn the_cursor_and_the_checkbox_move_independently() {
        let backend = TestBackend::new(100, 3);
        let mut terminal = Terminal::with_options(
            backend,
            TerminalOptions {
                viewport: Viewport::Fixed(Rect::new(0, 0, 100, 3)),
            },
        )
        .unwrap();
        terminal
            .draw(|frame| render(frame, PICKER_MESSAGE, &rows(), &[false, true], 0))
            .unwrap();

        assert_eq!(
            row_text(terminal.backend(), 1),
            "│  ❯ ◯ capsules   v0.1.26  Keeps a signed, digest-only record."
        );
        assert_eq!(
            row_text(terminal.backend(), 2),
            "│    ◉ flash-moe  v0.1.2   Connects mesh-llm to a Flash-MoE endpoint."
        );
    }

    #[test]
    fn a_row_wider_than_the_terminal_wraps_inside_the_viewport() {
        let rows = vec![format!("capsules  v0.1.26  {}", "w".repeat(80))];
        let columns = 30;
        let height = viewport_height("q", &rows, columns);
        let backend = TestBackend::new(columns, height);
        let mut terminal = Terminal::with_options(
            backend,
            TerminalOptions {
                viewport: Viewport::Fixed(Rect::new(0, 0, columns, height)),
            },
        )
        .unwrap();
        terminal
            .draw(|frame| render(frame, "q", &rows, &[true], 0))
            .unwrap();

        assert_eq!(row_text(terminal.backend(), 0), "◆  q");
        assert!(
            row_text(terminal.backend(), 1).starts_with("│  ❯ ◉ capsules  v0.1.26"),
            "{}",
            row_text(terminal.backend(), 1)
        );
        assert!(
            !row_text(terminal.backend(), height - 1).is_empty(),
            "the wrapped tail must fit inside the viewport height"
        );
    }

    /// Draw the picker at `columns` for as many rows as [`viewport_height`]
    /// asks for, and return every displayed row.
    fn render_at(columns: u16, rows: &[String]) -> Vec<String> {
        let height = viewport_height("q", rows, columns);
        let backend = TestBackend::new(columns, height);
        let mut terminal = Terminal::with_options(
            backend,
            TerminalOptions {
                viewport: Viewport::Fixed(Rect::new(0, 0, columns, height)),
            },
        )
        .unwrap();
        terminal
            .draw(|frame| render(frame, "q", rows, &vec![true; rows.len()], 0))
            .unwrap();
        (0..height)
            .map(|y| row_text(terminal.backend(), y))
            .collect()
    }

    #[test]
    fn the_viewport_height_counts_wrapped_rows_not_logical_lines() {
        assert_eq!(
            viewport_height("q", &[], 80),
            1,
            "the question line alone occupies one row"
        );
        assert_eq!(
            viewport_height("q", &["short".to_string()], 80),
            2,
            "question + one row that fits"
        );
        assert!(
            viewport_height("q", &["x".repeat(100)], 80) > 2,
            "a row wider than the terminal needs more than one row of its own"
        );
        assert!(
            viewport_height("q", &["x".repeat(100)], 1)
                > viewport_height("q", &["x".repeat(100)], 80),
            "narrower terminals need more rows"
        );
    }

    /// The bug this replaced: at 80 columns this description wraps to
    /// "…or Lemonade" plus "Server.", and sizing the viewport from
    /// `width ÷ columns` dropped the last word. Word wrap only breaks at
    /// spaces, so the height has to come from the renderer's own wrapping.
    #[test]
    fn the_last_word_of_a_wrapped_description_stays_inside_the_viewport() {
        let rows = vec![
            "openai-endpoint  v0.3.0   Routes mesh-llm inference to an external \
             OpenAI-compatible endpoint such as llama.cpp, vLLM, TGI, Ollama, or \
             Lemonade Server."
                .to_string(),
        ];
        let displayed = render_at(80, &rows);

        assert_eq!(displayed[0], "◆  q");
        assert_eq!(
            displayed.last().map(String::as_str),
            Some("Server."),
            "every wrapped row is inside the viewport: {displayed:#?}"
        );
        assert!(
            displayed.contains(
                &"OpenAI-compatible endpoint such as llama.cpp, vLLM, TGI, Ollama, or Lemonade"
                    .to_string()
            ),
            "the middle wrapped row is visible: {displayed:#?}"
        );
    }
}
