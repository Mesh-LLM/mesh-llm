//! Text supplied by peers in model advertisements and display labels.

/// Whether a character moves the cursor, ends the line, or changes the
/// direction text is drawn in.
pub fn hidden(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{61c}' | '\u{2028}' | '\u{2029}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}'
        )
}
