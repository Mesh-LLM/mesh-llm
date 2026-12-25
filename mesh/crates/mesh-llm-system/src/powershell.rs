//! Text for the Windows PowerShell scripts that MeshLLM writes.

/// Escapes `text` for a single-quoted PowerShell string.
///
/// PowerShell reads the typographic single quotes, U+2018 to U+201B, like `'`.
/// Each of them, doubled, stands for itself.
pub fn escape_single_quoted(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for character in text.chars() {
        if matches!(character, '\'' | '\u{2018}'..='\u{201B}') {
            escaped.push(character);
        }
        escaped.push(character);
    }
    escaped
}
