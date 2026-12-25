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

#[cfg(test)]
mod tests {
    use super::escape_single_quoted;

    #[test]
    fn every_quote_powershell_reads_as_an_apostrophe_is_doubled() {
        for quote in ['\'', '\u{2018}', '\u{2019}', '\u{201A}', '\u{201B}'] {
            assert_eq!(
                escape_single_quoted(&format!("a{quote}b")),
                format!("a{quote}{quote}b")
            );
        }
        let untouched = "C:\\PC \"été\" `$x` \u{201C}y\u{201D}";
        assert_eq!(escape_single_quoted(untouched), untouched);
    }
}
