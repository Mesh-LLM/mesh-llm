//! Text that console tools such as `schtasks` write to a pipe.

/// Decodes the captured output of a console tool.
///
/// On Windows these tools write in the code page of the console, which is
/// rarely UTF-8: read as UTF-8, a French "Accès refusé" loses its accents.
pub fn decode_console_output(bytes: &[u8]) -> String {
    #[cfg(windows)]
    if let Some(text) = decode_code_page(bytes, console_code_page()) {
        return text;
    }
    String::from_utf8_lossy(bytes).into_owned()
}

/// The code page a console tool started from this process writes in. Without a
/// console here, the tool gets a new one, which starts with the OEM code page.
#[cfg(windows)]
fn console_code_page() -> u32 {
    use windows_sys::Win32::Globalization::GetOEMCP;
    use windows_sys::Win32::System::Console::GetConsoleOutputCP;

    // SAFETY: neither call takes an argument or has a precondition.
    match unsafe { GetConsoleOutputCP() } {
        0 => unsafe { GetOEMCP() },
        code_page => code_page,
    }
}

/// `None` when Windows does not have `code_page`.
#[cfg(windows)]
fn decode_code_page(bytes: &[u8], code_page: u32) -> Option<String> {
    use windows_sys::Win32::Globalization::MultiByteToWideChar;

    if bytes.is_empty() {
        return Some(String::new());
    }
    let length = i32::try_from(bytes.len()).ok()?;
    let convert = |wide: *mut u16, capacity: i32| {
        // SAFETY: `bytes` holds `length` bytes, and `wide` is either null with
        // no capacity, which asks for the size, or holds `capacity` units.
        let units =
            unsafe { MultiByteToWideChar(code_page, 0, bytes.as_ptr(), length, wide, capacity) };
        usize::try_from(units).ok().filter(|units| *units > 0)
    };
    let mut wide = vec![0u16; convert(std::ptr::null_mut(), 0)?];
    let capacity = i32::try_from(wide.len()).ok()?;
    let written = convert(wide.as_mut_ptr(), capacity)?;
    Some(String::from_utf16_lossy(&wide[..written]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_ascii_output_reads_the_same_everywhere() {
        assert_eq!(decode_console_output(b""), "");
        assert_eq!(
            decode_console_output(b"\"\\mesh-llm\",\"N/A\"\r\n"),
            "\"\\mesh-llm\",\"N/A\"\r\n"
        );
    }

    #[cfg(windows)]
    #[test]
    fn output_is_read_in_the_code_page_of_the_console() {
        // What a French `schtasks` writes under three console code pages.
        for (code_page, bytes) in [
            (850, &b"Acc\x8As refus\x82."[..]),
            (1252, &b"Acc\xE8s refus\xE9."[..]),
            (65001, "Accès refusé.".as_bytes()),
        ] {
            assert_eq!(
                decode_code_page(bytes, code_page).as_deref(),
                Some("Accès refusé."),
                "code page {code_page}"
            );
        }
        assert_eq!(decode_code_page(b"text", 99_999), None);
    }

    /// The decoder must use the page a real tool writes in, whatever this
    /// machine's language is.
    #[cfg(windows)]
    #[test]
    fn a_real_tool_is_read_without_replacement_characters() {
        let output = std::process::Command::new("schtasks")
            .args(["/Query", "/TN", "mesh-llm-test-task-that-does-not-exist"])
            .output()
            .expect("schtasks should run");

        assert!(!output.status.success());
        let said = decode_console_output(&output.stderr);
        assert!(!said.trim().is_empty());
        assert!(!said.contains('\u{FFFD}'), "{said}");
    }
}
