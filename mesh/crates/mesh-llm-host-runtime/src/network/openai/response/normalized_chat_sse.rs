//! Extract SSE events from the HTTP entity, across arbitrary read and chunk boundaries.
use crate::network::openai::response::raw_stream_inspector::BodyFraming;
use crate::network::openai::response::sse_frames::{frame_data, is_keep_alive};
use anyhow::{Result, ensure};

const FRAME_LIMIT: usize = 8 * 1024 * 1024;

pub(super) struct ChatFrames {
    framing: BodyFraming,
    carry: String,
    partial_char: Vec<u8>,
    start: usize,
    scan: usize,
    keep_alive: bool,
}

impl ChatFrames {
    pub(super) fn new(chunked: bool, content_length: Option<usize>) -> Self {
        Self {
            framing: BodyFraming::new(chunked, content_length),
            carry: String::new(),
            partial_char: Vec::new(),
            start: 0,
            scan: 0,
            keep_alive: false,
        }
    }

    pub(super) fn feed(&mut self, bytes: &[u8]) {
        let mut offset = self.carry.len();
        if self.carry.ends_with('\r') {
            offset -= 1;
        }
        self.framing.feed(bytes, |entity| {
            push_utf8(&mut self.carry, &mut self.partial_char, entity);
        });
        // Include a trailing CR from the last read, without rescanning the
        // entire unfinished frame on each new read.
        if self.carry[offset..].contains("\r\n") {
            let normalized = self.carry[offset..].replace("\r\n", "\n");
            self.carry.replace_range(offset.., &normalized);
        }
    }

    pub(super) fn next_data(&mut self) -> Result<Option<String>> {
        while let Some(relative) = self.carry[self.scan..].find("\n\n") {
            let end = self.scan + relative;
            check_size(end - self.start)?;
            let frame = &self.carry[self.start..end];
            self.start = end + 2;
            self.scan = self.start;
            if let Some(data) = frame_data(frame) {
                return Ok(Some(data));
            }
            self.keep_alive |= is_keep_alive(frame);
        }
        if self.start > 0 {
            self.carry.drain(..self.start);
            self.start = 0;
        }
        // A split delimiter can end in LF, CR, or LF followed by CR.
        // Only discount that suffix until the next read confirms it.
        let pending = self.carry.strip_suffix('\r').unwrap_or(&self.carry);
        self.scan = pending.strip_suffix('\n').unwrap_or(pending).len();
        check_size(self.scan)?;
        Ok(None)
    }

    /// Whether a keep-alive came since the last call.
    pub(super) fn take_keep_alive(&mut self) -> bool {
        std::mem::take(&mut self.keep_alive)
    }

    pub(super) fn is_cut(&self, read_failed: bool) -> bool {
        self.framing.is_cut(read_failed)
    }
}

fn check_size(bytes: usize) -> Result<()> {
    ensure!(bytes <= FRAME_LIMIT, "upstream SSE frame exceeds 8 MiB");
    Ok(())
}

/// Append `bytes` to `text`. A character cut by the end of `bytes` waits in
/// `partial` for the read that completes it; bytes that can never be valid
/// become U+FFFD.
fn push_utf8(text: &mut String, partial: &mut Vec<u8>, bytes: &[u8]) {
    partial.extend_from_slice(bytes);
    let mut consumed = 0;
    for chunk in partial.utf8_chunks() {
        text.push_str(chunk.valid());
        consumed += chunk.valid().len();
        let invalid = chunk.invalid();
        if invalid.is_empty() {
            continue;
        }
        let cut_short = consumed + invalid.len() == partial.len()
            && std::str::from_utf8(invalid).is_err_and(|error| error.error_len().is_none());
        if cut_short {
            break;
        }
        text.push(char::REPLACEMENT_CHARACTER);
        consumed += invalid.len();
    }
    partial.drain(..consumed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_bytes_are_replaced_and_do_not_hold_back_the_stream() {
        let mut text = String::new();
        let mut partial = Vec::new();
        push_utf8(&mut text, &mut partial, b"a\xffb\xc3");
        assert_eq!(
            (text.as_str(), partial.as_slice()),
            ("a\u{fffd}b", &b"\xc3"[..])
        );
        push_utf8(&mut text, &mut partial, b"(\xf0\x9f");
        assert_eq!(text, "a\u{fffd}b\u{fffd}(");
        push_utf8(&mut text, &mut partial, b"\x8e\x89");
        assert_eq!(text, "a\u{fffd}b\u{fffd}(🎉");
        assert!(partial.is_empty());
    }

    #[test]
    fn chunk_headers_and_split_delimiters_do_not_count_toward_the_limit() {
        let mut frames = ChatFrames::new(true, None);
        // Simulate a probe containing the first HTTP chunk and part of the next size.
        frames.feed(b"6\r\ndata: \r\n7");
        assert!(frames.next_data().unwrap().is_none());
        let payload = "x".repeat(FRAME_LIMIT - 6);
        let rest = format!("{:x}\r\n{payload}\r\n", payload.len());
        frames.feed(&rest.as_bytes()[1..]);
        assert!(frames.next_data().unwrap().is_none());
        for byte in b"4\r\n\r\n\r" {
            frames.feed(&[*byte]);
            assert!(frames.next_data().unwrap().is_none());
        }
        frames.feed(b"\n\r\n0\r\n\r\n");
        assert_eq!(
            frames.next_data().unwrap().as_deref(),
            Some(payload.as_str())
        );
        assert!(!frames.is_cut(false));
    }

    #[test]
    fn pending_cr_is_counted_when_the_next_byte_is_not_lf() {
        let mut frames = ChatFrames::new(false, None);
        frames.feed(&vec![b'x'; FRAME_LIMIT]);
        frames.feed(b"\r");
        assert!(frames.next_data().unwrap().is_none());
        frames.feed(b"x\n\n");
        assert!(frames.next_data().is_err());
    }
}
