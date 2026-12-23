//! Line splitting and hashing shared by `read`, `edit` and `grep`.
//!
//! A line's content excludes its terminator: `\n`, or `\r\n` when the `\r`
//! directly precedes the `\n`. Every tool hashes that same slice, so the
//! `line:hash` anchors printed by `read` and `grep` are interchangeable.

use memchr::memchr_iter;
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

/// 16-bit content hash, rendered as 4 lowercase hex digits.
pub fn hash(line: &[u8]) -> u16 {
    short(xxh3_64(line))
}

fn short(hash: u64) -> u16 {
    (hash & 0xffff) as u16
}

/// [`hash`] for a line that arrives in pieces.
#[derive(Default)]
pub struct LineHasher(Xxh3);

impl LineHasher {
    pub fn update(&mut self, piece: &[u8]) {
        self.0.update(piece);
    }

    pub fn finish(&self) -> u16 {
        short(self.0.digest())
    }
}

/// Content of a line as the tools see it: `line` with its terminator removed.
/// An unterminated final line is returned unchanged.
pub fn strip_eol(line: &[u8]) -> &[u8] {
    match line.strip_suffix(b"\n") {
        Some(rest) => rest.strip_suffix(b"\r").unwrap_or(rest),
        None => line,
    }
}

/// Byte offsets of one line inside a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Line {
    pub start: usize,
    /// End of the content (terminator excluded).
    pub end: usize,
    /// Start of the next line; equals `end` for an unterminated final line.
    pub next: usize,
}

impl Line {
    pub fn content<'a>(&self, buf: &'a [u8]) -> &'a [u8] {
        &buf[self.start..self.end]
    }

    pub fn has_terminator(&self) -> bool {
        self.next > self.end
    }
}

/// All lines of `buf`. A trailing terminator does not create an empty line.
pub fn spans(buf: &[u8]) -> Vec<Line> {
    let mut lines = Vec::new();
    let mut start = 0;
    for nl in memchr_iter(b'\n', buf) {
        let end = if nl > start && buf[nl - 1] == b'\r' {
            nl - 1
        } else {
            nl
        };
        lines.push(Line {
            start,
            end,
            next: nl + 1,
        });
        start = nl + 1;
    }
    if start < buf.len() {
        lines.push(Line {
            start,
            end: buf.len(),
            next: buf.len(),
        });
    }
    lines
}

/// `"\r\n"` if the first terminator in `buf` is CRLF, else `"\n"`.
pub fn detect_eol(buf: &[u8]) -> &'static [u8] {
    match memchr::memchr(b'\n', buf) {
        Some(i) if i > 0 && buf[i - 1] == b'\r' => b"\r\n",
        _ => b"\n",
    }
}

/// The start of the UTF-8 character containing byte `i` (or `i` itself when
/// the bytes around it are not UTF-8).
pub fn floor_char(content: &[u8], i: usize) -> usize {
    if i >= content.len() {
        return content.len();
    }
    (i.saturating_sub(3)..=i)
        .rev()
        .find(|&j| content[j] & 0xC0 != 0x80)
        .unwrap_or(i)
}

/// Append `<line>:<hash> | <content>` (no trailing newline).
pub fn push_anchored(out: &mut String, line_no: usize, content: &[u8]) {
    use std::fmt::Write;
    let _ = write!(out, "{line_no}:{:04x} | ", hash(content));
    out.push_str(&String::from_utf8_lossy(content));
}

/// `12:9a1f` for the given line content.
pub fn anchor(line_no: usize, content: &[u8]) -> String {
    format!("{line_no}:{:04x}", hash(content))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contents(buf: &[u8]) -> Vec<&[u8]> {
        spans(buf).iter().map(|l| l.content(buf)).collect()
    }

    #[test]
    fn spans_handle_lf_crlf_and_missing_final_newline() {
        assert_eq!(contents(b"a\nb\n"), [b"a" as &[u8], b"b"]);
        assert_eq!(contents(b"a\r\nb"), [b"a" as &[u8], b"b"]);
        assert_eq!(contents(b"a\n\nb\n"), [b"a" as &[u8], b"", b"b"]);
        assert!(contents(b"").is_empty());
        // Lone CR is content, not a terminator; only CRLF is.
        assert_eq!(contents(b"a\rb\nc\r"), [b"a\rb" as &[u8], b"c\r"]);
    }

    #[test]
    fn strip_eol_matches_spans() {
        assert_eq!(strip_eol(b"x\r\n"), b"x");
        assert_eq!(strip_eol(b"x\n"), b"x");
        assert_eq!(strip_eol(b"x\r"), b"x\r");
        assert_eq!(strip_eol(b"x"), b"x");
    }

    #[test]
    fn hash_is_four_lowercase_hex_digits_and_content_sensitive() {
        let a = anchor(3, b"fn main() {");
        assert!(a.starts_with("3:") && a.len() == 6, "{a}");
        assert!(
            a[2..]
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );
        assert_eq!(anchor(3, b"fn main() {"), a);
        assert_ne!(anchor(3, b"fn main() { "), a);
    }

    #[test]
    fn eol_detection_uses_the_first_terminator() {
        assert_eq!(detect_eol(b"a\r\nb\n"), b"\r\n");
        assert_eq!(detect_eol(b"a\nb\r\n"), b"\n");
        assert_eq!(detect_eol(b"abc"), b"\n");
    }
}
