//! Multi-line input buffer with a cursor and submit history.

use unicode_width::UnicodeWidthChar;

#[derive(Default)]
pub struct Composer {
    text: String,
    /// Byte offset into `text`, always on a char boundary.
    cursor: usize,
    history: Vec<String>,
    /// Index into `history` while browsing; `None` when editing fresh input.
    browsing: Option<usize>,
    /// Input typed before browsing started, restored when browsing ends.
    draft: String,
    /// Column kept across consecutive Up/Down moves.
    want_col: Option<usize>,
}

/// Soft-wrapped rows of the buffer plus where the cursor sits among them.
pub struct Visual {
    pub rows: Vec<String>,
    pub cursor_row: usize,
    pub cursor_col: usize,
}

impl Composer {
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn set_text(&mut self, text: &str) {
        self.text = text.to_string();
        self.cursor = self.text.len();
        self.want_col = None;
    }

    pub fn clear(&mut self) {
        self.set_text("");
        self.browsing = None;
    }

    /// Take the text for submission and remember it in the history.
    pub fn take(&mut self) -> String {
        let text = std::mem::take(&mut self.text);
        self.cursor = 0;
        self.browsing = None;
        self.draft.clear();
        self.want_col = None;
        if !text.trim().is_empty() && self.history.last() != Some(&text) {
            self.history.push(text.clone());
        }
        text
    }

    pub fn insert_char(&mut self, c: char) {
        self.text.insert(self.cursor, c);
        self.cursor += c.len_utf8();
        self.edited();
    }

    /// Insert text verbatim (paste); `\r\n` and `\r` become `\n`.
    pub fn insert_str(&mut self, s: &str) {
        let s = s.replace("\r\n", "\n").replace('\r', "\n");
        self.text.insert_str(self.cursor, &s);
        self.cursor += s.len();
        self.edited();
    }

    pub fn newline(&mut self) {
        self.insert_char('\n');
    }

    pub fn backspace(&mut self) {
        if let Some(prev) = self.prev_boundary(self.cursor) {
            self.text.replace_range(prev..self.cursor, "");
            self.cursor = prev;
            self.edited();
        }
    }

    pub fn delete(&mut self) {
        if let Some(next) = self.next_boundary(self.cursor) {
            self.text.replace_range(self.cursor..next, "");
            self.edited();
        }
    }

    pub fn left(&mut self) {
        if let Some(p) = self.prev_boundary(self.cursor) {
            self.cursor = p;
        }
        self.want_col = None;
    }

    pub fn right(&mut self) {
        if let Some(n) = self.next_boundary(self.cursor) {
            self.cursor = n;
        }
        self.want_col = None;
    }

    pub fn home(&mut self) {
        self.cursor = self.line_start(self.cursor);
        self.want_col = None;
    }

    pub fn end(&mut self) {
        self.cursor = self.line_end(self.cursor);
        self.want_col = None;
    }

    pub fn word_left(&mut self) {
        let before = &self.text[..self.cursor];
        let trimmed = before.trim_end_matches(|c: char| !c.is_alphanumeric());
        let word_start = trimmed
            .trim_end_matches(|c: char| c.is_alphanumeric())
            .len();
        self.cursor = word_start;
        self.want_col = None;
    }

    pub fn word_right(&mut self) {
        let after = &self.text[self.cursor..];
        let skipped = after.len()
            - after
                .trim_start_matches(|c: char| !c.is_alphanumeric())
                .len();
        let rest = &after[skipped..];
        let word = rest.len() - rest.trim_start_matches(|c: char| c.is_alphanumeric()).len();
        self.cursor += skipped + word;
        self.want_col = None;
    }

    /// Ctrl+W: delete the word before the cursor.
    pub fn delete_word_back(&mut self) {
        let end = self.cursor;
        self.word_left();
        self.text.replace_range(self.cursor..end, "");
        self.edited();
    }

    /// Ctrl+U: delete to the start of the line.
    pub fn kill_to_line_start(&mut self) {
        let start = self.line_start(self.cursor);
        self.text.replace_range(start..self.cursor, "");
        self.cursor = start;
        self.edited();
    }

    /// Ctrl+K: delete to the end of the line.
    pub fn kill_to_line_end(&mut self) {
        let end = self.line_end(self.cursor);
        self.text.replace_range(self.cursor..end, "");
        self.edited();
    }

    pub fn on_first_line(&self) -> bool {
        !self.text[..self.cursor].contains('\n')
    }

    pub fn on_last_line(&self) -> bool {
        !self.text[self.cursor..].contains('\n')
    }

    /// Move up one logical line; `false` (and no move) when already on the first.
    pub fn up(&mut self) -> bool {
        if self.on_first_line() {
            return false;
        }
        let col = self.want_col.unwrap_or_else(|| self.column());
        let line_start = self.line_start(self.cursor);
        let prev_end = line_start - 1;
        let prev_start = self.line_start(prev_end);
        self.cursor = self.byte_at_column(prev_start, prev_end, col);
        self.want_col = Some(col);
        true
    }

    /// Move down one logical line; `false` when already on the last.
    pub fn down(&mut self) -> bool {
        if self.on_last_line() {
            return false;
        }
        let col = self.want_col.unwrap_or_else(|| self.column());
        let next_start = self.line_end(self.cursor) + 1;
        let next_end = self.line_end(next_start);
        self.cursor = self.byte_at_column(next_start, next_end, col);
        self.want_col = Some(col);
        true
    }

    /// Up on the first line: step back through submitted inputs.
    pub fn history_prev(&mut self) -> bool {
        if self.history.is_empty() {
            return false;
        }
        let idx = match self.browsing {
            None => {
                self.draft = self.text.clone();
                self.history.len() - 1
            }
            Some(0) => return true,
            Some(i) => i - 1,
        };
        self.browsing = Some(idx);
        let entry = self.history[idx].clone();
        self.set_text(&entry);
        true
    }

    /// Down on the last line: step forward, ending at the draft.
    pub fn history_next(&mut self) -> bool {
        let Some(i) = self.browsing else {
            return false;
        };
        if i + 1 < self.history.len() {
            self.browsing = Some(i + 1);
            let entry = self.history[i + 1].clone();
            self.set_text(&entry);
        } else {
            self.browsing = None;
            let draft = std::mem::take(&mut self.draft);
            self.set_text(&draft);
        }
        true
    }

    /// Hard-wrap to `width` columns; the cursor position is mapped along.
    pub fn visual(&self, width: usize) -> Visual {
        let width = width.max(1);
        let mut rows: Vec<String> = Vec::new();
        let (mut cursor_row, mut cursor_col) = (0, 0);
        let mut offset = 0;
        for line in self.text.split('\n') {
            let mut row = String::new();
            let mut row_width = 0;
            let mut placed_cursor_here = false;
            for (i, c) in line.char_indices() {
                let w = c.width().unwrap_or(0);
                if row_width + w > width && !row.is_empty() {
                    rows.push(std::mem::take(&mut row));
                    row_width = 0;
                }
                if offset + i == self.cursor {
                    cursor_row = rows.len();
                    cursor_col = row_width;
                    placed_cursor_here = true;
                }
                row.push(c);
                row_width += w;
            }
            if !placed_cursor_here && offset + line.len() == self.cursor {
                // Cursor after the last char of the line.
                if row_width >= width {
                    rows.push(std::mem::take(&mut row));
                    row_width = 0;
                }
                cursor_row = rows.len();
                cursor_col = row_width;
            }
            rows.push(row);
            offset += line.len() + 1;
        }
        Visual {
            rows,
            cursor_row,
            cursor_col,
        }
    }

    fn edited(&mut self) {
        self.want_col = None;
        // Editing a recalled entry turns it into a fresh draft.
        self.browsing = None;
    }

    fn prev_boundary(&self, at: usize) -> Option<usize> {
        self.text[..at].char_indices().next_back().map(|(i, _)| i)
    }

    fn next_boundary(&self, at: usize) -> Option<usize> {
        self.text[at..].chars().next().map(|c| at + c.len_utf8())
    }

    fn line_start(&self, at: usize) -> usize {
        self.text[..at].rfind('\n').map_or(0, |i| i + 1)
    }

    fn line_end(&self, at: usize) -> usize {
        self.text[at..]
            .find('\n')
            .map_or(self.text.len(), |i| at + i)
    }

    /// Char column of the cursor within its logical line.
    fn column(&self) -> usize {
        self.text[self.line_start(self.cursor)..self.cursor]
            .chars()
            .count()
    }

    fn byte_at_column(&self, start: usize, end: usize, col: usize) -> usize {
        self.text[start..end]
            .char_indices()
            .nth(col)
            .map_or(end, |(i, _)| start + i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(s: &str) -> Composer {
        let mut c = Composer::default();
        for ch in s.chars() {
            if ch == '\n' {
                c.newline();
            } else {
                c.insert_char(ch);
            }
        }
        c
    }

    #[test]
    fn inserts_deletes_and_moves_on_char_boundaries() {
        let mut c = typed("aéz");
        c.left();
        c.backspace();
        assert_eq!(c.text(), "az");
        c.insert_char('ß');
        assert_eq!(c.text(), "aßz");
        c.home();
        c.delete();
        assert_eq!(c.text(), "ßz");
        c.end();
        c.backspace();
        c.backspace();
        c.backspace();
        assert!(c.is_empty());
    }

    #[test]
    fn up_and_down_keep_the_column_across_short_lines() {
        let mut c = typed("abcdef\nxy\nlonger line");
        // Cursor is at the end of the last line (col 11).
        assert!(c.up());
        assert_eq!(c.column(), 2, "clamped to the short middle line");
        assert!(c.up());
        assert_eq!(c.column(), 6, "end of 'abcdef' (col 11 clamped to 6)");
        assert!(!c.up(), "already on the first line");
        assert!(c.down() && c.down());
        assert_eq!(c.column(), 11, "preferred column restored");
        assert!(!c.down());
    }

    #[test]
    fn first_and_last_line_detection_drives_history_navigation() {
        let mut c = typed("one\ntwo");
        assert!(!c.on_first_line() && c.on_last_line());
        c.up();
        assert!(c.on_first_line() && !c.on_last_line());
    }

    #[test]
    fn history_walks_back_and_forth_and_restores_the_draft() {
        let mut c = Composer::default();
        for s in ["first", "second", "second", "third"] {
            c.set_text(s);
            c.take();
        }
        c.insert_str("draft");

        assert!(c.history_prev());
        assert_eq!(c.text(), "third");
        assert!(c.history_prev());
        assert_eq!(c.text(), "second", "consecutive duplicates are stored once");
        assert!(c.history_prev());
        assert_eq!(c.text(), "first");
        assert!(c.history_prev(), "stays on the oldest entry");
        assert_eq!(c.text(), "first");

        assert!(c.history_next() && c.history_next());
        assert_eq!(c.text(), "third");
        assert!(c.history_next());
        assert_eq!(c.text(), "draft");
        assert!(!c.history_next(), "not browsing any more");
    }

    #[test]
    fn blank_submissions_are_not_remembered() {
        let mut c = Composer::default();
        c.set_text("   ");
        c.take();
        assert!(!c.history_prev());
    }

    #[test]
    fn word_motions_and_kills() {
        let mut c = typed("foo bar_baz  qux");
        c.word_left();
        assert_eq!(&c.text()[c.cursor..], "qux");
        c.word_left();
        assert_eq!(
            &c.text()[c.cursor..],
            "baz  qux",
            "underscore separates words"
        );
        c.word_right();
        assert_eq!(&c.text()[..c.cursor], "foo bar_baz");

        let mut c = typed("alpha beta");
        c.delete_word_back();
        assert_eq!(c.text(), "alpha ");
        c.kill_to_line_start();
        assert_eq!(c.text(), "");

        let mut c = typed("keep|drop");
        for _ in 0..4 {
            c.left();
        }
        c.kill_to_line_end();
        assert_eq!(c.text(), "keep|");
    }

    #[test]
    fn paste_normalizes_line_endings() {
        let mut c = Composer::default();
        c.insert_str("a\r\nb\rc");
        assert_eq!(c.text(), "a\nb\nc");
    }

    #[test]
    fn visual_wraps_by_display_width_and_tracks_the_cursor() {
        let c = typed("abcdefg");
        let v = c.visual(3);
        assert_eq!(v.rows, ["abc", "def", "g"]);
        assert_eq!((v.cursor_row, v.cursor_col), (2, 1));

        // Cursor right after a completely filled row starts a fresh row.
        let c = typed("abc");
        let v = c.visual(3);
        assert_eq!(v.rows, ["abc", ""]);
        assert_eq!((v.cursor_row, v.cursor_col), (1, 0));

        // Wide characters occupy two columns and never split.
        let c = typed("日本語");
        let v = c.visual(4);
        assert_eq!(v.rows, ["日本", "語"]);
        assert_eq!((v.cursor_row, v.cursor_col), (1, 2));

        // Explicit newlines, cursor mid-text.
        let mut c = typed("ab\ncd");
        c.left();
        c.left();
        let v = c.visual(10);
        assert_eq!(v.rows, ["ab", "cd"]);
        assert_eq!((v.cursor_row, v.cursor_col), (1, 0));
    }

    #[test]
    fn empty_buffer_has_one_empty_row() {
        let v = Composer::default().visual(10);
        assert_eq!(v.rows, [""]);
        assert_eq!((v.cursor_row, v.cursor_col), (0, 0));
    }
}
