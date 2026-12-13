//! Inline output: a small "live area" at the bottom of the normal terminal
//! screen that is redrawn in place, while finished lines are written above it
//! and become ordinary terminal scrollback.
//!
//! Only relative cursor movement is used (no alternate screen, no absolute
//! positions, no cursor-position queries), so it works in any pty, and the
//! terminal keeps owning scrolling, selection and history.

use std::io::{self, Write};

use ratatui::buffer::Buffer;
use ratatui::layout::Position;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Line;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

const BEGIN_SYNC: &str = "\x1b[?2026h";
const END_SYNC: &str = "\x1b[?2026l";
const HIDE_CURSOR: &str = "\x1b[?25l";
const SHOW_CURSOR: &str = "\x1b[?25h";
const RESET: &str = "\x1b[0m";
const ROW_END: &str = "\x1b[0m\r\n";

pub struct InlineRenderer<W: Write> {
    out: W,
    /// One frame's bytes; reused so a frame is a single write.
    buf: String,
    width: u16,
    /// Rows the live area occupied after the last frame.
    live_rows: u16,
    /// Row (inside the live area) where the cursor was left.
    cursor_row: u16,
    /// Display width of each live row of the last frame.
    row_widths: Vec<u16>,
}

impl<W: Write> InlineRenderer<W> {
    pub fn new(out: W, width: u16) -> Self {
        Self {
            out,
            buf: String::new(),
            width: width.max(1),
            live_rows: 0,
            cursor_row: 0,
            row_widths: Vec::new(),
        }
    }

    /// Append the sequence that erases the previous live area and leaves the
    /// cursor at its first row, column 0.
    fn erase(&mut self) {
        self.buf.push('\r');
        if self.live_rows > 0 {
            if self.cursor_row > 0 {
                push_csi(&mut self.buf, self.cursor_row, 'A');
            }
            self.buf.push_str("\x1b[J");
        }
        self.live_rows = 0;
        self.cursor_row = 0;
        self.row_widths.clear();
    }

    fn flush_buf(&mut self) -> io::Result<()> {
        self.out.write_all(self.buf.as_bytes())?;
        self.out.flush()
    }

    /// Replace the live area with `live` after writing `scrollback` above it,
    /// in one write. `cursor` is a cell of `live` (the cursor stays hidden
    /// when it is `None`).
    pub fn present(
        &mut self,
        scrollback: &[Line<'static>],
        live: &Buffer,
        cursor: Option<Position>,
    ) -> io::Result<()> {
        self.buf.clear();
        self.buf.push_str(BEGIN_SYNC);
        self.buf.push_str(HIDE_CURSOR);
        self.erase();

        let width = live.area.width;
        self.width = width.max(1);
        for line in scrollback {
            line_to_ansi(line, width as usize, &mut self.buf);
            self.buf.push_str(ROW_END);
        }

        let rows = live.area.height;
        for y in 0..rows {
            let w = buffer_row_to_ansi(live, y, &mut self.buf);
            self.row_widths.push(w);
            self.buf
                .push_str(if y + 1 < rows { ROW_END } else { RESET });
        }
        self.live_rows = rows;
        match cursor {
            Some(pos) if rows > 0 => {
                let y = pos.y.min(rows - 1);
                let up = rows - 1 - y;
                if up > 0 {
                    push_csi(&mut self.buf, up, 'A');
                }
                push_csi(&mut self.buf, pos.x.min(width.saturating_sub(1)) + 1, 'G');
                self.cursor_row = y;
                self.buf.push_str(SHOW_CURSOR);
            }
            _ => self.cursor_row = rows.saturating_sub(1),
        }
        self.buf.push_str(END_SYNC);
        self.flush_buf()
    }

    /// The terminal changed width. Terminals re-wrap long lines, so rows wider
    /// than the new width now take several screen rows; account for them so
    /// the next erase goes up far enough.
    pub fn resize(&mut self, new_width: u16) {
        let nw = new_width.max(1) as usize;
        self.width = new_width.max(1);
        if self.row_widths.is_empty() {
            return;
        }
        let pieces = |w: u16| (w as usize).div_ceil(nw).max(1);
        let upto = (self.cursor_row as usize).min(self.row_widths.len() - 1);
        let cursor: usize = self.row_widths[..=upto].iter().map(|&w| pieces(w)).sum();
        let mut widths = Vec::with_capacity(self.row_widths.len());
        for &w in &self.row_widths {
            let p = pieces(w);
            for i in 0..p {
                widths.push(if i + 1 < p {
                    nw as u16
                } else {
                    (w as usize - i * nw) as u16
                });
            }
        }
        self.cursor_row = (cursor - 1).min(u16::MAX as usize) as u16;
        self.live_rows = widths.len().min(u16::MAX as usize) as u16;
        self.row_widths = widths;
    }

    /// Wipe the visible screen (scrollback is kept) and forget the live area.
    pub fn clear_screen(&mut self) -> io::Result<()> {
        self.buf.clear();
        self.erase();
        self.buf.push_str("\x1b[2J\x1b[H");
        self.flush_buf()
    }

    /// Remove the live area and leave the cursor, visible, at its first row
    /// so whatever is printed next continues right after the transcript.
    pub fn finish(&mut self) -> io::Result<()> {
        self.buf.clear();
        self.erase();
        self.buf.push_str(SHOW_CURSOR);
        self.flush_buf()
    }
}

fn push_csi(out: &mut String, n: u16, final_byte: char) {
    use std::fmt::Write as _;
    let _ = write!(out, "\x1b[{n}{final_byte}");
}

// ---- ANSI conversion -----------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
struct Sgr {
    fg: Color,
    bg: Color,
    mods: Modifier,
}

impl Sgr {
    const DEFAULT: Self = Self {
        fg: Color::Reset,
        bg: Color::Reset,
        mods: Modifier::empty(),
    };

    fn of(style: Style) -> Self {
        Self {
            fg: style.fg.unwrap_or(Color::Reset),
            bg: style.bg.unwrap_or(Color::Reset),
            mods: style.add_modifier - style.sub_modifier,
        }
    }
}

fn color_params(out: &mut String, color: Color, base: u8) {
    use std::fmt::Write as _;
    // `base` is 30 for foreground, 40 for background.
    let named = |n: u8| (base + n) as u16;
    let bright = |n: u8| (base + 60 + n) as u16;
    let code = match color {
        Color::Reset => return,
        Color::Black => named(0),
        Color::Red => named(1),
        Color::Green => named(2),
        Color::Yellow => named(3),
        Color::Blue => named(4),
        Color::Magenta => named(5),
        Color::Cyan => named(6),
        Color::Gray => named(7),
        Color::DarkGray => bright(0),
        Color::LightRed => bright(1),
        Color::LightGreen => bright(2),
        Color::LightYellow => bright(3),
        Color::LightBlue => bright(4),
        Color::LightMagenta => bright(5),
        Color::LightCyan => bright(6),
        Color::White => bright(7),
        Color::Indexed(n) => {
            let _ = write!(out, ";{};5;{n}", base + 8);
            return;
        }
        Color::Rgb(r, g, b) => {
            let _ = write!(out, ";{};2;{r};{g};{b}", base + 8);
            return;
        }
    };
    let _ = write!(out, ";{code}");
}

/// Switch from `prev` to `next`: a reset plus whatever `next` needs.
fn transition(out: &mut String, prev: &mut Sgr, next: Sgr) {
    if *prev == next {
        return;
    }
    out.push_str(RESET);
    if next != Sgr::DEFAULT {
        out.push_str("\x1b[0");
        color_params(out, next.fg, 30);
        color_params(out, next.bg, 40);
        for (flag, code) in [
            (Modifier::BOLD, 1),
            (Modifier::DIM, 2),
            (Modifier::ITALIC, 3),
            (Modifier::UNDERLINED, 4),
            (Modifier::REVERSED, 7),
            (Modifier::HIDDEN, 8),
            (Modifier::CROSSED_OUT, 9),
        ] {
            if next.mods.contains(flag) {
                out.push_str(&format!(";{code}"));
            }
        }
        out.push('m');
    }
    *prev = next;
}

/// Row writer: tracks the style and where the last visible cell ended, so
/// trailing blanks can be dropped.
struct Row<'a> {
    out: &'a mut String,
    start: usize,
    style: Sgr,
    /// `out` length and cell count after the last visible cell.
    keep_len: usize,
    keep_cells: usize,
    cells: usize,
}

impl<'a> Row<'a> {
    fn new(out: &'a mut String) -> Self {
        let start = out.len();
        Self {
            out,
            start,
            style: Sgr::DEFAULT,
            keep_len: start,
            keep_cells: 0,
            cells: 0,
        }
    }

    fn push(&mut self, symbol: &str, width: usize, style: Sgr) {
        transition(self.out, &mut self.style, style);
        self.out.push_str(symbol);
        self.cells += width;
        if !(symbol == " " && style == Sgr::DEFAULT) {
            self.keep_len = self.out.len();
            self.keep_cells = self.cells;
        }
    }

    /// Drop the trailing blanks; returns the visible width.
    fn finish(self) -> u16 {
        self.out.truncate(self.keep_len.max(self.start));
        self.keep_cells as u16
    }
}

/// Append `line` as ANSI text, at most `width` columns wide, without a
/// trailing blank run. Control characters are dropped so output text can
/// never inject terminal commands. Returns the width written.
pub fn line_to_ansi(line: &Line<'_>, width: usize, out: &mut String) -> u16 {
    let mut row = Row::new(out);
    let mut buf = [0u8; 4];
    'spans: for span in &line.spans {
        let sgr = Sgr::of(line.style.patch(span.style));
        for c in span.content.chars() {
            let c = if c == '\t' { ' ' } else { c };
            if c.is_control() {
                continue;
            }
            let w = c.width().unwrap_or(0);
            if row.cells + w > width {
                break 'spans;
            }
            row.push(c.encode_utf8(&mut buf), w, sgr);
        }
    }
    row.finish()
}

/// Append row `y` of `buf` as ANSI text (see [`line_to_ansi`]). Returns the
/// width written.
pub fn buffer_row_to_ansi(buf: &Buffer, y: u16, out: &mut String) -> u16 {
    let mut row = Row::new(out);
    let width = buf.area.width as usize;
    let mut x = 0usize;
    while x < width {
        let cell = &buf[(buf.area.x + x as u16, buf.area.y + y)];
        let symbol = cell.symbol();
        let w = symbol.width();
        let sgr = Sgr {
            fg: cell.fg,
            bg: cell.bg,
            mods: cell.modifier,
        };
        let (symbol, w) = if symbol.is_empty() {
            (" ", 1)
        } else {
            (symbol, w.max(1))
        };
        if x + w > width {
            break;
        }
        row.push(symbol, w, sgr);
        x += w;
    }
    row.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::layout::Rect;
    use ratatui::text::Span;

    fn ansi(line: &Line<'_>, width: usize) -> String {
        let mut s = String::new();
        line_to_ansi(line, width, &mut s);
        s
    }

    fn buffer(w: u16, rows: &[&str]) -> Buffer {
        let mut b = Buffer::empty(Rect::new(0, 0, w, rows.len() as u16));
        for (y, r) in rows.iter().enumerate() {
            b.set_string(0, y as u16, r, Style::default());
        }
        b
    }

    fn lines(texts: &[&str]) -> Vec<Line<'static>> {
        texts.iter().map(|t| Line::from(t.to_string())).collect()
    }

    // ---- ANSI conversion ---------------------------------------------------

    #[test]
    fn style_changes_reset_and_emit_only_what_is_needed() {
        let red_bold = Style::new().fg(Color::Red).add_modifier(Modifier::BOLD);
        let line = Line::from(vec![
            Span::styled("a", red_bold),
            Span::styled("b", red_bold),
            Span::raw("c"),
            Span::styled(
                "d",
                Style::new().bg(Color::Rgb(1, 2, 3)).fg(Color::Indexed(9)),
            ),
            Span::styled("e", Style::new().fg(Color::LightBlue).bg(Color::DarkGray)),
            Span::styled(
                "f",
                Style::new().add_modifier(
                    Modifier::DIM
                        | Modifier::ITALIC
                        | Modifier::UNDERLINED
                        | Modifier::REVERSED
                        | Modifier::HIDDEN
                        | Modifier::CROSSED_OUT,
                ),
            ),
        ]);
        assert_eq!(
            ansi(&line, 80),
            "\x1b[0m\x1b[0;31;1mab\x1b[0mc\
             \x1b[0m\x1b[0;38;5;9;48;2;1;2;3md\
             \x1b[0m\x1b[0;94;100me\
             \x1b[0m\x1b[0;2;3;4;7;8;9mf"
        );
    }

    #[test]
    fn named_colors_use_the_sixteen_color_codes() {
        let fg = |c| {
            let l = Line::from(Span::styled("x", Style::new().fg(c)));
            ansi(&l, 5)
        };
        assert_eq!(fg(Color::Black), "\x1b[0m\x1b[0;30mx");
        assert_eq!(fg(Color::Gray), "\x1b[0m\x1b[0;37mx");
        assert_eq!(fg(Color::White), "\x1b[0m\x1b[0;97mx");
        let bg = Line::from(Span::styled("x", Style::new().bg(Color::Green)));
        assert_eq!(ansi(&bg, 5), "\x1b[0m\x1b[0;42mx");
    }

    #[test]
    fn trailing_default_blanks_are_trimmed_but_styled_ones_stay() {
        assert_eq!(ansi(&Line::from("ab   "), 80), "ab");
        assert_eq!(ansi(&Line::from("   "), 80), "");
        let bar = Style::new().bg(Color::Red);
        let line = Line::from(vec![
            Span::raw("ab"),
            Span::styled("  ", bar),
            Span::raw("  "),
        ]);
        assert_eq!(ansi(&line, 80), "ab\x1b[0m\x1b[0;41m  ");
        assert_eq!(ansi(&Line::from("a b"), 80), "a b", "inner blanks stay");
    }

    #[test]
    fn rows_never_exceed_the_width_and_never_split_a_wide_char() {
        assert_eq!(ansi(&Line::from("abcdefgh"), 5), "abcde");
        assert_eq!(ansi(&Line::from("ab日本"), 3), "ab");
        assert_eq!(ansi(&Line::from("ab日本"), 4), "ab日");
        let mut s = String::new();
        assert_eq!(line_to_ansi(&Line::from("日本x"), 80, &mut s), 5);
    }

    #[test]
    fn control_characters_cannot_reach_the_terminal() {
        assert_eq!(ansi(&Line::from("a\x1b[2Jb\tc\r"), 80), "a[2Jb c");
    }

    #[test]
    fn buffer_rows_skip_cells_covered_by_wide_characters() {
        let b = buffer(8, &["日本ab", "x"]);
        let mut s = String::new();
        assert_eq!(buffer_row_to_ansi(&b, 0, &mut s), 6);
        assert_eq!(s, "日本ab");
        let mut s = String::new();
        assert_eq!(buffer_row_to_ansi(&b, 1, &mut s), 1);
        assert_eq!(s, "x");
    }

    #[test]
    fn buffer_rows_keep_styled_padding_up_to_the_width() {
        let mut b = Buffer::empty(Rect::new(0, 0, 6, 1));
        b.set_style(Rect::new(0, 0, 6, 1), Style::new().bg(Color::Indexed(236)));
        b.set_string(0, 0, "hi", Style::new().bg(Color::Indexed(236)));
        let mut s = String::new();
        assert_eq!(buffer_row_to_ansi(&b, 0, &mut s), 6);
        assert_eq!(s, "\x1b[0m\x1b[0;48;5;236mhi    ");
    }

    // ---- renderer bytes -----------------------------------------------------

    fn renderer(width: u16) -> InlineRenderer<Vec<u8>> {
        InlineRenderer::new(Vec::new(), width)
    }

    fn take(r: &mut InlineRenderer<Vec<u8>>) -> String {
        String::from_utf8(std::mem::take(&mut r.out)).unwrap()
    }

    #[test]
    fn a_frame_is_one_synchronized_write_that_erases_the_previous_live_area() {
        let mut r = renderer(10);
        let b = buffer(10, &["one", "two", "three"]);
        r.present(&lines(&["done"]), &b, Some(Position::new(2, 1)))
            .unwrap();
        assert_eq!(
            take(&mut r),
            "\x1b[?2026h\x1b[?25l\rdone\x1b[0m\r\n\
             one\x1b[0m\r\ntwo\x1b[0m\r\nthree\x1b[0m\
             \x1b[1A\x1b[3G\x1b[?25h\x1b[?2026l"
        );
        r.present(&[], &b, None).unwrap();
        let second = take(&mut r);
        assert!(
            second.starts_with("\x1b[?2026h\x1b[?25l\r\x1b[1A\x1b[J"),
            "{second:?}"
        );
        assert!(
            second.ends_with("three\x1b[0m\x1b[?2026l"),
            "cursor stays hidden"
        );
        assert_eq!(r.cursor_row, 2);
    }

    #[test]
    fn narrowing_accounts_for_rows_the_terminal_re_wrapped() {
        let mut r = renderer(40);
        let b = buffer(40, &["short", &"x".repeat(40), "tail"]);
        r.present(&[], &b, Some(Position::new(0, 2))).unwrap();
        take(&mut r);
        assert_eq!(r.cursor_row, 2);
        r.resize(20);
        assert_eq!(r.cursor_row, 3, "the 40-wide row now takes two rows");
        r.resize(10);
        assert_eq!(r.cursor_row, 5, "...and four rows at width 10");
        r.present(&[], &b, None).unwrap();
        assert!(take(&mut r).contains("\x1b[?25l\r\x1b[5A\x1b[J"));
    }

    #[test]
    fn resizing_before_the_first_frame_is_harmless() {
        let mut r = renderer(40);
        r.resize(20);
        r.present(&[], &buffer(20, &["a"]), None).unwrap();
        assert!(take(&mut r).contains("\x1b[?25l\ra"));
    }

    // ---- against a terminal emulator ----------------------------------------

    struct Screen {
        r: InlineRenderer<Vec<u8>>,
        term: vt100::Parser,
    }

    fn nonzero(n: u16) -> std::num::NonZeroU16 {
        std::num::NonZeroU16::new(n).unwrap_or(std::num::NonZeroU16::MIN)
    }

    impl Screen {
        fn new(rows: u16, cols: u16) -> Self {
            Self {
                r: renderer(cols),
                term: vt100::Parser::new(nonzero(rows), nonzero(cols), 100),
            }
        }

        fn sync(&mut self) {
            let bytes = std::mem::take(&mut self.r.out);
            self.term.process(&bytes);
        }

        fn present(&mut self, scrollback: &[&str], live: &Buffer, cursor: Option<(u16, u16)>) {
            self.r
                .present(
                    &lines(scrollback),
                    live,
                    cursor.map(|(x, y)| Position::new(x, y)),
                )
                .unwrap();
            self.sync();
        }

        fn rows(&self) -> Vec<String> {
            self.term
                .screen()
                .contents()
                .lines()
                .map(str::to_string)
                .collect()
        }

        fn cursor(&self) -> (u16, u16) {
            self.term.screen().cursor_position()
        }
    }

    #[test]
    fn first_frame_starts_at_the_current_cursor_row() {
        let mut t = Screen::new(10, 20);
        t.term.process(b"$ prompt\r\n");
        t.present(&[], &buffer(20, &["alpha", "beta"]), None);
        assert_eq!(t.rows(), ["$ prompt", "alpha", "beta"]);
    }

    #[test]
    fn redraws_replace_the_live_area_taller_or_shorter_without_leftovers() {
        let mut t = Screen::new(12, 20);
        t.present(&[], &buffer(20, &["a1", "a2"]), None);
        t.present(&[], &buffer(20, &["b1", "b2", "b3", "b4"]), None);
        assert_eq!(t.rows(), ["b1", "b2", "b3", "b4"]);
        t.present(&[], &buffer(20, &["c1", "c2"]), None);
        assert_eq!(t.rows(), ["c1", "c2"]);
        t.present(&[], &buffer(20, &["d1"]), None);
        assert_eq!(t.rows(), ["d1"]);
    }

    #[test]
    fn scrollback_lines_land_above_the_live_area_exactly_once() {
        let mut t = Screen::new(20, 20);
        t.present(&["first"], &buffer(20, &["live 1", "live 2"]), None);
        t.present(&[], &buffer(20, &["live 1", "live 2"]), None);
        t.present(&["second", "third"], &buffer(20, &["live 3"]), None);
        t.present(&[], &buffer(20, &["live 4", "live 5"]), None);
        assert_eq!(t.rows(), ["first", "second", "third", "live 4", "live 5"]);
    }

    #[test]
    fn the_cursor_is_parked_in_the_composer_and_hidden_when_there_is_none() {
        let mut t = Screen::new(12, 20);
        t.term.process(b"$\r\n");
        let live = buffer(20, &["transcript tail", "╭──╮", "│ab│", "╰──╯", "status"]);
        t.present(&[], &live, Some((3, 2)));
        assert_eq!(t.cursor(), (3, 3));
        assert!(!t.term.screen().hide_cursor());
        t.present(&["done"], &live, Some((3, 2)));
        assert_eq!(t.cursor(), (4, 3));
        t.present(&[], &live, None);
        assert!(t.term.screen().hide_cursor());
        assert_eq!(t.rows().len(), 7);
    }

    #[test]
    fn finish_leaves_the_cursor_right_below_the_transcript() {
        let mut t = Screen::new(12, 20);
        t.term.process(b"$ mot\r\n");
        t.present(
            &["line a", "line b"],
            &buffer(20, &["composer", "status"]),
            Some((2, 0)),
        );
        t.r.finish().unwrap();
        t.sync();
        assert_eq!(t.rows(), ["$ mot", "line a", "line b"]);
        assert_eq!(t.cursor(), (3, 0));
        assert!(!t.term.screen().hide_cursor());
        t.term.process(b"Resume this session\r\n");
        assert_eq!(t.rows().last().unwrap(), "Resume this session");
    }

    #[test]
    fn clear_screen_wipes_the_screen_but_not_the_history() {
        let mut t = Screen::new(4, 20);
        let scroll: Vec<String> = (0..8).map(|i| format!("old {i}")).collect();
        let refs: Vec<&str> = scroll.iter().map(String::as_str).collect();
        t.present(&refs, &buffer(20, &["composer", "status"]), None);
        t.r.clear_screen().unwrap();
        t.sync();
        assert!(t.rows().is_empty());
        assert_eq!(t.cursor(), (0, 0));
        t.term.screen_mut().set_scrollback(usize::MAX);
        assert!(t.term.screen().contents().contains("old"), "history kept");
        t.term.screen_mut().set_scrollback(0);
        t.present(&["after"], &buffer(20, &["composer", "status"]), None);
        assert_eq!(t.rows(), ["after", "composer", "status"]);
    }

    #[test]
    fn a_live_area_as_tall_as_the_screen_redraws_cleanly() {
        let mut t = Screen::new(5, 20);
        let full = buffer(20, &["r1", "r2", "r3", "r4", "r5"]);
        t.present(&[], &full, Some((1, 4)));
        t.present(&[], &full, Some((1, 4)));
        assert_eq!(t.rows(), ["r1", "r2", "r3", "r4", "r5"]);
        t.present(&["pushed"], &full, Some((1, 4)));
        assert_eq!(t.rows(), ["r1", "r2", "r3", "r4", "r5"]);
        t.term.screen_mut().set_scrollback(1);
        assert_eq!(t.term.screen().contents().lines().next(), Some("pushed"));
    }

    #[test]
    fn full_width_rows_do_not_leave_a_phantom_line() {
        let mut t = Screen::new(10, 10);
        let b = buffer(10, &["0123456789", "abcdefghij"]);
        t.present(&["0123456789"], &b, Some((9, 1)));
        t.present(&[], &b, Some((9, 1)));
        assert_eq!(t.rows(), ["0123456789", "0123456789", "abcdefghij"]);
    }
}
