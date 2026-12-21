//! Lightweight Markdown -> styled, pre-wrapped terminal lines.
//!
//! Deliberately small: headings, paragraphs, bullet/numbered lists, quotes,
//! GFM tables (box-drawn, aligned, wrapped to fit),
//! rules, fenced code blocks (with a language label; `diff` blocks colored,
//! other known languages syntax-highlighted via `crate::highlight`),
//! and inline `code`, **bold**, *italic*, [links](url). It is re-run over the
//! whole message while streaming, so it must tolerate unfinished constructs:
//! an unclosed fence stays a code block and unmatched markers stay literal.

use crate::highlight::Highlighter;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

pub const CODE_FG: Color = Color::Yellow;
const BOLD_FG: Color = Color::LightGreen;
const DIM: Color = Color::DarkGray;

pub fn dim() -> Style {
    Style::new().fg(DIM)
}

/// Render `text` into lines no wider than `width` columns.
pub fn render(text: &str, width: usize) -> Vec<Line<'static>> {
    render_held(text, width).0
}

/// [`render`], plus the index of the first line of a table that is still open
/// at the end of `text`, if any.
///
/// Lines of an open table are not final: a later row can widen a column and
/// change the layout of every row above it. The transcript must not hand them
/// to the terminal's scrollback (where they can no longer be redrawn) until the
/// table is closed, so it needs to know where that table starts.
pub fn render_held(text: &str, width: usize) -> (Vec<Line<'static>>, Option<usize>) {
    let width = width.max(1);
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut open_table: Option<usize> = None;
    let mut fence: Option<Fence> = None;

    let src: Vec<&str> = text
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();
    let mut idx = 0;
    while idx < src.len() {
        let raw = src[idx];
        idx += 1;
        let trimmed = raw.trim_start();

        if let Some(f) = &mut fence {
            if trimmed.starts_with("```") {
                out.push(Line::from(Span::styled("  └─", dim())));
                fence = None;
            } else {
                out.extend(code_line(raw, width, f));
            }
            continue;
        }
        if let Some(info) = trimmed.strip_prefix("```") {
            let lang = info.trim().to_string();
            let label = if lang.is_empty() {
                "code".to_string()
            } else {
                lang.clone()
            };
            out.push(Line::from(vec![
                Span::styled("  ┌─ ", dim()),
                Span::styled(label, dim().add_modifier(Modifier::BOLD)),
            ]));
            let diff = matches!(lang.as_str(), "diff" | "patch");
            fence = Some(Fence {
                diff,
                hl: if diff { None } else { Highlighter::new(&lang) },
            });
            continue;
        }

        // GFM table: a header row, a delimiter row with the same cell count,
        // then body rows until the first line that is not a row. While the
        // message streams, an incomplete table just renders what has arrived.
        if trimmed.contains('|') {
            let header = split_row(raw);
            if let Some(aligns) = src.get(idx).and_then(|d| delimiter_row(d, header.len())) {
                idx += 1;
                let mut rows = Vec::new();
                while let Some(line) = src.get(idx).filter(|l| is_table_row(l)) {
                    rows.push(split_row(line));
                    idx += 1;
                }
                // A table that runs to the end of the text may still gain rows
                // (or be a half-streamed line away from gaining one), so it is
                // not final: its column widths can still change.
                if idx >= src.len() || (idx + 1 == src.len() && src[idx].is_empty()) {
                    open_table = Some(out.len());
                }
                out.extend(render_table(&header, &aligns, &rows, width));
                continue;
            }
        }

        out.extend(block_line(raw, trimmed, width));
    }
    (out, open_table)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Align {
    Left,
    Center,
    Right,
}

/// Cells of a table row: optional outer pipes, `\|` is a literal pipe.
fn split_row(line: &str) -> Vec<String> {
    let t = line.trim();
    let t = t.strip_prefix('|').unwrap_or(t);
    let t = match t.strip_suffix('|') {
        Some(rest) if !rest.ends_with('\\') => rest,
        _ => t,
    };
    let mut cells = Vec::new();
    let mut cur = String::new();
    let mut chars = t.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&'|') => {
                cur.push('|');
                chars.next();
            }
            '|' => cells.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    cells.push(cur);
    cells.into_iter().map(|c| c.trim().to_string()).collect()
}

/// Column alignments if `line` is a table delimiter row (`|:--|--:|`) with
/// exactly `cols` cells.
fn delimiter_row(line: &str, cols: usize) -> Option<Vec<Align>> {
    if !line.contains('|') || !line.contains('-') {
        return None;
    }
    let cells = split_row(line);
    if cells.len() != cols {
        return None;
    }
    cells
        .iter()
        .map(|c| {
            let core = c.trim_matches(':');
            if core.is_empty() || !core.chars().all(|ch| ch == '-') {
                return None;
            }
            Some(match (c.starts_with(':'), c.ends_with(':')) {
                (true, true) => Align::Center,
                (false, true) => Align::Right,
                _ => Align::Left,
            })
        })
        .collect()
}

/// A body row of a table that is still open: non-blank, has a pipe, and is not
/// the start of a code fence.
fn is_table_row(line: &str) -> bool {
    let t = line.trim();
    !t.is_empty() && t.contains('|') && !t.starts_with("```")
}

/// Draw a table with box borders, aligned columns and wrapped cells. Columns
/// are as wide as their content; when that does not fit, the widest columns
/// shrink first and their cells wrap.
fn render_table(
    header: &[String],
    aligns: &[Align],
    rows: &[Vec<String>],
    width: usize,
) -> Vec<Line<'static>> {
    let n = header.len();
    let span_w = |s: &[Span<'static>]| s.iter().map(|x| x.content.width()).sum::<usize>();

    let head_style = Style::new().add_modifier(Modifier::BOLD);
    let mut grid: Vec<Vec<Vec<Span<'static>>>> =
        vec![header.iter().map(|c| inline(c, head_style)).collect()];
    for r in rows {
        grid.push(
            (0..n)
                .map(|i| inline(r.get(i).map_or("", String::as_str), Style::default()))
                .collect(),
        );
    }

    // Every column needs at least one cell column, plus "│ " / " │" framing.
    let overhead = 3 * n + 1;
    if width < overhead + n {
        // Too narrow for a grid: degrade to one line of text per row.
        let mut out = Vec::new();
        for row in &grid {
            let mut spans: Vec<Span<'static>> = Vec::new();
            for (i, cell) in row.iter().enumerate() {
                if i > 0 {
                    spans.push(Span::styled(" │ ", dim()));
                }
                spans.extend(cell.iter().cloned());
            }
            out.extend(wrap(spans, width, &[], &[]));
        }
        return out;
    }

    let mut widths: Vec<usize> = (0..n)
        .map(|c| {
            grid.iter()
                .map(|row| span_w(&row[c]))
                .max()
                .unwrap_or(0)
                .max(1)
        })
        .collect();
    let avail = width - overhead;
    while widths.iter().sum::<usize>() > avail {
        let Some((i, _)) = widths.iter().enumerate().max_by_key(|(_, w)| **w) else {
            break;
        };
        widths[i] -= 1;
    }

    let border = |l: &str, m: &str, r: &str| -> Line<'static> {
        let mut s = String::from(l);
        for (i, w) in widths.iter().enumerate() {
            if i > 0 {
                s.push_str(m);
            }
            s.push_str(&"─".repeat(w + 2));
        }
        s.push_str(r);
        Line::from(Span::styled(s, dim()))
    };

    let mut out = vec![border("┌", "┬", "┐")];
    for (ri, row) in grid.iter().enumerate() {
        let cells: Vec<Vec<Line<'static>>> = row
            .iter()
            .zip(&widths)
            .map(|(spans, &w)| wrap(spans.clone(), w, &[], &[]))
            .collect();
        let height = cells.iter().map(Vec::len).max().unwrap_or(1);
        for k in 0..height {
            let mut spans = vec![Span::styled("│", dim())];
            for (c, lines) in cells.iter().enumerate() {
                let content = lines.get(k).map(|l| l.spans.clone()).unwrap_or_default();
                let pad = widths[c].saturating_sub(span_w(&content));
                let (left, right) = match aligns.get(c).copied().unwrap_or(Align::Left) {
                    Align::Left => (0, pad),
                    Align::Right => (pad, 0),
                    Align::Center => (pad / 2, pad - pad / 2),
                };
                spans.push(Span::raw(" ".repeat(1 + left)));
                spans.extend(content);
                spans.push(Span::raw(" ".repeat(right + 1)));
                spans.push(Span::styled("│", dim()));
            }
            out.push(Line::from(spans));
        }
        if ri == 0 {
            out.push(border("├", "┼", "┤"));
        }
    }
    out.push(border("└", "┴", "┘"));
    out
}

struct Fence {
    diff: bool,
    /// Present for labeled blocks whose language has a grammar.
    hl: Option<Highlighter>,
}

fn code_line(raw: &str, width: usize, fence: &mut Fence) -> Vec<Line<'static>> {
    let gutter = Span::styled("  │ ", dim());
    let avail = width.saturating_sub(4).max(1);
    let with_gutter = |spans: Vec<Span<'static>>| {
        let mut all = vec![gutter.clone()];
        all.extend(spans);
        Line::from(all)
    };

    if !fence.diff
        && let Some(segs) = fence.hl.as_mut().and_then(|h| h.line(raw))
    {
        return wrap_segments(&segs, avail)
            .into_iter()
            .map(with_gutter)
            .collect();
    }

    // Diffs, unlabeled/unknown languages, and lines the highlighter skipped.
    let style = if fence.diff {
        diff_style(raw)
    } else {
        Style::new().fg(CODE_FG)
    };
    hard_wrap(raw, avail)
        .into_iter()
        .map(|piece| with_gutter(vec![Span::styled(piece, style)]))
        .collect()
}

/// Like [`hard_wrap`], but over styled segments: cut into rows of at most
/// `width` display columns, keeping each character's style. Always returns at
/// least one (possibly empty) row.
fn wrap_segments(segs: &[(Style, String)], width: usize) -> Vec<Vec<Span<'static>>> {
    let width = width.max(1);
    let mut rows: Vec<Vec<Span<'static>>> = vec![Vec::new()];
    let mut w = 0;
    let mut chars_in_row = 0;
    for (style, text) in segs {
        let mut buf = String::new();
        for c in text.chars() {
            let cw = c.width().unwrap_or(0);
            if w + cw > width && chars_in_row > 0 {
                if !buf.is_empty() {
                    rows.last_mut()
                        .unwrap()
                        .push(Span::styled(std::mem::take(&mut buf), *style));
                }
                rows.push(Vec::new());
                w = 0;
                chars_in_row = 0;
            }
            buf.push(c);
            w += cw;
            chars_in_row += 1;
        }
        if !buf.is_empty() {
            rows.last_mut().unwrap().push(Span::styled(buf, *style));
        }
    }
    rows
}

/// Style for one line of a unified diff.
pub fn diff_style(line: &str) -> Style {
    if line.starts_with("+++") || line.starts_with("---") {
        Style::new().add_modifier(Modifier::BOLD)
    } else if line.starts_with("@@") {
        Style::new().fg(Color::Cyan)
    } else if line.starts_with('+') {
        Style::new().fg(Color::Green)
    } else if line.starts_with('-') {
        Style::new().fg(Color::Red)
    } else {
        Style::default()
    }
}

fn block_line(raw: &str, trimmed: &str, width: usize) -> Vec<Line<'static>> {
    if raw.trim().is_empty() {
        return vec![Line::default()];
    }
    // Headings.
    let hashes = trimmed.chars().take_while(|&c| c == '#').count();
    if (1..=6).contains(&hashes) && trimmed[hashes..].starts_with(' ') {
        let color = match hashes {
            1 => Color::Magenta,
            2 => Color::Cyan,
            _ => Color::Blue,
        };
        let mut style = Style::new().fg(color).add_modifier(Modifier::BOLD);
        if hashes == 1 {
            style = style.add_modifier(Modifier::UNDERLINED);
        }
        let spans = inline(trimmed[hashes + 1..].trim(), style);
        return wrap(spans, width, &[], &[]);
    }
    // Horizontal rule.
    if trimmed.len() >= 3 && trimmed.chars().all(|c| matches!(c, '-' | '*' | '_')) {
        return vec![Line::from(Span::styled("─".repeat(width.min(60)), dim()))];
    }
    // Block quote.
    if let Some(rest) = trimmed.strip_prefix('>') {
        let bar = Span::styled("▎ ", Style::new().fg(Color::Blue));
        let spans = inline(
            rest.trim_start(),
            Style::new().add_modifier(Modifier::ITALIC),
        );
        return wrap(
            spans,
            width,
            std::slice::from_ref(&bar),
            std::slice::from_ref(&bar),
        );
    }
    // Lists.
    let indent = raw.len() - trimmed.len();
    if let Some((marker, rest)) = list_marker(trimmed) {
        let pad = " ".repeat(indent);
        let first = [
            Span::raw(pad.clone()),
            Span::styled(format!("{marker} "), Style::new().fg(Color::Cyan)),
        ];
        let hang = Span::raw(" ".repeat(indent + marker.width() + 1));
        let spans = inline(rest, Style::default());
        return wrap(spans, width, &first, std::slice::from_ref(&hang));
    }
    // Paragraph line (leading indentation kept).
    wrap(inline(raw, Style::default()), width, &[], &[])
}

/// `("•", rest)` for `- x`, `("12.", rest)` for `12. x`.
fn list_marker(s: &str) -> Option<(String, &str)> {
    for bullet in ["- ", "* ", "+ "] {
        if let Some(rest) = s.strip_prefix(bullet) {
            return Some(("•".to_string(), rest));
        }
    }
    let digits = s.chars().take_while(char::is_ascii_digit).count();
    if (1..=9).contains(&digits) {
        let after = &s[digits..];
        for sep in [". ", ") "] {
            if let Some(rest) = after.strip_prefix(sep) {
                return Some((format!("{}{}", &s[..digits], &sep[..1]), rest));
            }
        }
    }
    None
}

/// Parse inline markup into spans carrying `base` plus their own styling.
pub fn inline(text: &str, base: Style) -> Vec<Span<'static>> {
    let chars: Vec<char> = text.chars().collect();
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut lit = String::new();
    let flush = |lit: &mut String, spans: &mut Vec<Span<'static>>| {
        if !lit.is_empty() {
            spans.push(Span::styled(std::mem::take(lit), base));
        }
    };
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            '`' => {
                let ticks = chars[i..].iter().take_while(|&&x| x == '`').count();
                if let Some(end) = find_run(&chars, i + ticks, '`', ticks) {
                    flush(&mut lit, &mut spans);
                    let body: String = chars[i + ticks..end].iter().collect();
                    let body = body.trim_matches(' ').to_string();
                    spans.push(Span::styled(body, base.fg(CODE_FG)));
                    i = end + ticks;
                    continue;
                }
                lit.extend(std::iter::repeat_n('`', ticks));
                i += ticks;
            }
            '*' | '_' if chars.get(i + 1) == Some(&c) => {
                // `__` inside words (snake__case) is not emphasis.
                let prev_alnum = i > 0 && chars[i - 1].is_alphanumeric();
                let next = chars.get(i + 2).copied();
                let opens = !(c == '_' && prev_alnum) && next.is_some_and(|n| !n.is_whitespace());
                if opens && let Some(end) = find_double_closer(&chars, i + 2, c) {
                    flush(&mut lit, &mut spans);
                    let body: String = chars[i + 2..end].iter().collect();
                    // Bold gets its own color, unless the context (a heading)
                    // already chose one.
                    let bold = if base.fg.is_none() {
                        base.fg(BOLD_FG)
                    } else {
                        base
                    };
                    spans.extend(inline(&body, bold.add_modifier(Modifier::BOLD)));
                    i = end + 2;
                    continue;
                }
                lit.push(c);
                lit.push(c);
                i += 2;
            }
            '*' | '_' => {
                // Underscores inside words (snake_case) are not emphasis.
                let prev_alnum = i > 0 && chars[i - 1].is_alphanumeric();
                let next = chars.get(i + 1).copied();
                let opens = !prev_alnum && next.is_some_and(|n| !n.is_whitespace() && n != c);
                if opens && let Some(end) = find_closer(&chars, i + 1, c) {
                    flush(&mut lit, &mut spans);
                    let body: String = chars[i + 1..end].iter().collect();
                    spans.extend(inline(&body, base.add_modifier(Modifier::ITALIC)));
                    i = end + 1;
                    continue;
                }
                lit.push(c);
                i += 1;
            }
            '[' => {
                if let Some((label, url, next)) = link(&chars, i) {
                    flush(&mut lit, &mut spans);
                    spans.push(Span::styled(
                        label.clone(),
                        base.fg(Color::Cyan).add_modifier(Modifier::UNDERLINED),
                    ));
                    if url != label {
                        spans.push(Span::styled(format!(" ({url})"), dim()));
                    }
                    i = next;
                    continue;
                }
                lit.push(c);
                i += 1;
            }
            _ => {
                lit.push(c);
                i += 1;
            }
        }
    }
    flush(&mut lit, &mut spans);
    spans
}

/// Index of a run of exactly `n` `ch`s starting at or after `from`.
fn find_run(chars: &[char], from: usize, ch: char, n: usize) -> Option<usize> {
    let mut i = from;
    while i < chars.len() {
        if chars[i] == ch {
            let run = chars[i..].iter().take_while(|&&x| x == ch).count();
            if run == n {
                return Some(i);
            }
            i += run;
        } else {
            i += 1;
        }
    }
    None
}

/// Closing `**`/`__` with non-empty content before it, not preceded by
/// whitespace. In a longer run (`***`) the last two markers close, so
/// `***text***` is bold around italic. A closing `__` must not be followed by
/// an alphanumeric.
fn find_double_closer(chars: &[char], from: usize, marker: char) -> Option<usize> {
    let mut i = from + 1;
    while i < chars.len() {
        if chars[i] != marker {
            i += 1;
            continue;
        }
        let run = chars[i..].iter().take_while(|&&x| x == marker).count();
        let end = i + run;
        let ok = run >= 2
            && !chars[i - 1].is_whitespace()
            && !(marker == '_' && chars.get(end).is_some_and(|n| n.is_alphanumeric()));
        if ok {
            return Some(end - 2);
        }
        i = end;
    }
    None
}

/// Closing single-char emphasis marker: not preceded by whitespace and, for
/// `_`, not followed by an alphanumeric.
fn find_closer(chars: &[char], from: usize, marker: char) -> Option<usize> {
    (from + 1..chars.len()).find(|&i| {
        chars[i] == marker
            && !chars[i - 1].is_whitespace()
            && chars.get(i + 1) != Some(&marker)
            && !(marker == '_' && chars.get(i + 1).is_some_and(|n| n.is_alphanumeric()))
    })
}

/// `[label](url)` at `i`; returns label, url and the index after it.
fn link(chars: &[char], i: usize) -> Option<(String, String, usize)> {
    let close = (i + 1..chars.len()).find(|&j| chars[j] == ']')?;
    if chars.get(close + 1) != Some(&'(') {
        return None;
    }
    let end = (close + 2..chars.len()).find(|&j| chars[j] == ')')?;
    if close == i + 1 {
        return None;
    }
    Some((
        chars[i + 1..close].iter().collect(),
        chars[close + 2..end].iter().collect(),
        end + 1,
    ))
}

/// Cut `s` into pieces of at most `width` display columns.
pub fn hard_wrap(s: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut rows = Vec::new();
    let mut row = String::new();
    let mut w = 0;
    for c in s.chars() {
        let cw = c.width().unwrap_or(0);
        if w + cw > width && !row.is_empty() {
            rows.push(std::mem::take(&mut row));
            w = 0;
        }
        row.push(c);
        w += cw;
    }
    rows.push(row);
    rows
}

/// Word-wrap styled spans to `width`. `first`/`rest` are prefixes (bullets,
/// quote bars, hanging indents) for the first and following lines.
pub fn wrap(
    spans: Vec<Span<'static>>,
    width: usize,
    first: &[Span<'static>],
    rest: &[Span<'static>],
) -> Vec<Line<'static>> {
    let prefix_w = |p: &[Span<'static>]| p.iter().map(|s| s.content.width()).sum::<usize>();
    let avail_first = width.saturating_sub(prefix_w(first)).max(1);
    let avail_rest = width.saturating_sub(prefix_w(rest)).max(1);

    // Tokens: runs of spaces or runs of non-spaces, each with one style.
    let mut tokens: Vec<(String, Style, bool)> = Vec::new();
    for span in spans {
        let mut cur = String::new();
        let mut cur_space = false;
        for c in span.content.chars() {
            let is_space = c == ' ';
            if !cur.is_empty() && is_space != cur_space {
                tokens.push((std::mem::take(&mut cur), span.style, cur_space));
            }
            cur_space = is_space;
            cur.push(c);
        }
        if !cur.is_empty() {
            tokens.push((cur, span.style, cur_space));
        }
    }

    let mut lines: Vec<Vec<Span<'static>>> = vec![Vec::new()];
    let mut used = 0usize;
    let mut avail = avail_first;
    let mut line_has_text = false;
    for (text, style, is_space) in tokens {
        let w = text.width();
        if is_space {
            // Spaces that would overflow are dropped at the wrap point; spaces
            // at the very start of the paragraph (indentation) are kept.
            if used + w > avail {
                lines.push(Vec::new());
                used = 0;
                avail = avail_rest;
                line_has_text = false;
            } else if line_has_text || lines.len() == 1 {
                lines.last_mut().unwrap().push(Span::styled(text, style));
                used += w;
            }
            continue;
        }
        if used + w > avail && line_has_text {
            lines.push(Vec::new());
            used = 0;
            avail = avail_rest;
            line_has_text = false;
        }
        if w > avail {
            // A single word wider than the line: split it.
            for piece in hard_wrap(&text, avail) {
                let pw = piece.width();
                if used + pw > avail && used > 0 {
                    lines.push(Vec::new());
                    used = 0;
                    avail = avail_rest;
                }
                lines.last_mut().unwrap().push(Span::styled(piece, style));
                used += pw;
                line_has_text = true;
            }
        } else {
            lines.last_mut().unwrap().push(Span::styled(text, style));
            used += w;
            line_has_text = true;
        }
    }

    lines
        .into_iter()
        .enumerate()
        .map(|(i, mut body)| {
            let mut spans: Vec<Span<'static>> = if i == 0 {
                first.to_vec()
            } else {
                rest.to_vec()
            };
            // Trailing spaces only add invisible width.
            while body
                .last()
                .is_some_and(|s| s.content.trim_end_matches(' ').is_empty())
            {
                body.pop();
            }
            spans.extend(body);
            Line::from(spans)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(lines: &[Line<'_>]) -> Vec<String> {
        lines
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.as_ref())
                    .collect::<String>()
            })
            .collect()
    }

    fn style_of(lines: &[Line<'static>], needle: &str) -> Style {
        lines
            .iter()
            .flat_map(|l| l.spans.iter())
            .find(|s| s.content.contains(needle))
            .unwrap_or_else(|| panic!("no span containing {needle:?}"))
            .style
    }

    #[test]
    fn inline_styles_code_bold_italic() {
        let lines = render("use `foo()` and **bold** and *it* and snake_case_name", 80);
        assert_eq!(
            plain(&lines),
            ["use foo() and bold and it and snake_case_name"]
        );
        assert_eq!(style_of(&lines, "foo()").fg, Some(CODE_FG));
        assert!(
            style_of(&lines, "bold")
                .add_modifier
                .contains(Modifier::BOLD)
        );
        assert!(
            style_of(&lines, "it")
                .add_modifier
                .contains(Modifier::ITALIC)
        );
        // Intra-word underscores are literal.
        assert!(
            !style_of(&lines, "snake_case_name")
                .add_modifier
                .contains(Modifier::ITALIC)
        );
    }

    #[test]
    fn bold_has_its_own_color_unless_a_heading_already_chose_one() {
        let lines = render("plain **strong** text", 80);
        assert_eq!(style_of(&lines, "strong").fg, Some(BOLD_FG));
        assert_eq!(style_of(&lines, "plain").fg, None);

        // Inside a heading, bold keeps the heading's color.
        let lines = render("## a **strong** title", 80);
        assert_eq!(style_of(&lines, "strong").fg, Some(Color::Cyan));
        assert!(
            style_of(&lines, "strong")
                .add_modifier
                .contains(Modifier::BOLD)
        );
    }

    #[test]
    fn underscores_and_triple_markers_follow_standard_markdown() {
        let m = |lines: &[Line<'static>], s: &str| style_of(lines, s).add_modifier;
        let lines = render("__strong__ and _it_ and ***both*** and ___also___", 80);
        assert!(m(&lines, "strong").contains(Modifier::BOLD));
        assert!(m(&lines, "it").contains(Modifier::ITALIC));
        for s in ["both", "also"] {
            assert!(
                m(&lines, s).contains(Modifier::BOLD | Modifier::ITALIC),
                "{s}"
            );
        }
        assert_eq!(plain(&lines)[0], "strong and it and both and also");

        // Intraword double underscores stay literal.
        let lines = render("call __init__ or snake__case__name", 80);
        assert_eq!(plain(&lines)[0], "call init or snake__case__name");
    }

    #[test]
    fn tables_are_drawn_as_aligned_boxes() {
        let md = "| Name | Qty |\n|------|----:|\n| apple | 3 |\n| kiwi | 12 |";
        assert_eq!(
            plain(&render(md, 80)),
            [
                "┌───────┬─────┐",
                "│ Name  │ Qty │",
                "├───────┼─────┤",
                "│ apple │   3 │",
                "│ kiwi  │  12 │",
                "└───────┴─────┘",
            ]
        );
    }

    #[test]
    fn table_alignment_follows_the_delimiter_row() {
        let md = "| l | c | r |\n|:--|:-:|--:|\n| a | b | c |\n| aaaa | bbbb | cccc |";
        let rows = plain(&render(md, 80));
        assert_eq!(rows[3], "│ a    │  b   │    c │");
        assert_eq!(rows[4], "│ aaaa │ bbbb │ cccc │");
    }

    #[test]
    fn table_cells_keep_inline_styles_and_escaped_pipes() {
        let lines = render("| a | b |\n|---|---|\n| **bold** | `x \\| y` |", 80);
        assert_eq!(style_of(&lines, "bold").fg, Some(BOLD_FG));
        // The escaped pipe is a literal `|` inside the (yellow) code span; cell
        // text is tokenized per word, so check the words rather than one span.
        assert!(plain(&lines).iter().any(|r| r.contains("x | y")));
        assert_eq!(style_of(&lines, "x").fg, Some(CODE_FG));
        assert_eq!(style_of(&lines, "y").fg, Some(CODE_FG));
        // The header is bold.
        assert!(style_of(&lines, "a").add_modifier.contains(Modifier::BOLD));
    }

    #[test]
    fn wide_tables_shrink_and_wrap_within_the_width() {
        let md =
            "| id | description |\n|--|--|\n| 1 | the quick brown fox jumps over the lazy dog |";
        for width in [20, 30, 40] {
            let rows = plain(&render(md, width));
            for r in &rows {
                assert!(r.width() <= width, "{r:?} at width {width}");
            }
            // No text is lost: every word still appears, in order.
            let text = rows.join(" ");
            let mut at = 0;
            for word in ["quick", "brown", "fox", "jumps", "over", "lazy", "dog"] {
                at += text[at..]
                    .find(word)
                    .unwrap_or_else(|| panic!("{word} lost at {width}"));
            }
        }
    }

    #[test]
    fn tables_degrade_to_text_when_there_is_no_room_for_a_grid() {
        let md = "| a | b | c |\n|--|--|--|\n| 1 | 2 | 3 |";
        for width in 1..=12 {
            for l in plain(&render(md, width)) {
                assert!(l.width() <= width.max(2), "{l:?} at width {width}");
            }
        }
        assert!(plain(&render(md, 6)).join("").contains('1'));
    }

    #[test]
    fn only_a_header_plus_delimiter_makes_a_table() {
        // No delimiter row: ordinary text.
        assert_eq!(plain(&render("a | b | c", 80)), ["a | b | c"]);
        assert_eq!(
            plain(&render("| a | b |\nplain text", 80)),
            ["| a | b |", "plain text"]
        );
        // Mismatched cell counts: not a table either.
        let md = "| a | b |\n|---|\n| 1 | 2 |";
        assert_eq!(plain(&render(md, 80))[0], "| a | b |");
        // A rule under a line with a pipe is still a rule, not a table.
        assert_eq!(plain(&render("a | b\n---", 80))[1], "─".repeat(60));
    }

    #[test]
    fn a_table_ends_at_the_first_line_that_is_not_a_row() {
        let md = "| a |\n|---|\n| 1 |\n\nafter | text";
        let rows = plain(&render(md, 80));
        assert_eq!(rows.last().unwrap(), "after | text");
        assert!(rows.contains(&"└───┘".to_string()));
    }

    #[test]
    fn tables_inside_code_fences_are_left_alone() {
        let lines = render("```\n| a |\n|---|\n```", 80);
        assert_eq!(plain(&lines)[1], "  │ | a |");
        assert_eq!(plain(&lines)[2], "  │ |---|");
    }

    #[test]
    fn partial_tables_render_while_streaming() {
        let md = "intro\n\n| Name | Qty |\n|:--|--:|\n| apple | 3 |\n| kiwi | 12 |\n\ndone";
        for end in (0..=md.len()).filter(|&i| md.is_char_boundary(i)) {
            for width in [3, 12, 40] {
                for l in plain(&render(&md[..end], width)) {
                    assert!(l.width() <= width.max(2), "{l:?} at {width}, end {end}");
                }
            }
        }
    }

    #[test]
    fn a_table_is_open_until_something_other_than_a_row_follows() {
        let held = |md: &str| render_held(md, 80).1;
        let table = "| a |\n|---|\n| 1 |";
        // Open: nothing after it, or only the newline of a row still arriving.
        assert_eq!(held(table), Some(0));
        assert_eq!(held(&format!("{table}\n")), Some(0));
        // The index is where the table's first line lands, after earlier text.
        assert_eq!(held(&format!("intro\n\n{table}")), Some(2));
        // Closed: a blank line or text follows, or there was never a table.
        assert_eq!(held(&format!("{table}\n\n")), None);
        assert_eq!(held(&format!("{table}\nafter")), None);
        assert_eq!(held("just text"), None);
        assert_eq!(
            held("| a |\n|---|"),
            Some(0),
            "header + delimiter is a table"
        );
        assert_eq!(held("| a |"), None, "a lone header row is still text");
    }

    #[test]
    fn unclosed_markers_stay_literal_while_streaming() {
        for partial in [
            "**bold so far",
            "`code so far",
            "*em",
            "[link](http://x",
            "a ** b",
        ] {
            let lines = render(partial, 80);
            assert_eq!(plain(&lines), [partial], "{partial}");
        }
    }

    #[test]
    fn headings_lists_quotes_and_rules() {
        let md = "# Title\n## Sub\n- one\n* two\n1. first\n  - nested\n> quoted\n---";
        let lines = render(md, 80);
        assert_eq!(
            plain(&lines),
            [
                "Title",
                "Sub",
                "• one",
                "• two",
                "1. first",
                "  • nested",
                "▎ quoted",
                &"─".repeat(60)
            ]
        );
        assert!(
            style_of(&lines, "Title")
                .add_modifier
                .contains(Modifier::BOLD)
        );
        assert_eq!(style_of(&lines, "Sub").fg, Some(Color::Cyan));
    }

    #[test]
    fn fenced_code_has_a_language_label_and_gutter_and_survives_being_unclosed() {
        let closed = render("text\n```rust\nlet x = 1;\n```\nafter", 80);
        assert_eq!(
            plain(&closed),
            ["text", "  ┌─ rust", "  │ let x = 1;", "  └─", "after"]
        );

        // Streaming: the fence is still open, so later text is still code.
        let open = render("```\nfn main() {", 80);
        assert_eq!(plain(&open), ["  ┌─ code", "  │ fn main() {"]);
    }

    #[test]
    fn labeled_blocks_are_syntax_highlighted_with_ansi_colors() {
        let lines = render("```rust\nlet s = \"hi\"; // note\n```", 80);
        assert_eq!(plain(&lines)[1], "  │ let s = \"hi\"; // note");
        assert_eq!(style_of(&lines, "let").fg, Some(Color::LightBlue));
        assert_eq!(style_of(&lines, "hi").fg, Some(Color::LightRed));
        assert_eq!(style_of(&lines, "note").fg, Some(Color::Green));
    }

    #[test]
    fn unlabeled_and_unknown_language_blocks_are_not_highlighted() {
        for fence in ["```", "```no-such-lang"] {
            let lines = render(&format!("{fence}\nlet x = 1;\n```"), 80);
            assert_eq!(style_of(&lines, "let x = 1;").fg, Some(CODE_FG), "{fence}");
        }
    }

    #[test]
    fn highlight_state_spans_lines_and_survives_streaming_prefixes() {
        let src = "```rust\n/* open\nstill comment */ let x = 1;\n```";
        let lines = render(src, 80);
        assert_eq!(style_of(&lines, "still comment").fg, Some(Color::Green));
        assert_eq!(style_of(&lines, "let").fg, Some(Color::LightBlue));
        // Every prefix of a streaming message must render without panicking.
        for end in (0..=src.len()).filter(|&i| src.is_char_boundary(i)) {
            let _ = render(&src[..end], 20);
        }
    }

    #[test]
    fn highlighted_lines_wrap_to_the_width_and_keep_their_text() {
        let code = "let long_variable_name = \"a fairly long string literal\";";
        let lines = render(&format!("```rust\n{code}\n```"), 20);
        let rows = plain(&lines);
        for r in &rows {
            assert!(r.width() <= 20, "{r:?}");
        }
        let body: String = rows[1..rows.len() - 1]
            .iter()
            .map(|r| r.strip_prefix("  │ ").unwrap())
            .collect();
        assert_eq!(body, code);
        // Styles survive the wrap: the whole string literal keeps its color,
        // even though it spans several rows.
        let green: String = lines
            .iter()
            .flat_map(|l| l.spans.iter())
            .filter(|s| s.style.fg == Some(Color::LightRed))
            .map(|s| s.content.as_ref())
            .collect();
        assert_eq!(green, "\"a fairly long string literal\"");
    }

    #[test]
    fn markdown_inside_code_blocks_is_not_interpreted() {
        let lines = render("```\n**not bold** `x`\n```", 80);
        assert_eq!(plain(&lines)[1], "  │ **not bold** `x`");
    }

    #[test]
    fn diff_blocks_are_colored_line_by_line() {
        let lines = render("```diff\n@@ -1 +1 @@\n-old\n+new\n ctx\n```", 80);
        assert_eq!(style_of(&lines, "@@").fg, Some(Color::Cyan));
        assert_eq!(style_of(&lines, "-old").fg, Some(Color::Red));
        assert_eq!(style_of(&lines, "+new").fg, Some(Color::Green));
        assert_eq!(style_of(&lines, " ctx").fg, None);
    }

    #[test]
    fn links_show_label_and_url() {
        let lines = render("see [docs](https://x.dev/a) now", 80);
        assert_eq!(plain(&lines), ["see docs (https://x.dev/a) now"]);
    }

    #[test]
    fn paragraphs_wrap_at_word_boundaries_within_the_width() {
        let lines = render("the quick brown fox jumps over the lazy dog", 16);
        assert_eq!(
            plain(&lines),
            ["the quick brown", "fox jumps over", "the lazy dog"]
        );
        for l in plain(&lines) {
            assert!(l.width() <= 16);
        }
    }

    #[test]
    fn list_items_wrap_with_a_hanging_indent() {
        let lines = render("- alpha beta gamma delta epsilon", 14);
        assert_eq!(
            plain(&lines),
            ["• alpha beta", "  gamma delta", "  epsilon"]
        );
    }

    #[test]
    fn long_words_and_code_lines_are_hard_wrapped() {
        let lines = render("abcdefghijklmnop", 6);
        assert_eq!(plain(&lines), ["abcdef", "ghijkl", "mnop"]);
        let lines = render("```\n0123456789\n```", 9);
        assert_eq!(plain(&lines)[1..3], ["  │ 01234", "  │ 56789"]);
    }

    #[test]
    fn indentation_and_blank_lines_are_preserved() {
        let lines = render("a\n\n    indented", 40);
        assert_eq!(plain(&lines), ["a", "", "    indented"]);
    }

    #[test]
    fn rendering_never_exceeds_the_width_for_wide_characters() {
        for width in [1, 2, 3, 5, 10] {
            for l in plain(&render("日本語のテキスト and `コード` **太字**", width)) {
                assert!(l.width() <= width.max(2), "{l:?} at width {width}");
            }
        }
    }
}
