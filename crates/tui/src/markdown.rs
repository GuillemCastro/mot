//! Lightweight Markdown -> styled, pre-wrapped terminal lines.
//!
//! Deliberately small: headings, paragraphs, bullet/numbered lists, quotes,
//! rules, fenced code blocks (with a language label; `diff` blocks colored),
//! and inline `code`, **bold**, *italic*, [links](url). It is re-run over the
//! whole message while streaming, so it must tolerate unfinished constructs:
//! an unclosed fence stays a code block and unmatched markers stay literal.

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

pub const CODE_FG: Color = Color::Yellow;
const DIM: Color = Color::DarkGray;

pub fn dim() -> Style {
    Style::new().fg(DIM)
}

/// Render `text` into lines no wider than `width` columns.
pub fn render(text: &str, width: usize) -> Vec<Line<'static>> {
    let width = width.max(1);
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut fence: Option<Fence> = None;

    for raw in text.split('\n') {
        let raw = raw.strip_suffix('\r').unwrap_or(raw);
        let trimmed = raw.trim_start();

        if let Some(f) = &fence {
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
            fence = Some(Fence {
                diff: matches!(lang.as_str(), "diff" | "patch"),
            });
            continue;
        }

        out.extend(block_line(raw, trimmed, width));
    }
    out
}

struct Fence {
    diff: bool,
}

fn code_line(raw: &str, width: usize, fence: &Fence) -> Vec<Line<'static>> {
    let style = if fence.diff {
        diff_style(raw)
    } else {
        Style::new().fg(CODE_FG)
    };
    let gutter = Span::styled("  │ ", dim());
    let avail = width.saturating_sub(4).max(1);
    hard_wrap(raw, avail)
        .into_iter()
        .map(|piece| Line::from(vec![gutter.clone(), Span::styled(piece, style)]))
        .collect()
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
            '*' if chars.get(i + 1) == Some(&'*') => {
                if let Some(end) = find_pair(&chars, i + 2, "**") {
                    flush(&mut lit, &mut spans);
                    let body: String = chars[i + 2..end].iter().collect();
                    spans.extend(inline(&body, base.add_modifier(Modifier::BOLD)));
                    i = end + 2;
                    continue;
                }
                lit.push_str("**");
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

/// Index of the closing `pat` with non-empty content before it.
fn find_pair(chars: &[char], from: usize, pat: &str) -> Option<usize> {
    let p: Vec<char> = pat.chars().collect();
    (from + 1..chars.len().saturating_sub(p.len() - 1)).find(|&i| chars[i..i + p.len()] == p[..])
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
        assert_eq!(style_of(&closed, "let x = 1;").fg, Some(CODE_FG));

        // Streaming: the fence is still open, so later text is still code.
        let open = render("```\nfn main() {", 80);
        assert_eq!(plain(&open), ["  ┌─ code", "  │ fn main() {"]);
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
