//! Syntax highlighting for fenced code blocks.
//!
//! `syntect` is used only as an incremental, line-at-a-time scope parser; its
//! themes are not. Scopes are mapped by hand to the terminal's ANSI colors
//! (nearest to VS Code's Dark+ roles), so the user's palette decides the
//! actual shades.
//!
//! The grammar set (~250 languages from `two-face`) is deserialized on first
//! use, so sessions that never show a labeled code block pay nothing.

use std::sync::OnceLock;

use ratatui::style::{Color, Style};
use syntect::parsing::{ParseState, Scope, ScopeStack, SyntaxSet};

/// Lines past this in one block are rendered plain, bounding the work done on
/// every re-render while a long block streams in.
const MAX_LINES: usize = 500;
/// Lines longer than this (minified code) are rendered plain.
const MAX_LINE_BYTES: usize = 4_096;

fn syntaxes() -> &'static SyntaxSet {
    static SET: OnceLock<SyntaxSet> = OnceLock::new();
    SET.get_or_init(two_face::syntax::extra_newlines)
}

/// Scope prefix -> color, checked innermost scope first, then in this order.
/// Loosely follows VS Code's Dark+ roles, using the nearest ANSI colors.
fn rules() -> &'static [(Scope, Option<Color>)] {
    static RULES: OnceLock<Vec<(Scope, Option<Color>)>> = OnceLock::new();
    RULES.get_or_init(|| {
        const TABLE: &[(&str, Option<Color>)] = &[
            ("comment", Some(Color::Green)),
            ("string", Some(Color::LightRed)),
            ("constant.character", Some(Color::LightRed)),
            ("constant.numeric", Some(Color::LightGreen)),
            ("constant.language", Some(Color::LightBlue)),
            ("constant.other", Some(Color::LightBlue)),
            ("invalid", Some(Color::Red)),
            ("keyword.operator", None),
            ("keyword.control", Some(Color::Magenta)),
            ("keyword", Some(Color::LightBlue)),
            ("storage", Some(Color::LightBlue)),
            ("entity.name.function", Some(Color::LightYellow)),
            ("support.function", Some(Color::LightYellow)),
            ("meta.function-call", Some(Color::LightYellow)),
            ("entity.name.tag", Some(Color::LightBlue)),
            ("entity.other.attribute-name", Some(Color::LightCyan)),
            ("entity.name", Some(Color::Cyan)),
            ("support.type", Some(Color::Cyan)),
            ("support.class", Some(Color::Cyan)),
        ];
        TABLE
            .iter()
            .filter_map(|(s, c)| Scope::new(s).ok().map(|s| (s, *c)))
            .collect()
    })
}

fn style_for(stack: &ScopeStack) -> Style {
    for scope in stack.as_slice().iter().rev() {
        for (prefix, color) in rules() {
            if prefix.is_prefix_of(*scope) {
                return color.map_or_else(Style::default, |c| Style::new().fg(c));
            }
        }
    }
    Style::default()
}

/// Highlights one fenced block, a line at a time, carrying parser state
/// across lines (block comments, multi-line strings, heredocs...).
pub struct Highlighter {
    state: ParseState,
    stack: ScopeStack,
    lines: usize,
}

impl Highlighter {
    /// `None` when `lang` names no known grammar.
    pub fn new(lang: &str) -> Option<Self> {
        // Info strings may carry attributes: "rust,ignore", "js title=x".
        let token = lang
            .split(|c: char| c == ',' || c.is_whitespace() || c == '{')
            .next()
            .filter(|t| !t.is_empty())?;
        let ss = syntaxes();
        let syntax = ss.find_syntax_by_token(token)?;
        // Plain-text "grammars" would only turn the block default-colored.
        if syntax.name == "Plain Text" {
            return None;
        }
        Some(Self {
            state: ParseState::new(syntax),
            stack: ScopeStack::new(),
            lines: 0,
        })
    }

    /// Styled segments that concatenate back to exactly `raw`. `None` means
    /// "render this line plain" (limits hit or a parse error).
    pub fn line(&mut self, raw: &str) -> Option<Vec<(Style, String)>> {
        self.lines += 1;
        if self.lines > MAX_LINES || raw.len() > MAX_LINE_BYTES {
            return None;
        }
        // The grammars are the `extra_newlines` flavor: lines end in '\n'.
        let line = format!("{raw}\n");
        let ops = self.state.parse_line(&line, syntaxes()).ok()?;

        let mut out: Vec<(Style, String)> = Vec::new();
        let mut last = 0;
        let mut push = |style: Style, text: &str| {
            let text = text.trim_end_matches('\n');
            if text.is_empty() {
                return;
            }
            match out.last_mut() {
                Some((s, buf)) if *s == style => buf.push_str(text),
                _ => out.push((style, text.to_string())),
            }
        };
        for (at, op) in ops {
            // Offsets are char boundaries by construction; stay defensive.
            if at > last && line.is_char_boundary(at) {
                push(style_for(&self.stack), &line[last..at]);
                last = at;
            }
            self.stack.apply(&op).ok()?;
        }
        push(style_for(&self.stack), &line[last..]);
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn color_of(segs: &[(Style, String)], needle: &str) -> Option<Color> {
        segs.iter()
            .find(|(_, t)| t.contains(needle))
            .unwrap_or_else(|| panic!("no segment containing {needle:?}"))
            .0
            .fg
    }

    #[test]
    fn unknown_or_empty_languages_have_no_highlighter() {
        assert!(Highlighter::new("").is_none());
        assert!(Highlighter::new("definitely-not-a-language").is_none());
        assert!(Highlighter::new("text").is_none());
    }

    #[test]
    fn info_string_attributes_are_ignored() {
        assert!(Highlighter::new("rust,ignore").is_some());
        assert!(Highlighter::new("rust title=\"x\"").is_some());
    }

    #[test]
    fn rust_tokens_get_ansi_colors_and_text_round_trips() {
        let mut h = Highlighter::new("rust").unwrap();
        let src = "let s = \"hi\"; // note 42";
        let segs = h.line(src).unwrap();
        let joined: String = segs.iter().map(|(_, t)| t.as_str()).collect();
        assert_eq!(joined, src);
        assert_eq!(color_of(&segs, "let"), Some(Color::LightBlue));
        assert_eq!(color_of(&segs, "hi"), Some(Color::LightRed));
        assert_eq!(color_of(&segs, "note"), Some(Color::Green));
    }

    #[test]
    fn state_carries_across_lines() {
        let mut h = Highlighter::new("rust").unwrap();
        h.line("/* start").unwrap();
        let segs = h.line("still comment */ let").unwrap();
        assert_eq!(color_of(&segs, "still comment"), Some(Color::Green));
        assert_eq!(color_of(&segs, "let"), Some(Color::LightBlue));
    }

    #[test]
    fn overlong_lines_and_blocks_fall_back_to_plain() {
        let mut h = Highlighter::new("rust").unwrap();
        assert!(h.line(&"a".repeat(MAX_LINE_BYTES + 1)).is_none());
        for _ in 0..MAX_LINES {
            let _ = h.line("x");
        }
        assert!(h.line("let x = 1;").is_none());
    }
}
