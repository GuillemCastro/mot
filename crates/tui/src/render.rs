//! Drawing. Lays the live area out (transcript tail, overlay, slash popup,
//! composer, status bar, top to bottom) and renders it into an offscreen
//! buffer; `inline.rs` puts that buffer on the real terminal.

use std::convert::Infallible;
use std::time::Instant;

use ratatui::Frame;
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::layout::{Alignment, Constraint, Layout, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Clear, Paragraph};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::commands::{COMMANDS, PopupKind};
use crate::login::{self, LoginModal, LoginStep, LogoutModal};
use crate::markdown::{dim, hard_wrap, wrap};
use crate::mcp::{McpModal, McpStep};
use crate::state::{AppState, ModelPicker, Overlay};
use crate::transcript::{Plan, ViewCache, plan, spinner, truncate};
use crate::{AuthEntry, AuthSource, CredentialKind};

const MAX_COMPOSER_ROWS: usize = 8;
/// Tallest overlay box; longer content scrolls inside it.
const MAX_BOX_ROWS: u16 = 22;
const POPUP_ITEMS: usize = 6;
const SELECTED_BG: Color = Color::Indexed(237);

/// One rendered frame: lines that became final, plus the live area.
pub struct Rendered<'a> {
    pub scrollback: Vec<Line<'static>>,
    pub buffer: &'a Buffer,
    /// Cursor cell inside `buffer`, if one should be shown.
    pub cursor: Option<Position>,
}

/// Renders widget trees into an in-memory buffer sized per frame.
pub struct Offscreen {
    term: Terminal<TestBackend>,
}

impl Default for Offscreen {
    fn default() -> Self {
        let term = Terminal::new(TestBackend::new(1, 1)).unwrap_or_else(|e: Infallible| match e {});
        Self { term }
    }
}

impl Offscreen {
    /// Lay out and draw one frame for a `width` x `height` terminal. The live
    /// area is as tall as its content, never taller than the terminal.
    /// `settle_all` flushes the whole transcript (quitting).
    pub fn render(
        &mut self,
        state: &mut AppState,
        cache: &mut ViewCache,
        width: u16,
        height: u16,
        now: Instant,
        settle_all: bool,
    ) -> Rendered<'_> {
        let w = width.max(1);
        let h = height.max(1);
        let overlay_open = !matches!(state.overlay, Overlay::None | Overlay::Stats { .. });

        let visual = state.composer.visual(w.saturating_sub(2) as usize);
        let rows = if overlay_open {
            1
        } else {
            visual.rows.len().clamp(1, MAX_COMPOSER_ROWS)
        };
        let composer_h = (rows as u16 + 2).min(h.saturating_sub(1));
        let avail = h.saturating_sub(composer_h + 1);
        // One blank row between the transcript and what follows it.
        let pad_h = u16::from(avail >= 2);
        let avail = avail - pad_h;

        // Shrink order when short of rows: transcript tail, popup, overlay.
        let overlay_h = want_overlay(state, w).min(avail);
        let popup_items = if overlay_open {
            0
        } else {
            state
                .popup()
                .map_or(0, |items| items.len().min(POPUP_ITEMS))
        };
        let popup_room = avail - overlay_h;
        let popup_h = if popup_items > 0 && popup_room >= 3 {
            (popup_items as u16 + 2).min(popup_room)
        } else {
            0
        };
        let budget = (avail - overlay_h - popup_h) as usize;

        let Plan { scrollback, tail } = plan(state, cache, w, budget, now, settle_all);
        let tail_h = tail.len() as u16;
        let live_h = tail_h + pad_h + overlay_h + popup_h + composer_h + 1;
        let frame_no = cache.frame(now);

        self.term.backend_mut().resize(w, live_h);
        let mut cursor = None;
        let done = self.term.draw(|f| {
            let [tail_a, _, overlay_a, popup_a, composer_a, status_a] = Layout::vertical([
                Constraint::Length(tail_h),
                Constraint::Length(pad_h),
                Constraint::Length(overlay_h),
                Constraint::Length(popup_h),
                Constraint::Length(composer_h),
                Constraint::Length(1),
            ])
            .areas(f.area());
            f.render_widget(Paragraph::new(tail), tail_a);
            draw_overlay(f, state, overlay_a, &mut cursor);
            draw_popup(f, state, popup_a);
            draw_composer(f, state, composer_a, &visual, frame_no, &mut cursor);
            draw_status(f, state, status_a);
        });
        let buffer = match done {
            Ok(done) => done.buffer,
            Err(e) => match e {},
        };
        Rendered {
            scrollback,
            buffer,
            cursor,
        }
    }
}

// ---- composer, status, popups -------------------------------------------

fn draw_composer(
    f: &mut Frame,
    state: &AppState,
    area: Rect,
    visual: &crate::editor::Visual,
    frame_no: usize,
    cursor: &mut Option<Position>,
) {
    let busy = state.busy;
    let title = if busy {
        let activity = match &state.retry {
            Some((at, retry)) => {
                let left = at.saturating_duration_since(Instant::now());
                format!("{retry} in {}s", left.as_secs_f64().ceil())
            }
            None => "working".to_string(),
        };
        format!(" {} {activity} · Esc to cancel ", spinner(frame_no))
    } else {
        " message ".to_string()
    };
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(if busy {
            dim()
        } else {
            Style::new().fg(Color::Cyan)
        })
        .title(Line::from(Span::styled(title, dim())))
        .title_bottom(
            Line::from(Span::styled(
                " Enter send · Alt+Enter newline · / commands ",
                dim(),
            ))
            .right_aligned(),
        );
    let inner = block.inner(area);
    f.render_widget(block, area);

    let h = inner.height as usize;
    let top = if visual.cursor_row >= h {
        visual.cursor_row + 1 - h
    } else {
        0
    };
    let lines: Vec<Line<'static>> = if state.composer.is_empty() {
        vec![Line::from(Span::styled("Message mot…", dim()))]
    } else {
        visual
            .rows
            .iter()
            .skip(top)
            .take(h)
            .map(|r| Line::raw(r.clone()))
            .collect()
    };
    f.render_widget(Paragraph::new(lines), inner);

    if matches!(state.overlay, Overlay::None | Overlay::Stats { .. }) {
        *cursor = Some(Position::new(
            inner.x + (visual.cursor_col as u16).min(inner.width.saturating_sub(1)),
            inner.y + (visual.cursor_row - top) as u16,
        ));
    }
}

pub(crate) fn format_tokens(n: u32) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

/// Whether the auth badge fits beside everything that was already there.
fn badge_fits(existing: usize, badge: usize, usage: usize, width: usize) -> bool {
    existing + 1 + badge + usage <= width
}

fn draw_status(f: &mut Frame, state: &AppState, area: Rect) {
    let bar = Style::new().bg(Color::Indexed(236)).fg(Color::Gray);
    let sep = Span::styled(" │ ", bar.fg(Color::DarkGray));
    let location = state.location();
    let mut left = vec![
        Span::styled(" ", bar),
        Span::styled(
            state.model_label(),
            if state.model.is_some() {
                bar.fg(Color::Cyan).add_modifier(Modifier::BOLD)
            } else {
                bar.fg(Color::Red).add_modifier(Modifier::BOLD)
            },
        ),
        sep.clone(),
        Span::styled(location, bar),
    ];
    if let Some((hint, _)) = &state.hint {
        left.push(sep);
        left.push(Span::styled(hint.clone(), bar.fg(Color::Yellow)));
    }
    let context = state.context_label();
    let usage = if context.is_empty() {
        String::new()
    } else {
        format!("{context} ")
    };
    let badge = state.auth_badge();
    let existing: usize = left.iter().map(|s| s.content.width()).sum();
    if state.model.is_some()
        && badge_fits(existing, badge.width(), usage.width(), area.width as usize)
    {
        let style = if badge == "no-auth" {
            bar.fg(Color::Red)
        } else {
            bar.fg(Color::DarkGray)
        };
        left.insert(2, Span::styled(badge, style));
        left.insert(2, Span::styled(" ", bar));
    }
    f.render_widget(Paragraph::new(Line::from(left)).style(bar), area);
    f.render_widget(
        Paragraph::new(Line::from(Span::styled(usage, bar))).alignment(Alignment::Right),
        area,
    );
}

/// Characters of `text` at `indices` (char positions) get `hl`, the rest `base`.
fn highlight(
    text: &str,
    indices: &[usize],
    offset: usize,
    base: Style,
    hl: Style,
) -> Vec<Span<'static>> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    for (i, c) in text.chars().enumerate() {
        let style = if indices.contains(&(i + offset)) {
            hl
        } else {
            base
        };
        match spans.last_mut() {
            Some(last) if last.style == style => last.content.to_mut().push(c),
            _ => spans.push(Span::styled(c.to_string(), style)),
        }
    }
    spans
}

/// Draw the command popup into its reserved rows (nothing when it has none).
fn draw_popup(f: &mut Frame, state: &AppState, room: Rect) {
    if room.height < 3 {
        return;
    }
    let Some(items) = state.popup() else { return };
    let shown = (room.height as usize - 2).min(items.len());
    let area = Rect::new(room.x, room.y, room.width.min(64), room.height);
    f.render_widget(Clear, area);
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(dim());
    let inner = block.inner(area);
    f.render_widget(block, area);

    let selected = state.popup_selected.min(items.len() - 1);
    let first = selected.saturating_sub(shown - 1);
    let hl = Style::new().fg(Color::Yellow).add_modifier(Modifier::BOLD);
    let name_width = items
        .iter()
        .map(|(i, _)| i.name.len())
        .max()
        .unwrap_or(0)
        .max(9)
        + 1;
    let lines: Vec<Line<'static>> = items
        .iter()
        .enumerate()
        .skip(first)
        .take(shown)
        .map(|(i, (cmd, m))| {
            let lead = match cmd.kind {
                PopupKind::Argument(_) => " ",
                PopupKind::Command(_) | PopupKind::Skill => " /",
            };
            let mut spans = vec![Span::raw(lead)];
            spans.extend(highlight(
                &cmd.name,
                &m.indices,
                0,
                Style::new().add_modifier(Modifier::BOLD),
                hl,
            ));
            let pad = name_width.saturating_sub(cmd.name.len());
            spans.push(Span::raw(" ".repeat(pad)));
            spans.push(Span::styled(cmd.description.clone(), dim()));
            let line = Line::from(spans);
            if i == selected {
                line.style(Style::new().bg(SELECTED_BG))
            } else {
                line
            }
        })
        .collect();
    f.render_widget(Paragraph::new(lines), inner);
}

// ---- overlays --------------------------------------------------------------

fn centered(area: Rect, w: u16, h: u16) -> Rect {
    let w = w.min(area.width);
    let h = h.min(area.height);
    Rect::new(
        area.x + (area.width - w) / 2,
        area.y + (area.height - h) / 2,
        w,
        h,
    )
}

fn tools_lines(specs: &Option<Vec<mot_core::ToolSpec>>) -> Vec<Line<'static>> {
    match specs {
        None => vec![Line::from(Span::styled("Loading…", dim()))],
        Some(specs) if specs.is_empty() => {
            vec![Line::from(Span::styled("No tools registered.", dim()))]
        }
        Some(specs) => specs
            .iter()
            .map(|s| {
                let first = s.description.lines().next().unwrap_or("");
                Line::from(vec![
                    Span::styled(
                        format!("{:<14}", s.name),
                        Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(truncate(first, 90)),
                ])
            })
            .collect(),
    }
}

fn skills_lines(skills: &[crate::SkillSummary]) -> Vec<Line<'static>> {
    if skills.is_empty() {
        return vec![Line::from(Span::styled(
            "No skills found. Skills live in .agents/skills/<name>/SKILL.md.",
            dim(),
        ))];
    }
    let width = skills
        .iter()
        .map(|s| s.name.chars().count())
        .max()
        .unwrap_or(0)
        + 2;
    skills
        .iter()
        .map(|s| {
            Line::from(vec![
                Span::styled(
                    format!("{:<width$}", s.name),
                    Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD),
                ),
                Span::raw(truncate(&s.description, 90)),
            ])
        })
        .collect()
}

/// Milliseconds with one decimal below 10ms, so sub-millisecond work shows.
fn harness_label(d: std::time::Duration) -> String {
    let ms = d.as_secs_f64() * 1000.0;
    if ms < 10.0 {
        format!("{ms:.1}ms")
    } else {
        format!("{ms:.0}ms")
    }
}

fn stats_lines(state: &AppState) -> Vec<Line<'static>> {
    use crate::stats::{SECTIONS, cache_hit_rate, total_in};
    let st = &state.stats;
    let u = &state.usage;
    let head = |s: &str| {
        Line::from(Span::styled(
            s.to_string(),
            Style::new().add_modifier(Modifier::BOLD),
        ))
    };
    let row = |k: &str, v: String| {
        Line::from(vec![
            Span::styled(format!("  {k:<20}"), Style::new().fg(Color::Cyan)),
            Span::raw(v),
        ])
    };
    let secs = |d: Option<std::time::Duration>| {
        d.map_or("-".to_string(), |d| format!("{:.2}s", d.as_secs_f64()))
    };
    let tps = |t: Option<f64>| t.map_or("-".to_string(), |t| format!("{t:.1} tok/s"));
    let tok = |n: u64| format_tokens(u32::try_from(n).unwrap_or(u32::MAX));
    let harness = st.harness_last.map_or(String::new(), |h| {
        format!(" (harness {})", harness_label(h))
    });
    let mut lines = vec![head("Speed")];
    lines.push(row(
        "TTFT",
        format!(
            "{}{harness} last, {} avg",
            secs(st.ttft_last),
            secs(st.ttft_avg())
        ),
    ));
    lines.push(row(
        "Output speed",
        format!("{} last, {} avg", tps(st.tps_last), tps(st.tps_avg())),
    ));
    lines.push(Line::default());
    lines.push(head("Tokens"));
    let input = total_in(u);
    let output = u64::from(u.output_tokens);
    lines.push(row(
        "Total processed",
        format!(
            "{} ({} in, {} out)",
            tok(input + output),
            tok(input),
            tok(output)
        ),
    ));
    lines.push(row(
        "Input breakdown",
        format!(
            "{} uncached · {} cache read · {} cache write",
            format_tokens(u.input_tokens),
            format_tokens(u.cache_read_tokens),
            format_tokens(u.cache_write_tokens)
        ),
    ));
    lines.push(row(
        "Cache hit rate",
        cache_hit_rate(u).map_or("-".to_string(), |r| format!("{r:.1}%")),
    ));
    let current = match (st.latest_in, st.window_of(state.model.as_ref())) {
        (Some(n), Some(w)) => format!(
            "{} / {} ({:.1}%)",
            tok(n),
            format_tokens(w),
            n as f64 * 100.0 / f64::from(w.max(1))
        ),
        (Some(n), None) => format!("{} / ?", tok(n)),
        (None, _) => "-".to_string(),
    };
    lines.push(row("Current context", current));
    lines.push(row("Model requests", st.turns.to_string()));
    let mut calls = format!("{} ({} failed)", st.tool_calls, st.tool_errors);
    let by_tool: Vec<String> = st
        .tool_breakdown()
        .iter()
        .map(|(name, n)| format!("{name} {n}"))
        .collect();
    if !by_tool.is_empty() {
        calls.push_str(" · ");
        calls.push_str(&by_tool.join(", "));
    }
    lines.push(row("Tool calls", calls));
    lines.push(Line::default());
    lines.push(head(
        "Prompt burn by source (cached / total, in request order)",
    ));
    let total: f64 = st.burn.iter().map(|b| b.total).sum();
    if total <= 0.0 {
        lines.push(Line::from(Span::styled("  No requests yet.", dim())));
        return lines;
    }
    for (label, b) in SECTIONS.iter().zip(&st.burn) {
        let share = b.total / total;
        let bar = "█".repeat((share * 20.0).round() as usize);
        lines.push(Line::from(vec![
            Span::styled(format!("  {label:<20}"), Style::new().fg(Color::Cyan)),
            Span::raw(format!(
                "{:>6} / {:<6} {:>5.1}% ",
                tok(b.cached.round() as u64),
                tok(b.total.round() as u64),
                share * 100.0
            )),
            Span::styled(bar, dim()),
        ]));
    }
    lines
}

fn help_lines(state: &AppState) -> Vec<Line<'static>> {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let head = |s: &str| {
        Line::from(Span::styled(
            s.to_string(),
            Style::new().add_modifier(Modifier::BOLD),
        ))
    };
    lines.push(head("Commands"));
    for c in &COMMANDS {
        let also: String = c.aliases.iter().map(|a| format!(" (also /{a})")).collect();
        lines.push(Line::from(vec![
            Span::styled(format!("  /{:<8}", c.name), Style::new().fg(Color::Cyan)),
            Span::raw(format!("{}{also}", c.description)),
        ]));
    }
    lines.push(Line::default());
    lines.push(head("Keys"));
    for (k, d) in [
        ("Enter", "send"),
        ("Alt+Enter / Shift+Enter", "newline"),
        ("Up / Down", "input history (on first / last line)"),
        ("Esc", "close the overlay or cancel the turn"),
        ("Tab", "complete a slash command or its value"),
        ("/skill:<name> [text]", "activate a skill, then send text"),
        ("//text", "send a message that starts with /"),
    ]
    .into_iter()
    .map(|(k, d)| (k.to_string(), d))
    .chain(state.keymap.help())
    {
        lines.push(Line::from(vec![
            Span::styled(format!("  {k:<38}"), Style::new().fg(Color::Cyan)),
            Span::raw(d),
        ]));
    }
    lines
}

/// Box width for the overlays in a `width`-column terminal.
fn box_width(width: u16, preferred: u16, min: u16) -> u16 {
    preferred.min(width.saturating_sub(4)).max(min).min(width)
}

/// Rows the open overlay wants, before the terminal's height limits it.
fn want_overlay(state: &AppState, width: u16) -> u16 {
    let boxed = |lines: usize| (lines as u16 + 2).clamp(5, MAX_BOX_ROWS);
    match &state.overlay {
        Overlay::None => 0,
        Overlay::Models(_) => 18,
        Overlay::Tools { specs, .. } => boxed(tools_lines(specs).len()),
        Overlay::Skills { .. } => boxed(skills_lines(&state.skills).len()),
        Overlay::Help { .. } => boxed(help_lines(state).len()),
        Overlay::Stats { .. } => boxed(stats_lines(state).len()),
        Overlay::Approval(_) => 8,
        Overlay::Login(m) => boxed(login_body(m, modal_inner(width)).lines.len()),
        Overlay::Logout(m) => boxed(logout_body(m, modal_inner(width)).lines.len()),
        Overlay::Mcp(m) => boxed(mcp_body(m, modal_inner(width)).lines.len()),
    }
}

fn modal_inner(width: u16) -> usize {
    box_width(width, 74, 30).saturating_sub(2) as usize
}

/// Draw the open overlay into its reserved rows, horizontally centered.
fn draw_overlay(f: &mut Frame, state: &mut AppState, room: Rect, cursor: &mut Option<Position>) {
    if room.height == 0 {
        return;
    }
    let help = matches!(state.overlay, Overlay::Help { .. }).then(|| help_lines(state));
    let stats = matches!(state.overlay, Overlay::Stats { .. }).then(|| stats_lines(state));
    match &mut state.overlay {
        Overlay::None => {}
        Overlay::Models(picker) => draw_model_picker(f, picker, room, cursor),
        Overlay::Tools { specs, scroll } => {
            let lines = tools_lines(specs);
            let rows = draw_scroll_box(f, room, " Tools ", lines, scroll, " Esc close ");
            state.view.overlay_rows = rows;
        }
        Overlay::Skills { scroll } => {
            let lines = skills_lines(&state.skills);
            let rows = draw_scroll_box(f, room, " Skills ", lines, scroll, " Esc close ");
            state.view.overlay_rows = rows;
        }
        Overlay::Stats { scroll } => {
            let lines = stats.unwrap_or_default();
            let rows = draw_scroll_box(f, room, " Nerd Stats ", lines, scroll, " Esc close ");
            state.view.overlay_rows = rows;
        }
        Overlay::Help { scroll } => {
            let lines = help.unwrap_or_default();
            let rows = draw_scroll_box(f, room, " Help ", lines, scroll, " Esc close ");
            state.view.overlay_rows = rows;
        }
        Overlay::Approval(a) => {
            let area = centered(room, box_width(room.width, 64, 0), room.height);
            f.render_widget(Clear, area);
            let block = Block::bordered()
                .border_type(BorderType::Rounded)
                .border_style(Style::new().fg(Color::Yellow))
                .title(Span::styled(
                    " Approval required ",
                    Style::new().fg(Color::Yellow),
                ));
            let inner = block.inner(area);
            f.render_widget(block, area);
            let mut lines = vec![Line::from(Span::styled(
                format!("Tool call {}", a.id),
                dim(),
            ))];
            lines.extend(wrap(
                vec![Span::raw(a.action.clone())],
                inner.width as usize,
                &[],
                &[],
            ));
            lines.push(Line::default());
            lines.push(Line::from(vec![
                Span::styled("[y] allow", Style::new().fg(Color::Green)),
                Span::raw("   "),
                Span::styled("[n] deny", Style::new().fg(Color::Red)),
            ]));
            f.render_widget(Paragraph::new(lines), inner);
        }
        Overlay::Login(m) => draw_modal(f, room, " Login ", |w| login_body(m, w), cursor),
        Overlay::Logout(m) => draw_modal(f, room, " Logout ", |w| logout_body(m, w), cursor),
        Overlay::Mcp(m) => draw_modal(f, room, " MCP servers ", |w| mcp_body(m, w), cursor),
    }
}

/// A bordered, vertically scrolling list; returns the rows it shows content in.
fn draw_scroll_box(
    f: &mut Frame,
    room: Rect,
    title: &str,
    lines: Vec<Line<'static>>,
    scroll: &mut usize,
    hint: &str,
) -> usize {
    let area = centered(room, box_width(room.width, 78, 20), room.height);
    f.render_widget(Clear, area);
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(Style::new().fg(Color::Cyan))
        .title(title.to_string())
        .title_bottom(Line::from(Span::styled(hint.to_string(), dim())).right_aligned());
    let inner = block.inner(area);
    f.render_widget(block, area);
    let max_scroll = lines.len().saturating_sub(inner.height as usize);
    *scroll = (*scroll).min(max_scroll);
    let shown: Vec<Line<'static>> = lines
        .into_iter()
        .skip(*scroll)
        .take(inner.height as usize)
        .collect();
    f.render_widget(Paragraph::new(shown), inner);
    inner.height as usize
}

fn draw_model_picker(
    f: &mut Frame,
    picker: &ModelPicker,
    room: Rect,
    cursor: &mut Option<Position>,
) {
    let area = centered(room, box_width(room.width, 74, 30), room.height);
    f.render_widget(Clear, area);
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(Style::new().fg(Color::Cyan))
        .title(" Select model ")
        .title_bottom(
            Line::from(Span::styled(" ↑↓ move · Enter select · Esc cancel ", dim()))
                .right_aligned(),
        );
    let inner = block.inner(area);
    f.render_widget(block, area);
    if inner.height < 3 {
        return;
    }

    // Query line + cursor.
    let prompt = "> ";
    f.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(prompt, Style::new().fg(Color::Cyan)),
            Span::raw(picker.query.clone()),
        ])),
        Rect::new(inner.x, inner.y, inner.width, 1),
    );
    *cursor = Some(Position::new(
        inner.x + (prompt.width() + picker.query.width()) as u16,
        inner.y,
    ));
    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            "─".repeat(inner.width as usize),
            dim(),
        ))),
        Rect::new(inner.x, inner.y + 1, inner.width, 1),
    );

    let list = Rect::new(inner.x, inner.y + 2, inner.width, inner.height - 2);
    let rows = list.height as usize;
    if let Some(err) = &picker.error {
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format!("Could not list models: {err}"),
                Style::new().fg(Color::Red),
            ))),
            list,
        );
        return;
    }
    let Some(models) = &picker.models else {
        f.render_widget(
            Paragraph::new(Line::from(Span::styled("Loading models…", dim()))),
            list,
        );
        return;
    };
    let matches = picker.matches();
    if matches.is_empty() {
        f.render_widget(
            Paragraph::new(Line::from(Span::styled("No matching models", dim()))),
            list,
        );
        return;
    }
    let selected = picker.selected.min(matches.len() - 1);
    let first = selected.saturating_sub(rows.saturating_sub(1));
    let hl = Style::new().fg(Color::Yellow).add_modifier(Modifier::BOLD);
    let label = |m: &mot_core::ModelInfo| m.model_ref().to_string();
    let id_w = models
        .iter()
        .map(|m| label(m).width())
        .max()
        .unwrap_or(10)
        .min(32);
    let name_w = models
        .iter()
        .map(|m| m.display_name.width())
        .max()
        .unwrap_or(10)
        .min(28);
    let lines: Vec<Line<'static>> = matches
        .iter()
        .enumerate()
        .skip(first)
        .take(rows)
        .map(|(i, (idx, m))| {
            let model = &models[*idx];
            let id = label(model);
            let id_len = id.chars().count();
            let mark = if Some(model.model_ref()) == picker.current {
                "✓ "
            } else {
                "  "
            };
            let mut spans = vec![Span::styled(mark, Style::new().fg(Color::Green))];
            spans.extend(highlight(&id, &m.indices, 0, Style::default(), hl));
            spans.push(Span::raw(" ".repeat((id_w + 2).saturating_sub(id.width()))));
            spans.extend(highlight(
                &model.display_name,
                &m.indices,
                id_len + 1,
                dim(),
                hl,
            ));
            spans.push(Span::raw(
                " ".repeat((name_w + 2).saturating_sub(model.display_name.width())),
            ));
            if let Some(ctx) = model.context_window {
                spans.push(Span::styled(format_tokens(ctx), dim()));
            }
            let line = Line::from(spans);
            if i == selected {
                line.style(Style::new().bg(SELECTED_BG))
            } else {
                line
            }
        })
        .collect();
    f.render_widget(Paragraph::new(lines), list);
}

// ---- login / logout modals -------------------------------------------------

fn red() -> Style {
    Style::new().fg(Color::Red)
}

/// The last `max` display columns of `s`.
fn tail_fit(s: &str, max: usize) -> String {
    let mut width = 0;
    let mut start = s.len();
    for (i, c) in s.char_indices().rev() {
        let w = c.width().unwrap_or(0);
        if width + w > max {
            break;
        }
        width += w;
        start = i;
    }
    s[start..].to_string()
}

fn list_row(label: &str, selected: bool) -> Line<'static> {
    let line = Line::from(vec![
        Span::styled(
            if selected { "› " } else { "  " },
            Style::new().fg(Color::Cyan),
        ),
        Span::raw(label.to_string()),
    ]);
    if selected {
        line.style(Style::new().bg(SELECTED_BG))
    } else {
        line
    }
}

fn error_lines(error: &Option<String>, width: usize) -> Vec<Line<'static>> {
    let Some(e) = error else { return Vec::new() };
    let mut lines = vec![Line::default()];
    lines.extend(wrap(vec![Span::styled(e.clone(), red())], width, &[], &[]));
    lines
}

/// A `> ` prompt followed by the tail of `text`; returns the line and the
/// cursor column.
fn input_row(text: &str, width: usize) -> (Line<'static>, usize) {
    let prompt = "> ";
    let shown = tail_fit(text, width.saturating_sub(prompt.width() + 1));
    let col = prompt.width() + shown.width();
    (
        Line::from(vec![
            Span::styled(prompt, Style::new().fg(Color::Cyan)),
            Span::raw(shown),
        ]),
        col,
    )
}

/// What a modal shows: body rows, the cursor `(col, row)` within them, and
/// the key hint for the bottom border.
struct ModalBody {
    lines: Vec<Line<'static>>,
    cursor: Option<(usize, usize)>,
    hint: &'static str,
}

/// How a provider row says whether it is signed in.
fn login_state(e: &AuthEntry) -> &'static str {
    match e.source {
        AuthSource::Keyring(CredentialKind::OAuth) => "Signed in with OAuth",
        AuthSource::Keyring(CredentialKind::ApiKey) => "Signed in with an API key",
        AuthSource::Env => "Using an environment variable",
        AuthSource::None => "Not signed in",
    }
}

fn login_body(m: &LoginModal, width: usize) -> ModalBody {
    let kind_label = m.kind.as_ref().map_or("", |k| k.label.as_str());
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut cursor = None;
    let hint = match &m.step {
        LoginStep::Provider { selected } => {
            lines.push(Line::from(Span::styled("Sign in to", dim())));
            lines.push(Line::default());
            let name_width = m
                .providers
                .iter()
                .map(|e| e.provider.len())
                .max()
                .unwrap_or(0)
                + 2;
            let kind_width = m
                .providers
                .iter()
                .map(|e| m.kind_label(&e.kind).width())
                .max()
                .unwrap_or(0);
            for (i, e) in m.providers.iter().enumerate() {
                let name = format!("{:<name_width$}", format!("[{}]", e.provider));
                let kind = format!("{:<kind_width$}", m.kind_label(&e.kind));
                lines.push(list_row(
                    &format!("{name}  {kind}  {}", login_state(e)),
                    *selected == i,
                ));
            }
            if m.rows() > m.providers.len() {
                lines.push(list_row(
                    "Add another provider...",
                    *selected == m.add_row(),
                ));
            }
            if m.providers.iter().any(|e| e.source != AuthSource::None) {
                lines.push(Line::default());
                lines.push(Line::from(Span::styled(
                    "Pick a signed-in provider to sign in again.",
                    dim(),
                )));
            }
            " ↑↓ move · Enter select · Esc cancel "
        }
        LoginStep::Kind { selected } => {
            if m.providers.is_empty() {
                lines.push(Line::from(Span::styled(
                    "No providers are configured yet. Let's add one.",
                    dim(),
                )));
                lines.push(Line::default());
            }
            lines.push(Line::from(Span::styled("Provider type", dim())));
            lines.push(Line::default());
            for (i, k) in m.kinds.iter().enumerate() {
                lines.push(list_row(&k.label, *selected == i));
            }
            " ↑↓ move · Enter select · Esc back "
        }
        LoginStep::BaseUrl { input } => {
            lines.push(Line::from(Span::styled(
                format!("Base URL of the {kind_label} server"),
                dim(),
            )));
            lines.push(Line::default());
            let (row, col) = input_row(input, width);
            cursor = Some((col, lines.len()));
            if input.is_empty() {
                let mut spans = row.spans;
                spans.push(Span::styled("http://localhost:11434/v1", dim()));
                lines.push(Line::from(spans));
            } else {
                lines.push(row);
            }
            lines.push(Line::default());
            lines.push(Line::from(Span::styled(
                "For example Ollama, vLLM, LM Studio or OpenRouter.",
                dim(),
            )));
            " Enter continue · Ctrl+U clear · Esc back "
        }
        LoginStep::KeyNeeded { selected } => {
            lines.push(Line::from(Span::styled(
                format!("Does [{}] need an API key?", m.provider),
                dim(),
            )));
            lines.push(Line::default());
            lines.push(list_row("Yes, enter a key", *selected == 0));
            lines.push(list_row("No, it is open (local servers)", *selected == 1));
            " ↑↓ move · Enter select · Esc back "
        }
        LoginStep::Adding => {
            lines.push(Line::from(Span::styled("Adding…", dim())));
            " Esc cancel "
        }
        LoginStep::Name { input } => {
            if m.providers.is_empty() {
                lines.push(Line::from(Span::styled(
                    "No providers are configured yet. Let's add one.",
                    dim(),
                )));
                lines.push(Line::default());
            }
            let default = m.default_name();
            lines.push(Line::from(Span::styled(
                format!("Name for this {kind_label} provider"),
                dim(),
            )));
            lines.push(Line::default());
            let (row, col) = input_row(input, width);
            cursor = Some((col, lines.len()));
            if input.is_empty() {
                // The default, as a placeholder after the prompt.
                let mut spans = row.spans;
                spans.push(Span::styled(default, dim()));
                lines.push(Line::from(spans));
            } else {
                lines.push(row);
            }
            " Enter continue · Ctrl+U clear · Esc back "
        }
        LoginStep::Method { selected } => {
            lines.push(Line::from(Span::styled(
                format!("Signing in to [{}] ({kind_label})", m.provider),
                dim(),
            )));
            if let Some(e) = m.existing().filter(|e| e.source != AuthSource::None) {
                lines.push(Line::from(Span::styled(
                    format!("{}. This replaces it.", login_state(e)),
                    dim(),
                )));
            }
            lines.push(Line::default());
            let oauth = m
                .kind
                .as_ref()
                .map_or("Browser login", |k| k.oauth_label.as_str());
            lines.push(list_row(&format!("{oauth} (Browser)"), *selected == 0));
            lines.push(list_row("API Key", *selected == 1));
            " ↑↓ move · Enter select · Esc back "
        }
        LoginStep::ApiKey { key } => {
            lines.push(Line::from(Span::styled(
                format!("API key for [{}] ({kind_label})", m.provider),
                dim(),
            )));
            lines.push(Line::default());
            let (row, col) = input_row(&login::masked(key), width);
            cursor = Some((col, lines.len()));
            lines.push(row);
            lines.push(Line::default());
            lines.push(Line::from(Span::styled(
                "Type or paste the key. It is never shown.",
                dim(),
            )));
            " Enter save · Ctrl+U clear · Esc back "
        }
        LoginStep::Starting => {
            lines.push(Line::from(Span::styled("Starting…", dim())));
            " Esc cancel "
        }
        LoginStep::Code { start, input } => {
            lines.extend(wrap(
                vec![Span::raw(
                    "Your browser was opened. If it was not, copy this URL and open it:",
                )],
                width,
                &[],
                &[],
            ));
            lines.push(Line::default());
            for part in hard_wrap(&start.auth_url, width) {
                lines.push(Line::from(Span::styled(part, Style::new().fg(Color::Cyan))));
            }
            lines.push(Line::default());
            let ask = if start.listening {
                "Waiting for the browser. If it runs on another machine, paste the URL it was redirected to:"
            } else {
                "After authorizing, paste the code (CODE#STATE):"
            };
            lines.extend(wrap(vec![Span::styled(ask, dim())], width, &[], &[]));
            let (row, col) = input_row(input, width);
            cursor = Some((col, lines.len()));
            lines.push(row);
            " Enter sign in · Ctrl+U clear · Esc back "
        }
        LoginStep::Saving => {
            lines.push(Line::from(Span::styled("Saving…", dim())));
            " Esc cancel "
        }
        LoginStep::SigningIn { .. } => {
            lines.push(Line::from(Span::styled("Signing in…", dim())));
            " Esc cancel "
        }
    };
    lines.extend(error_lines(&m.error, width));
    ModalBody {
        lines,
        cursor,
        hint,
    }
}

fn logout_body(m: &LogoutModal, width: usize) -> ModalBody {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut hint = " Esc close ";
    if let Some(provider) = &m.removing {
        lines.push(Line::from(Span::styled(
            format!("Removing {provider}…"),
            dim(),
        )));
        hint = " Esc cancel ";
    } else if m.entries.is_none() {
        lines.push(Line::from(Span::styled("Loading…", dim())));
    } else {
        let removable = m.removable();
        if removable.is_empty() {
            lines.push(Line::from(Span::styled("No stored credentials.", dim())));
        } else {
            lines.push(Line::from(Span::styled(
                "Select a credential to remove",
                dim(),
            )));
            lines.push(Line::default());
            for (i, e) in removable.iter().enumerate() {
                lines.push(list_row(
                    &format!("{} — {}", e.provider, e.badge()),
                    m.selected == i,
                ));
            }
            hint = " ↑↓ move · Enter remove · Esc close ";
        }
        let external = m.external();
        if !external.is_empty() {
            lines.push(Line::default());
            lines.push(Line::from(Span::styled("Not removable here:", dim())));
            for e in external {
                lines.push(Line::from(Span::styled(
                    format!("  {} — env (unset the variable)", e.provider),
                    dim(),
                )));
            }
        }
    }
    lines.extend(error_lines(&m.error, width));
    ModalBody {
        lines,
        cursor: None,
        hint,
    }
}

fn mcp_body(m: &McpModal, width: usize) -> ModalBody {
    use crate::McpStatus;
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut cursor = None;
    let mut hint = " Esc close ";
    if let McpStep::Secret {
        server,
        env,
        secret,
    } = &m.step
    {
        lines.push(Line::from(Span::styled(
            format!("New secret for {server} ({env})"),
            dim(),
        )));
        lines.push(Line::default());
        let (row, col) = input_row(&login::masked(secret), width);
        cursor = Some((col, lines.len()));
        lines.push(row);
        lines.push(Line::default());
        lines.push(Line::from(Span::styled(
            "Stored in the OS keyring; never shown.",
            dim(),
        )));
        hint = " Enter save · Ctrl+U clear · Esc back ";
    } else if let McpStep::Redirect { server, input } = &m.step {
        lines.extend(wrap(
            vec![Span::raw(format!(
                "Signing in to {server}. If the sign-in does not finish by itself, paste \
                 the URL your browser was redirected to (or just its code=… part):"
            ))],
            width,
            &[],
            &[],
        ));
        lines.push(Line::default());
        let (row, col) = input_row(input.expose(), width);
        cursor = Some((col, lines.len()));
        lines.push(row);
        hint = " Enter send · Ctrl+U clear · Esc back ";
    } else if let Some(entries) = &m.entries {
        if entries.is_empty() {
            lines.extend(wrap(
                vec![Span::styled(
                    "No MCP servers configured. Add them to mcp.toml next to config.toml.",
                    dim(),
                )],
                width,
                &[],
                &[],
            ));
        }
        for (i, e) in entries.iter().enumerate() {
            let (label, color) = match &e.status {
                McpStatus::Connected => (format!("connected, {} tools", e.tools), Color::Green),
                McpStatus::Connecting => ("connecting…".to_string(), Color::Yellow),
                McpStatus::Disabled => ("disabled".to_string(), Color::DarkGray),
                McpStatus::NeedsAuth => ("needs authentication".to_string(), Color::Yellow),
                McpStatus::Authorizing(_) => ("waiting for sign-in…".to_string(), Color::Yellow),
                McpStatus::Failed(_) => ("failed".to_string(), Color::Red),
            };
            let mut line = list_row(&e.name, m.selected == i);
            line.spans
                .push(Span::styled(format!("  {label}"), Style::new().fg(color)));
            lines.push(line);
        }
        if let Some(e) = entries.get(m.selected) {
            lines.push(Line::default());
            lines.extend(wrap(
                vec![Span::styled(e.command.clone(), dim())],
                width,
                &[],
                &[],
            ));
            if let McpStatus::Failed(msg) = &e.status {
                lines.extend(wrap(
                    vec![Span::styled(msg.clone(), red())],
                    width,
                    &[],
                    &[],
                ));
            }
            if let McpStatus::Authorizing(url) = &e.status {
                lines.push(Line::default());
                lines.extend(wrap(
                    vec![Span::raw(
                        "Your browser was opened. If it was not, open this URL to sign in:",
                    )],
                    width,
                    &[],
                    &[],
                ));
                lines.push(Line::default());
                for part in hard_wrap(url, width) {
                    lines.push(Line::from(Span::styled(part, Style::new().fg(Color::Cyan))));
                }
            }
        }
        if let Some(name) = &m.busy {
            lines.push(Line::default());
            lines.push(Line::from(Span::styled(
                format!("Working on {name}…"),
                dim(),
            )));
        } else if entries
            .get(m.selected)
            .is_some_and(|e| matches!(e.status, McpStatus::Authorizing(_)))
        {
            hint = " p paste redirect · Enter cancel · Esc close ";
        } else if !entries.is_empty() {
            hint = " ↑↓ move · Enter enable/disable · r reconnect · a sign in · Esc close ";
        }
    } else {
        lines.push(Line::from(Span::styled("Loading…", dim())));
    }
    lines.extend(error_lines(&m.error, width));
    ModalBody {
        lines,
        cursor,
        hint,
    }
}

fn draw_modal(
    f: &mut Frame,
    room: Rect,
    title: &'static str,
    body: impl FnOnce(usize) -> ModalBody,
    cursor: &mut Option<Position>,
) {
    let w = box_width(room.width, 74, 30);
    let body = body(w.saturating_sub(2) as usize);
    let area = centered(room, w, room.height);
    f.render_widget(Clear, area);
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(Style::new().fg(Color::Cyan))
        .title(title)
        .title_bottom(Line::from(Span::styled(body.hint, dim())).right_aligned());
    let inner = block.inner(area);
    f.render_widget(block, area);
    f.render_widget(Paragraph::new(body.lines), inner);
    if let Some((col, row)) = body.cursor
        && (row as u16) < inner.height
    {
        *cursor = Some(Position::new(
            inner.x + (col as u16).min(inner.width.saturating_sub(1)),
            inner.y + row as u16,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AuthSource;
    use crate::TuiConfig;
    use crate::transcript::SPINNER;
    use crate::{AuthEntry, CredentialKind};
    use mot_core::AgentEvent;
    use std::path::PathBuf;

    #[test]
    fn stats_show_totals_cached_prefix_and_tool_counts() {
        let mut s = state();
        s.stats.window = Some((s.model.clone().unwrap(), 200_000));
        s.apply(AgentEvent::TurnStarted {
            turn: 1,
            context: mot_core::ContextSizes {
                tools: 4000,
                conversation: 4000,
                ..Default::default()
            },
        });
        s.apply(AgentEvent::RequestSent {
            harness: std::time::Duration::from_millis(7),
        });
        s.apply(AgentEvent::TokenDelta("x".into()));
        for (id, name) in [("1", "read"), ("2", "read"), ("3", "bash")] {
            s.apply(AgentEvent::ToolCallStarted {
                id: id.into(),
                name: name.into(),
                input: serde_json::json!({}),
            });
            s.apply(AgentEvent::ToolCallFinished {
                id: id.into(),
                output: String::new(),
                is_error: false,
            });
        }
        s.apply(AgentEvent::TurnCompleted {
            usage: mot_core::Usage {
                input_tokens: 500,
                output_tokens: 100,
                cache_read_tokens: 1000,
                cache_write_tokens: 500,
            },
        });
        let text: Vec<String> = stats_lines(&s)
            .iter()
            .map(|l| l.spans.iter().map(|sp| sp.content.as_ref()).collect())
            .collect();
        let all = text.join("\n");
        assert!(all.contains("2.1k (2.0k in, 100 out)"), "{all}");
        assert!(all.contains("500 uncached · 1.0k cache read · 500 cache write"));
        assert!(all.contains("2.0k / 200.0k (1.0%)"));
        assert!(all.contains("(harness 7.0ms)"));
        assert!(all.contains("3 (0 failed) · read 2, bash 1"));
        let tools = text
            .iter()
            .position(|l| l.contains("tool definitions"))
            .unwrap();
        assert!(text[tools].contains("1.0k / 1.0k"), "{}", text[tools]);
        assert!(text[tools + 3].contains("conversation") && text[tools + 3].contains("0 / 1.0k"));
    }

    fn state() -> AppState {
        AppState::new(&TuiConfig {
            kinds: Vec::new(),
            model: Some(mot_core::ModelRef::new("anthropic", "claude-sonnet-5-5")),
            session_id: "sess-1".into(),
            cwd: PathBuf::from("/work/mot"),
            history: Vec::new(),
            auth: vec![AuthEntry {
                provider: "anthropic".into(),
                kind: "anthropic".into(),
                source: AuthSource::Keyring(CredentialKind::OAuth),
            }],
            thinking: Default::default(),
            skills: Vec::new(),
        })
    }

    /// Everything the terminal would show for a fresh render: scrollback
    /// lines, then the live area.
    fn screen(state: &mut AppState, w: u16, h: u16) -> Vec<String> {
        state.flushed = 0;
        state.flushed_lines = 0;
        let mut off = Offscreen::default();
        let mut cache = ViewCache::default();
        let frame = off.render(state, &mut cache, w, h, Instant::now(), false);
        let mut out: Vec<String> = frame.scrollback.iter().map(line_text).collect();
        out.extend(rows(frame.buffer));
        out
    }

    /// Only the live area of the next frame (flush progress is kept).
    fn live(state: &mut AppState, w: u16, h: u16) -> Vec<String> {
        let mut off = Offscreen::default();
        let mut cache = ViewCache::default();
        let frame = off.render(state, &mut cache, w, h, Instant::now(), false);
        rows(frame.buffer)
    }

    #[test]
    fn a_retry_shows_a_countdown_until_the_reply_starts() {
        let mut s = state();
        s.busy = true;
        s.apply(AgentEvent::Retrying {
            reason: mot_core::RetryReason::Overloaded(529),
            delay: std::time::Duration::from_secs(600),
            attempt: 2,
            max_attempts: 5,
        });
        let text = screen(&mut s, 80, 24).join("\n");
        assert!(
            text.contains("overloaded (529), retry 2/5 in 600s"),
            "{text}"
        );
        s.apply(AgentEvent::TokenDelta("hi".into()));
        let text = screen(&mut s, 80, 24).join("\n");
        assert!(!text.contains("overloaded"), "{text}");
        assert!(text.contains("working"), "{text}");
    }

    fn line_text(line: &Line<'_>) -> String {
        line.spans.iter().map(|s| s.content.as_ref()).collect()
    }

    fn rows(buf: &Buffer) -> Vec<String> {
        (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol().to_string())
                    .collect::<String>()
                    .trim_end()
                    .to_string()
            })
            .collect()
    }

    fn tool_started(id: &str, name: &str, input: serde_json::Value) -> AgentEvent {
        AgentEvent::ToolCallStarted {
            id: id.into(),
            name: name.into(),
            input,
        }
    }

    #[test]
    fn running_tools_show_a_spinner_and_failed_ones_a_cross() {
        let mut s = state();
        s.apply(tool_started(
            "a",
            "bash",
            serde_json::json!({"command": "sleep 5"}),
        ));
        let out = screen(&mut s, 60, 10);
        let first = out[0].chars().next().unwrap();
        assert!(SPINNER.iter().any(|f| f.starts_with(first)), "{:?}", out[0]);
        assert!(out[0].contains("[bash] sleep 5"));

        s.apply(AgentEvent::ToolCallFinished {
            id: "a".into(),
            output: "[exit code 1]".into(),
            is_error: true,
        });
        let out = screen(&mut s, 60, 10);
        assert!(out[0].starts_with("✗ [bash] sleep 5"), "{:?}", out[0]);
    }

    #[test]
    fn streaming_markdown_renders_in_the_assistant_block() {
        let mut s = state();
        s.apply(AgentEvent::TokenDelta(
            "# Title\nSome `code` here\n```rust\nfn x() {}".into(),
        ));
        let out = screen(&mut s, 60, 12);
        assert_eq!(out[0], "  Title");
        assert_eq!(out[1], "  Some code here");
        assert_eq!(out[2], "    ┌─ rust");
        assert_eq!(out[3], "    │ fn x() {}");
    }

    #[test]
    fn status_bar_shows_model_location_and_context() {
        let mut s = state();
        s.branch = Some("main".into());
        s.stats.latest_in = Some(12_345);
        s.stats.window = s.model.clone().map(|m| (m, 200_000));
        let out = screen(&mut s, 90, 10);
        let bar = out.last().unwrap();
        assert!(bar.contains("anthropic/claude-sonnet-5-5"), "{bar}");
        assert!(bar.contains("mot (main)"), "{bar}");
        assert!(!bar.contains("session"), "{bar}");
        assert!(bar.trim_end().ends_with("12.3k / 200.0k (6.2%)"), "{bar}");
    }

    #[test]
    fn thinking_level_follows_the_model_name_in_the_welcome_header_and_status_bar() {
        let mut s = state();
        s.entries.clear();
        s.thinking = mot_core::ThinkingLevel::Medium;
        let out = screen(&mut s, 90, 14);
        let with_level: Vec<_> = out
            .iter()
            .filter(|l| l.contains("claude-sonnet-5-5 (medium)"))
            .collect();
        assert_eq!(
            with_level.len(),
            2,
            "welcome header and status bar: {out:?}"
        );
    }

    #[test]
    fn slash_popup_appears_above_the_composer_with_matching_commands() {
        let mut s = state();
        s.composer.insert_str("/cl");
        let out = screen(&mut s, 70, 20);
        let line = out
            .iter()
            .find(|l| l.contains("/clear"))
            .expect("popup row");
        assert!(line.contains("Clear the conversation"), "{line}");
        assert!(!out.iter().any(|l| l.contains("/tools")), "filtered out");
    }

    #[test]
    fn thinking_popup_lists_levels_without_a_slash() {
        let mut s = state();
        s.composer.insert_str("/thinking ");
        let out = screen(&mut s, 70, 20);
        assert!(out.iter().any(|l| l.contains("(current)")), "{out:#?}");
        let row = out.iter().find(|l| l.contains("xhigh")).expect("level row");
        assert!(!row.contains('/'), "{row}");
    }

    #[test]
    fn model_picker_lists_models_and_marks_the_active_one() {
        let mut s = state();
        s.composer.insert_str("/model ");
        s.handle_key(crossterm::event::KeyEvent::new(
            crossterm::event::KeyCode::Enter,
            crossterm::event::KeyModifiers::NONE,
        ));
        let loading = screen(&mut s, 90, 30);
        assert!(loading.iter().any(|l| l.contains("Loading models")));

        s.models_loaded(Ok(vec![
            mot_core::ModelInfo {
                id: "claude-haiku-5-5".into(),
                display_name: "Claude Haiku 5.5".into(),
                provider: "anthropic".into(),
                context_window: Some(1_000_000),
                max_output_tokens: None,
            },
            mot_core::ModelInfo {
                id: "claude-sonnet-5-5".into(),
                display_name: "Claude Sonnet 5.5".into(),
                provider: "anthropic".into(),
                context_window: Some(200_000),
                max_output_tokens: None,
            },
        ]));
        let out = screen(&mut s, 90, 30);
        assert!(out.iter().any(|l| l.contains("Select model")));
        let active = out
            .iter()
            .find(|l| l.contains("✓ anthropic/claude-sonnet-5-5"))
            .expect("active marked");
        assert!(
            active.contains("Claude Sonnet 5.5") && active.contains("200.0k"),
            "{active}"
        );
        assert!(
            out.iter()
                .any(|l| l.contains("  anthropic/claude-haiku-5-5"))
        );
    }

    #[test]
    fn empty_transcript_shows_the_header_and_a_welcome_hint() {
        let mut s = state();
        let out = screen(&mut s, 80, 20);
        let version = format!("mot v{}", env!("CARGO_PKG_VERSION"));
        assert!(out.iter().any(|l| l.contains(&version)), "{out:?}");
        assert!(
            out.iter()
                .any(|l| l.contains('█') && l.contains("claude-sonnet-5-5")),
            "{out:?}"
        );
        assert!(out.iter().any(|l| l.contains("/ opens commands")));
    }

    #[test]
    fn project_context_keeps_the_header_and_adds_a_line_to_the_welcome() {
        let mut s = AppState::new(&TuiConfig {
            kinds: Vec::new(),
            model: Some(mot_core::ModelRef::new("anthropic", "claude-sonnet-5-5")),
            session_id: "sess-1".into(),
            cwd: PathBuf::from("/work/mot"),
            history: vec![mot_core::Message::project_context("rules")],
            auth: vec![auth_entry(
                "anthropic",
                AuthSource::Keyring(CredentialKind::OAuth),
            )],
            thinking: Default::default(),
            skills: Vec::new(),
        });
        let out = screen(&mut s, 80, 20);
        let version = format!("mot v{}", env!("CARGO_PKG_VERSION"));
        assert!(out.iter().any(|l| l.contains(&version)), "{out:?}");
        assert!(out.iter().any(|l| l.contains("/ opens commands")));
        assert!(
            out.iter()
                .any(|l| l.contains("Loaded project instructions"))
        );
    }

    fn row_text(row: &str) -> String {
        row.chars().filter(|c| !c.is_whitespace()).collect()
    }

    fn state_with_auth(auth: Vec<AuthEntry>) -> AppState {
        AppState::new(&TuiConfig {
            kinds: vec![
                crate::ProviderKind {
                    id: "anthropic".into(),
                    label: "Anthropic".into(),
                    oauth: true,
                    oauth_label: "Claude Pro/Max account".into(),
                    base_url: false,
                },
                crate::ProviderKind {
                    id: "keyed".into(),
                    label: "Keyed".into(),
                    oauth: false,
                    oauth_label: "Claude Pro/Max account".into(),
                    base_url: false,
                },
            ],
            model: Some(mot_core::ModelRef::new("anthropic", "claude-sonnet-5-5")),
            session_id: "sess-1".into(),
            cwd: PathBuf::from("/work/mot"),
            history: Vec::new(),
            auth,
            thinking: Default::default(),
            skills: Vec::new(),
        })
    }

    fn auth_entry(provider: &str, source: AuthSource) -> AuthEntry {
        AuthEntry {
            provider: provider.into(),
            kind: "anthropic".into(),
            source,
        }
    }

    fn press(s: &mut AppState, code: crossterm::event::KeyCode) {
        s.handle_key(crossterm::event::KeyEvent::new(
            code,
            crossterm::event::KeyModifiers::NONE,
        ));
    }

    #[test]
    fn status_bar_shows_the_auth_badge_next_to_the_model() {
        let cases = [
            (AuthSource::Keyring(CredentialKind::OAuth), "oauth"),
            (AuthSource::Keyring(CredentialKind::ApiKey), "api-key"),
            (AuthSource::Env, "env"),
            (AuthSource::None, "no-auth"),
        ];
        for (source, badge) in cases {
            let mut s = state_with_auth(vec![auth_entry("anthropic", source)]);
            let out = screen(&mut s, 100, 10);
            let bar = out.last().unwrap();
            assert!(
                bar.contains(&format!("claude-sonnet-5-5 (off) {badge} │")),
                "{bar}"
            );
        }
        // No entry for the active provider.
        let mut s = state_with_auth(vec![auth_entry("my-gateway", AuthSource::Env)]);
        let out = screen(&mut s, 100, 10);
        assert!(
            out.last()
                .unwrap()
                .contains("claude-sonnet-5-5 (off) no-auth │")
        );
    }

    #[test]
    fn narrow_status_bar_drops_the_badge_before_anything_else() {
        let mut s = state();
        s.branch = Some("main".into());
        s.stats.latest_in = Some(12_345);
        s.stats.window = s.model.clone().map(|m| (m, 200_000));
        let wide = screen(&mut s, 100, 10);
        assert!(
            wide.last()
                .unwrap()
                .contains("anthropic/claude-sonnet-5-5 (off) oauth")
        );

        let narrow = screen(&mut s, 70, 10);
        let bar = narrow.last().unwrap();
        assert!(bar.contains("claude-sonnet-5-5"), "{bar}");
        assert!(!bar.contains("oauth"), "{bar}");
        assert!(bar.contains("mot (main)"), "{bar}");
    }

    #[test]
    fn login_modal_lists_providers_with_kind_and_state_and_never_shows_the_key() {
        let mut s = state_with_auth(vec![
            auth_entry("anthropic", AuthSource::Keyring(CredentialKind::OAuth)),
            auth_entry("work", AuthSource::None),
        ]);
        s.composer.insert_str("/login ");
        press(&mut s, crossterm::event::KeyCode::Enter);
        let list = screen(&mut s, 90, 30);
        assert!(list.iter().any(|l| l.contains("Login")), "{list:?}");
        assert!(
            list.iter().any(|l| l.contains("[anthropic]")
                && l.contains("Anthropic")
                && l.contains("Signed in with OAuth")),
            "{list:?}"
        );
        assert!(
            list.iter()
                .any(|l| l.contains("[work]") && l.contains("Not signed in")),
            "{list:?}"
        );
        assert!(list.iter().any(|l| l.contains("Add another provider...")));

        press(&mut s, crossterm::event::KeyCode::Up); // Add another provider...
        press(&mut s, crossterm::event::KeyCode::Enter);
        press(&mut s, crossterm::event::KeyCode::Down); // Keyed
        press(&mut s, crossterm::event::KeyCode::Enter);
        let name = screen(&mut s, 90, 30);
        assert!(
            name.iter().any(|l| l.contains("> keyed")),
            "the default name is shown: {name:?}"
        );
        for c in "my-gateway".chars() {
            press(&mut s, crossterm::event::KeyCode::Char(c));
        }
        press(&mut s, crossterm::event::KeyCode::Enter); // straight to the key
        for c in "sk-hunter2".chars() {
            press(&mut s, crossterm::event::KeyCode::Char(c));
        }
        let out = screen(&mut s, 90, 30);
        assert!(
            out.iter().any(|l| l.contains("[my-gateway] (Keyed)")),
            "{out:?}"
        );
        assert!(out.iter().any(|l| l.contains("> ••••••••••")), "{out:?}");
        let all = out.join("\n");
        assert!(!all.contains("hunter2") && !all.contains("sk-h"), "{all}");
    }

    #[test]
    fn signing_in_again_says_what_will_be_replaced() {
        let mut s = state_with_auth(vec![auth_entry(
            "work",
            AuthSource::Keyring(CredentialKind::ApiKey),
        )]);
        s.composer.insert_str("/login ");
        press(&mut s, crossterm::event::KeyCode::Enter);
        press(&mut s, crossterm::event::KeyCode::Enter);
        let out = screen(&mut s, 90, 30);
        assert!(
            out.iter()
                .any(|l| l.contains("Signed in with an API key. This replaces it.")),
            "{out:?}"
        );
    }

    #[test]
    fn with_no_provider_login_opens_on_the_kind_step_with_a_welcome() {
        let mut s = state_with_auth(Vec::new());
        s.composer.insert_str("/login ");
        press(&mut s, crossterm::event::KeyCode::Enter);
        let out = screen(&mut s, 90, 30);
        assert!(
            out.iter()
                .any(|l| l.contains("No providers are configured yet")),
            "{out:?}"
        );
        assert!(out.iter().any(|l| l.contains("Provider type")), "{out:?}");
        assert!(out.iter().any(|l| l.contains("Anthropic")), "{out:?}");
    }

    #[test]
    fn mcp_modal_shows_the_whole_sign_in_url_across_wrapped_rows() {
        use crate::mcp::McpReply;
        let mut s = state_with_auth(Vec::new());
        s.composer.insert_str("/mcp");
        let effects = s.handle_key(crossterm::event::KeyEvent::new(
            crossterm::event::KeyCode::Enter,
            crossterm::event::KeyModifiers::NONE,
        ));
        let [crate::state::Effect::McpList { req }] = effects[..] else {
            panic!("{effects:?}")
        };
        let url = format!("https://as.example/authorize?state=1&{}", "a".repeat(150));
        s.mcp_reply(
            req,
            McpReply::List(vec![crate::McpEntry {
                name: "linear".into(),
                status: crate::McpStatus::Authorizing(url.clone()),
                tools: 0,
                command: "https://mcp.example/mcp".into(),
                auth_env: None,
                oauth: true,
            }]),
        );
        let out = screen(&mut s, 60, 30);
        assert!(
            out.iter().any(|l| l.contains("waiting for sign-in")),
            "{out:?}"
        );
        let joined: String = out
            .iter()
            .filter(|l| l.contains("https://as") || l.contains("aaaa"))
            .map(|l| row_text(l.trim_matches(|c| c == '│' || c == ' ')))
            .collect();
        assert!(joined.contains(&url), "{out:?}");
        assert!(out.iter().all(|l| l.chars().count() <= 60));
    }

    #[test]
    fn oauth_code_step_wraps_the_url_and_truncates_the_pasted_code_to_its_tail() {
        let mut s = state_with_auth(vec![auth_entry("anthropic", AuthSource::None)]);
        s.composer.insert_str("/login ");
        press(&mut s, crossterm::event::KeyCode::Enter);
        press(&mut s, crossterm::event::KeyCode::Enter); // [anthropic]
        press(&mut s, crossterm::event::KeyCode::Enter); // OAuth
        let starting = screen(&mut s, 60, 30);
        assert!(starting.iter().any(|l| l.contains("Starting…")));

        let url = format!("https://claude.example/authorize?{}", "a".repeat(100));
        s.auth_reply(
            1,
            crate::login::AuthReply::Oauth(Ok(crate::OAuthStart {
                auth_url: url.clone(),
                listening: false,
                state: "s".into(),
            })),
        );
        s.handle_paste(&format!("{}TAIL#state", "c".repeat(100)));
        let out = screen(&mut s, 60, 30);
        // The URL is reconstructed from its wrapped rows, none wider than the modal.
        let joined: String = out
            .iter()
            .filter(|l| l.contains("https://") || l.contains("aaaa"))
            .map(|l| row_text(l.trim_matches(|c| c == '│' || c == ' ')))
            .collect();
        assert!(joined.contains(&url.replace(' ', "")), "{out:?}");
        assert!(out.iter().all(|l| l.chars().count() <= 60));
        assert!(
            out.iter().any(|l| l.contains("browser was opened")),
            "{out:?}"
        );
        let code = out
            .iter()
            .find(|l| l.contains("TAIL#state"))
            .expect("code row");
        assert!(
            code.contains("> ") && !code.contains(&"c".repeat(100)),
            "{code}"
        );
    }

    #[test]
    fn login_errors_render_inline() {
        let mut s = state_with_auth(vec![auth_entry("work", AuthSource::None)]);
        s.composer.insert_str("/login ");
        press(&mut s, crossterm::event::KeyCode::Enter);
        press(&mut s, crossterm::event::KeyCode::Up); // Add another provider...
        press(&mut s, crossterm::event::KeyCode::Enter);
        press(&mut s, crossterm::event::KeyCode::Enter); // Anthropic
        for c in "work".chars() {
            press(&mut s, crossterm::event::KeyCode::Char(c));
        }
        press(&mut s, crossterm::event::KeyCode::Enter); // taken
        let out = screen(&mut s, 90, 30);
        assert!(
            out.iter().any(|l| l.contains("is already set up")),
            "{out:?}"
        );
    }

    #[test]
    fn logout_modal_lists_stored_credentials_and_notes_external_ones() {
        let anthropic = auth_entry("anthropic", AuthSource::Keyring(CredentialKind::OAuth));
        let env = auth_entry("my-gateway", AuthSource::Env);
        let mut s = state_with_auth(vec![anthropic.clone()]);
        s.composer.insert_str("/logout ");
        press(&mut s, crossterm::event::KeyCode::Enter);
        let loading = screen(&mut s, 90, 30);
        assert!(loading.iter().any(|l| l.contains("Logout")));
        assert!(loading.iter().any(|l| l.contains("Loading…")));

        s.auth_reply(
            1,
            crate::login::AuthReply::Status(vec![anthropic, env.clone()]),
        );
        let out = screen(&mut s, 90, 30);
        assert!(
            out.iter().any(|l| l.contains("anthropic — oauth")),
            "{out:?}"
        );
        assert!(
            out.iter()
                .any(|l| l.contains("my-gateway — env (unset the variable)")),
            "{out:?}"
        );

        let mut s = state_with_auth(vec![env.clone()]);
        s.composer.insert_str("/logout ");
        press(&mut s, crossterm::event::KeyCode::Enter);
        s.auth_reply(1, crate::login::AuthReply::Status(vec![env]));
        let out = screen(&mut s, 90, 30);
        assert!(
            out.iter().any(|l| l.contains("No stored credentials.")),
            "{out:?}"
        );
    }

    #[test]
    fn help_lists_the_keymap_shortcuts_and_the_idle_hint_mentions_ctrl_d() {
        let mut s = state();
        let idle = screen(&mut s, 90, 12);
        assert!(idle.iter().any(|l| l.contains("Ctrl+D quits")));

        s.overlay = crate::state::Overlay::Help { scroll: 100 };
        let help = screen(&mut s, 100, 40);
        for needle in [
            "Ctrl+C",
            "clear the input or cancel the turn",
            "Ctrl+D",
            "quit",
        ] {
            assert!(
                help.iter().any(|l| l.contains(needle)),
                "{needle}\n{help:#?}"
            );
        }
    }

    /// Finish a run so the transcript is settled and flushed.
    fn settle(s: &mut AppState) {
        s.apply(AgentEvent::RunFinished);
        let _ = live(s, 80, 24);
    }

    fn top_border(rows: &[String]) -> usize {
        rows.iter().position(|l| l.starts_with('╭')).unwrap()
    }

    #[test]
    fn idle_live_area_is_exactly_the_composer_and_the_status_bar() {
        let mut s = state();
        s.apply(AgentEvent::TokenDelta("hi".into()));
        settle(&mut s);
        let out = live(&mut s, 60, 24);
        assert_eq!(out.len(), 1 + 3 + 1, "{out:#?}");
        assert!(out[0].is_empty(), "blank row above the composer");
        assert!(out[1].starts_with('╭') && out[3].starts_with('╰'));
        assert!(out[4].contains("claude-sonnet-5-5"));
    }

    #[test]
    fn composer_grows_with_multiline_input_up_to_a_cap() {
        let mut s = state();
        s.apply(AgentEvent::TokenDelta("hi".into()));
        settle(&mut s);
        assert_eq!(live(&mut s, 40, 30).len(), 5);

        s.composer.insert_str("a\nb\nc");
        assert_eq!(live(&mut s, 40, 30).len(), 5 + 2);

        s.composer.insert_str(&"\nx".repeat(20));
        assert_eq!(live(&mut s, 40, 30).len(), 1 + MAX_COMPOSER_ROWS + 2 + 1);
    }

    #[test]
    fn popup_reserves_rows_between_the_tail_and_the_composer() {
        let mut s = state();
        s.apply(AgentEvent::TokenDelta("hi".into()));
        settle(&mut s);
        s.composer.insert_str("/");
        let out = live(&mut s, 70, 30);
        let items = crate::commands::suggestions("", &[]).len().min(POPUP_ITEMS);
        assert_eq!(out.len(), 1 + items + 2 + 3 + 1, "{out:#?}");
        assert!(out[0].is_empty() && out[1].starts_with('╭') && out[2].contains('/'));
        assert!(out[items + 3].starts_with('╭'), "composer below the popup");
    }

    #[test]
    fn popup_shrinks_before_the_composer_and_status_in_short_terminals() {
        let mut s = state();
        s.apply(AgentEvent::TokenDelta("hi".into()));
        settle(&mut s);
        s.composer.insert_str("/");
        let out = live(&mut s, 70, 8);
        assert_eq!(out.len(), 8, "{out:#?}");
        let c = top_border(&out[3..]) + 3;
        assert_eq!(out.len() - c, 4, "composer + status kept: {out:#?}");
    }

    #[test]
    fn overlays_fit_the_terminal_and_keep_the_composer_and_status() {
        use crate::state::Overlay;
        let overlays: [fn(&mut AppState); 5] = [
            |s| s.overlay = Overlay::Help { scroll: 0 },
            |s| {
                s.overlay = Overlay::Tools {
                    specs: None,
                    scroll: 0,
                }
            },
            |s| {
                s.composer.insert_str("/model ");
                press(s, crossterm::event::KeyCode::Enter);
            },
            |s| {
                s.composer.insert_str("/login ");
                press(s, crossterm::event::KeyCode::Enter);
            },
            |s| {
                s.apply(AgentEvent::ApprovalRequired {
                    id: "c1".into(),
                    action: "rm -rf /tmp/x".into(),
                    responder: tokio::sync::oneshot::channel().0,
                })
            },
        ];
        for open in overlays {
            for (w, h) in [(24u16, 6u16), (40, 10), (80, 24), (120, 60)] {
                let mut s = state();
                s.apply(AgentEvent::TokenDelta("hi".into()));
                settle(&mut s);
                open(&mut s);
                assert!(!matches!(s.overlay, Overlay::None));
                let out = live(&mut s, w, h);
                assert!(out.len() <= h as usize, "{w}x{h}: {}", out.len());
                assert!(out.iter().any(|l| l.starts_with('╭')), "{w}x{h}: {out:#?}");
                assert!(!out.last().unwrap().is_empty(), "status row at {w}x{h}");
            }
        }
    }

    #[test]
    fn tall_transcripts_never_make_the_live_area_taller_than_the_terminal() {
        let mut s = state();
        s.apply(AgentEvent::TokenDelta(
            (0..100).map(|i| format!("line {i}\n\n")).collect(),
        ));
        let mut off = Offscreen::default();
        let mut cache = ViewCache::default();
        let frame = off.render(&mut s, &mut cache, 50, 12, Instant::now(), false);
        assert_eq!(frame.buffer.area.height, 12);
        assert!(!frame.scrollback.is_empty());
    }

    #[test]
    fn composer_cursor_is_reported_inside_the_composer() {
        let mut s = state();
        s.apply(AgentEvent::TokenDelta("hi".into()));
        settle(&mut s);
        s.composer.insert_str("abc");
        let mut off = Offscreen::default();
        let mut cache = ViewCache::default();
        let frame = off.render(&mut s, &mut cache, 40, 24, Instant::now(), false);
        assert_eq!(frame.cursor, Some(Position::new(1 + 3, 2)));
    }

    #[test]
    fn no_auth_badge_is_red_and_others_are_dim() {
        let fg_of = |s: &mut AppState| {
            let mut off = Offscreen::default();
            let mut cache = ViewCache::default();
            let frame = off.render(s, &mut cache, 100, 10, Instant::now(), false);
            let buf = frame.buffer;
            let row = rows(buf).pop().unwrap();
            let col = row.find("oauth").or_else(|| row.find("no-auth")).unwrap();
            let x = row[..col].chars().count() as u16;
            buf[(x, buf.area.height - 1)].fg
        };
        let mut signed_in = state_with_auth(vec![auth_entry(
            "anthropic",
            AuthSource::Keyring(CredentialKind::OAuth),
        )]);
        assert_eq!(fg_of(&mut signed_in), Color::DarkGray);
        let mut anon = state_with_auth(Vec::new());
        assert_eq!(fg_of(&mut anon), Color::Red);
    }

    #[test]
    fn without_a_provider_the_status_bar_says_in_red_to_log_in() {
        let mut s = state_with_auth(Vec::new());
        s.model = None;
        let mut off = Offscreen::default();
        let mut cache = ViewCache::default();
        let frame = off.render(&mut s, &mut cache, 100, 10, Instant::now(), false);
        let buf = frame.buffer;
        let row = rows(buf).pop().unwrap();
        assert!(
            row.contains("No provider. Run /login to add one │"),
            "{row}"
        );
        assert!(!row.contains("no-auth"), "{row}");
        let x = row[..row.find("No provider").unwrap()].chars().count() as u16;
        assert_eq!(buf[(x, buf.area.height - 1)].fg, Color::Red);
    }
}
