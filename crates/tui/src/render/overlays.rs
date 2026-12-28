//! The overlay boxes: sizing, the scrolling lists and the model picker.

use ratatui::Frame;
use ratatui::layout::{Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Clear, Paragraph};
use unicode_width::UnicodeWidthStr;

use super::modals::{draw_modal, login_body, logout_body, mcp_body};
use super::{SELECTED_BG, format_tokens, highlight};
use crate::commands::COMMANDS;
use crate::markdown::dim;
use crate::state::{AppState, ModelPicker, Overlay};
use crate::transcript::truncate;

/// Tallest overlay box; longer content scrolls inside it.
const MAX_BOX_ROWS: u16 = 22;

pub(super) fn centered(area: Rect, w: u16, h: u16) -> Rect {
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

pub(super) fn stats_lines(state: &AppState) -> Vec<Line<'static>> {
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
pub(super) fn box_width(width: u16, preferred: u16, min: u16) -> u16 {
    preferred.min(width.saturating_sub(4)).max(min).min(width)
}

/// Rows the open overlay wants, before the terminal's height limits it.
pub(super) fn want_overlay(state: &AppState, width: u16) -> u16 {
    let boxed = |lines: usize| (lines as u16 + 2).clamp(5, MAX_BOX_ROWS);
    match &state.overlay {
        Overlay::None => 0,
        Overlay::Models(_) => 18,
        Overlay::Tools { specs, .. } => boxed(tools_lines(specs).len()),
        Overlay::Skills { .. } => boxed(skills_lines(&state.skills).len()),
        Overlay::Help { .. } => boxed(help_lines(state).len()),
        Overlay::Stats { .. } => boxed(stats_lines(state).len()),
        Overlay::Login(m) => boxed(login_body(m, modal_inner(width)).lines.len()),
        Overlay::Logout(m) => boxed(logout_body(m, modal_inner(width)).lines.len()),
        Overlay::Mcp(m) => boxed(mcp_body(m, modal_inner(width)).lines.len()),
    }
}

fn modal_inner(width: u16) -> usize {
    box_width(width, 74, 30).saturating_sub(2) as usize
}

/// Draw the open overlay into its reserved rows, horizontally centered.
pub(super) fn draw_overlay(
    f: &mut Frame,
    state: &mut AppState,
    room: Rect,
    cursor: &mut Option<Position>,
) {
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
