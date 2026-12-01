//! Drawing. Reads `AppState`, writes pixels; the only state it changes is the
//! layout feedback in `state.view` and the `reveal`/scroll bookkeeping.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use mot_core::Usage;
use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Clear, Paragraph};
use unicode_width::UnicodeWidthStr;

use crate::commands::COMMANDS;
use crate::markdown::{self, dim, wrap};
use crate::state::{AppState, Entry, EntryId, Kind, ModelPicker, Overlay, ToolEntry, ToolStatus};

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const MAX_COMPOSER_ROWS: usize = 8;
/// Expanded tool output is cut after this many lines.
const MAX_OUTPUT_LINES: usize = 80;
const MAX_ARG_LINES: usize = 16;
const SELECTED_BG: Color = Color::Indexed(237);

/// Cached wrapped lines per transcript entry.
pub struct ViewCache {
    entries: HashMap<EntryId, Cached>,
    start: Instant,
}

struct Cached {
    rev: u64,
    width: usize,
    frame: usize,
    lines: Vec<Line<'static>>,
}

impl Default for ViewCache {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            start: Instant::now(),
        }
    }
}

impl ViewCache {
    /// Spinner frame for `now` (advances ~12 times a second).
    pub fn frame(&self, now: Instant) -> usize {
        (now.duration_since(self.start).as_millis() / 80) as usize
    }
}

fn spinner(frame: usize) -> &'static str {
    SPINNER[frame % SPINNER.len()]
}

pub fn draw(f: &mut Frame, state: &mut AppState, cache: &mut ViewCache, now: Instant) {
    let area = f.area();
    let frame_no = cache.frame(now);

    let inner_w = area.width.saturating_sub(2) as usize;
    let visual = state.composer.visual(inner_w);
    let rows = visual.rows.len().clamp(1, MAX_COMPOSER_ROWS);
    let composer_h = (rows as u16 + 2).min(area.height.saturating_sub(2).max(3));

    let [transcript, composer, status] = Layout::vertical([
        Constraint::Min(1),
        Constraint::Length(composer_h),
        Constraint::Length(1),
    ])
    .areas(area);

    draw_transcript(f, state, cache, transcript, frame_no);
    draw_composer(f, state, composer, &visual, frame_no);
    draw_status(f, state, status);
    draw_popup(f, state, composer);
    draw_overlay(f, state, area);
}

// ---- transcript ----------------------------------------------------------

fn compact(entry: &Entry) -> bool {
    match &entry.kind {
        Kind::Tool(t) => !t.expanded,
        Kind::Thinking { expanded, .. } => !expanded,
        Kind::Notice { .. } => true,
        _ => false,
    }
}

fn animated(entry: &Entry) -> bool {
    matches!(&entry.kind, Kind::Tool(t) if t.status == ToolStatus::Running)
}

fn draw_transcript(
    f: &mut Frame,
    state: &mut AppState,
    cache: &mut ViewCache,
    area: Rect,
    frame_no: usize,
) {
    let width = area.width as usize;
    let height = area.height as usize;
    let streaming_thinking = state.busy;

    // Build (or reuse) every entry's lines and lay the blocks out vertically.
    struct Block {
        idx: usize,
        start: usize,
        len: usize,
    }
    let mut blocks: Vec<Block> = Vec::with_capacity(state.entries.len());
    let mut total = 0usize;
    let mut live: Vec<EntryId> = Vec::with_capacity(state.entries.len());
    for (idx, entry) in state.entries.iter().enumerate() {
        live.push(entry.id);
        let frame = if animated(entry)
            || (streaming_thinking
                && idx + 1 == state.entries.len()
                && matches!(entry.kind, Kind::Thinking { .. }))
        {
            frame_no
        } else {
            0
        };
        let fresh = cache
            .entries
            .get(&entry.id)
            .is_some_and(|c| c.rev == entry.rev && c.width == width && c.frame == frame);
        if !fresh {
            let lines = entry_lines(
                entry,
                width,
                frame,
                streaming_thinking && idx + 1 == state.entries.len(),
            );
            cache.entries.insert(
                entry.id,
                Cached {
                    rev: entry.rev,
                    width,
                    frame,
                    lines,
                },
            );
        }
        let len = cache.entries[&entry.id].lines.len();
        if idx > 0 && !(compact(&state.entries[idx - 1]) && compact(entry)) {
            total += 1; // blank separator
        }
        blocks.push(Block {
            idx,
            start: total,
            len,
        });
        total += len;
    }
    if cache.entries.len() > live.len() {
        cache.entries.retain(|id, _| live.contains(id));
    }

    // Scroll position.
    let max_top = total.saturating_sub(height);
    if state.reveal {
        state.reveal = false;
        if let Some(sel) = state.selected
            && let Some(b) = blocks.iter().find(|b| state.entries[b.idx].id == sel)
        {
            let top = state.scroll_top.unwrap_or(max_top);
            if b.start < top {
                state.scroll_top = Some(b.start);
            } else if b.start >= top + height {
                state.scroll_top = Some((b.start + 1).saturating_sub(height).min(max_top));
            }
        }
    }
    let top = state.scroll_top.map_or(max_top, |t| t.min(max_top));
    if state.scroll_top.is_some_and(|t| t >= max_top) {
        state.scroll_top = None;
    }
    state.view.total_lines = total;
    state.view.viewport_h = height;
    state.view.hits.clear();

    if state.entries.is_empty() {
        let hint = [
            Line::from(Span::styled(
                "mot",
                Style::new().add_modifier(Modifier::BOLD),
            )),
            Line::from(Span::styled(
                "Type a message and press Enter. / opens commands, Ctrl+C twice quits.",
                dim(),
            )),
        ];
        f.render_widget(Paragraph::new(hint.to_vec()), area);
        return;
    }

    let mut visible: Vec<Line<'static>> = Vec::with_capacity(height);
    for b in &blocks {
        let (b_start, b_end) = (b.start, b.start + b.len);
        if b_end <= top || b_start >= top + height {
            continue;
        }
        let entry = &state.entries[b.idx];
        let lines = &cache.entries[&entry.id].lines;
        let selected = state.selected == Some(entry.id);
        // Pad with blank rows up to this block (separators between blocks).
        while top + visible.len() < b_start {
            visible.push(Line::default());
        }
        let from = top.saturating_sub(b_start);
        for (i, line) in lines.iter().enumerate().skip(from) {
            if top + visible.len() >= top + height {
                break;
            }
            if i == 0 && AppState::is_collapsible(entry) {
                state
                    .view
                    .hits
                    .push((area.y + (b_start + i - top) as u16, entry.id));
            }
            let mut line = line.clone();
            if selected && i == 0 {
                line = line.style(Style::new().bg(SELECTED_BG));
            }
            visible.push(line);
        }
    }
    f.render_widget(Paragraph::new(visible), area);

    if state.scroll_top.is_some() && area.height > 0 {
        let below = total.saturating_sub(top + height);
        let label = format!(" ↓ {below} more · Ctrl+End ");
        let w = label.width() as u16;
        if w < area.width {
            let r = Rect::new(area.x + area.width - w, area.y + area.height - 1, w, 1);
            f.render_widget(
                Paragraph::new(Span::styled(
                    label,
                    Style::new().fg(Color::Black).bg(Color::Gray),
                )),
                r,
            );
        }
    }
}

/// Wrapped lines for one entry (no surrounding blank rows).
fn entry_lines(entry: &Entry, width: usize, frame: usize, streaming: bool) -> Vec<Line<'static>> {
    match &entry.kind {
        Kind::User(text) => {
            let bar = Span::styled("▎ ", Style::new().fg(Color::Cyan));
            let mut out = Vec::new();
            for raw in text.split('\n') {
                let spans = vec![Span::styled(
                    raw.to_string(),
                    Style::new().add_modifier(Modifier::BOLD),
                )];
                out.extend(wrap(
                    spans,
                    width,
                    std::slice::from_ref(&bar),
                    std::slice::from_ref(&bar),
                ));
            }
            out
        }
        Kind::Assistant(text) => {
            let pad = Span::raw("  ");
            markdown::render(text, width.saturating_sub(2))
                .into_iter()
                .map(|mut l| {
                    l.spans.insert(0, pad.clone());
                    l
                })
                .collect()
        }
        Kind::Thinking { text, expanded } => {
            let words = text.split_whitespace().count();
            let icon = if *expanded { "▾" } else { "▸" };
            let lead = if streaming { spinner(frame) } else { icon };
            let style = dim().add_modifier(Modifier::ITALIC);
            let mut out = vec![Line::from(Span::styled(
                format!("{lead} thinking ({words} words)"),
                style,
            ))];
            if *expanded {
                let bar = Span::styled("  ┆ ", dim());
                for raw in text.split('\n') {
                    out.extend(wrap(
                        vec![Span::styled(raw.to_string(), style)],
                        width,
                        std::slice::from_ref(&bar),
                        std::slice::from_ref(&bar),
                    ));
                }
            }
            out
        }
        Kind::Tool(t) => tool_lines(t, width, frame),
        Kind::Notice { text, error } => {
            let (mark, style) = if *error {
                ("✗ ", Style::new().fg(Color::Red))
            } else {
                ("· ", dim())
            };
            let lead = Span::styled(mark, style);
            let rest = Span::raw("  ");
            wrap(
                vec![Span::styled(text.clone(), style)],
                width,
                std::slice::from_ref(&lead),
                std::slice::from_ref(&rest),
            )
        }
    }
}

/// One-line description of a call's most telling argument.
pub fn summarize_call(input: &serde_json::Value) -> String {
    let text = |key: &str| input.get(key).and_then(|v| v.as_str());
    // `pattern` wins over `path`: for grep/glob the path only scopes the search.
    let primary = text("pattern").or_else(|| {
        ["path", "file_path", "command", "query", "url", "name"]
            .iter()
            .find_map(|k| text(k))
    });
    let Some(primary) = primary else {
        return truncate(&input.to_string(), 80);
    };
    let mut s = primary.lines().next().unwrap_or("").to_string();
    if text("pattern").is_some() {
        if let Some(path) = text("path") {
            s.push_str(&format!(" in {path}"));
        }
        if let Some(glob) = text("glob") {
            s.push_str(&format!(" ({glob})"));
        }
    }
    truncate(&s, 80)
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

fn format_duration(d: Duration) -> String {
    if d.as_millis() >= 1000 {
        format!("{:.1}s", d.as_secs_f64())
    } else {
        format!("{}ms", d.as_millis())
    }
}

fn is_diff(output: &str) -> bool {
    output.lines().any(|l| l.starts_with("@@ "))
}

/// `(42 lines)` for text output, `(+3 -1)` for diffs.
fn output_meta(output: &str) -> String {
    if is_diff(output) {
        let added = output
            .lines()
            .filter(|l| l.starts_with('+') && !l.starts_with("+++"))
            .count();
        let removed = output
            .lines()
            .filter(|l| l.starts_with('-') && !l.starts_with("---"))
            .count();
        format!("(+{added} -{removed})")
    } else {
        let n = output.lines().count();
        format!("({n} line{})", if n == 1 { "" } else { "s" })
    }
}

fn tool_lines(t: &ToolEntry, width: usize, frame: usize) -> Vec<Line<'static>> {
    let (lead, lead_style) = match t.status {
        ToolStatus::Running => (spinner(frame), Style::new().fg(Color::Yellow)),
        ToolStatus::Ok => (if t.expanded { "▾" } else { "▸" }, dim()),
        ToolStatus::Error => ("✗", Style::new().fg(Color::Red)),
    };
    let name_style = Style::new()
        .fg(if t.status == ToolStatus::Error {
            Color::Red
        } else {
            Color::Cyan
        })
        .add_modifier(Modifier::BOLD);

    let mut meta = String::new();
    match (&t.status, &t.output) {
        (ToolStatus::Running, _) => {
            let e = t.started.elapsed();
            if e >= Duration::from_secs(1) {
                meta = format!(" · {}", format_duration(e));
            }
        }
        (_, Some(out)) if !out.is_empty() => {
            meta = format!(" {}", output_meta(out));
            if let Some(took) = t.took
                && took >= Duration::from_secs(1)
            {
                meta.push_str(&format!(" · {}", format_duration(took)));
            }
        }
        _ => {}
    }
    let header_budget = width.saturating_sub(name_style_len(&t.name) + meta.width() + 4);
    let summary = truncate(&summarize_call(&t.input), header_budget.max(10));
    let mut out = vec![Line::from(vec![
        Span::styled(format!("{lead} "), lead_style),
        Span::styled(format!("[{}]", t.name), name_style),
        Span::raw(" "),
        Span::raw(summary),
        Span::styled(meta, dim()),
    ])];

    if t.expanded {
        let gutter = Span::styled("  │ ", dim());
        let avail = width.saturating_sub(4).max(1);
        let push_text = |out: &mut Vec<Line<'static>>,
                         text: &str,
                         style_for: &dyn Fn(&str) -> Style,
                         max: usize| {
            let all: Vec<&str> = text.lines().collect();
            for line in all.iter().take(max) {
                let style = style_for(line);
                for piece in markdown::hard_wrap(line, avail) {
                    out.push(Line::from(vec![gutter.clone(), Span::styled(piece, style)]));
                }
            }
            if all.len() > max {
                out.push(Line::from(vec![
                    gutter.clone(),
                    Span::styled(format!("… {} more lines", all.len() - max), dim()),
                ]));
            }
        };
        out.push(Line::from(vec![
            gutter.clone(),
            Span::styled("arguments", dim()),
        ]));
        let pretty = serde_json::to_string_pretty(&t.input).unwrap_or_default();
        push_text(&mut out, &pretty, &|_| Style::default(), MAX_ARG_LINES);
        match &t.output {
            None => out.push(Line::from(vec![
                gutter.clone(),
                Span::styled("running…", dim()),
            ])),
            Some(output) => {
                out.push(Line::from(vec![
                    gutter.clone(),
                    Span::styled("output", dim()),
                ]));
                if output.is_empty() {
                    out.push(Line::from(vec![
                        gutter.clone(),
                        Span::styled("(empty)", dim()),
                    ]));
                } else if is_diff(output) {
                    push_text(&mut out, output, &markdown::diff_style, MAX_OUTPUT_LINES);
                } else {
                    let err = t.status == ToolStatus::Error;
                    push_text(
                        &mut out,
                        output,
                        &move |_| {
                            if err {
                                Style::new().fg(Color::Red)
                            } else {
                                Style::default()
                            }
                        },
                        MAX_OUTPUT_LINES,
                    );
                }
            }
        }
    }
    out
}

fn name_style_len(name: &str) -> usize {
    name.width() + 2
}

// ---- composer, status, popups -------------------------------------------

fn draw_composer(
    f: &mut Frame,
    state: &AppState,
    area: Rect,
    visual: &crate::editor::Visual,
    frame_no: usize,
) {
    let busy = state.busy;
    let title = if busy {
        format!(" {} working · Esc to cancel ", spinner(frame_no))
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

    if matches!(state.overlay, Overlay::None) {
        f.set_cursor_position((
            inner.x + (visual.cursor_col as u16).min(inner.width.saturating_sub(1)),
            inner.y + (visual.cursor_row - top) as u16,
        ));
    }
}

fn format_tokens(n: u32) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

fn usage_label(u: &Usage) -> String {
    format!(
        "{} in / {} out",
        format_tokens(u.input_tokens),
        format_tokens(u.output_tokens)
    )
}

fn draw_status(f: &mut Frame, state: &AppState, area: Rect) {
    let bar = Style::new().bg(Color::Indexed(236)).fg(Color::Gray);
    let sep = Span::styled(" │ ", bar.fg(Color::DarkGray));
    let location = match &state.branch {
        Some(b) => format!("{} ({b})", state.dir_label),
        None => state.dir_label.clone(),
    };
    let mut left = vec![
        Span::styled(" ", bar),
        Span::styled(
            state.model.clone(),
            bar.fg(Color::Cyan).add_modifier(Modifier::BOLD),
        ),
        sep.clone(),
        Span::styled(location, bar),
        sep.clone(),
        Span::styled(format!("session {}", state.session_id), bar),
    ];
    if let Some((hint, _)) = &state.hint {
        left.push(sep);
        left.push(Span::styled(hint.clone(), bar.fg(Color::Yellow)));
    }
    f.render_widget(Paragraph::new(Line::from(left)).style(bar), area);
    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            format!("{} ", usage_label(&state.usage)),
            bar,
        )))
        .alignment(Alignment::Right),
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

fn draw_popup(f: &mut Frame, state: &AppState, composer: Rect) {
    let Some(items) = state.popup() else { return };
    if !matches!(state.overlay, Overlay::None) {
        return;
    }
    let shown = items.len().min(6);
    let h = shown as u16 + 2;
    let w = composer.width.min(64);
    if composer.y < h {
        return;
    }
    let area = Rect::new(composer.x, composer.y - h, w, h);
    f.render_widget(Clear, area);
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(dim());
    let inner = block.inner(area);
    f.render_widget(block, area);

    let selected = state.popup_selected.min(items.len() - 1);
    let first = selected.saturating_sub(shown - 1);
    let hl = Style::new().fg(Color::Yellow).add_modifier(Modifier::BOLD);
    let lines: Vec<Line<'static>> = items
        .iter()
        .enumerate()
        .skip(first)
        .take(shown)
        .map(|(i, (cmd, m))| {
            let mut spans = vec![Span::raw(" /")];
            spans.extend(highlight(
                cmd.name,
                &m.indices,
                0,
                Style::new().add_modifier(Modifier::BOLD),
                hl,
            ));
            let pad = 10usize.saturating_sub(cmd.name.len());
            spans.push(Span::raw(" ".repeat(pad)));
            spans.push(Span::styled(cmd.description, dim()));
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

fn draw_overlay(f: &mut Frame, state: &mut AppState, screen: Rect) {
    match &mut state.overlay {
        Overlay::None => {}
        Overlay::Models(picker) => draw_model_picker(f, picker, screen),
        Overlay::Tools { specs, scroll } => {
            let lines: Vec<Line<'static>> = match specs {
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
            };
            draw_scroll_box(f, screen, " Tools ", lines, scroll, " Esc close ");
        }
        Overlay::Help { scroll } => {
            let mut lines: Vec<Line<'static>> = Vec::new();
            let head = |s: &str| {
                Line::from(Span::styled(
                    s.to_string(),
                    Style::new().add_modifier(Modifier::BOLD),
                ))
            };
            lines.push(head("Commands"));
            for c in &COMMANDS {
                lines.push(Line::from(vec![
                    Span::styled(format!("  /{:<8}", c.name), Style::new().fg(Color::Cyan)),
                    Span::raw(c.description),
                ]));
            }
            lines.push(Line::default());
            lines.push(head("Keys"));
            for (k, d) in [
                ("Enter", "send"),
                ("Alt+Enter / Shift+Enter", "newline"),
                ("Up / Down", "input history (on first / last line)"),
                ("Esc", "cancel the running turn"),
                ("Ctrl+C", "cancel; twice quits"),
                (
                    "Tab / Shift+Tab",
                    "select tool / thinking block (empty input)",
                ),
                ("Enter / Ctrl+O / click", "expand or collapse the block"),
                ("PageUp / PageDown / wheel", "scroll the transcript"),
                ("Ctrl+End", "jump to the latest output"),
                ("//text", "send a message that starts with /"),
            ] {
                lines.push(Line::from(vec![
                    Span::styled(format!("  {k:<26}"), Style::new().fg(Color::Cyan)),
                    Span::raw(d),
                ]));
            }
            draw_scroll_box(f, screen, " Help ", lines, scroll, " Esc close ");
        }
        Overlay::Approval(a) => {
            let area = centered(screen, 64.min(screen.width), 8);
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
    }
}

fn draw_scroll_box(
    f: &mut Frame,
    screen: Rect,
    title: &str,
    lines: Vec<Line<'static>>,
    scroll: &mut usize,
    hint: &str,
) {
    let w = 78.min(screen.width.saturating_sub(4)).max(20);
    let h = (lines.len() as u16 + 2)
        .min(screen.height.saturating_sub(4))
        .max(5);
    let area = centered(screen, w, h);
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
}

fn draw_model_picker(f: &mut Frame, picker: &ModelPicker, screen: Rect) {
    let w = 74.min(screen.width.saturating_sub(4)).max(30);
    let h = 18.min(screen.height.saturating_sub(4)).max(7);
    let area = centered(screen, w, h);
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
    f.set_cursor_position((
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
    let id_w = models
        .iter()
        .map(|m| m.id.width())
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
            let id_len = model.id.chars().count();
            let mark = if model.id == picker.current {
                "✓ "
            } else {
                "  "
            };
            let mut spans = vec![Span::styled(mark, Style::new().fg(Color::Green))];
            spans.extend(highlight(&model.id, &m.indices, 0, Style::default(), hl));
            spans.push(Span::raw(
                " ".repeat((id_w + 2).saturating_sub(model.id.width())),
            ));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TuiConfig;
    use mot_core::AgentEvent;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use ratatui::buffer::Buffer;
    use std::path::PathBuf;

    fn state() -> AppState {
        AppState::new(&TuiConfig {
            model: "claude-sonnet-5-5".into(),
            session_id: "sess-1".into(),
            cwd: PathBuf::from("/work/mot"),
            history: Vec::new(),
        })
    }

    fn screen(state: &mut AppState, w: u16, h: u16) -> Vec<String> {
        let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
        let mut cache = ViewCache::default();
        term.draw(|f| draw(f, state, &mut cache, Instant::now()))
            .unwrap();
        rows(term.backend().buffer())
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
    fn tool_header_is_collapsed_by_default_and_expands_with_arguments_and_output() {
        let mut s = state();
        s.apply(tool_started(
            "a",
            "read",
            serde_json::json!({"path": "crates/core/src/lib.rs"}),
        ));
        s.apply(AgentEvent::ToolCallFinished {
            id: "a".into(),
            output: "1:abcd | a\n2:ef01 | b".into(),
            is_error: false,
        });
        s.apply(AgentEvent::RunFinished);

        let collapsed = screen(&mut s, 80, 14);
        assert_eq!(collapsed[0], "▸ [read] crates/core/src/lib.rs (2 lines)");
        assert!(!collapsed.iter().any(|l| l.contains("arguments")));
        assert_eq!(s.view.hits.len(), 1);
        assert_eq!(s.view.hits[0].0, 0, "header row is clickable");

        let id = s.entries[0].id;
        s.toggle(id);
        let expanded = screen(&mut s, 80, 14);
        assert_eq!(expanded[0], "▾ [read] crates/core/src/lib.rs (2 lines)");
        assert!(expanded.iter().any(|l| l.contains("arguments")));
        assert!(
            expanded
                .iter()
                .any(|l| l.contains("\"path\": \"crates/core/src/lib.rs\""))
        );
        assert!(expanded.iter().any(|l| l.contains("1:abcd | a")));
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
    fn edit_diffs_are_summarized_and_colored_when_expanded() {
        let mut s = state();
        s.apply(tool_started(
            "a",
            "edit",
            serde_json::json!({"path": "f.txt"}),
        ));
        s.apply(AgentEvent::ToolCallFinished {
            id: "a".into(),
            output: "Replaced lines 2-2 of f.txt with 1 line(s)\n@@ -1,3 +1,3 @@\n a\n-b\n+B\n c"
                .into(),
            is_error: false,
        });
        s.apply(AgentEvent::RunFinished);
        let id = s.entries[0].id;
        s.toggle(id);

        let mut term = Terminal::new(TestBackend::new(80, 24)).unwrap();
        let mut cache = ViewCache::default();
        term.draw(|f| draw(f, &mut s, &mut cache, Instant::now()))
            .unwrap();
        let buf = term.backend().buffer();
        let text = rows(buf);
        assert_eq!(text[0], "▾ [edit] f.txt (+1 -1)");

        let find = |needle: &str| -> Color {
            let y = text.iter().position(|l| l.contains(needle)).unwrap();
            let x = text[y].find(needle).unwrap();
            // Column of the needle in cells (all ASCII before it except gutter glyphs).
            let col = text[y][..x].chars().count() as u16;
            buf[(col, y as u16)].fg
        };
        assert_eq!(find("-b"), Color::Red);
        assert_eq!(find("+B"), Color::Green);
        assert_eq!(find("@@ -1,3"), Color::Cyan);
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
    fn status_bar_shows_model_location_session_and_cumulative_usage() {
        let mut s = state();
        s.branch = Some("main".into());
        s.usage = Usage {
            input_tokens: 12_345,
            output_tokens: 678,
            ..Default::default()
        };
        let out = screen(&mut s, 90, 10);
        let bar = out.last().unwrap();
        assert!(bar.contains("claude-sonnet-5-5"), "{bar}");
        assert!(bar.contains("mot (main)"), "{bar}");
        assert!(bar.contains("session sess-1"), "{bar}");
        assert!(bar.trim_end().ends_with("12.3k in / 678 out"), "{bar}");
    }

    #[test]
    fn composer_grows_with_multiline_input_up_to_a_cap() {
        let mut s = state();
        let one = screen(&mut s, 40, 20);
        let top_border = |rows: &[String]| rows.iter().position(|l| l.starts_with('╭')).unwrap();
        let single = top_border(&one);

        s.composer.insert_str("a\nb\nc");
        let three = screen(&mut s, 40, 20);
        assert_eq!(top_border(&three), single - 2);

        s.composer.insert_str(&"\nx".repeat(20));
        let many = screen(&mut s, 40, 20);
        assert_eq!(
            many.len() - top_border(&many),
            MAX_COMPOSER_ROWS + 2 + 1,
            "capped, plus status row"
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
            .find(|l| l.contains("✓ claude-sonnet-5-5"))
            .expect("active marked");
        assert!(
            active.contains("Claude Sonnet 5.5") && active.contains("200.0k"),
            "{active}"
        );
        assert!(out.iter().any(|l| l.contains("  claude-haiku-5-5")));
    }

    #[test]
    fn empty_transcript_shows_a_welcome_hint() {
        let mut s = state();
        let out = screen(&mut s, 80, 10);
        assert_eq!(out[0], "mot");
        assert!(out[1].contains("/ opens commands"));
    }

    #[test]
    fn scrolled_views_stay_put_while_new_output_arrives() {
        let mut s = state();
        for i in 0..40 {
            s.apply(AgentEvent::TokenDelta(format!("line {i}\n")));
            s.apply(AgentEvent::ToolCallStarted {
                id: format!("t{i}"),
                name: "read".into(),
                input: serde_json::json!({"path": format!("f{i}")}),
            });
        }
        let _ = screen(&mut s, 60, 12);
        s.scroll_by(-10);
        let before = s.scroll_top;
        assert!(before.is_some());
        s.apply(AgentEvent::TokenDelta("more output\n".into()));
        let out = screen(&mut s, 60, 12);
        assert_eq!(s.scroll_top, before, "absolute anchor survives growth");
        assert!(
            out.iter().any(|l| l.contains("↓")),
            "shows the jump-to-bottom hint"
        );
    }

    #[test]
    fn summarize_call_picks_the_most_telling_argument() {
        use serde_json::json;
        assert_eq!(
            summarize_call(&json!({"path": "a.rs", "offset": 3})),
            "a.rs"
        );
        assert_eq!(
            summarize_call(&json!({"pattern": "foo", "path": "src", "glob": "*.rs"})),
            "foo in src (*.rs)"
        );
        assert_eq!(summarize_call(&json!({"command": "ls\nmore"})), "ls");
        assert_eq!(summarize_call(&json!({"x": 1})), r#"{"x":1}"#);
        assert!(
            summarize_call(&json!({"command": "x".repeat(300)}))
                .chars()
                .count()
                <= 80
        );
    }

    #[test]
    fn expanding_a_block_taller_than_the_screen_scrolls_its_header_into_view() {
        let mut s = state();
        s.apply(AgentEvent::TokenDelta("intro".into()));
        s.apply(tool_started(
            "a",
            "bash",
            serde_json::json!({"command": "seq 1 120"}),
        ));
        let output: String = (1..=120).map(|i| format!("{i}\n")).collect();
        s.apply(AgentEvent::ToolCallFinished {
            id: "a".into(),
            output,
            is_error: false,
        });
        s.apply(AgentEvent::RunFinished);
        let _ = screen(&mut s, 60, 20); // lay out once so heights are known

        let id = s.entries[1].id;
        s.toggle(id);
        let out = screen(&mut s, 60, 20);
        assert!(
            out.iter().any(|l| l.starts_with("▾ [bash] seq 1 120")),
            "header must be visible after expanding:\n{}",
            out.join("\n")
        );
        assert!(
            s.scroll_top.is_some(),
            "view is pinned at the header, not the tail"
        );
        assert_eq!(s.selected, Some(id));
    }
}
