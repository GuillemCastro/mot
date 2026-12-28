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
use unicode_width::UnicodeWidthStr;

use crate::commands::PopupKind;
use crate::markdown::dim;
use crate::state::{AppState, Overlay};
use crate::transcript::{Plan, ViewCache, plan, spinner};

mod modals;
mod overlays;

use overlays::{draw_overlay, want_overlay};

const MAX_COMPOSER_ROWS: usize = 8;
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
            None if state.compacting => "compacting".to_string(),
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

#[cfg(test)]
mod tests;
