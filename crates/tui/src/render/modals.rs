//! The login, logout and MCP modals.

use ratatui::Frame;
use ratatui::layout::{Position, Rect};
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Clear, Paragraph};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use super::SELECTED_BG;
use super::overlays::{box_width, centered};
use crate::login::{self, LoginModal, LoginStep, LogoutModal};
use crate::markdown::{dim, hard_wrap, wrap};
use crate::mcp::{McpModal, McpStep};
use crate::{AuthEntry, AuthSource, CredentialKind};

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
pub(super) struct ModalBody {
    pub(super) lines: Vec<Line<'static>>,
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

pub(super) fn login_body(m: &LoginModal, width: usize) -> ModalBody {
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

pub(super) fn logout_body(m: &LogoutModal, width: usize) -> ModalBody {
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

pub(super) fn mcp_body(m: &McpModal, width: usize) -> ModalBody {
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

pub(super) fn draw_modal(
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
