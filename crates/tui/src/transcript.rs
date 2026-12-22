//! The transcript as terminal lines: one wrapped block per entry, plus the
//! plan that decides which lines are final (they go to the terminal's own
//! scrollback exactly once) and which are still live (redrawn in place).

use std::collections::HashMap;
use std::time::{Duration, Instant};

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::UnicodeWidthStr;

use crate::header;
use crate::markdown::{self, dim, wrap};
use crate::state::{AppState, Entry, EntryId, Kind, ToolEntry, ToolStatus};

pub const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
/// Preview rows under a settled tool header, by kind of output.
const ERROR_PREVIEW: usize = 6;
const DIFF_PREVIEW: usize = 12;
const OUTPUT_PREVIEW: usize = 5;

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
    /// Index in `lines` of a table that is still open at the end of the text.
    open_table: Option<usize>,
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

pub fn spinner(frame: usize) -> &'static str {
    SPINNER[frame % SPINNER.len()]
}

/// Whether an entry can sit flush against a neighbor that can too. Two
/// adjacent entries get a blank row between them unless both are compact, so
/// an entry that is not compact (an answer, thinking, a titled output box)
/// gets a blank row on both sides.
fn compact(entry: &Entry) -> bool {
    match &entry.kind {
        Kind::Tool(t) => box_title(t).is_none(),
        Kind::Notice { .. } => true,
        _ => false,
    }
}

/// Still changing: a streaming answer or thinking block, or a running tool.
fn is_live(state: &AppState, idx: usize) -> bool {
    match &state.entries[idx].kind {
        Kind::Tool(t) => t.status == ToolStatus::Running,
        Kind::Assistant(_) | Kind::Thinking(_) => state.busy && idx + 1 == state.entries.len(),
        _ => false,
    }
}

/// What a frame shows of the transcript.
pub struct Plan {
    /// Final lines, in order, that have not been handed to the terminal yet.
    pub scrollback: Vec<Line<'static>>,
    /// Lines to draw (and redraw) in the live area, at most the budget.
    pub tail: Vec<Line<'static>>,
}

/// What an empty transcript shows: the header, then a one-line hint. When
/// `budget` rows cannot hold both, the header shrinks to one line so the
/// hint stays visible.
fn welcome(state: &AppState, budget: usize) -> Vec<Line<'static>> {
    let mut lines = header::lines(&state.model_label(), &state.location());
    let mcp = crate::state::mcp_notice(&state.mcp);
    let extra = usize::from(state.project_context.is_some()) + usize::from(mcp.is_some());
    if lines.len() + 2 + extra > budget {
        lines = vec![header::compact()];
    }
    lines.push(Line::default());
    lines.push(Line::from(Span::styled(
        "Type a message and press Enter. / opens commands, Ctrl+D quits.",
        dim(),
    )));
    if let Some(notice) = &state.project_context {
        lines.push(Line::from(Span::styled(notice.clone(), dim())));
    }
    if let Some(notice) = mcp {
        lines.push(Line::from(Span::styled(notice, dim())));
    }
    lines
}

/// Lines of entry `idx` including the blank row separating it from the
/// previous entry.
fn block(
    state: &AppState,
    cache: &mut ViewCache,
    idx: usize,
    width: usize,
    frame_no: usize,
) -> Vec<Line<'static>> {
    let entry = &state.entries[idx];
    let streaming =
        state.busy && idx + 1 == state.entries.len() && matches!(entry.kind, Kind::Thinking(_));
    let running = matches!(&entry.kind, Kind::Tool(t) if t.status == ToolStatus::Running);
    let frame = if running || streaming { frame_no } else { 0 };
    let fresh = cache
        .entries
        .get(&entry.id)
        .is_some_and(|c| c.rev == entry.rev && c.width == width && c.frame == frame);
    if !fresh {
        let (lines, open_table) = match &entry.kind {
            Kind::Assistant(text) => assistant_view(text, width),
            _ => (entry_lines(entry, width, frame, streaming), None),
        };
        cache.entries.insert(
            entry.id,
            Cached {
                rev: entry.rev,
                width,
                frame,
                lines,
                open_table,
            },
        );
    }
    let lines = &cache.entries[&entry.id].lines;
    let mut out = Vec::with_capacity(lines.len() + 1);
    let prev = idx.checked_sub(1).map(|i| &state.entries[i]);
    if prev.is_some_and(|p| !(compact(p) && compact(entry))) {
        out.push(Line::default());
    }
    out.extend(lines.iter().cloned());
    out
}

/// Decide what this frame writes to the scrollback and what stays live.
///
/// Entries before the first live one are settled and flushed whole, in order.
/// The rest is the live tail; when it is taller than `budget`, its head is
/// flushed too (a long answer scrolls into history while it streams).
/// `settle_all` treats everything as final (used when quitting).
pub fn plan(
    state: &mut AppState,
    cache: &mut ViewCache,
    width: u16,
    budget: usize,
    now: Instant,
    settle_all: bool,
) -> Plan {
    let width = width as usize;
    let frame_no = cache.frame(now);
    let n = state.entries.len();
    if n == 0 {
        let mut tail = welcome(state, budget);
        tail.truncate(budget);
        return Plan {
            scrollback: Vec::new(),
            tail,
        };
    }
    let first_live = if settle_all {
        n
    } else {
        (state.flushed..n).find(|&i| is_live(state, i)).unwrap_or(n)
    };

    let mut scrollback = Vec::new();
    while state.flushed < first_live {
        let lines = block(state, cache, state.flushed, width, frame_no);
        scrollback.extend(lines.into_iter().skip(state.flushed_lines));
        state.flushed += 1;
        state.flushed_lines = 0;
    }

    let mut tail: Vec<Line<'static>> = Vec::new();
    let mut lens: Vec<usize> = Vec::new();
    // Tail index where a table that is still streaming starts, if any.
    let mut open_table: Option<usize> = None;
    // Tail index where the first running tool starts, if any. An open table
    // is always in the last entry, so it never comes before this.
    let mut running_tool: Option<usize> = None;
    for i in state.flushed..n {
        let skip = if i == state.flushed {
            state.flushed_lines
        } else {
            0
        };
        let lines = block(state, cache, i, width, frame_no);
        let before = tail.len();
        if running_tool.is_none()
            && matches!(&state.entries[i].kind, Kind::Tool(t) if t.status == ToolStatus::Running)
        {
            running_tool = Some(before);
        }
        if i + 1 == n
            && let Some(cached) = cache.entries.get(&state.entries[i].id)
            && let Some(at) = cached.open_table
        {
            // `block` may put a separator row ahead of the cached lines.
            let separator = lines.len().saturating_sub(cached.lines.len());
            open_table = (separator + at).checked_sub(skip).map(|at| before + at);
        }
        tail.extend(lines.into_iter().skip(skip));
        lens.push(tail.len() - before);
    }
    if tail.len() > budget {
        let mut excess = tail.len() - budget;
        // A table that is still streaming has no final layout: the next row can
        // widen a column and change every row above it, and lines already in
        // the scrollback can never be redrawn. So none of its rows may be
        // flushed until it is closed; only what comes before it can be. The
        // same goes for a running tool, whose output box keeps changing.
        if let Some(at) = running_tool.or(open_table) {
            excess = excess.min(at);
        }
        scrollback.extend(tail.drain(..excess));
        for len in lens {
            if excess >= len {
                excess -= len;
                state.flushed += 1;
                state.flushed_lines = 0;
            } else {
                state.flushed_lines += excess;
                break;
            }
        }
        // Rows of an open table that still do not fit stay unflushed and out of
        // sight: the live area shows its newest rows, like a window over it.
        if tail.len() > budget {
            tail.drain(..tail.len() - budget);
        }
    }

    // Entries in scrollback never need their lines again.
    let keep_from = state.entries.get(state.flushed).map_or(u64::MAX, |e| e.id);
    cache.entries.retain(|id, _| *id >= keep_from);
    Plan { scrollback, tail }
}

/// An assistant answer as padded lines, plus where a table that is still open
/// at the end of the text starts (see [`markdown::render_held`]).
fn assistant_view(text: &str, width: usize) -> (Vec<Line<'static>>, Option<usize>) {
    let pad = Span::raw("  ");
    let (lines, open_table) = markdown::render_held(text, width.saturating_sub(2));
    let lines = lines
        .into_iter()
        .map(|mut l| {
            l.spans.insert(0, pad.clone());
            l
        })
        .collect();
    (lines, open_table)
}

/// Wrapped lines for one entry (no surrounding blank rows). Settled tool and
/// thinking entries have one fixed compact form.
fn entry_lines(entry: &Entry, width: usize, frame: usize, streaming: bool) -> Vec<Line<'static>> {
    match &entry.kind {
        Kind::User(text) => {
            let bar = Span::styled("▎ ", Style::new().fg(Color::Cyan));
            markdown::render(text, width.saturating_sub(2))
                .into_iter()
                .map(|mut l| {
                    l.spans.insert(0, bar.clone());
                    l
                })
                .collect()
        }
        Kind::Assistant(text) => assistant_view(text, width).0,
        Kind::Thinking(text) => {
            let lead = if streaming { spinner(frame) } else { "✻" };
            let style = dim().add_modifier(Modifier::ITALIC);
            let mut out = vec![Line::from(Span::styled(format!("{lead} thinking"), style))];
            let indent = Span::raw("  ");
            let body = text.trim();
            if !body.is_empty() {
                for raw in body.split('\n') {
                    out.extend(wrap(
                        vec![Span::styled(raw.to_string(), style)],
                        width,
                        std::slice::from_ref(&indent),
                        std::slice::from_ref(&indent),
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

/// `(server, tool)` of an `mcp__<server>__<tool>` tool name.
fn mcp_parts(name: &str) -> Option<(&str, &str)> {
    name.strip_prefix("mcp__")?.split_once("__")
}

/// Name shown in the transcript: `server:tool` for MCP tools, else as is.
fn display_name(name: &str) -> String {
    match mcp_parts(name) {
        Some((server, tool)) => format!("{server}:{tool}"),
        None => name.to_string(),
    }
}

/// `key: value, ...` for an MCP call; strings are quoted, other values are JSON.
fn summarize_mcp_call(input: &serde_json::Value, max: usize) -> String {
    let Some(map) = input.as_object().filter(|m| !m.is_empty()) else {
        return String::new();
    };
    let args: Vec<String> = map
        .iter()
        .map(|(k, v)| match v {
            serde_json::Value::String(s) => {
                format!("{k}: {:?}", s.lines().next().unwrap_or(""))
            }
            other => format!("{k}: {other}"),
        })
        .collect();
    truncate(&args.join(", "), max)
}

/// One-line description of a call's most telling argument.
fn summarize_call(input: &serde_json::Value) -> String {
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

pub fn truncate(s: &str, max: usize) -> String {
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

/// Tool output in a rounded box, indented under the tool header so it reads
/// as part of the call rather than the conversation. At most `max` content
/// rows, then a dim `… +K more lines` for the source lines that did not fit.
fn boxed(
    out: &mut Vec<Line<'static>>,
    source: &[(String, Style)],
    width: usize,
    max: usize,
    title: Option<&str>,
) {
    if source.is_empty() {
        return;
    }
    let indent = "  ";
    let box_w = width.saturating_sub(indent.len()).max(6);
    let inner = box_w - 4;

    let mut rows: Vec<(String, Style)> = Vec::new();
    let mut shown = 0;
    for (text, style) in source {
        let pieces = markdown::hard_wrap(text, inner);
        if rows.len() + pieces.len().max(1) > max && shown > 0 {
            break;
        }
        let room = max - rows.len();
        rows.extend(pieces.into_iter().take(room).map(|p| (p, *style)));
        shown += 1;
        if rows.len() >= max {
            break;
        }
    }
    if shown < source.len() {
        rows.push((format!("… +{} more lines", source.len() - shown), dim()));
    }

    let border = dim();
    let rule = "─".repeat(box_w - 2);
    let top = match title.filter(|t| !t.is_empty()) {
        // `╭─ title ──╮`: the title takes the rule's place, keeping the width.
        Some(t) if box_w >= 8 => {
            // A blank line keeps the title from crowding the tool header.
            out.push(Line::default());
            let t = truncate(t, box_w - 6);
            let fill = (box_w - 5).saturating_sub(t.width());
            vec![
                Span::raw(indent),
                Span::styled("╭─ ", border),
                Span::styled(t, Style::new().fg(Color::Cyan)),
                Span::styled(format!(" {}╮", "─".repeat(fill)), border),
            ]
        }
        _ => vec![Span::raw(indent), Span::styled(format!("╭{rule}╮"), border)],
    };
    out.push(Line::from(top));
    for (text, style) in rows {
        let pad = inner.saturating_sub(text.width());
        out.push(Line::from(vec![
            Span::raw(indent),
            Span::styled("│ ", border),
            Span::styled(text, style),
            Span::raw(" ".repeat(pad)),
            Span::styled(" │", border),
        ]));
    }
    out.push(Line::from(vec![
        Span::raw(indent),
        Span::styled(format!("╰{rule}╯"), border),
    ]));
}

fn styled_lines(text: &str, style_for: &dyn Fn(&str) -> Style) -> Vec<(String, Style)> {
    text.lines()
        .map(|l| (l.to_string(), style_for(l)))
        .collect()
}

/// The diff hunk of an `edit` result: from the first `@@` up to the
/// model-only `New anchors:` block, without the status and file-header lines.
fn edit_hunk(output: &str) -> Vec<(String, Style)> {
    output
        .lines()
        .skip_while(|l| !l.starts_with("@@"))
        .take_while(|l| *l != "New anchors:")
        .map(|l| (l.to_string(), markdown::diff_style(l)))
        .collect()
}

/// What `write` created, as added lines.
fn written_content(input: &serde_json::Value) -> Vec<(String, Style)> {
    written_text(input)
        .lines()
        .map(|l| (format!("+{l}"), Style::new().fg(Color::Green)))
        .collect()
}

fn written_text(input: &serde_json::Value) -> &str {
    input.get("content").and_then(|c| c.as_str()).unwrap_or("")
}

fn tool_lines(t: &ToolEntry, width: usize, frame: usize) -> Vec<Line<'static>> {
    let (lead, lead_style) = match t.status {
        ToolStatus::Running => (spinner(frame), Style::new().fg(Color::Yellow)),
        ToolStatus::Ok => ("●", dim()),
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
            meta = if t.name == "write" && t.status == ToolStatus::Ok {
                // The result is a confirmation sentence; the size is in the call.
                output_meta(written_text(&t.input))
            } else {
                output_meta(out)
            };
            meta.insert(0, ' ');
            if let Some(took) = t.took
                && took >= Duration::from_secs(1)
            {
                meta.push_str(&format!(" · {}", format_duration(took)));
            }
        }
        _ => {}
    }
    let label = display_name(&t.name);
    let header_budget = width.saturating_sub(name_style_len(&label) + meta.width() + 4);
    let summary = if mcp_parts(&t.name).is_some() {
        summarize_mcp_call(&t.input, header_budget.max(10))
    } else {
        truncate(&summarize_call(&t.input), header_budget.max(10))
    };
    let mut out = vec![Line::from(vec![
        Span::styled(format!("{lead} "), lead_style),
        Span::styled(format!("[{label}]"), name_style),
        Span::raw(" "),
        Span::raw(summary),
        Span::styled(meta, dim()),
    ])];

    let output = t.output.as_deref().unwrap_or("");
    match t.status {
        // No count of earlier lines: a running tool reports only an excerpt.
        ToolStatus::Running => boxed(
            &mut out,
            &tail_rows(output, width, OUTPUT_PREVIEW, dim()).0,
            width,
            OUTPUT_PREVIEW,
            box_title(t),
        ),
        ToolStatus::Error if t.name == "bash" => {
            let red = Style::new().fg(Color::Red);
            boxed_tail(&mut out, output, width, ERROR_PREVIEW, red, None);
        }
        ToolStatus::Error if !output.is_empty() => boxed(
            &mut out,
            &styled_lines(output, &|_| Style::new().fg(Color::Red)),
            width,
            ERROR_PREVIEW,
            None,
        ),
        ToolStatus::Error => {}
        ToolStatus::Ok => match t.name.as_str() {
            "edit" => boxed(&mut out, &edit_hunk(output), width, DIFF_PREVIEW, None),
            "write" => boxed(
                &mut out,
                &written_content(&t.input),
                width,
                DIFF_PREVIEW,
                None,
            ),
            "bash" => boxed_tail(&mut out, output, width, OUTPUT_PREVIEW, dim(), box_title(t)),
            "grep" => boxed(
                &mut out,
                &styled_lines(output, &|_| dim()),
                width,
                OUTPUT_PREVIEW,
                None,
            ),
            _ => {}
        },
    }
    out
}

/// The last `max` rows of a command's output, wrapped to fit its box, and how
/// many earlier lines are not shown at all. The end is where builds and tests
/// report their outcome. A carriage return restarts a line, so a progress bar
/// shows its last state.
fn tail_rows(
    output: &str,
    width: usize,
    max: usize,
    style: Style,
) -> (Vec<(String, Style)>, usize) {
    let inner = width.saturating_sub(2).max(6) - 4;
    let lines: Vec<&str> = output.trim_end().lines().collect();
    let mut rows: Vec<(String, Style)> = Vec::new(); // newest first
    let mut hidden = lines.len();
    for line in lines.iter().rev() {
        if rows.len() >= max {
            break;
        }
        let line = line.trim_end_matches('\r');
        let line = line.rsplit('\r').next().unwrap_or(line);
        let pieces = markdown::hard_wrap(line, inner);
        rows.extend(pieces.into_iter().rev().map(|p| (p, style)));
        hidden -= 1;
    }
    rows.truncate(max);
    rows.reverse();
    (rows, hidden)
}

/// Box the end of a finished command's output, under a dim count of the
/// earlier lines that did not fit.
fn boxed_tail(
    out: &mut Vec<Line<'static>>,
    output: &str,
    width: usize,
    max: usize,
    style: Style,
    title: Option<&str>,
) {
    let (mut rows, hidden) = tail_rows(output, width, max, style);
    if hidden > 0 {
        let s = if hidden == 1 { "" } else { "s" };
        rows.insert(0, (format!("… +{hidden} earlier line{s}"), dim()));
    }
    boxed(out, &rows, width, max + 1, title);
}

/// The title of a `bash` call's output box: the model's stated description,
/// else the script the command runs.
fn box_title(t: &ToolEntry) -> Option<&str> {
    if t.name != "bash"
        || t.status == ToolStatus::Error
        || t.output.as_deref().unwrap_or("").is_empty()
    {
        return None;
    }
    let arg = |k: &str| t.input.get(k).and_then(|c| c.as_str());
    arg("description")
        .map(|d| d.lines().next().unwrap_or("").trim())
        .filter(|d| !d.is_empty())
        .or_else(|| arg("command").and_then(executed_file))
}

/// Interpreters whose first non-flag argument is the script they run.
const INTERPRETERS: &[&str] = &[
    "python", "python3", "node", "deno", "bun", "bash", "sh", "zsh", "fish", "ruby", "perl", "php",
    "lua", "Rscript", "pwsh", "tsx", "ts-node",
];

/// The script file a shell command executes, if it runs one: `./build.sh`,
/// `python3 tools/gen.py --fast`, `FOO=1 node app.js`. `None` for other commands.
fn executed_file(command: &str) -> Option<&str> {
    let first = command.lines().next()?;
    let mut words = first
        .split_whitespace()
        .skip_while(|w| w.contains('=') && !w.starts_with('-'));
    let head = words.next()?;
    let looks_like_file = |w: &str| {
        !w.starts_with('-')
            && !w.contains(['|', '&', ';', '>', '<', '$', '`', '\'', '"'])
            && w.rsplit('/').next().is_some_and(|base| base.contains('.'))
    };
    // A relative path is a script by itself. An absolute one may be an
    // interpreter (`/usr/bin/python3 x.py`), so only stop on a script name.
    if head.starts_with("./") || head.starts_with("../") {
        return Some(head);
    }
    if head.starts_with('/') && looks_like_file(head) {
        return Some(head);
    }
    let interp = head.rsplit('/').next()?;
    let interp = interp.trim_end_matches(|c: char| c.is_ascii_digit() || c == '.');
    if !INTERPRETERS.contains(&interp) && !INTERPRETERS.contains(&head) {
        return None;
    }
    // `python -m foo` and `bash -c '...'` run no file.
    for w in words {
        if w == "-m" || w == "-c" || w == "-e" {
            return None;
        }
        if !w.starts_with('-') {
            return looks_like_file(w).then_some(w);
        }
    }
    None
}

fn name_style_len(name: &str) -> usize {
    name.width() + 2
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::AppState;
    use crate::{AuthEntry, AuthSource, CredentialKind, TuiConfig};
    use mot_core::AgentEvent;
    use serde_json::json;
    use std::path::PathBuf;

    fn state() -> AppState {
        AppState::new(&TuiConfig {
            kinds: Vec::new(),
            model: Some(mot_core::ModelRef::new("anthropic", "m")),
            session_id: "s".into(),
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

    fn text(lines: &[Line<'_>]) -> Vec<String> {
        lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect()
    }

    fn step(s: &mut AppState, cache: &mut ViewCache, budget: usize) -> Plan {
        plan(s, cache, 40, budget, Instant::now(), false)
    }

    /// Every line of the transcript, rendered from scratch.
    fn full(s: &AppState) -> Vec<String> {
        let mut cache = ViewCache::default();
        let mut out = Vec::new();
        for i in 0..s.entries.len() {
            out.extend(text(&block(s, &mut cache, i, 40, 0)));
        }
        out
    }

    fn tool_done(
        s: &mut AppState,
        id: &str,
        name: &str,
        input: serde_json::Value,
        out: &str,
        err: bool,
    ) {
        s.apply(AgentEvent::ToolCallStarted {
            id: id.into(),
            name: name.into(),
            input,
        });
        s.apply(AgentEvent::ToolCallFinished {
            id: id.into(),
            output: out.into(),
            is_error: err,
        });
        s.apply(AgentEvent::RunFinished);
    }

    #[test]
    fn settled_entries_flush_once_and_in_order() {
        let mut s = state();
        let mut cache = ViewCache::default();
        s.push_notice("one", false);
        s.push_notice("two", true);
        let p = step(&mut s, &mut cache, 10);
        assert_eq!(text(&p.scrollback), ["· one", "✗ two"]);
        assert!(p.tail.is_empty());
        let p = step(&mut s, &mut cache, 10);
        assert!(p.scrollback.is_empty() && p.tail.is_empty());
        s.push_notice("three", false);
        let p = step(&mut s, &mut cache, 10);
        assert_eq!(text(&p.scrollback), ["· three"]);
    }

    #[test]
    fn a_running_tool_stays_live_and_blocks_later_entries() {
        let mut s = state();
        let mut cache = ViewCache::default();
        s.push_notice("before", false);
        s.apply(AgentEvent::ToolCallStarted {
            id: "a".into(),
            name: "bash".into(),
            input: json!({"command": "sleep 9"}),
        });
        s.push_notice("after", false);
        let p = step(&mut s, &mut cache, 10);
        assert_eq!(text(&p.scrollback), ["· before"]);
        let tail = text(&p.tail);
        assert!(
            tail[0].contains("[bash] sleep 9") && tail[1] == "· after",
            "{tail:?}"
        );
        assert_eq!(s.flushed, 1);

        s.apply(AgentEvent::ToolCallFinished {
            id: "a".into(),
            output: "done".into(),
            is_error: false,
        });
        let p = step(&mut s, &mut cache, 10);
        let flushed = text(&p.scrollback);
        assert!(
            flushed[0].contains("[bash] sleep 9 (1 line)"),
            "{flushed:?}"
        );
        assert_eq!(flushed.last().unwrap(), "· after");
        assert!(p.tail.is_empty());
    }

    #[test]
    fn a_running_tool_shows_its_newest_output_and_never_flushes_it() {
        let mut s = state();
        let mut cache = ViewCache::default();
        s.apply(AgentEvent::ToolCallStarted {
            id: "a".into(),
            name: "bash".into(),
            input: json!({"command": "make"}),
        });
        let output: String = (1..=9).map(|i| format!("row{i}\n")).collect();
        s.apply(AgentEvent::ToolProgress {
            id: "a".into(),
            output: output + "10%\r20%",
        });
        let tail = text(&step(&mut s, &mut cache, 20).tail).join("\n");
        assert!(tail.contains("row9") && tail.contains("20%"), "{tail}");
        assert!(!tail.contains("row1") && !tail.contains("10%"), "{tail}");

        // Too small a budget hides rows, it does not write them out.
        let p = step(&mut s, &mut cache, 3);
        assert!(p.scrollback.is_empty());
        assert_eq!(p.tail.len(), 3);

        s.apply(AgentEvent::ToolCallFinished {
            id: "a".into(),
            output: "done".into(),
            is_error: false,
        });
        let p = step(&mut s, &mut cache, 3);
        let flushed = text(&p.scrollback).join("\n");
        assert!(flushed.contains("[bash] make (1 line)"), "{flushed}");
        assert!(flushed.contains("done") && !flushed.contains("row9"));
    }

    #[test]
    fn separators_between_neighbours_survive_the_flush_boundary() {
        let mut s = state();
        let mut cache = ViewCache::default();
        s.push_notice("note", false);
        s.apply(AgentEvent::TokenDelta("answer".into())); // live (busy)
        let p = step(&mut s, &mut cache, 10);
        assert_eq!(text(&p.scrollback), ["· note"]);
        assert_eq!(
            text(&p.tail),
            ["", "  answer"],
            "separator belongs to the block"
        );
        s.apply(AgentEvent::RunFinished);
        let p = step(&mut s, &mut cache, 10);
        assert_eq!(text(&p.scrollback), ["", "  answer"]);
    }

    #[test]
    fn streaming_overflow_flushes_head_lines_without_gaps_or_duplicates() {
        let mut seed = 12345u32;
        let mut rand = move |n: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) % n
        };
        for budget in [1usize, 2, 3, 5, 8, 40] {
            let mut s = state();
            let mut cache = ViewCache::default();
            let mut written: Vec<String> = Vec::new();
            s.push_notice("head", false);
            s.apply(AgentEvent::TokenDelta("start\n\n".into()));
            for i in 0..60 {
                let delta = match rand(4) {
                    0 => format!("para {i} words words words words\n\n"),
                    1 => format!("word{i} "),
                    2 => "\n\n".to_string(),
                    _ => format!("- item {i}\n"),
                };
                s.apply(AgentEvent::TokenDelta(delta));
                if rand(3) == 0 {
                    let p = step(&mut s, &mut cache, budget);
                    assert!(p.tail.len() <= budget);
                    written.extend(text(&p.scrollback));
                    let mut now = written.clone();
                    now.extend(text(&p.tail));
                    assert_eq!(now, full(&s), "budget {budget}, delta {i}");
                }
            }
            s.apply(AgentEvent::RunFinished);
            let p = step(&mut s, &mut cache, budget);
            written.extend(text(&p.scrollback));
            written.extend(text(&p.tail));
            assert_eq!(written, full(&s), "budget {budget}");
            assert_eq!(s.flushed, s.entries.len() - usize::from(!p.tail.is_empty()));
        }
    }

    #[test]
    fn an_open_table_is_not_flushed_until_it_closes() {
        let mut s = state();
        let mut cache = ViewCache::default();
        let mut written: Vec<String> = Vec::new();
        let budget = 8;
        s.apply(AgentEvent::TokenDelta(
            "intro\n\n| id | text |\n|--:|:--|\n".into(),
        ));
        for i in 1..=30 {
            // Each row is wider than the last, so every new row changes the
            // layout of all the rows above it.
            s.apply(AgentEvent::TokenDelta(format!(
                "| {i} | {} |\n",
                "x".repeat(i)
            )));
            let p = step(&mut s, &mut cache, budget);
            assert!(p.tail.len() <= budget, "row {i}");
            written.extend(text(&p.scrollback));
            let all = full(&s);
            assert_eq!(written[..], all[..written.len()], "row {i}: not a prefix");
            assert!(
                !written.iter().any(|l| l.contains('│') || l.contains('┌')),
                "row {i}: part of the open table reached the scrollback: {written:?}"
            );
            // The live area is a window over the newest rows of the table (the
            // trailing newline of the last row adds a blank line after it).
            let tail = text(&p.tail);
            let last = tail.iter().rev().find(|l| !l.trim().is_empty());
            assert!(last.is_some_and(|l| l.starts_with("  └")), "{tail:?}");
        }

        // Text after the table closes it: now its rows may flush, in their
        // final layout, continuing the same scrollback.
        s.apply(AgentEvent::TokenDelta("\nafter the table\n".into()));
        let p = step(&mut s, &mut cache, budget);
        written.extend(text(&p.scrollback));
        assert!(p.tail.len() <= budget);
        assert_eq!(written[..], full(&s)[..written.len()]);
        assert!(written.iter().any(|l| l.contains('│')), "{written:?}");

        s.apply(AgentEvent::RunFinished);
        let p = step(&mut s, &mut cache, budget);
        written.extend(text(&p.scrollback));
        written.extend(text(&p.tail));
        assert_eq!(written, full(&s));
    }

    #[test]
    fn a_table_that_ends_the_answer_flushes_whole_when_the_run_finishes() {
        let mut s = state();
        let mut cache = ViewCache::default();
        let mut written: Vec<String> = Vec::new();
        s.apply(AgentEvent::TokenDelta(
            "intro\n\n| a | b |\n|--|--|\n".into(),
        ));
        for i in 0..20 {
            s.apply(AgentEvent::TokenDelta(format!(
                "| {i} | {} |\n",
                "y".repeat(i)
            )));
            let p = step(&mut s, &mut cache, 6);
            written.extend(text(&p.scrollback));
        }
        s.apply(AgentEvent::RunFinished);
        let p = step(&mut s, &mut cache, 6);
        written.extend(text(&p.scrollback));
        written.extend(text(&p.tail));
        assert_eq!(written, full(&s));
    }

    #[test]
    fn settle_all_flushes_everything_that_is_still_live() {
        let mut s = state();
        let mut cache = ViewCache::default();
        s.apply(AgentEvent::TokenDelta("partial".into()));
        let p = plan(&mut s, &mut cache, 40, 10, Instant::now(), true);
        assert_eq!(text(&p.scrollback), ["  partial"]);
        assert!(p.tail.is_empty());
    }

    #[test]
    fn clear_resets_the_flush_bookkeeping() {
        let mut s = state();
        let mut cache = ViewCache::default();
        s.push_notice("old", false);
        step(&mut s, &mut cache, 10);
        assert_eq!(s.flushed, 1);
        for c in "/clear".chars() {
            s.handle_key(crossterm::event::KeyEvent::new(
                crossterm::event::KeyCode::Char(c),
                crossterm::event::KeyModifiers::NONE,
            ));
        }
        s.handle_key(crossterm::event::KeyEvent::new(
            crossterm::event::KeyCode::Enter,
            crossterm::event::KeyModifiers::NONE,
        ));
        assert_eq!((s.flushed, s.flushed_lines), (0, 0));
        assert!(s.needs_screen_clear);
        s.push_notice("new", false);
        let p = step(&mut s, &mut cache, 10);
        assert_eq!(
            text(&p.scrollback),
            ["· new"],
            "no stale separator or cache"
        );
    }

    #[test]
    fn empty_transcript_shows_the_header_and_hint_in_the_live_tail() {
        let mut s = state();
        s.entries.clear();
        let mut cache = ViewCache::default();
        let p = step(&mut s, &mut cache, 20);
        let rows = text(&p.tail);
        assert!(
            rows.iter()
                .any(|r| r.contains(&format!("mot v{}", env!("CARGO_PKG_VERSION"))))
        );
        assert!(
            rows.iter()
                .any(|r| r.contains('█') && r.trim_end().ends_with("  anthropic/m (off)"))
        );
        assert!(rows.last().unwrap().contains("/ opens commands"));
        assert!(p.scrollback.is_empty());
        assert_eq!(step(&mut s, &mut cache, 1).tail.len(), 1);
    }

    #[test]
    fn short_terminals_keep_the_hint_and_shrink_the_header_to_one_line() {
        let mut s = state();
        s.entries.clear();
        let mut cache = ViewCache::default();
        let rows = text(&step(&mut s, &mut cache, 4).tail);
        assert_eq!(rows.len(), 3);
        assert!(rows[0].starts_with("mot v"));
        assert!(rows[2].contains("/ opens commands"));
    }

    #[test]
    fn thinking_shows_its_text_under_a_header() {
        let mut s = state();
        s.apply(AgentEvent::ThinkingDelta(
            "one two\n\nthree four five".into(),
        ));
        let lines = entry_lines(&s.entries[0], 40, 0, false);
        assert_eq!(
            text(&lines),
            ["✻ thinking", "  one two", "  ", "  three four five"]
        );

        // A block the API sent without text (omitted display) is just the header.
        let mut s = state();
        s.apply(AgentEvent::ThinkingDelta(String::new()));
        let lines = entry_lines(&s.entries[0], 40, 0, false);
        assert_eq!(text(&lines), ["✻ thinking"]);
    }

    #[test]
    fn thinking_is_spaced_from_tool_calls() {
        let mut s = state();
        tool_done(&mut s, "a", "read", json!({"path": "x"}), "", false);
        s.apply(AgentEvent::ThinkingDelta("hmm".into()));
        tool_done(&mut s, "b", "read", json!({"path": "y"}), "", false);
        let t = full(&s);
        assert_eq!(t[1], "", "{t:?}");
        assert!(t[2].ends_with("thinking"), "{t:?}");
        assert_eq!(t[t.len() - 2], "", "{t:?}");
    }

    #[test]
    fn titled_boxes_get_a_blank_row_on_both_sides() {
        let mut s = state();
        tool_done(&mut s, "a", "bash", json!({"command": "ls"}), "x", false);
        let input = json!({"command": "ls", "description": "List files"});
        tool_done(&mut s, "b", "bash", input, "x", false);
        s.apply(AgentEvent::ThinkingDelta("hmm".into()));
        let t = full(&s);
        // Header, blank, titled box, blank, thinking. Untitled boxes stay compact.
        assert!(t[1].starts_with("  ╭──"), "{t:?}");
        let second = t.iter().rposition(|l| l.contains("[bash]")).unwrap();
        assert_eq!(t[second - 1], "", "{t:?}");
        assert_eq!(t[second + 1], "", "{t:?}");
        assert!(t[second + 2].starts_with("  ╭─ List files"), "{t:?}");
        let think = t.iter().position(|l| l.ends_with("thinking")).unwrap();
        assert_eq!(t[think - 1], "", "{t:?}");
        assert!(t[think - 2].starts_with("  ╰"), "{t:?}");
    }

    /// Rows of a boxed preview, without the indent and border characters.
    fn box_body(t: &[String]) -> Vec<String> {
        t.iter()
            .filter(|l| l.starts_with("  │ "))
            .map(|l| {
                l.trim_start_matches("  │ ")
                    .trim_end_matches(" │")
                    .trim_end()
                    .to_string()
            })
            .collect()
    }

    fn assert_boxed(t: &[String], width: usize) {
        let top = t
            .iter()
            .position(|l| l.starts_with("  ╭"))
            .expect("top border");
        let bottom = t
            .iter()
            .position(|l| l.starts_with("  ╰"))
            .expect("bottom border");
        // Right under the header, or one blank line below it when titled.
        let gap = t[top].starts_with("  ╭─ ");
        assert_eq!(top, 1 + gap as usize, "box placement: {t:?}");
        if gap {
            assert!(t[1].is_empty(), "{t:?}");
        }
        assert_eq!(bottom, t.len() - 1);
        for row in &t[top..=bottom] {
            assert_eq!(row.chars().count(), width, "uniform width: {row:?}");
        }
    }

    #[test]
    fn failed_tools_show_up_to_six_red_lines_in_a_box() {
        let mut s = state();
        let out: String = (1..=9).map(|i| format!("err {i}\n")).collect();
        tool_done(&mut s, "a", "read", json!({"path": "x"}), &out, true);
        let lines = entry_lines(&s.entries[0], 40, 0, false);
        let t = text(&lines);
        assert!(t[0].starts_with("✗ [read] x"));
        assert_boxed(&t, 40);
        let body = box_body(&t);
        assert_eq!(body.len(), 6 + 1, "{t:?}");
        assert_eq!(body[0], "err 1");
        assert_eq!(body[6], "… +3 more lines");
        assert_eq!(lines[2].spans[2].style.fg, Some(Color::Red));
    }

    #[test]
    fn headers_carry_no_expand_arrow() {
        let mut s = state();
        tool_done(&mut s, "a", "read", json!({"path": "f"}), "x\ny", false);
        let t = text(&entry_lines(&s.entries[0], 40, 0, false));
        assert_eq!(t, ["● [read] f (2 lines)"]);
        assert!(!t.concat().contains('▸') && !t.concat().contains('▾'));
    }

    #[test]
    fn edit_boxes_show_only_the_colored_hunk() {
        let mut s = state();
        let out = "Replaced lines 2-2 of f.txt with 1 line(s)\n--- a/f.txt\n+++ b/f.txt\n\
                   @@ -1,3 +1,3 @@\n a\n-b\n+B\n c\nNew anchors:\n2:abcd | B";
        tool_done(&mut s, "a", "edit", json!({"path": "f.txt"}), out, false);
        let l = entry_lines(&s.entries[0], 60, 0, false);
        let t = text(&l);
        assert_eq!(t[0], "● [edit] f.txt (+1 -1)");
        assert_boxed(&t, 60);
        assert_eq!(box_body(&t), ["@@ -1,3 +1,3 @@", " a", "-b", "+B", " c"]);
        let color = |needle: &str| {
            let i = t.iter().position(|x| x.contains(needle)).unwrap();
            l[i].spans[2].style.fg
        };
        assert_eq!(color("-b"), Some(Color::Red));
        assert_eq!(color("+B"), Some(Color::Green));
        assert_eq!(color("@@ -1,3"), Some(Color::Cyan));
        let all = t.concat();
        for noise in ["Replaced", "---", "New anchors", "abcd"] {
            assert!(!all.contains(noise), "{noise}");
        }
    }

    #[test]
    fn long_edit_hunks_stop_at_twelve_rows() {
        let mut s = state();
        let out = format!("@@ -1,1 +1,1 @@\n{}", " x\n".repeat(30));
        tool_done(&mut s, "a", "edit", json!({"path": "f"}), &out, false);
        let body = box_body(&text(&entry_lines(&s.entries[0], 60, 0, false)));
        assert_eq!(body.len(), 12 + 1);
        assert!(body.last().unwrap().starts_with("… +"));
    }

    #[test]
    fn write_boxes_show_the_new_content_as_added_lines() {
        let mut s = state();
        let content: String = (1..=20).map(|i| format!("line {i}\n")).collect();
        tool_done(
            &mut s,
            "a",
            "write",
            json!({"path": "n.txt", "content": content}),
            "Wrote 140 bytes to n.txt",
            false,
        );
        let l = entry_lines(&s.entries[0], 50, 0, false);
        let t = text(&l);
        assert_eq!(
            t[0], "● [write] n.txt (20 lines)",
            "size comes from the call, not the result"
        );
        assert_boxed(&t, 50);
        let body = box_body(&t);
        assert_eq!(body.len(), 12 + 1);
        assert_eq!(body[0], "+line 1");
        assert_eq!(body[12], "… +8 more lines");
        assert_eq!(l[2].spans[2].style.fg, Some(Color::Green));
    }

    #[test]
    fn grep_boxes_its_first_five_lines_and_read_glob_show_none() {
        for (name, boxed) in [("grep", true), ("read", false), ("glob", false)] {
            let mut s = state();
            let out: String = (1..=8).map(|i| format!("row {i}\n")).collect();
            tool_done(&mut s, "a", name, json!({"pattern": "p"}), &out, false);
            let t = text(&entry_lines(&s.entries[0], 40, 0, false));
            if boxed {
                assert_boxed(&t, 40);
                let body = box_body(&t);
                assert_eq!(body.len(), 5 + 1, "{name}: {t:?}");
                assert_eq!(body[4], "row 5");
                assert_eq!(body[5], "… +3 more lines");
            } else {
                assert_eq!(t.len(), 1, "{name}: {t:?}");
            }
        }
    }

    #[test]
    fn finished_bash_keeps_the_end_of_its_output() {
        let out: String = (1..=8).map(|i| format!("row {i}\n")).collect();
        let input = json!({"command": "make"});

        let mut s = state();
        tool_done(&mut s, "a", "bash", input.clone(), &out, false);
        let t = text(&entry_lines(&s.entries[0], 40, 0, false));
        assert_boxed(&t, 40);
        assert_eq!(
            box_body(&t),
            [
                "… +3 earlier lines",
                "row 4",
                "row 5",
                "row 6",
                "row 7",
                "row 8"
            ]
        );

        // Failures keep the end too, where the exit code is.
        let mut s = state();
        let failed = out + "[exit code 1]";
        tool_done(&mut s, "a", "bash", input, &failed, true);
        let lines = entry_lines(&s.entries[0], 40, 0, false);
        let body = box_body(&text(&lines));
        assert_eq!(body.len(), 6 + 1, "{body:?}");
        assert_eq!(body[0], "… +3 earlier lines");
        assert_eq!(body[6], "[exit code 1]");
        assert_eq!(lines[3].spans[2].style.fg, Some(Color::Red));
    }

    #[test]
    fn empty_output_gets_no_box() {
        let mut s = state();
        tool_done(&mut s, "a", "bash", json!({"command": "true"}), "", false);
        assert_eq!(entry_lines(&s.entries[0], 40, 0, false).len(), 1);
    }

    #[test]
    fn executed_scripts_title_the_output_box() {
        let mut s = state();
        tool_done(
            &mut s,
            "a",
            "bash",
            json!({"command": "python3 tools/gen.py --fast"}),
            "ok",
            false,
        );
        let t = text(&entry_lines(&s.entries[0], 40, 0, false));
        assert_boxed(&t, 40);
        assert!(t[2].starts_with("  ╭─ tools/gen.py ─"), "{t:?}");

        let mut s = state();
        tool_done(
            &mut s,
            "a",
            "bash",
            json!({"command": "ls -la"}),
            "ok",
            false,
        );
        let t = text(&entry_lines(&s.entries[0], 40, 0, false));
        assert!(t[1].starts_with("  ╭──"), "{t:?}");

        // The stated description wins over the script name.
        let mut s = state();
        let input = json!({"command": "./ci.sh", "description": "Run the CI checks"});
        tool_done(&mut s, "a", "bash", input, "ok", false);
        let t = text(&entry_lines(&s.entries[0], 40, 0, false));
        assert_boxed(&t, 40);
        assert!(t[0].contains("[bash] ./ci.sh"), "{t:?}");
        assert!(t[2].starts_with("  ╭─ Run the CI checks ─"), "{t:?}");
    }

    #[test]
    fn executed_file_finds_the_script_a_command_runs() {
        for (cmd, want) in [
            ("./build.sh --release", Some("./build.sh")),
            ("FOO=1 node app.js", Some("app.js")),
            ("/usr/bin/python3 -u x.py", Some("x.py")),
            ("bash scripts/ci.sh", Some("scripts/ci.sh")),
            ("python -m pytest", None),
            ("bash -c 'echo hi'", None),
            ("cargo test", None),
            ("ls src", None),
        ] {
            assert_eq!(executed_file(cmd), want, "{cmd}");
        }
    }

    #[test]
    fn running_tools_show_only_the_header() {
        let mut s = state();
        s.apply(AgentEvent::ToolCallStarted {
            id: "a".into(),
            name: "bash".into(),
            input: json!({"command": "ls"}),
        });
        assert_eq!(entry_lines(&s.entries[0], 40, 0, false).len(), 1);
    }

    #[test]
    fn long_preview_lines_wrap_within_the_row_budget() {
        let mut s = state();
        let out = "x".repeat(200);
        tool_done(&mut s, "a", "bash", json!({"command": "c"}), &out, false);
        let t = text(&entry_lines(&s.entries[0], 30, 0, false));
        assert_boxed(&t, 30);
        assert!(box_body(&t).len() <= 5 + 1, "{t:?}");
    }

    #[test]
    fn summarize_call_picks_the_most_telling_argument() {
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
    fn mcp_calls_show_server_and_tool_with_readable_arguments() {
        assert_eq!(display_name("mcp__everything__echo"), "everything:echo");
        assert_eq!(display_name("mcp__my_srv__get__x"), "my_srv:get__x");
        assert_eq!(display_name("read"), "read");
        assert_eq!(
            summarize_mcp_call(&json!({"message": "Hello", "n": 2}), 80),
            r#"message: "Hello", n: 2"#
        );
        assert_eq!(summarize_mcp_call(&json!({}), 80), "");
    }
}
