//! `edit`: replace or insert lines addressed by hash anchors.
//!
//! The file is re-read and both anchors are verified against fresh hashes
//! before anything is written. On any mismatch nothing is touched and the
//! current lines (with fresh anchors) are returned so the model can retry.

use std::collections::BTreeSet;
use std::sync::Arc;

use async_trait::async_trait;
use mot_core::{Access, Tool, ToolContext, ToolError, ToolSpec};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::CodingConfig;
use crate::fsutil::{BINARY_PROBE_BYTES, atomic_write, io_error, looks_binary};
use crate::lines::{self, Line, detect_eol, display, push_anchored, spans};
use crate::paths::{self, Workspace};

/// Context lines shown around a stale anchor and around a diff hunk.
const STALE_CONTEXT: usize = 3;
const DIFF_CONTEXT: usize = 2;
const MAX_DIFF_LINES: usize = 40;
/// Unchanged lines anchored on each side of the edit in the result.
const ANCHOR_CONTEXT: usize = 3;
const MAX_ANCHOR_LINES: usize = 20;

pub struct EditTool {
    config: Arc<CodingConfig>,
}

impl EditTool {
    pub fn new(config: Arc<CodingConfig>) -> Self {
        Self { config }
    }
}

#[derive(Deserialize)]
struct Input {
    path: String,
    start_anchor: String,
    end_anchor: Option<String>,
    replacement: String,
    #[serde(default)]
    insert_after: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Anchor {
    line: usize,
    hash: u16,
}

fn parse_anchor(field: &str, raw: &str) -> Result<Anchor, ToolError> {
    let bad = || {
        ToolError::InvalidInput(format!(
            "{field} {raw:?} is not a `line:hash` anchor like \"12:9a1f\" (copy it from read or grep output)"
        ))
    };
    // Tolerate a pasted `12:9a1f | content`.
    let token = raw.split_whitespace().next().ok_or_else(bad)?;
    let (line, hash) = token.split_once(':').ok_or_else(bad)?;
    let line: usize = line.parse().map_err(|_| bad())?;
    if line == 0 || hash.len() != 4 {
        return Err(bad());
    }
    let hash = u16::from_str_radix(hash, 16).map_err(|_| bad())?;
    Ok(Anchor { line, hash })
}

/// Replacement text as lines. `""` is no lines (delete); one trailing newline
/// is ignored; `\r\n` is accepted.
fn replacement_lines(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    text.strip_suffix('\n')
        .unwrap_or(text)
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect()
}

enum Problem {
    Stale {
        field: &'static str,
        anchor: Anchor,
        /// Anchor the line has now.
        actual: String,
    },
    OutOfBounds {
        field: &'static str,
        anchor: Anchor,
        total: usize,
    },
}

fn check(field: &'static str, anchor: Anchor, buf: &[u8], file_lines: &[Line]) -> Option<Problem> {
    match file_lines.get(anchor.line - 1) {
        None => Some(Problem::OutOfBounds {
            field,
            anchor,
            total: file_lines.len(),
        }),
        Some(line) => {
            let content = line.content(buf);
            (lines::hash(content) != anchor.hash).then(|| Problem::Stale {
                field,
                anchor,
                actual: lines::anchor(anchor.line, content),
            })
        }
    }
}

fn rejection(shown: &str, buf: &[u8], file_lines: &[Line], problems: &[Problem]) -> ToolError {
    let mut msg =
        format!("Edit rejected: {shown} no longer matches your anchors. No changes were made.\n");
    let mut show: BTreeSet<usize> = BTreeSet::new();
    for p in problems {
        match p {
            Problem::Stale {
                field,
                anchor,
                actual,
            } => {
                msg.push_str(&format!(
                    "- {field} {}:{:04x} is stale: line {} is now {actual}\n",
                    anchor.line, anchor.hash, anchor.line
                ));
                let lo = anchor.line.saturating_sub(1 + STALE_CONTEXT);
                show.extend(lo..(anchor.line + STALE_CONTEXT).min(file_lines.len()));
            }
            Problem::OutOfBounds {
                field,
                anchor,
                total,
            } => {
                msg.push_str(&format!(
                    "- {field} {}:{:04x} is out of range: the file has {total} lines\n",
                    anchor.line, anchor.hash
                ));
                show.extend(total.saturating_sub(2 * STALE_CONTEXT)..*total);
            }
        }
    }
    msg.push_str("Current lines:\n");
    let mut prev: Option<usize> = None;
    for &i in &show {
        if prev.is_some_and(|p| i > p + 1) {
            msg.push_str("...\n");
        }
        push_anchored(&mut msg, i + 1, file_lines[i].content(buf));
        msg.push('\n');
        prev = Some(i);
    }
    if show.is_empty() {
        msg.push_str("(file is empty)\n");
    }
    msg.push_str("Retry with the current anchors.");
    ToolError::Failed(msg)
}

#[async_trait]
impl Tool for EditTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "edit".into(),
            description: "Edit an existing file by line anchors from `read`/`grep` output \
                (`<line>:<hash>`). Replaces lines start_anchor..=end_anchor (end_anchor defaults \
                to start_anchor) with `replacement`; an empty replacement deletes them. With \
                `insert_after: true`, inserts `replacement` after end_anchor instead and removes \
                nothing. Both anchors are verified against the file on disk first; if either is \
                stale nothing is changed and the current lines with fresh anchors are returned. \
                After an edit the result lists current anchors for the new lines and their \
                 neighbours; other lines below keep their hashes but shift by the line-count change."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path, relative to the working directory"},
                    "start_anchor": {"type": "string", "description": "First line to replace, e.g. \"12:9a1f\""},
                    "end_anchor": {"type": "string", "description": "Last line to replace, e.g. \"15:c301\" (default: start_anchor)"},
                    "replacement": {"type": "string", "description": "New text; lines separated by \\n. Empty string deletes the range."},
                    "insert_after": {"type": "boolean", "description": "Insert after end_anchor instead of replacing (default false)"}
                },
                "required": ["path", "start_anchor", "replacement"]
            }),
        }
    }

    async fn access(&self, input: &Value, ctx: &ToolContext) -> Result<Vec<Access>, ToolError> {
        let input: Input = crate::parse_input(input.clone())?;
        let target =
            paths::path_resource(ctx, self.config.allow_outside_cwd, Some(&input.path), None)
                .await?;
        Ok(vec![Access::Write(target)])
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> Result<String, ToolError> {
        let input: Input = crate::parse_input(input)?;
        let start = parse_anchor("start_anchor", &input.start_anchor)?;
        let end = match &input.end_anchor {
            Some(raw) => parse_anchor("end_anchor", raw)?,
            None => start,
        };
        if end.line < start.line {
            return Err(ToolError::InvalidInput(format!(
                "end_anchor line {} is before start_anchor line {}",
                end.line, start.line
            )));
        }
        let new_lines = replacement_lines(&input.replacement);
        if input.insert_after && new_lines.is_empty() {
            return Err(ToolError::InvalidInput(
                "insert_after needs a non-empty replacement".into(),
            ));
        }

        let ws = Workspace::new(&ctx.cwd, self.config.allow_outside_cwd).await?;
        let path = ws.resolve(&input.path).await?;
        let shown = ws.display(&path);
        if ctx.cancel.is_cancelled() {
            return Err(ToolError::Cancelled);
        }

        let buf = tokio::fs::read(&path)
            .await
            .map_err(|e| io_error("read", &path, e))?;
        if looks_binary(&buf[..buf.len().min(BINARY_PROBE_BYTES)]) {
            return Err(ToolError::Failed(format!(
                "{shown} looks like a binary file; not editing it"
            )));
        }
        let file_lines = spans(&buf);

        let mut problems: Vec<Problem> = Vec::new();
        problems.extend(check("start_anchor", start, &buf, &file_lines));
        if end != start {
            problems.extend(check("end_anchor", end, &buf, &file_lines));
        }
        if !problems.is_empty() {
            return Err(rejection(&shown, &buf, &file_lines, &problems));
        }

        // Splice. `first` is the 0-based index of the first old line affected.
        let eol = detect_eol(&buf);
        let joined = new_lines.join(std::str::from_utf8(eol).unwrap_or("\n"));
        let (first, old_count, cut_start, cut_end, inserted) = if input.insert_after {
            let last = file_lines[end.line - 1];
            if last.has_terminator() {
                let mut ins = joined.clone().into_bytes();
                ins.extend_from_slice(eol);
                (end.line, 0, last.next, last.next, ins)
            } else {
                // Final line has no newline: add one, keep the file unterminated.
                let mut ins = eol.to_vec();
                ins.extend_from_slice(joined.as_bytes());
                (end.line, 0, last.end, last.end, ins)
            }
        } else {
            let first_line = file_lines[start.line - 1];
            let last_line = file_lines[end.line - 1];
            let mut ins = joined.clone().into_bytes();
            if !new_lines.is_empty() {
                // Keep the replaced range's own terminator (possibly none).
                ins.extend_from_slice(&buf[last_line.end..last_line.next]);
            }
            (
                start.line - 1,
                end.line - start.line + 1,
                first_line.start,
                last_line.next,
                ins,
            )
        };

        let mut updated = Vec::with_capacity(buf.len() - (cut_end - cut_start) + inserted.len());
        updated.extend_from_slice(&buf[..cut_start]);
        updated.extend_from_slice(&inserted);
        updated.extend_from_slice(&buf[cut_end..]);

        if updated == buf {
            return Ok(format!(
                "No changes: {shown} already matches the replacement."
            ));
        }

        let perms = tokio::fs::metadata(&path)
            .await
            .ok()
            .map(|m| m.permissions());
        atomic_write(&path, &updated, perms)
            .await
            .map_err(|e| io_error("write", &path, e))?;

        Ok(summary(
            &shown,
            &buf,
            &file_lines,
            first,
            old_count,
            &new_lines,
        ))
    }
}

/// Unified-diff style summary plus the fresh anchors of the new lines.
fn summary(
    shown: &str,
    buf: &[u8],
    file_lines: &[Line],
    first: usize,
    old_count: usize,
    new_lines: &[&str],
) -> String {
    let before = first.min(DIFF_CONTEXT);
    let after = (file_lines.len() - (first + old_count)).min(DIFF_CONTEXT);
    let hunk_start = first - before + 1;
    let ctx = |i: usize| display(file_lines[i].content(buf), 300);

    let mut out = if old_count == 0 {
        format!(
            "Inserted {} line(s) after line {first} of {shown}\n",
            new_lines.len()
        )
    } else {
        format!(
            "Replaced lines {}-{} of {shown} with {} line(s)\n",
            first + 1,
            first + old_count,
            new_lines.len()
        )
    };
    out.push_str(&format!("--- a/{shown}\n+++ b/{shown}\n"));
    out.push_str(&format!(
        "@@ -{hunk_start},{} +{hunk_start},{} @@\n",
        before + old_count + after,
        before + new_lines.len() + after
    ));
    for i in first - before..first {
        out.push_str(&format!(" {}\n", ctx(i)));
    }
    for (n, i) in (first..first + old_count).enumerate() {
        if n == MAX_DIFF_LINES {
            out.push_str(&format!("-... ({} more removed)\n", old_count - n));
            break;
        }
        out.push_str(&format!("-{}\n", ctx(i)));
    }
    for (n, line) in new_lines.iter().enumerate() {
        if n == MAX_DIFF_LINES {
            out.push_str(&format!("+... ({} more added)\n", new_lines.len() - n));
            break;
        }
        out.push_str(&format!("+{}\n", display(line.as_bytes(), 300)));
    }
    let tail_from = first + old_count;
    for i in tail_from..tail_from + after {
        out.push_str(&format!(" {}\n", ctx(i)));
    }

    // Current anchors for the edited region and its neighbours, numbered as in
    // the file now, so a follow-up edit needs no re-read.
    let delta = new_lines.len() as isize - old_count as isize;
    let a_before = first.min(ANCHOR_CONTEXT);
    let a_after = (file_lines.len() - tail_from).min(ANCHOR_CONTEXT);
    if !new_lines.is_empty() || a_before + a_after > 0 {
        out.push_str("New anchors:\n");
        for (i, line) in file_lines[first - a_before..first].iter().enumerate() {
            push_anchored(&mut out, first - a_before + i + 1, line.content(buf));
            out.push('\n');
        }
        for (n, line) in new_lines.iter().take(MAX_ANCHOR_LINES).enumerate() {
            push_anchored(&mut out, first + 1 + n, line.as_bytes());
            out.push('\n');
        }
        if new_lines.len() > MAX_ANCHOR_LINES {
            out.push_str(&format!(
                "... ({} more)\n",
                new_lines.len() - MAX_ANCHOR_LINES
            ));
        }
        for k in 0..a_after {
            let new_no = (tail_from + k) as isize + delta + 1;
            push_anchored(
                &mut out,
                new_no as usize,
                file_lines[tail_from + k].content(buf),
            );
            out.push('\n');
        }
    }
    if delta != 0 && tail_from < file_lines.len() {
        out.push_str(&format!(
            "Lines after this edit moved by {delta:+}: their hashes are unchanged, only the line number shifts by {delta:+}.\n"
        ));
    }
    out.trim_end().to_string()
}
