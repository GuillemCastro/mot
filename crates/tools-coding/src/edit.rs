//! `edit`: replace or insert lines addressed by hash anchors.
//!
//! The caller names every line it replaces, so a change anywhere in the range
//! since it was read is caught, not only at the endpoints. The file is re-read
//! and all anchors are verified before anything is written. On any mismatch
//! nothing is touched and the current lines (with fresh anchors) are returned
//! so the model can retry.

use std::collections::BTreeSet;
use std::sync::Arc;

use async_trait::async_trait;
use mot_core::{Access, Tool, ToolContext, ToolError, ToolSpec};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::CodingConfig;
use crate::fsutil::{BINARY_PROBE_BYTES, atomic_write, io_error, looks_binary};
use crate::lines::{self, Line, detect_eol, push_anchored, spans};
use crate::paths::{self, Workspace};

/// Context lines shown around the requested range in a rejection.
const STALE_CONTEXT: usize = 3;
/// Stale anchors listed one by one in a rejection.
const MAX_LISTED: usize = 5;
/// Context lines shown around a diff hunk.
const DIFF_CONTEXT: usize = 2;
/// Unchanged lines anchored on each side of the edit in the result.
const ANCHOR_CONTEXT: usize = 3;

pub struct EditTool {
    config: Arc<CodingConfig>,
}

impl EditTool {
    pub fn new(config: Arc<CodingConfig>) -> Self {
        Self { config }
    }
}

// Unknown fields are errors: ignoring an `end_anchor` would edit fewer lines
// than the model meant.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    path: String,
    anchors: Vec<String>,
    replacement: String,
    #[serde(default)]
    insert_after: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Anchor {
    line: usize,
    hash: u16,
}

fn parse_anchor(raw: &str) -> Result<Anchor, ToolError> {
    let bad = || {
        ToolError::InvalidInput(format!(
            "{raw:?} is not a `line:hash` anchor like \"12:9a1f\" (copy it from read or grep output)"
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

/// Anchors of consecutive lines, in order. Never empty.
fn parse_anchors(raw: &[String]) -> Result<Vec<Anchor>, ToolError> {
    let anchors = raw
        .iter()
        .map(|a| parse_anchor(a))
        .collect::<Result<Vec<_>, _>>()?;
    if anchors.is_empty() {
        return Err(ToolError::InvalidInput(
            "anchors needs at least one `line:hash` anchor".into(),
        ));
    }
    for pair in anchors.windows(2) {
        let (prev, next) = (pair[0].line, pair[1].line);
        if next - 1 != prev {
            // Only a gap can hide unread lines, not a reversed or repeated anchor.
            let hint = if next > prev {
                ". Read any lines you have not seen"
            } else {
                ""
            };
            return Err(ToolError::InvalidInput(format!(
                "anchors must name every line of the range in order: line {prev} is followed by \
                 line {next}{hint}"
            )));
        }
    }
    Ok(anchors)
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

fn is_current(anchor: &Anchor, buf: &[u8], file_lines: &[Line]) -> bool {
    file_lines
        .get(anchor.line - 1)
        .is_some_and(|line| lines::hash(line.content(buf)) == anchor.hash)
}

/// Explains which of `anchors` are stale and shows the whole range as it is
/// now, since a retry has to name all of it.
fn rejection(
    shown: &str,
    buf: &[u8],
    file_lines: &[Line],
    anchors: &[Anchor],
    stale: &[&Anchor],
) -> ToolError {
    let total = file_lines.len();
    let mut msg =
        format!("Edit rejected: {shown} no longer matches your anchors. No changes were made.\n");
    for a in stale.iter().take(MAX_LISTED) {
        let (n, hash) = (a.line, a.hash);
        msg.push_str(&match file_lines.get(n - 1) {
            Some(line) => format!(
                "- anchor {n}:{hash:04x} is stale: line {n} is now {}\n",
                lines::anchor(n, line.content(buf))
            ),
            None => {
                format!("- anchor {n}:{hash:04x} is out of range: the file has {total} lines\n")
            }
        });
    }
    if stale.len() > MAX_LISTED {
        msg.push_str(&format!(
            "- and {} more anchors do not match\n",
            stale.len() - MAX_LISTED
        ));
    }

    let (first, last) = (anchors[0].line, anchors[anchors.len() - 1].line);
    let lo = first.saturating_sub(1 + STALE_CONTEXT);
    let mut show: BTreeSet<usize> = (lo..last.saturating_add(STALE_CONTEXT).min(total)).collect();
    if last > total {
        show.extend(total.saturating_sub(2 * STALE_CONTEXT)..total);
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
    msg.push_str("Review the current lines, then retry with their anchors.");
    ToolError::Failed(msg)
}

#[async_trait]
impl Tool for EditTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "edit".into(),
            description: "Edit an existing file by line anchors from `read`/`grep` output \
                (`<line>:<hash>`). Replaces the lines named in `anchors` with `replacement`; an \
                empty replacement deletes them. To change several lines, pass the anchor of every \
                line in the range, in order, not just the first and last. With \
                `insert_after: true`, pass one anchor: `replacement` is inserted after it and \
                nothing is removed. All anchors are verified against the file on disk first; if \
                any is stale nothing is changed and the current lines with fresh anchors are \
                returned. After an edit the result lists current anchors for the new lines and \
                their neighbours; other lines below keep their hashes but shift by the \
                line-count change."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path, relative to the working directory"},
                    "anchors": {"type": "array", "items": {"type": "string"}, "minItems": 1, "description": "Anchor of every line to replace, consecutive and in order, e.g. [\"12:9a1f\", \"13:04be\", \"14:c301\"]"},
                    "replacement": {"type": "string", "description": "New text; lines separated by \\n. Empty string deletes the lines."},
                    "insert_after": {"type": "boolean", "description": "Insert after the single anchor instead of replacing (default false)"}
                },
                "required": ["path", "anchors", "replacement"]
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
        let anchors = parse_anchors(&input.anchors)?;
        let (start, end) = (anchors[0], anchors[anchors.len() - 1]);
        let new_lines = replacement_lines(&input.replacement);
        if input.insert_after {
            if new_lines.is_empty() {
                return Err(ToolError::InvalidInput(
                    "insert_after needs a non-empty replacement".into(),
                ));
            }
            if anchors.len() > 1 {
                return Err(ToolError::InvalidInput(
                    "insert_after takes one anchor: the line to insert after".into(),
                ));
            }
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

        let stale: Vec<&Anchor> = anchors
            .iter()
            .filter(|a| !is_current(a, &buf, &file_lines))
            .collect();
        if !stale.is_empty() {
            return Err(rejection(&shown, &buf, &file_lines, &anchors, &stale));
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
    let ctx = |i: usize| String::from_utf8_lossy(file_lines[i].content(buf));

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
    for i in first..first + old_count {
        out.push_str(&format!("-{}\n", ctx(i)));
    }
    for line in new_lines {
        out.push_str(&format!("+{line}\n"));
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
        for (n, line) in new_lines.iter().enumerate() {
            push_anchored(&mut out, first + 1 + n, line.as_bytes());
            out.push('\n');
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
