//! `read`: hash-anchored file reading.

use std::borrow::Cow;
use std::sync::Arc;

use async_trait::async_trait;
use memchr::memchr;
use mot_core::{Access, Tool, ToolContext, ToolError, ToolSpec};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::fs::File;
use tokio::io::AsyncReadExt;

use crate::CodingConfig;
use crate::fsutil::{BINARY_PROBE_BYTES, io_error, looks_binary};
use crate::lines::{LineHasher, floor_char};
use crate::paths::{self, Workspace};

const DEFAULT_LIMIT: usize = 500;
const CHUNK: usize = 64 * 1024;
/// Room kept on each page for the note that says where the next one starts.
const NOTE_RESERVE: usize = 128;

pub struct ReadTool {
    config: Arc<CodingConfig>,
}

impl ReadTool {
    pub fn new(config: Arc<CodingConfig>) -> Self {
        Self { config }
    }
}

#[derive(Deserialize)]
struct Input {
    path: String,
    offset: Option<usize>,
    limit: Option<usize>,
    column: Option<usize>,
}

#[async_trait]
impl Tool for ReadTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "read".into(),
            description: "Read a text file. Every line is prefixed `<line>:<hash> | `, e.g. \
                `12:9a1f | fn main() {`; pass those `line:hash` anchors to `edit` to change lines. \
                Reads up to `limit` lines (default 500) starting at 1-indexed `offset`. When \
                more follows, a note gives the `offset` and `column` to continue from."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path, relative to the working directory"},
                    "offset": {"type": "integer", "minimum": 1, "description": "First line to read (1-indexed, default 1)"},
                    "limit": {"type": "integer", "minimum": 1, "description": "Maximum lines to read (default 500)"},
                    "column": {"type": "integer", "minimum": 1, "description": "Byte to start from in the first line (1-indexed, default 1)"}
                },
                "required": ["path"]
            }),
        }
    }

    async fn access(&self, input: &Value, ctx: &ToolContext) -> Result<Vec<Access>, ToolError> {
        let input: Input = crate::parse_input(input.clone())?;
        let target = paths::path_resource(
            ctx,
            self.config.allow_outside_cwd,
            Some(&input.path),
            Some(&self.config.read_roots),
        )
        .await?;
        Ok(vec![Access::Read(target)])
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> Result<String, ToolError> {
        let input: Input = crate::parse_input(input)?;
        let ws = Workspace::new(&ctx.cwd, self.config.allow_outside_cwd).await?;
        let path = ws
            .resolve_for_read(&input.path, &self.config.read_roots)
            .await?;
        let shown = ws.display(&path);

        let offset = input.offset.unwrap_or(1).max(1);
        let limit = input.limit.unwrap_or(DEFAULT_LIMIT).max(1);
        let column = input.column.unwrap_or(1).max(1);

        let mut file = File::open(&path)
            .await
            .map_err(|e| io_error("read", &path, e))?;
        let meta = file
            .metadata()
            .await
            .map_err(|e| io_error("read", &path, e))?;
        if meta.is_dir() {
            return Err(ToolError::Failed(format!(
                "{shown} is a directory; use glob to list files"
            )));
        }

        let mut page = Page::new(offset, column, limit, self.max_output_bytes());
        let mut buf = vec![0u8; CHUNK];
        let mut unprobed = BINARY_PROBE_BYTES;
        while page.next.is_none() {
            if ctx.cancel.is_cancelled() {
                return Err(ToolError::Cancelled);
            }
            let n = file
                .read(&mut buf)
                .await
                .map_err(|e| io_error("read", &path, e))?;
            if n == 0 {
                page.finish_file()?;
                break;
            }
            let probe = n.min(unprobed);
            if looks_binary(&buf[..probe]) {
                return Err(ToolError::Failed(format!(
                    "{shown} looks like a binary file (NUL byte found); not reading it"
                )));
            }
            unprobed -= probe;
            page.push(&buf[..n])?;
        }

        let lines = page.line_no - 1;
        let mut out = page.out;
        if out.is_empty() {
            // Only reachable at the end of the file.
            if lines == 0 {
                return Ok(format!("{shown} is empty"));
            }
            return Err(ToolError::Failed(format!(
                "offset {offset} is past the end of {shown} ({lines} lines)"
            )));
        }
        if let Some((offset, column)) = page.next {
            out.push_str(&format!(
                "\n[more follows, continue with offset={offset} column={column}]"
            ));
        }
        Ok(out)
    }
}

/// Builds one page of output from file chunks. Holds at most about one page
/// in memory, however long the file or its lines are.
struct Page {
    offset: usize,
    column: usize,
    end_line: usize,
    budget: usize,
    out: String,
    /// Where the next page starts. Set as soon as this one is complete.
    next: Option<(usize, usize)>,

    /// Number of the line being read.
    line_no: usize,
    /// The current line has at least one byte.
    started: bool,
    /// A `\r` that is content unless a `\n` comes next.
    held_cr: bool,
    hasher: LineHasher,
    /// Content bytes of the current line so far.
    len: usize,
    /// Its content from `kept_from()` on, as far as a page could show it.
    kept: Vec<u8>,
}

impl Page {
    fn new(offset: usize, column: usize, limit: usize, max_bytes: usize) -> Self {
        Self {
            offset,
            column,
            end_line: (offset - 1).saturating_add(limit),
            budget: max_bytes.saturating_sub(NOTE_RESERVE),
            out: String::new(),
            next: None,
            line_no: 1,
            started: false,
            held_cr: false,
            hasher: LineHasher::default(),
            len: 0,
            kept: Vec::new(),
        }
    }

    fn push(&mut self, mut data: &[u8]) -> Result<(), ToolError> {
        while !data.is_empty() && self.next.is_none() {
            if self.line_no > self.end_line {
                self.next = Some((self.line_no, 1));
                break;
            }
            let newline = memchr(b'\n', data);
            let content = &data[..newline.unwrap_or(data.len())];
            self.started = true;
            if self.line_no >= self.offset {
                self.add_content(content);
            }
            let Some(i) = newline else { break };
            self.finish_line()?;
            data = &data[i + 1..];
        }
        Ok(())
    }

    /// The file ended. An unterminated last line is a line too.
    fn finish_file(&mut self) -> Result<(), ToolError> {
        if !self.started {
            return Ok(());
        }
        if self.held_cr {
            self.add_bytes(b"\r");
        }
        self.finish_line()
    }

    fn add_content(&mut self, content: &[u8]) {
        if content.is_empty() {
            return;
        }
        if self.held_cr {
            self.add_bytes(b"\r");
        }
        let rest = content.strip_suffix(b"\r");
        self.held_cr = rest.is_some();
        self.add_bytes(rest.unwrap_or(content));
    }

    fn add_bytes(&mut self, bytes: &[u8]) {
        self.hasher.update(bytes);
        let skip = self.kept_from().saturating_sub(self.len).min(bytes.len());
        // A few bytes over the budget prove that the line does not fit.
        let room = (self.budget + 8).saturating_sub(self.kept.len());
        self.kept.extend(bytes[skip..].iter().take(room));
        self.len += bytes.len();
        // It starts the next page, so the rest of it is not needed.
        if !self.out.is_empty() && self.out.len() + self.kept.len() > self.budget {
            self.next = Some((self.line_no, 1));
        }
    }

    /// Bytes before this one are not shown. Includes the 3 bytes before
    /// `column`, which may belong to the same character.
    fn kept_from(&self) -> usize {
        if self.line_no == self.offset {
            (self.column - 1).saturating_sub(3)
        } else {
            0
        }
    }

    fn finish_line(&mut self) -> Result<(), ToolError> {
        if self.line_no >= self.offset && self.next.is_none() {
            self.show_line()?;
        }
        self.line_no += 1;
        self.started = false;
        self.held_cr = false;
        self.hasher = LineHasher::default();
        self.len = 0;
        self.kept.clear();
        Ok(())
    }

    fn show_line(&mut self) -> Result<(), ToolError> {
        let kept_from = self.kept_from();
        let mut start = 0;
        if self.line_no == self.offset {
            if self.column > self.len.max(1) {
                return Err(ToolError::Failed(format!(
                    "column {} is past the end of line {} ({} bytes)",
                    self.column, self.line_no, self.len
                )));
            }
            start = floor_char(&self.kept, self.column - 1 - kept_from);
        }
        let kept = &self.kept[start..];
        let start = kept_from + start;

        let mut prefix = format!("{}:{:04x} | ", self.line_no, self.hasher.finish());
        if !self.out.is_empty() {
            prefix.insert(0, '\n');
        }
        let room = self.budget.saturating_sub(self.out.len() + prefix.len());
        let text = String::from_utf8_lossy(kept);
        if start + kept.len() == self.len && text.len() <= room {
            self.out.push_str(&prefix);
            self.out.push_str(&text);
            return Ok(());
        }
        if !self.out.is_empty() {
            self.next = Some((self.line_no, 1));
            return Ok(());
        }

        // The line alone is longer than a page, so cut inside it.
        let mut cut = floor_char(kept, room);
        let mut text = String::from_utf8_lossy(&kept[..cut]);
        if matches!(text, Cow::Owned(_)) {
            // An invalid byte is shown as a 3-byte replacement character.
            cut = floor_char(kept, room / 3);
            text = String::from_utf8_lossy(&kept[..cut]);
        }
        self.out.push_str(&prefix);
        self.out.push_str(&text);
        self.next = Some((self.line_no, start + cut + 1));
        Ok(())
    }
}
