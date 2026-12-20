//! `read`: hash-anchored file reading.

use std::sync::Arc;

use async_trait::async_trait;
use memchr::memchr_iter;
use mot_core::{Access, Tool, ToolContext, ToolError, ToolSpec};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::fs::File;
use tokio::io::AsyncReadExt;

use crate::fsutil::{BINARY_PROBE_BYTES, io_error, looks_binary};
use crate::lines::{push_anchored, spans};
use crate::paths::{self, Workspace};
use crate::{CodingConfig, MAX_RESULT_BYTES};

const DEFAULT_LIMIT: usize = 500;
const MAX_LIMIT: usize = 10_000;
/// Reading stops with an error past this size when the requested window has
/// still not been reached (e.g. a multi-gigabyte single-line file).
const MAX_READ_BYTES: usize = 64 * 1024 * 1024;
const CHUNK: usize = 64 * 1024;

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
}

#[async_trait]
impl Tool for ReadTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "read".into(),
            description: "Read a text file. Every line is prefixed `<line>:<hash> | `, e.g. \
                `12:9a1f | fn main() {`; pass those `line:hash` anchors to `edit` to change lines. \
                Reads up to `limit` lines (default 500) starting at 1-indexed `offset`; output is \
                cut at about 32 KB, and the trailing note gives the offset to continue from."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path, relative to the working directory"},
                    "offset": {"type": "integer", "minimum": 1, "description": "First line to read (1-indexed, default 1)"},
                    "limit": {"type": "integer", "minimum": 1, "description": "Maximum lines to read (default 500)"}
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
        let limit = input.limit.unwrap_or(DEFAULT_LIMIT).clamp(1, MAX_LIMIT);
        let end_line = offset - 1 + limit;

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

        // Read only as far as the requested window (plus one line to learn
        // whether more follows).
        let mut buf: Vec<u8> = Vec::new();
        let mut newlines = 0usize;
        let mut probed = 0usize;
        let mut eof = false;
        while newlines <= end_line {
            if ctx.cancel.is_cancelled() {
                return Err(ToolError::Cancelled);
            }
            if buf.len() > MAX_READ_BYTES {
                return Err(ToolError::Failed(format!(
                    "{shown} is too large to reach line {offset}; use grep to locate content"
                )));
            }
            let before = buf.len();
            buf.reserve(CHUNK);
            let n = file
                .read_buf(&mut buf)
                .await
                .map_err(|e| io_error("read", &path, e))?;
            if n == 0 {
                eof = true;
                break;
            }
            if probed < BINARY_PROBE_BYTES {
                let upto = buf.len().min(BINARY_PROBE_BYTES);
                if looks_binary(&buf[probed..upto]) {
                    return Err(ToolError::Failed(format!(
                        "{shown} looks like a binary file (NUL byte found); not reading it"
                    )));
                }
                probed = upto;
            }
            newlines += memchr_iter(b'\n', &buf[before..]).count();
        }

        let lines = spans(&buf);
        if lines.is_empty() {
            return Ok(format!("{shown} is empty"));
        }
        if offset > lines.len() {
            // Only reachable at EOF: otherwise the loop read past `end_line`.
            debug_assert!(eof);
            return Err(ToolError::Failed(format!(
                "offset {offset} is past the end of {shown} ({} lines)",
                lines.len()
            )));
        }

        let end = end_line.min(lines.len());
        let mut out = String::new();
        let mut last = offset - 1;
        for (i, line) in lines[offset - 1..end].iter().enumerate() {
            if i > 0 {
                if out.len() >= MAX_RESULT_BYTES {
                    break;
                }
                out.push('\n');
            }
            push_anchored(&mut out, offset + i, line.content(&buf));
            last = offset + i;
        }
        if lines.len() > last {
            out.push_str(&format!(
                "\n[showing lines {offset}-{last}; more lines follow, use offset={}]",
                last + 1
            ));
        }
        Ok(out)
    }
}
