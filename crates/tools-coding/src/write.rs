//! `write`: create or atomically overwrite a file.

use std::sync::Arc;

use async_trait::async_trait;
use memchr::memchr_iter;
use mot_core::{Access, Tool, ToolContext, ToolError, ToolSpec};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::CodingConfig;
use crate::fsutil::{atomic_write, io_error};
use crate::paths::{self, Workspace};

pub struct WriteTool {
    config: Arc<CodingConfig>,
}

impl WriteTool {
    pub fn new(config: Arc<CodingConfig>) -> Self {
        Self { config }
    }
}

#[derive(Deserialize)]
struct Input {
    path: String,
    content: String,
}

#[async_trait]
impl Tool for WriteTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "write".into(),
            description: "Create a file, or completely replace an existing one, with `content`. \
                Parent directories are created. The write is atomic. To change part of an \
                existing file prefer `edit`."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path, relative to the working directory"},
                    "content": {"type": "string", "description": "Full file content"}
                },
                "required": ["path", "content"]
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
        let ws = Workspace::new(&ctx.cwd, self.config.allow_outside_cwd).await?;
        let path = ws.resolve(&input.path).await?;
        let shown = ws.display(&path);
        if ctx.cancel.is_cancelled() {
            return Err(ToolError::Cancelled);
        }

        let existing = match tokio::fs::metadata(&path).await {
            Ok(m) if m.is_dir() => {
                return Err(ToolError::Failed(format!("{shown} is a directory")));
            }
            Ok(m) => Some(m.permissions()),
            Err(_) => None,
        };
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| io_error("create directory", parent, e))?;
        }

        let bytes = input.content.as_bytes();
        atomic_write(&path, bytes, existing.clone())
            .await
            .map_err(|e| io_error("write", &path, e))?;

        let lines = memchr_iter(b'\n', bytes).count()
            + usize::from(!bytes.is_empty() && !bytes.ends_with(b"\n"));
        Ok(format!(
            "{} {shown} ({lines} lines, {} bytes)",
            if existing.is_some() {
                "Overwrote"
            } else {
                "Created"
            },
            bytes.len()
        ))
    }
}
