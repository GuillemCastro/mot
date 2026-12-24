//! `glob`: find files by pattern, honoring `.gitignore`.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use async_trait::async_trait;
use ignore::WalkState;
use mot_core::{Access, Tool, ToolContext, ToolError, ToolSpec};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::paths::{self, Workspace};
use crate::walk;
use crate::{CodingConfig, MAX_RESULT_BYTES};

const DEFAULT_MAX_RESULTS: usize = 200;
const MAX_MAX_RESULTS: usize = 5000;

pub struct GlobTool {
    config: Arc<CodingConfig>,
}

impl GlobTool {
    pub fn new(config: Arc<CodingConfig>) -> Self {
        Self { config }
    }
}

#[derive(Deserialize)]
struct Input {
    pattern: String,
    path: Option<String>,
    sort: Option<String>,
    max_results: Option<usize>,
}

#[derive(Clone, Copy)]
enum Sort {
    Modified,
    Name,
}

#[async_trait]
impl Tool for GlobTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "glob".into(),
            description: "Find files by glob pattern (gitignore-style: `*.rs`, `src/**/*.toml`). \
                Respects .gitignore. Returns paths relative to the working directory, one per \
                line, newest-modified first by default."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern, e.g. \"**/*.rs\". Start with `!` to exclude, e.g. \"!*.min.js\""},
                    "path": {"type": "string", "description": "Directory to search (default: working directory)"},
                    "sort": {"type": "string", "enum": ["modified", "name"], "description": "Order: newest modified first (default) or lexicographic"},
                    "max_results": {"type": "integer", "minimum": 1, "description": "Maximum paths returned (default 200)"}
                },
                "required": ["pattern"]
            }),
        }
    }

    async fn access(&self, input: &Value, ctx: &ToolContext) -> Result<Vec<Access>, ToolError> {
        let input: Input = crate::parse_input(input.clone())?;
        let target = paths::path_resource(
            ctx,
            self.config.allow_outside_cwd,
            input.path.as_deref(),
            None,
        )
        .await?;
        Ok(vec![Access::Read(target)])
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> Result<String, ToolError> {
        let input: Input = crate::parse_input(input)?;
        let sort = match input.sort.as_deref() {
            None | Some("modified") => Sort::Modified,
            Some("name") => Sort::Name,
            Some(other) => {
                return Err(ToolError::InvalidInput(format!(
                    "sort must be \"modified\" or \"name\", got {other:?}"
                )));
            }
        };
        if input.pattern.trim().is_empty() {
            return Err(ToolError::InvalidInput("pattern must not be empty".into()));
        }
        let ws = Workspace::new(&ctx.cwd, self.config.allow_outside_cwd).await?;
        let root = match &input.path {
            Some(p) => ws.resolve(p).await?,
            None => ws.root().to_path_buf(),
        };
        if tokio::fs::metadata(&root).await.is_err() {
            return Err(ToolError::Failed(format!(
                "{} does not exist",
                ws.display(&root)
            )));
        }
        let filter = walk::GlobFilter::new(&root, Some(&input.pattern))?;
        let walker = walk::builder(&root);
        let max = input
            .max_results
            .unwrap_or(DEFAULT_MAX_RESULTS)
            .clamp(1, MAX_MAX_RESULTS);
        let cancel = ctx.cancel.clone();

        let mut found = tokio::task::spawn_blocking(move || {
            let found: Arc<Mutex<Vec<(PathBuf, Option<SystemTime>)>>> = Arc::default();
            walker.build_parallel().run(|| {
                let found = Arc::clone(&found);
                let filter = filter.clone();
                let cancel = cancel.clone();
                Box::new(move |entry| {
                    let Ok(entry) = entry else {
                        return WalkState::Continue;
                    };
                    if cancel.is_cancelled() {
                        return WalkState::Quit;
                    }
                    if !entry.file_type().is_some_and(|t| t.is_file())
                        || !filter.allows(entry.path())
                    {
                        return WalkState::Continue;
                    }
                    let mtime = match sort {
                        Sort::Modified => entry.metadata().ok().and_then(|m| m.modified().ok()),
                        Sort::Name => None,
                    };
                    found
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .push((entry.into_path(), mtime));
                    WalkState::Continue
                })
            });
            Arc::try_unwrap(found)
                .unwrap_or_default()
                .into_inner()
                .unwrap_or_else(|p| p.into_inner())
        })
        .await
        .map_err(|e| ToolError::Failed(format!("glob task failed: {e}")))?;
        if ctx.cancel.is_cancelled() {
            return Err(ToolError::Cancelled);
        }

        if found.is_empty() {
            return Ok("No files matched.".into());
        }
        match sort {
            // Newest first; ties and missing times fall back to the path.
            Sort::Modified => found.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0))),
            Sort::Name => found.sort_by(|a, b| a.0.cmp(&b.0)),
        }

        let total = found.len();
        let mut shown = 0;
        let mut out = String::new();
        for (path, _) in found.iter().take(max) {
            if out.len() >= MAX_RESULT_BYTES {
                break;
            }
            out.push_str(&ws.display(path));
            out.push('\n');
            shown += 1;
        }
        if total > shown {
            out.push_str(&format!("[{} more files not shown]", total - shown));
        }
        Ok(out.trim_end().to_string())
    }
}
