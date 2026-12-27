//! `grep`: in-process regex search emitting edit-ready anchors.

use std::io;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use grep_matcher::Matcher;
use grep_regex::{RegexMatcher, RegexMatcherBuilder};
use grep_searcher::{BinaryDetection, Searcher, SearcherBuilder, Sink, SinkMatch};
use ignore::WalkState;
use mot_core::{Access, CancellationToken, Tool, ToolContext, ToolError, ToolSpec};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::CodingConfig;
use crate::lines::{self, floor_char, strip_eol};
use crate::paths::{self, Workspace};
use crate::walk;

const DEFAULT_MAX_RESULTS: usize = 100;
/// Longer lines show only this many bytes, around the first match. Core cannot
/// do this, because it does not know where the match is.
const EXCERPT_BYTES: usize = 500;
/// How much of an excerpt comes before the match.
const EXCERPT_BEFORE: usize = 100;

pub struct GrepTool {
    config: Arc<CodingConfig>,
}

impl GrepTool {
    pub fn new(config: Arc<CodingConfig>) -> Self {
        Self { config }
    }
}

#[derive(Deserialize)]
struct Input {
    pattern: String,
    path: Option<String>,
    glob: Option<String>,
    case_sensitive: Option<bool>,
    max_results: Option<usize>,
}

struct Hit {
    line: u64,
    hash: u16,
    text: String,
}

/// Collects matches for one file. The hash is computed on the raw matched
/// slice (terminator removed), exactly as `read` does.
struct MatchSink<'a> {
    matcher: &'a RegexMatcher,
    hits: &'a mut Vec<Hit>,
    total: &'a AtomicUsize,
    truncated: &'a AtomicBool,
    max: usize,
}

impl Sink for MatchSink<'_> {
    type Error = io::Error;

    fn matched(&mut self, _: &Searcher, m: &SinkMatch<'_>) -> Result<bool, io::Error> {
        // The (max+1)-th match is counted but not kept: it proves truncation.
        if self.total.fetch_add(1, Ordering::Relaxed) >= self.max {
            self.truncated.store(true, Ordering::Relaxed);
            return Ok(false);
        }
        let line = strip_eol(m.bytes());
        let text = if line.len() <= EXCERPT_BYTES {
            String::from_utf8_lossy(line).into_owned()
        } else {
            let mut found = Vec::new();
            let _ = self.matcher.find_iter(m.bytes(), |f| {
                found.push(f.start()..f.end());
                true
            });
            excerpt(line, &found)
        };
        self.hits.push(Hit {
            line: m.line_number().unwrap_or(0),
            hash: lines::hash(line),
            text,
        });
        Ok(true)
    }
}

/// The part of a long `line` around the first match, with the column it starts
/// at and the number of matches it leaves out.
fn excerpt(line: &[u8], matches: &[Range<usize>]) -> String {
    let found = matches.first().cloned().unwrap_or(0..0);
    let start = if found.end <= EXCERPT_BYTES {
        0
    } else {
        let before = found.start.saturating_sub(EXCERPT_BEFORE);
        floor_char(line, before.min(line.len() - EXCERPT_BYTES))
    };
    let end = floor_char(line, start + EXCERPT_BYTES);
    let mut out = String::new();
    if start > 0 {
        out.push_str(&format!("[column {}] …", start + 1));
    }
    out.push_str(&String::from_utf8_lossy(&line[start..end]));
    if end < line.len() {
        out.push_str(&format!("… [+{} bytes]", line.len() - end));
    }
    let hidden = matches.iter().skip(1).filter(|m| m.end > end).count();
    if hidden > 0 {
        let noun = if hidden == 1 { "match" } else { "matches" };
        out.push_str(&format!(" [+{hidden} more {noun} on this line]"));
    }
    out
}

#[derive(Default)]
struct Shared {
    total: AtomicUsize,
    truncated: AtomicBool,
    files: Mutex<Vec<(PathBuf, Vec<Hit>)>>,
}

#[async_trait]
impl Tool for GrepTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "grep".into(),
            description: "Search file contents with a regular expression (Rust regex syntax). \
                Respects .gitignore. Each match is `<path>:<line>:<hash> | <text>`; the \
                `line:hash` part is a valid anchor for `edit`, so no `read` is needed first. \
                Long lines show only the text around the first match; `[column N]` is where that \
                text starts, for `read`. Results are sorted by path."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression (single-line)"},
                    "path": {"type": "string", "description": "File or directory to search (default: working directory)"},
                    "glob": {"type": "string", "description": "Only search files matching this glob, e.g. \"*.rs\" or \"src/**/*.toml\". Start with `!` to exclude, e.g. \"!*.min.js\""},
                    "case_sensitive": {"type": "boolean", "description": "Default true"},
                    "max_results": {"type": "integer", "minimum": 1, "description": "Maximum matches returned (default 100)"}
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
            Some(&self.config.read_roots),
        )
        .await?;
        Ok(vec![Access::Read(target)])
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> Result<String, ToolError> {
        let input: Input = crate::parse_input(input)?;
        let ws = Workspace::new(&ctx.cwd, self.config.allow_outside_cwd).await?;
        let root = match &input.path {
            Some(p) => ws.resolve_for_read(p, &self.config.read_roots).await?,
            None => ws.root().to_path_buf(),
        };
        if tokio::fs::metadata(&root).await.is_err() {
            return Err(ToolError::Failed(format!(
                "{} does not exist",
                ws.display(&root)
            )));
        }
        let matcher = RegexMatcherBuilder::new()
            // Lets the builder reject patterns containing a newline.
            .line_terminator(Some(b'\n'))
            .case_insensitive(!input.case_sensitive.unwrap_or(true))
            .build(&input.pattern)
            .map_err(|e| ToolError::InvalidInput(format!("invalid regex: {e}")))?;
        let filter = walk::GlobFilter::new(&root, input.glob.as_deref())?;
        let walker = walk::builder(&root);
        let max = input.max_results.unwrap_or(DEFAULT_MAX_RESULTS).max(1);
        let cancel = ctx.cancel.clone();

        let shared =
            tokio::task::spawn_blocking(move || search(walker, filter, matcher, max, cancel))
                .await
                .map_err(|e| ToolError::Failed(format!("search task failed: {e}")))?;
        if ctx.cancel.is_cancelled() {
            return Err(ToolError::Cancelled);
        }

        let truncated = shared.truncated.load(Ordering::Relaxed);
        let mut files = shared.files.into_inner().unwrap_or_else(|p| p.into_inner());
        if files.is_empty() {
            return Ok("No matches found.".into());
        }
        files.sort_by(|a, b| a.0.cmp(&b.0));

        let mut out = String::new();
        for (path, hits) in &files {
            let shown_path = ws.display(path);
            for h in hits {
                out.push_str(&format!(
                    "{shown_path}:{}:{:04x} | {}\n",
                    h.line, h.hash, h.text
                ));
            }
        }
        if truncated {
            out.push_str(&format!(
                "[stopped at {max} matches; raise max_results or narrow the search]"
            ));
        }
        Ok(out.trim_end().to_string())
    }
}

fn search(
    walker: ignore::WalkBuilder,
    filter: walk::GlobFilter,
    matcher: grep_regex::RegexMatcher,
    max: usize,
    cancel: CancellationToken,
) -> Shared {
    let shared = Arc::new(Shared::default());
    walker.build_parallel().run(|| {
        let shared = Arc::clone(&shared);
        let matcher = matcher.clone();
        let filter = filter.clone();
        let cancel = cancel.clone();
        let mut searcher = SearcherBuilder::new()
            .binary_detection(BinaryDetection::quit(b'\0'))
            .line_number(true)
            .build();
        Box::new(move |entry| {
            let Ok(entry) = entry else {
                return WalkState::Continue;
            };
            if !entry.file_type().is_some_and(|t| t.is_file()) || !filter.allows(entry.path()) {
                return WalkState::Continue;
            }
            if cancel.is_cancelled() || shared.truncated.load(Ordering::Relaxed) {
                return WalkState::Quit;
            }
            let mut hits = Vec::new();
            {
                let mut sink = MatchSink {
                    matcher: &matcher,
                    hits: &mut hits,
                    total: &shared.total,
                    truncated: &shared.truncated,
                    max,
                };
                // Unreadable files are skipped, like ripgrep does.
                let _ = searcher.search_path(&matcher, entry.path(), &mut sink);
            }
            if !hits.is_empty() {
                shared
                    .files
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push((entry.into_path(), hits));
            }
            if shared.truncated.load(Ordering::Relaxed) {
                WalkState::Quit
            } else {
                WalkState::Continue
            }
        })
    });
    // All worker closures (and their Arc clones) are gone once `run` returns.
    Arc::try_unwrap(shared).unwrap_or_default()
}
