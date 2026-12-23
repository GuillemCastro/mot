//! Tool abstraction and the per-call execution context.

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;

use crate::event::{AgentEvent, EventSender};
use crate::message::ImageData;
use crate::output::OutputSink;
use crate::registry::ToolRegistry;

/// Default for [`Tool::max_output_bytes`], about 8k tokens. Every byte of a
/// result is sent again on each later turn.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 32 * 1024;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema for the tool input.
    pub input_schema: Value,
}

/// The `Display` text is what the model sees as the error result.
#[derive(Debug, thiserror::Error)]
pub enum ToolError {
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("{0}")]
    Failed(String),
    #[error("cancelled")]
    Cancelled,
}

/// What a tool hands back: text, plus any images for the model.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ToolOutput {
    pub text: String,
    pub images: Vec<ImageData>,
}

impl From<String> for ToolOutput {
    fn from(text: String) -> Self {
        Self {
            text,
            images: Vec::new(),
        }
    }
}

#[derive(Clone)]
pub struct ToolContext {
    /// Id of the tool call being executed.
    pub call_id: String,
    pub cwd: PathBuf,
    pub cancel: CancellationToken,
    pub events: EventSender,
    pub registry: Arc<RwLock<ToolRegistry>>,
    /// For output that arrives over time. The result is everything written
    /// here, then the text the tool returns. Most tools only return text.
    pub output: OutputSink,
}

impl ToolContext {
    pub fn emit(&self, event: AgentEvent) {
        let _ = self.events.send(event);
    }
}

/// Something a tool call touches, as a path of segments, e.g.
/// `["file", "home", "me", "a.rs"]` or `["mcp", "linear"]`. Core never
/// interprets segments. A resource contains every resource it is a prefix of,
/// so a directory overlaps the files inside it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Resource(Vec<String>);

impl Resource {
    pub fn new<I, S>(segments: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self(segments.into_iter().map(Into::into).collect())
    }

    /// True when one resource contains the other.
    pub fn overlaps(&self, other: &Resource) -> bool {
        let n = self.0.len().min(other.0.len());
        self.0[..n] == other.0[..n]
    }
}

/// How a call uses a [`Resource`]. Reads of a resource may overlap. A write
/// waits for every earlier call on it and blocks every later one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Access {
    Read(Resource),
    Write(Resource),
}

impl Access {
    pub fn resource(&self) -> &Resource {
        match self {
            Access::Read(r) | Access::Write(r) => r,
        }
    }

    /// True when the two accesses must not run at the same time.
    pub fn conflicts(&self, other: &Access) -> bool {
        let reads = matches!((self, other), (Access::Read(_), Access::Read(_)));
        !reads && self.resource().overlaps(other.resource())
    }
}

#[async_trait]
pub trait Tool: Send + Sync {
    fn spec(&self) -> ToolSpec;

    /// Most bytes of text one call may return to the model. Core cuts longer
    /// results and saves the full text, so tools must not truncate or save
    /// output on their own. Overriding this should be rare.
    fn max_output_bytes(&self) -> usize {
        DEFAULT_MAX_OUTPUT_BYTES
    }

    /// Resources this call touches. Conflicting calls in one model response
    /// run in model order, and the rest run concurrently. Keep it cheap and
    /// free of side effects. An error fails the call without executing it.
    async fn access(&self, _input: &Value, _ctx: &ToolContext) -> Result<Vec<Access>, ToolError> {
        Ok(Vec::new())
    }

    /// Run the tool. `Ok` text and `Err` display text are both returned to the
    /// model; only `Err` is flagged `is_error`. Calls may overlap, including
    /// calls to the same instance. Implementations should honor `ctx.cancel`.
    /// The loop also drops the future on cancellation.
    async fn execute(&self, input: Value, ctx: &ToolContext) -> Result<String, ToolError>;

    /// Like [`Tool::execute`], for tools that can return images. The agent
    /// loop calls this one; the default wraps `execute`.
    async fn execute_rich(&self, input: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        self.execute(input, ctx).await.map(ToolOutput::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(path: &str) -> Resource {
        Resource::new(path.split('/'))
    }

    #[test]
    fn reads_share_and_writes_exclude_overlapping_resources() {
        let (rd, wr) = (Access::Read, Access::Write);
        assert!(!rd(r("file/a")).conflicts(&rd(r("file/a"))));
        assert!(rd(r("file/a")).conflicts(&wr(r("file/a"))));
        assert!(wr(r("file/a")).conflicts(&rd(r("file/a"))));
        assert!(wr(r("file/a")).conflicts(&wr(r("file/a"))));
        assert!(!wr(r("file/a")).conflicts(&wr(r("file/b"))));
        // A directory contains its files, in either order.
        assert!(rd(r("file/src")).conflicts(&wr(r("file/src/a.rs"))));
        assert!(wr(r("file/src/a.rs")).conflicts(&rd(r("file/src"))));
        // Prefixes compare whole segments, not characters.
        assert!(!wr(r("file/src")).conflicts(&wr(r("file/src2"))));
        assert!(!wr(r("mcp/linear")).conflicts(&wr(r("mcp/github"))));
    }
}
