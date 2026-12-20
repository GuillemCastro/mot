//! Tool abstraction and the per-call execution context.

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{RwLock, oneshot};
use tokio_util::sync::CancellationToken;

use crate::event::{AgentEvent, EventSender};
use crate::message::ImageData;
use crate::registry::ToolRegistry;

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
}

impl ToolContext {
    pub fn emit(&self, event: AgentEvent) {
        let _ = self.events.send(event);
    }

    /// Ask the event consumer to approve `action`. Denies when nobody is
    /// listening, the responder is dropped, or the run is cancelled.
    pub async fn request_approval(&self, action: impl Into<String>) -> bool {
        let (responder, answer) = oneshot::channel();
        let event = AgentEvent::ApprovalRequired {
            id: self.call_id.clone(),
            action: action.into(),
            responder,
        };
        if self.events.send(event).is_err() {
            return false;
        }
        tokio::select! {
            biased;
            _ = self.cancel.cancelled() => false,
            r = answer => r.unwrap_or(false),
        }
    }
}

/// A tool-owned readiness condition. Its output is an opaque permit kept
/// alive for the duration of execution.
pub type ToolReadiness = std::pin::Pin<Box<dyn std::future::Future<Output = Box<dyn Send>> + Send>>;
#[async_trait]
pub trait Tool: Send + Sync {
    fn spec(&self) -> ToolSpec;

    /// Optionally reserve resources before execution. The loop prepares calls
    /// in model order, then awaits readiness without occupying execution slots.
    /// A returned permit is held until the call completes or is cancelled.
    async fn prepare(
        &self,
        _input: &Value,
        _ctx: &ToolContext,
    ) -> Result<Option<ToolReadiness>, ToolError> {
        Ok(None)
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
