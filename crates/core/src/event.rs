//! Events streamed from the agent loop to any consumer (TUI, CLI, tests).

use serde_json::Value;
use tokio::sync::mpsc::UnboundedSender;

use crate::model_ref::ModelRef;
use crate::provider::{RetryReason, Usage};

/// Bytes of each part of a model request. Consumers estimate tokens from these.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContextSizes {
    /// The system prompt.
    pub system: usize,
    /// Project context message (`AGENTS.md`, skill index).
    pub project_context: usize,
    /// Tool definitions.
    pub tools: usize,
    /// User and assistant messages, including tool calls.
    pub conversation: usize,
    /// Tool results.
    pub tool_output: usize,
}

impl ContextSizes {
    pub fn total(&self) -> usize {
        self.system + self.project_context + self.tools + self.conversation + self.tool_output
    }
}

pub type EventSender = UnboundedSender<AgentEvent>;

#[derive(Debug)]
pub enum AgentEvent {
    /// One model request plus the execution of its tool calls begins.
    TurnStarted {
        turn: u32,
        /// Rough size of the request about to be sent, by source.
        context: ContextSizes,
    },
    /// The request is about to go out. `harness` is the local time spent since
    /// the turn began (pruning, tool specs, provider lookup, request assembly).
    RequestSent {
        harness: std::time::Duration,
    },
    /// The request failed in a way that waiting can fix. It goes out again
    /// after `delay`, as retry number `attempt` of at most `max_attempts`.
    Retrying {
        reason: RetryReason,
        delay: std::time::Duration,
        attempt: u32,
        max_attempts: u32,
    },
    TokenDelta(String),
    ThinkingDelta(String),
    /// Emitted right before a tool executes, with fully assembled input.
    ToolCallStarted {
        id: String,
        name: String,
        input: Value,
    },
    /// A running tool's most recent output, for display only. Each event
    /// replaces the previous one. Tools bound its size and rate.
    ToolProgress {
        id: String,
        output: String,
    },
    ToolCallFinished {
        id: String,
        output: String,
        is_error: bool,
    },
    /// The active model changed (see `AgentLoop::update_settings`); it applies
    /// from the next model request.
    ModelChanged(ModelRef),
    /// The turn finished; `usage` covers this turn only.
    TurnCompleted {
        usage: Usage,
    },
    /// The older part of the conversation is being summarized. Ends with
    /// `CompactionFinished` or `Error`, then `RunFinished`.
    CompactionStarted,
    /// The model's history is now shorter.
    CompactionFinished {
        /// Rough size of a request before and after.
        before: ContextSizes,
        after: ContextSizes,
        /// Cost of the summary request.
        usage: Usage,
    },
    /// The run ended abnormally (provider failure, cancellation),
    /// or a request outside a run failed (for example a refused model switch).
    Error(String),
    /// `AgentLoop::run` returned. Always the last event of a run, whether it
    /// succeeded or ended with `Error`; consumers use it to go back to idle.
    RunFinished,
}
