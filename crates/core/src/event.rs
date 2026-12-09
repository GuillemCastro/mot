//! Events streamed from the agent loop to any consumer (TUI, CLI, tests).

use serde_json::Value;
use tokio::sync::{mpsc::UnboundedSender, oneshot};

use crate::model_ref::ModelRef;
use crate::provider::Usage;

pub type EventSender = UnboundedSender<AgentEvent>;

#[derive(Debug)]
pub enum AgentEvent {
    /// One model request plus the execution of its tool calls begins.
    TurnStarted {
        turn: u32,
    },
    TokenDelta(String),
    ThinkingDelta(String),
    /// Emitted right before a tool executes, with fully assembled input.
    ToolCallStarted {
        id: String,
        name: String,
        input: Value,
    },
    ToolCallFinished {
        id: String,
        output: String,
        is_error: bool,
    },
    /// A tool asks permission for `action`. `id` is the tool call id.
    /// Dropping `responder` (or answering `false`) denies.
    ApprovalRequired {
        id: String,
        action: String,
        responder: oneshot::Sender<bool>,
    },
    /// The active model changed (see `AgentLoop::update_settings`); it applies
    /// from the next model request.
    ModelChanged(ModelRef),
    /// The turn finished; `usage` covers this turn only.
    TurnCompleted {
        usage: Usage,
    },
    /// The run ended abnormally (provider failure, `max_turns`, cancellation),
    /// or a request outside a run failed (for example a refused model switch).
    Error(String),
    /// `AgentLoop::run` returned. Always the last event of a run, whether it
    /// succeeded or ended with `Error`; consumers use it to go back to idle.
    RunFinished,
}
