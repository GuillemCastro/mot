//! `mot-tui`: `ratatui` interface driven strictly by `mot_core::AgentEvent`s.
//!
//! The TUI knows nothing about providers or tools. It consumes an
//! `AgentEvent` stream and talks back through `UiCommand`s; whoever owns the
//! agent loop (the `mot` binary) implements the other side of both channels.

mod app;
mod commands;
mod editor;
mod fuzzy;
mod markdown;
mod render;
mod state;
mod status;
mod terminal;

use std::path::PathBuf;

use mot_core::{Message, ModelInfo, ToolSpec};
use tokio::sync::oneshot;

pub use app::run;

/// Everything the TUI needs to start.
pub struct TuiConfig {
    /// Active model id, shown in the status bar and marked in `/model`.
    pub model: String,
    pub session_id: String,
    /// Working directory, for the status bar's directory and git branch.
    pub cwd: PathBuf,
    /// Conversation to show on startup (`--resume`).
    pub history: Vec<Message>,
}

/// Requests from the UI to the backend that owns the agent loop.
#[derive(Debug)]
pub enum UiCommand {
    /// Start a turn with this user message.
    Submit(String),
    /// Cancel the turn in flight, if any.
    Cancel,
    /// Use this model for subsequent turns.
    SetModel(String),
    /// Drop the conversation and start a new session; replies with its id.
    Clear { reply: oneshot::Sender<String> },
    /// List selectable models (backs `/model`).
    ListModels {
        reply: oneshot::Sender<Result<Vec<ModelInfo>, String>>,
    },
    /// List registered tools (backs `/tools`).
    ListTools {
        reply: oneshot::Sender<Vec<ToolSpec>>,
    },
}
