//! `mot-core`: headless agent loop, `Provider`/`Tool` traits, `ToolRegistry`,
//! `AgentEvent` channel and session persistence.
//!
//! Contains no concrete tools, no provider clients and no UI code.

pub mod agent;
pub mod compact;
pub mod event;
pub mod message;
pub mod model_ref;
mod output;
pub mod provider;
pub mod prune;
pub mod registry;
pub mod session;
pub mod tool;

pub use agent::{
    AgentConfig, AgentError, AgentLoop, DEFAULT_MAX_PARALLEL_TOOLS, LogEntry, RunSummary,
    RuntimeSettings,
};
pub use compact::{Compaction, CompactionConfig};
pub use event::{AgentEvent, ContextSizes, EventSender};
pub use message::{ContentBlock, ImageData, Message, ProjectContextInfo, Role};
pub use model_ref::{ModelRef, ModelRefError};
pub use output::OutputSink;
pub use provider::{
    ChatRequest, ChunkStream, ModelInfo, Provider, ProviderError, ProviderResolver, RetryReason,
    StopReason, StreamChunk, ThinkingLevel, Usage,
};
pub use prune::PrunePolicy;
pub use registry::ToolRegistry;
pub use session::{Session, SessionError, SessionHeader, SessionId, SessionStore, SessionWriter};
pub use tokio_util::sync::CancellationToken;
pub use tool::{
    Access, DEFAULT_MAX_OUTPUT_BYTES, Resource, Tool, ToolContext, ToolError, ToolOutput, ToolSpec,
};
