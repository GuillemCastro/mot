//! The headless agent loop: stream a response, run requested tools, repeat.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::{Arc, PoisonError, RwLock as StdRwLock};
use std::time::{Duration, SystemTime};

use futures_util::StreamExt;
use tokio::sync::RwLock;
use tokio::sync::mpsc::UnboundedSender;
use tokio_util::sync::CancellationToken;

use crate::compact::{self, Compaction, CompactionConfig};
use crate::event::{AgentEvent, EventSender};
use crate::message::{Message, Role};
use crate::model_ref::ModelRef;
use crate::provider::{
    ChatRequest, ChunkStream, Provider, ProviderError, ProviderResolver, StopReason, StreamChunk,
    ThinkingLevel, Usage,
};
use crate::prune::{PrunePolicy, prune_stale_results};
use crate::registry::ToolRegistry;
use crate::session::SessionId;

mod budget;
mod calls;
mod compaction;
mod turn;

use budget::{ContextBudget, context_sizes};
use turn::{Turn, TurnBuilder};

/// Default for [`AgentConfig::max_parallel_tools`].
pub const DEFAULT_MAX_PARALLEL_TOOLS: NonZeroUsize = NonZeroUsize::new(8).unwrap();

/// Retries of one failed request. Without a server hint the waits are 2, 4, 8,
/// 16 and 32 seconds, which together outlast a per-minute limit.
const MAX_RETRIES: u32 = 5;
/// A server asking for a longer wait (a used up plan window can take hours) is
/// reported right away instead of leaving the run hanging.
const MAX_RETRY_WAIT: Duration = Duration::from_secs(120);

/// Wait before retry number `attempt` (from 1), or `None` to give up.
fn retry_delay(attempt: u32, retry_after: Option<Duration>) -> Option<Duration> {
    if attempt > MAX_RETRIES {
        return None;
    }
    let delay = match retry_after {
        Some(asked) => asked.max(Duration::from_secs(1)),
        None => Duration::from_secs(1 << attempt),
    };
    (delay <= MAX_RETRY_WAIT).then_some(delay)
}

/// Fixed for the agent's lifetime.
#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub system: Option<String>,
    pub max_tokens: Option<u32>,
    /// Working directory handed to tools.
    pub cwd: PathBuf,
    /// When old tool results are elided from the history sent to the model.
    pub prune: PrunePolicy,
    /// Tool calls from one response that may execute at once. Calls waiting
    /// on a conflicting call don't count.
    pub max_parallel_tools: NonZeroUsize,
    /// Where the full text of tool results over their size limit is saved.
    /// `None` drops what the result leaves out. The model needs a tool that
    /// can read this directory.
    pub spill_dir: Option<PathBuf>,
    /// How `AgentLoop::compact` summarizes. `None` disables it.
    pub compaction: Option<CompactionConfig>,
}

impl AgentConfig {
    pub fn new() -> Self {
        Self {
            system: None,
            max_tokens: None,
            cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            prune: PrunePolicy::default(),
            max_parallel_tools: DEFAULT_MAX_PARALLEL_TOOLS,
            spill_dir: None,
            compaction: None,
        }
    }
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Values that may change while the agent lives (see `AgentLoop::update_settings`).
/// A change applies from the next model request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeSettings {
    /// Provider and model of the next request.
    pub model: ModelRef,
    pub thinking: ThinkingLevel,
}

impl RuntimeSettings {
    pub fn new(model: ModelRef) -> Self {
        Self {
            model,
            thinking: ThinkingLevel::Off,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum AgentError {
    #[error(transparent)]
    Provider(#[from] ProviderError),
    #[error("cannot compact: {0}")]
    Compaction(&'static str),
    #[error("cancelled")]
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunSummary {
    /// Model requests made.
    pub turns: u32,
    /// Usage summed over all turns.
    pub usage: Usage,
    /// Stop reason reported by the final response, if any.
    pub stop_reason: Option<StopReason>,
}

/// What a run adds to the conversation, in order (see `AgentLoop::run_logged`).
#[derive(Debug, Clone, PartialEq)]
pub enum LogEntry {
    Message(Message),
    /// The model's history was compacted at this point.
    Compaction(Compaction),
}

/// One conversation's agent. It owns the conversation's identity: the
/// `SessionId` is fixed at construction, sent with every request, and is what
/// persistence is keyed on. Keep one `AgentLoop` for the whole conversation.
pub struct AgentLoop {
    session_id: SessionId,
    providers: Arc<dyn ProviderResolver>,
    registry: Arc<RwLock<ToolRegistry>>,
    events: EventSender,
    config: AgentConfig,
    settings: StdRwLock<Arc<RuntimeSettings>>,
    budget: ContextBudget,
}

impl AgentLoop {
    pub fn new(
        session_id: SessionId,
        providers: Arc<dyn ProviderResolver>,
        registry: Arc<RwLock<ToolRegistry>>,
        events: EventSender,
        config: AgentConfig,
        settings: RuntimeSettings,
    ) -> Self {
        Self {
            budget: ContextBudget::new(providers.clone()),
            session_id,
            providers,
            registry,
            events,
            config,
            settings: StdRwLock::new(Arc::new(settings)),
        }
    }

    pub fn session_id(&self) -> &SessionId {
        &self.session_id
    }

    pub fn config(&self) -> &AgentConfig {
        &self.config
    }

    /// Cheap snapshot of the current runtime settings.
    pub fn settings(&self) -> Arc<RuntimeSettings> {
        self.settings
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Change the runtime settings atomically. Takes effect from the next model
    /// request, including within a run that is already in flight: a request that
    /// is already streaming is never switched to another model or provider.
    /// A changed model is announced with `AgentEvent::ModelChanged`.
    ///
    /// `f` runs under a lock: keep it short and don't call back into the agent.
    pub fn update_settings(&self, f: impl FnOnce(&mut RuntimeSettings)) {
        let changed = {
            let mut guard = self
                .settings
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            let before = guard.model.clone();
            f(Arc::make_mut(&mut guard));
            (guard.model != before).then(|| guard.model.clone())
        };
        if let Some(model) = changed {
            self.emit(AgentEvent::ModelChanged(model));
        }
    }

    /// Drive `history` forward until the model answers without tool calls.
    ///
    /// `history` gains the assistant and tool messages as they complete, and
    /// always stays replayable: every `ToolUse` has a matching `ToolResult`
    /// (cancelled calls get an error result). A response interrupted by
    /// cancellation or a stream error is discarded whole.
    ///
    /// Every `Err` is also emitted as `AgentEvent::Error`, and the run always
    /// ends with `AgentEvent::RunFinished`.
    pub async fn run(
        &self,
        history: &mut Vec<Message>,
        cancel: &CancellationToken,
    ) -> Result<RunSummary, AgentError> {
        self.run_inner(history, None, cancel).await
    }

    /// Like `run`, and also sends every message added to `history` to `log` as
    /// soon as it is complete, and every compaction, in order. `history` is the model's view and may
    /// be rewritten later (see `prune`). Logged messages are the originals.
    pub async fn run_logged(
        &self,
        history: &mut Vec<Message>,
        log: &UnboundedSender<LogEntry>,
        cancel: &CancellationToken,
    ) -> Result<RunSummary, AgentError> {
        self.run_inner(history, Some(log), cancel).await
    }

    async fn run_inner(
        &self,
        history: &mut Vec<Message>,
        log: Option<&UnboundedSender<LogEntry>>,
        cancel: &CancellationToken,
    ) -> Result<RunSummary, AgentError> {
        let result = self.drive(history, log, cancel).await;
        if let Err(e) = &result {
            self.emit(AgentEvent::Error(e.to_string()));
        }
        self.emit(AgentEvent::RunFinished);
        result
    }

    /// Replace the older part of `history` with a summary written by the model.
    /// `focus` names a topic to give more detail. On any error, including
    /// cancellation, `history` is unchanged and nothing is logged.
    ///
    /// The compaction is sent to `log`, like those made during `run_logged`.
    /// It must be saved in order with the messages, or resuming the session
    /// brings back the full history.
    ///
    /// Emits `CompactionStarted`, then `CompactionFinished` or `Error`, and
    /// always ends with `RunFinished`.
    pub async fn compact(
        &self,
        history: &mut Vec<Message>,
        focus: Option<&str>,
        log: &UnboundedSender<LogEntry>,
        cancel: &CancellationToken,
    ) -> Result<(), AgentError> {
        let result = self
            .compact_history(history, focus, Some(log), cancel)
            .await;
        if let Err(e) = &result {
            self.emit(AgentEvent::Error(e.to_string()));
        }
        self.emit(AgentEvent::RunFinished);
        result.map(|_| ())
    }

    /// Say when this conversation last made a request, and to which model. For
    /// resumed sessions: without it their cache is assumed to be cold.
    pub fn set_last_request(&self, model: ModelRef, at: SystemTime) {
        self.budget.set_last_request(model, at);
    }

    fn emit(&self, event: AgentEvent) {
        let _ = self.events.send(event);
    }

    async fn drive(
        &self,
        history: &mut Vec<Message>,
        log: Option<&UnboundedSender<LogEntry>>,
        cancel: &CancellationToken,
    ) -> Result<RunSummary, AgentError> {
        let mut total = Usage::default();
        let mut turns = 0u32;
        let record = |history: &mut Vec<Message>, message: Message| {
            if let Some(log) = log {
                // A closed log means nobody is saving. The run goes on.
                let _ = log.send(LogEntry::Message(message.clone()));
            }
            history.push(message);
        };
        let mut auto = self.config.compaction.as_ref().is_some_and(|c| c.auto);
        let mut recovered = false;

        loop {
            if cancel.is_cancelled() {
                return Err(AgentError::Cancelled);
            }
            turns += 1;
            let turn_began = std::time::Instant::now();

            // Re-read each turn so tools registered mid-run become visible.
            let specs = self.registry.read().await.specs();
            // One snapshot per turn: model and thinking can't change halfway
            // through building a request.
            let settings = self.settings();
            if auto {
                auto = self
                    .make_room(history, &settings.model, &specs, log, &mut total, cancel)
                    .await?;
            }
            // Old tool results the model no longer needs only cost tokens.
            prune_stale_results(history, &self.config.prune);
            let context = context_sizes(self.config.system.as_deref(), &specs, history);
            self.emit(AgentEvent::TurnStarted {
                turn: turns,
                context,
            });
            // The provider is fixed for this request: a settings change from here
            // on applies from the next turn.
            let provider = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(AgentError::Cancelled),
                p = self.providers.resolve(&settings.model.provider) => p?,
            };
            let request = ChatRequest {
                model: &settings.model.model,
                system: self.config.system.as_deref(),
                messages: history,
                tools: &specs,
                max_tokens: self.config.max_tokens,
                thinking: settings.thinking,
                session_id: Some(self.session_id.as_str()),
            };
            self.emit(AgentEvent::RequestSent {
                harness: turn_began.elapsed(),
            });
            let sent_at = SystemTime::now();
            let turn = match self.respond(provider.as_ref(), request, true, cancel).await {
                // The window was unknown or the estimate was off.
                Err(AgentError::Provider(ProviderError::ContextOverflow(_)))
                    if auto && !recovered && compact::plan(history).is_some() =>
                {
                    recovered = true;
                    if !self
                        .compact_mid_run(history, log, &mut total, cancel)
                        .await?
                    {
                        return Err(AgentError::Compaction(
                            "the conversation no longer fits the model",
                        ));
                    }
                    continue;
                }
                turn => turn?,
            };
            recovered = false;
            self.set_last_request(settings.model.clone(), sent_at);

            total.add(&turn.usage);
            if !turn.blocks.is_empty() {
                record(history, Message::assistant(turn.blocks));
            }
            self.budget.measure(&turn.usage, context.total());

            if turn.calls.is_empty() {
                self.emit(AgentEvent::TurnCompleted { usage: turn.usage });
                return Ok(RunSummary {
                    turns,
                    usage: total,
                    stop_reason: turn.stop_reason,
                });
            }

            let (results, cancelled) = self.run_tools(turn.calls, cancel).await;
            record(history, Message::new(Role::Tool, results));
            if cancelled {
                return Err(AgentError::Cancelled);
            }
            self.emit(AgentEvent::TurnCompleted { usage: turn.usage });
        }
    }

    /// Send the request and assemble the response.
    async fn respond(
        &self,
        provider: &dyn Provider,
        request: ChatRequest<'_>,
        visible: bool,
        cancel: &CancellationToken,
    ) -> Result<Turn, AgentError> {
        let stream = self.open_stream(provider, request, cancel).await?;
        self.consume(stream, visible, cancel).await
    }

    /// Send the request, waiting and trying again while the failure is retryable.
    async fn open_stream(
        &self,
        provider: &dyn Provider,
        request: ChatRequest<'_>,
        cancel: &CancellationToken,
    ) -> Result<ChunkStream, AgentError> {
        let mut attempt = 0;
        loop {
            let result = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(AgentError::Cancelled),
                s = provider.stream(request) => s,
            };
            let (reason, retry_after) = match &result {
                Err(ProviderError::Retryable {
                    reason,
                    retry_after,
                    ..
                }) => (*reason, *retry_after),
                _ => return Ok(result?),
            };
            attempt += 1;
            let Some(delay) = retry_delay(attempt, retry_after) else {
                return Ok(result?);
            };
            self.emit(AgentEvent::Retrying {
                reason,
                delay,
                attempt,
                max_attempts: MAX_RETRIES,
            });
            tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(AgentError::Cancelled),
                _ = tokio::time::sleep(delay) => {}
            }
        }
    }

    /// Assemble the full response, forwarding deltas immediately if `visible`.
    async fn consume(
        &self,
        mut stream: ChunkStream,
        visible: bool,
        cancel: &CancellationToken,
    ) -> Result<Turn, AgentError> {
        let mut builder = TurnBuilder::default();
        loop {
            let next = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(AgentError::Cancelled),
                n = stream.next() => n,
            };
            let Some(item) = next else { break };
            let chunk = item?;
            builder.apply(&chunk)?;
            if !visible {
                continue;
            }
            match chunk {
                StreamChunk::TextDelta(s) if !s.is_empty() => self.emit(AgentEvent::TokenDelta(s)),
                StreamChunk::ThinkingDelta(s) if !s.is_empty() => {
                    self.emit(AgentEvent::ThinkingDelta(s))
                }
                _ => {}
            }
        }
        Ok(builder.finish())
    }
}

#[cfg(test)]
mod tests;
