//! The headless agent loop: stream a response, run requested tools, repeat.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::{Arc, PoisonError, RwLock as StdRwLock};
use std::time::{Duration, SystemTime};

use crate::compact::{self, Compaction, CompactionConfig};
use futures_util::future::{FutureExt, Shared, join_all};
use futures_util::{StreamExt, stream::FuturesUnordered};
use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::{RwLock, oneshot, watch};
use tokio_util::sync::CancellationToken;

use crate::event::{AgentEvent, ContextSizes, EventSender};
use crate::message::{ContentBlock, ImageData, Message, Role};
use crate::model_ref::ModelRef;
use crate::output::OutputSink;
use crate::provider::{
    ChatRequest, ChunkStream, Provider, ProviderError, ProviderResolver, StopReason, StreamChunk,
    ThinkingLevel, Usage,
};
use crate::prune::{PrunePolicy, prune_stale_results};
use crate::registry::ToolRegistry;
use crate::session::SessionId;
use crate::tool::{Access, DEFAULT_MAX_OUTPUT_BYTES, Tool, ToolContext, ToolError, ToolSpec};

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

/// A context window that is being looked up, or the answer.
type Window = watch::Receiver<Option<Option<u32>>>;

/// How long a request may wait to learn the context window. Only a large
/// conversation with a cold cache waits, and that request is slow anyway.
const MAX_WINDOW_WAIT: Duration = Duration::from_secs(2);

/// Assumed until a provider has counted a request. Code and JSON take more
/// tokens than prose, so this is on the high side.
const DEFAULT_TOKENS_PER_BYTE: f64 = 1.0 / 3.0;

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
    /// Context window of the model used last.
    window: std::sync::Mutex<Option<(ModelRef, Window)>>,
    /// Model and time of the last request that may have left a warm cache.
    last_request: std::sync::Mutex<Option<(ModelRef, SystemTime)>>,
    /// As measured on the last request a provider counted.
    tokens_per_byte: std::sync::Mutex<f64>,
}

/// Byte sizes of the parts of a request, for usage breakdowns.
fn context_sizes(system: Option<&str>, specs: &[ToolSpec], history: &[Message]) -> ContextSizes {
    let mut sizes = ContextSizes {
        system: system.map_or(0, str::len),
        tools: specs
            .iter()
            .map(|s| s.name.len() + s.description.len() + s.input_schema.to_string().len())
            .sum(),
        ..ContextSizes::default()
    };
    for m in history {
        let project = m.is_project_context();
        for b in &m.content {
            let (n, output) = match b {
                ContentBlock::Text { text } => (text.len(), false),
                ContentBlock::Thinking { thinking, .. } => (thinking.len(), false),
                ContentBlock::ToolUse { name, input, .. } => {
                    (name.len() + input.to_string().len(), false)
                }
                ContentBlock::ToolResult { output, images, .. } => {
                    (output.len() + images.len() * compact::IMAGE_BYTES, true)
                }
            };
            if project {
                sizes.project_context += n;
            } else if output {
                sizes.tool_output += n;
            } else {
                sizes.conversation += n;
            }
        }
    }
    sizes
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
            session_id,
            providers,
            registry,
            events,
            config,
            settings: StdRwLock::new(Arc::new(settings)),
            window: std::sync::Mutex::default(),
            last_request: std::sync::Mutex::default(),
            tokens_per_byte: std::sync::Mutex::new(DEFAULT_TOKENS_PER_BYTE),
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

    async fn compact_history(
        &self,
        history: &mut Vec<Message>,
        focus: Option<&str>,
        log: Option<&UnboundedSender<LogEntry>>,
        cancel: &CancellationToken,
    ) -> Result<Usage, AgentError> {
        self.emit(AgentEvent::CompactionStarted);
        let (compaction, usage) = self.summarize(history, focus, cancel).await?;
        let specs = self.registry.read().await.specs();
        let before = self.estimate_tokens(&specs, history);
        *history = compact::apply(std::mem::take(history), &compaction);
        if let Some(log) = log {
            // A closed log means nobody is saving.
            let _ = log.send(LogEntry::Compaction(compaction));
        }
        self.emit(AgentEvent::CompactionFinished {
            before,
            after: self.estimate_tokens(&specs, history),
            usage,
        });
        Ok(usage)
    }

    /// Compact in the middle of a run. A failure is reported and returns false:
    /// the run may still work without it. Only cancellation is an error.
    async fn compact_mid_run(
        &self,
        history: &mut Vec<Message>,
        log: Option<&UnboundedSender<LogEntry>>,
        total: &mut Usage,
        cancel: &CancellationToken,
    ) -> Result<bool, AgentError> {
        match self.compact_history(history, None, log, cancel).await {
            Ok(usage) => {
                total.add(&usage);
                Ok(true)
            }
            Err(AgentError::Cancelled) => Err(AgentError::Cancelled),
            Err(e) => {
                self.emit(AgentEvent::Error(format!(
                    "automatic compaction failed: {e}"
                )));
                Ok(false)
            }
        }
    }

    /// Bring `history` under the limits before a request: over the hard limit
    /// always, over the soft limit only when the cache is cold, since the whole
    /// history is then paid for in full anyway. Eliding old tool results is
    /// tried first. Returns false if trying again in this run is pointless.
    async fn make_room(
        &self,
        history: &mut Vec<Message>,
        model: &ModelRef,
        specs: &[ToolSpec],
        log: Option<&UnboundedSender<LogEntry>>,
        total: &mut Usage,
        cancel: &CancellationToken,
    ) -> Result<bool, AgentError> {
        let before = self.estimate_tokens(specs, history);
        let plan = compact::plan(history);
        let cold = plan.is_some()
            && before >= compact::MIN_SOFT_SAVINGS
            && self.cache_is_cold(model, cancel).await?;
        let window = if cold {
            self.wait_for_window(model, cancel).await?
        } else {
            self.context_window(model)
        };
        let Some(window) = window else {
            return Ok(true);
        };
        let hard = compact::hard_limit(window as usize);
        let soft = compact::soft_limit(window as usize);
        let full = before >= hard;
        if !full && !(cold && before >= soft) {
            return Ok(true);
        }

        let mut pruned = history.clone();
        let everything = PrunePolicy {
            min_savings_bytes: 0,
            ..self.config.prune
        };
        prune_stale_results(&mut pruned, &everything);
        let worth_it =
            plan.is_some_and(|p| full || self.tokens(p.replaced) >= compact::MIN_SOFT_SAVINGS);
        if self.estimate_tokens(specs, &pruned) < soft || !worth_it {
            *history = pruned;
            return Ok(true);
        }
        // The summary is made from the full results, not the pruned ones.
        let done = self.compact_mid_run(history, log, total, cancel).await?;
        if !done {
            *history = pruned;
        }
        Ok(!full || (done && self.estimate_tokens(specs, history) < hard))
    }

    fn tokens(&self, bytes: usize) -> usize {
        let ratio = *self
            .tokens_per_byte
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        (bytes as f64 * ratio) as usize
    }

    /// Estimated size of a request with `history`.
    fn estimate_tokens(&self, specs: &[ToolSpec], history: &[Message]) -> usize {
        self.tokens(context_sizes(self.config.system.as_deref(), specs, history).total())
    }

    /// Say when this conversation last made a request, and to which model. For
    /// resumed sessions: without it their cache is assumed to be cold.
    pub fn set_last_request(&self, model: ModelRef, at: SystemTime) {
        *self
            .last_request
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some((model, at));
    }

    async fn cache_is_cold(
        &self,
        model: &ModelRef,
        cancel: &CancellationToken,
    ) -> Result<bool, AgentError> {
        let last = self
            .last_request
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let Some((_, at)) = last.filter(|(of, _)| of == model) else {
            return Ok(true);
        };
        let provider = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(AgentError::Cancelled),
            p = self.providers.resolve(&model.provider) => p,
        };
        // Wall-clock time, so that a suspended laptop counts. A clock that went
        // backwards, or a provider that can't be used, decides nothing.
        Ok(match (provider, at.elapsed()) {
            (Ok(provider), Ok(idle)) => idle > provider.cache_ttl(),
            _ => false,
        })
    }

    /// The context window of `model`, if known by now. The first call for a
    /// model looks it up in the background, so no request waits for it.
    fn context_window(&self, model: &ModelRef) -> Option<u32> {
        let window = self.window_lookup(model);
        let known = *window.borrow();
        known.flatten()
    }

    /// Like `context_window`, but gives a running lookup a moment to finish.
    async fn wait_for_window(
        &self,
        model: &ModelRef,
        cancel: &CancellationToken,
    ) -> Result<Option<u32>, AgentError> {
        let mut window = self.window_lookup(model);
        tokio::select! {
            biased;
            _ = cancel.cancelled() => Err(AgentError::Cancelled),
            found = tokio::time::timeout(MAX_WINDOW_WAIT, window.wait_for(Option::is_some)) => {
                Ok(found.ok().and_then(Result::ok).and_then(|w| w.flatten()))
            }
        }
    }

    fn window_lookup(&self, model: &ModelRef) -> Window {
        let mut current = self.window.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((of, window)) = &*current
            && of == model
        {
            // A lookup that ended without an answer (not signed in, say) is
            // made again.
            let failed = window.borrow().is_none() && window.has_changed().is_err();
            if !failed {
                return window.clone();
            }
        }
        let (found, window) = watch::channel(None);
        *current = Some((model.clone(), window.clone()));
        let (providers, model) = (self.providers.clone(), model.clone());
        tokio::spawn(async move {
            let Ok(provider) = providers.resolve(&model.provider).await else {
                return;
            };
            let models = provider.list_models().await.unwrap_or_default();
            let info = models.into_iter().find(|m| m.id == model.model);
            let _ = found.send(Some(info.and_then(|m| m.context_window)));
        });
        window
    }

    async fn summarize(
        &self,
        history: &[Message],
        focus: Option<&str>,
        cancel: &CancellationToken,
    ) -> Result<(Compaction, Usage), AgentError> {
        let Some(config) = &self.config.compaction else {
            return Err(AgentError::Compaction("compaction is not configured"));
        };
        let plan = compact::plan(history).ok_or(AgentError::Compaction(
            "the conversation is still too short",
        ))?;
        let settings = self.settings();
        let model = config.model.as_ref().unwrap_or(&settings.model);
        let provider = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(AgentError::Cancelled),
            p = self.providers.resolve(&model.provider) => p?,
        };
        let mut details = compact::DETAILS.into_iter().peekable();
        let turn = loop {
            let Some(detail) = details.next() else {
                return Err(AgentError::Compaction("the conversation is too long"));
            };
            let messages = [Message::user(compact::request_text(
                &history[..plan.cut],
                focus,
                detail,
            ))];
            let request = ChatRequest {
                model: &model.model,
                system: Some(&config.prompt),
                messages: &messages,
                tools: &[],
                max_tokens: self.config.max_tokens,
                thinking: match settings.thinking {
                    ThinkingLevel::Off => ThinkingLevel::Off,
                    _ => ThinkingLevel::Low,
                },
                // Not part of the conversation, so it must not share its cache key.
                session_id: None,
            };
            match self
                .respond(provider.as_ref(), request, false, cancel)
                .await
            {
                Err(AgentError::Provider(ProviderError::ContextOverflow(_)))
                    if details.peek().is_some() => {}
                turn => break turn?,
            }
        };
        if turn.stop_reason == Some(StopReason::MaxTokens) {
            return Err(AgentError::Compaction("the summary was cut short"));
        }
        let summary = Message::assistant(turn.blocks).text_content();
        let summary = summary.trim();
        if summary.is_empty() {
            return Err(AgentError::Compaction("the model returned no summary"));
        }
        if summary.len() >= plan.replaced {
            return Err(AgentError::Compaction(
                "the summary is no shorter than the conversation",
            ));
        }
        let compaction = Compaction {
            summary: summary.to_string(),
            kept: history.len() - plan.cut,
        };
        Ok((compaction, turn.usage))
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
            let u = &turn.usage;
            let counted = [u.input_tokens, u.cache_read_tokens, u.cache_write_tokens];
            let counted: f64 = counted.iter().map(|n| f64::from(*n)).sum();
            if counted > 0.0 {
                // Bounded, so that one odd report can't disable the limits.
                *self
                    .tokens_per_byte
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner) =
                    (counted / context.total().max(1) as f64).clamp(0.2, 1.0);
            }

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

    /// Run the calls of one response concurrently. A call waits for every
    /// earlier call whose declared access conflicts with its own, so
    /// conflicting calls keep model order. Waiting calls hold no execution slot.
    async fn run_tools(
        &self,
        calls: Vec<Call>,
        cancel: &CancellationToken,
    ) -> (Vec<ContentBlock>, bool) {
        let pending = FuturesUnordered::new();
        // Access and completion signal of every call so far, in model order.
        let mut earlier: Vec<(Vec<Access>, Shared<oneshot::Receiver<()>>)> = Vec::new();
        for (index, call) in calls.into_iter().enumerate() {
            let sink = |limit| OutputSink::new(limit, &call.name, self.config.spill_dir.clone());
            let mut ctx = ToolContext {
                call_id: call.id.clone(),
                cwd: self.config.cwd.clone(),
                cancel: cancel.clone(),
                events: self.events.clone(),
                registry: self.registry.clone(),
                output: sink(DEFAULT_MAX_OUTPUT_BYTES),
            };
            let (tool, access) = tokio::select! {
                biased;
                _ = cancel.cancelled() => (Ok(None), Vec::new()),
                declared = async {
                    let Ok(input) = &call.input else { return (Ok(None), Vec::new()) };
                    let tool = self.registry.read().await.get(&call.name);
                    match &tool {
                        Some(t) => match t.access(input, &ctx).await {
                            Ok(access) => (Ok(tool), access),
                            Err(err) => (Err(err), Vec::new()),
                        },
                        None => (Ok(None), Vec::new()),
                    }
                } => declared,
            };
            if let Ok(Some(tool)) = &tool {
                ctx.output = sink(tool.max_output_bytes());
            }
            let deps: Vec<_> = earlier
                .iter()
                .filter(|(prev, _)| prev.iter().any(|p| access.iter().any(|a| a.conflicts(p))))
                .map(|(_, done)| done.clone())
                .collect();
            // Dropping the sender, when the call finishes or is dropped,
            // releases the calls that wait on it.
            let (finished, done) = oneshot::channel();
            earlier.push((access, done.shared()));
            pending.push(async move {
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => {}
                    _ = join_all(deps) => {}
                }
                ReadyCall {
                    index,
                    call,
                    tool,
                    ctx,
                    finished,
                }
            });
        }

        let mut results: Vec<_> = pending
            .map(|job: ReadyCall| async move {
                let ReadyCall {
                    index,
                    call,
                    tool,
                    ctx,
                    finished: _finished,
                } = job;
                self.run_call(index, call, tool, &ctx).await
            })
            .buffer_unordered(self.config.max_parallel_tools.get())
            .collect()
            .await;
        results.sort_unstable_by_key(|(index, _)| *index);
        (
            results.into_iter().map(|(_, block)| block).collect(),
            cancel.is_cancelled(),
        )
    }

    async fn run_call(
        &self,
        index: usize,
        call: Call,
        tool: Result<Option<Arc<dyn Tool>>, ToolError>,
        ctx: &ToolContext,
    ) -> (usize, ContentBlock) {
        let (output, images, is_error) = if ctx.cancel.is_cancelled() {
            ("cancelled".into(), Vec::new(), true)
        } else {
            self.emit(AgentEvent::ToolCallStarted {
                id: call.id.clone(),
                name: call.name.clone(),
                input: call.input.as_ref().cloned().unwrap_or(Value::Null),
            });
            let (output, images, is_error) = match tool {
                Ok(tool) => self.execute_call(&call, tool, ctx).await,
                Err(err) => (err.to_string(), Vec::new(), true),
            };
            let output = ctx.output.finish(&output).await;
            self.emit(AgentEvent::ToolCallFinished {
                id: call.id.clone(),
                output: output.clone(),
                is_error,
            });
            (output, images, is_error)
        };
        (
            index,
            ContentBlock::ToolResult {
                tool_use_id: call.id,
                output,
                is_error,
                images,
            },
        )
    }

    /// Never fails: every problem becomes an error result for the model.
    async fn execute_call(
        &self,
        call: &Call,
        tool: Option<Arc<dyn Tool>>,
        ctx: &ToolContext,
    ) -> (String, Vec<ImageData>, bool) {
        let input = match &call.input {
            Ok(v) => v.clone(),
            Err(e) => return (format!("invalid tool arguments: {e}"), Vec::new(), true),
        };
        let Some(tool) = tool else {
            return (format!("unknown tool: {}", call.name), Vec::new(), true);
        };
        tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => ("cancelled".to_string(), Vec::new(), true),
            r = tool.execute_rich(input, ctx) => match r {
                Ok(out) => (out.text, out.images, false),
                Err(e) => (e.to_string(), Vec::new(), true),
            },
        }
    }
}

struct ReadyCall {
    index: usize,
    call: Call,
    tool: Result<Option<Arc<dyn Tool>>, ToolError>,
    ctx: ToolContext,
    /// Dropped when the call ends, releasing calls that wait on it.
    finished: oneshot::Sender<()>,
}

struct Call {
    id: String,
    name: String,
    /// `Err` holds why the streamed arguments could not be parsed.
    input: Result<Value, String>,
}

struct Turn {
    blocks: Vec<ContentBlock>,
    calls: Vec<Call>,
    usage: Usage,
    stop_reason: Option<StopReason>,
}

struct PendingCall {
    /// Position of the placeholder `ToolUse` block.
    pos: usize,
    json: String,
}

/// Pure chunk-to-message assembler; performs no I/O and emits no events.
#[derive(Default)]
struct TurnBuilder {
    blocks: Vec<ContentBlock>,
    pending: HashMap<u32, PendingCall>,
    /// Block position -> parse failure for that tool call's arguments.
    invalid: HashMap<usize, String>,
    usage: Usage,
    stop_reason: Option<StopReason>,
}

impl TurnBuilder {
    fn apply(&mut self, chunk: &StreamChunk) -> Result<(), ProviderError> {
        match chunk {
            StreamChunk::TextDelta(s) if s.is_empty() => {}
            StreamChunk::TextDelta(s) => match self.blocks.last_mut() {
                Some(ContentBlock::Text { text }) => text.push_str(s),
                _ => self.blocks.push(ContentBlock::Text { text: s.clone() }),
            },
            // A signature closes a thinking block, so the next delta (even an
            // empty one) starts a new block. Providers emit an empty delta at
            // block start so signature-only blocks still get a block.
            StreamChunk::ThinkingDelta(s) => match self.blocks.last_mut() {
                Some(ContentBlock::Thinking {
                    thinking,
                    signature: None,
                }) => thinking.push_str(s),
                _ => self.blocks.push(ContentBlock::Thinking {
                    thinking: s.clone(),
                    signature: None,
                }),
            },
            StreamChunk::ThinkingSignatureDelta(s) => match self.blocks.last_mut() {
                Some(ContentBlock::Thinking { signature, .. }) => {
                    signature.get_or_insert_with(String::new).push_str(s)
                }
                _ => {
                    return Err(ProviderError::Protocol(
                        "thinking signature without a preceding thinking block".into(),
                    ));
                }
            },
            StreamChunk::ToolUseStart { index, id, name } => {
                if self.pending.contains_key(index) {
                    return Err(ProviderError::Protocol(format!(
                        "tool use index {index} started twice"
                    )));
                }
                self.pending.insert(
                    *index,
                    PendingCall {
                        pos: self.blocks.len(),
                        json: String::new(),
                    },
                );
                self.blocks.push(ContentBlock::ToolUse {
                    id: id.clone(),
                    name: name.clone(),
                    input: Value::Null,
                });
            }
            StreamChunk::ToolUseDelta {
                index,
                partial_json,
            } => match self.pending.get_mut(index) {
                Some(p) => p.json.push_str(partial_json),
                None => {
                    return Err(ProviderError::Protocol(format!(
                        "tool use delta for unopened index {index}"
                    )));
                }
            },
            StreamChunk::ToolUseEnd { index } => match self.pending.remove(index) {
                Some(p) => self.finalize(p),
                None => {
                    return Err(ProviderError::Protocol(format!(
                        "tool use end for unopened index {index}"
                    )));
                }
            },
            StreamChunk::Usage(u) => self.usage.add(u),
            StreamChunk::StopReason(r) => self.stop_reason = Some(r.clone()),
        }
        Ok(())
    }

    /// Parse the buffered arguments into the placeholder block. Empty
    /// arguments mean `{}`; anything unparsable or non-object is recorded
    /// as invalid and the block keeps `{}` so history stays well-formed.
    fn finalize(&mut self, call: PendingCall) {
        let parsed = if call.json.trim().is_empty() {
            Ok(json!({}))
        } else {
            serde_json::from_str::<Value>(&call.json).map_err(|e| e.to_string())
        };
        let input = match parsed {
            Ok(v @ Value::Object(_)) => v,
            Ok(_) => {
                self.invalid
                    .insert(call.pos, "expected a JSON object".to_string());
                json!({})
            }
            Err(e) => {
                self.invalid.insert(call.pos, e);
                json!({})
            }
        };
        if let Some(ContentBlock::ToolUse { input: slot, .. }) = self.blocks.get_mut(call.pos) {
            *slot = input;
        }
    }

    fn finish(mut self) -> Turn {
        // Streams cut short (e.g. max_tokens) may leave blocks unclosed.
        let open: Vec<PendingCall> = self.pending.drain().map(|(_, p)| p).collect();
        for p in open {
            self.finalize(p);
        }
        let mut calls = Vec::new();
        for (pos, block) in self.blocks.iter().enumerate() {
            if let ContentBlock::ToolUse { id, name, input } = block {
                calls.push(Call {
                    id: id.clone(),
                    name: name.clone(),
                    input: match self.invalid.remove(&pos) {
                        Some(e) => Err(e),
                        None => Ok(input.clone()),
                    },
                });
            }
        }
        Turn {
            blocks: self.blocks,
            calls,
            usage: self.usage,
            stop_reason: self.stop_reason,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::RetryReason;
    use crate::tool::{Tool, ToolError, ToolSpec};
    use async_trait::async_trait;
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use tokio::sync::mpsc;

    /// Replays scripted responses; once exhausted, requests fail.
    struct Scripted {
        turns: Mutex<VecDeque<Vec<StreamChunk>>>,
        /// History snapshot seen by each request.
        seen: Mutex<Vec<Vec<Message>>>,
        /// `session_id` seen by each request.
        sessions: Mutex<Vec<Option<String>>>,
        /// `model` seen by each request.
        models: Mutex<Vec<String>>,
        /// `thinking` seen by each request.
        thinking: Mutex<Vec<ThinkingLevel>>,
    }

    impl Scripted {
        fn new(turns: Vec<Vec<StreamChunk>>) -> Arc<Self> {
            Arc::new(Self {
                turns: Mutex::new(turns.into()),
                seen: Mutex::default(),
                sessions: Mutex::default(),
                models: Mutex::default(),
                thinking: Mutex::default(),
            })
        }
    }

    #[async_trait]
    impl Provider for Scripted {
        fn name(&self) -> &str {
            "scripted"
        }
        async fn stream(&self, request: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
            self.seen.lock().unwrap().push(request.messages.to_vec());
            self.models.lock().unwrap().push(request.model.to_string());
            self.thinking.lock().unwrap().push(request.thinking);
            self.sessions
                .lock()
                .unwrap()
                .push(request.session_id.map(str::to_string));
            let next = self.turns.lock().unwrap().pop_front();
            let chunks = next.ok_or_else(|| ProviderError::Request("script exhausted".into()))?;
            Ok(Box::pin(futures_util::stream::iter(
                chunks.into_iter().map(Ok),
            )))
        }
    }

    /// Providers by name; `Err` entries fail to resolve with that message.
    #[derive(Default)]
    struct Fixed(std::collections::BTreeMap<String, Result<Arc<dyn Provider>, String>>);

    impl Fixed {
        fn with(mut self, name: &str, provider: Arc<dyn Provider>) -> Self {
            self.0.insert(name.into(), Ok(provider));
            self
        }
        fn failing(mut self, name: &str, message: &str) -> Self {
            self.0.insert(name.into(), Err(message.into()));
            self
        }
    }

    #[async_trait]
    impl ProviderResolver for Fixed {
        async fn resolve(&self, name: &str) -> Result<Arc<dyn Provider>, ProviderError> {
            match self.0.get(name) {
                Some(Ok(p)) => Ok(p.clone()),
                Some(Err(m)) => Err(ProviderError::Auth(m.clone())),
                None => Err(ProviderError::Request(format!("unknown provider {name:?}"))),
            }
        }
        fn names(&self) -> Vec<String> {
            self.0.keys().cloned().collect()
        }
    }

    fn model(provider: &str, model: &str) -> ModelRef {
        ModelRef::new(provider, model)
    }

    fn agent_over(
        resolver: Fixed,
        settings: RuntimeSettings,
    ) -> (AgentLoop, mpsc::UnboundedReceiver<AgentEvent>) {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(Echo));
        let (tx, rx) = mpsc::unbounded_channel();
        let agent = AgentLoop::new(
            SessionId::new(),
            Arc::new(resolver),
            Arc::new(RwLock::new(registry)),
            tx,
            AgentConfig::new(),
            settings,
        );
        (agent, rx)
    }

    fn long_history() -> Vec<Message> {
        vec![
            Message::project_context("rules"),
            Message::user("x".repeat(20_000)),
            Message::text(Role::Assistant, "ok"),
        ]
    }

    async fn compact_with(
        reply: Vec<StreamChunk>,
        history: &mut Vec<Message>,
    ) -> (
        Result<Vec<LogEntry>, AgentError>,
        Vec<AgentEvent>,
        Arc<Scripted>,
    ) {
        let provider = Scripted::new(vec![reply]);
        let (mut agent, mut rx) = agent_over(
            Fixed::default().with("p", provider.clone()),
            RuntimeSettings::new(model("p", "main")),
        );
        agent.config.compaction = Some(CompactionConfig {
            prompt: "summarize".into(),
            model: Some(model("p", "small")),
            auto: false,
        });
        let (log, mut logged) = mpsc::unbounded_channel();
        let result = agent
            .compact(history, None, &log, &CancellationToken::new())
            .await;
        let logged: Vec<LogEntry> = std::iter::from_fn(|| logged.try_recv().ok()).collect();
        assert!(result.is_ok() || logged.is_empty());
        let result = result.map(|()| logged);
        let events = std::iter::from_fn(|| rx.try_recv().ok()).collect();
        (result, events, provider)
    }

    #[tokio::test]
    async fn compaction_replaces_old_messages_without_streaming_the_summary() {
        let mut history = long_history();
        let reply = vec![StreamChunk::TextDelta(" the gist ".into())];
        let (result, events, provider) = compact_with(reply, &mut history).await;
        assert!(matches!(
            &result.unwrap()[..],
            [LogEntry::Compaction(c)] if c.summary == "the gist"
        ));
        assert_eq!(history[0], Message::project_context("rules"));
        assert_eq!(history[1], Message::summary("the gist"));
        assert_eq!(*provider.models.lock().unwrap(), ["small"]);
        assert_eq!(*provider.sessions.lock().unwrap(), [None]);
        assert!(matches!(
            &events[..],
            [
                AgentEvent::CompactionStarted,
                AgentEvent::CompactionFinished { before, after, .. },
                AgentEvent::RunFinished
            ] if after < before
        ));
    }

    /// Rejects requests over `limit` bytes. Answers summaries with "gist".
    struct Limited {
        limit: usize,
        window: Option<u32>,
        /// Whether each request was for a summary, and whether it fit.
        seen: Mutex<Vec<(bool, bool)>>,
    }

    #[async_trait]
    impl Provider for Limited {
        fn name(&self) -> &str {
            "limited"
        }
        async fn stream(&self, r: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
            let fits = r.messages.iter().map(compact::size).sum::<usize>() <= self.limit;
            let summary = r.system == Some("summarize");
            self.seen.lock().unwrap().push((summary, fits));
            if !fits {
                return Err(ProviderError::ContextOverflow("too long".into()));
            }
            let text = if summary { "gist" } else { "answer" };
            // One token per byte.
            let bytes: usize = r.messages.iter().map(compact::size).sum();
            let usage = Usage {
                input_tokens: bytes as u32,
                ..Usage::default()
            };
            let chunks = [
                StreamChunk::TextDelta(text.into()),
                StreamChunk::Usage(usage),
            ];
            Ok(Box::pin(futures_util::stream::iter(chunks.map(Ok))))
        }
        async fn list_models(&self) -> Result<Vec<crate::ModelInfo>, ProviderError> {
            Ok(vec![crate::ModelInfo {
                id: "m".into(),
                display_name: "m".into(),
                provider: "p".into(),
                context_window: self.window,
                max_output_tokens: None,
            }])
        }
    }

    fn limited_agent(limit: usize, window: Option<u32>, auto: bool) -> (AgentLoop, Arc<Limited>) {
        let provider = Arc::new(Limited {
            limit,
            window,
            seen: Mutex::default(),
        });
        let settings = RuntimeSettings::new(model("p", "m"));
        let (mut agent, _) = agent_over(Fixed::default().with("p", provider.clone()), settings);
        agent.config.compaction = Some(CompactionConfig {
            prompt: "summarize".into(),
            model: None,
            auto,
        });
        (agent, provider)
    }

    /// Run `history` to the end; returns the requests made and the log.
    async fn run_limited(
        limit: usize,
        window: Option<u32>,
        auto: bool,
        history: &mut Vec<Message>,
    ) -> (
        Result<RunSummary, AgentError>,
        Vec<(bool, bool)>,
        Vec<LogEntry>,
    ) {
        let (agent, provider) = limited_agent(limit, window, auto);
        let cancel = CancellationToken::new();
        // Let the background lookup finish, as it would during a first turn.
        agent
            .wait_for_window(&model("p", "m"), &cancel)
            .await
            .unwrap();
        let (log, mut logged) = mpsc::unbounded_channel();
        let result = agent.run_logged(history, &log, &cancel).await;
        let logged = std::iter::from_fn(|| logged.try_recv().ok()).collect();
        let seen = provider.seen.lock().unwrap().clone();
        (result, seen, logged)
    }

    /// About 75k tokens: over the soft limit of a 100k window, under the hard one.
    fn large_history() -> Vec<Message> {
        let mut history = unanswered_history();
        history[1] = Message::user("x".repeat(225_000));
        history
    }

    #[tokio::test]
    async fn a_large_context_is_compacted_only_when_the_cache_is_cold() {
        let hours_ago = |h: u64| SystemTime::now() - Duration::from_secs(h * 3600);
        for (last, compacts) in [
            (None, true),
            (Some(("m", hours_ago(0))), false),
            (Some(("m", hours_ago(2))), true),
            (Some(("other", hours_ago(0))), true),
        ] {
            // The window is not known beforehand, as after a resume.
            let (agent, provider) = limited_agent(usize::MAX, Some(100_000), true);
            if let Some((name, at)) = last {
                agent.set_last_request(model("p", name), at);
            }
            let mut history = large_history();
            let cancel = CancellationToken::new();
            agent.run(&mut history, &cancel).await.unwrap();
            let expected: &[_] = if compacts {
                &[(true, true), (false, true)]
            } else {
                &[(false, true)]
            };
            assert_eq!(*provider.seen.lock().unwrap(), expected, "{last:?}");

            // The request just made left a warm cache.
            assert!(
                !agent
                    .cache_is_cold(&model("p", "m"), &cancel)
                    .await
                    .unwrap()
            );
        }
    }

    #[tokio::test]
    async fn a_cold_context_is_pruned_without_a_summary_when_that_is_enough() {
        let mut history = vec![Message::user("go")];
        // Too little to prune while the cache is warm.
        for (id, bytes) in [("1", 75_000), ("2", 150_000)] {
            history.push(Message::assistant(vec![ContentBlock::ToolUse {
                id: id.into(),
                name: "t".into(),
                input: json!({}),
            }]));
            history.push(Message::new(
                Role::Tool,
                vec![ContentBlock::ToolResult {
                    tool_use_id: id.into(),
                    output: "x".repeat(bytes),
                    is_error: false,
                    images: Vec::new(),
                }],
            ));
        }
        history.push(Message::text(Role::Assistant, "done"));
        history.push(Message::user("next"));
        let (result, seen, log) = run_limited(usize::MAX, Some(100_000), true, &mut history).await;
        result.unwrap();
        assert_eq!(seen, [(false, true)]);
        assert!(matches!(&log[..], [LogEntry::Message(_)]));
        assert!(compact::size(&history[2]) < 200);
        assert_eq!(compact::size(&history[4]), 150_000);
    }

    #[tokio::test]
    async fn the_size_estimate_learns_from_what_the_provider_counts() {
        let (agent, provider) = limited_agent(usize::MAX, Some(40_000), true);
        agent.set_last_request(model("p", "m"), SystemTime::now());
        let cancel = CancellationToken::new();
        agent
            .wait_for_window(&model("p", "m"), &cancel)
            .await
            .unwrap();
        // 30k bytes look like 10k tokens, but this provider counts 30k.
        let mut history = unanswered_history();
        history[1] = Message::user("x".repeat(30_000));
        agent.run(&mut history, &cancel).await.unwrap();
        history.push(Message::user("more"));
        agent.run(&mut history, &cancel).await.unwrap();
        assert_eq!(
            *provider.seen.lock().unwrap(),
            [(false, true), (true, true), (false, true)]
        );
    }

    fn unanswered_history() -> Vec<Message> {
        let mut history = long_history();
        history.push(Message::user("next"));
        history
    }

    #[tokio::test]
    async fn a_nearly_full_context_is_compacted_before_the_request() {
        let mut history = unanswered_history();
        let (result, seen, log) = run_limited(usize::MAX, Some(8_000), true, &mut history).await;
        result.unwrap();
        assert_eq!(seen, [(true, true), (false, true)]);
        assert_eq!(history[1], Message::summary("gist"));
        assert!(matches!(
            &log[..],
            [LogEntry::Compaction(c), LogEntry::Message(_)] if c.kept == 2
        ));

        // The same conversation is left alone in a large window.
        let mut history = unanswered_history();
        let (_, seen, _) = run_limited(usize::MAX, Some(200_000), true, &mut history).await;
        assert_eq!(seen, [(false, true)]);
    }

    #[tokio::test]
    async fn an_overflow_is_compacted_and_retried_once() {
        let mut history = unanswered_history();
        // The summary request itself has to be cut down to fit, too.
        history[1] = Message::user("x".repeat(90_000));
        let (result, seen, _) = run_limited(70_000, None, true, &mut history).await;
        result.unwrap();
        assert_eq!(
            seen,
            [(false, false), (true, false), (true, true), (false, true)]
        );
    }

    #[tokio::test]
    async fn without_auto_an_overflow_is_just_an_error() {
        let mut history = unanswered_history();
        let (result, seen, _) = run_limited(10_000, Some(8_000), false, &mut history).await;
        assert!(matches!(
            result,
            Err(AgentError::Provider(ProviderError::ContextOverflow(_)))
        ));
        assert_eq!(seen, [(false, false)]);
        assert_eq!(history, unanswered_history());
    }

    #[tokio::test]
    async fn an_unusable_summary_leaves_the_history_unchanged() {
        let text = |t: String| StreamChunk::TextDelta(t);
        for reply in [
            vec![text("  ".into())],
            vec![
                text("half a".into()),
                StreamChunk::StopReason(StopReason::MaxTokens),
            ],
            vec![text("y".repeat(30_000))],
        ] {
            let mut history = long_history();
            let (result, events, _) = compact_with(reply, &mut history).await;
            assert!(matches!(result, Err(AgentError::Compaction(_))));
            assert_eq!(history, long_history());
            assert!(matches!(
                &events[..],
                [
                    AgentEvent::CompactionStarted,
                    AgentEvent::Error(_),
                    AgentEvent::RunFinished
                ]
            ));
        }
    }

    struct Echo;

    #[async_trait]
    impl Tool for Echo {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: "echo".into(),
                description: "echo text".into(),
                input_schema: json!({"type":"object"}),
            }
        }
        async fn execute(&self, input: Value, _: &ToolContext) -> Result<String, ToolError> {
            Ok(input["text"].as_str().unwrap_or_default().to_string())
        }
    }

    struct Fail;

    #[async_trait]
    impl Tool for Fail {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: "fail".into(),
                description: String::new(),
                input_schema: json!({"type":"object"}),
            }
        }
        async fn execute(&self, _: Value, _: &ToolContext) -> Result<String, ToolError> {
            Err(ToolError::Failed("boom".into()))
        }
    }

    struct Hang;

    #[async_trait]
    impl Tool for Hang {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: "hang".into(),
                description: String::new(),
                input_schema: json!({"type":"object"}),
            }
        }
        async fn execute(&self, _: Value, _: &ToolContext) -> Result<String, ToolError> {
            std::future::pending().await
        }
    }

    struct Harness {
        agent: AgentLoop,
        rx: mpsc::UnboundedReceiver<AgentEvent>,
    }

    fn harness(provider: Arc<Scripted>) -> Harness {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(Echo));
        registry.register(Arc::new(Fail));
        registry.register(Arc::new(Hang));
        let (tx, rx) = mpsc::unbounded_channel();
        let agent = AgentLoop::new(
            SessionId::new(),
            Arc::new(Fixed::default().with("test", provider)),
            Arc::new(RwLock::new(registry)),
            tx,
            AgentConfig::new(),
            RuntimeSettings::new(model("test", "test-model")),
        );
        Harness { agent, rx }
    }

    fn drain(rx: &mut mpsc::UnboundedReceiver<AgentEvent>) -> Vec<AgentEvent> {
        let mut out = Vec::new();
        while let Ok(e) = rx.try_recv() {
            out.push(e);
        }
        out
    }

    fn tool_use(index: u32, id: &str, name: &str, json_parts: &[&str]) -> Vec<StreamChunk> {
        let mut v = vec![StreamChunk::ToolUseStart {
            index,
            id: id.into(),
            name: name.into(),
        }];
        for p in json_parts {
            v.push(StreamChunk::ToolUseDelta {
                index,
                partial_json: (*p).into(),
            });
        }
        v.push(StreamChunk::ToolUseEnd { index });
        v
    }

    fn text(s: &str) -> StreamChunk {
        StreamChunk::TextDelta(s.into())
    }

    #[tokio::test]
    async fn every_request_carries_the_agents_session_id() {
        let provider = Scripted::new(vec![
            tool_use(0, "t1", "echo", &[r#"{"text":"x"}"#]),
            vec![text("done")],
        ]);
        let h = harness(provider.clone());
        let mut history = vec![Message::user("go")];
        h.agent
            .run(&mut history, &CancellationToken::new())
            .await
            .unwrap();
        let seen = provider.sessions.lock().unwrap().clone();
        let id = h.agent.session_id().to_string();
        assert_eq!(seen, vec![Some(id); 2]);
    }

    struct Big;

    #[async_trait]
    impl Tool for Big {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: "big".into(),
                description: String::new(),
                input_schema: json!({"type":"object"}),
            }
        }
        fn max_output_bytes(&self) -> usize {
            1000
        }
        async fn execute(&self, input: Value, _: &ToolContext) -> Result<String, ToolError> {
            let text = "x".repeat(5000);
            match input["fail"].as_bool() {
                Some(true) => Err(ToolError::Failed(text)),
                _ => Ok(text),
            }
        }
    }

    #[tokio::test]
    async fn oversized_results_and_errors_are_cut_to_the_tools_limit_and_saved() {
        let mut chunks = tool_use(0, "t1", "big", &["{}"]);
        chunks.extend(tool_use(1, "t2", "big", &[r#"{"fail":true}"#]));
        let provider = Scripted::new(vec![chunks, vec![text("done")]]);
        let dir = tempfile::tempdir().unwrap();
        let mut h = harness(provider);
        h.agent.config.spill_dir = Some(dir.path().to_path_buf());
        h.agent.registry.write().await.register(Arc::new(Big));
        let mut history = vec![Message::user("go")];
        h.agent
            .run(&mut history, &CancellationToken::new())
            .await
            .unwrap();

        let outputs: Vec<String> = drain(&mut h.rx)
            .into_iter()
            .filter_map(|e| match e {
                AgentEvent::ToolCallFinished { output, .. } => Some(output),
                _ => None,
            })
            .collect();
        assert_eq!(outputs.len(), 2);
        for output in &outputs {
            assert!(output.len() <= 1000, "{}", output.len());
            assert!(output.contains("Full output: "), "{output}");
            // The model gets the same text as the UI.
            let sent = history.iter().flat_map(|m| &m.content).any(
                |b| matches!(b, ContentBlock::ToolResult { output: sent, .. } if sent == output),
            );
            assert!(sent);
        }
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[tokio::test]
    async fn a_given_session_id_is_kept() {
        let provider = Scripted::new(vec![vec![text("hi")]]);
        let (tx, _rx) = mpsc::unbounded_channel();
        let id = SessionId::parse("01900000-0000-7000-8000-000000000001").unwrap();
        let agent = AgentLoop::new(
            id,
            Arc::new(Fixed::default().with("test", provider.clone())),
            Arc::new(RwLock::new(ToolRegistry::new())),
            tx,
            AgentConfig::new(),
            RuntimeSettings::new(model("test", "m")),
        );
        assert_eq!(
            agent.session_id().as_str(),
            "01900000-0000-7000-8000-000000000001"
        );
        let mut history = vec![Message::user("go")];
        agent
            .run(&mut history, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(
            *provider.sessions.lock().unwrap(),
            [Some("01900000-0000-7000-8000-000000000001".into())]
        );
    }

    #[tokio::test]
    async fn updated_settings_apply_from_the_next_request() {
        let provider = Scripted::new(vec![vec![text("a")], vec![text("b")]]);
        let h = harness(provider.clone());
        let mut history = vec![Message::user("go")];
        h.agent
            .run(&mut history, &CancellationToken::new())
            .await
            .unwrap();
        h.agent.update_settings(|s| {
            s.model = model("test", "other-model");
            s.thinking = ThinkingLevel::High;
        });
        assert_eq!(h.agent.settings().model, model("test", "other-model"));
        history.push(Message::user("again"));
        h.agent
            .run(&mut history, &CancellationToken::new())
            .await
            .unwrap();
        let models = provider.models.lock().unwrap().clone();
        assert_eq!(models, ["test-model", "other-model"]);
        let thinking = provider.thinking.lock().unwrap().clone();
        assert_eq!(thinking, [ThinkingLevel::Off, ThinkingLevel::High]);
    }

    #[tokio::test]
    async fn a_settings_change_between_turns_routes_the_next_turn_to_the_other_provider() {
        let (a, b) = (
            Scripted::new(vec![vec![text("from a")]]),
            Scripted::new(vec![vec![text("from b")]]),
        );
        let (agent, _rx) = agent_over(
            Fixed::default().with("a", a.clone()).with("b", b.clone()),
            RuntimeSettings::new(model("a", "m1")),
        );
        let mut history = vec![Message::user("one")];
        agent
            .run(&mut history, &CancellationToken::new())
            .await
            .unwrap();

        agent.update_settings(|s| s.model = model("b", "vendor/m2"));
        history.push(Message::user("two"));
        agent
            .run(&mut history, &CancellationToken::new())
            .await
            .unwrap();

        assert_eq!(*a.models.lock().unwrap(), ["m1"]);
        // The provider gets the bare model id, slashes inside it preserved.
        assert_eq!(*b.models.lock().unwrap(), ["vendor/m2"]);
        // The conversation carried over: b saw what a answered.
        assert_eq!(b.seen.lock().unwrap()[0].len(), 3);
    }

    #[tokio::test]
    async fn a_change_during_a_request_does_not_switch_it() {
        /// Switches the agent's model while its own request is being served.
        struct Switching {
            inner: Arc<Scripted>,
            agent: std::sync::OnceLock<Arc<AgentLoop>>,
        }
        #[async_trait]
        impl Provider for Switching {
            fn name(&self) -> &str {
                "switching"
            }
            async fn stream(&self, r: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
                let stream = self.inner.stream(r).await;
                if let Some(agent) = self.agent.get() {
                    agent.update_settings(|s| s.model = model("b", "m2"));
                }
                stream
            }
        }

        let a = Arc::new(Switching {
            inner: Scripted::new(vec![tool_use(0, "t1", "echo", &[r#"{"text":"x"}"#])]),
            agent: Default::default(),
        });
        let b = Scripted::new(vec![vec![text("done")]]);
        let (agent, mut rx) = agent_over(
            Fixed::default().with("a", a.clone()).with("b", b.clone()),
            RuntimeSettings::new(model("a", "m1")),
        );
        let agent = Arc::new(agent);
        a.agent.set(agent.clone()).ok().unwrap();

        let mut history = vec![Message::user("go")];
        agent
            .run(&mut history, &CancellationToken::new())
            .await
            .unwrap();

        // The request already streaming finished on `a`; the next turn went to `b`.
        assert_eq!(*a.inner.models.lock().unwrap(), ["m1"]);
        assert_eq!(*b.models.lock().unwrap(), ["m2"]);
        let changes: Vec<ModelRef> = drain(&mut rx)
            .into_iter()
            .filter_map(|e| match e {
                AgentEvent::ModelChanged(m) => Some(m),
                _ => None,
            })
            .collect();
        assert_eq!(changes, [model("b", "m2")]);
    }

    #[tokio::test]
    async fn only_a_model_change_is_announced() {
        let (agent, mut rx) = agent_over(
            Fixed::default().with("a", Scripted::new(vec![])),
            RuntimeSettings::new(model("a", "m")),
        );
        agent.update_settings(|s| s.thinking = ThinkingLevel::High);
        agent.update_settings(|s| s.model = model("a", "m"));
        assert!(drain(&mut rx).is_empty());
        agent.update_settings(|s| s.model = model("a", "other"));
        let events = drain(&mut rx);
        assert!(matches!(&events[..], [AgentEvent::ModelChanged(m)] if *m == model("a", "other")));
    }

    #[tokio::test]
    async fn an_unknown_or_unusable_provider_fails_the_run_and_leaves_history_replayable() {
        for (resolver, name, expect) in [
            (Fixed::default(), "ghost", "unknown provider \"ghost\""),
            (
                Fixed::default().failing("a", "not signed in to a"),
                "a",
                "not signed in to a",
            ),
        ] {
            let (agent, mut rx) = agent_over(resolver, RuntimeSettings::new(model(name, "m")));
            let mut history = vec![Message::user("go")];
            let err = agent
                .run(&mut history, &CancellationToken::new())
                .await
                .unwrap_err();
            assert!(matches!(err, AgentError::Provider(_)), "{err}");
            assert!(err.to_string().contains(expect), "{err}");
            assert_eq!(history, [Message::user("go")], "history untouched");

            let events = drain(&mut rx);
            let n = events.len();
            assert!(matches!(&events[n - 2], AgentEvent::Error(m) if m.contains(expect)));
            assert!(matches!(events[n - 1], AgentEvent::RunFinished));
        }
    }

    #[tokio::test]
    async fn the_agent_recovers_once_the_model_points_at_a_working_provider() {
        let good = Scripted::new(vec![vec![text("ok")]]);
        let (agent, _rx) = agent_over(
            Fixed::default().with("good", good.clone()),
            RuntimeSettings::new(model("ghost", "m")),
        );
        let mut history = vec![Message::user("go")];
        assert!(
            agent
                .run(&mut history, &CancellationToken::new())
                .await
                .is_err()
        );
        agent.update_settings(|s| s.model = model("good", "m"));
        agent
            .run(&mut history, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(good.models.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn signature_closes_a_thinking_block() {
        let turn1 = vec![
            StreamChunk::ThinkingDelta("a".into()),
            StreamChunk::ThinkingDelta("b".into()),
            StreamChunk::ThinkingSignatureDelta("s1".into()),
            // Second block has no visible thinking, only a signature.
            StreamChunk::ThinkingDelta(String::new()),
            StreamChunk::ThinkingSignatureDelta("s2".into()),
            text("done"),
        ];
        let h = harness(Scripted::new(vec![turn1]));
        let mut history = vec![Message::user("go")];

        h.agent
            .run(&mut history, &CancellationToken::new())
            .await
            .unwrap();

        assert_eq!(
            history[1].content,
            [
                ContentBlock::Thinking {
                    thinking: "ab".into(),
                    signature: Some("s1".into())
                },
                ContentBlock::Thinking {
                    thinking: String::new(),
                    signature: Some("s2".into())
                },
                ContentBlock::Text {
                    text: "done".into()
                },
            ]
        );
    }

    fn results(msg: &Message) -> Vec<(&str, &str, bool)> {
        msg.content
            .iter()
            .map(|b| match b {
                ContentBlock::ToolResult {
                    tool_use_id,
                    output,
                    is_error,
                    ..
                } => (tool_use_id.as_str(), output.as_str(), *is_error),
                other => panic!("expected tool result, got {other:?}"),
            })
            .collect()
    }

    #[tokio::test]
    async fn multi_turn_tool_execution() {
        let mut turn1 = vec![
            text("Let me "),
            text("check."),
            StreamChunk::ThinkingDelta("hm".into()),
        ];
        turn1.extend(tool_use(0, "call_1", "echo", &[r#"{"text":"hi"}"#]));
        turn1.push(StreamChunk::Usage(Usage {
            input_tokens: 10,
            output_tokens: 5,
            ..Default::default()
        }));
        turn1.push(StreamChunk::StopReason(StopReason::ToolUse));
        let turn2 = vec![
            text("Done: hi"),
            StreamChunk::Usage(Usage {
                input_tokens: 20,
                output_tokens: 3,
                ..Default::default()
            }),
            StreamChunk::StopReason(StopReason::EndTurn),
        ];
        let provider = Scripted::new(vec![turn1, turn2]);
        let mut h = harness(provider.clone());
        let mut history = vec![Message::user("go")];

        let summary = h
            .agent
            .run(&mut history, &CancellationToken::new())
            .await
            .unwrap();

        assert_eq!(summary.turns, 2);
        assert_eq!(summary.stop_reason, Some(StopReason::EndTurn));
        assert_eq!(summary.usage.input_tokens, 30);
        assert_eq!(summary.usage.output_tokens, 8);

        // History: user, assistant(text+thinking+tool_use), tool(result), assistant(text)
        assert_eq!(history.len(), 4);
        assert_eq!(history[1].role, Role::Assistant);
        assert_eq!(
            history[1].content[2],
            ContentBlock::ToolUse {
                id: "call_1".into(),
                name: "echo".into(),
                input: json!({"text":"hi"}),
            }
        );
        assert_eq!(history[2].role, Role::Tool);
        assert_eq!(results(&history[2]), [("call_1", "hi", false)]);
        assert_eq!(history[3].text_content(), "Done: hi");

        // The second request already contained the tool result.
        let seen = provider.seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].len(), 1);
        assert_eq!(seen[1].len(), 3);

        // Event order.
        let events = drain(&mut h.rx);
        let kinds: Vec<&str> = events
            .iter()
            .map(|e| match e {
                AgentEvent::TurnStarted { .. } => "turn_started",
                AgentEvent::RequestSent { .. } => "request_sent",
                AgentEvent::Retrying { .. } => "retrying",
                AgentEvent::TokenDelta(_) => "token",
                AgentEvent::ThinkingDelta(_) => "thinking",
                AgentEvent::ToolCallStarted { .. } => "tool_started",
                AgentEvent::ToolProgress { .. } => "tool_progress",
                AgentEvent::ToolCallFinished { .. } => "tool_finished",
                AgentEvent::TurnCompleted { .. } => "turn_completed",
                AgentEvent::ModelChanged(_) => "model_changed",
                AgentEvent::Error(_) => "error",
                AgentEvent::RunFinished => "run_finished",
                AgentEvent::CompactionStarted => "compaction_started",
                AgentEvent::CompactionFinished { .. } => "compaction_finished",
            })
            .collect();
        assert_eq!(
            kinds,
            [
                "turn_started",
                "request_sent",
                "token",
                "token",
                "thinking",
                "tool_started",
                "tool_finished",
                "turn_completed",
                "turn_started",
                "request_sent",
                "token",
                "turn_completed",
                "run_finished"
            ]
        );
        match &events[5] {
            AgentEvent::ToolCallStarted { id, name, input } => {
                assert_eq!((id.as_str(), name.as_str()), ("call_1", "echo"));
                assert_eq!(input, &json!({"text":"hi"}));
            }
            e => panic!("unexpected {e:?}"),
        }
        match &events[7] {
            AgentEvent::TurnCompleted { usage } => assert_eq!(usage.input_tokens, 10),
            e => panic!("unexpected {e:?}"),
        }
    }

    /// A test tool declaring one access on resource `x`. `hold` calls block
    /// until the shared gate opens.
    struct OnX {
        name: &'static str,
        write: bool,
        gate: Option<Arc<tokio::sync::Notify>>,
    }

    #[async_trait]
    impl Tool for OnX {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: self.name.into(),
                description: String::new(),
                input_schema: json!({"type":"object"}),
            }
        }

        async fn access(&self, _: &Value, _: &ToolContext) -> Result<Vec<Access>, ToolError> {
            let x = crate::Resource::new(["x"]);
            Ok(vec![if self.write {
                Access::Write(x)
            } else {
                Access::Read(x)
            }])
        }

        async fn execute(&self, _: Value, ctx: &ToolContext) -> Result<String, ToolError> {
            if let Some(gate) = &self.gate {
                gate.notified().await;
            }
            Ok(ctx.call_id.clone())
        }
    }

    #[tokio::test]
    async fn waiting_tools_do_not_block_ready_calls_or_reorder_history() {
        let gate = Arc::new(tokio::sync::Notify::new());
        let ids: Vec<_> = (0..8).map(|i| format!("waiting-{i}")).collect();
        let mut turn = tool_use(0, "hold", "hold", &[]);
        for (i, id) in ids.iter().enumerate() {
            turn.extend(tool_use(i as u32 + 1, id, "reader", &[]));
        }
        turn.extend(tool_use(9, "ready", "fail", &[]));
        let provider = Scripted::new(vec![turn, vec![text("done")]]);
        let mut h = harness(provider.clone());
        {
            let mut registry = h.agent.registry.write().await;
            registry.register(Arc::new(OnX {
                name: "hold",
                write: true,
                gate: Some(gate.clone()),
            }));
            registry.register(Arc::new(OnX {
                name: "reader",
                write: false,
                gate: None,
            }));
        }
        let mut history = vec![Message::user("go")];
        let cancel = CancellationToken::new();
        let observe = async {
            while let Some(event) = h.rx.recv().await {
                match event {
                    AgentEvent::ToolCallStarted { id, .. } => {
                        assert!(id == "hold" || id == "ready", "{id} started too early")
                    }
                    AgentEvent::ToolCallFinished { id, .. } => {
                        assert_eq!(id, "ready");
                        assert_eq!(provider.seen.lock().unwrap().len(), 1);
                        gate.notify_one();
                        return;
                    }
                    _ => {}
                }
            }
            panic!("missing ready call");
        };
        let (summary, ()) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            tokio::join!(h.agent.run(&mut history, &cancel), observe)
        })
        .await
        .expect("a ready call should finish even when eight other calls are waiting");

        assert_eq!(summary.unwrap().turns, 2);
        let mut expected = vec![("hold", "hold", false)];
        expected.extend(ids.iter().map(|id| (id.as_str(), id.as_str(), false)));
        expected.push(("ready", "boom", true));
        assert_eq!(results(&provider.seen.lock().unwrap()[1][2]), expected);
    }

    #[tokio::test]
    async fn assembles_split_and_interleaved_json_fragments() {
        let turn1 = vec![
            StreamChunk::ToolUseStart {
                index: 0,
                id: "a".into(),
                name: "echo".into(),
            },
            StreamChunk::ToolUseStart {
                index: 1,
                id: "b".into(),
                name: "echo".into(),
            },
            StreamChunk::ToolUseDelta {
                index: 0,
                partial_json: r#"{"te"#.into(),
            },
            StreamChunk::ToolUseDelta {
                index: 1,
                partial_json: r#"{"text":"se"#.into(),
            },
            StreamChunk::ToolUseDelta {
                index: 0,
                partial_json: r#"xt":"fir"#.into(),
            },
            StreamChunk::ToolUseDelta {
                index: 0,
                partial_json: r#"st"}"#.into(),
            },
            StreamChunk::ToolUseEnd { index: 0 },
            StreamChunk::ToolUseDelta {
                index: 1,
                partial_json: r#"cond"}"#.into(),
            },
            StreamChunk::ToolUseEnd { index: 1 },
        ];
        let provider = Scripted::new(vec![turn1, vec![text("ok")]]);
        let h = harness(provider);
        let mut history = vec![Message::user("go")];

        h.agent
            .run(&mut history, &CancellationToken::new())
            .await
            .unwrap();

        assert_eq!(
            results(&history[2]),
            [("a", "first", false), ("b", "second", false)]
        );
    }

    #[tokio::test]
    async fn unfinished_tool_block_is_finalized_at_stream_end() {
        // No ToolUseEnd: complete JSON is still honored; truncated JSON becomes an error result.
        let mut turn1 = vec![
            StreamChunk::ToolUseStart {
                index: 0,
                id: "ok".into(),
                name: "echo".into(),
            },
            StreamChunk::ToolUseDelta {
                index: 0,
                partial_json: r#"{"text":"x"}"#.into(),
            },
            StreamChunk::ToolUseStart {
                index: 1,
                id: "cut".into(),
                name: "echo".into(),
            },
            StreamChunk::ToolUseDelta {
                index: 1,
                partial_json: r#"{"text":"y"#.into(),
            },
        ];
        turn1.push(StreamChunk::StopReason(StopReason::MaxTokens));
        let provider = Scripted::new(vec![turn1, vec![text("ok")]]);
        let h = harness(provider);
        let mut history = vec![Message::user("go")];

        h.agent
            .run(&mut history, &CancellationToken::new())
            .await
            .unwrap();

        let r = results(&history[2]);
        assert_eq!(r[0], ("ok", "x", false));
        assert_eq!(r[1].0, "cut");
        assert!(r[1].2);
        assert!(r[1].1.starts_with("invalid tool arguments"), "{}", r[1].1);
    }

    #[tokio::test]
    async fn unknown_tool_and_tool_failure_become_error_results() {
        let mut turn1 = tool_use(0, "u", "does_not_exist", &["{}"]);
        turn1.extend(tool_use(1, "f", "fail", &[]));
        turn1.extend(tool_use(2, "e", "echo", &[r#"{"text":"still runs"}"#]));
        let provider = Scripted::new(vec![turn1, vec![text("recovered")]]);
        let mut h = harness(provider);
        let mut history = vec![Message::user("go")];

        let summary = h
            .agent
            .run(&mut history, &CancellationToken::new())
            .await
            .unwrap();

        assert_eq!(summary.turns, 2);
        assert_eq!(
            results(&history[2]),
            [
                ("u", "unknown tool: does_not_exist", true),
                ("f", "boom", true),
                ("e", "still runs", false),
            ]
        );
        // Failures surface as finished events with is_error, not as run errors.
        let finished: Vec<bool> = drain(&mut h.rx)
            .into_iter()
            .filter_map(|e| match e {
                AgentEvent::ToolCallFinished { is_error, .. } => Some(is_error),
                _ => None,
            })
            .collect();
        assert_eq!(finished, [true, true, false]);
    }

    #[tokio::test]
    async fn cancellation_during_tools_leaves_history_replayable() {
        let ids: Vec<_> = (0..10).map(|i| format!("h{i}")).collect();
        let turn = ids
            .iter()
            .enumerate()
            .flat_map(|(i, id)| tool_use(i as u32, id, "hang", &[]))
            .collect();
        let provider = Scripted::new(vec![turn]);
        let mut h = harness(provider);
        let mut history = vec![Message::user("go")];
        let cancel = CancellationToken::new();

        let canceller = async {
            let mut started = Vec::new();
            while let Some(e) = h.rx.recv().await {
                if let AgentEvent::ToolCallStarted { id, .. } = e {
                    started.push(id);
                    if started.len() == 8 {
                        cancel.cancel();
                        return started;
                    }
                }
            }
            panic!("missing tool starts");
        };
        let (res, mut started) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            tokio::join!(h.agent.run(&mut history, &cancel), canceller)
        })
        .await
        .expect("the batch should start up to eight calls and cancel promptly");

        assert!(matches!(res, Err(AgentError::Cancelled)));
        assert_eq!(history.len(), 3);
        assert_eq!(
            results(&history[2]),
            ids.iter()
                .map(|id| (id.as_str(), "cancelled", true))
                .collect::<Vec<_>>()
        );
        let mut finished: Vec<_> = drain(&mut h.rx)
            .into_iter()
            .filter_map(|event| match event {
                AgentEvent::ToolCallStarted { id, .. } => panic!("started {id} after cancellation"),
                AgentEvent::ToolCallFinished {
                    id,
                    output,
                    is_error,
                } => {
                    assert!(is_error);
                    assert_eq!(output, "cancelled");
                    Some(id)
                }
                _ => None,
            })
            .collect();
        started.sort_unstable();
        finished.sort_unstable();
        assert_eq!(started, ids[..8]);
        assert_eq!(finished, started);
    }

    #[tokio::test]
    async fn provider_error_is_reported_and_history_untouched() {
        let provider = Scripted::new(vec![]);
        let mut h = harness(provider);
        let mut history = vec![Message::user("go")];

        let err = h
            .agent
            .run(&mut history, &CancellationToken::new())
            .await
            .unwrap_err();

        assert!(matches!(err, AgentError::Provider(_)));
        assert_eq!(history.len(), 1);
        let events = drain(&mut h.rx);
        assert!(matches!(
            events.as_slice(),
            [.., AgentEvent::Error(_), AgentEvent::RunFinished]
        ));
    }

    #[tokio::test]
    async fn stale_tool_results_are_elided_from_later_requests() {
        let input = json!({"text": "x".repeat(1000)}).to_string();
        let call = |n: u32| {
            let mut chunks = tool_use(0, &format!("c{n}"), "echo", &[&input]);
            chunks.push(StreamChunk::StopReason(StopReason::ToolUse));
            chunks
        };
        let provider = Scripted::new(vec![call(1), call(2), call(3), vec![text("done")]]);
        let mut h = harness(provider.clone());
        h.agent.config.prune = PrunePolicy {
            protect_bytes: 1500,
            min_savings_bytes: 1000,
        };
        let mut history = vec![Message::user("go")];
        let (log, mut logged) = mpsc::unbounded_channel();

        h.agent
            .run_logged(&mut history, &log, &CancellationToken::new())
            .await
            .unwrap();

        let sizes = |request: &[Message]| -> Vec<usize> {
            request
                .iter()
                .filter(|m| m.role == Role::Tool)
                .map(|m| results(m)[0].1.len())
                .collect()
        };
        let seen = provider.seen.lock().unwrap();
        // Two results fit the protection window: nothing elided yet.
        assert_eq!(sizes(&seen[2]), [1000, 1000]);
        // With a third, the oldest one is stale and goes; the others stay.
        let last = sizes(&seen[3]);
        assert_eq!(last.len(), 3);
        assert!(last[0] < 512, "{last:?}");
        assert_eq!(last[1..], [1000, 1000]);

        // The history keeps the elided form and the pairing id.
        let (id, output, _) = results(&history[2])[0];
        assert_eq!(id, "c1");
        assert!(output.starts_with("[output elided"), "{output}");

        // The log has every new message, with the full output.
        let logged: Vec<Message> = std::iter::from_fn(|| logged.try_recv().ok())
            .map(|entry| match entry {
                LogEntry::Message(m) => m,
                LogEntry::Compaction(c) => panic!("unexpected {c:?}"),
            })
            .collect();
        assert_eq!(logged.len(), history.len() - 1);
        assert_eq!(sizes(&logged), [1000, 1000, 1000]);
    }

    /// Fails the first `failures` requests with `reason`, then answers.
    struct Flaky {
        reason: RetryReason,
        failures: u32,
        retry_after: Option<Duration>,
        requests: std::sync::atomic::AtomicU32,
    }

    #[async_trait]
    impl Provider for Flaky {
        fn name(&self) -> &str {
            "flaky"
        }
        async fn stream(&self, _: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
            let n = self
                .requests
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if n < self.failures {
                return Err(ProviderError::Retryable {
                    reason: self.reason,
                    message: "slow down".into(),
                    retry_after: self.retry_after,
                });
            }
            Ok(Box::pin(futures_util::stream::iter([Ok(text("ok"))])))
        }
    }

    /// Run against `Flaky`: the result, the announced waits in seconds, and
    /// the number of requests made.
    async fn run_flaky(
        reason: RetryReason,
        failures: u32,
        retry_after: Option<Duration>,
        cancel: &CancellationToken,
    ) -> (Result<RunSummary, AgentError>, Vec<u64>, u32) {
        let provider = Arc::new(Flaky {
            reason,
            failures,
            retry_after,
            requests: Default::default(),
        });
        let (agent, mut rx) = agent_over(
            Fixed::default().with("a", provider.clone()),
            RuntimeSettings::new(model("a", "m")),
        );
        let result = agent.run(&mut vec![Message::user("go")], cancel).await;
        let waits = drain(&mut rx)
            .into_iter()
            .filter_map(|e| match e {
                AgentEvent::Retrying { delay, .. } => Some(delay.as_secs()),
                _ => None,
            })
            .collect();
        let requests = provider.requests.load(std::sync::atomic::Ordering::SeqCst);
        (result, waits, requests)
    }

    #[tokio::test(start_paused = true)]
    async fn rate_limited_requests_are_retried_with_growing_waits() {
        let began = tokio::time::Instant::now();
        let (result, waits, _) =
            run_flaky(RetryReason::RateLimited, 3, None, &CancellationToken::new()).await;
        assert_eq!(result.unwrap().turns, 1);
        assert_eq!(waits, [2, 4, 8]);
        assert_eq!(began.elapsed().as_secs(), 14);
    }

    #[tokio::test(start_paused = true)]
    async fn the_servers_wait_is_used_when_given() {
        let asked = Some(Duration::from_secs(7));
        let (result, waits, _) = run_flaky(
            RetryReason::RateLimited,
            2,
            asked,
            &CancellationToken::new(),
        )
        .await;
        assert!(result.is_ok());
        assert_eq!(waits, [7, 7]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_persistent_rate_limit_ends_the_run() {
        let (result, waits, requests) = run_flaky(
            RetryReason::RateLimited,
            99,
            None,
            &CancellationToken::new(),
        )
        .await;
        assert_eq!(result.unwrap_err().to_string(), "rate limited: slow down");
        assert_eq!(waits, [2, 4, 8, 16, 32]);
        assert_eq!(requests, 6);
    }

    #[tokio::test(start_paused = true)]
    async fn server_errors_are_retried_like_rate_limits() {
        for (reason, error) in [
            (RetryReason::Overloaded(529), "overloaded (529): slow down"),
            (RetryReason::Gateway(502), "gateway error (502): slow down"),
            (RetryReason::ServerError, "server error (500): slow down"),
        ] {
            let (result, waits, _) = run_flaky(reason, 99, None, &CancellationToken::new()).await;
            assert_eq!(result.unwrap_err().to_string(), error);
            assert_eq!(waits, [2, 4, 8, 16, 32], "{reason}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_wait_of_hours_fails_at_once_and_says_how_long() {
        let asked = Some(Duration::from_secs(2 * 3600 + 300));
        let (result, waits, requests) = run_flaky(
            RetryReason::RateLimited,
            1,
            asked,
            &CancellationToken::new(),
        )
        .await;
        assert_eq!(
            result.unwrap_err().to_string(),
            "rate limited (try again in 2h 5m): slow down"
        );
        assert!(waits.is_empty());
        assert_eq!(requests, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn cancelling_interrupts_the_wait() {
        let cancel = CancellationToken::new();
        let (run, ()) = tokio::join!(
            run_flaky(RetryReason::RateLimited, 99, None, &cancel),
            async {
                tokio::time::sleep(Duration::from_secs(1)).await;
                cancel.cancel();
            }
        );
        assert!(matches!(run.0, Err(AgentError::Cancelled)));
        assert_eq!(run.2, 1);
    }
}
