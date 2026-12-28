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
mod tests;
