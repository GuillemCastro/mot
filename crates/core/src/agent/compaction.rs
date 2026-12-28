//! When and how the agent shortens its own history. The pure parts (limits, cut
//! point, prompt text) are in `crate::compact`.

use tokio::sync::mpsc::UnboundedSender;
use tokio_util::sync::CancellationToken;

use super::budget::context_sizes;
use super::{AgentError, AgentLoop, LogEntry};
use crate::compact::{self, Compaction};
use crate::event::AgentEvent;
use crate::message::Message;
use crate::model_ref::ModelRef;
use crate::provider::{ChatRequest, ProviderError, StopReason, ThinkingLevel, Usage};
use crate::prune::{PrunePolicy, prune_stale_results};
use crate::tool::ToolSpec;

impl AgentLoop {
    pub(super) async fn compact_history(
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
    pub(super) async fn compact_mid_run(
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
    pub(super) async fn make_room(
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
            && self.budget.cache_is_cold(model, cancel).await?;
        let window = if cold {
            self.budget.wait_for_window(model, cancel).await?
        } else {
            self.budget.context_window(model)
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
        let worth_it = plan
            .is_some_and(|p| full || self.budget.tokens(p.replaced) >= compact::MIN_SOFT_SAVINGS);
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

    /// Estimated size of a request with `history`.
    fn estimate_tokens(&self, specs: &[ToolSpec], history: &[Message]) -> usize {
        self.budget
            .tokens(context_sizes(self.config.system.as_deref(), specs, history).total())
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
}
