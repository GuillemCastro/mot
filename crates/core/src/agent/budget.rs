//! What is known about the size of requests and the model's room for them.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime};

use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use super::AgentError;
use crate::compact;
use crate::event::ContextSizes;
use crate::message::{ContentBlock, Message};
use crate::model_ref::ModelRef;
use crate::provider::{ProviderResolver, Usage};
use crate::tool::ToolSpec;

/// A context window that is being looked up, or the answer.
type Window = watch::Receiver<Option<Option<u32>>>;

/// How long a request may wait to learn the context window. Only a large
/// conversation with a cold cache waits, and that request is slow anyway.
const MAX_WINDOW_WAIT: Duration = Duration::from_secs(2);

/// Assumed until a provider has counted a request. Code and JSON take more
/// tokens than prose, so this is on the high side.
const DEFAULT_TOKENS_PER_BYTE: f64 = 1.0 / 3.0;

/// Token estimates, the context window and the age of the provider's cache.
pub(super) struct ContextBudget {
    providers: Arc<dyn ProviderResolver>,
    /// Context window of the model used last.
    window: Mutex<Option<(ModelRef, Window)>>,
    /// Model and time of the last request that may have left a warm cache.
    last_request: Mutex<Option<(ModelRef, SystemTime)>>,
    /// As measured on the last request a provider counted.
    tokens_per_byte: Mutex<f64>,
}

/// Byte sizes of the parts of a request, for usage breakdowns.
pub(super) fn context_sizes(
    system: Option<&str>,
    specs: &[ToolSpec],
    history: &[Message],
) -> ContextSizes {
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

impl ContextBudget {
    pub(super) fn new(providers: Arc<dyn ProviderResolver>) -> Self {
        Self {
            providers,
            window: Mutex::default(),
            last_request: Mutex::default(),
            tokens_per_byte: Mutex::new(DEFAULT_TOKENS_PER_BYTE),
        }
    }

    /// Learn the tokens per byte from a request of `bytes` that was counted.
    pub(super) fn measure(&self, usage: &Usage, bytes: usize) {
        let counted = [
            usage.input_tokens,
            usage.cache_read_tokens,
            usage.cache_write_tokens,
        ];
        let counted: f64 = counted.iter().map(|n| f64::from(*n)).sum();
        if counted > 0.0 {
            // Bounded, so that one odd report can't disable the limits.
            *self
                .tokens_per_byte
                .lock()
                .unwrap_or_else(PoisonError::into_inner) =
                (counted / bytes.max(1) as f64).clamp(0.2, 1.0);
        }
    }

    pub(super) fn set_last_request(&self, model: ModelRef, at: SystemTime) {
        *self
            .last_request
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some((model, at));
    }

    pub(super) fn tokens(&self, bytes: usize) -> usize {
        let ratio = *self
            .tokens_per_byte
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        (bytes as f64 * ratio) as usize
    }

    pub(super) async fn cache_is_cold(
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
    pub(super) fn context_window(&self, model: &ModelRef) -> Option<u32> {
        let window = self.window_lookup(model);
        let known = *window.borrow();
        known.flatten()
    }

    /// Like `context_window`, but gives a running lookup a moment to finish.
    pub(super) async fn wait_for_window(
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
}
