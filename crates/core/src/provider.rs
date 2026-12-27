//! Provider abstraction: a request goes in, a stream of normalized chunks comes out.

use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::Stream;
use serde::{Deserialize, Serialize};

use crate::message::Message;
use crate::tool::ToolSpec;

/// Token accounting. Chunks carry *deltas*: the loop sums every `Usage` chunk,
/// so a provider whose API reports cumulative totals must emit differences.
/// `input_tokens` counts uncached input only. A provider whose API folds cached
/// tokens into its prompt count (OpenAI's `prompt_tokens`) must subtract them,
/// so the total input is `input + cache_read + cache_write`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub cache_read_tokens: u32,
    pub cache_write_tokens: u32,
}

impl Usage {
    pub fn add(&mut self, other: &Usage) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.cache_read_tokens = self
            .cache_read_tokens
            .saturating_add(other.cache_read_tokens);
        self.cache_write_tokens = self
            .cache_write_tokens
            .saturating_add(other.cache_write_tokens);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StopReason {
    EndTurn,
    ToolUse,
    MaxTokens,
    StopSequence,
    Other(String),
}

/// Normalized streaming item. Tool-use blocks are keyed by `index`, which only
/// needs to be unique among blocks open at the same time within one response.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamChunk {
    TextDelta(String),
    /// Extends the current unsigned thinking block. A signature closes a
    /// block, so the next delta starts a new one: providers should emit an
    /// (even empty) `ThinkingDelta` when a thinking block begins.
    ThinkingDelta(String),
    ThinkingSignatureDelta(String),
    ToolUseStart {
        index: u32,
        id: String,
        name: String,
    },
    ToolUseDelta {
        index: u32,
        partial_json: String,
    },
    ToolUseEnd {
        index: u32,
    },
    Usage(Usage),
    StopReason(StopReason),
}

#[derive(Debug, thiserror::Error)]
pub enum ProviderError {
    #[error("request failed: {0}")]
    Request(String),
    #[error("API error {status}: {message}")]
    Api { status: u16, message: String },
    /// An HTTP error that waiting can fix. An exhausted quota is an `Api` error.
    #[error("{reason}{}: {message}", try_again(.retry_after))]
    Retryable {
        reason: RetryReason,
        message: String,
        /// How long the server asked to wait, when it said so.
        retry_after: Option<Duration>,
    },
    /// The request does not fit the model's context window.
    #[error("the conversation is too long for the model: {0}")]
    ContextOverflow(String),
    #[error("stream error: {0}")]
    Stream(String),
    #[error("protocol violation: {0}")]
    Protocol(String),
    #[error("not supported: {0}")]
    Unsupported(String),
    /// No usable credentials; the message says how to sign in.
    #[error("not authenticated: {0}")]
    Auth(String),
}

/// Why a request is worth sending again.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RetryReason {
    /// HTTP 429.
    #[error("rate limited")]
    RateLimited,
    /// The service has no capacity right now (503, 529).
    #[error("overloaded ({0})")]
    Overloaded(u16),
    /// A gateway in front of the service failed (502, 504).
    #[error("gateway error ({0})")]
    Gateway(u16),
    /// HTTP 500.
    #[error("server error (500)")]
    ServerError,
}

impl RetryReason {
    /// `None` for a status that waiting is not expected to fix.
    pub fn from_status(status: u16) -> Option<Self> {
        match status {
            429 => Some(Self::RateLimited),
            500 => Some(Self::ServerError),
            502 | 504 => Some(Self::Gateway(status)),
            503 | 529 => Some(Self::Overloaded(status)),
            _ => None,
        }
    }
}

fn try_again(after: &Option<Duration>) -> String {
    let Some(after) = after else {
        return String::new();
    };
    let secs = after.as_secs().max(1);
    let wait = match secs {
        0..60 => format!("{secs}s"),
        60..3600 => format!("{}m", secs.div_ceil(60)),
        _ => {
            let mins = secs.div_ceil(60);
            format!("{}h {}m", mins / 60, mins % 60)
        }
    };
    format!(" (try again in {wait})")
}

/// How much the model should reason before answering. How a level maps onto a
/// provider's knobs (token budget, effort tier, ...) is that provider's call;
/// providers without reasoning support ignore it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    #[default]
    Off,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl ThinkingLevel {
    pub const ALL: [Self; 6] = [
        Self::Off,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
        Self::Max,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }
}

impl std::fmt::Display for ThinkingLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ThinkingLevel {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|l| l.as_str().eq_ignore_ascii_case(s.trim()))
            .ok_or_else(|| {
                let levels = Self::ALL.map(Self::as_str).join(", ");
                format!("unknown thinking level `{s}` (expected one of: {levels})")
            })
    }
}

/// Borrowed view of everything a provider needs for one request. Providers must
/// serialize it before returning; the returned stream cannot borrow from it.
#[derive(Debug, Clone, Copy)]
pub struct ChatRequest<'a> {
    pub model: &'a str,
    pub system: Option<&'a str>,
    pub messages: &'a [Message],
    pub tools: &'a [ToolSpec],
    pub max_tokens: Option<u32>,
    pub thinking: ThinkingLevel,
    /// Stable id of the conversation this request belongs to, if it has one.
    /// Providers may use it for cache affinity or correlation; `None` for runs
    /// without a persisted session.
    pub session_id: Option<&'a str>,
}

pub type ChunkStream = Pin<Box<dyn Stream<Item = Result<StreamChunk, ProviderError>> + Send>>;

/// A model a provider can serve.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    /// Identifier to pass as `ChatRequest::model`: the bare model id, without
    /// the provider.
    pub id: String,
    pub display_name: String,
    /// Name of the provider serving it (`Provider::name`).
    pub provider: String,
    /// Maximum input size in tokens, if known.
    pub context_window: Option<u32>,
    /// Maximum output size in tokens, if known.
    pub max_output_tokens: Option<u32>,
}

impl ModelInfo {
    /// The provider and model this describes.
    pub fn model_ref(&self) -> crate::ModelRef {
        crate::ModelRef::new(&self.provider, &self.id)
    }
}

/// Maps a provider name (the `<provider>` of a [`ModelRef`](crate::ModelRef)) to
/// a ready provider.
///
/// Core only asks for providers by name. Reading config, reading credentials and
/// building clients happen behind this trait, typically lazily on first use.
#[async_trait]
pub trait ProviderResolver: Send + Sync {
    /// The provider called `name`. Fails with a user-readable error when the name
    /// is unknown or the provider cannot be used (for example, not signed in).
    async fn resolve(&self, name: &str) -> Result<Arc<dyn Provider>, ProviderError>;

    /// Names of the providers this resolver knows, sorted.
    fn names(&self) -> Vec<String>;
}

#[async_trait]
pub trait Provider: Send + Sync {
    fn name(&self) -> &str;

    /// Start a streaming completion. Dropping the stream aborts the request.
    async fn stream(&self, request: ChatRequest<'_>) -> Result<ChunkStream, ProviderError>;

    /// Models this provider can serve, preferred first. Providers without a
    /// discovery mechanism return an empty list; providers that can fail to
    /// discover should fall back to a built-in list rather than error.
    async fn list_models(&self) -> Result<Vec<ModelInfo>, ProviderError> {
        Ok(Vec::new())
    }

    /// How long after a request its prompt cache can still be warm. When in
    /// doubt, answer high: rewriting a warm history costs more than keeping a
    /// cold one.
    fn cache_ttl(&self) -> Duration {
        Duration::from_secs(60 * 60)
    }

    /// Whether `web_search` works on this provider (server-side search).
    fn supports_web_search(&self) -> bool {
        false
    }

    /// Whether `web_fetch` works on this provider (server-side page fetch).
    fn supports_web_fetch(&self) -> bool {
        false
    }

    /// Answer `query` from a live web search using `model`, as Markdown with
    /// a source list. Only meaningful when `supports_web_search()`.
    async fn web_search(&self, _model: &str, _query: &str) -> Result<String, ProviderError> {
        Err(ProviderError::Unsupported(format!(
            "{} does not support web search",
            self.name()
        )))
    }

    /// Fetch `url` and return its extracted content with title/URL metadata.
    /// Only meaningful when `supports_web_fetch()`.
    async fn web_fetch(&self, _model: &str, _url: &str) -> Result<String, ProviderError> {
        Err(ProviderError::Unsupported(format!(
            "{} does not support web fetch",
            self.name()
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Bare;

    #[async_trait]
    impl Provider for Bare {
        fn name(&self) -> &str {
            "bare"
        }
        async fn stream(&self, _: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
            Err(ProviderError::Request("unused".into()))
        }
    }

    #[test]
    fn thinking_levels_round_trip_through_their_names() {
        for level in ThinkingLevel::ALL {
            assert_eq!(level.as_str().parse::<ThinkingLevel>().unwrap(), level);
            let json = serde_json::to_string(&level).unwrap();
            assert_eq!(json, format!("\"{level}\""));
            assert_eq!(serde_json::from_str::<ThinkingLevel>(&json).unwrap(), level);
        }
        assert_eq!(" XHigh ".parse::<ThinkingLevel>(), Ok(ThinkingLevel::XHigh));
    }

    #[test]
    fn thinking_levels_are_ordered_and_unknown_names_list_them_all() {
        assert!(ThinkingLevel::ALL.windows(2).all(|w| w[0] != w[1]));
        let err = "ultra".parse::<ThinkingLevel>().unwrap_err();
        for level in ThinkingLevel::ALL {
            assert!(err.contains(level.as_str()), "{err}");
        }
    }

    #[tokio::test]
    async fn providers_have_no_web_capability_unless_they_opt_in() {
        let p = Bare;
        assert!(!p.supports_web_search() && !p.supports_web_fetch());
        for err in [
            p.web_search("m", "q").await.unwrap_err(),
            p.web_fetch("m", "https://x").await.unwrap_err(),
        ] {
            assert!(matches!(err, ProviderError::Unsupported(_)));
            assert!(err.to_string().contains("bare"), "{err}");
        }
    }
}
