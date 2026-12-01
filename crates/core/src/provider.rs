//! Provider abstraction: a request goes in, a stream of normalized chunks comes out.

use std::pin::Pin;

use async_trait::async_trait;
use futures_util::Stream;
use serde::{Deserialize, Serialize};

use crate::message::Message;
use crate::tool::ToolSpec;

/// Token accounting. Chunks carry *deltas*: the loop sums every `Usage` chunk,
/// so a provider whose API reports cumulative totals must emit differences.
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
    #[error("stream error: {0}")]
    Stream(String),
    #[error("protocol violation: {0}")]
    Protocol(String),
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
}

pub type ChunkStream = Pin<Box<dyn Stream<Item = Result<StreamChunk, ProviderError>> + Send>>;

/// A model a provider can serve.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    /// Identifier to pass as `ChatRequest::model`.
    pub id: String,
    pub display_name: String,
    /// Name of the provider serving it (`Provider::name`).
    pub provider: String,
    /// Maximum input size in tokens, if known.
    pub context_window: Option<u32>,
    /// Maximum output size in tokens, if known.
    pub max_output_tokens: Option<u32>,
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
}
