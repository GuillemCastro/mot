//! Assembles one streamed response into message blocks and tool calls.

use std::collections::HashMap;

use serde_json::{Value, json};

use crate::message::ContentBlock;
use crate::provider::{ProviderError, StopReason, StreamChunk, Usage};

pub(super) struct Call {
    pub(super) id: String,
    pub(super) name: String,
    /// `Err` holds why the streamed arguments could not be parsed.
    pub(super) input: Result<Value, String>,
}

pub(super) struct Turn {
    pub(super) blocks: Vec<ContentBlock>,
    pub(super) calls: Vec<Call>,
    pub(super) usage: Usage,
    pub(super) stop_reason: Option<StopReason>,
}

struct PendingCall {
    /// Position of the placeholder `ToolUse` block.
    pos: usize,
    json: String,
}

/// Pure chunk-to-message assembler; performs no I/O and emits no events.
#[derive(Default)]
pub(super) struct TurnBuilder {
    blocks: Vec<ContentBlock>,
    pending: HashMap<u32, PendingCall>,
    /// Block position -> parse failure for that tool call's arguments.
    invalid: HashMap<usize, String>,
    usage: Usage,
    stop_reason: Option<StopReason>,
}

impl TurnBuilder {
    pub(super) fn apply(&mut self, chunk: &StreamChunk) -> Result<(), ProviderError> {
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

    pub(super) fn finish(mut self) -> Turn {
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
