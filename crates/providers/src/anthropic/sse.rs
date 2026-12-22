//! Anthropic Messages SSE -> `mot_core::StreamChunk`.
//!
//! `Parser` is a pure state machine over event payloads; `chunk_stream` wires
//! it to a raw byte stream through `eventsource-stream`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Display;

use eventsource_stream::Eventsource;
use futures_util::{Stream, StreamExt};
use mot_core::{ChunkStream, ProviderError, StopReason, StreamChunk, Usage};
use serde::Deserialize;

use super::tool_names;

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Event {
    MessageStart {
        message: MessageStart,
    },
    ContentBlockStart {
        index: u32,
        content_block: BlockStart,
    },
    ContentBlockDelta {
        index: u32,
        delta: Delta,
    },
    ContentBlockStop {
        index: u32,
    },
    MessageDelta {
        delta: MessageDelta,
        usage: Option<WireUsage>,
    },
    MessageStop,
    Ping,
    Error {
        error: ApiError,
    },
    /// Unknown event types are skipped so new API events don't break us.
    #[serde(other)]
    Unknown,
}

#[derive(Deserialize)]
struct MessageStart {
    usage: Option<WireUsage>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum BlockStart {
    Text {
        #[serde(default)]
        text: String,
    },
    Thinking {
        #[serde(default)]
        thinking: String,
        #[serde(default)]
        signature: String,
    },
    ToolUse {
        id: String,
        name: String,
    },
    /// `redacted_thinking`, server tools, ...: not representable, skipped.
    #[serde(other)]
    Other,
}

/// Wire names are `text_delta`, `thinking_delta`, `signature_delta`, `input_json_delta`.
#[derive(Deserialize)]
#[serde(tag = "type")]
enum Delta {
    #[serde(rename = "text_delta")]
    Text { text: String },
    #[serde(rename = "thinking_delta")]
    Thinking { thinking: String },
    #[serde(rename = "signature_delta")]
    Signature { signature: String },
    #[serde(rename = "input_json_delta")]
    InputJson { partial_json: String },
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
struct MessageDelta {
    stop_reason: Option<String>,
}

/// Token counts as reported on the wire. Values are cumulative per message.
#[derive(Deserialize)]
struct WireUsage {
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
    cache_creation_input_tokens: Option<u32>,
    cache_read_input_tokens: Option<u32>,
}

#[derive(Deserialize)]
struct ApiError {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    message: String,
}

#[derive(Clone, Copy)]
enum Block {
    Text,
    Thinking,
    ToolUse,
    Ignored,
}

pub(super) struct Parser {
    open: HashMap<u32, Block>,
    /// Prefix put in front of each thinking block's signature (see `signature`).
    signature_tag: String,
    /// Thinking blocks whose signature already got the tag.
    tagged: HashSet<u32>,
    /// Cumulative usage already emitted; `Usage` chunks carry deltas.
    reported: Usage,
    /// Map Claude Code's PascalCase tool names back to ours.
    claude_code: bool,
    pub(super) finished: bool,
}

impl Parser {
    pub(super) fn new(claude_code: bool, signature_tag: String) -> Self {
        Self {
            open: HashMap::new(),
            signature_tag,
            tagged: HashSet::new(),
            reported: Usage::default(),
            claude_code,
            finished: false,
        }
    }

    /// A piece of block `index`'s signature; the first one is preceded by the
    /// provider tag (chunks are concatenated, so the tag leads the signature).
    fn signature(&mut self, index: u32, piece: String, out: &mut Vec<StreamChunk>) {
        if self.tagged.insert(index) {
            out.push(StreamChunk::ThinkingSignatureDelta(
                self.signature_tag.clone(),
            ));
        }
        out.push(StreamChunk::ThinkingSignatureDelta(piece));
    }

    /// Translate one SSE `data:` payload, appending chunks to `out`.
    pub(super) fn handle(
        &mut self,
        data: &str,
        out: &mut Vec<StreamChunk>,
    ) -> Result<(), ProviderError> {
        let event: Event = serde_json::from_str(data)
            .map_err(|e| ProviderError::Protocol(format!("invalid SSE payload: {e}")))?;
        match event {
            Event::MessageStart { message } => {
                if let Some(u) = message.usage {
                    self.usage(&u, out);
                }
            }
            Event::ContentBlockStart {
                index,
                content_block,
            } => {
                let kind = match content_block {
                    BlockStart::Text { text } => {
                        if !text.is_empty() {
                            out.push(StreamChunk::TextDelta(text));
                        }
                        Block::Text
                    }
                    BlockStart::Thinking {
                        thinking,
                        signature,
                    } => {
                        // Always emitted, even empty: marks the block start.
                        out.push(StreamChunk::ThinkingDelta(thinking));
                        if !signature.is_empty() {
                            self.signature(index, signature, out);
                        }
                        Block::Thinking
                    }
                    BlockStart::ToolUse { id, name } => {
                        let name = if self.claude_code {
                            tool_names::from_wire(&name).into_owned()
                        } else {
                            name
                        };
                        out.push(StreamChunk::ToolUseStart { index, id, name });
                        Block::ToolUse
                    }
                    BlockStart::Other => Block::Ignored,
                };
                self.open.insert(index, kind);
            }
            Event::ContentBlockDelta { index, delta } => {
                let Some(kind) = self.open.get(&index).copied() else {
                    return Err(ProviderError::Protocol(format!(
                        "delta for unopened content block {index}"
                    )));
                };
                match (kind, delta) {
                    (Block::Text, Delta::Text { text }) if !text.is_empty() => {
                        out.push(StreamChunk::TextDelta(text))
                    }
                    (Block::Thinking, Delta::Thinking { thinking }) => {
                        out.push(StreamChunk::ThinkingDelta(thinking))
                    }
                    (Block::Thinking, Delta::Signature { signature }) => {
                        self.signature(index, signature, out)
                    }
                    (Block::ToolUse, Delta::InputJson { partial_json })
                        if !partial_json.is_empty() =>
                    {
                        out.push(StreamChunk::ToolUseDelta {
                            index,
                            partial_json,
                        })
                    }
                    // Empty deltas, citations, deltas for skipped blocks.
                    _ => {}
                }
            }
            Event::ContentBlockStop { index } => {
                if let Some(Block::ToolUse) = self.open.remove(&index) {
                    out.push(StreamChunk::ToolUseEnd { index });
                }
            }
            Event::MessageDelta { delta, usage } => {
                if let Some(u) = usage {
                    self.usage(&u, out);
                }
                if let Some(reason) = delta.stop_reason {
                    out.push(StreamChunk::StopReason(stop_reason(reason)));
                }
            }
            Event::MessageStop => self.finished = true,
            Event::Error { error } => {
                return Err(ProviderError::Stream(format!(
                    "{}: {}",
                    if error.kind.is_empty() {
                        "error"
                    } else {
                        &error.kind
                    },
                    error.message
                )));
            }
            Event::Ping | Event::Unknown => {}
        }
        Ok(())
    }

    /// Emit the growth in usage since the last report as a delta chunk.
    fn usage(&mut self, u: &WireUsage, out: &mut Vec<StreamChunk>) {
        let prev = self.reported;
        let cur = Usage {
            input_tokens: u.input_tokens.unwrap_or(0).max(prev.input_tokens),
            output_tokens: u.output_tokens.unwrap_or(0).max(prev.output_tokens),
            cache_read_tokens: u
                .cache_read_input_tokens
                .unwrap_or(0)
                .max(prev.cache_read_tokens),
            cache_write_tokens: u
                .cache_creation_input_tokens
                .unwrap_or(0)
                .max(prev.cache_write_tokens),
        };
        let delta = Usage {
            input_tokens: cur.input_tokens - prev.input_tokens,
            output_tokens: cur.output_tokens - prev.output_tokens,
            cache_read_tokens: cur.cache_read_tokens - prev.cache_read_tokens,
            cache_write_tokens: cur.cache_write_tokens - prev.cache_write_tokens,
        };
        self.reported = cur;
        if delta != Usage::default() {
            out.push(StreamChunk::Usage(delta));
        }
    }
}

fn stop_reason(s: String) -> StopReason {
    match s.as_str() {
        "end_turn" => StopReason::EndTurn,
        "tool_use" => StopReason::ToolUse,
        "max_tokens" => StopReason::MaxTokens,
        "stop_sequence" => StopReason::StopSequence,
        _ => StopReason::Other(s),
    }
}

struct State<S> {
    events: S,
    parser: Parser,
    queue: VecDeque<StreamChunk>,
    scratch: Vec<StreamChunk>,
    ended: bool,
}

/// Adapt a raw HTTP body (any chunking) into normalized chunks. Ends after
/// `message_stop`; a connection that closes earlier yields an error. With
/// `claude_code`, built-in tool names are mapped from the PascalCase wire form.
pub(super) fn chunk_stream<S, B, E>(
    bytes: S,
    claude_code: bool,
    signature_tag: String,
) -> ChunkStream
where
    S: Stream<Item = Result<B, E>> + Send + 'static,
    B: AsRef<[u8]> + Send + 'static,
    E: Display + Send + 'static,
{
    let state = State {
        events: Box::pin(bytes).eventsource(),
        parser: Parser::new(claude_code, signature_tag),
        queue: VecDeque::new(),
        scratch: Vec::new(),
        ended: false,
    };
    Box::pin(futures_util::stream::unfold(state, |mut st| async move {
        loop {
            if let Some(chunk) = st.queue.pop_front() {
                return Some((Ok(chunk), st));
            }
            if st.ended {
                return None;
            }
            match st.events.next().await {
                Some(Ok(event)) => {
                    if event.data.is_empty() {
                        continue;
                    }
                    match st.parser.handle(&event.data, &mut st.scratch) {
                        Ok(()) => {
                            st.queue.extend(st.scratch.drain(..));
                            st.ended = st.parser.finished;
                        }
                        Err(e) => {
                            st.ended = true;
                            st.scratch.clear();
                            return Some((Err(e), st));
                        }
                    }
                }
                Some(Err(e)) => {
                    st.ended = true;
                    return Some((Err(ProviderError::Stream(e.to_string())), st));
                }
                None => {
                    st.ended = true;
                    if !st.parser.finished {
                        let e =
                            ProviderError::Stream("connection closed before message_stop".into());
                        return Some((Err(e), st));
                    }
                }
            }
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mot_core::{
        AgentConfig, AgentLoop, CancellationToken, ChatRequest, ContentBlock, Message, Provider,
        RuntimeSettings, SessionId, ToolRegistry,
    };
    use std::sync::Arc;
    use tokio::sync::{RwLock, mpsc};

    /// Build raw SSE text from `(event, json)` pairs.
    fn sse(events: &[(&str, &str)]) -> String {
        events
            .iter()
            .map(|(e, d)| format!("event: {e}\ndata: {d}\n\n"))
            .collect()
    }

    const TAG: &str = "anthropic:anthropic:";

    /// Feed `raw` through the full byte-stream pipeline in `split`-byte pieces.
    async fn run(raw: &str, split: usize) -> Vec<Result<StreamChunk, ProviderError>> {
        run_as(raw, split, false).await
    }

    async fn run_as(
        raw: &str,
        split: usize,
        claude_code: bool,
    ) -> Vec<Result<StreamChunk, ProviderError>> {
        let pieces: Vec<Result<Vec<u8>, std::convert::Infallible>> = raw
            .as_bytes()
            .chunks(split)
            .map(|c| Ok(c.to_vec()))
            .collect();
        chunk_stream(futures_util::stream::iter(pieces), claude_code, TAG.into())
            .collect()
            .await
    }

    async fn ok(raw: &str, split: usize) -> Vec<StreamChunk> {
        run(raw, split)
            .await
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    fn usage(i: u32, o: u32, cr: u32, cw: u32) -> StreamChunk {
        StreamChunk::Usage(Usage {
            input_tokens: i,
            output_tokens: o,
            cache_read_tokens: cr,
            cache_write_tokens: cw,
        })
    }

    const START: (&str, &str) = (
        "message_start",
        r#"{"type":"message_start","message":{"id":"msg_01","type":"message","role":"assistant","content":[],"model":"claude-sonnet-4-5","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":25,"cache_creation_input_tokens":3,"cache_read_input_tokens":7,"output_tokens":1}}}"#,
    );
    const PING: (&str, &str) = ("ping", r#"{"type": "ping"}"#);
    const STOP: (&str, &str) = ("message_stop", r#"{"type":"message_stop"}"#);

    fn text_fixture() -> String {
        sse(&[
            START,
            (
                "content_block_start",
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            ),
            PING,
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" wörld ✓"}}"#,
            ),
            (
                "content_block_stop",
                r#"{"type":"content_block_stop","index":0}"#,
            ),
            (
                "message_delta",
                r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":15}}"#,
            ),
            STOP,
        ])
    }

    fn tool_fixture() -> String {
        sse(&[
            START,
            (
                "content_block_start",
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me "}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"think."}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"EqQBCgIYAhIM"}}"#,
            ),
            (
                "content_block_stop",
                r#"{"type":"content_block_stop","index":0}"#,
            ),
            (
                "content_block_start",
                r#"{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Checking."}}"#,
            ),
            (
                "content_block_stop",
                r#"{"type":"content_block_stop","index":1}"#,
            ),
            (
                "content_block_start",
                r#"{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_01A","name":"get_weather","input":{}}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":""}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"loc"}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"ation\": \"San Fra"}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"ncisco\"}"}}"#,
            ),
            (
                "content_block_stop",
                r#"{"type":"content_block_stop","index":2}"#,
            ),
            (
                "message_delta",
                r#"{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":42}}"#,
            ),
            STOP,
        ])
    }

    #[tokio::test]
    async fn text_stream_emits_exact_chunks_with_usage_deltas() {
        let expected = vec![
            usage(25, 1, 7, 3),
            StreamChunk::TextDelta("Hello".into()),
            StreamChunk::TextDelta(" wörld ✓".into()),
            // output_tokens is cumulative on the wire (1 -> 15): delta is 14.
            usage(0, 14, 0, 0),
            StreamChunk::StopReason(StopReason::EndTurn),
        ];
        let raw = text_fixture();
        // Whole, and split at every awkward boundary (mid-line, mid-UTF-8).
        for split in [raw.len(), 64, 7, 3, 1] {
            assert_eq!(ok(&raw, split).await, expected, "split={split}");
        }
    }

    #[tokio::test]
    async fn thinking_and_multi_chunk_tool_call() {
        let expected = vec![
            usage(25, 1, 7, 3),
            StreamChunk::ThinkingDelta(String::new()),
            StreamChunk::ThinkingDelta("Let me ".into()),
            StreamChunk::ThinkingDelta("think.".into()),
            StreamChunk::ThinkingSignatureDelta(TAG.into()),
            StreamChunk::ThinkingSignatureDelta("EqQBCgIYAhIM".into()),
            StreamChunk::TextDelta("Checking.".into()),
            StreamChunk::ToolUseStart {
                index: 2,
                id: "toolu_01A".into(),
                name: "get_weather".into(),
            },
            // The empty partial_json fragment is dropped.
            StreamChunk::ToolUseDelta {
                index: 2,
                partial_json: "{\"loc".into(),
            },
            StreamChunk::ToolUseDelta {
                index: 2,
                partial_json: "ation\": \"San Fra".into(),
            },
            StreamChunk::ToolUseDelta {
                index: 2,
                partial_json: "ncisco\"}".into(),
            },
            StreamChunk::ToolUseEnd { index: 2 },
            usage(0, 41, 0, 0),
            StreamChunk::StopReason(StopReason::ToolUse),
        ];
        let raw = tool_fixture();
        for split in [raw.len(), 11, 1] {
            assert_eq!(ok(&raw, split).await, expected, "split={split}");
        }
    }

    #[tokio::test]
    async fn provider_chunks_assemble_into_a_replayable_assistant_message() {
        // Full path: SSE bytes -> chunks -> mot-core's AgentLoop -> history.
        struct Fixture(std::sync::Mutex<Option<String>>);

        #[async_trait::async_trait]
        impl Provider for Fixture {
            fn name(&self) -> &str {
                "fixture"
            }
            async fn stream(&self, _: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
                let raw = self.0.lock().unwrap().take();
                let raw = raw.ok_or_else(|| ProviderError::Request("script exhausted".into()))?;
                let piece: Result<Vec<u8>, std::convert::Infallible> = Ok(raw.into_bytes());
                Ok(chunk_stream(
                    futures_util::stream::iter([piece]),
                    false,
                    TAG.into(),
                ))
            }
        }

        let (tx, _rx) = mpsc::unbounded_channel();
        // One turn only: the unregistered tool yields an error result and the
        // second request fails, leaving turn one's message to inspect.
        struct One(Arc<dyn Provider>);

        #[async_trait::async_trait]
        impl mot_core::ProviderResolver for One {
            async fn resolve(&self, _: &str) -> Result<Arc<dyn Provider>, ProviderError> {
                Ok(self.0.clone())
            }
            fn names(&self) -> Vec<String> {
                vec!["anthropic".into()]
            }
        }

        let agent = AgentLoop::new(
            SessionId::new(),
            Arc::new(One(Arc::new(Fixture(std::sync::Mutex::new(Some(
                tool_fixture(),
            )))))),
            Arc::new(RwLock::new(ToolRegistry::new())),
            tx,
            AgentConfig::new(),
            RuntimeSettings::new(mot_core::ModelRef::new("anthropic", "m")),
        );
        let mut history = vec![Message::user("weather?")];
        let _ = agent.run(&mut history, &CancellationToken::new()).await;

        assert_eq!(
            history[1].content,
            [
                ContentBlock::Thinking {
                    thinking: "Let me think.".into(),
                    signature: Some("anthropic:anthropic:EqQBCgIYAhIM".into()),
                },
                ContentBlock::Text {
                    text: "Checking.".into()
                },
                ContentBlock::ToolUse {
                    id: "toolu_01A".into(),
                    name: "get_weather".into(),
                    input: serde_json::json!({"location":"San Francisco"}),
                },
            ]
        );
    }

    #[tokio::test]
    async fn signature_only_thinking_block_still_gets_a_block() {
        let raw = sse(&[
            (
                "content_block_start",
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"SIG"}}"#,
            ),
            (
                "content_block_stop",
                r#"{"type":"content_block_stop","index":0}"#,
            ),
            STOP,
        ]);
        assert_eq!(
            ok(&raw, 1000).await,
            [
                StreamChunk::ThinkingDelta(String::new()),
                StreamChunk::ThinkingSignatureDelta(TAG.into()),
                StreamChunk::ThinkingSignatureDelta("SIG".into()),
            ]
        );
    }

    #[tokio::test]
    async fn each_signed_thinking_block_gets_the_tag_once_and_unsigned_ones_none() {
        let start = |i: u32, sig: &str| {
            format!(
                r#"{{"type":"content_block_start","index":{i},"content_block":{{"type":"thinking","thinking":"","signature":"{sig}"}}}}"#
            )
        };
        let delta = |i: u32, sig: &str| {
            format!(
                r#"{{"type":"content_block_delta","index":{i},"delta":{{"type":"signature_delta","signature":"{sig}"}}}}"#
            )
        };
        let stop = |i: u32| format!(r#"{{"type":"content_block_stop","index":{i}}}"#);
        let events = [
            start(0, ""),
            delta(0, "A1"),
            delta(0, "A2"),
            stop(0),
            // The signature may already be on the block start.
            start(1, "B1"),
            delta(1, "B2"),
            stop(1),
            // No signature at all: nothing to tag.
            start(2, ""),
            stop(2),
        ];
        let mut events: Vec<(&str, &str)> = events.iter().map(|e| ("x", e.as_str())).collect();
        events.push(STOP);
        let chunks = ok(&sse(&events), 1000).await;
        let signatures: Vec<&str> = chunks
            .iter()
            .filter_map(|c| match c {
                StreamChunk::ThinkingSignatureDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            signatures,
            [TAG, "A1", "A2", TAG, "B1", "B2"],
            "tag leads each signed block"
        );
        // Concatenated per block, as the agent does, the result is `<tag><signature>`.
        assert_eq!(signatures[..3].concat(), "anthropic:anthropic:A1A2");
    }

    #[tokio::test]
    async fn parameterless_tool_call_emits_start_and_end_only() {
        let raw = sse(&[
            (
                "content_block_start",
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"now","input":{}}}"#,
            ),
            (
                "content_block_stop",
                r#"{"type":"content_block_stop","index":0}"#,
            ),
            STOP,
        ]);
        assert_eq!(
            ok(&raw, 1000).await,
            [
                StreamChunk::ToolUseStart {
                    index: 0,
                    id: "t".into(),
                    name: "now".into()
                },
                StreamChunk::ToolUseEnd { index: 0 },
            ]
        );
    }

    #[tokio::test]
    async fn unknown_events_blocks_and_deltas_are_skipped() {
        let raw = sse(&[
            ("future_event", r#"{"type":"future_event","x":1}"#),
            (
                "content_block_start",
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"s","name":"web_search","input":{}}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{}"}}"#,
            ),
            (
                "content_block_stop",
                r#"{"type":"content_block_stop","index":0}"#,
            ),
            (
                "content_block_start",
                r#"{"type":"content_block_start","index":1,"content_block":{"type":"text","text":"","citations":[]}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":1,"delta":{"type":"citations_delta","citation":{}}}"#,
            ),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"ok"}}"#,
            ),
            (
                "message_delta",
                r#"{"type":"message_delta","delta":{"stop_reason":"pause_turn"},"usage":{"output_tokens":0}}"#,
            ),
            STOP,
        ]);
        assert_eq!(
            ok(&raw, 1000).await,
            [
                StreamChunk::TextDelta("ok".into()),
                StreamChunk::StopReason(StopReason::Other("pause_turn".into())),
            ]
        );
    }

    #[tokio::test]
    async fn stop_reasons_map() {
        for (wire, want) in [
            ("end_turn", StopReason::EndTurn),
            ("tool_use", StopReason::ToolUse),
            ("max_tokens", StopReason::MaxTokens),
            ("stop_sequence", StopReason::StopSequence),
        ] {
            assert_eq!(stop_reason(wire.into()), want);
        }
    }

    #[tokio::test]
    async fn error_event_ends_the_stream_with_the_api_error() {
        let raw = sse(&[
            START,
            (
                "error",
                r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
            ),
            // Must never be reached.
            (
                "content_block_start",
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":"zzz"}}"#,
            ),
        ]);
        let items = run(&raw, 1000).await;
        assert_eq!(items.len(), 2, "{items:?}");
        assert!(items[0].is_ok());
        match &items[1] {
            Err(ProviderError::Stream(m)) => assert_eq!(m, "overloaded_error: Overloaded"),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[tokio::test]
    async fn connection_closed_before_message_stop_is_an_error() {
        let raw = sse(&[
            START,
            (
                "content_block_start",
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":"hi"}}"#,
            ),
        ]);
        let items = run(&raw, 1000).await;
        assert!(matches!(
            items.last(),
            Some(Err(ProviderError::Stream(m))) if m.contains("message_stop")
        ));
    }

    #[tokio::test]
    async fn malformed_payload_and_orphan_delta_are_protocol_errors() {
        let items = run("data: {not json\n\n", 1000).await;
        assert!(matches!(items[0], Err(ProviderError::Protocol(_))));

        let raw = sse(&[(
            "content_block_delta",
            r#"{"type":"content_block_delta","index":9,"delta":{"type":"text_delta","text":"x"}}"#,
        )]);
        let items = run(&raw, 1000).await;
        assert!(matches!(items[0], Err(ProviderError::Protocol(_))));
    }

    #[tokio::test]
    async fn stream_stops_after_message_stop() {
        let mut raw = text_fixture();
        raw.push_str("event: ping\ndata: {\"type\":\"ping\"}\n\n");
        let items = ok(&raw, 1000).await;
        assert_eq!(items.len(), 5);
    }

    fn tool_call_sse(name: &str) -> String {
        let start = format!(
            r#"{{"type":"content_block_start","index":0,"content_block":{{"type":"tool_use","id":"t","name":"{name}","input":{{}}}}}}"#
        );
        sse(&[
            ("content_block_start", start.as_str()),
            (
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"a\":1}"}}"#,
            ),
            (
                "content_block_stop",
                r#"{"type":"content_block_stop","index":0}"#,
            ),
            STOP,
        ])
    }

    fn started_name(chunks: Vec<Result<StreamChunk, ProviderError>>) -> String {
        chunks
            .into_iter()
            .find_map(|c| match c {
                Ok(StreamChunk::ToolUseStart { name, .. }) => Some(name),
                _ => None,
            })
            .expect("a ToolUseStart chunk")
    }

    #[tokio::test]
    async fn claude_code_mode_maps_builtin_tool_names_back_to_lowercase() {
        for (wire, ours) in [
            ("Read", "read"),
            ("Write", "write"),
            ("Edit", "edit"),
            ("Bash", "bash"),
            ("Grep", "grep"),
            ("Glob", "glob"),
            ("mcp__fs__Read", "mcp__fs__Read"),
            ("use_skill", "use_skill"),
        ] {
            let got = started_name(run_as(&tool_call_sse(wire), 1000, true).await);
            assert_eq!(got, ours, "wire name {wire}");
        }
    }

    #[tokio::test]
    async fn standard_mode_leaves_tool_names_alone() {
        let got = started_name(run_as(&tool_call_sse("Read"), 1000, false).await);
        assert_eq!(got, "Read");
    }
}
