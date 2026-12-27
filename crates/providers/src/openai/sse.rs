//! OpenAI Responses SSE -> `mot_core::StreamChunk`.
//!
//! `Parser` is a pure state machine over event payloads. `chunk_stream` wires
//! it to a raw byte stream through `eventsource-stream`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Display;

use eventsource_stream::Eventsource;
use futures_util::{Stream, StreamExt};
use mot_core::{ChunkStream, ProviderError, StopReason, StreamChunk, Usage};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(tag = "type")]
enum Event {
    #[serde(rename = "response.output_item.added")]
    ItemAdded { output_index: u32, item: Item },
    #[serde(rename = "response.output_item.done")]
    /// Kept raw: a finished reasoning item is stored whole.
    ItemDone {
        output_index: u32,
        item: serde_json::Value,
    },
    #[serde(rename = "response.output_text.delta")]
    Text { delta: String },
    #[serde(rename = "response.refusal.delta")]
    Refusal { delta: String },
    #[serde(rename = "response.reasoning_summary_part.added")]
    SummaryPart { summary_index: u32 },
    #[serde(rename = "response.reasoning_summary_text.delta")]
    SummaryText { delta: String },
    #[serde(rename = "response.function_call_arguments.delta")]
    Arguments { output_index: u32, delta: String },
    #[serde(rename = "response.completed")]
    Completed { response: Finished },
    #[serde(rename = "response.incomplete")]
    Incomplete { response: Finished },
    #[serde(rename = "response.failed")]
    Failed { response: Finished },
    #[serde(rename = "error")]
    Error {
        #[serde(default)]
        code: Option<String>,
        #[serde(default)]
        message: String,
    },
    /// Everything else (`response.created`, `.in_progress`, `.content_part.*`,
    /// `*.done` summaries, ...) carries nothing we have not already streamed.
    #[serde(other)]
    Unknown,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Item {
    Reasoning,
    FunctionCall {
        call_id: String,
        name: String,
    },
    /// Messages, built-in tool calls, ...: nothing to open or close.
    #[serde(other)]
    Other,
}

/// The `response` object of a terminal event.
#[derive(Deserialize)]
struct Finished {
    usage: Option<WireUsage>,
    incomplete_details: Option<Incomplete>,
    error: Option<WireError>,
}

#[derive(Deserialize)]
struct Incomplete {
    reason: Option<String>,
}

#[derive(Deserialize)]
struct WireError {
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    message: String,
}

#[derive(Deserialize)]
struct WireUsage {
    #[serde(default)]
    input_tokens: u32,
    #[serde(default)]
    output_tokens: u32,
    input_tokens_details: Option<InputDetails>,
}

#[derive(Deserialize)]
struct InputDetails {
    #[serde(default)]
    cached_tokens: u32,
    /// GPT-5.6 and later report cache writes separately.
    #[serde(default)]
    cache_write_tokens: u32,
}

impl WireUsage {
    /// `input_tokens` counts everything sent, cached or not. `Usage` counts
    /// only what was neither read from nor written to the cache, as for
    /// Anthropic.
    fn normalized(&self) -> Usage {
        let (read, write) = self
            .input_tokens_details
            .as_ref()
            .map_or((0, 0), |d| (d.cached_tokens, d.cache_write_tokens));
        Usage {
            input_tokens: self.input_tokens.saturating_sub(read).saturating_sub(write),
            output_tokens: self.output_tokens,
            cache_read_tokens: read,
            cache_write_tokens: write,
        }
    }
}

enum Block {
    Reasoning,
    ToolUse,
}

pub(super) struct Parser {
    /// Prefix put in front of each reasoning item stored as a signature.
    signature_tag: String,
    open: HashMap<u32, Block>,
    /// Tool calls that streamed argument deltas, so `.done` need not repeat them.
    streamed_args: HashSet<u32>,
    saw_tool_call: bool,
    pub(super) finished: bool,
}

impl Parser {
    pub(super) fn new(signature_tag: String) -> Self {
        Self {
            signature_tag,
            open: HashMap::new(),
            streamed_args: HashSet::new(),
            saw_tool_call: false,
            finished: false,
        }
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
            Event::ItemAdded { output_index, item } => match item {
                Item::Reasoning => {
                    // Always emitted, even empty: marks the block start.
                    out.push(StreamChunk::ThinkingDelta(String::new()));
                    self.open.insert(output_index, Block::Reasoning);
                }
                Item::FunctionCall { call_id, name, .. } => {
                    self.saw_tool_call = true;
                    out.push(StreamChunk::ToolUseStart {
                        index: output_index,
                        id: call_id,
                        name,
                    });
                    self.open.insert(output_index, Block::ToolUse);
                }
                Item::Other => {}
            },
            Event::ItemDone {
                output_index,
                mut item,
            } => match self.open.remove(&output_index) {
                Some(Block::ToolUse) => {
                    let arguments = match item.get_mut("arguments").map(serde_json::Value::take) {
                        Some(serde_json::Value::String(a)) => a,
                        _ => String::new(),
                    };
                    // Servers that do not stream arguments send them whole here.
                    if !arguments.is_empty() && !self.streamed_args.remove(&output_index) {
                        out.push(StreamChunk::ToolUseDelta {
                            index: output_index,
                            partial_json: arguments,
                        });
                    }
                    out.push(StreamChunk::ToolUseEnd {
                        index: output_index,
                    });
                }
                Some(Block::Reasoning) => {
                    // Without `encrypted_content` the item cannot be replayed
                    // statelessly, so the block stays unsigned.
                    let encrypted = item
                        .get("encrypted_content")
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|e| !e.is_empty());
                    if encrypted {
                        out.push(StreamChunk::ThinkingSignatureDelta(format!(
                            "{}{item}",
                            self.signature_tag
                        )));
                    }
                }
                None => {}
            },
            Event::Text { delta } | Event::Refusal { delta } => {
                if !delta.is_empty() {
                    out.push(StreamChunk::TextDelta(delta));
                }
            }
            Event::SummaryPart { summary_index } => {
                // Parts after the first are separate paragraphs.
                if summary_index > 0 {
                    out.push(StreamChunk::ThinkingDelta("\n\n".into()));
                }
            }
            Event::SummaryText { delta } => out.push(StreamChunk::ThinkingDelta(delta)),
            Event::Arguments {
                output_index,
                delta,
            } => {
                if matches!(self.open.get(&output_index), Some(Block::ToolUse)) && !delta.is_empty()
                {
                    self.streamed_args.insert(output_index);
                    out.push(StreamChunk::ToolUseDelta {
                        index: output_index,
                        partial_json: delta,
                    });
                }
            }
            Event::Completed { response } => {
                self.finish(response.usage, out);
                out.push(StreamChunk::StopReason(if self.saw_tool_call {
                    StopReason::ToolUse
                } else {
                    StopReason::EndTurn
                }));
            }
            Event::Incomplete { response } => {
                self.finish(response.usage, out);
                let reason = response
                    .incomplete_details
                    .and_then(|d| d.reason)
                    .unwrap_or_default();
                out.push(StreamChunk::StopReason(match reason.as_str() {
                    "max_output_tokens" => StopReason::MaxTokens,
                    _ => StopReason::Other(reason),
                }));
            }
            Event::Failed { response } => {
                self.finished = true;
                let e = response.error.unwrap_or(WireError {
                    code: None,
                    message: String::new(),
                });
                return Err(stream_error(e.code, e.message));
            }
            Event::Error { code, message } => {
                self.finished = true;
                return Err(stream_error(code, message));
            }
            Event::Unknown => {}
        }
        Ok(())
    }

    fn finish(&mut self, usage: Option<WireUsage>, out: &mut Vec<StreamChunk>) {
        self.finished = true;
        if let Some(usage) = usage.map(|u| u.normalized())
            && usage != Usage::default()
        {
            out.push(StreamChunk::Usage(usage));
        }
    }
}

pub(super) fn stream_error(code: Option<String>, message: String) -> ProviderError {
    let text = match (code.filter(|c| !c.is_empty()), message.is_empty()) {
        (Some(code), false) => format!("{code}: {message}"),
        (Some(code), true) => code,
        (None, false) => message,
        (None, true) => "the response failed".to_string(),
    };
    if crate::http::is_context_overflow(&text) {
        return ProviderError::ContextOverflow(text);
    }
    ProviderError::Stream(text)
}

/// A wire's event translator, driven by [`drive`].
pub(super) trait WireParser: Send + 'static {
    /// Translate one SSE `data:` payload (never empty, never `[DONE]`).
    fn handle(&mut self, data: &str, out: &mut Vec<StreamChunk>) -> Result<(), ProviderError>;
    /// The response is complete: stop reading.
    fn finished(&self) -> bool;
    /// The `data: [DONE]` marker or the end of the body arrived first.
    /// Returns whether the response is complete. Incomplete means the
    /// connection closed early.
    fn end(&mut self, out: &mut Vec<StreamChunk>) -> bool;
}

impl WireParser for Parser {
    fn handle(&mut self, data: &str, out: &mut Vec<StreamChunk>) -> Result<(), ProviderError> {
        Parser::handle(self, data, out)
    }

    fn finished(&self) -> bool {
        self.finished
    }

    fn end(&mut self, _out: &mut Vec<StreamChunk>) -> bool {
        self.finished
    }
}

struct State<S, P> {
    events: S,
    parser: P,
    queue: VecDeque<StreamChunk>,
    scratch: Vec<StreamChunk>,
    ended: bool,
}

/// Adapt a raw HTTP body (any chunking) into normalized chunks. Ends after the
/// terminal `response.*` event. A connection that closes earlier yields an error.
pub(super) fn chunk_stream<S, B, E>(bytes: S, signature_tag: String) -> ChunkStream
where
    S: Stream<Item = Result<B, E>> + Send + 'static,
    B: AsRef<[u8]> + Send + 'static,
    E: Display + Send + 'static,
{
    drive(bytes, Parser::new(signature_tag))
}

/// Feed an SSE body through `parser`. Ends once the parser is finished. A
/// body that ends (or says `[DONE]`) before then yields an error.
pub(super) fn drive<S, B, E, P>(bytes: S, parser: P) -> ChunkStream
where
    S: Stream<Item = Result<B, E>> + Send + 'static,
    B: AsRef<[u8]> + Send + 'static,
    E: Display + Send + 'static,
    P: WireParser,
{
    let state = State {
        events: Box::pin(bytes).eventsource(),
        parser,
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
            let event = st.events.next().await;
            let data = match &event {
                Some(Ok(event)) if event.data.is_empty() => continue,
                Some(Ok(event)) if event.data.trim() != "[DONE]" => event.data.as_str(),
                Some(Err(e)) => {
                    st.ended = true;
                    return Some((Err(ProviderError::Stream(e.to_string())), st));
                }
                // `[DONE]` or the end of the body.
                _ => {
                    st.ended = true;
                    let complete = st.parser.end(&mut st.scratch);
                    st.queue.extend(st.scratch.drain(..));
                    if !complete {
                        let e = ProviderError::Stream(
                            "connection closed before the response finished".into(),
                        );
                        st.queue.clear();
                        return Some((Err(e), st));
                    }
                    continue;
                }
            };
            let handled = st.parser.handle(data, &mut st.scratch);
            st.queue.extend(st.scratch.drain(..));
            st.ended = st.parser.finished();
            if let Err(e) = handled {
                st.ended = true;
                return Some((Err(e), st));
            }
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TAG: &str = "openai:openai:";

    /// Raw SSE text from `(event, json)` pairs.
    fn sse(events: &[(&str, &str)]) -> String {
        events
            .iter()
            .map(|(e, d)| format!("event: {e}\ndata: {d}\n\n"))
            .collect()
    }

    async fn run(raw: &str, split: usize) -> Vec<Result<StreamChunk, ProviderError>> {
        let pieces: Vec<Result<Vec<u8>, std::convert::Infallible>> = raw
            .as_bytes()
            .chunks(split)
            .map(|c| Ok(c.to_vec()))
            .collect();
        chunk_stream(futures_util::stream::iter(pieces), TAG.into())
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

    const TEXT: &[(&str, &str)] = &[
        (
            "response.created",
            r#"{"type":"response.created","response":{"status":"in_progress"}}"#,
        ),
        (
            "response.output_item.added",
            r#"{"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"msg_1","role":"assistant","content":[]}}"#,
        ),
        (
            "response.output_text.delta",
            r#"{"type":"response.output_text.delta","output_index":0,"delta":"Hel"}"#,
        ),
        (
            "response.output_text.delta",
            r#"{"type":"response.output_text.delta","output_index":0,"delta":"lo"}"#,
        ),
        (
            "response.output_item.done",
            r#"{"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_1"}}"#,
        ),
        (
            "response.completed",
            r#"{"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":100,"output_tokens":7,"input_tokens_details":{"cached_tokens":60},"output_tokens_details":{"reasoning_tokens":3}}}}"#,
        ),
    ];

    #[tokio::test]
    async fn text_streams_then_usage_then_the_stop_reason() {
        let chunks = ok(&sse(TEXT), 4096).await;
        assert_eq!(
            chunks,
            [
                StreamChunk::TextDelta("Hel".into()),
                StreamChunk::TextDelta("lo".into()),
                usage(40, 7, 60, 0),
                StreamChunk::StopReason(StopReason::EndTurn),
            ]
        );
    }

    #[tokio::test]
    async fn any_chunking_of_the_bytes_gives_the_same_result() {
        let raw = sse(TEXT);
        let whole = ok(&raw, raw.len()).await;
        for split in [1, 3, 17, 64] {
            assert_eq!(ok(&raw, split).await, whole, "split {split}");
        }
    }

    #[tokio::test]
    async fn usage_subtracts_cache_reads_and_writes_from_the_input() {
        let raw = sse(&[(
            "response.completed",
            r#"{"type":"response.completed","response":{"usage":{"input_tokens":1000,"output_tokens":5,"input_tokens_details":{"cached_tokens":300,"cache_write_tokens":200}}}}"#,
        )]);
        let chunks = ok(&raw, 4096).await;
        assert_eq!(chunks[0], usage(500, 5, 300, 200));
    }

    #[tokio::test]
    async fn usage_without_details_is_all_uncached_input() {
        let raw = sse(&[(
            "response.completed",
            r#"{"type":"response.completed","response":{"usage":{"input_tokens":9,"output_tokens":1}}}"#,
        )]);
        assert_eq!(ok(&raw, 4096).await[0], usage(9, 1, 0, 0));
    }

    #[tokio::test]
    async fn tool_calls_stream_arguments_and_stop_for_tool_use() {
        let raw = sse(&[
            (
                "response.output_item.added",
                r#"{"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_1","call_id":"call_9","name":"read","arguments":""}}"#,
            ),
            (
                "response.function_call_arguments.delta",
                r#"{"type":"response.function_call_arguments.delta","output_index":1,"delta":"{\"path\""}"#,
            ),
            (
                "response.function_call_arguments.delta",
                r#"{"type":"response.function_call_arguments.delta","output_index":1,"delta":":\"a\"}"}"#,
            ),
            (
                "response.function_call_arguments.done",
                r#"{"type":"response.function_call_arguments.done","output_index":1,"arguments":"{\"path\":\"a\"}"}"#,
            ),
            (
                "response.output_item.done",
                r#"{"type":"response.output_item.done","output_index":1,"item":{"type":"function_call","call_id":"call_9","name":"read","arguments":"{\"path\":\"a\"}"}}"#,
            ),
            (
                "response.completed",
                r#"{"type":"response.completed","response":{}}"#,
            ),
        ]);
        assert_eq!(
            ok(&raw, 4096).await,
            [
                StreamChunk::ToolUseStart {
                    index: 1,
                    id: "call_9".into(),
                    name: "read".into()
                },
                StreamChunk::ToolUseDelta {
                    index: 1,
                    partial_json: "{\"path\"".into()
                },
                StreamChunk::ToolUseDelta {
                    index: 1,
                    partial_json: ":\"a\"}".into()
                },
                StreamChunk::ToolUseEnd { index: 1 },
                StreamChunk::StopReason(StopReason::ToolUse),
            ]
        );
    }

    #[tokio::test]
    async fn arguments_sent_only_when_the_call_is_done_are_not_lost() {
        let raw = sse(&[
            (
                "response.output_item.added",
                r#"{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","call_id":"c","name":"ls"}}"#,
            ),
            (
                "response.output_item.done",
                r#"{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","call_id":"c","name":"ls","arguments":"{}"}}"#,
            ),
            (
                "response.completed",
                r#"{"type":"response.completed","response":{}}"#,
            ),
        ]);
        let chunks = ok(&raw, 4096).await;
        assert_eq!(
            chunks[1],
            StreamChunk::ToolUseDelta {
                index: 0,
                partial_json: "{}".into()
            }
        );
        assert_eq!(chunks[2], StreamChunk::ToolUseEnd { index: 0 });
    }

    #[tokio::test]
    async fn reasoning_summaries_stream_as_thinking_with_paragraph_breaks() {
        let raw = sse(&[
            (
                "response.output_item.added",
                r#"{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[]}}"#,
            ),
            (
                "response.reasoning_summary_part.added",
                r#"{"type":"response.reasoning_summary_part.added","output_index":0,"summary_index":0,"part":{"type":"summary_text","text":""}}"#,
            ),
            (
                "response.reasoning_summary_text.delta",
                r#"{"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":0,"delta":"First."}"#,
            ),
            (
                "response.reasoning_summary_part.added",
                r#"{"type":"response.reasoning_summary_part.added","output_index":0,"summary_index":1,"part":{"type":"summary_text","text":""}}"#,
            ),
            (
                "response.reasoning_summary_text.delta",
                r#"{"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":1,"delta":"Second."}"#,
            ),
            (
                "response.output_item.done",
                r#"{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_1"}}"#,
            ),
            (
                "response.completed",
                r#"{"type":"response.completed","response":{}}"#,
            ),
        ]);
        assert_eq!(
            ok(&raw, 4096).await,
            [
                StreamChunk::ThinkingDelta(String::new()),
                StreamChunk::ThinkingDelta("First.".into()),
                StreamChunk::ThinkingDelta("\n\n".into()),
                StreamChunk::ThinkingDelta("Second.".into()),
                StreamChunk::StopReason(StopReason::EndTurn),
            ]
        );
    }

    #[tokio::test]
    async fn an_incomplete_response_reports_why() {
        let raw = |reason: &str| {
            sse(&[(
                "response.incomplete",
                &format!(
                    r#"{{"type":"response.incomplete","response":{{"incomplete_details":{{"reason":"{reason}"}},"usage":{{"input_tokens":5,"output_tokens":9}}}}}}"#
                ),
            )])
        };
        let chunks = ok(&raw("max_output_tokens"), 4096).await;
        assert_eq!(chunks[0], usage(5, 9, 0, 0));
        assert_eq!(chunks[1], StreamChunk::StopReason(StopReason::MaxTokens));
        let chunks = ok(&raw("content_filter"), 4096).await;
        assert_eq!(
            chunks[1],
            StreamChunk::StopReason(StopReason::Other("content_filter".into()))
        );
    }

    #[tokio::test]
    async fn failures_become_stream_errors_after_the_chunks_before_them() {
        let raw = sse(&[
            (
                "response.output_text.delta",
                r#"{"type":"response.output_text.delta","output_index":0,"delta":"par"}"#,
            ),
            (
                "response.failed",
                r#"{"type":"response.failed","response":{"error":{"code":"server_error","message":"boom"}}}"#,
            ),
            (
                "response.output_text.delta",
                r#"{"type":"response.output_text.delta","output_index":0,"delta":"never"}"#,
            ),
        ]);
        let out = run(&raw, 4096).await;
        assert_eq!(out.len(), 2, "nothing after the failure");
        assert!(matches!(&out[0], Ok(StreamChunk::TextDelta(t)) if t == "par"));
        assert!(matches!(&out[1], Err(ProviderError::Stream(m)) if m == "server_error: boom"));
    }

    #[tokio::test]
    async fn error_events_end_the_stream() {
        let raw = sse(&[(
            "error",
            r#"{"type":"error","code":"rate_limit_exceeded","message":"slow down"}"#,
        )]);
        let out = run(&raw, 4096).await;
        assert_eq!(out.len(), 1);
        assert!(
            matches!(&out[0], Err(ProviderError::Stream(m)) if m == "rate_limit_exceeded: slow down")
        );
    }

    #[tokio::test]
    async fn a_connection_closed_early_is_an_error() {
        let out = run(&sse(&TEXT[..3]), 4096).await;
        assert!(matches!(out.last(), Some(Err(ProviderError::Stream(_)))));
    }

    #[tokio::test]
    async fn unknown_events_and_done_markers_are_skipped() {
        let raw = format!(
            "{}data: [DONE]\n\n",
            sse(&[
                (
                    "response.brand_new",
                    r#"{"type":"response.brand_new","x":1}"#
                ),
                (
                    "response.completed",
                    r#"{"type":"response.completed","response":{}}"#
                ),
            ])
        );
        assert_eq!(
            ok(&raw, 4096).await,
            [StreamChunk::StopReason(StopReason::EndTurn)]
        );
    }

    #[tokio::test]
    async fn malformed_payloads_are_protocol_errors() {
        let out = run("data: {not json\n\n", 4096).await;
        assert!(matches!(&out[0], Err(ProviderError::Protocol(_))));
    }

    const ENC_ITEM: &str = r#"{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Because."}],"encrypted_content":"ENC"}"#;

    fn reasoning_events(done_item: &str) -> String {
        sse(&[
            (
                "response.output_item.added",
                r#"{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[]}}"#,
            ),
            (
                "response.reasoning_summary_text.delta",
                r#"{"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":0,"delta":"Because."}"#,
            ),
            (
                "response.output_item.done",
                &format!(
                    r#"{{"type":"response.output_item.done","output_index":0,"item":{done_item}}}"#
                ),
            ),
            (
                "response.completed",
                r#"{"type":"response.completed","response":{}}"#,
            ),
        ])
    }

    #[tokio::test]
    async fn a_finished_reasoning_item_is_stored_whole_as_a_tagged_signature() {
        let chunks = ok(&reasoning_events(ENC_ITEM), 4096).await;
        assert_eq!(chunks[0], StreamChunk::ThinkingDelta(String::new()));
        assert_eq!(chunks[1], StreamChunk::ThinkingDelta("Because.".into()));
        let StreamChunk::ThinkingSignatureDelta(sig) = &chunks[2] else {
            panic!("expected a signature, got {:?}", chunks[2]);
        };
        let json = sig.strip_prefix(TAG).expect("tagged");
        let stored: serde_json::Value = serde_json::from_str(json).unwrap();
        assert_eq!(stored["id"], "rs_1");
        assert_eq!(stored["encrypted_content"], "ENC");
        assert_eq!(stored["summary"][0]["text"], "Because.");
    }

    #[tokio::test]
    async fn reasoning_without_encrypted_content_is_not_signed() {
        let item = r#"{"type":"reasoning","id":"rs_1","summary":[]}"#;
        let chunks = ok(&reasoning_events(item), 4096).await;
        assert!(
            chunks
                .iter()
                .all(|c| !matches!(c, StreamChunk::ThinkingSignatureDelta(_))),
            "{chunks:?}"
        );
    }

    #[tokio::test]
    async fn the_signature_carries_the_instances_own_tag() {
        let raw = reasoning_events(ENC_ITEM);
        let pieces: Vec<Result<Vec<u8>, std::convert::Infallible>> = vec![Ok(raw.into_bytes())];
        let chunks: Vec<_> =
            chunk_stream(futures_util::stream::iter(pieces), "openai:work:".into())
                .collect::<Vec<_>>()
                .await;
        assert!(chunks.iter().any(
            |c| matches!(c, Ok(StreamChunk::ThinkingSignatureDelta(s)) if s.starts_with("openai:work:{"))
        ));
    }
}
