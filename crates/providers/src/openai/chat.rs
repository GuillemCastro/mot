//! The Chat Completions wire (`POST /chat/completions`): request body and SSE
//! parser. The default for custom `base_url` providers (Ollama, vLLM, LM
//! Studio, OpenRouter, ...), so it sticks to the fields every such server
//! understands and reads the common extensions leniently.
//!
//! No reasoning round-trip: thinking blocks are never sent back, and streamed
//! reasoning (`reasoning_content`, `reasoning`) is shown but left unsigned.

use std::collections::BTreeMap;

use mot_core::{ChatRequest, ContentBlock, ProviderError, Role, StopReason, StreamChunk, Usage};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::efforts;
use super::request::cache_key;
use super::sse::{WireParser, stream_error};

// ---------------------------------------------------------------- request

#[derive(Serialize)]
struct Body<'a> {
    model: &'a str,
    messages: Vec<Msg<'a>>,
    stream: bool,
    /// Asks for a final chunk carrying `usage`.
    stream_options: StreamOptions,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<'a>>,
    /// The widely supported name. Custom endpoints only.
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    /// OpenAI's current name. The official endpoint only.
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_cache_key: Option<String>,
}

#[derive(Serialize)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Serialize)]
struct WireTool<'a> {
    r#type: &'static str,
    function: Function<'a>,
}

#[derive(Serialize)]
struct Function<'a> {
    name: &'a str,
    description: &'a str,
    parameters: &'a Value,
}

#[derive(Serialize)]
#[serde(tag = "role", rename_all = "lowercase")]
enum Msg<'a> {
    System {
        content: &'a str,
    },
    User {
        content: UserContent<'a>,
    },
    Assistant {
        /// `null` when the turn is only tool calls.
        content: Option<String>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<ToolCall<'a>>,
    },
    Tool {
        tool_call_id: &'a str,
        content: &'a str,
    },
}

#[derive(Serialize)]
#[serde(untagged)]
enum UserContent<'a> {
    Text(String),
    Parts(Vec<Part<'a>>),
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Part<'a> {
    Text { text: &'a str },
    ImageUrl { image_url: ImageUrl },
}

#[derive(Serialize)]
struct ImageUrl {
    url: String,
}

#[derive(Serialize)]
struct ToolCall<'a> {
    id: &'a str,
    r#type: &'static str,
    function: CallFunction<'a>,
}

#[derive(Serialize)]
struct CallFunction<'a> {
    name: &'a str,
    arguments: String,
}

fn texts(content: &[ContentBlock]) -> impl Iterator<Item = &str> {
    content.iter().filter_map(|b| match b {
        ContentBlock::Text { text } if !text.is_empty() => Some(text.as_str()),
        _ => None,
    })
}

/// The messages of one history entry.
///
/// A user entry becomes one `tool` message per tool result (they answer the
/// previous assistant turn, so they come first), then a user message with its
/// text. Tool messages are text only on most servers, so images a tool
/// returned follow in that user message as `image_url` parts.
///
/// An assistant entry becomes one message: its text joined, plus its tool
/// calls. Thinking is dropped (this wire has no way to replay it).
fn push_messages<'a>(role: Role, content: &'a [ContentBlock], out: &mut Vec<Msg<'a>>) {
    match role {
        Role::System => {}
        Role::User | Role::Tool => {
            let mut parts: Vec<Part<'a>> = Vec::new();
            for block in content {
                if let ContentBlock::ToolResult {
                    tool_use_id,
                    output,
                    images,
                    ..
                } = block
                {
                    out.push(Msg::Tool {
                        tool_call_id: tool_use_id,
                        content: output,
                    });
                    parts.extend(images.iter().map(|i| Part::ImageUrl {
                        image_url: ImageUrl {
                            url: format!("data:{};base64,{}", i.media_type, i.data),
                        },
                    }));
                }
            }
            let text: Vec<&str> = texts(content).collect();
            if parts.is_empty() {
                if !text.is_empty() {
                    out.push(Msg::User {
                        content: UserContent::Text(text.join("\n\n")),
                    });
                }
            } else {
                let mut all: Vec<Part<'a>> =
                    text.into_iter().map(|text| Part::Text { text }).collect();
                all.extend(parts);
                out.push(Msg::User {
                    content: UserContent::Parts(all),
                });
            }
        }
        Role::Assistant => {
            let text: Vec<&str> = texts(content).collect();
            let tool_calls: Vec<ToolCall<'a>> = content
                .iter()
                .filter_map(|b| match b {
                    ContentBlock::ToolUse { id, name, input } => Some(ToolCall {
                        id,
                        r#type: "function",
                        function: CallFunction {
                            name,
                            arguments: input.to_string(),
                        },
                    }),
                    _ => None,
                })
                .collect();
            if text.is_empty() && tool_calls.is_empty() {
                return;
            }
            out.push(Msg::Assistant {
                content: (!text.is_empty()).then(|| text.concat()),
                tool_calls,
            });
        }
    }
}

/// Serialize the request.
///
/// System text (the request's, then any `Role::System` message) leads as
/// system messages and tools keep the caller's order, so servers with prefix
/// caching (vLLM, llama.cpp, OpenRouter) keep hitting it.
///
/// `native` is true for the official endpoint (when `wire_api = "chat"` is
/// forced there): only then are `reasoning_effort`, `prompt_cache_key` and
/// `max_completion_tokens` sent. Other servers may reject them.
pub(super) fn build_body(request: &ChatRequest<'_>, native: bool) -> serde_json::Result<Vec<u8>> {
    let mut messages = Vec::with_capacity(request.messages.len() + 1);
    let system = request.system.into_iter().chain(
        request
            .messages
            .iter()
            .filter(|m| m.role == Role::System)
            .flat_map(|m| texts(&m.content)),
    );
    for content in system.filter(|s| !s.is_empty()) {
        messages.push(Msg::System { content });
    }
    for m in request.messages {
        push_messages(m.role, &m.content, &mut messages);
    }

    serde_json::to_vec(&Body {
        model: request.model,
        messages,
        stream: true,
        stream_options: StreamOptions {
            include_usage: true,
        },
        tools: request
            .tools
            .iter()
            .map(|t| WireTool {
                r#type: "function",
                function: Function {
                    name: &t.name,
                    description: &t.description,
                    parameters: &t.input_schema,
                },
            })
            .collect(),
        max_tokens: request.max_tokens.filter(|_| !native),
        max_completion_tokens: request.max_tokens.filter(|_| native),
        reasoning_effort: native
            .then(|| efforts::effort_for(request.model, request.thinking))
            .flatten()
            .map(crate::effort::Effort::as_str),
        prompt_cache_key: native
            .then_some(request.session_id)
            .flatten()
            .filter(|s| !s.is_empty())
            .map(cache_key),
    })
}

// ---------------------------------------------------------------- stream

#[derive(Deserialize)]
struct WireChunk {
    #[serde(default)]
    choices: Vec<Choice>,
    usage: Option<WireUsage>,
    /// Some servers report failures mid-stream as a chunk with `error`.
    error: Option<WireError>,
}

#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    delta: Option<Delta>,
    finish_reason: Option<String>,
}

#[derive(Deserialize, Default)]
struct Delta {
    content: Option<String>,
    refusal: Option<String>,
    /// DeepSeek, vLLM, llama.cpp, LM Studio.
    reasoning_content: Option<String>,
    /// OpenRouter, Ollama.
    reasoning: Option<String>,
    #[serde(default)]
    tool_calls: Vec<CallDelta>,
}

#[derive(Deserialize)]
struct CallDelta {
    /// Missing on a few servers that send each call whole: position is used.
    index: Option<u32>,
    id: Option<String>,
    function: Option<FunctionDelta>,
}

#[derive(Deserialize)]
struct FunctionDelta {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Deserialize)]
struct WireError {
    #[serde(default)]
    code: Option<Value>,
    #[serde(default)]
    message: String,
}

/// Usage as servers report it on this wire. `prompt_tokens` counts all input.
#[derive(Deserialize)]
struct WireUsage {
    #[serde(default)]
    prompt_tokens: u32,
    #[serde(default)]
    completion_tokens: u32,
    /// OpenAI, OpenRouter, vLLM.
    prompt_tokens_details: Option<PromptDetails>,
    /// DeepSeek.
    #[serde(default)]
    prompt_cache_hit_tokens: u32,
}

#[derive(Deserialize)]
struct PromptDetails {
    #[serde(default)]
    cached_tokens: u32,
}

impl WireUsage {
    /// Uncached input, as for Anthropic and the Responses wire.
    fn normalized(&self) -> Usage {
        let read = self
            .prompt_tokens_details
            .as_ref()
            .map_or(0, |d| d.cached_tokens)
            .max(self.prompt_cache_hit_tokens);
        Usage {
            input_tokens: self.prompt_tokens.saturating_sub(read),
            output_tokens: self.completion_tokens,
            cache_read_tokens: read,
            cache_write_tokens: 0,
        }
    }
}

struct OpenCall {
    /// Index reported to `StreamChunk`, unique within the response.
    index: u32,
}

/// Chat Completions SSE -> `StreamChunk`.
///
/// Usage usually arrives in a last chunk after the one with `finish_reason`,
/// so the stop reason is held until `[DONE]` (or the end of the body).
pub(super) struct ChatParser {
    /// Server call index -> open call.
    calls: BTreeMap<u32, OpenCall>,
    next_index: u32,
    saw_tool_call: bool,
    finish_reason: Option<String>,
    usage: Option<Usage>,
    finished: bool,
}

impl ChatParser {
    pub(super) fn new() -> Self {
        Self {
            calls: BTreeMap::new(),
            next_index: 0,
            saw_tool_call: false,
            finish_reason: None,
            usage: None,
            finished: false,
        }
    }

    fn close_calls(&mut self, out: &mut Vec<StreamChunk>) {
        for (_, call) in std::mem::take(&mut self.calls) {
            out.push(StreamChunk::ToolUseEnd { index: call.index });
        }
    }

    fn tool_call(
        &mut self,
        position: usize,
        call: CallDelta,
        out: &mut Vec<StreamChunk>,
    ) -> Result<(), ProviderError> {
        let key = call.index.unwrap_or(position as u32);
        let (name, arguments) = call
            .function
            .map_or((None, None), |f| (f.name, f.arguments));
        let index = match self.calls.get(&key) {
            Some(open) => open.index,
            None => {
                let name = name.filter(|n| !n.is_empty()).ok_or_else(|| {
                    ProviderError::Protocol(format!("tool call {key} started without a name"))
                })?;
                let index = self.next_index;
                self.next_index += 1;
                self.saw_tool_call = true;
                // A server that omits the id still needs one to pair the result.
                let id = call
                    .id
                    .filter(|i| !i.is_empty())
                    .unwrap_or_else(|| format!("call_{index}"));
                out.push(StreamChunk::ToolUseStart { index, id, name });
                self.calls.insert(key, OpenCall { index });
                index
            }
        };
        if let Some(partial_json) = arguments.filter(|a| !a.is_empty()) {
            out.push(StreamChunk::ToolUseDelta {
                index,
                partial_json,
            });
        }
        Ok(())
    }
}

impl WireParser for ChatParser {
    fn handle(&mut self, data: &str, out: &mut Vec<StreamChunk>) -> Result<(), ProviderError> {
        let chunk: WireChunk = serde_json::from_str(data)
            .map_err(|e| ProviderError::Protocol(format!("invalid SSE payload: {e}")))?;
        if let Some(e) = chunk.error {
            self.finished = true;
            let code = e.code.map(|c| match c {
                Value::String(s) => s,
                other => other.to_string(),
            });
            return Err(stream_error(code, e.message));
        }
        if let Some(usage) = chunk.usage {
            self.usage = Some(usage.normalized());
        }
        // Only the first choice: requests never ask for more.
        let Some(choice) = chunk.choices.into_iter().next() else {
            return Ok(());
        };
        let delta = choice.delta.unwrap_or_default();
        for thinking in [delta.reasoning_content, delta.reasoning]
            .into_iter()
            .flatten()
        {
            if !thinking.is_empty() {
                out.push(StreamChunk::ThinkingDelta(thinking));
            }
        }
        for text in [delta.content, delta.refusal].into_iter().flatten() {
            if !text.is_empty() {
                out.push(StreamChunk::TextDelta(text));
            }
        }
        for (position, call) in delta.tool_calls.into_iter().enumerate() {
            self.tool_call(position, call, out)?;
        }
        if let Some(reason) = choice.finish_reason.filter(|r| !r.is_empty()) {
            self.close_calls(out);
            self.finish_reason = Some(reason);
        }
        Ok(())
    }

    fn finished(&self) -> bool {
        self.finished
    }

    /// `[DONE]` or the end of the body. Complete once a finish reason was
    /// seen: some servers never send `[DONE]`.
    fn end(&mut self, out: &mut Vec<StreamChunk>) -> bool {
        self.finished = true;
        let Some(reason) = self.finish_reason.take() else {
            return false;
        };
        if let Some(usage) = self.usage.take().filter(|u| *u != Usage::default()) {
            out.push(StreamChunk::Usage(usage));
        }
        out.push(StreamChunk::StopReason(match reason.as_str() {
            // Some servers say `stop` after tool calls.
            _ if self.saw_tool_call => StopReason::ToolUse,
            "stop" => StopReason::EndTurn,
            "tool_calls" | "function_call" => StopReason::ToolUse,
            "length" => StopReason::MaxTokens,
            _ => StopReason::Other(reason),
        }));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::sse::drive;
    use super::*;
    use futures_util::StreamExt;
    use mot_core::{ImageData, Message, ThinkingLevel, ToolSpec};
    use serde_json::json;

    // ------------------------------------------------------------ request

    fn request<'a>(messages: &'a [Message], tools: &'a [ToolSpec]) -> ChatRequest<'a> {
        ChatRequest {
            model: "gpt-6.2-sol",
            system: Some("Be brief."),
            messages,
            tools,
            max_tokens: Some(100),
            thinking: ThinkingLevel::High,
            session_id: Some("sess-1"),
        }
    }

    fn body(request: &ChatRequest<'_>, native: bool) -> Value {
        serde_json::from_slice(&build_body(request, native).unwrap()).unwrap()
    }

    fn user(text: &str) -> Message {
        Message {
            role: Role::User,
            content: vec![ContentBlock::Text { text: text.into() }],
        }
    }

    #[test]
    fn a_custom_endpoint_gets_only_portable_fields() {
        let messages = [user("hi")];
        let tools = [ToolSpec {
            name: "read".into(),
            description: "Read a file".into(),
            input_schema: json!({"type": "object"}),
        }];
        assert_eq!(
            body(&request(&messages, &tools), false),
            json!({
                "model": "gpt-6.2-sol",
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "hi"},
                ],
                "stream": true,
                "stream_options": {"include_usage": true},
                "tools": [{"type": "function", "function": {
                    "name": "read", "description": "Read a file",
                    "parameters": {"type": "object"}}}],
                "max_tokens": 100,
            })
        );
    }

    #[test]
    fn the_official_endpoint_also_gets_openai_only_fields() {
        let messages = [user("hi")];
        let b = body(&request(&messages, &[]), true);
        assert_eq!(b["reasoning_effort"], "high");
        assert_eq!(b["prompt_cache_key"], "sess-1");
        assert_eq!(b["max_completion_tokens"], 100);
        assert!(b.get("max_tokens").is_none());
    }

    #[test]
    fn reasoning_effort_clamps_known_models_and_passes_through_unknown_models() {
        let messages = [user("hi")];
        let mut r = request(&messages, &[]);
        r.thinking = ThinkingLevel::Max;
        r.model = "gpt-5.5";
        assert_eq!(body(&r, true)["reasoning_effort"], "xhigh");
        r.model = "new-model";
        assert_eq!(body(&r, true)["reasoning_effort"], "max");
    }

    #[test]
    fn history_maps_to_assistant_tool_calls_and_tool_messages() {
        let messages = [
            user("go"),
            Message {
                role: Role::Assistant,
                content: vec![
                    ContentBlock::Thinking {
                        thinking: "hm".into(),
                        signature: Some("openai:openai:{}".into()),
                    },
                    ContentBlock::Text {
                        text: "Looking.".into(),
                    },
                    ContentBlock::ToolUse {
                        id: "call_1".into(),
                        name: "read".into(),
                        input: json!({"path": "a"}),
                    },
                ],
            },
            Message {
                role: Role::User,
                content: vec![
                    ContentBlock::ToolResult {
                        tool_use_id: "call_1".into(),
                        output: "A".into(),
                        is_error: false,
                        images: Vec::new(),
                    },
                    ContentBlock::Text {
                        text: "and then?".into(),
                    },
                ],
            },
        ];
        let b = body(&request(&messages, &[]), false);
        assert_eq!(
            b["messages"],
            json!([
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "Looking.", "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "read", "arguments": "{\"path\":\"a\"}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "A"},
                {"role": "user", "content": "and then?"},
            ])
        );
    }

    #[test]
    fn tool_only_turns_have_null_content_and_images_follow_as_user_parts() {
        let messages = [
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolUse {
                    id: "c".into(),
                    name: "shot".into(),
                    input: json!({}),
                }],
            },
            Message {
                role: Role::Tool,
                content: vec![ContentBlock::ToolResult {
                    tool_use_id: "c".into(),
                    output: "see".into(),
                    is_error: false,
                    images: vec![ImageData {
                        media_type: "image/png".into(),
                        data: "AAAA".into(),
                    }],
                }],
            },
        ];
        let b = body(&request(&messages, &[]), false);
        assert_eq!(b["messages"][1]["content"], Value::Null);
        assert_eq!(
            b["messages"][2],
            json!({"role": "tool", "tool_call_id": "c", "content": "see"})
        );
        assert_eq!(
            b["messages"][3],
            json!({"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]})
        );
    }

    #[test]
    fn thinking_only_and_empty_turns_are_dropped() {
        let messages = [
            user(""),
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::Thinking {
                    thinking: "aborted".into(),
                    signature: None,
                }],
            },
        ];
        let b = body(&request(&messages, &[]), false);
        assert_eq!(b["messages"].as_array().unwrap().len(), 1, "system only");
    }

    // ------------------------------------------------------------- stream

    fn sse(datas: &[&str]) -> String {
        datas.iter().map(|d| format!("data: {d}\n\n")).collect()
    }

    async fn run(raw: &str, split: usize) -> Vec<Result<StreamChunk, ProviderError>> {
        let pieces: Vec<Result<Vec<u8>, std::convert::Infallible>> = raw
            .as_bytes()
            .chunks(split)
            .map(|c| Ok(c.to_vec()))
            .collect();
        drive(futures_util::stream::iter(pieces), ChatParser::new())
            .collect()
            .await
    }

    async fn ok(raw: &str) -> Vec<StreamChunk> {
        run(raw, 4096)
            .await
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    fn usage(i: u32, o: u32, cr: u32) -> StreamChunk {
        StreamChunk::Usage(Usage {
            input_tokens: i,
            output_tokens: o,
            cache_read_tokens: cr,
            cache_write_tokens: 0,
        })
    }

    /// OpenAI / vLLM shape: role chunk, content, finish, usage-only chunk.
    const OPENAI_TEXT: &[&str] = &[
        r#"{"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}"#,
        r#"{"id":"c1","choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}"#,
        r#"{"id":"c1","choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":null}]}"#,
        r#"{"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        r#"{"id":"c1","choices":[],"usage":{"prompt_tokens":100,"completion_tokens":7,"total_tokens":107,"prompt_tokens_details":{"cached_tokens":60}}}"#,
        "[DONE]",
    ];

    #[tokio::test]
    async fn text_streams_then_usage_then_the_stop_reason() {
        assert_eq!(
            ok(&sse(OPENAI_TEXT)).await,
            [
                StreamChunk::TextDelta("Hel".into()),
                StreamChunk::TextDelta("lo".into()),
                usage(40, 7, 60),
                StreamChunk::StopReason(StopReason::EndTurn),
            ]
        );
    }

    #[tokio::test]
    async fn any_chunking_of_the_bytes_gives_the_same_result() {
        let raw = sse(OPENAI_TEXT);
        let whole = ok(&raw).await;
        for split in [1, 3, 17, 64] {
            let got: Vec<_> = run(&raw, split)
                .await
                .into_iter()
                .map(Result::unwrap)
                .collect();
            assert_eq!(got, whole, "split {split}");
        }
    }

    #[tokio::test]
    async fn tool_call_arguments_stream_by_index() {
        // OpenAI shape: id and name once, then argument fragments.
        let raw = sse(&[
            r#"{"choices":[{"index":0,"delta":{"role":"assistant","content":null,"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"read","arguments":""}}]},"finish_reason":null}]}"#,
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"path\""}}]},"finish_reason":null}]}"#,
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_b","type":"function","function":{"name":"ls","arguments":"{}"}}]},"finish_reason":null}]}"#,
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":":\"a\"}"}}]},"finish_reason":null}]}"#,
            r#"{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
            "[DONE]",
        ]);
        assert_eq!(
            ok(&raw).await,
            [
                StreamChunk::ToolUseStart {
                    index: 0,
                    id: "call_a".into(),
                    name: "read".into()
                },
                StreamChunk::ToolUseDelta {
                    index: 0,
                    partial_json: "{\"path\"".into()
                },
                StreamChunk::ToolUseStart {
                    index: 1,
                    id: "call_b".into(),
                    name: "ls".into()
                },
                StreamChunk::ToolUseDelta {
                    index: 1,
                    partial_json: "{}".into()
                },
                StreamChunk::ToolUseDelta {
                    index: 0,
                    partial_json: ":\"a\"}".into()
                },
                StreamChunk::ToolUseEnd { index: 0 },
                StreamChunk::ToolUseEnd { index: 1 },
                StreamChunk::StopReason(StopReason::ToolUse),
            ]
        );
    }

    #[tokio::test]
    async fn ollama_whole_tool_calls_with_stop_and_no_done_marker() {
        // Ollama: the whole call in one chunk, `finish_reason: "stop"`, usage
        // in the same chunk, and some versions close without `[DONE]`.
        let raw = sse(&[
            r#"{"id":"chatcmpl-1","model":"llama3.1","choices":[{"index":0,"delta":{"role":"assistant","content":"","tool_calls":[{"id":"call_x","index":0,"type":"function","function":{"name":"read","arguments":"{\"path\":\"a\"}"}}]},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl-1","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":5,"total_tokens":25}}"#,
        ]);
        let chunks = ok(&raw).await;
        assert_eq!(chunks[2], StreamChunk::ToolUseEnd { index: 0 });
        assert_eq!(chunks[3], usage(20, 5, 0));
        assert_eq!(chunks[4], StreamChunk::StopReason(StopReason::ToolUse));
    }

    #[tokio::test]
    async fn calls_without_index_or_id_still_pair_up() {
        let raw = sse(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"function":{"name":"a","arguments":"{}"}},{"function":{"name":"b","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#,
            "[DONE]",
        ]);
        let chunks = ok(&raw).await;
        assert_eq!(
            chunks[0],
            StreamChunk::ToolUseStart {
                index: 0,
                id: "call_0".into(),
                name: "a".into()
            }
        );
        assert!(
            matches!(&chunks[2], StreamChunk::ToolUseStart { index: 1, name, .. } if name == "b")
        );
    }

    #[tokio::test]
    async fn reasoning_content_streams_as_thinking() {
        // DeepSeek / vLLM / LM Studio: `reasoning_content`, DeepSeek cache fields.
        let raw = sse(&[
            r#"{"choices":[{"index":0,"delta":{"role":"assistant","content":null,"reasoning_content":"Let me"},"finish_reason":null}]}"#,
            r#"{"choices":[{"index":0,"delta":{"content":null,"reasoning_content":" think."},"finish_reason":null}]}"#,
            r#"{"choices":[{"index":0,"delta":{"content":"Done.","reasoning_content":null},"finish_reason":null}]}"#,
            r#"{"choices":[{"index":0,"delta":{"content":""},"finish_reason":"stop"}],"usage":{"prompt_tokens":50,"completion_tokens":9,"prompt_cache_hit_tokens":32,"prompt_cache_miss_tokens":18}}"#,
            "[DONE]",
        ]);
        assert_eq!(
            ok(&raw).await,
            [
                StreamChunk::ThinkingDelta("Let me".into()),
                StreamChunk::ThinkingDelta(" think.".into()),
                StreamChunk::TextDelta("Done.".into()),
                usage(18, 9, 32),
                StreamChunk::StopReason(StopReason::EndTurn),
            ]
        );
    }

    #[tokio::test]
    async fn openrouter_reasoning_field_streams_as_thinking() {
        let raw = sse(&[
            r#"{"choices":[{"index":0,"delta":{"role":"assistant","content":"","reasoning":"Hmm."},"finish_reason":null,"native_finish_reason":null}]}"#,
            r#"{"choices":[{"index":0,"delta":{"role":"assistant","content":"Hi","reasoning":null},"finish_reason":null}]}"#,
            r#"{"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":"length","native_finish_reason":"max_tokens"}]}"#,
            r#"{"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}],"usage":{"prompt_tokens":10,"completion_tokens":4,"prompt_tokens_details":{"cached_tokens":0}}}"#,
            "[DONE]",
        ]);
        assert_eq!(
            ok(&raw).await,
            [
                StreamChunk::ThinkingDelta("Hmm.".into()),
                StreamChunk::TextDelta("Hi".into()),
                usage(10, 4, 0),
                StreamChunk::StopReason(StopReason::MaxTokens),
            ]
        );
    }

    #[tokio::test]
    async fn keepalive_comments_are_ignored() {
        let raw = format!(": OPENROUTER PROCESSING\n\n{}", sse(OPENAI_TEXT));
        assert_eq!(ok(&raw).await.len(), 4);
    }

    #[tokio::test]
    async fn error_chunks_end_the_stream() {
        let raw = sse(&[
            r#"{"choices":[{"index":0,"delta":{"content":"par"},"finish_reason":null}]}"#,
            r#"{"error":{"code":502,"message":"upstream failed"}}"#,
            r#"{"choices":[{"index":0,"delta":{"content":"never"},"finish_reason":null}]}"#,
        ]);
        let out = run(&raw, 4096).await;
        assert_eq!(out.len(), 2);
        assert!(matches!(&out[1], Err(ProviderError::Stream(m)) if m == "502: upstream failed"));
    }

    #[tokio::test]
    async fn closing_before_a_finish_reason_is_an_error() {
        let out = run(&sse(&OPENAI_TEXT[..3]), 4096).await;
        assert!(matches!(out.last(), Some(Err(ProviderError::Stream(_)))));
        let early_done = run(&sse(&[OPENAI_TEXT[1], "[DONE]"]), 4096).await;
        assert!(matches!(
            early_done.last(),
            Some(Err(ProviderError::Stream(_)))
        ));
    }

    #[tokio::test]
    async fn malformed_payloads_are_protocol_errors() {
        let out = run("data: {not json\n\n", 4096).await;
        assert!(matches!(&out[0], Err(ProviderError::Protocol(_))));
    }
}
