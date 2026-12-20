//! `mot_core::ChatRequest` -> OpenAI Responses API request body.

use mot_core::{ChatRequest, ContentBlock, Role};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{efforts, signature};

/// Longest `prompt_cache_key` the API accepts.
const MAX_CACHE_KEY: usize = 64;

#[derive(Serialize)]
struct Body<'a> {
    model: &'a str,
    /// System text. Required by the ChatGPT backend, which takes no
    /// developer messages for it.
    #[serde(skip_serializing_if = "Option::is_none")]
    instructions: Option<String>,
    stream: bool,
    /// Requests are stateless: history is resent every turn.
    store: bool,
    input: Vec<Item<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<Reasoning>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_cache_key: Option<String>,
    /// Asks for `encrypted_content` on reasoning items so they can be replayed.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    include: Vec<&'static str>,
}

#[derive(Serialize)]
struct Reasoning {
    effort: &'static str,
    summary: &'static str,
}

#[derive(Serialize)]
struct WireTool<'a> {
    r#type: &'static str,
    name: &'a str,
    description: &'a str,
    parameters: &'a Value,
    /// Strict mode would reject the tools' ordinary JSON Schemas.
    strict: bool,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Item<'a> {
    /// A reasoning item stored by an earlier response, sent back as it came.
    Reasoning(Value),
    Message {
        r#type: &'static str,
        role: &'static str,
        content: Vec<TextPart<'a>>,
    },
    FunctionCall {
        r#type: &'static str,
        call_id: &'a str,
        name: &'a str,
        arguments: String,
    },
    FunctionCallOutput {
        r#type: &'static str,
        call_id: &'a str,
        output: Output<'a>,
    },
}

#[derive(Serialize)]
struct TextPart<'a> {
    r#type: &'static str,
    text: &'a str,
}

/// A tool result: a plain string, or text and image parts when the tool
/// returned images.
#[derive(Serialize)]
#[serde(untagged)]
enum Output<'a> {
    Text(&'a str),
    Parts(Vec<OutputPart<'a>>),
}

#[derive(Serialize)]
#[serde(untagged)]
enum OutputPart<'a> {
    Text {
        r#type: &'static str,
        text: &'a str,
    },
    Image {
        r#type: &'static str,
        image_url: String,
    },
}

fn message<'a>(role: &'static str, kind: &'static str, texts: &[&'a str]) -> Option<Item<'a>> {
    let content: Vec<_> = texts
        .iter()
        .filter(|t| !t.is_empty())
        .map(|text| TextPart { r#type: kind, text })
        .collect();
    (!content.is_empty()).then_some(Item::Message {
        r#type: "message",
        role,
        content,
    })
}

fn function_call_output<'a>(block: &'a ContentBlock) -> Option<Item<'a>> {
    let ContentBlock::ToolResult {
        tool_use_id,
        output,
        images,
        ..
    } = block
    else {
        return None;
    };
    let output = if images.is_empty() {
        Output::Text(output)
    } else {
        let text = (!output.is_empty()).then_some(OutputPart::Text {
            r#type: "input_text",
            text: output,
        });
        let images = images.iter().map(|i| OutputPart::Image {
            r#type: "input_image",
            image_url: format!("data:{};base64,{}", i.media_type, i.data),
        });
        Output::Parts(text.into_iter().chain(images).collect())
    };
    Some(Item::FunctionCallOutput {
        r#type: "function_call_output",
        call_id: tool_use_id,
        output,
    })
}

/// The `input` items of one message. Responses input is a flat list: a user
/// message becomes its tool results (first, as they answer the previous
/// assistant turn) then its text. An assistant message becomes its text and
/// tool calls in order, and its thinking blocks `provider` produced become
/// reasoning items (see [`reasoning`]).
fn items<'a>(role: Role, content: &'a [ContentBlock], provider: &str, out: &mut Vec<Item<'a>>) {
    match role {
        Role::System => {}
        Role::User | Role::Tool => {
            out.extend(content.iter().filter_map(function_call_output));
            let texts: Vec<&str> = content
                .iter()
                .filter_map(|b| match b {
                    ContentBlock::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            out.extend(message("user", "input_text", &texts));
        }
        Role::Assistant => {
            let mut texts: Vec<&str> = Vec::new();
            for (i, block) in content.iter().enumerate() {
                match block {
                    ContentBlock::Thinking {
                        signature: Some(stored),
                        ..
                    } => {
                        // The API rejects a reasoning item with nothing after
                        // it, which an aborted turn leaves behind.
                        let followed = content[i + 1..].iter().any(|b| {
                            matches!(b, ContentBlock::Text { .. } | ContentBlock::ToolUse { .. })
                        });
                        if let Some(item) = followed.then(|| reasoning(stored, provider)).flatten()
                        {
                            out.extend(message("assistant", "output_text", &texts));
                            texts.clear();
                            out.push(item);
                        }
                    }
                    ContentBlock::Text { text } => texts.push(text),
                    ContentBlock::ToolUse { id, name, input } => {
                        out.extend(message("assistant", "output_text", &texts));
                        texts.clear();
                        out.push(Item::FunctionCall {
                            r#type: "function_call",
                            call_id: id,
                            name,
                            arguments: input.to_string(),
                        });
                    }
                    ContentBlock::Thinking { .. } | ContentBlock::ToolResult { .. } => {}
                }
            }
            out.extend(message("assistant", "output_text", &texts));
        }
    }
}

/// The reasoning item stored in `stored` if `provider` produced it and it
/// still parses. Anything else is not replayed.
fn reasoning(stored: &str, provider: &str) -> Option<Item<'static>> {
    let json = signature::own(stored, provider)?;
    let item: Value = serde_json::from_str(json).ok()?;
    (item.get("type").and_then(Value::as_str) == Some("reasoning")).then_some(Item::Reasoning(item))
}

/// `prompt_cache_key` for a session id: the id itself, or its SHA-256 in hex
/// (exactly 64 characters) when it is too long.
pub(super) fn cache_key(session_id: &str) -> String {
    if session_id.len() <= MAX_CACHE_KEY {
        return session_id.to_string();
    }
    Sha256::digest(session_id.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Serialize the request.
///
/// System text (the request's, then any `Role::System` message) leads the
/// input as developer messages and tools keep the caller's order, so the
/// prefix stays byte-stable between turns and the automatic prompt cache hits.
///
/// `provider` is this instance's name: only reasoning items it produced are
/// replayed.
///
/// `native` is true for the official endpoint. Only there are the OpenAI-only
/// fields sent: `reasoning` (for models in the effort table), `include` and
/// `prompt_cache_key`. Other servers may reject them.
///
/// `chatgpt` is true for the ChatGPT backend: OpenAI fields as for the
/// official endpoint, system text as `instructions`, and no
/// `max_output_tokens` (it rejects it).
pub(super) fn build_body(
    request: &ChatRequest<'_>,
    native: bool,
    chatgpt: bool,
    provider: &str,
) -> serde_json::Result<Vec<u8>> {
    let native = native || chatgpt;
    let mut input = Vec::with_capacity(request.messages.len() + 1);
    let system = request.system.into_iter().chain(
        request
            .messages
            .iter()
            .filter(|m| m.role == Role::System)
            .flat_map(|m| &m.content)
            .filter_map(|b| match b {
                ContentBlock::Text { text } => Some(text.as_str()),
                _ => None,
            }),
    );
    let instructions = if chatgpt {
        Some(
            system
                .filter(|t| !t.is_empty())
                .collect::<Vec<_>>()
                .join("\n\n"),
        )
    } else {
        for text in system {
            input.extend(message("developer", "input_text", &[text]));
        }
        None
    };
    for m in request.messages {
        items(m.role, &m.content, provider, &mut input);
    }

    let reasoning = native
        .then(|| efforts::effort_for(request.model, request.thinking))
        .flatten()
        .map(|effort| Reasoning {
            effort: effort.as_str(),
            summary: "auto",
        });

    serde_json::to_vec(&Body {
        model: request.model,
        instructions,
        stream: true,
        store: false,
        input,
        tools: request
            .tools
            .iter()
            .map(|t| WireTool {
                r#type: "function",
                name: &t.name,
                description: &t.description,
                parameters: &t.input_schema,
                strict: false,
            })
            .collect(),
        max_output_tokens: request.max_tokens.filter(|_| !chatgpt),
        reasoning,
        prompt_cache_key: native
            .then_some(request.session_id)
            .flatten()
            .filter(|s| !s.is_empty())
            .map(cache_key),
        include: if native {
            vec!["reasoning.encrypted_content"]
        } else {
            Vec::new()
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mot_core::{ImageData, Message, ThinkingLevel, ToolSpec};
    use serde_json::json;

    fn request<'a>(messages: &'a [Message], tools: &'a [ToolSpec]) -> ChatRequest<'a> {
        ChatRequest {
            model: "gpt-6.2-sol",
            system: Some("Be brief."),
            messages,
            tools,
            max_tokens: None,
            thinking: ThinkingLevel::Off,
            session_id: Some("sess-1"),
        }
    }

    fn body(request: &ChatRequest<'_>, native: bool) -> Value {
        serde_json::from_slice(&build_body(request, native, false, "openai").unwrap()).unwrap()
    }

    fn user(text: &str) -> Message {
        Message {
            role: Role::User,
            content: vec![ContentBlock::Text { text: text.into() }],
        }
    }

    fn tool_use(id: &str, name: &str, input: Value) -> ContentBlock {
        ContentBlock::ToolUse {
            id: id.into(),
            name: name.into(),
            input,
        }
    }

    fn result(id: &str, output: &str) -> ContentBlock {
        ContentBlock::ToolResult {
            tool_use_id: id.into(),
            output: output.into(),
            is_error: false,
            images: Vec::new(),
        }
    }

    #[test]
    fn a_plain_request_is_stateless_and_streams() {
        let messages = [user("hi")];
        let b = body(&request(&messages, &[]), true);
        assert_eq!(
            b,
            json!({
                "model": "gpt-6.2-sol",
                "stream": true,
                "store": false,
                "input": [
                    {"type": "message", "role": "developer",
                     "content": [{"type": "input_text", "text": "Be brief."}]},
                    {"type": "message", "role": "user",
                     "content": [{"type": "input_text", "text": "hi"}]},
                ],
                "reasoning": {"effort": "low", "summary": "auto"},
                "prompt_cache_key": "sess-1",
                "include": ["reasoning.encrypted_content"],
            })
        );
    }

    #[test]
    fn system_text_leads_the_input_before_any_history() {
        let messages = [
            user("hi"),
            Message {
                role: Role::System,
                content: vec![ContentBlock::Text {
                    text: "Extra rules.".into(),
                }],
            },
        ];
        let b = body(&request(&messages, &[]), true);
        let roles: Vec<_> = b["input"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, ["developer", "developer", "user"]);
        assert_eq!(b["input"][1]["content"][0]["text"], "Extra rules.");
    }

    #[test]
    fn tools_keep_their_order_and_are_not_strict() {
        let tools = [
            ToolSpec {
                name: "a".into(),
                description: "first".into(),
                input_schema: json!({"type": "object"}),
            },
            ToolSpec {
                name: "b".into(),
                description: "second".into(),
                input_schema: json!({"type": "object"}),
            },
        ];
        let b = body(&request(&[], &tools), true);
        assert_eq!(
            b["tools"],
            json!([
                {"type": "function", "name": "a", "description": "first",
                 "parameters": {"type": "object"}, "strict": false},
                {"type": "function", "name": "b", "description": "second",
                 "parameters": {"type": "object"}, "strict": false},
            ])
        );
    }

    #[test]
    fn tool_calls_and_results_are_flat_items_in_order() {
        let messages = [
            user("go"),
            Message {
                role: Role::Assistant,
                content: vec![
                    ContentBlock::Text {
                        text: "Looking.".into(),
                    },
                    tool_use("call_1", "read", json!({"path": "a"})),
                    tool_use("call_2", "read", json!({"path": "b"})),
                    ContentBlock::Thinking {
                        thinking: "hm".into(),
                        signature: Some("openai:openai:{}".into()),
                    },
                ],
            },
            Message {
                role: Role::User,
                content: vec![
                    ContentBlock::Text {
                        text: "and then?".into(),
                    },
                    result("call_1", "A"),
                    result("call_2", "B"),
                ],
            },
        ];
        let b = body(&request(&messages, &[]), true);
        let input = &b["input"].as_array().unwrap()[1..];
        let shapes: Vec<_> = input.iter().map(|i| i["type"].as_str().unwrap()).collect();
        assert_eq!(
            shapes,
            [
                "message",
                "message",
                "function_call",
                "function_call",
                "function_call_output",
                "function_call_output",
                "message",
            ]
        );
        assert_eq!(input[1]["content"][0]["type"], "output_text");
        assert_eq!(input[2]["call_id"], "call_1");
        assert_eq!(input[2]["arguments"], r#"{"path":"a"}"#);
        assert_eq!(
            input[4],
            json!({
                "type": "function_call_output", "call_id": "call_1", "output": "A"
            })
        );
        assert_eq!(input[6]["content"][0]["text"], "and then?");
    }

    #[test]
    fn tool_result_images_become_input_image_parts() {
        let messages = [Message {
            role: Role::Tool,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "call_1".into(),
                output: "see".into(),
                is_error: false,
                images: vec![ImageData {
                    media_type: "image/png".into(),
                    data: "AAAA".into(),
                }],
            }],
        }];
        let b = body(&request(&messages, &[]), true);
        assert_eq!(
            b["input"][1]["output"],
            json!([
                {"type": "input_text", "text": "see"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
            ])
        );
    }

    #[test]
    fn empty_text_is_dropped() {
        let messages = [user(""), user("x")];
        let b = body(&request(&messages, &[]), true);
        // Developer message and one user message.
        assert_eq!(b["input"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn thinking_level_picks_the_effort_for_the_model() {
        let messages = [user("hi")];
        for (model, level, effort) in [
            ("gpt-5.5", ThinkingLevel::Off, "none"),
            ("gpt-5.5", ThinkingLevel::Max, "xhigh"),
            ("gpt-6.2-sol", ThinkingLevel::Off, "low"),
            ("gpt-6.2-sol", ThinkingLevel::Max, "max"),
            ("gpt-5.5-pro", ThinkingLevel::Low, "medium"),
        ] {
            let mut r = request(&messages, &[]);
            r.model = model;
            r.thinking = level;
            let b = body(&r, true);
            assert_eq!(b["reasoning"]["effort"], effort, "{model} {level:?}");
            assert_eq!(b["reasoning"]["summary"], "auto");
        }
    }

    #[test]
    fn unknown_models_get_the_requested_effort() {
        let messages = [user("hi")];
        let mut r = request(&messages, &[]);
        r.model = "new-model";
        r.thinking = ThinkingLevel::Max;
        assert_eq!(body(&r, true)["reasoning"]["effort"], "max");
    }

    #[test]
    fn the_chatgpt_backend_gets_instructions_and_no_output_cap() {
        let messages = [Message {
            role: Role::User,
            content: vec![ContentBlock::Text { text: "hi".into() }],
        }];
        let mut r = request(&messages, &[]);
        r.max_tokens = Some(10);
        let b: Value =
            serde_json::from_slice(&build_body(&r, false, true, "chatgpt").unwrap()).unwrap();
        assert_eq!(b["instructions"], r.system.unwrap());
        assert_eq!(b["input"][0]["role"], "user", "no developer message");
        assert!(b.get("max_output_tokens").is_none());
        assert_eq!(b["store"], false);
        assert_eq!(b["include"][0], "reasoning.encrypted_content");
        assert!(body(&r, true).get("instructions").is_none());
    }

    #[test]
    fn max_tokens_becomes_max_output_tokens() {
        let messages = [user("hi")];
        let mut r = request(&messages, &[]);
        r.max_tokens = Some(1234);
        assert_eq!(body(&r, true)["max_output_tokens"], 1234);
        assert!(body(&request(&messages, &[]), true)["max_output_tokens"].is_null());
    }

    #[test]
    fn the_session_id_is_the_cache_key() {
        let messages = [user("hi")];
        let mut r = request(&messages, &[]);
        r.session_id = Some("0190b3c2-5d1e-7a3b-9c4d-123456789abc");
        assert_eq!(
            body(&r, true)["prompt_cache_key"],
            "0190b3c2-5d1e-7a3b-9c4d-123456789abc"
        );
        r.session_id = None;
        assert!(body(&r, true).get("prompt_cache_key").is_none());
        r.session_id = Some("");
        assert!(body(&r, true).get("prompt_cache_key").is_none());
    }

    #[test]
    fn a_long_session_id_is_hashed_to_the_limit() {
        let long = "s".repeat(65);
        let exact = "s".repeat(64);
        let messages = [user("hi")];
        let mut r = request(&messages, &[]);
        r.session_id = Some(&long);
        let key = body(&r, true)["prompt_cache_key"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(key.len(), 64);
        assert_ne!(key, exact);
        assert_eq!(key, cache_key(&long), "stable between turns");
        r.session_id = Some(&exact);
        assert_eq!(body(&r, true)["prompt_cache_key"], exact);
    }

    #[test]
    fn custom_endpoints_get_neither_reasoning_nor_a_cache_key() {
        let messages = [user("hi")];
        let mut r = request(&messages, &[]);
        r.thinking = ThinkingLevel::High;
        let b = body(&r, false);
        assert!(b.get("reasoning").is_none());
        assert!(b.get("prompt_cache_key").is_none());
        assert!(b.get("include").is_none());
        assert_eq!(b["store"], false);
    }

    #[test]
    fn the_same_request_serializes_identically() {
        let messages = [user("hi")];
        let r = request(&messages, &[]);
        assert_eq!(
            build_body(&r, true, false, "openai").unwrap(),
            build_body(&r, true, false, "openai").unwrap()
        );
    }

    const ITEM: &str = r#"{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"hm"}],"encrypted_content":"ENC"}"#;

    fn thinking(signature: Option<&str>) -> ContentBlock {
        ContentBlock::Thinking {
            thinking: "hm".into(),
            signature: signature.map(str::to_string),
        }
    }

    fn assistant(content: Vec<ContentBlock>) -> Vec<Message> {
        vec![
            user("go"),
            Message {
                role: Role::Assistant,
                content,
            },
        ]
    }

    fn types(messages: &[Message], provider: &str) -> Vec<String> {
        let r = request(messages, &[]);
        let b: Value =
            serde_json::from_slice(&build_body(&r, true, false, provider).unwrap()).unwrap();
        b["input"]
            .as_array()
            .unwrap()
            .iter()
            // The developer message and the user turn.
            .skip(2)
            .map(|i| i["type"].as_str().unwrap().to_string())
            .collect()
    }

    #[test]
    fn own_reasoning_is_replayed_whole_before_its_output() {
        let signed = format!("openai:openai:{ITEM}");
        let messages = assistant(vec![
            thinking(Some(&signed)),
            ContentBlock::Text { text: "ok".into() },
            tool_use("call_1", "read", json!({})),
        ]);
        assert_eq!(
            types(&messages, "openai"),
            ["reasoning", "message", "function_call"]
        );
        let r = request(&messages, &[]);
        let b: Value =
            serde_json::from_slice(&build_body(&r, true, false, "openai").unwrap()).unwrap();
        assert_eq!(b["input"][2], serde_json::from_str::<Value>(ITEM).unwrap());
    }

    #[test]
    fn reasoning_before_a_tool_call_keeps_its_place() {
        let signed = format!("openai:openai:{ITEM}");
        let messages = assistant(vec![
            ContentBlock::Text { text: "a".into() },
            thinking(Some(&signed)),
            tool_use("call_1", "read", json!({})),
        ]);
        assert_eq!(
            types(&messages, "openai"),
            ["message", "reasoning", "function_call"]
        );
    }

    #[test]
    fn another_providers_reasoning_stays_in_history_but_is_not_sent() {
        let signed = format!("openai:work:{ITEM}");
        let messages = assistant(vec![
            thinking(Some(&signed)),
            ContentBlock::Text { text: "ok".into() },
        ]);
        assert_eq!(types(&messages, "work"), ["reasoning", "message"]);
        assert_eq!(types(&messages, "openai"), ["message"]);
        // Anthropic signatures are foreign too.
        let foreign = assistant(vec![
            thinking(Some("anthropic:anthropic:SIG")),
            ContentBlock::Text { text: "ok".into() },
        ]);
        assert_eq!(types(&foreign, "openai"), ["message"]);
    }

    #[test]
    fn unsigned_or_broken_reasoning_is_not_sent() {
        for sig in [
            None,
            Some("openai:openai:not json"),
            Some("openai:openai:{\"type\":\"message\"}"),
        ] {
            let messages = assistant(vec![
                thinking(sig),
                ContentBlock::Text { text: "ok".into() },
            ]);
            assert_eq!(types(&messages, "openai"), ["message"], "{sig:?}");
        }
    }

    #[test]
    fn reasoning_with_no_output_after_it_is_dropped() {
        // An aborted turn leaves a trailing reasoning block. The API rejects it.
        let signed = format!("openai:openai:{ITEM}");
        let messages = assistant(vec![thinking(Some(&signed))]);
        assert_eq!(types(&messages, "openai"), Vec::<String>::new());
        let before_text = assistant(vec![
            ContentBlock::Text { text: "a".into() },
            thinking(Some(&signed)),
        ]);
        assert_eq!(types(&before_text, "openai"), ["message"]);
    }

    #[test]
    fn every_reasoning_item_of_a_turn_is_replayed_in_order() {
        let first = format!("openai:openai:{ITEM}");
        let second = format!("openai:openai:{}", ITEM.replace("rs_1", "rs_2"));
        let messages = assistant(vec![
            thinking(Some(&first)),
            tool_use("c1", "read", json!({})),
            thinking(Some(&second)),
            tool_use("c2", "read", json!({})),
        ]);
        assert_eq!(
            types(&messages, "openai"),
            ["reasoning", "function_call", "reasoning", "function_call"]
        );
    }
}
