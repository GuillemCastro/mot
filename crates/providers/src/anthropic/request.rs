//! `mot_core::ChatRequest` -> Anthropic Messages API request body.

use std::borrow::Cow;

use mot_core::{ChatRequest, ContentBlock, Role, ThinkingLevel};
use serde::Serialize;
use serde_json::Value;

use super::tool_names;

/// First `system` block on subscription OAuth requests.
pub(super) const CLAUDE_CODE_IDENTITY: &str =
    "You are Claude Code, Anthropic's official CLI for Claude.";

/// Opts the request into automatic prompt caching: the API puts a cache
/// breakpoint on the last cacheable block and moves it forward as the
/// conversation grows, so each turn reads the previous turn's prefix from the
/// cache (about a tenth of the input price) instead of paying for it again.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum CacheControl {
    Ephemeral,
}

#[derive(Serialize)]
struct Body<'a> {
    model: &'a str,
    max_tokens: u32,
    stream: bool,
    cache_control: CacheControl,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    system: Vec<TextBlock<'a>>,
    messages: Vec<WireMessage<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<Thinking>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_config: Option<OutputConfig>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Thinking {
    Enabled { budget_tokens: u32 },
    Adaptive { display: &'static str },
}

#[derive(Serialize)]
struct OutputConfig {
    effort: &'static str,
}

#[derive(Serialize)]
struct WireTool<'a> {
    name: Cow<'a, str>,
    description: &'a str,
    input_schema: &'a Value,
}

fn wire_name(name: &str, claude_code: bool) -> Cow<'_, str> {
    if claude_code {
        tool_names::to_wire(name)
    } else {
        Cow::Borrowed(name)
    }
}

#[derive(Serialize)]
#[serde(tag = "type", rename = "text")]
struct TextBlock<'a> {
    text: &'a str,
}

#[derive(Serialize)]
struct WireMessage<'a> {
    role: &'static str,
    content: Vec<WireBlock<'a>>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WireBlock<'a> {
    Text {
        text: &'a str,
    },
    Thinking {
        thinking: &'a str,
        signature: &'a str,
    },
    ToolUse {
        id: &'a str,
        name: Cow<'a, str>,
        input: &'a Value,
    },
    ToolResult {
        tool_use_id: &'a str,
        #[serde(skip_serializing_if = "ResultContent::is_empty")]
        content: ResultContent<'a>,
        #[serde(skip_serializing_if = "is_false")]
        is_error: bool,
    },
}

/// A tool result's content: a plain string, or text and image parts when the
/// tool returned images.
#[derive(Serialize)]
#[serde(untagged)]
enum ResultContent<'a> {
    Text(&'a str),
    Parts(Vec<ResultPart<'a>>),
}

impl ResultContent<'_> {
    fn is_empty(&self) -> bool {
        matches!(self, ResultContent::Text(t) if t.is_empty())
    }
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResultPart<'a> {
    Text { text: &'a str },
    Image { source: ImageSource<'a> },
}

#[derive(Serialize)]
struct ImageSource<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    media_type: &'a str,
    data: &'a str,
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// `None` for blocks the API would reject: empty text, and thinking without a
/// signature of `provider`'s own (it cannot be replayed; see `signature`).
fn wire_block<'a>(
    block: &'a ContentBlock,
    claude_code: bool,
    provider: &str,
) -> Option<WireBlock<'a>> {
    match block {
        ContentBlock::Text { text } if text.is_empty() => None,
        ContentBlock::Text { text } => Some(WireBlock::Text { text }),
        ContentBlock::Thinking {
            thinking,
            signature: Some(signature),
        } => Some(WireBlock::Thinking {
            thinking,
            signature: super::signature::own(signature, provider)?,
        }),
        ContentBlock::Thinking { .. } => None,
        ContentBlock::ToolUse { id, name, input } => Some(WireBlock::ToolUse {
            id,
            name: wire_name(name, claude_code),
            input,
        }),
        ContentBlock::ToolResult {
            tool_use_id,
            output,
            is_error,
            images,
        } => {
            let content = if images.is_empty() {
                ResultContent::Text(output)
            } else {
                let text = (!output.is_empty()).then_some(ResultPart::Text { text: output });
                let images = images.iter().map(|i| ResultPart::Image {
                    source: ImageSource {
                        kind: "base64",
                        media_type: &i.media_type,
                        data: &i.data,
                    },
                });
                ResultContent::Parts(text.into_iter().chain(images).collect())
            };
            Some(WireBlock::ToolResult {
                tool_use_id,
                content,
                is_error: *is_error,
            })
        }
    }
}

/// Smallest `budget_tokens` the API accepts.
const MIN_THINKING_BUDGET: u32 = 1024;

/// Token budget of extended thinking for models without adaptive thinking.
/// `High` and above share the largest budget.
fn thinking_budget(level: ThinkingLevel) -> u32 {
    match level {
        ThinkingLevel::Off | ThinkingLevel::Low => MIN_THINKING_BUDGET,
        ThinkingLevel::Medium => 4_096,
        ThinkingLevel::High | ThinkingLevel::XHigh | ThinkingLevel::Max => 10_000,
    }
}

/// An empty effort list uses legacy budgeted thinking. For uncatalogued
/// models, forward the requested effort without trying to infer support.
fn adaptive_effort(model: &str, level: ThinkingLevel) -> Option<crate::effort::Effort> {
    use crate::effort::{self, Effort};

    let wanted = Effort::from(level);
    match effort::lookup(super::catalog::MODELS, model, |m| m.id) {
        Some(model) => wanted.clamp_to(model.efforts),
        None => Some(wanted),
    }
}

/// Serialize the request. `Role::System` messages and `request.system` become
/// top-level `system` blocks; `Tool` messages become `user` messages carrying
/// `tool_result` blocks. Adjacent messages with the same wire role are merged
/// (so parallel tool results, and a user follow-up, share one `user` message),
/// with `tool_result` blocks first as the API requires.
///
/// With `claude_code` (subscription OAuth) the Claude Code identity block is
/// prepended to `system` and built-in tool names are sent PascalCase, in both
/// tool definitions and replayed `tool_use` blocks. Thinking blocks are replayed
/// only when `provider` produced them.
pub(super) fn build_body(
    request: &ChatRequest<'_>,
    default_max_tokens: u32,
    claude_code: bool,
    provider: &str,
) -> serde_json::Result<Vec<u8>> {
    let mut system = Vec::new();
    if claude_code {
        system.push(TextBlock {
            text: CLAUDE_CODE_IDENTITY,
        });
    }
    if let Some(s) = request.system.filter(|s| !s.is_empty()) {
        system.push(TextBlock { text: s });
    }

    let mut messages: Vec<WireMessage<'_>> = Vec::with_capacity(request.messages.len());
    for message in request.messages {
        let role = match message.role {
            Role::System => {
                for block in &message.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            system.push(TextBlock { text })
                        }
                        _ => {}
                    }
                }
                continue;
            }
            Role::User | Role::Tool => "user",
            Role::Assistant => "assistant",
        };
        let blocks = message
            .content
            .iter()
            .filter_map(|b| wire_block(b, claude_code, provider));
        match messages.last_mut() {
            Some(last) if last.role == role => last.content.extend(blocks),
            _ => {
                let content: Vec<_> = blocks.collect();
                if !content.is_empty() {
                    messages.push(WireMessage { role, content });
                }
            }
        }
    }
    for m in messages.iter_mut().filter(|m| m.role == "user") {
        // Stable: keeps relative order within each group.
        m.content
            .sort_by_key(|b| !matches!(b, WireBlock::ToolResult { .. }));
    }

    let tools = request
        .tools
        .iter()
        .map(|t| WireTool {
            name: wire_name(&t.name, claude_code),
            description: &t.description,
            input_schema: &t.input_schema,
        })
        .collect();

    let (thinking, output_config, max_tokens) = if request.thinking == ThinkingLevel::Off {
        (None, None, request.max_tokens.unwrap_or(default_max_tokens))
    } else if let Some(effort) = adaptive_effort(request.model, request.thinking) {
        (
            Some(Thinking::Adaptive {
                // Without this, newer models return thinking blocks with no text.
                display: "summarized",
            }),
            Some(OutputConfig {
                effort: effort.as_str(),
            }),
            request.max_tokens.unwrap_or(default_max_tokens),
        )
    } else {
        let wanted = thinking_budget(request.thinking);
        // Unset `max_tokens` grows by the budget so thinking does not eat the answer's room.
        let max_tokens = request
            .max_tokens
            .unwrap_or(default_max_tokens.saturating_add(wanted));
        // The API requires `budget_tokens < max_tokens` and at least the minimum.
        let budget_tokens = wanted.min(max_tokens.saturating_sub(1));
        let thinking =
            (budget_tokens >= MIN_THINKING_BUDGET).then_some(Thinking::Enabled { budget_tokens });
        (thinking, None, max_tokens)
    };

    serde_json::to_vec(&Body {
        model: request.model,
        max_tokens,
        stream: true,
        cache_control: CacheControl::Ephemeral,
        system,
        messages,
        tools,
        thinking,
        output_config,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mot_core::{Message, ToolSpec};
    use serde_json::json;

    fn body(req: ChatRequest<'_>) -> Value {
        serde_json::from_slice(&build_body(&req, 1000, false, "anthropic").unwrap()).unwrap()
    }

    fn oauth_body(req: ChatRequest<'_>) -> Value {
        serde_json::from_slice(&build_body(&req, 1000, true, "anthropic").unwrap()).unwrap()
    }

    fn req<'a>(messages: &'a [Message], tools: &'a [ToolSpec]) -> ChatRequest<'a> {
        ChatRequest {
            model: "claude-test",
            system: None,
            messages,
            tools,
            max_tokens: None,
            thinking: ThinkingLevel::Off,
            session_id: None,
        }
    }

    fn tool_result(id: &str, output: &str, is_error: bool) -> ContentBlock {
        ContentBlock::ToolResult {
            tool_use_id: id.into(),
            output: output.into(),
            is_error,
            images: Vec::new(),
        }
    }

    #[test]
    fn minimal_request_shape_and_defaults() {
        let msgs = [Message::user("hi")];
        let b = body(req(&msgs, &[]));
        assert_eq!(
            b,
            json!({
                "model": "claude-test",
                "max_tokens": 1000,
                "stream": true,
                "cache_control": {"type": "ephemeral"},
                "messages": [{"role":"user","content":[{"type":"text","text":"hi"}]}]
            })
        );

        let mut r = req(&msgs, &[]);
        r.max_tokens = Some(77);
        assert_eq!(body(r)["max_tokens"], 77);
    }

    #[test]
    fn thinking_levels_set_a_budget_and_leave_room_for_the_answer() {
        let msgs = [Message::user("hi")];
        let mut r = req(&msgs, &[]);
        r.model = "claude-haiku-4-5";
        r.thinking = ThinkingLevel::Medium;
        let b = body(r);
        assert_eq!(
            b["thinking"],
            json!({"type":"enabled","budget_tokens":4096})
        );
        // Default max_tokens (1000 in tests) is extended by the budget.
        assert_eq!(b["max_tokens"], 1000 + 4096);

        r.thinking = ThinkingLevel::Off;
        assert!(body(r).get("thinking").is_none());
    }

    #[test]
    fn thinking_budget_stays_below_an_explicit_max_tokens_or_is_dropped() {
        let msgs = [Message::user("hi")];
        let mut r = req(&msgs, &[]);
        r.model = "claude-haiku-4-5";
        r.thinking = ThinkingLevel::High;
        r.max_tokens = Some(2000);
        let b = body(r);
        assert_eq!(b["max_tokens"], 2000);
        assert_eq!(b["thinking"]["budget_tokens"], 1999);

        // Below the API minimum budget: no thinking rather than a rejected request.
        r.max_tokens = Some(1024);
        let b = body(r);
        assert!(b.get("thinking").is_none());
        assert_eq!(b["max_tokens"], 1024);
    }

    #[test]
    fn newer_models_use_adaptive_thinking_with_effort_and_visible_summaries() {
        let msgs = [Message::user("hi")];
        for model in ["claude-sonnet-5-5", "claude-opus-4-6", "claude-opus-4-7"] {
            let mut r = req(&msgs, &[]);
            r.model = model;
            r.thinking = ThinkingLevel::Medium;
            let b = body(r);
            assert_eq!(
                b["thinking"],
                json!({"type":"adaptive","display":"summarized"}),
                "{model}"
            );
            assert_eq!(b["output_config"], json!({"effort":"medium"}), "{model}");
            // No budget to reserve: max_tokens stays at the default.
            assert_eq!(b["max_tokens"], 1000, "{model}");

            r.thinking = ThinkingLevel::Off;
            let b = body(r);
            assert!(b.get("thinking").is_none() && b.get("output_config").is_none());
        }
    }

    #[test]
    fn adaptive_effort_clamps_known_models_and_passes_through_unknown_models() {
        let msgs = [Message::user("hi")];
        for (model, level, want) in [
            ("claude-sonnet-5-5", ThinkingLevel::XHigh, "xhigh"),
            ("claude-sonnet-4-6-20260101", ThinkingLevel::XHigh, "high"),
            ("claude-sonnet-4-6", ThinkingLevel::Max, "max"),
            ("my-proxy-model", ThinkingLevel::XHigh, "xhigh"),
            ("my-proxy-model", ThinkingLevel::Max, "max"),
        ] {
            let mut r = req(&msgs, &[]);
            r.model = model;
            r.thinking = level;
            let b = body(r);
            assert_eq!(b["thinking"]["type"], "adaptive", "{model}");
            assert_eq!(b["output_config"]["effort"], want, "{model}");
        }
    }

    #[test]
    fn system_prompt_and_system_messages_become_top_level_blocks() {
        let msgs = [
            Message::text(Role::System, "from history"),
            Message::user("hi"),
            Message::text(Role::System, "late system"),
        ];
        let mut r = req(&msgs, &[]);
        r.system = Some("base prompt");
        let b = body(r);
        assert_eq!(
            b["system"],
            json!([
                {"type":"text","text":"base prompt"},
                {"type":"text","text":"from history"},
                {"type":"text","text":"late system"},
            ])
        );
        // System messages never leak into `messages`.
        assert_eq!(b["messages"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn resumed_session_replays_only_its_tagged_thinking() {
        use mot_core::{ModelRef, SessionId, SessionStore};

        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path().join("sessions"));
        let id = SessionId::new();
        let mut writer = store.create(&id, dir.path()).unwrap();
        writer
            .remember_model(&ModelRef::new("anthropic", "claude-sonnet-5-5"))
            .unwrap();
        writer.append(&Message::user("first turn")).unwrap();
        let mut blocks: Vec<_> = ["anthropic:anthropic:TAGGED", "BARE", "anthropic:work:OTHER"]
            .into_iter()
            .map(|signature| ContentBlock::Thinking {
                thinking: "reasoning".into(),
                signature: Some(signature.into()),
            })
            .collect();
        blocks.push(ContentBlock::Text {
            text: "answer".into(),
        });
        writer.append(&Message::assistant(blocks)).unwrap();
        drop(writer);

        let (mut session, _) = store.resume(&id).unwrap();
        assert_eq!(session.messages[1].content.len(), 4);
        session.messages.push(Message::user("follow-up"));
        let b = body(req(&session.messages, &[]));
        assert_eq!(
            b["messages"][1]["content"],
            json!([
                {"type":"thinking","thinking":"reasoning","signature":"TAGGED"},
                {"type":"text","text":"answer"}
            ])
        );
        assert_eq!(b["messages"][2]["content"][0]["text"], "follow-up");
    }

    #[test]
    fn thinking_round_trips_with_signature_and_unsigned_is_dropped() {
        let msgs = [
            Message::user("q"),
            Message::assistant(vec![
                ContentBlock::Thinking {
                    thinking: "hmm".into(),
                    signature: Some("anthropic:anthropic:SIG".into()),
                },
                ContentBlock::Thinking {
                    thinking: "no sig".into(),
                    signature: None,
                },
                ContentBlock::Text {
                    text: String::new(),
                },
                ContentBlock::ToolUse {
                    id: "toolu_1".into(),
                    name: "read".into(),
                    input: json!({"path":"a.rs"}),
                },
            ]),
        ];
        let b = body(req(&msgs, &[]));
        assert_eq!(
            b["messages"][1],
            json!({"role":"assistant","content":[
                {"type":"thinking","thinking":"hmm","signature":"SIG"},
                {"type":"tool_use","id":"toolu_1","name":"read","input":{"path":"a.rs"}},
            ]})
        );
    }

    fn replayed_thinking(provider: &str, stored: &[Option<&str>]) -> Vec<String> {
        let blocks = stored
            .iter()
            .map(|sig| ContentBlock::Thinking {
                thinking: "t".into(),
                signature: sig.map(str::to_string),
            })
            .chain([ContentBlock::Text { text: "x".into() }])
            .collect();
        let msgs = [Message::user("q"), Message::assistant(blocks)];
        let req = req(&msgs, &[]);
        let b: Value =
            serde_json::from_slice(&build_body(&req, 1000, false, provider).unwrap()).unwrap();
        b["messages"][1]["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|c| c["type"] == "thinking")
            .map(|c| c["signature"].as_str().unwrap().to_string())
            .collect()
    }

    #[test]
    fn only_thinking_signed_by_the_same_provider_is_replayed_without_its_tag() {
        let stored = [
            Some("anthropic:work:MINE"),
            Some("anthropic:other:THEIRS"),
            Some("anthropic:anthropic:BUILTIN"),
            Some("openai:work:FOREIGN"),
            Some("LEGACY"),
            None,
        ];
        assert_eq!(replayed_thinking("work", &stored), ["MINE"]);
        assert_eq!(replayed_thinking("anthropic", &stored), ["BUILTIN"]);
        assert_eq!(replayed_thinking("other", &stored), ["THEIRS"]);
    }

    #[test]
    fn parallel_tool_results_share_one_user_message_and_lead_follow_up_text() {
        let msgs = [
            Message::user("q"),
            Message::assistant(vec![
                ContentBlock::ToolUse {
                    id: "a".into(),
                    name: "x".into(),
                    input: json!({}),
                },
                ContentBlock::ToolUse {
                    id: "b".into(),
                    name: "x".into(),
                    input: json!({}),
                },
            ]),
            Message::new(
                Role::Tool,
                vec![tool_result("a", "ok", false), tool_result("b", "bad", true)],
            ),
            Message::user("and then?"),
        ];
        let b = body(req(&msgs, &[]));
        let m = b["messages"].as_array().unwrap();
        assert_eq!(m.len(), 3, "{b}");
        assert_eq!(
            m[2],
            json!({"role":"user","content":[
                {"type":"tool_result","tool_use_id":"a","content":"ok"},
                {"type":"tool_result","tool_use_id":"b","content":"bad","is_error":true},
                {"type":"text","text":"and then?"},
            ]})
        );
    }

    #[test]
    fn tool_results_are_moved_ahead_of_text_in_a_merged_user_message() {
        let msgs = [
            Message::user("note"),
            Message::new(Role::Tool, vec![tool_result("a", "", false)]),
        ];
        let b = body(req(&msgs, &[]));
        assert_eq!(
            b["messages"][0]["content"],
            json!([
                {"type":"tool_result","tool_use_id":"a"},
                {"type":"text","text":"note"},
            ])
        );
    }

    #[test]
    fn tool_result_images_are_sent_as_base64_image_parts() {
        let msgs = [Message::new(
            Role::Tool,
            vec![ContentBlock::ToolResult {
                tool_use_id: "a".into(),
                output: "logo".into(),
                is_error: false,
                images: vec![mot_core::ImageData {
                    media_type: "image/png".into(),
                    data: "QUJD".into(),
                }],
            }],
        )];
        let b = body(req(&msgs, &[]));
        assert_eq!(
            b["messages"][0]["content"][0]["content"],
            json!([
                {"type":"text","text":"logo"},
                {"type":"image","source":{"type":"base64","media_type":"image/png","data":"QUJD"}},
            ])
        );
    }

    #[test]
    fn messages_that_become_empty_are_omitted() {
        let msgs = [
            Message::user("q"),
            Message::assistant(vec![ContentBlock::Thinking {
                thinking: "x".into(),
                signature: None,
            }]),
        ];
        let b = body(req(&msgs, &[]));
        assert_eq!(b["messages"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn tools_are_sent_as_name_description_input_schema() {
        let tools = [ToolSpec {
            name: "read".into(),
            description: "Read a file".into(),
            input_schema: json!({"type":"object","properties":{"path":{"type":"string"}}}),
        }];
        let msgs = [Message::user("hi")];
        let b = body(req(&msgs, &tools));
        assert_eq!(
            b["tools"],
            json!([{
                "name":"read",
                "description":"Read a file",
                "input_schema":{"type":"object","properties":{"path":{"type":"string"}}}
            }])
        );
    }

    fn spec(name: &str) -> ToolSpec {
        ToolSpec {
            name: name.into(),
            description: format!("{name} tool"),
            input_schema: json!({"type":"object"}),
        }
    }

    fn tool_history() -> [Message; 3] {
        [
            Message::user("go"),
            Message::assistant(vec![
                ContentBlock::ToolUse {
                    id: "a".into(),
                    name: "read".into(),
                    input: json!({"path":"x"}),
                },
                ContentBlock::ToolUse {
                    id: "b".into(),
                    name: "mcp__fs__read".into(),
                    input: json!({}),
                },
            ]),
            Message::new(
                Role::Tool,
                vec![tool_result("a", "ok", false), tool_result("b", "ok", false)],
            ),
        ]
    }

    #[test]
    fn oauth_puts_claude_code_identity_before_harness_system_blocks() {
        let msgs = [
            Message::text(Role::System, "from history"),
            Message::user("hi"),
        ];
        let mut r = req(&msgs, &[]);
        r.system = Some("harness prompt");
        assert_eq!(
            oauth_body(r)["system"],
            json!([
                {"type":"text","text":"You are Claude Code, Anthropic's official CLI for Claude."},
                {"type":"text","text":"harness prompt"},
                {"type":"text","text":"from history"},
            ])
        );
    }

    #[test]
    fn oauth_without_a_harness_prompt_sends_only_the_identity_block() {
        let msgs = [Message::user("hi")];
        assert_eq!(
            oauth_body(req(&msgs, &[]))["system"],
            json!([{"type":"text","text":CLAUDE_CODE_IDENTITY}])
        );
    }

    #[test]
    fn oauth_sends_builtin_tool_names_pascal_case_in_definitions_and_history() {
        let tools = [
            "read",
            "write",
            "edit",
            "bash",
            "grep",
            "glob",
            "mcp__fs__read",
            "use_skill",
        ]
        .map(spec);
        let msgs = tool_history();
        let b = oauth_body(req(&msgs, &tools));

        let names: Vec<&str> = b["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            [
                "Read",
                "Write",
                "Edit",
                "Bash",
                "Grep",
                "Glob",
                "mcp__fs__read",
                "use_skill"
            ]
        );
        // Everything but the name is untouched.
        assert_eq!(b["tools"][0]["description"], "read tool");

        // Replayed tool_use blocks must match the declared (wire) names.
        let uses = &b["messages"][1]["content"];
        assert_eq!(uses[0]["name"], "Read");
        assert_eq!(uses[1]["name"], "mcp__fs__read");
    }

    #[test]
    fn standard_requests_are_untouched_by_the_fingerprint() {
        let tools = ["read", "bash"].map(spec);
        let msgs = tool_history();
        let mut r = req(&msgs, &tools);
        r.system = Some("harness prompt");
        let b = body(r);

        assert_eq!(
            b["system"],
            json!([{"type":"text","text":"harness prompt"}])
        );
        assert_eq!(b["tools"][0]["name"], "read");
        assert_eq!(b["tools"][1]["name"], "bash");
        assert_eq!(b["messages"][1]["content"][0]["name"], "read");
    }

    #[test]
    fn web_tools_keep_their_names_under_oauth_in_definitions_and_history() {
        let tools = ["web_search", "web_fetch", "read"].map(spec);
        let msgs = [
            Message::user("go"),
            Message::assistant(vec![ContentBlock::ToolUse {
                id: "w".into(),
                name: "web_search".into(),
                input: json!({"query": "rust"}),
            }]),
        ];
        let b = oauth_body(req(&msgs, &tools));
        let names: Vec<&str> = b["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        // Only the coding tools are PascalCased; the web tools are untouched.
        assert_eq!(names, ["web_search", "web_fetch", "Read"]);
        assert_eq!(b["messages"][1]["content"][0]["name"], "web_search");
    }
}
