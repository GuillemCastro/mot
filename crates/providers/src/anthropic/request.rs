//! `mot_core::ChatRequest` -> Anthropic Messages API request body.

use std::borrow::Cow;

use mot_core::{ChatRequest, ContentBlock, Role};
use serde::Serialize;
use serde_json::Value;

use super::tool_names;

/// First `system` block on subscription OAuth requests.
pub(super) const CLAUDE_CODE_IDENTITY: &str =
    "You are Claude Code, Anthropic's official CLI for Claude.";

#[derive(Serialize)]
struct Body<'a> {
    model: &'a str,
    max_tokens: u32,
    stream: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    system: Vec<TextBlock<'a>>,
    messages: Vec<WireMessage<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<'a>>,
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
        #[serde(skip_serializing_if = "str::is_empty")]
        content: &'a str,
        #[serde(skip_serializing_if = "is_false")]
        is_error: bool,
    },
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// `None` for blocks the API would reject: empty text, and thinking without a
/// signature (it cannot be replayed).
fn wire_block(block: &ContentBlock, claude_code: bool) -> Option<WireBlock<'_>> {
    match block {
        ContentBlock::Text { text } if text.is_empty() => None,
        ContentBlock::Text { text } => Some(WireBlock::Text { text }),
        ContentBlock::Thinking {
            thinking,
            signature: Some(signature),
        } => Some(WireBlock::Thinking {
            thinking,
            signature,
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
        } => Some(WireBlock::ToolResult {
            tool_use_id,
            content: output,
            is_error: *is_error,
        }),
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
/// tool definitions and replayed `tool_use` blocks.
pub(super) fn build_body(
    request: &ChatRequest<'_>,
    default_max_tokens: u32,
    claude_code: bool,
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
            .filter_map(|b| wire_block(b, claude_code));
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

    serde_json::to_vec(&Body {
        model: request.model,
        max_tokens: request.max_tokens.unwrap_or(default_max_tokens),
        stream: true,
        system,
        messages,
        tools,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mot_core::{Message, ToolSpec};
    use serde_json::json;

    fn body(req: ChatRequest<'_>) -> Value {
        serde_json::from_slice(&build_body(&req, 1000, false).unwrap()).unwrap()
    }

    fn oauth_body(req: ChatRequest<'_>) -> Value {
        serde_json::from_slice(&build_body(&req, 1000, true).unwrap()).unwrap()
    }

    fn req<'a>(messages: &'a [Message], tools: &'a [ToolSpec]) -> ChatRequest<'a> {
        ChatRequest {
            model: "claude-test",
            system: None,
            messages,
            tools,
            max_tokens: None,
        }
    }

    fn tool_result(id: &str, output: &str, is_error: bool) -> ContentBlock {
        ContentBlock::ToolResult {
            tool_use_id: id.into(),
            output: output.into(),
            is_error,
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
                "messages": [{"role":"user","content":[{"type":"text","text":"hi"}]}]
            })
        );

        let mut r = req(&msgs, &[]);
        r.max_tokens = Some(77);
        assert_eq!(body(r)["max_tokens"], 77);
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
    fn thinking_round_trips_with_signature_and_unsigned_is_dropped() {
        let msgs = [
            Message::user("q"),
            Message::assistant(vec![
                ContentBlock::Thinking {
                    thinking: "hmm".into(),
                    signature: Some("SIG".into()),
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
