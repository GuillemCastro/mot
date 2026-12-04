//! Conversation model shared by the loop, providers and persistence.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        output: String,
        #[serde(default)]
        is_error: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentBlock>,
}

const PROJECT_CONTEXT_OPEN: &str = "<project-context>";
const PROJECT_CONTEXT_CLOSE: &str = "</project-context>";

impl Message {
    pub fn new(role: Role, content: Vec<ContentBlock>) -> Self {
        Self { role, content }
    }

    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Self::new(role, vec![ContentBlock::Text { text: text.into() }])
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self::text(Role::User, text)
    }

    pub fn assistant(content: Vec<ContentBlock>) -> Self {
        Self::new(Role::Assistant, content)
    }

    /// Concatenation of all `Text` blocks.
    pub fn text_content(&self) -> String {
        let mut out = String::new();
        for block in &self.content {
            if let ContentBlock::Text { text } = block {
                out.push_str(text);
            }
        }
        out
    }

    /// User message carrying project instructions (`AGENTS.md` files), sent
    /// right after the system prompt. `body` is wrapped in a marker tag so
    /// front ends can recognise the message and render it compactly.
    pub fn project_context(body: &str) -> Self {
        Self::user(format!(
            "{PROJECT_CONTEXT_OPEN}\n{body}\n{PROJECT_CONTEXT_CLOSE}"
        ))
    }

    /// Whether this is a message built by [`Message::project_context`].
    pub fn is_project_context(&self) -> bool {
        self.role == Role::User
            && matches!(
                self.content.first(),
                Some(ContentBlock::Text { text }) if text.starts_with(PROJECT_CONTEXT_OPEN)
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_wire_format_is_tagged_snake_case() {
        let json = serde_json::to_value(ContentBlock::ToolResult {
            tool_use_id: "t1".into(),
            output: "ok".into(),
            is_error: false,
        })
        .unwrap();
        assert_eq!(
            json,
            serde_json::json!({"type":"tool_result","tool_use_id":"t1","output":"ok","is_error":false})
        );
        // Optional/defaulted fields may be absent on read.
        let b: ContentBlock =
            serde_json::from_str(r#"{"type":"thinking","thinking":"hm"}"#).unwrap();
        assert_eq!(
            b,
            ContentBlock::Thinking {
                thinking: "hm".into(),
                signature: None
            }
        );
    }

    #[test]
    fn project_context_is_recognised_only_as_a_user_message() {
        let m = Message::project_context("rules");
        assert!(m.is_project_context());
        assert_eq!(
            m.text_content(),
            "<project-context>\nrules\n</project-context>"
        );
        assert!(!Message::user("hello").is_project_context());
        assert!(!Message::user("see <project-context> docs").is_project_context());
        let mut assistant = m.clone();
        assistant.role = Role::Assistant;
        assert!(!assistant.is_project_context());
    }
}
