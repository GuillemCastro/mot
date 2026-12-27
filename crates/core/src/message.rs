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
        /// Images the tool returned, shown to the model next to `output`.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        images: Vec<ImageData>,
    },
}

/// An inline image: base64 `data` of the given MIME type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageData {
    pub media_type: String,
    pub data: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentBlock>,
}

const PROJECT_CONTEXT_TAG: &str = "<project-context";
const PROJECT_CONTEXT_OPEN: &str = "<project-context>";
const PROJECT_CONTEXT_CLOSE: &str = "</project-context>";
const SKILL_OPEN: &str = "<activated-skill name=\"";
const SKILL_CLOSE: &str = "</activated-skill>";
const SUMMARY_OPEN: &str = "<conversation-summary>\n";
const SUMMARY_CLOSE: &str = "\n</conversation-summary>";

/// What a project-context message carries, for front ends to summarise
/// without parsing its body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProjectContextInfo {
    /// `AGENTS.md` instructions are included.
    pub instructions: bool,
    /// Number of skills in the index.
    pub skills: usize,
}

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

    /// Like [`Message::project_context`], recording what the body holds so
    /// [`Message::project_context_info`] can report it.
    pub fn project_context_with(body: &str, info: ProjectContextInfo) -> Self {
        Self::user(format!(
            "{PROJECT_CONTEXT_TAG} instructions=\"{}\" skills=\"{}\">\n{body}\n{PROJECT_CONTEXT_CLOSE}",
            info.instructions, info.skills
        ))
    }

    /// User message carrying an activated skill's instructions (`/skill:<name>`).
    /// Front ends hide its body and show only that the skill was activated.
    pub fn activated_skill(name: &str, body: &str) -> Self {
        let name = name.replace('"', "'");
        Self::user(format!("{SKILL_OPEN}{name}\">\n{body}\n{SKILL_CLOSE}"))
    }

    /// Name of the skill when this is a message built by [`Message::activated_skill`].
    pub fn activated_skill_name(&self) -> Option<&str> {
        if self.role != Role::User {
            return None;
        }
        let Some(ContentBlock::Text { text }) = self.content.first() else {
            return None;
        };
        text.strip_prefix(SKILL_OPEN)?.split_once("\">")?.0.into()
    }

    /// User message standing in for the older part of a compacted conversation.
    pub fn summary(text: &str) -> Self {
        Self::user(format!("{SUMMARY_OPEN}{text}{SUMMARY_CLOSE}"))
    }

    /// The summary when this is a message built by [`Message::summary`].
    pub fn summary_text(&self) -> Option<&str> {
        match (self.role, self.content.first()) {
            (Role::User, Some(ContentBlock::Text { text })) => {
                text.strip_prefix(SUMMARY_OPEN)?.strip_suffix(SUMMARY_CLOSE)
            }
            _ => None,
        }
    }

    pub fn is_summary(&self) -> bool {
        self.summary_text().is_some()
    }

    /// Whether this is a message built by [`Message::project_context`].
    pub fn is_project_context(&self) -> bool {
        self.project_context_info().is_some()
    }

    /// The contents of a project-context message, `None` for any other message.
    /// A plain [`Message::project_context`] (including older saved sessions)
    /// counts as instructions with no skills.
    pub fn project_context_info(&self) -> Option<ProjectContextInfo> {
        if self.role != Role::User {
            return None;
        }
        let Some(ContentBlock::Text { text }) = self.content.first() else {
            return None;
        };
        let rest = text.strip_prefix(PROJECT_CONTEXT_TAG)?;
        let (attrs, _) = rest.split_once('>')?;
        if attrs.is_empty() {
            return Some(ProjectContextInfo {
                instructions: true,
                skills: 0,
            });
        }
        if !attrs.starts_with(' ') {
            return None; // e.g. `<project-contextual>`
        }
        let attr = |key: &str| {
            let (_, v) = attrs.split_once(&format!("{key}=\""))?;
            Some(v.split_once('"')?.0)
        };
        Some(ProjectContextInfo {
            instructions: attr("instructions") != Some("false"),
            skills: attr("skills").and_then(|v| v.parse().ok()).unwrap_or(0),
        })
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
            images: Vec::new(),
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

    #[test]
    fn project_context_info_round_trips_and_defaults_for_plain_messages() {
        let info = ProjectContextInfo {
            instructions: false,
            skills: 3,
        };
        let m = Message::project_context_with("body", info);
        assert!(m.is_project_context());
        assert_eq!(m.project_context_info(), Some(info));
        assert_eq!(
            Message::project_context("x").project_context_info(),
            Some(ProjectContextInfo {
                instructions: true,
                skills: 0
            })
        );
        assert_eq!(
            Message::user("<project-contextual>").project_context_info(),
            None
        );
    }

    #[test]
    fn activated_skill_messages_are_recognised_by_name() {
        let m = Message::activated_skill("pdf", "do things");
        assert_eq!(m.activated_skill_name(), Some("pdf"));
        assert!(!m.is_project_context());
        assert_eq!(Message::user("hi").activated_skill_name(), None);
        assert_eq!(Message::project_context("x").activated_skill_name(), None);
    }
}
