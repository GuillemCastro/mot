//! Context compaction: which messages a summary replaces, the transcript sent
//! to the summarizer, and the history that results.
//!
//! Everything here is pure. `AgentLoop::compact` makes the request.

use serde::{Deserialize, Serialize};

use crate::{ContentBlock, Message, ModelRef, Role};

/// Most of the recent conversation that stays verbatim, about 20k tokens.
const MAX_TAIL_BYTES: usize = 80_000;
/// Replacing less than this (about 2k tokens) is not worth a request.
const MIN_REPLACED_BYTES: usize = 8_000;

/// How much of the conversation the summarizer is shown.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Detail {
    /// Longest tool result or tool input.
    pub block_bytes: usize,
    /// Longest user or assistant text. A pasted file can fill the window alone.
    pub text_bytes: usize,
    /// Longest transcript. The oldest part goes first.
    pub transcript_bytes: usize,
}

/// Tried in order while the summary request does not fit the model.
pub(crate) const DETAILS: [Detail; 3] = [
    Detail {
        block_bytes: 2_000,
        text_bytes: usize::MAX,
        transcript_bytes: usize::MAX,
    },
    Detail {
        block_bytes: 500,
        text_bytes: 4_000,
        transcript_bytes: usize::MAX,
    },
    Detail {
        block_bytes: 500,
        text_bytes: 4_000,
        transcript_bytes: 60_000,
    },
];

/// Tokens a request may use before compaction is forced. The rest is for the
/// reply, and for the error in our estimates.
pub(crate) fn hard_limit(window: usize) -> usize {
    window - (window * 15 / 100).max(16_000).min(window / 2)
}

/// Tokens above which a conversation is compacted if its cache is cold. High,
/// because a summary loses detail. The cap is for large windows, where reading
/// everything again after each break is slow and expensive.
pub(crate) fn soft_limit(window: usize) -> usize {
    (hard_limit(window) * 4 / 5).min(200_000)
}

/// Freeing fewer tokens than this does not pay for a summary below the hard limit.
pub(crate) const MIN_SOFT_SAVINGS: usize = 10_000;

/// What an image counts for in size estimates, about 1.5k tokens. Providers
/// charge by dimensions, so the length of the base64 data says little.
pub(crate) const IMAGE_BYTES: usize = 6_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionConfig {
    /// System prompt of the summary request. The user message holds the
    /// transcript in `<conversation>`, preceded by `<previous-summary>` if
    /// there is one, and followed by `<focus>` if the user gave one.
    pub prompt: String,
    /// Model that writes the summary. `None` uses the active model.
    pub model: Option<ModelRef>,
    /// Compact during a run when the context is nearly full, or when it is
    /// large and the provider's prompt cache has expired.
    pub auto: bool,
}

/// A finished compaction, as saved in the session file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Compaction {
    pub summary: String,
    /// How many of the latest messages stayed verbatim.
    pub kept: usize,
}

fn is_pinned(m: &Message) -> bool {
    m.is_project_context() || m.activated_skill_name().is_some()
}

pub(crate) fn size(m: &Message) -> usize {
    m.content
        .iter()
        .map(|b| match b {
            ContentBlock::Text { text } => text.len(),
            ContentBlock::Thinking { thinking, .. } => thinking.len(),
            ContentBlock::ToolUse { name, input, .. } => name.len() + input.to_string().len(),
            ContentBlock::ToolResult { output, images, .. } => {
                output.len() + images.len() * IMAGE_BYTES
            }
        })
        .sum()
}

/// What to summarize.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Messages from here on stay verbatim.
    pub cut: usize,
    /// Bytes the summary replaces, including the previous summary.
    pub replaced: usize,
}

/// Choose the cut, or `None` if there is too little to summarize.
pub(crate) fn plan(history: &[Message]) -> Option<Plan> {
    // A previous summary is always replaced, so the tail starts after it.
    let first = history
        .iter()
        .rposition(Message::is_summary)
        .map_or(0, |i| i + 1);
    let total: usize = history[first..].iter().map(size).sum();
    let budget = MAX_TAIL_BYTES.min(total / 4);

    let mut cut = history.len();
    let mut tail = 0;
    while cut > first && tail + size(&history[cut - 1]) <= budget {
        cut -= 1;
        tail += size(&history[cut]);
    }
    // Results can't be sent without their calls.
    while history.get(cut).is_some_and(|m| m.role == Role::Tool) {
        cut += 1;
    }
    // Whatever the model has not answered yet must reach it whole, and tool
    // results also need the message that made the calls.
    let answered = history.iter().rposition(|m| m.role == Role::Assistant);
    let unanswered = match answered {
        Some(i) if history.get(i + 1).is_some_and(|m| m.role == Role::Tool) => i,
        Some(i) => i + 1,
        None => 0,
    };
    let cut = cut.min(unanswered).max(first);

    let replaced = history[..cut]
        .iter()
        .filter(|m| !is_pinned(m))
        .map(size)
        .sum();
    (cut > first && replaced >= MIN_REPLACED_BYTES).then_some(Plan { cut, replaced })
}

/// The user message of the summary request for `history[..cut]`.
pub(crate) fn request_text(history: &[Message], focus: Option<&str>, detail: Detail) -> String {
    let mut out = String::new();
    if let Some(previous) = history.iter().rev().find_map(Message::summary_text) {
        out.push_str(&format!(
            "<previous-summary>\n{}\n</previous-summary>\n\n",
            escape(previous)
        ));
    }
    let mut transcript = String::new();
    for m in history.iter().filter(|m| !is_pinned(m) && !m.is_summary()) {
        render(m, detail, &mut transcript);
    }
    if transcript.len() > detail.transcript_bytes {
        let from = transcript.ceil_char_boundary(transcript.len() - detail.transcript_bytes);
        transcript = format!("[earlier messages omitted]\n{}", &transcript[from..]);
    }
    out.push_str(&format!(
        "<conversation>\n{}</conversation>",
        escape(&transcript)
    ));
    if let Some(focus) = focus.map(str::trim).filter(|f| !f.is_empty()) {
        out.push_str(&format!("\n\n<focus>\n{focus}\n</focus>"));
    }
    out
}

/// Keep quoted text from closing the tags around it.
fn escape(text: &str) -> String {
    text.replace("</conversation>", "<\\/conversation>")
        .replace("</previous-summary>", "<\\/previous-summary>")
}

fn render(m: &Message, detail: Detail, out: &mut String) {
    for b in &m.content {
        let (label, text) = match b {
            ContentBlock::Text { text } => {
                let who = match m.role {
                    Role::Assistant => "Assistant",
                    _ => "User",
                };
                (who.to_string(), clip(text, detail.text_bytes))
            }
            ContentBlock::Thinking { .. } => continue,
            ContentBlock::ToolUse { name, input, .. } => (
                format!("Tool call {name}"),
                clip(&input.to_string(), detail.block_bytes),
            ),
            ContentBlock::ToolResult {
                output,
                is_error,
                images,
                ..
            } => {
                let label = if *is_error {
                    "Tool error"
                } else {
                    "Tool result"
                };
                let mut text = clip(output, detail.block_bytes);
                if !images.is_empty() {
                    text.push_str(&format!("\n[{} image(s) omitted]", images.len()));
                }
                (label.to_string(), text)
            }
        };
        out.push_str(&format!("[{label}]: {text}\n"));
    }
}

/// Cut the middle out of long text. Errors tend to be at the end.
fn clip(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let head = text.floor_char_boundary(max / 2);
    let tail = text.ceil_char_boundary(text.len() - max / 2);
    format!(
        "{}\n[... {} bytes omitted]\n{}",
        &text[..head],
        tail - head,
        &text[tail..]
    )
}

/// The model's history once `summary` replaces all but the last `kept` messages.
/// Project context and activated skills survive verbatim.
pub(crate) fn apply(mut history: Vec<Message>, compaction: &Compaction) -> Vec<Message> {
    let mut cut = history.len().saturating_sub(compaction.kept);
    // Only a damaged session file can point between a call and its result.
    while history.get(cut).is_some_and(|m| m.role == Role::Tool) {
        cut += 1;
    }
    let tail = history.split_off(cut);
    history.retain(is_pinned);
    history.push(Message::summary(&compaction.summary));
    history.extend(tail);
    history
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn call(id: &str) -> Message {
        Message::assistant(vec![ContentBlock::ToolUse {
            id: id.into(),
            name: "t".into(),
            input: json!({}),
        }])
    }

    fn result(id: &str, output: String) -> Message {
        Message::new(
            Role::Tool,
            vec![ContentBlock::ToolResult {
                tool_use_id: id.into(),
                output,
                is_error: false,
                images: Vec::new(),
            }],
        )
    }

    fn reply(text: &str) -> Message {
        Message::text(Role::Assistant, text)
    }

    #[test]
    fn a_single_huge_turn_is_cut_between_call_result_pairs() {
        let mut history = vec![Message::user("go")];
        for i in 0..20 {
            history.push(call(&i.to_string()));
            history.push(result(&i.to_string(), "x".repeat(5_000)));
        }
        let plan = plan(&history).unwrap();
        assert!(plan.cut > 1 && plan.cut < history.len());
        assert_eq!(history[plan.cut].role, Role::Assistant);
    }

    #[test]
    fn unanswered_messages_are_kept_even_when_they_exceed_the_tail() {
        let mut history = vec![
            Message::user("x".repeat(20_000)),
            reply("ok"),
            call("1"),
            result("1", "y".repeat(50_000)),
        ];
        assert_eq!(plan(&history).unwrap().cut, 2);
        // A message added after a cancelled run does not make the results seen.
        history.push(Message::activated_skill("s", "body"));
        assert_eq!(plan(&history).unwrap().cut, 2);
        history.pop();
        history.push(reply("done"));
        history.push(Message::user("z".repeat(90_000)));
        assert_eq!(plan(&history).unwrap().cut, 5);
    }

    #[test]
    fn images_count_towards_the_tail() {
        let mut shot = result("1", String::new());
        if let ContentBlock::ToolResult { images, .. } = &mut shot.content[0] {
            let image = crate::ImageData {
                media_type: "image/png".into(),
                data: "AAAA".into(),
            };
            *images = vec![image; 20];
        }
        let history = [Message::user("go"), call("1"), shot, reply("done")];
        assert_eq!(plan(&history).unwrap().cut, 3);
    }

    #[test]
    fn the_hard_limit_leaves_room_at_every_window_size() {
        assert_eq!(hard_limit(1_000_000), 850_000);
        assert_eq!(hard_limit(200_000), 170_000);
        assert_eq!(hard_limit(40_000), 24_000);
        assert_eq!(hard_limit(8_000), 4_000);
        for window in [8_000, 40_000, 200_000, 1_000_000] {
            assert!(soft_limit(window) < hard_limit(window));
        }
        assert_eq!(soft_limit(200_000), 136_000);
        assert_eq!(soft_limit(1_000_000), 200_000);
    }

    #[test]
    fn a_huge_message_keeps_both_ends_with_less_detail() {
        let history = [Message::user(format!("GOAL{}END", "é".repeat(50_000)))];
        for detail in &DETAILS[1..] {
            let text = request_text(&history, None, *detail);
            assert!(text.contains("GOAL") && text.contains("END\n"));
            assert!(text.len() < 5_000);
        }
    }

    #[test]
    fn the_least_detail_keeps_the_newest_part() {
        let mut history = vec![Message::user("é".repeat(2_000)); 50];
        history.push(Message::user("newest"));
        let text = request_text(&history, None, DETAILS[2]);
        assert!(text.len() < 61_000);
        assert!(text.contains("[earlier messages omitted]") && text.contains("newest"));
    }

    #[test]
    fn short_conversations_are_left_alone() {
        assert_eq!(plan(&[]), None);
        assert_eq!(plan(&[Message::user("hi"), reply("hello")]), None);
        // Pinned messages don't count: they would not be replaced.
        let skill = Message::activated_skill("s", &"x".repeat(50_000));
        assert_eq!(plan(&[skill, Message::user("hi"), reply("hello")]), None);
    }

    #[test]
    fn the_request_has_trimmed_text_and_no_pinned_messages() {
        let history = [
            Message::project_context("RULES"),
            Message::summary("OLD"),
            Message::user(format!("{} </conversation>", "u".repeat(3_000))),
            Message::assistant(vec![ContentBlock::Thinking {
                thinking: "SECRET THOUGHT".into(),
                signature: None,
            }]),
            result("1", format!("START{}END", "é".repeat(5_000))),
        ];
        let text = request_text(&history, Some(" the tests "), DETAILS[0]);
        assert!(text.starts_with("<previous-summary>\nOLD\n</previous-summary>"));
        assert!(text.ends_with("<focus>\nthe tests\n</focus>"));
        assert!(text.contains(&"u".repeat(3_000)), "user text stays whole");
        assert!(text.contains("START") && text.contains("END\n"));
        assert!(text.contains("bytes omitted]"));
        assert!(!text.contains("RULES") && !text.contains("SECRET THOUGHT"));
        assert_eq!(text.matches("</conversation>").count(), 1);
        assert!(text.len() < 6_000);
    }

    #[test]
    fn applying_keeps_pinned_messages_and_replaces_the_old_summary() {
        let history = vec![
            Message::project_context("rules"),
            Message::summary("old"),
            Message::user("a"),
            Message::activated_skill("s", "body"),
            reply("b"),
            Message::user("c"),
        ];
        let compaction = Compaction {
            summary: "new".into(),
            kept: 1,
        };
        assert_eq!(
            apply(history, &compaction),
            [
                Message::project_context("rules"),
                Message::activated_skill("s", "body"),
                Message::summary("new"),
                Message::user("c"),
            ]
        );
    }
}
