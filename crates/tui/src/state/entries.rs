//! The transcript's entries and how streamed output is added to them.

use std::collections::HashMap;
use std::ops::Deref;
use std::time::{Duration, Instant};

use mot_core::{ContentBlock, Message, Role};
use serde_json::Value;

use super::skill_notice;

pub type EntryId = u64;

pub struct Entry {
    pub id: EntryId,
    /// Bumped on every change; render caches key on it.
    pub rev: u64,
    pub kind: Kind,
}

pub enum Kind {
    User(String),
    Assistant(String),
    Thinking(String),
    Tool(ToolEntry),
    Notice { text: String, error: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolStatus {
    Running,
    Ok,
    Error,
}

pub struct ToolEntry {
    pub call_id: String,
    pub name: String,
    pub input: Value,
    pub status: ToolStatus,
    pub output: Option<String>,
    pub started: Instant,
    pub took: Option<Duration>,
}
/// The kind of entry that streamed text is being added to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stream {
    Assistant,
    Thinking,
}

/// Reads like a slice. Changes go through the methods, which keep ids and
/// revisions right.
#[derive(Default)]
pub struct Entries {
    list: Vec<Entry>,
    next_id: EntryId,
    open: Option<Stream>,
}

impl Deref for Entries {
    type Target = [Entry];

    fn deref(&self) -> &[Entry] {
        &self.list
    }
}

impl Entries {
    fn push(&mut self, kind: Kind) -> usize {
        self.next_id += 1;
        self.list.push(Entry {
            id: self.next_id,
            rev: 0,
            kind,
        });
        self.list.len() - 1
    }

    pub(crate) fn clear(&mut self) {
        self.list.clear();
        self.open = None;
    }

    pub(super) fn push_notice(&mut self, text: impl Into<String>, error: bool) {
        self.open = None;
        self.push(Kind::Notice {
            text: text.into(),
            error,
        });
    }

    pub(super) fn push_user(&mut self, text: String) {
        self.open = None;
        self.push(Kind::User(text));
    }

    pub(super) fn push_assistant_text(&mut self, text: String) {
        self.push_text(Stream::Assistant, text);
    }

    pub(super) fn push_thinking(&mut self, text: String) {
        self.push_text(Stream::Thinking, text);
    }

    /// Extend the last entry if it is an open one of this kind, or start one.
    fn push_text(&mut self, stream: Stream, text: String) {
        if self.open == Some(stream)
            && let Some(Entry {
                kind: Kind::Assistant(buf) | Kind::Thinking(buf),
                rev,
                ..
            }) = self.list.last_mut()
        {
            buf.push_str(&text);
            *rev += 1;
            return;
        }
        self.push(match stream {
            Stream::Assistant => Kind::Assistant(text),
            Stream::Thinking => Kind::Thinking(text),
        });
        self.open = Some(stream);
    }

    pub(super) fn tool_started(&mut self, call_id: String, name: String, input: Value) {
        self.open = None;
        self.push(Kind::Tool(ToolEntry {
            call_id,
            name,
            input,
            status: ToolStatus::Running,
            output: None,
            started: Instant::now(),
            took: None,
        }));
    }

    pub(super) fn tool_progress(&mut self, id: &str, output: String) {
        if let Some(entry) = self.list.iter_mut().rev().find(|e| {
            matches!(&e.kind, Kind::Tool(t)
                        if t.call_id == id && t.status == ToolStatus::Running)
        }) && let Kind::Tool(t) = &mut entry.kind
        {
            t.output = Some(output);
            entry.rev += 1;
        }
    }

    pub(super) fn tool_finished(&mut self, id: &str, output: String, is_error: bool) {
        if let Some(entry) = self
            .list
            .iter_mut()
            .rev()
            .find(|e| matches!(&e.kind, Kind::Tool(t) if t.call_id == id))
            && let Kind::Tool(t) = &mut entry.kind
        {
            t.status = if is_error {
                ToolStatus::Error
            } else {
                ToolStatus::Ok
            };
            t.took = Some(t.started.elapsed());
            t.output = Some(output);
            entry.rev += 1;
        }
    }

    /// End the run's streams and tool calls.
    pub(super) fn run_finished(&mut self) {
        self.open = None;
        // Calls skipped by a cancellation never get a Finished event.
        for entry in &mut self.list {
            if let Kind::Tool(t) = &mut entry.kind
                && t.status == ToolStatus::Running
            {
                t.status = ToolStatus::Error;
                t.output.get_or_insert_with(|| "(not run)".to_string());
                entry.rev += 1;
            }
        }
    }

    pub(super) fn any_tool_running(&self) -> bool {
        self.list
            .iter()
            .any(|e| matches!(&e.kind, Kind::Tool(t) if t.status == ToolStatus::Running))
    }

    /// Add stored messages. The project context message is left out.
    pub(super) fn load(&mut self, messages: &[Message]) {
        let mut tools: HashMap<String, usize> = HashMap::new();
        for message in messages {
            match message.role {
                Role::System => {}
                Role::User if message.is_project_context() => {}
                Role::User if message.activated_skill_name().is_some() => {
                    if let Some(name) = message.activated_skill_name() {
                        self.push_notice(skill_notice(name), false);
                    }
                }
                Role::User => {
                    let text = message.text_content();
                    if !text.is_empty() {
                        self.push_user(text);
                    }
                }
                Role::Assistant => {
                    for block in &message.content {
                        match block {
                            ContentBlock::Text { text } if !text.is_empty() => {
                                self.push(Kind::Assistant(text.clone()));
                            }
                            ContentBlock::Thinking { thinking, .. } if !thinking.is_empty() => {
                                self.push(Kind::Thinking(thinking.clone()));
                            }
                            ContentBlock::ToolUse { id, name, input } => {
                                let idx = self.push(Kind::Tool(ToolEntry {
                                    call_id: id.clone(),
                                    name: name.clone(),
                                    input: input.clone(),
                                    status: ToolStatus::Ok,
                                    output: None,
                                    started: Instant::now(),
                                    took: None,
                                }));
                                tools.insert(id.clone(), idx);
                            }
                            _ => {}
                        }
                    }
                }
                Role::Tool => {
                    for block in &message.content {
                        if let ContentBlock::ToolResult {
                            tool_use_id,
                            output,
                            is_error,
                            ..
                        } = block
                            && let Some(&idx) = tools.get(tool_use_id)
                            && let Kind::Tool(t) = &mut self.list[idx].kind
                        {
                            t.output = Some(output.clone());
                            t.status = if *is_error {
                                ToolStatus::Error
                            } else {
                                ToolStatus::Ok
                            };
                        }
                    }
                }
            }
        }
        self.open = None;
    }
}
