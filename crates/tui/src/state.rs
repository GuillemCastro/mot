//! UI state and its reducers. Everything here is synchronous and free of I/O,
//! so behavior is testable without a terminal: `AgentEvent`s go through
//! [`AppState::apply`], input through [`AppState::handle_key`] /
//! [`AppState::handle_mouse`], and anything that must reach the backend comes
//! out as an [`Effect`].

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use mot_core::{AgentEvent, ContentBlock, Message, ModelInfo, Role, ToolSpec, Usage};
use serde_json::Value;
use tokio::sync::oneshot;

use crate::commands::{self, Command, CommandSpec, Input};
use crate::editor::Composer;
use crate::fuzzy::{self, Match};
use crate::login::{AuthDone, AuthReply, LoginModal, LogoutModal, ModalKey, ReqIds};
use crate::status;
use crate::{AuthEntry, OAuthStart, Secret, TuiConfig};

/// A second Ctrl+C within this window quits.
const QUIT_WINDOW: Duration = Duration::from_secs(2);
/// Shown on startup when the active provider has no credential.
const NOT_SIGNED_IN: &str = "Not signed in. Type /login to authenticate.";
const HINT_TTL: Duration = Duration::from_secs(3);
const WHEEL_LINES: isize = 3;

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
    Thinking { text: String, expanded: bool },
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
    pub expanded: bool,
}

pub struct Approval {
    pub id: String,
    pub action: String,
    responder: Option<oneshot::Sender<bool>>,
}

pub struct ModelPicker {
    pub query: String,
    /// `None` while the list is loading.
    pub models: Option<Vec<ModelInfo>>,
    pub selected: usize,
    pub current: String,
    pub error: Option<String>,
}

impl ModelPicker {
    fn new(current: &str, query: &str) -> Self {
        Self {
            query: query.to_string(),
            models: None,
            selected: 0,
            current: current.to_string(),
            error: None,
        }
    }

    /// Models matching the query, best first, as indices into `models`.
    pub fn matches(&self) -> Vec<(usize, Match)> {
        match &self.models {
            Some(models) => fuzzy::filter(&self.query, models, |m| {
                format!("{} {}", m.id, m.display_name)
            }),
            None => Vec::new(),
        }
    }

    pub fn selected_model(&self) -> Option<&ModelInfo> {
        let models = self.models.as_ref()?;
        let (idx, _) = self.matches().into_iter().nth(self.selected)?;
        models.get(idx)
    }

    fn clamp(&mut self) {
        let n = self.matches().len();
        self.selected = self.selected.min(n.saturating_sub(1));
    }
}

pub enum Overlay {
    None,
    Models(ModelPicker),
    Tools {
        specs: Option<Vec<ToolSpec>>,
        scroll: usize,
    },
    Help {
        scroll: usize,
    },
    Approval(Approval),
    Login(LoginModal),
    Logout(LogoutModal),
}

/// Something the backend must do. The event loop turns these into `UiCommand`s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Effect {
    Submit(String),
    Cancel,
    SetModel(String),
    Clear,
    RequestModels,
    RequestTools,
    /// Ask the backend for the credential status (`req` identifies the reply).
    AuthStatus {
        req: u64,
    },
    SaveApiKey {
        req: u64,
        provider: String,
        key: Secret,
    },
    BeginOAuth {
        req: u64,
        provider: String,
    },
    CompleteOAuth {
        req: u64,
        provider: String,
        start: OAuthStart,
        pasted: Secret,
    },
    Logout {
        req: u64,
        provider: String,
    },
    Quit,
}

/// Layout facts reported back by the renderer each frame.
#[derive(Default)]
pub struct ViewInfo {
    /// Wrapped transcript height in lines.
    pub total_lines: usize,
    pub viewport_h: usize,
    /// Screen row of each visible collapsible header, for mouse clicks.
    pub hits: Vec<(u16, EntryId)>,
}

pub struct AppState {
    pub entries: Vec<Entry>,
    next_id: EntryId,
    pub model: String,
    pub session_id: String,
    pub dir_label: String,
    pub branch: Option<String>,
    /// Cumulative over the session.
    pub usage: Usage,
    pub busy: bool,
    /// Absolute index of the first visible transcript line; `None` follows the tail.
    pub scroll_top: Option<usize>,
    pub selected: Option<EntryId>,
    /// Set when selection changed and the renderer should scroll it into view.
    pub reveal: bool,
    pub composer: Composer,
    pub overlay: Overlay,
    pub popup_selected: usize,
    pub quit_armed: Option<Instant>,
    pub hint: Option<(String, Instant)>,
    pub should_quit: bool,
    pub view: ViewInfo,
    assistant_open: bool,
    thinking_open: bool,
    /// After `/clear` mid-run, drop the old run's events until it ends.
    discard_until_finished: bool,
    approvals: VecDeque<Approval>,
    /// Credential status of every known provider.
    pub auth: Vec<AuthEntry>,
    /// Provider serving this session; drives the status-bar badge.
    pub auth_provider: String,
    auth_ids: ReqIds,
}

impl AppState {
    pub fn new(config: &TuiConfig) -> Self {
        let mut state = Self {
            entries: Vec::new(),
            next_id: 1,
            model: config.model.clone(),
            session_id: config.session_id.clone(),
            dir_label: status::dir_label(&config.cwd),
            branch: status::git_branch(&config.cwd),
            usage: Usage::default(),
            busy: false,
            scroll_top: None,
            selected: None,
            reveal: false,
            composer: Composer::default(),
            overlay: Overlay::None,
            popup_selected: 0,
            quit_armed: None,
            hint: None,
            should_quit: false,
            view: ViewInfo::default(),
            assistant_open: false,
            thinking_open: false,
            discard_until_finished: false,
            approvals: VecDeque::new(),
            auth: config.auth.clone(),
            auth_provider: config.auth_provider.clone(),
            auth_ids: ReqIds::default(),
        };
        state.load_history(&config.history);
        if state.auth_badge() == "no-auth" {
            state.push_notice(NOT_SIGNED_IN, false);
        }
        state
    }

    // ---- transcript -------------------------------------------------------

    fn push(&mut self, kind: Kind) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        self.entries.push(Entry { id, rev: 0, kind });
        self.entries.len() - 1
    }

    fn close_streams(&mut self) {
        self.assistant_open = false;
        self.thinking_open = false;
    }

    pub fn push_notice(&mut self, text: impl Into<String>, error: bool) {
        self.close_streams();
        self.push(Kind::Notice {
            text: text.into(),
            error,
        });
    }

    fn push_user(&mut self, text: String) {
        self.close_streams();
        self.push(Kind::User(text));
        self.scroll_top = None;
        self.selected = None;
    }

    /// Rebuild the transcript from stored messages (`--resume`).
    pub fn load_history(&mut self, messages: &[Message]) {
        let mut tools: HashMap<String, usize> = HashMap::new();
        for message in messages {
            match message.role {
                Role::System => {}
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
                                self.push(Kind::Thinking {
                                    text: thinking.clone(),
                                    expanded: false,
                                });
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
                                    expanded: false,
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
                        } = block
                            && let Some(&idx) = tools.get(tool_use_id)
                            && let Kind::Tool(t) = &mut self.entries[idx].kind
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
        self.close_streams();
    }

    /// Reduce one agent event into the state.
    pub fn apply(&mut self, event: AgentEvent) {
        if self.discard_until_finished {
            if matches!(event, AgentEvent::RunFinished) {
                self.discard_until_finished = false;
            }
            // A pending approval's responder is dropped, which denies it.
            return;
        }
        match event {
            AgentEvent::TurnStarted { .. } => self.busy = true,
            AgentEvent::TokenDelta(text) => {
                self.busy = true;
                self.thinking_open = false;
                if self.assistant_open
                    && let Some(Entry {
                        kind: Kind::Assistant(buf),
                        rev,
                        ..
                    }) = self.entries.last_mut()
                {
                    buf.push_str(&text);
                    *rev += 1;
                } else {
                    self.push(Kind::Assistant(text));
                    self.assistant_open = true;
                }
            }
            AgentEvent::ThinkingDelta(text) => {
                self.busy = true;
                self.assistant_open = false;
                if self.thinking_open
                    && let Some(Entry {
                        kind: Kind::Thinking { text: buf, .. },
                        rev,
                        ..
                    }) = self.entries.last_mut()
                {
                    buf.push_str(&text);
                    *rev += 1;
                } else {
                    self.push(Kind::Thinking {
                        text,
                        expanded: false,
                    });
                    self.thinking_open = true;
                }
            }
            AgentEvent::ToolCallStarted { id, name, input } => {
                self.close_streams();
                self.push(Kind::Tool(ToolEntry {
                    call_id: id,
                    name,
                    input,
                    status: ToolStatus::Running,
                    output: None,
                    started: Instant::now(),
                    took: None,
                    expanded: false,
                }));
            }
            AgentEvent::ToolCallFinished {
                id,
                output,
                is_error,
            } => {
                if let Some(entry) = self
                    .entries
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
            AgentEvent::ApprovalRequired {
                id,
                action,
                responder,
            } => {
                self.approvals.push_back(Approval {
                    id,
                    action,
                    responder: Some(responder),
                });
                self.show_next_approval();
            }
            AgentEvent::TurnCompleted { usage } => self.usage.add(&usage),
            AgentEvent::Error(message) => {
                let cancelled = message == "cancelled";
                self.push_notice(message, !cancelled);
            }
            AgentEvent::RunFinished => {
                self.busy = false;
                self.close_streams();
                // Calls skipped by a cancellation never get a Finished event.
                for entry in &mut self.entries {
                    if let Kind::Tool(t) = &mut entry.kind
                        && t.status == ToolStatus::Running
                    {
                        t.status = ToolStatus::Error;
                        t.output.get_or_insert_with(|| "(not run)".to_string());
                        entry.rev += 1;
                    }
                }
            }
        }
    }

    fn show_next_approval(&mut self) {
        if matches!(self.overlay, Overlay::Approval(_)) {
            return;
        }
        if let Some(a) = self.approvals.pop_front() {
            self.overlay = Overlay::Approval(a);
        }
    }

    // ---- expand / select / scroll ---------------------------------------

    pub fn is_collapsible(entry: &Entry) -> bool {
        matches!(entry.kind, Kind::Tool(_) | Kind::Thinking { .. })
    }

    /// Flip a block between collapsed and expanded. Expanding selects it and
    /// asks the renderer to bring its header into view (it may be taller than
    /// the screen).
    pub fn toggle(&mut self, id: EntryId) {
        let Some(entry) = self.entries.iter_mut().find(|e| e.id == id) else {
            return;
        };
        let expanded = match &mut entry.kind {
            Kind::Tool(t) => {
                t.expanded = !t.expanded;
                t.expanded
            }
            Kind::Thinking { expanded, .. } => {
                *expanded = !*expanded;
                *expanded
            }
            _ => return,
        };
        entry.rev += 1;
        if expanded {
            self.selected = Some(id);
            self.reveal = true;
        }
    }

    /// Toggle the selected block, or the most recent tool call if none is selected.
    fn toggle_selected_or_latest(&mut self) {
        let target = self.selected.or_else(|| {
            self.entries
                .iter()
                .rev()
                .find(|e| matches!(e.kind, Kind::Tool(_)))
                .map(|e| e.id)
        });
        if let Some(id) = target {
            self.toggle(id);
        }
    }

    fn select_step(&mut self, forward: bool) {
        let ids: Vec<EntryId> = self
            .entries
            .iter()
            .filter(|e| Self::is_collapsible(e))
            .map(|e| e.id)
            .collect();
        if ids.is_empty() {
            return;
        }
        let pos = self.selected.and_then(|s| ids.iter().position(|&i| i == s));
        let next = match (pos, forward) {
            (None, _) => ids.len() - 1,
            (Some(p), true) => (p + 1) % ids.len(),
            (Some(p), false) => (p + ids.len() - 1) % ids.len(),
        };
        self.selected = Some(ids[next]);
        self.reveal = true;
    }

    pub fn scroll_by(&mut self, delta: isize) {
        let max_top = self.view.total_lines.saturating_sub(self.view.viewport_h);
        let current = self.scroll_top.unwrap_or(max_top) as isize;
        let new = (current + delta).clamp(0, max_top as isize) as usize;
        self.scroll_top = if new >= max_top { None } else { Some(new) };
    }

    fn page(&self) -> isize {
        self.view.viewport_h.saturating_sub(1).max(1) as isize
    }

    // ---- ticking ----------------------------------------------------------

    /// Anything on screen that animates (spinners).
    pub fn is_animating(&self) -> bool {
        self.busy
            || self
                .entries
                .iter()
                .any(|e| matches!(&e.kind, Kind::Tool(t) if t.status == ToolStatus::Running))
    }

    /// Expire timed hints; returns whether the screen changed.
    pub fn tick(&mut self, now: Instant) -> bool {
        let mut changed = false;
        if self
            .quit_armed
            .is_some_and(|t| now.duration_since(t) >= QUIT_WINDOW)
        {
            self.quit_armed = None;
        }
        if self
            .hint
            .as_ref()
            .is_some_and(|(_, t)| now.duration_since(*t) >= HINT_TTL)
        {
            self.hint = None;
            changed = true;
        }
        changed
    }

    fn set_hint(&mut self, text: impl Into<String>) {
        self.hint = Some((text.into(), Instant::now()));
    }

    // ---- replies from the backend ----------------------------------------

    pub fn models_loaded(&mut self, result: Result<Vec<ModelInfo>, String>) {
        let Overlay::Models(picker) = &mut self.overlay else {
            return;
        };
        match result {
            Ok(models) => {
                // Start on the active model when nothing is typed.
                picker.selected = if picker.query.is_empty() {
                    models
                        .iter()
                        .position(|m| m.id == picker.current)
                        .unwrap_or(0)
                } else {
                    0
                };
                picker.models = Some(models);
                picker.clamp();
            }
            Err(e) => picker.error = Some(e),
        }
    }

    pub fn tools_loaded(&mut self, specs: Vec<ToolSpec>) {
        if let Overlay::Tools { specs: slot, .. } = &mut self.overlay {
            *slot = Some(specs);
        }
    }

    pub fn session_cleared(&mut self, session_id: String) {
        self.session_id = session_id;
    }

    /// Badge of the active provider's credential: `oauth`, `api-key`, `env`
    /// or `no-auth` (also when the provider has no entry).
    pub fn auth_badge(&self) -> &'static str {
        self.auth
            .iter()
            .find(|e| e.provider == self.auth_provider)
            .map_or("no-auth", AuthEntry::badge)
    }

    /// Feed a backend reply to the open `/login` or `/logout` modal. Replies
    /// for requests that are no longer awaited are dropped.
    pub fn auth_reply(&mut self, req: u64, reply: AuthReply) {
        let done = match &mut self.overlay {
            Overlay::Login(modal) => modal.reply(req, reply),
            Overlay::Logout(modal) => modal.reply(req, reply, &self.auth),
            _ => None,
        };
        if let Some(AuthDone { entries, notice }) = done {
            self.auth = entries;
            self.overlay = Overlay::None;
            self.push_notice(notice, false);
        }
    }

    // ---- input ------------------------------------------------------------

    /// Command names being typed, when the composer holds only `/word`.
    pub fn popup(&self) -> Option<Vec<(&'static CommandSpec, Match)>> {
        let text = self.composer.text();
        let word = text.strip_prefix('/')?;
        if word.starts_with('/') || word.contains(char::is_whitespace) {
            return None;
        }
        let items = commands::suggestions(word);
        (!items.is_empty()).then_some(items)
    }

    pub fn handle_paste(&mut self, text: &str) {
        if matches!(self.overlay, Overlay::None) {
            self.composer.insert_str(text);
            self.popup_selected = 0;
        } else if let Overlay::Models(p) = &mut self.overlay {
            p.query.push_str(&text.replace(['\r', '\n'], " "));
            p.selected = 0;
        } else if let Overlay::Login(m) = &mut self.overlay {
            m.paste(text);
        }
    }

    pub fn handle_mouse(&mut self, ev: MouseEvent) -> Vec<Effect> {
        if !matches!(self.overlay, Overlay::None) {
            return Vec::new();
        }
        match ev.kind {
            MouseEventKind::ScrollUp => self.scroll_by(-WHEEL_LINES),
            MouseEventKind::ScrollDown => self.scroll_by(WHEEL_LINES),
            MouseEventKind::Down(MouseButton::Left) => {
                if let Some(&(_, id)) = self.view.hits.iter().find(|(row, _)| *row == ev.row) {
                    self.selected = Some(id);
                    self.toggle(id);
                }
            }
            _ => {}
        }
        Vec::new()
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        if ctrl && key.code == KeyCode::Char('c') {
            return self.ctrl_c();
        }
        // Any other key cancels a pending "press Ctrl+C again".
        self.quit_armed = None;

        if !matches!(self.overlay, Overlay::None) {
            return self.overlay_key(key);
        }
        self.main_key(key)
    }

    fn ctrl_c(&mut self) -> Vec<Effect> {
        let now = Instant::now();
        if let Overlay::Approval(_) = self.overlay {
            self.answer_approval(false);
        }
        let armed = self
            .quit_armed
            .is_some_and(|t| now.duration_since(t) < QUIT_WINDOW);
        if armed {
            self.should_quit = true;
            let mut effects = Vec::new();
            if self.busy {
                effects.push(Effect::Cancel);
            }
            effects.push(Effect::Quit);
            return effects;
        }
        self.quit_armed = Some(now);
        self.overlay = Overlay::None;
        if self.busy {
            self.set_hint("Cancelling… press Ctrl+C again to quit");
            vec![Effect::Cancel]
        } else {
            self.set_hint("Press Ctrl+C again to quit");
            Vec::new()
        }
    }

    fn main_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        let popup = self.popup();

        match key.code {
            KeyCode::Esc => {
                if popup.is_some() {
                    self.composer.clear();
                    Vec::new()
                } else if self.busy {
                    self.set_hint("Cancelling…");
                    vec![Effect::Cancel]
                } else {
                    self.selected = None;
                    Vec::new()
                }
            }
            KeyCode::Char('o') if ctrl => {
                self.toggle_selected_or_latest();
                Vec::new()
            }
            KeyCode::Enter if alt || shift => {
                self.composer.newline();
                Vec::new()
            }
            KeyCode::Enter => {
                if let Some(items) = &popup {
                    let idx = self.popup_selected.min(items.len() - 1);
                    let name = items[idx].0.name;
                    self.composer.take();
                    self.popup_selected = 0;
                    return self.run_command(match name {
                        "model" => Command::Model {
                            query: String::new(),
                        },
                        "clear" => Command::Clear,
                        "tools" => Command::Tools,
                        "login" => Command::Login,
                        "logout" => Command::Logout,
                        "help" => Command::Help,
                        _ => Command::Quit,
                    });
                }
                if self.composer.is_empty() {
                    if let Some(id) = self.selected {
                        self.toggle(id);
                    }
                    return Vec::new();
                }
                self.submit()
            }
            KeyCode::Tab => {
                if let Some(items) = &popup {
                    let idx = self.popup_selected.min(items.len() - 1);
                    let completed = format!("/{} ", items[idx].0.name);
                    self.composer.set_text(&completed);
                    self.popup_selected = 0;
                } else if self.composer.is_empty() {
                    self.select_step(true);
                }
                Vec::new()
            }
            KeyCode::BackTab => {
                if self.composer.is_empty() {
                    self.select_step(false);
                }
                Vec::new()
            }
            KeyCode::Up => {
                if let Some(items) = &popup {
                    let n = items.len();
                    self.popup_selected = (self.popup_selected + n - 1) % n;
                } else if !self.composer.up() {
                    self.composer.history_prev();
                }
                Vec::new()
            }
            KeyCode::Down => {
                if let Some(items) = &popup {
                    self.popup_selected = (self.popup_selected + 1) % items.len();
                } else if !self.composer.down() {
                    self.composer.history_next();
                }
                Vec::new()
            }
            KeyCode::PageUp => {
                self.scroll_by(-self.page());
                Vec::new()
            }
            KeyCode::PageDown => {
                self.scroll_by(self.page());
                Vec::new()
            }
            KeyCode::End if ctrl => {
                self.scroll_top = None;
                Vec::new()
            }
            KeyCode::Home if ctrl => {
                self.scroll_top = Some(0);
                Vec::new()
            }
            KeyCode::Left if ctrl || alt => {
                self.composer.word_left();
                Vec::new()
            }
            KeyCode::Right if ctrl || alt => {
                self.composer.word_right();
                Vec::new()
            }
            KeyCode::Left => {
                self.composer.left();
                Vec::new()
            }
            KeyCode::Right => {
                self.composer.right();
                Vec::new()
            }
            KeyCode::Home => {
                self.composer.home();
                Vec::new()
            }
            KeyCode::End => {
                self.composer.end();
                Vec::new()
            }
            KeyCode::Backspace => {
                self.composer.backspace();
                self.popup_selected = 0;
                Vec::new()
            }
            KeyCode::Delete => {
                self.composer.delete();
                self.popup_selected = 0;
                Vec::new()
            }
            KeyCode::Char(c) if ctrl => {
                match c {
                    'a' => self.composer.home(),
                    'e' => self.composer.end(),
                    'w' => self.composer.delete_word_back(),
                    'u' => self.composer.kill_to_line_start(),
                    'k' => self.composer.kill_to_line_end(),
                    'j' => self.composer.newline(),
                    _ => {}
                }
                self.popup_selected = 0;
                Vec::new()
            }
            KeyCode::Char('b') if alt => {
                self.composer.word_left();
                Vec::new()
            }
            KeyCode::Char('f') if alt => {
                self.composer.word_right();
                Vec::new()
            }
            KeyCode::Char(c) if !alt => {
                self.composer.insert_char(c);
                self.popup_selected = 0;
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    fn submit(&mut self) -> Vec<Effect> {
        let text = self.composer.text().to_string();
        match commands::parse(&text) {
            Input::Message(m) if m.trim().is_empty() => Vec::new(),
            Input::Message(m) => {
                if self.busy {
                    self.set_hint("A turn is in progress. Esc cancels it.");
                    return Vec::new();
                }
                self.composer.take();
                self.push_user(m.clone());
                self.busy = true;
                vec![Effect::Submit(m)]
            }
            Input::Command(c) => {
                self.composer.take();
                self.run_command(c)
            }
            Input::Unknown(name) => {
                self.composer.take();
                self.push_notice(format!("Unknown command /{name}. Try /help."), true);
                Vec::new()
            }
        }
    }

    fn run_command(&mut self, command: Command) -> Vec<Effect> {
        match command {
            Command::Model { query } => {
                self.overlay = Overlay::Models(ModelPicker::new(&self.model, &query));
                vec![Effect::RequestModels]
            }
            Command::Clear => {
                self.entries.clear();
                self.selected = None;
                self.scroll_top = None;
                self.usage = Usage::default();
                self.close_streams();
                if self.busy {
                    self.busy = false;
                    self.discard_until_finished = true;
                }
                vec![Effect::Clear]
            }
            Command::Tools => {
                self.overlay = Overlay::Tools {
                    specs: None,
                    scroll: 0,
                };
                vec![Effect::RequestTools]
            }
            Command::Login => {
                self.overlay = Overlay::Login(LoginModal::new());
                Vec::new()
            }
            Command::Logout => {
                let (modal, effect) = LogoutModal::open(&mut self.auth_ids);
                self.overlay = Overlay::Logout(modal);
                vec![effect]
            }
            Command::Help => {
                self.overlay = Overlay::Help { scroll: 0 };
                Vec::new()
            }
            Command::Quit => {
                self.should_quit = true;
                let mut effects = Vec::new();
                if self.busy {
                    effects.push(Effect::Cancel);
                }
                effects.push(Effect::Quit);
                effects
            }
        }
    }

    fn answer_approval(&mut self, allow: bool) {
        if let Overlay::Approval(a) = &mut self.overlay {
            if let Some(tx) = a.responder.take() {
                let _ = tx.send(allow);
            }
            self.overlay = Overlay::None;
        }
        self.show_next_approval();
    }

    fn overlay_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let page = self.page().unsigned_abs();
        match &mut self.overlay {
            Overlay::None => Vec::new(),
            Overlay::Approval(_) => {
                match key.code {
                    KeyCode::Char('y' | 'Y') | KeyCode::Enter => self.answer_approval(true),
                    KeyCode::Char('n' | 'N') | KeyCode::Esc => self.answer_approval(false),
                    _ => {}
                }
                Vec::new()
            }
            Overlay::Help { scroll } | Overlay::Tools { scroll, .. } => {
                match key.code {
                    KeyCode::Esc | KeyCode::Enter | KeyCode::Char('q') => {
                        self.overlay = Overlay::None;
                    }
                    KeyCode::Up | KeyCode::Char('k') => *scroll = scroll.saturating_sub(1),
                    KeyCode::Down | KeyCode::Char('j') => *scroll += 1,
                    KeyCode::PageUp => *scroll = scroll.saturating_sub(page),
                    KeyCode::PageDown => *scroll += page,
                    _ => {}
                }
                Vec::new()
            }
            Overlay::Models(picker) => match key.code {
                KeyCode::Esc => {
                    self.overlay = Overlay::None;
                    Vec::new()
                }
                KeyCode::Enter => {
                    let Some(model) = picker.selected_model().map(|m| m.id.clone()) else {
                        return Vec::new();
                    };
                    self.overlay = Overlay::None;
                    self.model = model.clone();
                    self.push_notice(format!("Model set to {model}"), false);
                    vec![Effect::SetModel(model)]
                }
                KeyCode::Up => {
                    let n = picker.matches().len().max(1);
                    picker.selected = (picker.selected + n - 1) % n;
                    Vec::new()
                }
                KeyCode::Down => {
                    let n = picker.matches().len().max(1);
                    picker.selected = (picker.selected + 1) % n;
                    Vec::new()
                }
                KeyCode::PageUp => {
                    picker.selected = picker.selected.saturating_sub(page);
                    Vec::new()
                }
                KeyCode::PageDown => {
                    picker.selected += page;
                    picker.clamp();
                    Vec::new()
                }
                KeyCode::Home => {
                    picker.selected = 0;
                    Vec::new()
                }
                KeyCode::End => {
                    picker.selected = picker.matches().len().saturating_sub(1);
                    Vec::new()
                }
                KeyCode::Backspace => {
                    picker.query.pop();
                    picker.selected = 0;
                    Vec::new()
                }
                KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    picker.query.clear();
                    picker.selected = 0;
                    Vec::new()
                }
                KeyCode::Char(c)
                    if !key
                        .modifiers
                        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
                {
                    picker.query.push(c);
                    picker.selected = 0;
                    Vec::new()
                }
                _ => Vec::new(),
            },
            Overlay::Login(modal) => match modal.key(key, &mut self.auth_ids) {
                ModalKey::Stay => Vec::new(),
                ModalKey::Close => {
                    self.overlay = Overlay::None;
                    Vec::new()
                }
                ModalKey::Send(effect) => vec![effect],
            },
            Overlay::Logout(modal) => match modal.key(key, &mut self.auth_ids) {
                ModalKey::Stay => Vec::new(),
                ModalKey::Close => {
                    self.overlay = Overlay::None;
                    Vec::new()
                }
                ModalKey::Send(effect) => vec![effect],
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AuthSource, CredentialKind};
    use std::path::PathBuf;

    fn state() -> AppState {
        AppState::new(&TuiConfig {
            model: "claude-sonnet-5-5".into(),
            session_id: "sess-1".into(),
            cwd: PathBuf::from("/work/mot"),
            history: Vec::new(),
            auth: vec![AuthEntry {
                provider: "anthropic".into(),
                source: AuthSource::Keyring(CredentialKind::OAuth),
            }],
            auth_provider: "anthropic".into(),
        })
    }

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn ctrl(c: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL)
    }

    fn type_str(s: &mut AppState, text: &str) {
        for c in text.chars() {
            s.handle_key(key(KeyCode::Char(c)));
        }
    }

    fn started(id: &str, name: &str, input: Value) -> AgentEvent {
        AgentEvent::ToolCallStarted {
            id: id.into(),
            name: name.into(),
            input,
        }
    }

    fn finished(id: &str, output: &str, is_error: bool) -> AgentEvent {
        AgentEvent::ToolCallFinished {
            id: id.into(),
            output: output.into(),
            is_error,
        }
    }

    fn tool(s: &AppState, i: usize) -> &ToolEntry {
        match &s.entries[i].kind {
            Kind::Tool(t) => t,
            _ => panic!("entry {i} is not a tool"),
        }
    }

    fn model(id: &str, name: &str) -> ModelInfo {
        ModelInfo {
            id: id.into(),
            display_name: name.into(),
            provider: "anthropic".into(),
            context_window: Some(1_000_000),
            max_output_tokens: Some(128_000),
        }
    }

    // ---- reducer ----------------------------------------------------------

    #[test]
    fn token_deltas_accumulate_into_one_assistant_entry() {
        let mut s = state();
        s.apply(AgentEvent::TurnStarted { turn: 1 });
        for t in ["Hel", "lo ", "world"] {
            s.apply(AgentEvent::TokenDelta(t.into()));
        }
        assert_eq!(s.entries.len(), 1);
        assert!(matches!(&s.entries[0].kind, Kind::Assistant(t) if t == "Hello world"));
        assert!(s.busy);
        // Every delta changes the revision so render caches invalidate.
        assert_eq!(s.entries[0].rev, 2);
    }

    #[test]
    fn text_after_a_tool_call_starts_a_new_assistant_entry() {
        let mut s = state();
        s.apply(AgentEvent::TokenDelta("before".into()));
        s.apply(started("t1", "read", serde_json::json!({"path": "a"})));
        s.apply(finished("t1", "ok", false));
        s.apply(AgentEvent::TokenDelta("after".into()));
        assert_eq!(s.entries.len(), 3);
        assert!(matches!(&s.entries[2].kind, Kind::Assistant(t) if t == "after"));
    }

    #[test]
    fn thinking_streams_into_its_own_collapsed_entry() {
        let mut s = state();
        s.apply(AgentEvent::ThinkingDelta("hm".into()));
        s.apply(AgentEvent::ThinkingDelta("mm".into()));
        s.apply(AgentEvent::TokenDelta("answer".into()));
        assert_eq!(s.entries.len(), 2);
        assert!(
            matches!(&s.entries[0].kind, Kind::Thinking { text, expanded: false } if text == "hmmm")
        );
        assert!(matches!(&s.entries[1].kind, Kind::Assistant(_)));
        // Later thinking is a new block, not appended to the old one.
        s.apply(AgentEvent::ThinkingDelta("again".into()));
        assert_eq!(s.entries.len(), 3);
    }

    #[test]
    fn tool_call_lifecycle_running_then_ok_or_error() {
        let mut s = state();
        s.apply(started("a", "grep", serde_json::json!({"pattern": "x"})));
        s.apply(started(
            "b",
            "bash",
            serde_json::json!({"command": "false"}),
        ));
        assert_eq!(tool(&s, 0).status, ToolStatus::Running);
        assert!(tool(&s, 0).output.is_none() && tool(&s, 0).took.is_none());
        assert!(s.is_animating());

        // Finishing out of order matches by call id.
        s.apply(finished("b", "[exit code 1]", true));
        s.apply(finished("a", "src/a.rs:1:abcd | x", false));
        assert_eq!(tool(&s, 1).status, ToolStatus::Error);
        assert_eq!(tool(&s, 1).output.as_deref(), Some("[exit code 1]"));
        assert_eq!(tool(&s, 0).status, ToolStatus::Ok);
        assert!(tool(&s, 0).took.is_some());
        s.apply(AgentEvent::RunFinished);
        assert!(!s.is_animating());
    }

    #[test]
    fn run_finished_closes_calls_that_were_skipped_by_cancellation() {
        let mut s = state();
        s.apply(started(
            "a",
            "bash",
            serde_json::json!({"command": "sleep 9"}),
        ));
        s.apply(AgentEvent::Error("cancelled".into()));
        s.apply(AgentEvent::RunFinished);
        assert!(!s.busy);
        assert_eq!(tool(&s, 0).status, ToolStatus::Error);
        assert_eq!(tool(&s, 0).output.as_deref(), Some("(not run)"));
        // Cancellation is informational, real failures are errors.
        assert!(matches!(
            &s.entries[1].kind,
            Kind::Notice { error: false, .. }
        ));
        s.apply(AgentEvent::Error("API error 500".into()));
        assert!(matches!(
            &s.entries[2].kind,
            Kind::Notice { error: true, .. }
        ));
    }

    #[test]
    fn usage_accumulates_across_turns() {
        let mut s = state();
        for (i, o) in [(10, 2), (20, 3)] {
            s.apply(AgentEvent::TurnCompleted {
                usage: Usage {
                    input_tokens: i,
                    output_tokens: o,
                    ..Default::default()
                },
            });
        }
        assert_eq!((s.usage.input_tokens, s.usage.output_tokens), (30, 5));
    }

    #[test]
    fn approval_requests_are_answered_through_the_responder() {
        let mut s = state();
        let (tx, mut rx) = oneshot::channel();
        s.apply(AgentEvent::ApprovalRequired {
            id: "c".into(),
            action: "rm -rf build".into(),
            responder: tx,
        });
        assert!(matches!(&s.overlay, Overlay::Approval(a) if a.action == "rm -rf build"));
        s.handle_key(key(KeyCode::Char('y')));
        assert_eq!(rx.try_recv(), Ok(true));
        assert!(matches!(s.overlay, Overlay::None));

        let (tx, mut rx) = oneshot::channel();
        s.apply(AgentEvent::ApprovalRequired {
            id: "d".into(),
            action: "x".into(),
            responder: tx,
        });
        s.handle_key(key(KeyCode::Esc));
        assert_eq!(rx.try_recv(), Ok(false));
    }

    #[test]
    fn history_rebuilds_the_transcript_with_tool_results() {
        let history = vec![
            Message::user("find foo"),
            Message::assistant(vec![
                ContentBlock::Thinking {
                    thinking: "plan".into(),
                    signature: Some("s".into()),
                },
                ContentBlock::Text {
                    text: "Searching.".into(),
                },
                ContentBlock::ToolUse {
                    id: "t1".into(),
                    name: "grep".into(),
                    input: serde_json::json!({"pattern": "foo"}),
                },
            ]),
            Message::new(
                Role::Tool,
                vec![ContentBlock::ToolResult {
                    tool_use_id: "t1".into(),
                    output: "a.rs:1:abcd | foo".into(),
                    is_error: false,
                }],
            ),
            Message::assistant(vec![ContentBlock::Text {
                text: "Found.".into(),
            }]),
        ];
        let s = AppState::new(&TuiConfig {
            model: "m".into(),
            session_id: "s".into(),
            cwd: PathBuf::from("/x"),
            history,
            auth: vec![AuthEntry {
                provider: "anthropic".into(),
                source: AuthSource::Keyring(CredentialKind::OAuth),
            }],
            auth_provider: "anthropic".into(),
        });
        let kinds: Vec<&str> = s
            .entries
            .iter()
            .map(|e| match &e.kind {
                Kind::User(_) => "user",
                Kind::Assistant(_) => "assistant",
                Kind::Thinking { .. } => "thinking",
                Kind::Tool(_) => "tool",
                Kind::Notice { .. } => "notice",
            })
            .collect();
        assert_eq!(
            kinds,
            ["user", "thinking", "assistant", "tool", "assistant"]
        );
        assert_eq!(tool(&s, 3).status, ToolStatus::Ok);
        assert_eq!(tool(&s, 3).output.as_deref(), Some("a.rs:1:abcd | foo"));
    }

    // ---- collapse / select ------------------------------------------------

    #[test]
    fn toggle_expands_and_collapses_and_bumps_the_revision() {
        let mut s = state();
        s.apply(started("a", "read", serde_json::json!({"path": "x"})));
        let (id, rev0) = (s.entries[0].id, s.entries[0].rev);
        s.toggle(id);
        assert!(tool(&s, 0).expanded);
        assert!(s.entries[0].rev > rev0);
        s.toggle(id);
        assert!(!tool(&s, 0).expanded);
        // Non-collapsible entries ignore the request.
        s.apply(AgentEvent::TokenDelta("t".into()));
        let rev = s.entries[1].rev;
        let id = s.entries[1].id;
        s.toggle(id);
        assert_eq!(s.entries[1].rev, rev);
    }

    #[test]
    fn ctrl_o_toggles_the_selected_block_or_else_the_latest_tool() {
        let mut s = state();
        s.apply(started("a", "read", serde_json::json!({})));
        s.apply(started("b", "grep", serde_json::json!({})));
        s.handle_key(ctrl('o'));
        assert!(!tool(&s, 0).expanded && tool(&s, 1).expanded, "latest tool");

        s.selected = Some(s.entries[0].id);
        s.handle_key(ctrl('o'));
        assert!(tool(&s, 0).expanded, "selected block");
    }

    #[test]
    fn a_new_turn_clears_the_selection_so_ctrl_o_targets_the_newest_tool() {
        let mut s = state();
        s.apply(started("old", "read", serde_json::json!({})));
        s.apply(AgentEvent::RunFinished);
        s.handle_key(ctrl('o')); // expands and selects the old block
        assert!(s.selected.is_some());

        type_str(&mut s, "next question");
        s.handle_key(key(KeyCode::Enter));
        assert_eq!(s.selected, None);
        s.apply(started("new", "grep", serde_json::json!({})));
        s.handle_key(ctrl('o'));
        assert!(tool(&s, 2).expanded, "the newest tool is the target now");
    }

    #[test]
    fn tab_cycles_selection_and_enter_toggles_it_when_the_composer_is_empty() {
        let mut s = state();
        s.apply(started("a", "read", serde_json::json!({})));
        s.apply(AgentEvent::TokenDelta("text".into()));
        s.apply(started("b", "grep", serde_json::json!({})));
        let (a, b) = (s.entries[0].id, s.entries[2].id);
        s.apply(AgentEvent::RunFinished); // idle, so Esc clears the selection instead of cancelling

        s.handle_key(key(KeyCode::Tab));
        assert_eq!(s.selected, Some(b), "starts at the most recent block");
        s.handle_key(key(KeyCode::Tab));
        assert_eq!(
            s.selected,
            Some(a),
            "wraps, skipping non-collapsible entries"
        );
        s.handle_key(key(KeyCode::BackTab));
        assert_eq!(s.selected, Some(b));

        s.handle_key(key(KeyCode::Enter));
        assert!(tool(&s, 2).expanded);
        s.handle_key(key(KeyCode::Esc));
        assert_eq!(s.selected, None);
    }

    #[test]
    fn clicking_a_header_row_selects_and_toggles_it() {
        let mut s = state();
        s.apply(started("a", "read", serde_json::json!({})));
        let id = s.entries[0].id;
        s.view.hits = vec![(7, id)];
        let click = |row| MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: 3,
            row,
            modifiers: KeyModifiers::NONE,
        };
        s.handle_mouse(click(6));
        assert!(!tool(&s, 0).expanded, "a miss does nothing");
        s.handle_mouse(click(7));
        assert!(tool(&s, 0).expanded);
        assert_eq!(s.selected, Some(id));
    }

    #[test]
    fn scrolling_pins_the_view_and_returns_to_following_at_the_bottom() {
        let mut s = state();
        s.view.total_lines = 100;
        s.view.viewport_h = 20;
        assert_eq!(s.scroll_top, None);
        s.scroll_by(-5);
        assert_eq!(s.scroll_top, Some(75));
        s.scroll_by(-1000);
        assert_eq!(s.scroll_top, Some(0));
        s.scroll_by(1000);
        assert_eq!(
            s.scroll_top, None,
            "reaching the end re-attaches to the tail"
        );

        s.handle_key(key(KeyCode::PageUp));
        assert_eq!(s.scroll_top, Some(61));
        s.handle_key(KeyEvent::new(KeyCode::End, KeyModifiers::CONTROL));
        assert_eq!(s.scroll_top, None);
    }

    // ---- composer / commands ---------------------------------------------

    #[test]
    fn enter_submits_and_shift_or_alt_enter_inserts_a_newline() {
        let mut s = state();
        type_str(&mut s, "line one");
        s.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT));
        type_str(&mut s, "line two");
        s.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT));
        type_str(&mut s, "three");
        assert_eq!(s.composer.text(), "line one\nline two\nthree");

        let effects = s.handle_key(key(KeyCode::Enter));
        assert_eq!(
            effects,
            [Effect::Submit("line one\nline two\nthree".into())]
        );
        assert!(s.composer.is_empty() && s.busy);
        assert!(matches!(&s.entries[0].kind, Kind::User(t) if t.starts_with("line one")));
    }

    #[test]
    fn submitting_while_busy_keeps_the_text_and_explains() {
        let mut s = state();
        s.busy = true;
        type_str(&mut s, "next");
        assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
        assert_eq!(s.composer.text(), "next");
        assert!(s.hint.is_some());
    }

    #[test]
    fn up_and_down_recall_history_only_at_the_first_and_last_line() {
        let mut s = state();
        type_str(&mut s, "first");
        s.handle_key(key(KeyCode::Enter));
        s.apply(AgentEvent::RunFinished);
        type_str(&mut s, "a");
        s.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT));
        type_str(&mut s, "b");

        // On the second (last) line Up moves within the text.
        s.handle_key(key(KeyCode::Up));
        assert_eq!(s.composer.text(), "a\nb");
        // Now on the first line: Up recalls history.
        s.handle_key(key(KeyCode::Up));
        assert_eq!(s.composer.text(), "first");
        s.handle_key(key(KeyCode::Down));
        assert_eq!(s.composer.text(), "a\nb", "draft restored");
    }

    #[test]
    fn typing_a_slash_opens_a_fuzzy_popup_that_closes_after_the_name() {
        let mut s = state();
        assert!(s.popup().is_none());
        type_str(&mut s, "/");
        assert_eq!(s.popup().unwrap().len(), 7);
        type_str(&mut s, "mo");
        let names: Vec<_> = s.popup().unwrap().iter().map(|(c, _)| c.name).collect();
        assert_eq!(names, ["model"]);
        type_str(&mut s, "zz");
        assert!(s.popup().is_none(), "no match, no popup");
        for _ in 0..2 {
            s.handle_key(key(KeyCode::Backspace));
        }
        type_str(&mut s, " arg");
        assert!(s.popup().is_none(), "arguments end the popup");

        let mut s = state();
        type_str(&mut s, "//literal");
        assert!(s.popup().is_none());
    }

    #[test]
    fn popup_navigation_tab_completion_and_enter_to_run() {
        let mut s = state();
        type_str(&mut s, "/");
        s.handle_key(key(KeyCode::Down));
        s.handle_key(key(KeyCode::Down));
        assert_eq!(s.popup_selected, 2);
        s.handle_key(key(KeyCode::Tab));
        assert_eq!(s.composer.text(), "/tools ");

        let mut s = state();
        type_str(&mut s, "/cl");
        let effects = s.handle_key(key(KeyCode::Enter));
        assert_eq!(effects, [Effect::Clear]);
        assert!(s.composer.is_empty());

        // Esc dismisses the popup by clearing the slash text.
        let mut s = state();
        type_str(&mut s, "/mo");
        s.handle_key(key(KeyCode::Esc));
        assert!(s.composer.is_empty());
    }

    #[test]
    fn clear_resets_transcript_and_usage_and_ignores_the_old_runs_events() {
        let mut s = state();
        s.apply(AgentEvent::TokenDelta("old".into()));
        s.apply(AgentEvent::TurnCompleted {
            usage: Usage {
                input_tokens: 5,
                output_tokens: 5,
                ..Default::default()
            },
        });
        s.busy = true;
        type_str(&mut s, "/clear");
        let effects = s.handle_key(key(KeyCode::Enter));
        assert_eq!(effects, [Effect::Clear]);
        assert!(s.entries.is_empty() && s.usage == Usage::default() && !s.busy);

        // The cancelled run's trailing events must not repopulate the screen.
        s.apply(AgentEvent::TokenDelta("late".into()));
        s.apply(AgentEvent::Error("cancelled".into()));
        s.apply(AgentEvent::RunFinished);
        assert!(s.entries.is_empty());
        // ...but the next run is shown normally.
        s.apply(AgentEvent::TokenDelta("new".into()));
        assert_eq!(s.entries.len(), 1);

        s.session_cleared("sess-2".into());
        assert_eq!(s.session_id, "sess-2");
    }

    #[test]
    fn unknown_commands_show_an_error_and_are_not_sent() {
        let mut s = state();
        type_str(&mut s, "/bogus");
        // Space closes the popup so Enter submits the line rather than picking.
        type_str(&mut s, " x");
        assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
        assert!(
            matches!(&s.entries[0].kind, Kind::Notice { text, error: true } if text.contains("/bogus"))
        );
        assert!(!s.busy);
    }

    #[test]
    fn tools_help_and_quit_commands() {
        let mut s = state();
        type_str(&mut s, "/tools ");
        assert_eq!(s.handle_key(key(KeyCode::Enter)), [Effect::RequestTools]);
        assert!(matches!(&s.overlay, Overlay::Tools { specs: None, .. }));
        s.tools_loaded(vec![ToolSpec {
            name: "read".into(),
            description: "d".into(),
            input_schema: serde_json::json!({}),
        }]);
        assert!(matches!(&s.overlay, Overlay::Tools { specs: Some(v), .. } if v.len() == 1));
        s.handle_key(key(KeyCode::Esc));
        assert!(matches!(s.overlay, Overlay::None));

        type_str(&mut s, "/help ");
        s.handle_key(key(KeyCode::Enter));
        assert!(matches!(s.overlay, Overlay::Help { .. }));
        s.handle_key(key(KeyCode::Esc));

        s.busy = true;
        type_str(&mut s, "/quit ");
        assert_eq!(
            s.handle_key(key(KeyCode::Enter)),
            [Effect::Cancel, Effect::Quit],
            "quitting mid-run cancels it first"
        );
        assert!(s.should_quit);
    }

    // ---- /login and /logout -------------------------------------------------

    fn auth_entry(provider: &str, source: AuthSource) -> AuthEntry {
        AuthEntry {
            provider: provider.into(),
            source,
        }
    }

    fn state_with_auth(auth: Vec<AuthEntry>) -> AppState {
        AppState::new(&TuiConfig {
            model: "claude-sonnet-5-5".into(),
            session_id: "sess-1".into(),
            cwd: PathBuf::from("/work/mot"),
            history: Vec::new(),
            auth,
            auth_provider: "anthropic".into(),
        })
    }

    fn last_notice(s: &AppState) -> (&str, bool) {
        match &s.entries.last().expect("an entry").kind {
            Kind::Notice { text, error } => (text.as_str(), *error),
            _ => panic!("last entry is not a notice"),
        }
    }

    #[test]
    fn startup_notice_only_when_the_active_provider_has_no_credential() {
        let s = state_with_auth(Vec::new());
        assert_eq!(s.auth_badge(), "no-auth");
        assert_eq!(
            last_notice(&s),
            ("Not signed in. Type /login to authenticate.", false)
        );

        let s = state_with_auth(vec![auth_entry("anthropic", AuthSource::None)]);
        assert_eq!(s.auth_badge(), "no-auth");
        assert_eq!(s.entries.len(), 1);

        // Another provider being signed in does not count.
        let s = state_with_auth(vec![auth_entry("my-gateway", AuthSource::Env)]);
        assert_eq!(s.auth_badge(), "no-auth");
        assert_eq!(s.entries.len(), 1);

        let s = state();
        assert_eq!(s.auth_badge(), "oauth");
        assert!(s.entries.is_empty());
    }

    #[test]
    fn login_command_walks_to_saving_an_api_key_and_updates_the_badge() {
        let mut s = state_with_auth(Vec::new());
        type_str(&mut s, "/login ");
        assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
        assert!(matches!(s.overlay, Overlay::Login(_)));

        s.handle_key(key(KeyCode::Enter)); // anthropic
        s.handle_key(key(KeyCode::Down)); // API Key
        s.handle_key(key(KeyCode::Enter));
        s.handle_paste("sk-live-123\n");
        let effects = s.handle_key(key(KeyCode::Enter));
        assert_eq!(
            effects,
            [Effect::SaveApiKey {
                req: 1,
                provider: "anthropic".into(),
                key: Secret::new("sk-live-123"),
            }]
        );
        assert_eq!(s.auth_badge(), "no-auth", "not signed in until the reply");
        assert!(matches!(s.overlay, Overlay::Login(_)));

        let entries = vec![auth_entry(
            "anthropic",
            AuthSource::Keyring(CredentialKind::ApiKey),
        )];
        s.auth_reply(1, AuthReply::Entries(Ok(entries)));
        assert!(matches!(s.overlay, Overlay::None));
        assert_eq!(s.auth_badge(), "api-key");
        let (text, error) = last_notice(&s);
        assert_eq!(text, "Saved API key for anthropic (api-key).");
        assert!(!error);
        assert!(!text.contains("sk-live"));
    }

    #[test]
    fn login_errors_keep_the_modal_open_and_stale_replies_are_ignored() {
        let mut s = state_with_auth(Vec::new());
        type_str(&mut s, "/login ");
        s.handle_key(key(KeyCode::Enter));
        s.handle_key(key(KeyCode::Down)); // Custom provider…
        s.handle_key(key(KeyCode::Enter));
        type_str(&mut s, "my-gateway");
        s.handle_key(key(KeyCode::Enter)); // API key step
        type_str(&mut s, "k");
        s.handle_key(key(KeyCode::Enter)); // req 1
        s.auth_reply(1, AuthReply::Entries(Err("keyring locked".into())));
        let Overlay::Login(m) = &s.overlay else {
            panic!("modal stays open on error");
        };
        assert_eq!(m.error.as_deref(), Some("keyring locked"));
        assert_eq!(s.auth_badge(), "no-auth");

        // Abandon mid-request, then open a new flow: the old reply is ignored.
        type_str(&mut s, "k");
        s.handle_key(key(KeyCode::Enter)); // req 2
        s.handle_key(key(KeyCode::Esc));
        assert!(matches!(s.overlay, Overlay::None));
        s.auth_reply(2, AuthReply::Entries(Ok(Vec::new())));
        assert!(matches!(s.overlay, Overlay::None));
        assert!(
            s.entries.iter().all(
                |e| !matches!(&e.kind, Kind::Notice { text, .. } if text.starts_with("Saved"))
            )
        );

        type_str(&mut s, "/login ");
        s.handle_key(key(KeyCode::Enter));
        s.handle_key(key(KeyCode::Enter));
        s.handle_key(key(KeyCode::Enter)); // BeginOAuth, req 3
        s.auth_reply(
            2,
            AuthReply::Oauth(Ok(OAuthStart {
                auth_url: "u".into(),
                verifier: "v".into(),
                state: "s".into(),
            })),
        );
        let Overlay::Login(m) = &s.overlay else {
            panic!("still open");
        };
        assert!(matches!(m.step, crate::login::LoginStep::Starting));
    }

    #[test]
    fn logout_command_lists_requests_status_and_removes_the_credential() {
        let anthropic = auth_entry("anthropic", AuthSource::Keyring(CredentialKind::OAuth));
        let mut s = state_with_auth(vec![anthropic.clone()]);
        assert_eq!(s.auth_badge(), "oauth");
        type_str(&mut s, "/logout ");
        assert_eq!(
            s.handle_key(key(KeyCode::Enter)),
            [Effect::AuthStatus { req: 1 }]
        );
        assert!(matches!(s.overlay, Overlay::Logout(_)));
        s.auth_reply(1, AuthReply::Status(vec![anthropic]));
        let effects = s.handle_key(key(KeyCode::Enter));
        assert_eq!(
            effects,
            [Effect::Logout {
                req: 2,
                provider: "anthropic".into()
            }]
        );
        s.auth_reply(
            2,
            AuthReply::Entries(Ok(vec![auth_entry("anthropic", AuthSource::None)])),
        );
        assert!(matches!(s.overlay, Overlay::None));
        assert_eq!(s.auth_badge(), "no-auth");
        assert_eq!(last_notice(&s), ("Signed out of anthropic.", false));
    }

    #[test]
    fn logout_with_only_external_credentials_does_nothing() {
        let env = auth_entry("anthropic", AuthSource::Env);
        let mut s = state_with_auth(vec![env.clone()]);
        type_str(&mut s, "/logout ");
        s.handle_key(key(KeyCode::Enter));
        s.auth_reply(1, AuthReply::Status(vec![env]));
        assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
        assert!(matches!(s.overlay, Overlay::Logout(_)));
        assert_eq!(s.auth_badge(), "env");
        s.handle_key(key(KeyCode::Esc));
        assert!(matches!(s.overlay, Overlay::None));
    }

    // ---- Ctrl+C / Esc -----------------------------------------------------

    #[test]
    fn esc_and_ctrl_c_cancel_a_running_turn_without_quitting() {
        let mut s = state();
        s.busy = true;
        assert_eq!(s.handle_key(key(KeyCode::Esc)), [Effect::Cancel]);
        assert!(!s.should_quit);

        assert_eq!(s.handle_key(ctrl('c')), [Effect::Cancel]);
        assert!(!s.should_quit, "first Ctrl+C only cancels");
    }

    #[test]
    fn a_second_ctrl_c_quits_but_only_within_the_window() {
        let mut s = state();
        assert!(s.handle_key(ctrl('c')).is_empty());
        assert!(!s.should_quit && s.hint.is_some());
        assert_eq!(s.handle_key(ctrl('c')), [Effect::Quit]);
        assert!(s.should_quit);

        // Any other key disarms it.
        let mut s = state();
        s.handle_key(ctrl('c'));
        s.handle_key(key(KeyCode::Char('x')));
        s.handle_key(ctrl('c'));
        assert!(!s.should_quit);

        // And so does waiting too long.
        let mut s = state();
        s.handle_key(ctrl('c'));
        s.quit_armed = Some(Instant::now() - QUIT_WINDOW - Duration::from_millis(1));
        s.handle_key(ctrl('c'));
        assert!(!s.should_quit);
    }

    #[test]
    fn ctrl_c_during_a_run_then_again_cancels_and_quits() {
        let mut s = state();
        s.busy = true;
        assert_eq!(s.handle_key(ctrl('c')), [Effect::Cancel]);
        assert_eq!(s.handle_key(ctrl('c')), [Effect::Cancel, Effect::Quit]);
    }

    #[test]
    fn expired_hints_are_cleared_by_tick() {
        let mut s = state();
        s.set_hint("hello");
        assert!(!s.tick(Instant::now()));
        assert!(s.tick(Instant::now() + HINT_TTL + Duration::from_millis(1)));
        assert!(s.hint.is_none());
    }

    // ---- /model picker ----------------------------------------------------

    fn picker_state() -> AppState {
        let mut s = state();
        type_str(&mut s, "/model");
        let effects = s.handle_key(key(KeyCode::Enter));
        assert_eq!(effects, [Effect::RequestModels]);
        s.models_loaded(Ok(vec![
            model("claude-haiku-5-5", "Claude Haiku 5.5"),
            model("claude-sonnet-5-5", "Claude Sonnet 5.5"),
            model("claude-opus-5-5", "Claude Opus 5.5"),
        ]));
        s
    }

    fn picker(s: &AppState) -> &ModelPicker {
        match &s.overlay {
            Overlay::Models(p) => p,
            _ => panic!("model picker is not open"),
        }
    }

    #[test]
    fn picker_opens_loading_then_starts_on_the_current_model() {
        let mut s = state();
        type_str(&mut s, "/model ");
        s.handle_key(key(KeyCode::Enter));
        assert!(picker(&s).models.is_none(), "loading");
        s.models_loaded(Ok(vec![model("a", "A"), model("claude-sonnet-5-5", "S")]));
        assert_eq!(picker(&s).selected, 1);

        // A failed listing is shown instead of hanging on "loading".
        let mut s = state();
        type_str(&mut s, "/model ");
        s.handle_key(key(KeyCode::Enter));
        s.models_loaded(Err("offline".into()));
        assert_eq!(picker(&s).error.as_deref(), Some("offline"));
    }

    #[test]
    fn picker_fuzzy_filters_as_you_type_and_enter_switches_the_model() {
        let mut s = picker_state();
        type_str(&mut s, "opus");
        let hits = picker(&s).matches();
        assert_eq!(hits.len(), 1);
        assert_eq!(picker(&s).selected_model().unwrap().id, "claude-opus-5-5");

        let effects = s.handle_key(key(KeyCode::Enter));
        assert_eq!(effects, [Effect::SetModel("claude-opus-5-5".into())]);
        assert_eq!(s.model, "claude-opus-5-5");
        assert!(matches!(s.overlay, Overlay::None));
        assert!(matches!(
            s.entries.last().unwrap().kind,
            Kind::Notice { error: false, .. }
        ));
    }

    #[test]
    fn picker_matches_display_names_and_navigation_wraps() {
        let mut s = picker_state();
        type_str(&mut s, "haiku 5");
        assert_eq!(picker(&s).selected_model().unwrap().id, "claude-haiku-5-5");

        for _ in 0..4 {
            s.handle_key(key(KeyCode::Backspace));
        }
        // Query "haik" still matches only haiku; clear it and wrap around.
        s.handle_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        assert_eq!(picker(&s).matches().len(), 3);
        s.handle_key(key(KeyCode::Up));
        assert_eq!(
            picker(&s).selected,
            2,
            "Up from the top wraps to the bottom"
        );
        s.handle_key(key(KeyCode::Down));
        assert_eq!(picker(&s).selected, 0);
    }

    #[test]
    fn picker_with_no_matches_ignores_enter_and_esc_closes_without_switching() {
        let mut s = picker_state();
        type_str(&mut s, "zzzz");
        assert!(picker(&s).matches().is_empty());
        assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
        assert!(matches!(s.overlay, Overlay::Models(_)));
        s.handle_key(key(KeyCode::Esc));
        assert!(matches!(s.overlay, Overlay::None));
        assert_eq!(s.model, "claude-sonnet-5-5");
    }

    #[test]
    fn model_argument_prefilters_the_picker() {
        let mut s = state();
        type_str(&mut s, "/model son");
        s.handle_key(key(KeyCode::Enter));
        assert_eq!(picker(&s).query, "son");
        s.models_loaded(Ok(vec![
            model("claude-haiku", "H"),
            model("claude-sonnet", "S"),
        ]));
        assert_eq!(picker(&s).selected_model().unwrap().id, "claude-sonnet");
    }
}
