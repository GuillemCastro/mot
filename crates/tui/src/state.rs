//! UI state and its reducers. Everything here is synchronous and free of I/O,
//! so behavior is testable without a terminal: `AgentEvent`s go through
//! [`AppState::apply`], input through [`AppState::handle_key`] /
//! [`AppState::handle_paste`], and anything that must reach the backend comes
//! out as an [`Effect`].

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use mot_core::{
    AgentEvent, ContentBlock, Message, ModelInfo, ModelRef, ProjectContextInfo, Role,
    ThinkingLevel, ToolSpec, Usage,
};
use serde_json::Value;

use crate::commands::{self, ArgSource, Command, Input, PopupItem, PopupKind};
use crate::editor::Composer;
use crate::fuzzy::{self, Match};
use crate::keymap::{Action, Context, Keymap};
use crate::login::{AuthReply, LoginModal, LogoutModal, ModalKey, ReqIds};
use crate::mcp::{McpModal, McpReply};
use crate::stats::Stats;
use crate::status;
use crate::{
    AuthEntry, McpAction, McpEntry, McpStatus, OAuthStart, ProviderKind, Secret, SkillSummary,
    TuiConfig,
};

/// Shown in place of the model while no provider is configured.
pub const NO_PROVIDER: &str = "No provider. Run /login to add one";
/// Shown on startup when the active provider has no credential.
const NOT_SIGNED_IN: &str = "Not signed in. Type /login to authenticate.";
const HINT_TTL: Duration = Duration::from_secs(3);
/// How often the git branch in the status bar is re-read.
const BRANCH_REFRESH: Duration = Duration::from_secs(3);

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

pub struct ModelPicker {
    pub query: String,
    /// `None` while the list is loading.
    pub models: Option<Vec<ModelInfo>>,
    pub selected: usize,
    pub current: Option<ModelRef>,
    pub error: Option<String>,
}

impl ModelPicker {
    fn new(current: Option<&ModelRef>, query: &str) -> Self {
        Self {
            query: query.to_string(),
            models: None,
            selected: 0,
            current: current.cloned(),
            error: None,
        }
    }

    /// Models matching the query, best first, as indices into `models`.
    pub fn matches(&self) -> Vec<(usize, Match)> {
        match &self.models {
            Some(models) => fuzzy::filter(&self.query, models, |m| {
                format!("{} {}", m.model_ref(), m.display_name)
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
    Skills {
        scroll: usize,
    },
    Help {
        scroll: usize,
    },
    Stats {
        scroll: usize,
    },
    Login(Box<LoginModal>),
    Logout(LogoutModal),
    Mcp(McpModal),
}

/// Something the backend must do. The event loop turns these into `UiCommand`s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Effect {
    Submit(String),
    Compact {
        focus: String,
    },
    Cancel,
    SetModel(ModelRef),
    SetThinking(ThinkingLevel),
    Clear,
    RequestModels,
    RequestTools,
    ActivateSkill {
        name: String,
        input: String,
    },
    /// Ask the backend for the credential status (`req` identifies the reply).
    AuthStatus {
        req: u64,
    },
    SaveApiKey {
        req: u64,
        provider: String,
        new_kind: Option<String>,
        base_url: Option<String>,
        key: Secret,
    },
    AddKeyless {
        req: u64,
        provider: String,
        kind: String,
        base_url: String,
    },
    BeginOAuth {
        req: u64,
        provider: String,
        new_kind: Option<String>,
    },
    AwaitOAuth {
        req: u64,
        provider: String,
        new_kind: Option<String>,
        start: OAuthStart,
    },
    CancelOAuth,
    CompleteOAuth {
        req: u64,
        provider: String,
        new_kind: Option<String>,
        start: OAuthStart,
        pasted: Secret,
    },
    Logout {
        req: u64,
        provider: String,
    },
    /// Ask the backend for the MCP server list.
    McpList {
        req: u64,
    },
    McpAction {
        req: u64,
        name: String,
        action: McpAction,
    },
    Quit,
}

/// Layout facts reported back by the renderer each frame.
#[derive(Default)]
pub struct ViewInfo {
    /// Rows the open overlay shows its content in (the PageUp/PageDown step).
    pub overlay_rows: usize,
}

pub struct AppState {
    pub entries: Vec<Entry>,
    next_id: EntryId,
    /// `None` until a model has been selected.
    pub model: Option<ModelRef>,
    pub thinking: ThinkingLevel,
    pub session_id: String,
    pub dir_label: String,
    pub branch: Option<String>,
    cwd: std::path::PathBuf,
    branch_checked: Instant,
    window_asked: Option<ModelRef>,
    /// Cumulative over the session.
    pub usage: Usage,
    pub stats: Stats,
    pub busy: bool,
    pub composer: Composer,
    pub overlay: Overlay,
    pub popup_selected: usize,
    pub keymap: Keymap,
    pub hint: Option<(String, Instant)>,
    pub should_quit: bool,
    pub view: ViewInfo,
    /// Entries `[0, flushed)` are fully in the terminal's scrollback.
    pub flushed: usize,
    /// Leading lines of entry `flushed` (separator included) already in scrollback.
    pub flushed_lines: usize,
    /// Set by `/clear`: the app wipes the visible screen before the next frame.
    pub needs_screen_clear: bool,
    /// While waiting to retry a request: when it goes out, and what to show,
    /// as `reason, retry attempt/max`.
    pub retry: Option<(Instant, String)>,
    /// The work in progress is a compaction, not a turn.
    pub compacting: bool,
    assistant_open: bool,
    thinking_open: bool,
    /// After `/clear` mid-run, drop the old run's events until it ends.
    discard_until_finished: bool,
    /// Credential status of every known provider.
    pub auth: Vec<AuthEntry>,
    kinds: Vec<ProviderKind>,
    /// One-line note on the project context (instructions, skills) sent to the
    /// model; `None` when the session carries none.
    pub project_context: Option<String>,
    pub skills: Vec<SkillSummary>,
    /// Last known state of the MCP servers, for the welcome line.
    pub mcp: Vec<McpEntry>,
    auth_ids: ReqIds,
}

/// One-line note that a skill's instructions were handed to the model.
pub fn skill_notice(name: &str) -> String {
    format!("Activated skill {name}")
}

/// One-line note on what the project context message carries.
/// Most server names listed in the welcome line.
const MCP_NAMES_SHOWN: usize = 3;

/// One welcome line on the MCP servers: who is connected, and what is not
/// (yet). `None` when nothing is configured or everything is disabled.
pub fn mcp_notice(entries: &[McpEntry]) -> Option<String> {
    let count = |f: fn(&McpStatus) -> bool| entries.iter().filter(|e| f(&e.status)).count();
    let connected: Vec<&str> = entries
        .iter()
        .filter(|e| e.status == McpStatus::Connected)
        .map(|e| e.name.as_str())
        .collect();
    let connecting = count(|s| *s == McpStatus::Connecting);
    let attention = count(|s| {
        matches!(
            s,
            McpStatus::NeedsAuth | McpStatus::Authorizing(_) | McpStatus::Failed(_)
        )
    });
    let mut parts = Vec::new();
    if !connected.is_empty() {
        let mut names = connected[..connected.len().min(MCP_NAMES_SHOWN)].join(", ");
        if connected.len() > MCP_NAMES_SHOWN {
            names.push_str(", …");
        }
        let n = connected.len();
        parts.push(format!(
            "{n} MCP{} connected ({names})",
            if n == 1 { "" } else { "s" }
        ));
    }
    if connecting > 0 {
        parts.push(format!("{connecting} connecting…"));
    }
    if attention > 0 {
        parts.push(format!("{attention} need attention (/mcp)"));
    }
    (!parts.is_empty()).then(|| parts.join(" · "))
}

pub fn project_context_notice(info: ProjectContextInfo) -> String {
    let skills = match info.skills {
        0 => String::new(),
        1 => "1 skill".into(),
        n => format!("{n} skills"),
    };
    match (info.instructions, skills.is_empty()) {
        (true, true) => "Loaded project instructions (AGENTS.md)".into(),
        (true, false) => format!("Loaded project instructions (AGENTS.md) and {skills}"),
        (false, _) => format!("Loaded {skills}"),
    }
}

impl AppState {
    pub fn new(config: &TuiConfig) -> Self {
        let mut state = Self {
            entries: Vec::new(),
            next_id: 1,
            model: config.model.clone(),
            thinking: config.thinking,
            session_id: config.session_id.clone(),
            dir_label: status::dir_label(&config.cwd),
            branch: status::git_branch(&config.cwd),
            cwd: config.cwd.clone(),
            branch_checked: Instant::now(),
            window_asked: None,
            usage: Usage::default(),
            stats: Stats::default(),
            busy: false,
            composer: Composer::default(),
            overlay: Overlay::None,
            popup_selected: 0,
            keymap: Keymap::new(),
            hint: None,
            should_quit: false,
            view: ViewInfo::default(),
            flushed: 0,
            flushed_lines: 0,
            needs_screen_clear: false,
            retry: None,
            compacting: false,
            assistant_open: false,
            thinking_open: false,
            discard_until_finished: false,
            auth: config.auth.clone(),
            kinds: config.kinds.clone(),
            project_context: None,
            mcp: Vec::new(),
            skills: config.skills.clone(),
            auth_ids: ReqIds::default(),
        };
        state.load_history(&config.history);
        if state.model.is_some() && state.auth_badge() == "no-auth" {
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
    }

    /// Rebuild the transcript from stored messages (`--resume`).
    pub fn load_history(&mut self, messages: &[Message]) {
        let mut tools: HashMap<String, usize> = HashMap::new();
        // The header shows only over an empty transcript, so a lone instructions
        // message is noted next to it; with a conversation it is a notice line.
        self.project_context = messages
            .iter()
            .find_map(Message::project_context_info)
            .map(project_context_notice);
        if let Some(notice) = self.project_context.clone()
            && messages.len() > 1
        {
            self.push_notice(&notice, false);
        }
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
        // Anything but a model switch means the wait is over.
        if !matches!(event, AgentEvent::ModelChanged(_)) {
            self.retry = None;
        }
        if self.discard_until_finished {
            if matches!(event, AgentEvent::RunFinished) {
                self.discard_until_finished = false;
            }
            return;
        }
        match event {
            AgentEvent::TurnStarted { context, .. } => {
                self.busy = true;
                self.compacting = false; // also after a failed compaction
                self.stats.turn_started(context);
            }
            AgentEvent::RequestSent { harness } => self.stats.request_sent(harness),
            AgentEvent::Retrying {
                reason,
                delay,
                attempt,
                max_attempts,
            } => {
                self.stats.retrying(delay);
                self.retry = Some((
                    Instant::now() + delay,
                    format!("{reason}, retry {attempt}/{max_attempts}"),
                ));
            }
            AgentEvent::TokenDelta(text) => {
                self.busy = true;
                self.stats.delta();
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
                self.stats.delta();
                self.busy = true;
                self.assistant_open = false;
                if self.thinking_open
                    && let Some(Entry {
                        kind: Kind::Thinking(buf),
                        rev,
                        ..
                    }) = self.entries.last_mut()
                {
                    buf.push_str(&text);
                    *rev += 1;
                } else {
                    self.push(Kind::Thinking(text));
                    self.thinking_open = true;
                }
            }
            AgentEvent::ToolCallStarted { id, name, input } => {
                self.stats.tool_started(&id, &name);
                self.close_streams();
                self.push(Kind::Tool(ToolEntry {
                    call_id: id,
                    name,
                    input,
                    status: ToolStatus::Running,
                    output: None,
                    started: Instant::now(),
                    took: None,
                }));
            }
            AgentEvent::ToolProgress { id, output } => {
                if let Some(entry) = self.entries.iter_mut().rev().find(|e| {
                    matches!(&e.kind, Kind::Tool(t)
                        if t.call_id == id && t.status == ToolStatus::Running)
                }) && let Kind::Tool(t) = &mut entry.kind
                {
                    t.output = Some(output);
                    entry.rev += 1;
                }
            }
            AgentEvent::ToolCallFinished {
                id,
                output,
                is_error,
            } => {
                self.stats.tool_finished(&id, is_error);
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
            AgentEvent::TurnCompleted { usage } => {
                self.stats.turn_completed(&usage);
                self.usage.add(&usage);
            }
            AgentEvent::ModelChanged(model) => {
                self.push_notice(format!("Model set to {model}"), false);
                self.model = Some(model);
            }
            AgentEvent::Error(message) => {
                let cancelled = message == "cancelled";
                self.push_notice(message, !cancelled);
            }
            AgentEvent::CompactionStarted => {
                self.busy = true;
                self.compacting = true;
            }
            AgentEvent::CompactionFinished {
                before,
                after,
                usage,
            } => {
                self.usage.add(&usage);
                let tokens = |bytes: usize| bytes / 4;
                let label = |bytes| {
                    crate::render::format_tokens(u32::try_from(tokens(bytes)).unwrap_or(u32::MAX))
                };
                self.push_notice(
                    format!(
                        "Context compacted: about {} to {} tokens",
                        label(before.total()),
                        label(after.total())
                    ),
                    false,
                );
                // An estimate until the next request reports the real size.
                self.stats.latest_in = Some(tokens(after.total()) as u64);
            }
            AgentEvent::RunFinished => {
                self.busy = false;
                self.compacting = false;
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

    fn page(&self) -> isize {
        self.view.overlay_rows.saturating_sub(1).max(1) as isize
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
            .hint
            .as_ref()
            .is_some_and(|(_, t)| now.duration_since(*t) >= HINT_TTL)
        {
            self.hint = None;
            changed = true;
        }
        if now.duration_since(self.branch_checked) >= BRANCH_REFRESH {
            self.branch_checked = now;
            let branch = status::git_branch(&self.cwd);
            if branch != self.branch {
                self.branch = branch;
                changed = true;
            }
        }
        changed
    }

    /// Whether the status bar needs the context window of the active model
    /// and has not asked for it yet.
    pub fn wants_window(&mut self) -> bool {
        let Some(model) = &self.model else {
            return false;
        };
        if self.stats.window_of(Some(model)).is_some() || self.window_asked.as_ref() == Some(model)
        {
            return false;
        }
        self.window_asked = Some(model.clone());
        true
    }

    /// `current / total (pct%)` of the context, for the status bar.
    pub fn context_label(&self) -> String {
        let Some(n) = self.stats.latest_in else {
            return String::new();
        };
        match self.stats.window_of(self.model.as_ref()) {
            Some(w) => format!(
                "{} / {} ({:.1}%)",
                crate::render::format_tokens(u32::try_from(n).unwrap_or(u32::MAX)),
                crate::render::format_tokens(w),
                n as f64 * 100.0 / f64::from(w.max(1))
            ),
            None => format!(
                "{} / ?",
                crate::render::format_tokens(u32::try_from(n).unwrap_or(u32::MAX))
            ),
        }
    }

    fn set_hint(&mut self, text: impl Into<String>) {
        self.hint = Some((text.into(), Instant::now()));
    }

    // ---- replies from the backend ----------------------------------------

    pub fn models_loaded(&mut self, result: Result<Vec<ModelInfo>, String>) {
        if !matches!(self.overlay, Overlay::Models(_)) {
            let window = result.ok().and_then(|models| {
                let cur = self.model.as_ref()?;
                models
                    .iter()
                    .find(|m| &m.model_ref() == cur)
                    .and_then(|m| m.context_window)
                    .map(|w| (cur.clone(), w))
            });
            if window.is_some() {
                self.stats.window = window;
            }
            return;
        }
        let Overlay::Models(picker) = &mut self.overlay else {
            return;
        };
        match result {
            Ok(models) => {
                // Start on the active model when nothing is typed.
                picker.selected = if picker.query.is_empty() {
                    models
                        .iter()
                        .position(|m| Some(m.model_ref()) == picker.current)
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

    /// Active model with its thinking level, e.g. `anthropic/claude-sonnet-5-5 (medium)`.
    pub fn model_label(&self) -> String {
        match &self.model {
            Some(model) => format!("{model} ({})", self.thinking),
            None => self.no_model_hint().to_string(),
        }
    }

    fn no_model_hint(&self) -> &'static str {
        if self.auth.iter().any(|entry| !entry.kind.is_empty()) {
            "No model selected. Run /model to choose one"
        } else {
            NO_PROVIDER
        }
    }

    /// Working directory name, with the git branch when there is one.
    pub fn location(&self) -> String {
        match &self.branch {
            Some(b) => format!("{} ({b})", self.dir_label),
            None => self.dir_label.clone(),
        }
    }

    /// Badge of the active provider's credential: `oauth`, `api-key`, `env`
    /// or `no-auth` (also when the provider has no entry).
    pub fn auth_badge(&self) -> &'static str {
        let Some(model) = &self.model else {
            return "no-auth";
        };
        self.auth
            .iter()
            .find(|e| e.provider == model.provider)
            .map_or("no-auth", AuthEntry::badge)
    }

    /// Feed a backend reply to the open `/login` or `/logout` modal. Replies
    /// for requests that are no longer awaited are dropped.
    pub fn auth_reply(&mut self, req: u64, reply: AuthReply) -> Vec<Effect> {
        let done = match &mut self.overlay {
            Overlay::Login(modal) => {
                let done = modal.reply(req, reply);
                if let Some(effect) = modal.take_effect() {
                    return vec![effect];
                }
                done
            }
            Overlay::Logout(modal) => modal.reply(req, reply, &self.auth),
            _ => None,
        };
        let Some(done) = done else {
            return Vec::new();
        };
        self.auth = done.entries;
        self.overlay = Overlay::None;
        self.push_notice(done.notice, false);
        if self.model.is_none() && done.signed_in.is_some() {
            self.run_command(Command::Model {
                query: String::new(),
            })
        } else {
            Vec::new()
        }
    }

    /// Feed a backend reply to the open `/mcp` modal; stale replies are dropped.
    pub fn mcp_reply(&mut self, req: u64, reply: McpReply) {
        if let Overlay::Mcp(modal) = &mut self.overlay {
            modal.reply(req, reply);
            if let Some(entries) = &modal.entries {
                self.mcp = entries.clone();
            }
        }
    }

    /// Server list for the welcome line. Returns whether any server is still
    /// connecting, so the caller knows to ask again.
    pub fn mcp_loaded(&mut self, entries: Vec<McpEntry>) -> bool {
        self.mcp = entries;
        self.mcp.iter().any(|e| e.status == McpStatus::Connecting)
    }

    /// A refresh request while `/mcp` shows servers that are still connecting.
    pub fn mcp_poll(&mut self, now: Instant) -> Option<Effect> {
        match &mut self.overlay {
            Overlay::Mcp(modal) => modal.poll(now, &mut self.auth_ids),
            _ => None,
        }
    }

    // ---- input ------------------------------------------------------------

    /// Completions for the slash command being typed: names while the composer
    /// holds only `/word`, then values if the command has an argument list.
    pub fn popup(&self) -> Option<Vec<(PopupItem, Match)>> {
        let body = self.composer.text().strip_prefix('/')?;
        if body.starts_with('/') {
            return None;
        }
        let items = match body.split_once(char::is_whitespace) {
            None => commands::suggestions(body, &self.skills),
            Some((name, arg)) => commands::argument_suggestions(name, arg.trim(), self.thinking),
        };
        (!items.is_empty()).then_some(items)
    }

    /// Select the best match, or the value in effect while a thinking level
    /// has yet to be typed. Call after every composer edit.
    fn reset_popup_selection(&mut self) {
        let current = (self.composer.text().trim_end() == "/thinking")
            .then(|| self.popup())
            .flatten()
            .and_then(|items| {
                let level = self.thinking.as_str();
                items.iter().position(|(i, _)| i.name == level)
            });
        self.popup_selected = current.unwrap_or(0);
    }

    pub fn handle_paste(&mut self, text: &str) {
        if matches!(self.overlay, Overlay::None) {
            self.composer.insert_str(text);
            self.reset_popup_selection();
        } else if let Overlay::Models(p) = &mut self.overlay {
            p.query.push_str(&text.replace(['\r', '\n'], " "));
            p.selected = 0;
        } else if let Overlay::Login(m) = &mut self.overlay {
            m.paste(text);
        } else if let Overlay::Mcp(m) = &mut self.overlay {
            m.paste(text);
        }
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let ctx = Context {
            // Overlays have no composer to protect.
            // The stats overlay shares the keyboard with the composer.
            input_empty: !matches!(self.overlay, Overlay::None | Overlay::Stats { .. })
                || self.composer.is_empty(),
        };
        if let Some(action) = self.keymap.resolve(&key, ctx) {
            return self.run_action(action);
        }
        if let Overlay::Stats { scroll } = &mut self.overlay {
            // Typing goes to the composer. Only these keys belong to the overlay.
            let page = self.view.overlay_rows.max(1);
            match key.code {
                KeyCode::Esc => self.overlay = Overlay::None,
                KeyCode::PageUp => *scroll = scroll.saturating_sub(page),
                KeyCode::PageDown => *scroll += page,
                _ => return self.main_key(key),
            }
            return Vec::new();
        }
        if !matches!(self.overlay, Overlay::None) {
            return self.overlay_key(key);
        }
        self.main_key(key)
    }

    fn run_action(&mut self, action: Action) -> Vec<Effect> {
        match action {
            Action::Interrupt => {
                if !self.composer.is_empty() {
                    self.composer.clear();
                    self.reset_popup_selection();
                    return Vec::new();
                }
                if !matches!(self.overlay, Overlay::None) {
                    self.overlay = Overlay::None;
                    return Vec::new();
                }
                if self.busy {
                    self.set_hint("Cancelling…");
                    vec![Effect::Cancel]
                } else {
                    self.set_hint("Nothing is running. Ctrl+D quits.");
                    Vec::new()
                }
            }
            Action::Quit => self.quit(),
        }
    }

    fn quit(&mut self) -> Vec<Effect> {
        self.should_quit = true;
        let mut effects = Vec::new();
        if self.busy {
            effects.push(Effect::Cancel);
        }
        effects.push(Effect::Quit);
        effects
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
                    Vec::new()
                }
            }
            KeyCode::Enter if alt || shift => {
                self.composer.newline();
                Vec::new()
            }
            KeyCode::Enter => {
                if let Some(items) = &popup {
                    let idx = self.popup_selected.min(items.len() - 1);
                    let item = &items[idx].0;
                    let completed = item.completed();
                    let run = match item.kind {
                        PopupKind::Command(args) => args == ArgSource::None,
                        // A skill takes a message: complete it and wait, unless
                        // the whole name is typed already.
                        PopupKind::Skill => self.composer.text().trim() == completed.trim(),
                        PopupKind::Argument(_) => true,
                    };
                    if !run {
                        self.composer.set_text(&completed);
                        self.reset_popup_selection();
                        return Vec::new();
                    }
                    if !matches!(item.kind, PopupKind::Command(_)) {
                        self.composer.set_text(&completed);
                        return self.submit();
                    }
                    self.composer.take();
                    self.reset_popup_selection();
                    return match commands::parse(&completed) {
                        Input::Command(command) => self.run_command(command),
                        _ => Vec::new(),
                    };
                }
                if self.composer.is_empty() {
                    return Vec::new();
                }
                self.submit()
            }
            KeyCode::Tab => {
                if let Some(items) = &popup {
                    let idx = self.popup_selected.min(items.len() - 1);
                    self.composer.set_text(&items[idx].0.completed());
                    self.reset_popup_selection();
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
                self.reset_popup_selection();
                Vec::new()
            }
            KeyCode::Delete => {
                self.composer.delete();
                self.reset_popup_selection();
                Vec::new()
            }
            KeyCode::Char(c) if ctrl => {
                match c {
                    'a' => self.composer.home(),
                    'd' => self.composer.delete(),
                    'e' => self.composer.end(),
                    'w' => self.composer.delete_word_back(),
                    'u' => self.composer.kill_to_line_start(),
                    'k' => self.composer.kill_to_line_end(),
                    'j' => self.composer.newline(),
                    _ => {}
                }
                self.reset_popup_selection();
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
                self.reset_popup_selection();
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    fn submit(&mut self) -> Vec<Effect> {
        let text = self.composer.text().to_string();
        match commands::parse(&text) {
            Input::Message(m) if m.trim().is_empty() => Vec::new(),
            Input::Message(_) if self.model.is_none() => {
                self.set_hint(self.no_model_hint());
                Vec::new()
            }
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
                self.overlay = Overlay::Models(ModelPicker::new(self.model.as_ref(), &query));
                vec![Effect::RequestModels]
            }
            Command::Thinking { arg } => match arg.parse::<ThinkingLevel>() {
                Ok(level) => {
                    self.thinking = level;
                    self.push_notice(format!("Thinking set to {level}"), false);
                    vec![Effect::SetThinking(level)]
                }
                Err(e) => {
                    self.push_notice(e, true);
                    Vec::new()
                }
            },
            Command::Compact { focus } => {
                if self.busy {
                    self.set_hint("A turn is in progress. Esc cancels it.");
                    return Vec::new();
                }
                if self.model.is_none() {
                    self.set_hint(self.no_model_hint());
                    return Vec::new();
                }
                self.busy = true;
                self.compacting = true;
                vec![Effect::Compact { focus }]
            }
            Command::Clear => {
                self.compacting = false;
                self.entries.clear();
                self.flushed = 0;
                self.flushed_lines = 0;
                self.needs_screen_clear = true;
                self.usage = Usage::default();
                let window = self.stats.window.take();
                self.stats = Stats::default();
                self.stats.window = window;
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
            Command::Skills => {
                self.overlay = Overlay::Skills { scroll: 0 };
                Vec::new()
            }
            Command::Skill { name, args } => self.activate_skill(name, args),
            Command::Mcp => {
                let (modal, effect) = McpModal::open(&mut self.auth_ids, Instant::now());
                self.overlay = Overlay::Mcp(modal);
                vec![effect]
            }
            Command::Login => {
                self.overlay = Overlay::Login(Box::new(LoginModal::new(&self.auth, &self.kinds)));
                Vec::new()
            }
            Command::Logout => {
                let (modal, effect) = LogoutModal::open(&mut self.auth_ids);
                self.overlay = Overlay::Logout(modal);
                vec![effect]
            }
            Command::NerdStats => {
                self.overlay = Overlay::Stats { scroll: 0 };
                // The context window comes from the model list.
                if self.model.is_some() && self.stats.window_of(self.model.as_ref()).is_none() {
                    vec![Effect::RequestModels]
                } else {
                    Vec::new()
                }
            }
            Command::Help => {
                self.overlay = Overlay::Help { scroll: 0 };
                Vec::new()
            }
            Command::Quit => self.quit(),
        }
    }

    fn activate_skill(&mut self, name: String, args: String) -> Vec<Effect> {
        if self.busy {
            self.set_hint("A turn is in progress. Esc cancels it.");
            return Vec::new();
        }
        if self.model.is_none() && !args.is_empty() {
            self.set_hint(self.no_model_hint());
            return Vec::new();
        }
        if !self.skills.iter().any(|s| s.name == name) {
            self.push_notice(format!("Unknown skill {name}. Try /skills."), true);
            return Vec::new();
        }
        // The instructions go to the model only; the user sees this one line.
        self.push_notice(skill_notice(&name), false);
        if !args.is_empty() {
            self.push_user(args.clone());
            self.busy = true;
        }
        vec![Effect::ActivateSkill { name, input: args }]
    }

    fn overlay_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let page = self.page().unsigned_abs();
        match &mut self.overlay {
            Overlay::None | Overlay::Stats { .. } => Vec::new(),
            Overlay::Help { scroll }
            | Overlay::Skills { scroll }
            | Overlay::Tools { scroll, .. } => {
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
                    let Some(model) = picker.selected_model().map(ModelInfo::model_ref) else {
                        return Vec::new();
                    };
                    self.overlay = Overlay::None;
                    // The status line follows `ModelChanged`: the backend may refuse.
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
            Overlay::Mcp(modal) => match modal.key(key, &mut self.auth_ids) {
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
            kinds: Vec::new(),
            model: Some(ModelRef::new("anthropic", "claude-sonnet-5-5")),
            session_id: "sess-1".into(),
            cwd: PathBuf::from("/work/mot"),
            history: Vec::new(),
            auth: vec![AuthEntry {
                provider: "anthropic".into(),
                kind: "anthropic".into(),
                source: AuthSource::Keyring(CredentialKind::OAuth),
            }],
            thinking: Default::default(),
            skills: Vec::new(),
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
        s.apply(AgentEvent::TurnStarted {
            turn: 1,
            context: Default::default(),
        });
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
        assert!(matches!(&s.entries[0].kind, Kind::Thinking(text) if text == "hmmm"));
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
                    images: Vec::new(),
                }],
            ),
            Message::assistant(vec![ContentBlock::Text {
                text: "Found.".into(),
            }]),
        ];
        let s = AppState::new(&TuiConfig {
            kinds: Vec::new(),
            model: Some(ModelRef::new("anthropic", "m")),
            session_id: "s".into(),
            cwd: PathBuf::from("/x"),
            history,
            auth: vec![AuthEntry {
                provider: "anthropic".into(),
                kind: "anthropic".into(),
                source: AuthSource::Keyring(CredentialKind::OAuth),
            }],
            thinking: Default::default(),
            skills: Vec::new(),
        });
        let kinds: Vec<&str> = s
            .entries
            .iter()
            .map(|e| match &e.kind {
                Kind::User(_) => "user",
                Kind::Assistant(_) => "assistant",
                Kind::Thinking(_) => "thinking",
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

    #[test]
    fn project_context_in_history_shows_as_one_notice_line() {
        let s = AppState::new(&TuiConfig {
            kinds: Vec::new(),
            model: Some(ModelRef::new("anthropic", "m")),
            session_id: "s".into(),
            cwd: PathBuf::from("/x"),
            history: vec![
                Message::project_context("secret rules text"),
                Message::user("hello"),
            ],
            auth: vec![AuthEntry {
                provider: "anthropic".into(),
                kind: "anthropic".into(),
                source: AuthSource::Keyring(CredentialKind::OAuth),
            }],
            thinking: Default::default(),
            skills: Vec::new(),
        });
        assert_eq!(s.entries.len(), 2);
        match &s.entries[0].kind {
            Kind::Notice { text, error } => {
                assert!(!error);
                assert!(!text.contains("secret"));
            }
            _ => panic!("expected a notice"),
        }
        assert!(matches!(&s.entries[1].kind, Kind::User(t) if t == "hello"));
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
    fn without_a_provider_messages_are_kept_and_the_hint_says_to_log_in() {
        let mut s = state_with_auth(Vec::new());
        s.model = None;
        assert_eq!(s.model_label(), NO_PROVIDER);
        assert_eq!(s.auth_badge(), "no-auth");
        type_str(&mut s, "hello");
        assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
        assert_eq!(s.composer.text(), "hello");
        assert!(!s.busy);
        assert!(s.hint.as_ref().unwrap().0.contains("/login"));
    }

    #[test]
    fn with_a_provider_but_no_model_the_hint_says_to_choose_a_model() {
        let mut s = state_with_auth(vec![auth_entry("anthropic", AuthSource::Env)]);
        s.model = None;
        assert!(s.model_label().contains("/model"));
        type_str(&mut s, "hello");
        assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
        assert_eq!(s.composer.text(), "hello");
        assert!(!s.busy);
        assert!(s.hint.as_ref().unwrap().0.contains("/model"));
    }

    #[test]
    fn compact_is_busy_until_it_finishes_and_refused_during_a_turn() {
        let mut s = state();
        type_str(&mut s, "/compact the tests");
        let effects = s.handle_key(key(KeyCode::Enter));
        assert!(matches!(&effects[..], [Effect::Compact { focus }] if focus == "the tests"));
        assert!(s.busy && s.compacting);
        s.apply(AgentEvent::CompactionFinished {
            before: mot_core::ContextSizes {
                conversation: 400_000,
                ..Default::default()
            },
            after: mot_core::ContextSizes {
                conversation: 40_000,
                ..Default::default()
            },
            usage: Usage::default(),
        });
        s.apply(AgentEvent::RunFinished);
        assert!(!s.busy && !s.compacting);
        assert_eq!(s.stats.latest_in, Some(10_000));

        s.busy = true;
        type_str(&mut s, "/compact now");
        assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
        assert!(!s.compacting);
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
    fn the_stats_overlay_lets_you_keep_typing() {
        let mut s = state();
        s.overlay = Overlay::Stats { scroll: 0 };
        type_str(&mut s, "hi");
        assert!(matches!(s.overlay, Overlay::Stats { .. }));
        assert_eq!(s.composer.text(), "hi");
        // Sending a prompt leaves it open, so the numbers stay in view.
        s.handle_key(key(KeyCode::Enter));
        assert!(matches!(s.overlay, Overlay::Stats { .. }));
        s.handle_key(key(KeyCode::Esc));
        assert!(matches!(s.overlay, Overlay::None));
    }

    #[test]
    fn typing_a_slash_opens_a_fuzzy_popup_that_closes_after_the_name() {
        let mut s = state();
        assert!(s.popup().is_none());
        type_str(&mut s, "/");
        assert_eq!(s.popup().unwrap().len(), 12);
        type_str(&mut s, "mo");
        let names: Vec<_> = s
            .popup()
            .unwrap()
            .into_iter()
            .map(|(c, _)| c.name)
            .collect();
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
        for _ in 0..4 {
            s.handle_key(key(KeyCode::Down));
        }
        assert_eq!(s.popup_selected, 4);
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
        assert!(s.needs_screen_clear, "the terminal screen is wiped too");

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
    fn mcp_command_lists_servers_and_routes_replies_to_the_modal() {
        let mut s = state();
        type_str(&mut s, "/mcp");
        let effects = s.handle_key(key(KeyCode::Enter));
        let [Effect::McpList { req }] = effects[..] else {
            panic!("{effects:?}")
        };
        assert!(matches!(s.overlay, Overlay::Mcp(_)));
        s.mcp_reply(
            req,
            McpReply::List(vec![crate::McpEntry {
                name: "gh".into(),
                status: crate::McpStatus::Disabled,
                tools: 0,
                command: "gh-mcp".into(),
                auth_env: None,
                oauth: false,
            }]),
        );
        let effects = s.handle_key(key(KeyCode::Enter));
        assert!(matches!(
            &effects[..],
            [Effect::McpAction { name, action: McpAction::Enable, .. }] if name == "gh"
        ));
        s.handle_key(key(KeyCode::Esc)); // busy: Esc still closes
        assert!(matches!(s.overlay, Overlay::None));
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
            kind: "anthropic".into(),
            source,
        }
    }

    fn anthropic_kind() -> ProviderKind {
        ProviderKind {
            id: "anthropic".into(),
            label: "Anthropic".into(),
            oauth: true,
            oauth_label: "Claude Pro/Max account".into(),
            base_url: false,
        }
    }

    fn state_with_auth(auth: Vec<AuthEntry>) -> AppState {
        AppState::new(&TuiConfig {
            kinds: vec![anthropic_kind()],
            model: Some(ModelRef::new("anthropic", "claude-sonnet-5-5")),
            session_id: "sess-1".into(),
            cwd: PathBuf::from("/work/mot"),
            history: Vec::new(),
            auth,
            thinking: Default::default(),
            skills: Vec::new(),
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
    fn the_badge_follows_the_provider_of_the_active_model() {
        let mut s = state_with_auth(vec![
            auth_entry("anthropic", AuthSource::Env),
            auth_entry("work", AuthSource::Keyring(CredentialKind::ApiKey)),
        ]);
        assert_eq!(s.auth_badge(), "env");
        s.model = Some(ModelRef::new("work", "claude-x"));
        assert_eq!(s.auth_badge(), "api-key");
        s.model = Some(ModelRef::new("anthropic", "claude-x"));
        assert_eq!(s.auth_badge(), "env");
        // A slash inside the model id does not matter: the provider is its own field.
        s.model = Some(ModelRef::new("work", "vendor/model"));
        assert_eq!(s.auth_badge(), "api-key");
        s.model = Some(ModelRef::new("unknown", "claude-x"));
        assert_eq!(s.auth_badge(), "no-auth");
    }

    /// Open `/login`, choose API key for the provider chosen by the steps in `go`.
    fn open_login(s: &mut AppState) {
        type_str(s, "/login ");
        assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
        assert!(matches!(s.overlay, Overlay::Login(_)));
    }

    #[test]
    fn the_first_login_opens_the_model_picker_without_selecting_a_model() {
        let mut s = state_with_auth(Vec::new());
        s.model = None;
        assert_eq!(s.model_label(), NO_PROVIDER);
        open_login(&mut s);

        s.handle_key(key(KeyCode::Enter)); // type: Anthropic
        s.handle_key(key(KeyCode::Enter)); // name: the default, "anthropic"
        s.handle_key(key(KeyCode::Down)); // API Key
        s.handle_key(key(KeyCode::Enter));
        s.handle_paste("sk-live-123\n");
        let effects = s.handle_key(key(KeyCode::Enter));
        assert_eq!(
            effects,
            [Effect::SaveApiKey {
                req: 1,
                provider: "anthropic".into(),
                new_kind: Some("anthropic".into()),
                base_url: None,
                key: Secret::new("sk-live-123"),
            }]
        );
        assert!(matches!(s.overlay, Overlay::Login(_)));

        let entries = vec![auth_entry(
            "anthropic",
            AuthSource::Keyring(CredentialKind::ApiKey),
        )];
        let effects = s.auth_reply(1, AuthReply::Entries(Ok(entries)));
        assert_eq!(effects, [Effect::RequestModels]);
        assert!(matches!(s.overlay, Overlay::Models(_)));
        assert!(s.model.is_none());
        let (text, error) = last_notice(&s);
        assert_eq!(text, "Saved API key for anthropic (api-key).");
        assert!(!error && !text.contains("sk-live"));
    }

    #[test]
    fn signing_in_again_replaces_the_login_and_keeps_the_active_model() {
        let mut s = state_with_auth(vec![auth_entry("anthropic", AuthSource::None)]);
        assert_eq!(s.auth_badge(), "no-auth");
        open_login(&mut s);
        s.handle_key(key(KeyCode::Enter)); // [anthropic]
        s.handle_key(key(KeyCode::Down));
        s.handle_key(key(KeyCode::Enter)); // API Key
        s.handle_paste("sk-2");
        let effects = s.handle_key(key(KeyCode::Enter));
        assert!(matches!(
            effects.as_slice(),
            [Effect::SaveApiKey { new_kind: None, .. }]
        ));
        let entries = vec![auth_entry(
            "anthropic",
            AuthSource::Keyring(CredentialKind::ApiKey),
        )];
        assert!(s.auth_reply(1, AuthReply::Entries(Ok(entries))).is_empty());
        assert_eq!(s.auth_badge(), "api-key");
    }

    #[test]
    fn login_errors_keep_the_modal_open_and_stale_replies_are_ignored() {
        let mut s = state_with_auth(vec![auth_entry("anthropic", AuthSource::None)]);
        open_login(&mut s);
        s.handle_key(key(KeyCode::Enter));
        s.handle_key(key(KeyCode::Down));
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
        assert!(
            s.auth_reply(2, AuthReply::Entries(Ok(Vec::new())))
                .is_empty()
        );
        assert!(matches!(s.overlay, Overlay::None));
        assert!(
            s.entries.iter().all(
                |e| !matches!(&e.kind, Kind::Notice { text, .. } if text.starts_with("Saved"))
            )
        );

        open_login(&mut s);
        s.handle_key(key(KeyCode::Enter));
        s.handle_key(key(KeyCode::Enter)); // BeginOAuth, req 3
        s.auth_reply(
            2,
            AuthReply::Oauth(Ok(OAuthStart {
                auth_url: "u".into(),
                listening: false,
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
        assert_eq!(s.handle_key(ctrl('c')), [Effect::Cancel]);
        assert!(
            !s.should_quit,
            "Ctrl+C never quits, however often it is pressed"
        );
    }

    #[test]
    fn ctrl_c_when_idle_points_at_ctrl_d() {
        let mut s = state();
        assert!(s.handle_key(ctrl('c')).is_empty());
        assert!(!s.should_quit);
        assert!(s.hint.as_ref().unwrap().0.contains("Ctrl+D"));
    }

    #[test]
    fn ctrl_c_clears_the_input_whether_or_not_a_turn_is_running() {
        let mut s = state();
        type_str(&mut s, "draft");
        assert!(s.handle_key(ctrl('c')).is_empty());
        assert!(s.composer.is_empty());
        assert!(s.hint.is_none(), "clearing text needs no hint");

        s.busy = true;
        type_str(&mut s, "draft");
        assert!(s.handle_key(ctrl('c')).is_empty(), "only clears");
        assert!(s.composer.is_empty());
        assert_eq!(s.handle_key(ctrl('c')), [Effect::Cancel]);
    }

    #[test]
    fn ctrl_c_clears_then_closes_the_overlay_then_cancels() {
        let mut s = state();
        s.busy = true;
        s.overlay = Overlay::Stats { scroll: 0 };
        type_str(&mut s, "draft");
        assert!(s.handle_key(ctrl('c')).is_empty());
        assert!(s.composer.is_empty());
        assert!(matches!(s.overlay, Overlay::Stats { .. }));
        assert!(s.handle_key(ctrl('c')).is_empty());
        assert!(matches!(s.overlay, Overlay::None));
        assert_eq!(s.handle_key(ctrl('c')), [Effect::Cancel]);
    }

    #[test]
    fn esc_closes_the_overlay_first_and_then_cancels_the_turn() {
        for overlay in [Overlay::Stats { scroll: 0 }, Overlay::Help { scroll: 0 }] {
            let mut s = state();
            s.busy = true;
            type_str(&mut s, "draft");
            s.overlay = overlay;
            assert!(s.handle_key(key(KeyCode::Esc)).is_empty());
            assert!(matches!(s.overlay, Overlay::None));
            assert_eq!(s.handle_key(key(KeyCode::Esc)), [Effect::Cancel]);
            assert_eq!(s.composer.text(), "draft");
        }
    }

    #[test]
    fn ctrl_d_quits_on_an_empty_input_and_cancels_a_running_turn_first() {
        let mut s = state();
        assert_eq!(s.handle_key(ctrl('d')), [Effect::Quit]);
        assert!(s.should_quit);

        let mut s = state();
        s.busy = true;
        assert_eq!(s.handle_key(ctrl('d')), [Effect::Cancel, Effect::Quit]);
    }

    #[test]
    fn ctrl_d_with_text_deletes_forward_like_readline() {
        let mut s = state();
        type_str(&mut s, "abc");
        s.handle_key(key(KeyCode::Home));
        assert!(s.handle_key(ctrl('d')).is_empty());
        assert!(!s.should_quit);
        assert_eq!(s.composer.text(), "bc");
        // Emptied again: the next Ctrl+D quits.
        s.handle_key(key(KeyCode::Delete));
        s.handle_key(key(KeyCode::Delete));
        assert_eq!(s.handle_key(ctrl('d')), [Effect::Quit]);
    }

    #[test]
    fn ctrl_d_quits_from_inside_an_overlay_and_ctrl_c_closes_it() {
        let mut s = state();
        type_str(&mut s, "/help");
        s.handle_key(key(KeyCode::Enter));
        assert!(matches!(s.overlay, Overlay::Help { .. }));
        s.handle_key(ctrl('c'));
        assert!(matches!(s.overlay, Overlay::None));

        type_str(&mut s, "/help");
        s.handle_key(key(KeyCode::Enter));
        assert_eq!(s.handle_key(ctrl('d')), [Effect::Quit]);
    }

    #[test]
    fn expired_hints_are_cleared_by_tick() {
        let mut s = state();
        s.set_hint("hello");
        assert!(!s.tick(Instant::now()));
        assert!(s.tick(Instant::now() + HINT_TTL + Duration::from_millis(1)));
        assert!(s.hint.is_none());
    }

    #[test]
    fn thinking_command_sets_and_rejects_levels() {
        let last_notice = |s: &AppState| match &s.entries.last().unwrap().kind {
            Kind::Notice { text, error } => (text.clone(), *error),
            _ => panic!("no notice"),
        };

        let mut s = state();
        type_str(&mut s, "/thinking");
        // Enter on the bare name opens the level list instead of running.
        assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
        assert_eq!(s.composer.text(), "/thinking ");
        assert_eq!(s.popup().unwrap().len(), ThinkingLevel::ALL.len());

        type_str(&mut s, "HIGH");
        assert_eq!(
            s.handle_key(key(KeyCode::Enter)),
            [Effect::SetThinking(ThinkingLevel::High)]
        );
        assert_eq!(s.thinking, ThinkingLevel::High);
        assert_eq!(last_notice(&s), ("Thinking set to high".into(), false));

        type_str(&mut s, "/thinking ultra");
        assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
        assert_eq!(s.thinking, ThinkingLevel::High, "unchanged on a bad level");
        let (text, error) = last_notice(&s);
        assert!(
            error && text.contains("xhigh") && text.contains("max"),
            "{text}"
        );

        type_str(&mut s, "/thinking xhigh");
        assert_eq!(
            s.handle_key(key(KeyCode::Enter)),
            [Effect::SetThinking(ThinkingLevel::XHigh)]
        );
        assert_eq!(last_notice(&s), ("Thinking set to xhigh".into(), false));
    }

    #[test]
    fn thinking_levels_complete_from_the_popup_starting_on_the_current_one() {
        let selected = |s: &AppState| s.popup().unwrap()[s.popup_selected].0.clone();

        let mut s = state();
        s.thinking = ThinkingLevel::Medium;
        type_str(&mut s, "/thinking ");
        assert_eq!(selected(&s).name, "medium");
        assert!(selected(&s).description.ends_with("(current)"));
        s.handle_key(key(KeyCode::Down));
        assert_eq!(
            s.handle_key(key(KeyCode::Enter)),
            [Effect::SetThinking(ThinkingLevel::High)]
        );
        assert!(s.composer.is_empty());

        // Every level typed in full selects itself, even inside another name.
        for level in ThinkingLevel::ALL {
            type_str(&mut s, &format!("/thinking {level}"));
            assert_eq!(selected(&s).name, level.as_str());
            s.handle_key(key(KeyCode::Esc));
        }

        // Tab fills the value in without applying it.
        type_str(&mut s, "/thinking me");
        assert!(s.handle_key(key(KeyCode::Tab)).is_empty());
        assert_eq!(s.composer.text(), "/thinking medium");
        assert_eq!(s.thinking, ThinkingLevel::High);
    }

    #[test]
    fn enter_on_an_alias_runs_its_command() {
        for (typed, effect) in [
            ("/new", Effect::Clear),
            ("/switch", Effect::RequestModels),
            ("/exit", Effect::Quit),
        ] {
            let mut s = state();
            type_str(&mut s, typed);
            assert_eq!(s.handle_key(key(KeyCode::Enter)), [effect], "{typed}");
        }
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
        // Matching is fuzzy over what the picker shows, so loose hits are allowed;
        // the best one comes first.
        assert!(!picker(&s).matches().is_empty());
        assert_eq!(picker(&s).selected_model().unwrap().id, "claude-opus-5-5");

        let before = s.model.clone();
        let effects = s.handle_key(key(KeyCode::Enter));
        assert_eq!(
            effects,
            [Effect::SetModel(ModelRef::new(
                "anthropic",
                "claude-opus-5-5"
            ))]
        );
        assert!(matches!(s.overlay, Overlay::None));
        // The backend decides: until it confirms, nothing changes here.
        assert_eq!(s.model, before);
        let notices = s.entries.len();

        s.apply(AgentEvent::ModelChanged(ModelRef::new(
            "anthropic",
            "claude-opus-5-5",
        )));
        assert_eq!(s.model, Some(ModelRef::new("anthropic", "claude-opus-5-5")));
        assert_eq!(s.entries.len(), notices + 1);
        assert!(matches!(
            &s.entries.last().unwrap().kind,
            Kind::Notice { text, error: false } if text == "Model set to anthropic/claude-opus-5-5"
        ));
    }

    #[test]
    fn a_refused_switch_keeps_the_model_and_shows_the_reason() {
        let mut s = picker_state();
        let before = s.model.clone();
        s.apply(AgentEvent::Error(
            "cannot switch to work/m: not authenticated: not signed in to work".into(),
        ));
        assert_eq!(s.model, before);
        assert!(matches!(
            &s.entries.last().unwrap().kind,
            Kind::Notice { text, error: true } if text.contains("not signed in to work")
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
        assert_eq!(
            s.model,
            Some(ModelRef::new("anthropic", "claude-sonnet-5-5"))
        );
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

    #[test]
    fn project_context_notice_names_what_was_loaded() {
        let n = |instructions, skills| {
            project_context_notice(ProjectContextInfo {
                instructions,
                skills,
            })
        };
        assert_eq!(n(true, 0), "Loaded project instructions (AGENTS.md)");
        assert_eq!(
            n(true, 3),
            "Loaded project instructions (AGENTS.md) and 3 skills"
        );
        assert_eq!(
            n(true, 1),
            "Loaded project instructions (AGENTS.md) and 1 skill"
        );
        assert_eq!(n(false, 2), "Loaded 2 skills");
    }

    fn skilled() -> AppState {
        let mut s = state();
        s.skills = vec![SkillSummary {
            name: "pdf".into(),
            description: "Work with PDFs".into(),
            path: "/s/pdf/SKILL.md".into(),
        }];
        s
    }

    #[test]
    fn skill_command_shows_one_notice_and_sends_the_message_to_the_backend() {
        let mut s = skilled();
        type_str(&mut s, "/skill:pdf merge a and b");
        let effects = s.handle_key(key(KeyCode::Enter));
        assert_eq!(
            effects,
            [Effect::ActivateSkill {
                name: "pdf".into(),
                input: "merge a and b".into()
            }]
        );
        assert!(s.busy);
        let kinds: Vec<_> = s.entries.iter().map(|e| &e.kind).collect();
        assert!(
            matches!(kinds[0], Kind::Notice { text, error: false } if text == "Activated skill pdf")
        );
        assert!(matches!(kinds[1], Kind::User(t) if t == "merge a and b"));
    }

    #[test]
    fn a_bare_skill_command_activates_without_starting_a_turn() {
        let mut s = skilled();
        type_str(&mut s, "/skill:pdf");
        let effects = s.handle_key(key(KeyCode::Enter));
        assert_eq!(
            effects,
            [Effect::ActivateSkill {
                name: "pdf".into(),
                input: String::new()
            }]
        );
        assert!(!s.busy);
    }

    #[test]
    fn unknown_skills_are_an_error_and_send_nothing() {
        let mut s = skilled();
        type_str(&mut s, "/skill:nope hi");
        assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
        assert!(matches!(
            &s.entries[0].kind,
            Kind::Notice { error: true, .. }
        ));
    }

    #[test]
    fn skills_command_opens_the_list_and_history_shows_activations_as_notices() {
        let mut s = skilled();
        type_str(&mut s, "/skills");
        assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
        assert!(matches!(s.overlay, Overlay::Skills { .. }));

        let mut s = state();
        s.load_history(&[
            Message::activated_skill("pdf", "secret instructions"),
            Message::user("hello"),
        ]);
        match &s.entries[0].kind {
            Kind::Notice { text, .. } => assert_eq!(text, "Activated skill pdf"),
            _ => panic!("expected a notice"),
        }
        assert_eq!(s.entries.len(), 2);
    }

    #[test]
    fn popup_offers_skill_names_and_completes_instead_of_running_them() {
        let mut s = skilled();
        type_str(&mut s, "/skill:p");
        let names: Vec<_> = s
            .popup()
            .unwrap()
            .into_iter()
            .map(|(i, _)| i.name)
            .collect();
        assert_eq!(names, ["skill:pdf"]);

        // Enter completes (a message usually follows) and sends nothing.
        assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
        assert_eq!(s.composer.text(), "/skill:pdf ");
        assert!(s.popup().is_none());
        assert!(s.entries.is_empty());

        let mut s = skilled();
        type_str(&mut s, "/skill:");
        s.handle_key(key(KeyCode::Tab));
        assert_eq!(s.composer.text(), "/skill:pdf ");
    }
}

#[cfg(test)]
mod mcp_notice_tests {
    use super::*;

    fn e(name: &str, status: McpStatus) -> McpEntry {
        McpEntry {
            name: name.into(),
            status,
            tools: 1,
            command: String::new(),
            auth_env: None,
            oauth: false,
        }
    }

    #[test]
    fn welcome_notice_lists_up_to_three_connected_servers() {
        let c = |n: &str| e(n, McpStatus::Connected);
        assert_eq!(mcp_notice(&[]), None);
        assert_eq!(mcp_notice(&[e("a", McpStatus::Disabled)]), None);
        assert_eq!(
            mcp_notice(&[c("everything")]).as_deref(),
            Some("1 MCP connected (everything)")
        );
        assert_eq!(
            mcp_notice(&[c("a"), c("b"), c("c"), c("d")]).as_deref(),
            Some("4 MCPs connected (a, b, c, …)")
        );
    }

    #[test]
    fn welcome_notice_mentions_servers_still_connecting_or_needing_attention() {
        let notice = mcp_notice(&[
            e("a", McpStatus::Connected),
            e("b", McpStatus::Connecting),
            e("c", McpStatus::NeedsAuth),
            e("d", McpStatus::Failed("x".into())),
        ]);
        assert_eq!(
            notice.as_deref(),
            Some("1 MCP connected (a) · 1 connecting… · 2 need attention (/mcp)")
        );
        assert_eq!(
            mcp_notice(&[e("b", McpStatus::Connecting)]).as_deref(),
            Some("1 connecting…")
        );
    }

    #[test]
    fn loading_reports_whether_to_ask_again() {
        let mut s = AppState::new(&crate::TuiConfig {
            kinds: Vec::new(),
            model: Some(ModelRef::new("anthropic", "m")),
            thinking: Default::default(),
            session_id: "s".into(),
            cwd: ".".into(),
            history: Vec::new(),
            auth: Vec::new(),
            skills: Vec::new(),
        });
        assert!(s.mcp_loaded(vec![e("a", McpStatus::Connecting)]));
        assert!(!s.mcp_loaded(vec![e("a", McpStatus::Connected)]));
    }
}
