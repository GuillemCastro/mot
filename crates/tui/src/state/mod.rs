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
                let label = |tokens| {
                    crate::render::format_tokens(u32::try_from(tokens).unwrap_or(u32::MAX))
                };
                self.push_notice(
                    format!(
                        "Context compacted: about {} to {} tokens",
                        label(before),
                        label(after)
                    ),
                    false,
                );
                // An estimate until the next request reports the real size.
                self.stats.latest_in = Some(after as u64);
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
mod tests;

#[cfg(test)]
mod mcp_notice_tests;
