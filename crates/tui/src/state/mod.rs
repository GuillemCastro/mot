//! UI state and its reducers. Everything here is synchronous and free of I/O,
//! so behavior is testable without a terminal: `AgentEvent`s go through
//! [`AppState::apply`], input through [`AppState::handle_key`] /
//! [`AppState::handle_paste`], and anything that must reach the backend comes
//! out as an [`Effect`].

use std::time::{Duration, Instant};

use mot_core::{
    AgentEvent, Message, ModelInfo, ModelRef, ProjectContextInfo, ThinkingLevel, ToolSpec, Usage,
};

use crate::commands::Command;
use crate::editor::Composer;
use crate::keymap::Keymap;
use crate::login::{AuthReply, LoginModal, LogoutModal, ReqIds};
use crate::mcp::{McpModal, McpReply};
use crate::stats::Stats;
use crate::status;
use crate::{
    AuthEntry, McpAction, McpEntry, McpStatus, OAuthStart, ProviderKind, Secret, SkillSummary,
    TuiConfig,
};

mod entries;
mod input;
mod picker;

pub use entries::{Entries, Entry, EntryId, Kind, ToolEntry, ToolStatus};
pub use picker::ModelPicker;

/// Shown in place of the model while no provider is configured.
pub const NO_PROVIDER: &str = "No provider. Run /login to add one";
/// Shown on startup when the active provider has no credential.
const NOT_SIGNED_IN: &str = "Not signed in. Type /login to authenticate.";
const HINT_TTL: Duration = Duration::from_secs(3);
/// How often the git branch in the status bar is re-read.
const BRANCH_REFRESH: Duration = Duration::from_secs(3);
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
    pub entries: Entries,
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

/// One-line note on what the project context message carries.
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
            entries: Entries::default(),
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

    pub fn push_notice(&mut self, text: impl Into<String>, error: bool) {
        self.entries.push_notice(text, error);
    }

    /// Rebuild the transcript from stored messages (`--resume`).
    pub fn load_history(&mut self, messages: &[Message]) {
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
        self.entries.load(messages);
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
                self.entries.push_assistant_text(text);
            }
            AgentEvent::ThinkingDelta(text) => {
                self.stats.delta();
                self.busy = true;
                self.entries.push_thinking(text);
            }
            AgentEvent::ToolCallStarted { id, name, input } => {
                self.stats.tool_started(&id, &name);
                self.entries.tool_started(id, name, input);
            }
            AgentEvent::ToolProgress { id, output } => {
                self.entries.tool_progress(&id, output);
            }
            AgentEvent::ToolCallFinished {
                id,
                output,
                is_error,
            } => {
                self.stats.tool_finished(&id, is_error);
                self.entries.tool_finished(&id, output, is_error);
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
                self.entries.run_finished();
            }
        }
    }

    fn page(&self) -> isize {
        self.view.overlay_rows.saturating_sub(1).max(1) as isize
    }

    // ---- ticking ----------------------------------------------------------

    /// Anything on screen that animates (spinners).
    pub fn is_animating(&self) -> bool {
        self.busy || self.entries.any_tool_running()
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
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod mcp_notice_tests;
