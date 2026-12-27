//! `mot-tui`: `ratatui` interface driven strictly by `mot_core::AgentEvent`s.
//!
//! The TUI knows nothing about providers or tools. It consumes an
//! `AgentEvent` stream and talks back through `UiCommand`s; whoever owns the
//! agent loop (the `mot` binary) implements the other side of both channels.

mod app;
mod commands;
mod editor;
mod fuzzy;
mod header;
mod highlight;
mod inline;
mod keymap;
mod login;
mod markdown;
mod mcp;
mod render;
mod state;
mod stats;
mod status;
mod terminal;
mod transcript;

use std::path::PathBuf;

use mot_core::{Message, ModelInfo, ModelRef, ThinkingLevel, ToolSpec};
use tokio::sync::oneshot;

pub use app::run;
pub use login::name_from_url;

/// Everything the TUI needs to start.
pub struct TuiConfig {
    /// Active model, shown in the status bar and marked in `/model`.
    /// `None` until a model has been selected.
    pub model: Option<ModelRef>,
    /// Active thinking level, reported by `/thinking`.
    pub thinking: ThinkingLevel,
    pub session_id: String,
    /// Working directory, for the status bar's directory and git branch.
    pub cwd: PathBuf,
    /// Conversation to show on startup (`--resume`).
    pub history: Vec<Message>,
    /// Current credential status of every configured provider.
    pub auth: Vec<AuthEntry>,
    /// Provider kinds `/login` can add.
    pub kinds: Vec<ProviderKind>,
    /// Skills found at startup, listed by `/skills` and activated by
    /// `/skill:<name>`.
    pub skills: Vec<SkillSummary>,
}

/// A skill as the UI knows it: enough to list and to validate `/skill:<name>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillSummary {
    pub name: String,
    pub description: String,
    /// Path to the `SKILL.md` file.
    pub path: PathBuf,
}

/// Requests from the UI to the backend that owns the agent loop.
#[derive(Debug)]
pub enum UiCommand {
    /// Start a turn with this user message.
    Submit(String),
    /// Load a skill's instructions into the conversation, hidden from the
    /// user. A non-empty `input` is then sent as the user's message and starts
    /// a turn; otherwise nothing runs and the skill applies to the next message.
    ActivateSkill { name: String, input: String },
    /// Summarize the older part of the conversation for the model. `focus` may
    /// be empty. Runs like a turn: it can be cancelled and ends the same way.
    Compact { focus: String },
    /// Cancel the turn in flight, if any.
    Cancel,
    /// Use this model for subsequent turns.
    SetModel(ModelRef),
    /// Use this thinking level for subsequent turns.
    SetThinking(ThinkingLevel),
    /// Drop the conversation and start a new session; replies with its id.
    Clear { reply: oneshot::Sender<String> },
    /// List selectable models (backs `/model`).
    ListModels {
        reply: oneshot::Sender<Result<Vec<ModelInfo>, String>>,
    },
    /// List registered tools (backs `/tools`).
    ListTools {
        reply: oneshot::Sender<Vec<ToolSpec>>,
    },
    /// Current credential status of every known provider (backs `/logout`).
    AuthStatus {
        reply: oneshot::Sender<Vec<AuthEntry>>,
    },
    /// Store an API key, adding the provider first if `new_kind` is set. Replies with the refreshed status of all providers.
    SaveApiKey {
        provider: String,
        /// Set when `provider` does not exist yet: its kind id. The backend
        /// adds it to the configuration once the login succeeded.
        new_kind: Option<String>,
        /// With `new_kind`, for kinds that ask for a base URL.
        base_url: Option<String>,
        key: Secret,
        reply: oneshot::Sender<Result<Vec<AuthEntry>, String>>,
    },
    /// Add a provider that needs no key (a keyless OpenAI-compatible server).
    /// Replies with the refreshed status of all providers.
    AddKeyless {
        provider: String,
        kind: String,
        base_url: String,
        reply: oneshot::Sender<Result<Vec<AuthEntry>, String>>,
    },
    /// Start a browser OAuth flow; the backend also opens the browser.
    BeginOAuth {
        provider: String,
        new_kind: Option<String>,
        reply: oneshot::Sender<Result<OAuthStart, String>>,
    },
    /// Wait for the browser to reach the backend's listener, then finish the
    /// OAuth flow. Fails once the code is pasted or the flow is cancelled.
    AwaitOAuth {
        provider: String,
        new_kind: Option<String>,
        start: OAuthStart,
        reply: oneshot::Sender<Result<Vec<AuthEntry>, String>>,
    },
    /// Forget the OAuth flow in progress (the user went back).
    CancelOAuth,
    /// Finish an OAuth flow with the pasted redirected URL or `CODE#STATE`.
    CompleteOAuth {
        provider: String,
        new_kind: Option<String>,
        start: OAuthStart,
        pasted: Secret,
        reply: oneshot::Sender<Result<Vec<AuthEntry>, String>>,
    },
    /// Current state of every configured MCP server (backs `/mcp`).
    ListMcp {
        reply: oneshot::Sender<Vec<McpEntry>>,
    },
    /// Change an MCP server. Replies once it has settled (connected, failed, ...)
    /// with the refreshed list.
    McpAction {
        name: String,
        action: McpAction,
        reply: oneshot::Sender<Result<Vec<McpEntry>, String>>,
    },
    /// Remove the stored credential of a provider.
    Logout {
        provider: String,
        reply: oneshot::Sender<Result<Vec<AuthEntry>, String>>,
    },
}

/// Connection state of an MCP server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpStatus {
    Disabled,
    Connecting,
    Connected,
    /// Needs a (new) secret or a browser sign-in.
    NeedsAuth,
    /// Waiting for the user to sign in at this URL.
    Authorizing(String),
    Failed(String),
}

/// An MCP server as `/mcp` lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpEntry {
    pub name: String,
    pub status: McpStatus,
    pub tools: usize,
    pub command: String,
    /// Name of the secret's environment variable; `Some` when the server
    /// can be re-authenticated.
    pub auth_env: Option<String>,
    /// The server signs in with OAuth in the browser (`McpAction::Authorize`).
    pub oauth: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpAction {
    Enable,
    Disable,
    Reconnect,
    /// Start the browser sign-in; replies once its URL is known.
    Authorize,
    /// Finish the sign-in with the URL the browser was redirected to.
    SubmitRedirect(Secret),
    /// Store this secret and reconnect.
    Authenticate(Secret),
}

/// Secret text. Its `Debug` output never contains the content.
#[derive(Clone, PartialEq, Eq)]
pub struct Secret(String);

impl Secret {
    pub fn new(s: impl Into<String>) -> Self {
        Self(s.into())
    }

    pub fn expose(&self) -> &str {
        &self.0
    }

    pub(crate) fn push(&mut self, c: char) {
        self.0.push(c);
    }

    pub(crate) fn pop(&mut self) {
        self.0.pop();
    }

    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn char_count(&self) -> usize {
        self.0.chars().count()
    }

    /// Move the content out, leaving this secret empty.
    pub(crate) fn take(&mut self) -> Secret {
        Secret(std::mem::take(&mut self.0))
    }
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("<redacted>")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CredentialKind {
    OAuth,
    ApiKey,
}

/// Where a provider's credential comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthSource {
    Keyring(CredentialKind),
    Env,
    None,
}

/// A kind of provider the user can add from `/login`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderKind {
    /// Id used in `config.toml`, e.g. `anthropic`.
    pub id: String,
    /// Shown in lists, e.g. `Anthropic`.
    pub label: String,
    /// Whether it offers a browser login besides API keys.
    pub oauth: bool,
    /// The browser login, as offered (`ChatGPT Plus/Pro account`).
    pub oauth_label: String,
    /// Adding one asks for the server's base URL, then whether it needs a
    /// key (OpenAI-compatible servers).
    pub base_url: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthEntry {
    /// Name of the configured provider.
    pub provider: String,
    /// Id of its [`ProviderKind`]. Empty for a stored login whose provider is
    /// no longer configured, which only `/logout` shows.
    pub kind: String,
    pub source: AuthSource,
}

impl AuthEntry {
    /// Short status-bar label.
    pub fn badge(&self) -> &'static str {
        match self.source {
            AuthSource::Keyring(CredentialKind::ApiKey) => "api-key",
            AuthSource::Keyring(CredentialKind::OAuth) => "oauth",
            AuthSource::Env => "env",
            AuthSource::None => "no-auth",
        }
    }
}

/// A started OAuth flow: what to show the user. The backend keeps the
/// secrets and finds the login again by `state`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OAuthStart {
    pub auth_url: String,
    pub state: String,
    /// The backend listens for the browser's redirect: wait for it with
    /// `AwaitOAuth`, or let the user paste the redirected URL.
    pub listening: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn badges_follow_the_credential_source() {
        let badge = |source| {
            AuthEntry {
                provider: "p".into(),
                kind: "anthropic".into(),
                source,
            }
            .badge()
        };
        assert_eq!(badge(AuthSource::Keyring(CredentialKind::OAuth)), "oauth");
        assert_eq!(
            badge(AuthSource::Keyring(CredentialKind::ApiKey)),
            "api-key"
        );
        assert_eq!(badge(AuthSource::Env), "env");
        assert_eq!(badge(AuthSource::None), "no-auth");
    }

    #[test]
    fn debug_output_never_contains_secrets() {
        let secret = Secret::new("sk-ant-very-secret");
        assert_eq!(format!("{secret:?}"), "<redacted>");
    }
}
