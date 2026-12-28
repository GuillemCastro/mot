//! Optional `~/.config/mot/config.toml`.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use anyhow::{Context, Result};
use mot_core::{DEFAULT_MAX_PARALLEL_TOOLS, ThinkingLevel};
use serde::Deserialize;

/// Provider implementation a `[providers.<name>]` table uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Anthropic,
    #[serde(rename = "openai")]
    OpenAi,
}

impl Kind {
    /// Every kind `mot login` can add.
    pub const ALL: [Kind; 2] = [Kind::Anthropic, Kind::OpenAi];

    /// The value of `kind` in `config.toml`.
    pub fn id(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::OpenAi => "openai",
        }
    }

    pub fn from_id(id: &str) -> Option<Kind> {
        Self::ALL.into_iter().find(|k| k.id() == id)
    }

    /// Shown in the login picker.
    pub fn label(self) -> &'static str {
        match self {
            Self::Anthropic => "Anthropic",
            Self::OpenAi => "OpenAI",
        }
    }

    /// Whether the kind offers a browser login besides API keys. Not for
    /// OpenAI-compatible servers (an `openai` kind with a `base_url`).
    pub fn supports_oauth(self) -> bool {
        match self {
            Self::Anthropic | Self::OpenAi => true,
        }
    }

    /// Which browser login it offers.
    pub fn oauth_kind(self) -> mot_providers::OAuthKind {
        match self {
            Self::Anthropic => mot_providers::OAuthKind::Anthropic,
            Self::OpenAi => mot_providers::OAuthKind::ChatGpt,
        }
    }

    /// The browser login, as offered in pickers.
    pub fn oauth_label(self) -> &'static str {
        match self {
            Self::Anthropic => "Claude Pro/Max account",
            Self::OpenAi => "ChatGPT Plus/Pro account",
        }
    }

    /// Whether this kind has native page fetch.
    pub fn supports_web_fetch(self) -> bool {
        self == Self::Anthropic
    }

    /// Model for web requests when neither `web_search_model` nor an active
    /// session on the same provider names one.
    pub fn default_web_model(self) -> &'static str {
        match self {
            Self::Anthropic => "claude-haiku-5-5",
            Self::OpenAi => "gpt-6-luna",
        }
    }
}

/// Request and stream format of an `openai` provider's server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WireApi {
    Responses,
    Chat,
}

/// Credentials a provider needs, when it needs none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AuthMode {
    /// A keyless server (for example a local one): nothing is sent.
    None,
}

/// One named provider. The name is its identity: the `<provider>` of
/// `<provider>/<model>` and its keyring account.
///
/// ```toml
/// [providers.work-claude]
/// kind = "anthropic"
/// base_url = "https://proxy.example.com"   # optional
/// api_key_env = "WORK_CLAUDE_KEY"          # optional; the keyring is preferred
/// web_search_model = "claude-haiku-5-5"    # optional; model for web_search / web_fetch
///
/// [providers.ollama]
/// kind = "openai"
/// base_url = "http://localhost:11434/v1"   # unset = api.openai.com
/// wire_api = "responses"                   # optional; "chat" when base_url is set
/// auth = "none"                            # keyless servers
///
/// [providers.ollama.models."qwen3:8b"]     # optional; listed even if the server omits it
/// context_window = 40960
/// max_output_tokens = 8192
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderConfig {
    pub kind: Kind,
    pub base_url: Option<String>,
    /// Environment variable holding this provider's API key or OAuth token.
    /// Wins over the keyring.
    pub api_key_env: Option<String>,
    /// A model of this provider, without the `<provider>/` prefix.
    pub web_search_model: Option<String>,
    /// OpenAI only. Custom Responses endpoints must opt in.
    pub web_search: Option<bool>,
    /// `openai` only. Defaults to `responses` without a `base_url`, else `chat`.
    pub wire_api: Option<WireApi>,
    /// `openai` only. `none` for servers that need no key.
    pub auth: Option<AuthMode>,
    /// Per-model limits, by bare model id. These models are always listed.
    #[serde(default)]
    pub models: BTreeMap<String, ModelConfig>,
}

/// `[providers.<name>.models."<id>"]`: limits that win over what the server
/// reports (or fill in what it does not).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub context_window: Option<u32>,
    pub max_output_tokens: Option<u32>,
}

impl ProviderConfig {
    /// A provider of `kind` with every option at its default.
    pub fn of(kind: Kind) -> Self {
        Self {
            kind,
            base_url: None,
            api_key_env: None,
            web_search_model: None,
            web_search: None,
            wire_api: None,
            auth: None,
            models: BTreeMap::new(),
        }
    }
}

/// How long conversations are summarized.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CompactionSettings {
    /// Compact without being asked: when the context is nearly full, or when
    /// it is large and the prompt cache has expired.
    pub auto: bool,
    /// `<provider>/<model>` that writes the summary. Defaults to the active model.
    pub model: Option<String>,
}

impl Default for CompactionSettings {
    fn default() -> Self {
        Self {
            auto: true,
            model: None,
        }
    }
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// `<provider>/<model>`.
    pub model: Option<String>,
    /// Tool calls from one response that may run at once.
    #[serde(default = "default_max_parallel_tools")]
    pub max_parallel_tools: NonZeroUsize,
    /// Reasoning effort: `off`, `low`, `medium`, `high`, `xhigh` or `max`.
    pub thinking: Option<ThinkingLevel>,
    #[serde(default)]
    pub compaction: CompactionSettings,
    /// Named providers, alphabetical by name. There are no built-in ones.
    #[serde(default)]
    pub providers: BTreeMap<String, ProviderConfig>,
}

fn default_max_parallel_tools() -> NonZeroUsize {
    DEFAULT_MAX_PARALLEL_TOOLS
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model: None,
            max_parallel_tools: DEFAULT_MAX_PARALLEL_TOOLS,
            thinking: None,
            compaction: CompactionSettings::default(),
            providers: BTreeMap::new(),
        }
    }
}

impl Config {
    /// Load from the default location; a missing file yields defaults.
    pub fn load() -> Result<Self> {
        match config_path(
            std::env::var_os("XDG_CONFIG_HOME"),
            std::env::var_os("HOME"),
        ) {
            Some(path) => Self::load_from(&path),
            None => Ok(Self::default()),
        }
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e).with_context(|| format!("cannot read {}", path.display())),
        };
        toml::from_str(&text).with_context(|| format!("invalid config {}", path.display()))
    }
}

/// `$XDG_CONFIG_HOME/mot/config.toml`, else `$HOME/.config/mot/config.toml`.
fn config_path(xdg: Option<OsString>, home: Option<OsString>) -> Option<PathBuf> {
    let base = match xdg.filter(|v| !v.is_empty()) {
        Some(x) => PathBuf::from(x),
        None => PathBuf::from(home?).join(".config"),
    };
    Some(base.join("mot").join("config.toml"))
}

/// The default `config.toml` location.
pub fn default_path() -> Option<PathBuf> {
    config_path(
        std::env::var_os("XDG_CONFIG_HOME"),
        std::env::var_os("HOME"),
    )
}

/// `mcp.toml`, next to `config.toml`.
pub fn mcp_config_path() -> Option<PathBuf> {
    config_path(
        std::env::var_os("XDG_CONFIG_HOME"),
        std::env::var_os("HOME"),
    )
    .map(|p| p.with_file_name("mcp.toml"))
}

/// `$XDG_DATA_HOME/mot`, else `~/.local/share/mot`.
pub fn data_dir() -> Option<PathBuf> {
    let base = match std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        Some(x) => PathBuf::from(x),
        None => PathBuf::from(std::env::var_os("HOME")?).join(".local/share"),
    };
    Some(base.join("mot"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_known_keys() {
        let c: Config =
            toml::from_str("model = \"claude-opus-4-1\"\nthinking = \"low\"\n").unwrap();
        assert_eq!(
            c,
            Config {
                model: Some("claude-opus-4-1".into()),
                thinking: Some(ThinkingLevel::Low),
                ..Config::default()
            }
        );
    }

    #[test]
    fn compaction_is_automatic_unless_turned_off() {
        let c: Config = toml::from_str("[compaction]\nmodel = \"p/m\"").unwrap();
        assert_eq!(c.compaction.model.as_deref(), Some("p/m"));
        assert!(c.compaction.auto);
        assert!(toml::from_str::<Config>("").unwrap().compaction.auto);
        let c: Config = toml::from_str("[compaction]\nauto = false").unwrap();
        assert!(!c.compaction.auto);
    }

    #[test]
    fn max_parallel_tools_defaults_and_rejects_zero() {
        let c: Config = toml::from_str("max_parallel_tools = 2").unwrap();
        assert_eq!(c.max_parallel_tools.get(), 2);
        assert_eq!(
            toml::from_str::<Config>("").unwrap().max_parallel_tools,
            DEFAULT_MAX_PARALLEL_TOOLS
        );
        assert!(toml::from_str::<Config>("max_parallel_tools = 0").is_err());
        assert!(toml::from_str::<Config>("max_parallel_tools = -1").is_err());
    }

    #[test]
    fn thinking_level_parses_and_rejects_unknown_values() {
        let c: Config = toml::from_str("thinking = \"high\"").unwrap();
        assert_eq!(c.thinking, Some(ThinkingLevel::High));
        assert_eq!(toml::from_str::<Config>("").unwrap().thinking, None);
        assert!(toml::from_str::<Config>("thinking = \"extreme\"").is_err());
    }

    #[test]
    fn providers_parse_in_alphabetical_order_with_optional_fields() {
        let c: Config = toml::from_str(
            r#"
            [providers.work-claude]
            kind = "anthropic"
            base_url = "https://proxy.example.com"
            api_key_env = "WORK_KEY"
            web_search_model = "claude-haiku-5-5"

            [providers.personal]
            kind = "anthropic"
            "#,
        )
        .unwrap();
        let names: Vec<&str> = c.providers.keys().map(String::as_str).collect();
        assert_eq!(names, ["personal", "work-claude"]);
        assert_eq!(
            c.providers["work-claude"],
            ProviderConfig {
                kind: Kind::Anthropic,
                base_url: Some("https://proxy.example.com".into()),
                api_key_env: Some("WORK_KEY".into()),
                web_search_model: Some("claude-haiku-5-5".into()),
                web_search: None,
                wire_api: None,
                auth: None,
                models: Default::default(),
            }
        );
        assert_eq!(c.providers["personal"].base_url, None);
        assert!(toml::from_str::<Config>("").unwrap().providers.is_empty());
    }

    #[test]
    fn per_model_limits_parse_and_reject_typos() {
        let c: Config = toml::from_str(
            r#"
            [providers.local]
            kind = "openai"
            base_url = "http://localhost:11434/v1"

            [providers.local.models."qwen3:8b"]
            context_window = 40960
            "#,
        )
        .unwrap();
        assert_eq!(
            c.providers["local"].models["qwen3:8b"],
            ModelConfig {
                context_window: Some(40960),
                max_output_tokens: None,
            }
        );
        assert!(
            toml::from_str::<Config>(
                "[providers.x]\nkind = \"openai\"\n[providers.x.models.m]\ncontext = 1"
            )
            .is_err()
        );
    }

    #[test]
    fn provider_tables_need_a_known_kind_and_reject_typos() {
        for bad in [
            "[providers.x]",
            "[providers.x]\nkind = \"gemini\"",
            "[providers.x]\nkind = \"anthropic\"\nkey = \"x\"",
        ] {
            assert!(toml::from_str::<Config>(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn typos_are_rejected_not_ignored() {
        assert!(toml::from_str::<Config>("modle = \"x\"").is_err());
    }

    #[test]
    fn missing_file_is_defaults_but_broken_file_is_an_error_naming_the_path() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("nope.toml");
        assert_eq!(Config::load_from(&missing).unwrap(), Config::default());

        let bad = dir.path().join("config.toml");
        std::fs::write(&bad, "max_parallel_tools = \"many\"").unwrap();
        let err = format!("{:#}", Config::load_from(&bad).unwrap_err());
        assert!(err.contains("config.toml"), "{err}");
    }

    #[test]
    fn path_prefers_xdg_then_home() {
        assert_eq!(
            config_path(Some("/x".into()), Some("/h".into())),
            Some(PathBuf::from("/x/mot/config.toml"))
        );
        assert_eq!(
            config_path(Some("".into()), Some("/h".into())),
            Some(PathBuf::from("/h/.config/mot/config.toml"))
        );
        assert_eq!(config_path(None, None), None);
    }

    #[test]
    fn openai_providers_take_wire_api_and_auth() {
        let c: Config = toml::from_str(
            r#"
            [providers.openai]
            kind = "openai"

            [providers.ollama]
            kind = "openai"
            base_url = "http://localhost:11434/v1"
            wire_api = "responses"
            auth = "none"
            "#,
        )
        .unwrap();
        assert_eq!(c.providers["openai"], ProviderConfig::of(Kind::OpenAi));
        let ollama = &c.providers["ollama"];
        assert_eq!(ollama.wire_api, Some(WireApi::Responses));
        assert_eq!(ollama.auth, Some(AuthMode::None));
        assert_eq!(
            ollama.base_url.as_deref(),
            Some("http://localhost:11434/v1")
        );
    }

    #[test]
    fn unknown_wire_apis_and_auth_modes_are_rejected() {
        for bad in ["wire_api = \"graphql\"", "auth = \"basic\""] {
            let text = format!("[providers.x]\nkind = \"openai\"\n{bad}\n");
            assert!(toml::from_str::<Config>(&text).is_err(), "{bad}");
        }
    }
}
