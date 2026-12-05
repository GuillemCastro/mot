//! Optional `~/.config/mot/config.toml`.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use mot_core::ThinkingLevel;
use serde::Deserialize;

/// Settings for `web_search` / `web_fetch`.
///
/// ```toml
/// [web]
/// model = "claude-haiku-5-5"        # model for the active provider (default: the session model)
///
/// [[web.providers]]                 # extra providers, tried after the active one
/// kind = "anthropic"
/// model = "claude-sonnet-5-5"
/// api_key_env = "MY_ANTHROPIC_KEY"  # optional; default: usual credential lookup
/// base_url = "https://..."          # optional
/// ```
#[derive(Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebConfig {
    pub model: Option<String>,
    #[serde(default)]
    pub providers: Vec<WebProviderConfig>,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebProviderConfig {
    /// Provider implementation; only `anthropic` exists today.
    pub kind: String,
    pub model: String,
    /// Environment variable holding this provider's API key or OAuth token.
    pub api_key_env: Option<String>,
    pub base_url: Option<String>,
}

#[derive(Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub model: Option<String>,
    pub max_turns: Option<u32>,
    /// Reasoning effort: `off`, `low`, `medium` or `high`.
    pub thinking: Option<ThinkingLevel>,
    #[serde(default)]
    pub web: WebConfig,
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
        let c: Config = toml::from_str("model = \"claude-opus-4-1\"\nmax_turns = 7\n").unwrap();
        assert_eq!(
            c,
            Config {
                model: Some("claude-opus-4-1".into()),
                max_turns: Some(7),
                ..Config::default()
            }
        );
    }

    #[test]
    fn thinking_level_parses_and_rejects_unknown_values() {
        let c: Config = toml::from_str("thinking = \"high\"").unwrap();
        assert_eq!(c.thinking, Some(ThinkingLevel::High));
        assert_eq!(toml::from_str::<Config>("").unwrap().thinking, None);
        assert!(toml::from_str::<Config>("thinking = \"extreme\"").is_err());
    }

    #[test]
    fn web_section_parses_model_override_and_extra_providers() {
        let c: Config = toml::from_str(
            r#"
            [web]
            model = "claude-haiku-5-5"

            [[web.providers]]
            kind = "anthropic"
            model = "claude-sonnet-5-5"
            api_key_env = "ANTHROPIC_API_KEY_WORK"
            base_url = "https://proxy.example.com"

            [[web.providers]]
            kind = "anthropic"
            model = "claude-opus-5-5"
            "#,
        )
        .unwrap();
        assert_eq!(c.web.model.as_deref(), Some("claude-haiku-5-5"));
        assert_eq!(
            c.web.providers,
            [
                WebProviderConfig {
                    kind: "anthropic".into(),
                    model: "claude-sonnet-5-5".into(),
                    api_key_env: Some("ANTHROPIC_API_KEY_WORK".into()),
                    base_url: Some("https://proxy.example.com".into()),
                },
                WebProviderConfig {
                    kind: "anthropic".into(),
                    model: "claude-opus-5-5".into(),
                    api_key_env: None,
                    base_url: None,
                },
            ]
        );
        // No [web] section at all is fine.
        assert_eq!(
            toml::from_str::<Config>("").unwrap().web,
            WebConfig::default()
        );
    }

    #[test]
    fn web_provider_entries_need_kind_and_model_and_reject_typos() {
        for bad in [
            "[[web.providers]]\nmodel = \"m\"",
            "[[web.providers]]\nkind = \"anthropic\"",
            "[web]\nmodle = \"m\"",
            "[[web.providers]]\nkind = \"anthropic\"\nmodel = \"m\"\nkey = \"x\"",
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
        std::fs::write(&bad, "max_turns = \"many\"").unwrap();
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
}
