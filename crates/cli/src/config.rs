//! Optional `~/.config/mot/config.toml`.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

#[derive(Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub model: Option<String>,
    pub max_turns: Option<u32>,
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
                max_turns: Some(7)
            }
        );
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
