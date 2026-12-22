//! Adding a `[providers.<name>]` table to `config.toml` for the login picker:
//! name derivation and validation, and an append-only write.

use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, bail};
use mot_providers::credentials::normalize_provider;

use crate::config::{AuthMode, Kind, ProviderConfig};

/// Login picker id of the OpenAI-compatible type. It is not a config `kind`:
/// it writes `kind = "openai"` with a `base_url`.
pub const COMPATIBLE_ID: &str = "openai-compatible";
pub const COMPATIBLE_LABEL: &str = "OpenAI-compatible";

/// A provider the login is adding to `config.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewProvider {
    pub kind: Kind,
    /// Set for OpenAI-compatible servers.
    pub base_url: Option<String>,
    /// The server takes no key (`auth = "none"`).
    pub keyless: bool,
}

impl NewProvider {
    pub fn of(kind: Kind) -> Self {
        Self {
            kind,
            base_url: None,
            keyless: false,
        }
    }

    /// An OpenAI-compatible server at `base_url`, which must be http(s).
    pub fn compatible(base_url: &str, keyless: bool) -> Result<Self> {
        Ok(Self {
            kind: Kind::OpenAi,
            base_url: Some(check_base_url(base_url)?),
            keyless,
        })
    }

    /// The config the registry runs it with.
    pub fn config(&self) -> ProviderConfig {
        let mut spec = ProviderConfig::of(self.kind);
        spec.base_url = self.base_url.clone();
        spec.auth = self.keyless.then_some(AuthMode::None);
        spec
    }
}

/// `url` trimmed, without a trailing `/`, if it is an http(s) URL with a host.
pub fn check_base_url(url: &str) -> Result<String> {
    let url = url.trim().trim_end_matches('/');
    let host = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .map(|rest| rest.split(['/', '?', '#']).next().unwrap_or(""));
    match host {
        Some(h) if !h.is_empty() && !url.contains(char::is_whitespace) => Ok(url.to_string()),
        Some(_) => bail!("{url:?} has no host. Example: http://localhost:11434/v1"),
        None => {
            bail!("the URL must start with http:// or https://. Example: http://localhost:11434/v1")
        }
    }
}

/// `name` unchanged if it is a valid provider name: lowercase letters, digits,
/// `.`, `_` or `-`, no `/`, no spaces.
pub fn valid_name(name: &str) -> Option<String> {
    normalize_provider(name).ok().filter(|n| n == name)
}

/// A provider name taken from an endpoint's host. Shared with `/login`.
pub use mot_tui::name_from_url;

/// A TOML basic string. JSON string escapes are valid TOML ones.
fn quoted(s: &str) -> String {
    serde_json::Value::String(s.to_string()).to_string()
}

/// The `[providers.<name>]` table text. Keys with dots are quoted so they do
/// not turn into nested tables.
fn table(name: &str, new: &NewProvider) -> String {
    let key = if name.contains('.') {
        format!("\"{name}\"")
    } else {
        name.to_string()
    };
    let mut text = format!("[providers.{key}]\nkind = \"{}\"\n", new.kind.id());
    if let Some(url) = &new.base_url {
        text.push_str(&format!("base_url = {}\n", quoted(url)));
    }
    if new.keyless {
        text.push_str("auth = \"none\"\n");
    }
    text
}

/// Append a provider table to the config at `path`, creating the file and its
/// directory when missing. The file is parsed first so a name that is already
/// defined fails instead of corrupting it. Existing text is never rewritten.
pub fn append_provider(path: &Path, name: &str, new: &NewProvider) -> Result<()> {
    let existing = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e).with_context(|| format!("cannot read {}", path.display())),
    };
    let parsed: toml::Table =
        toml::from_str(&existing).with_context(|| format!("invalid config {}", path.display()))?;
    if parsed
        .get("providers")
        .and_then(|p| p.as_table())
        .is_some_and(|p| p.contains_key(name))
    {
        bail!("provider {name:?} is already defined in {}", path.display());
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    }
    let mut text = String::new();
    if !existing.is_empty() {
        if !existing.ends_with('\n') {
            text.push('\n');
        }
        text.push('\n');
    }
    text.push_str(&table(name, new));
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)
        .with_context(|| format!("cannot write {}", path.display()))?;
    file.write_all(text.as_bytes())
        .with_context(|| format!("cannot write {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    #[test]
    fn invalid_names_are_rejected_not_fixed() {
        assert_eq!(valid_name("my-claude").as_deref(), Some("my-claude"));
        for bad in ["", "a/b", "Work", "my claude", " x", "-x"] {
            assert_eq!(valid_name(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn append_creates_a_missing_file_and_directory() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mot/config.toml");
        append_provider(&path, "work", &NewProvider::of(Kind::Anthropic)).unwrap();
        let config = Config::load_from(&path).unwrap();
        assert_eq!(config.providers["work"].kind, Kind::Anthropic);
    }

    #[test]
    fn append_keeps_existing_text_and_comments_byte_for_byte() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let original =
            "# my settings\nmax_parallel_tools = 7   # keep\n\n[providers.a]\nkind = \"anthropic\"";
        std::fs::write(&path, original).unwrap();
        append_provider(&path, "b.c", &NewProvider::of(Kind::Anthropic)).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with(original), "{text}");
        let config = Config::load_from(&path).unwrap();
        assert_eq!(config.max_parallel_tools.get(), 7);
        assert!(config.providers.contains_key("a") && config.providers.contains_key("b.c"));
    }

    #[test]
    fn append_refuses_a_name_already_defined_and_a_broken_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        append_provider(&path, "work", &NewProvider::of(Kind::Anthropic)).unwrap();
        let before = std::fs::read_to_string(&path).unwrap();
        let err = append_provider(&path, "work", &NewProvider::of(Kind::Anthropic)).unwrap_err();
        assert!(err.to_string().contains("already defined"), "{err}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), before);

        std::fs::write(&path, "= broken").unwrap();
        assert!(append_provider(&path, "x", &NewProvider::of(Kind::Anthropic)).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "= broken");
    }

    #[test]
    fn an_openai_compatible_server_is_written_with_its_url_and_auth() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let keyless = NewProvider::compatible("http://localhost:11434/v1/", true).unwrap();
        append_provider(&path, "localhost", &keyless).unwrap();
        let keyed = NewProvider::compatible("https://openrouter.ai/api/v1", false).unwrap();
        append_provider(&path, "openrouter", &keyed).unwrap();
        let config = Config::load_from(&path).unwrap();
        assert_eq!(config.providers["localhost"], keyless.config());
        assert_eq!(
            config.providers["localhost"].base_url.as_deref(),
            Some("http://localhost:11434/v1")
        );
        assert_eq!(config.providers["localhost"].auth, Some(AuthMode::None));
        assert_eq!(config.providers["openrouter"], keyed.config());
        assert_eq!(config.providers["openrouter"].auth, None);
    }

    #[test]
    fn base_urls_must_be_http_with_a_host() {
        assert_eq!(
            check_base_url(" https://openrouter.ai/api/v1/ ").unwrap(),
            "https://openrouter.ai/api/v1"
        );
        for bad in ["", "localhost:11434", "ftp://x", "http://", "http://a b"] {
            assert!(check_base_url(bad).is_err(), "{bad:?}");
        }
    }
}
