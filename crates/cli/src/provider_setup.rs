//! Adding a `[providers.<name>]` table to `config.toml` for the login picker:
//! name derivation and validation, and an append-only write.

use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, bail};
use mot_providers::credentials::normalize_provider;

use crate::config::Kind;

/// `name` unchanged if it is a valid provider name: lowercase letters, digits,
/// `.`, `_` or `-`, no `/`, no spaces.
pub fn valid_name(name: &str) -> Option<String> {
    normalize_provider(name).ok().filter(|n| n == name)
}

/// A provider name taken from an endpoint's host: `api.` and `www.` and the
/// TLD are dropped (`openrouter.ai` gives `openrouter`, `localhost` gives
/// `localhost`). IP addresses give nothing.
// Used by the OpenAI-compatible type, which arrives with the OpenAI provider.
#[cfg_attr(not(test), allow(dead_code))]
pub fn name_from_url(url: &str) -> Option<String> {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let authority = rest.split(['/', '?', '#']).next()?;
    let authority = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    if authority.starts_with('[') {
        return None; // IPv6
    }
    let host = authority.split(':').next()?.to_ascii_lowercase();
    if host.is_empty() || host.chars().all(|c| c.is_ascii_digit() || c == '.') {
        return None; // empty or IPv4
    }
    let mut labels: Vec<&str> = host.split('.').filter(|l| !l.is_empty()).collect();
    while labels.len() > 1 && matches!(labels[0], "api" | "www") {
        labels.remove(0);
    }
    if labels.len() > 1 {
        labels.pop(); // TLD
    }
    valid_name(labels.last()?)
}

/// The `[providers.<name>]` table text. Keys with dots are quoted so they do
/// not turn into nested tables.
fn table(name: &str, kind: Kind) -> String {
    let key = if name.contains('.') {
        format!("\"{name}\"")
    } else {
        name.to_string()
    };
    let kind = match kind {
        Kind::Anthropic => "anthropic",
    };
    format!("[providers.{key}]\nkind = \"{kind}\"\n")
}

/// Append a provider table to the config at `path`, creating the file and its
/// directory when missing. The file is parsed first so a name that is already
/// defined fails instead of corrupting it. Existing text is never rewritten.
pub fn append_provider(path: &Path, name: &str, kind: Kind) -> Result<()> {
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
    text.push_str(&table(name, kind));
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
    fn names_are_derived_from_the_host() {
        let n = |u| name_from_url(u);
        assert_eq!(
            n("https://openrouter.ai/api/v1").as_deref(),
            Some("openrouter")
        );
        assert_eq!(n("https://api.openai.com/v1").as_deref(), Some("openai"));
        assert_eq!(n("https://www.example.co").as_deref(), Some("example"));
        assert_eq!(n("http://localhost:11434/v1").as_deref(), Some("localhost"));
        assert_eq!(n("https://user:pw@Api.Groq.com").as_deref(), Some("groq"));
        assert_eq!(n("http://192.168.1.5:8000/v1"), None);
        assert_eq!(n("http://[::1]:8000"), None);
        assert_eq!(n(""), None);
    }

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
        append_provider(&path, "work", Kind::Anthropic).unwrap();
        let config = Config::load_from(&path).unwrap();
        assert_eq!(config.providers["work"].kind, Kind::Anthropic);
    }

    #[test]
    fn append_keeps_existing_text_and_comments_byte_for_byte() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let original =
            "# my settings\nmax_turns = 7   # keep\n\n[providers.a]\nkind = \"anthropic\"";
        std::fs::write(&path, original).unwrap();
        append_provider(&path, "b.c", Kind::Anthropic).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with(original), "{text}");
        let config = Config::load_from(&path).unwrap();
        assert_eq!(config.max_turns, Some(7));
        assert!(config.providers.contains_key("a") && config.providers.contains_key("b.c"));
    }

    #[test]
    fn append_refuses_a_name_already_defined_and_a_broken_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        append_provider(&path, "work", Kind::Anthropic).unwrap();
        let before = std::fs::read_to_string(&path).unwrap();
        let err = append_provider(&path, "work", Kind::Anthropic).unwrap_err();
        assert!(err.to_string().contains("already defined"), "{err}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), before);

        std::fs::write(&path, "= broken").unwrap();
        assert!(append_provider(&path, "x", Kind::Anthropic).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "= broken");
    }
}
