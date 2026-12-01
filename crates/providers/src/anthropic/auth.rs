//! Credential discovery for the Anthropic API.
//!
//! Sources, first match wins:
//! 1. `ANTHROPIC_OAUTH_TOKEN` (subscription OAuth token)
//! 2. `ANTHROPIC_API_KEY` (Console key; a `sk-ant-oat…` value is treated as OAuth)
//! 3. `~/.claude/.credentials.json` (`claudeAiOauth.accessToken`, as written by Claude Code)
//!
//! Expired file tokens are reported, not refreshed.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Deserialize;

const OAUTH_PREFIX: &str = "sk-ant-oat";

#[derive(Clone, PartialEq, Eq)]
pub enum Credentials {
    /// Console key, sent as `x-api-key`.
    ApiKey(String),
    /// Subscription OAuth token, sent as `Authorization: Bearer`.
    OAuth(String),
}

impl Credentials {
    /// Classify a bare token by its prefix.
    pub fn from_token(token: impl Into<String>) -> Self {
        let token = token.into();
        if token.starts_with(OAUTH_PREFIX) {
            Self::OAuth(token)
        } else {
            Self::ApiKey(token)
        }
    }

    /// Resolve from the process environment and the user's home directory.
    pub fn resolve() -> Result<Self, AuthError> {
        let home = std::env::var_os("HOME").map(PathBuf::from);
        Self::resolve_with(&|k| std::env::var(k).ok(), home.as_deref(), now_millis())
    }

    pub(crate) fn resolve_with(
        env: &dyn Fn(&str) -> Option<String>,
        home: Option<&Path>,
        now_ms: u64,
    ) -> Result<Self, AuthError> {
        let var = |k: &str| {
            env(k)
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };

        if let Some(t) = var("ANTHROPIC_OAUTH_TOKEN") {
            return Ok(Self::OAuth(t));
        }
        if let Some(k) = var("ANTHROPIC_API_KEY") {
            return Ok(Self::from_token(k));
        }
        if let Some(home) = home {
            let path = home.join(".claude").join(".credentials.json");
            if let Some(token) = read_claude_file(&path, now_ms)? {
                return Ok(Self::OAuth(token));
            }
        }
        Err(AuthError::NotFound)
    }
}

/// Never prints the secret.
impl fmt::Debug for Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ApiKey(_) => f.write_str("Credentials::ApiKey(<redacted>)"),
            Self::OAuth(_) => f.write_str("Credentials::OAuth(<redacted>)"),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum AuthError {
    #[error(
        "no Anthropic credentials found: set ANTHROPIC_OAUTH_TOKEN or ANTHROPIC_API_KEY, \
         or log in with Claude Code (~/.claude/.credentials.json)"
    )]
    NotFound,
    #[error("cannot read {}: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
    #[error("cannot parse {}: {source}", path.display())]
    Parse {
        path: PathBuf,
        source: serde_json::Error,
    },
    #[error("{} has no claudeAiOauth.accessToken", path.display())]
    MissingToken { path: PathBuf },
    #[error("the Claude OAuth token in {} has expired; run `claude` to refresh it", path.display())]
    Expired { path: PathBuf },
}

#[derive(Deserialize)]
struct CredentialsFile {
    #[serde(rename = "claudeAiOauth")]
    oauth: Option<OAuthEntry>,
}

#[derive(Deserialize)]
struct OAuthEntry {
    #[serde(rename = "accessToken")]
    access_token: Option<String>,
    /// Unix milliseconds.
    #[serde(rename = "expiresAt")]
    expires_at: Option<u64>,
}

/// `Ok(None)` when the file does not exist.
fn read_claude_file(path: &Path, now_ms: u64) -> Result<Option<String>, AuthError> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(AuthError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    let file: CredentialsFile = serde_json::from_str(&text).map_err(|source| AuthError::Parse {
        path: path.to_path_buf(),
        source,
    })?;
    let entry = file.oauth.ok_or_else(|| AuthError::MissingToken {
        path: path.to_path_buf(),
    })?;
    let token = entry
        .access_token
        .filter(|t| !t.is_empty())
        .ok_or_else(|| AuthError::MissingToken {
            path: path.to_path_buf(),
        })?;
    if entry.expires_at.is_some_and(|exp| exp <= now_ms) {
        return Err(AuthError::Expired {
            path: path.to_path_buf(),
        });
    }
    Ok(Some(token))
}

fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let m: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k| m.get(k).cloned()
    }

    fn home_with_file(json: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join(".claude")).unwrap();
        std::fs::write(dir.path().join(".claude/.credentials.json"), json).unwrap();
        dir
    }

    #[test]
    fn oauth_env_beats_api_key_env() {
        let c = Credentials::resolve_with(
            &env(&[
                ("ANTHROPIC_OAUTH_TOKEN", "sk-ant-oat01-aaa"),
                ("ANTHROPIC_API_KEY", "sk-ant-api03-bbb"),
            ]),
            None,
            0,
        )
        .unwrap();
        assert_eq!(c, Credentials::OAuth("sk-ant-oat01-aaa".into()));
    }

    #[test]
    fn api_key_env_is_classified_by_prefix() {
        let key = Credentials::resolve_with(
            &env(&[("ANTHROPIC_API_KEY", " sk-ant-api03-x \n")]),
            None,
            0,
        )
        .unwrap();
        assert_eq!(key, Credentials::ApiKey("sk-ant-api03-x".into()));

        let oat =
            Credentials::resolve_with(&env(&[("ANTHROPIC_API_KEY", "sk-ant-oat01-x")]), None, 0)
                .unwrap();
        assert_eq!(oat, Credentials::OAuth("sk-ant-oat01-x".into()));
    }

    #[test]
    fn env_wins_over_credentials_file_and_blank_env_is_ignored() {
        let home = home_with_file(r#"{"claudeAiOauth":{"accessToken":"sk-ant-oat01-file"}}"#);
        let c = Credentials::resolve_with(
            &env(&[
                ("ANTHROPIC_OAUTH_TOKEN", "  "),
                ("ANTHROPIC_API_KEY", "sk-ant-api03-env"),
            ]),
            Some(home.path()),
            0,
        )
        .unwrap();
        assert_eq!(c, Credentials::ApiKey("sk-ant-api03-env".into()));
    }

    #[test]
    fn reads_claude_code_credentials_file() {
        let home = home_with_file(
            r#"{"claudeAiOauth":{"accessToken":"sk-ant-oat01-file","refreshToken":"r","expiresAt":2000,"scopes":["user:inference"]}}"#,
        );
        let c = Credentials::resolve_with(&env(&[]), Some(home.path()), 1999).unwrap();
        assert_eq!(c, Credentials::OAuth("sk-ant-oat01-file".into()));
    }

    #[test]
    fn expired_file_token_is_an_error_not_a_silent_fallthrough() {
        let home = home_with_file(
            r#"{"claudeAiOauth":{"accessToken":"sk-ant-oat01-file","expiresAt":2000}}"#,
        );
        let err = Credentials::resolve_with(&env(&[]), Some(home.path()), 2000).unwrap_err();
        assert!(matches!(err, AuthError::Expired { .. }), "{err}");
    }

    #[test]
    fn malformed_or_tokenless_file_is_reported() {
        let home = home_with_file("{not json");
        assert!(matches!(
            Credentials::resolve_with(&env(&[]), Some(home.path()), 0),
            Err(AuthError::Parse { .. })
        ));
        let home = home_with_file(r#"{"claudeAiOauth":{}}"#);
        assert!(matches!(
            Credentials::resolve_with(&env(&[]), Some(home.path()), 0),
            Err(AuthError::MissingToken { .. })
        ));
    }

    #[test]
    fn nothing_configured_is_not_found() {
        let home = tempfile::tempdir().unwrap();
        assert!(matches!(
            Credentials::resolve_with(&env(&[]), Some(home.path()), 0),
            Err(AuthError::NotFound)
        ));
        assert!(matches!(
            Credentials::resolve_with(&env(&[]), None, 0),
            Err(AuthError::NotFound)
        ));
    }

    #[test]
    fn debug_never_leaks_secrets() {
        let s = format!("{:?}", Credentials::OAuth("sk-ant-oat01-secret".into()));
        assert!(!s.contains("secret"));
    }
}
