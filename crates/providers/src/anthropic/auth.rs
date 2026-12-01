//! Credential discovery for the Anthropic API.
//!
//! Sources, first match wins:
//! 1. Environment: `ANTHROPIC_OAUTH_TOKEN` (subscription OAuth token), then
//!    `ANTHROPIC_API_KEY` (Console key; a `sk-ant-oat…` value is treated as OAuth)
//! 2. The OS keyring entry written by `mot login` (service `mot`, account `anthropic`)
//! 3. `~/.claude/.credentials.json` (`claudeAiOauth.accessToken`, as written by
//!    Claude Code), only when neither of the above has anything
//!
//! Only keyring logins carry refresh state. Claude Code's file is never
//! refreshed from here: refresh tokens rotate, and using its one would sign
//! Claude Code itself out.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Deserialize;

use crate::credentials::{AuthStatus, CredentialStore, StoreError, StoredCredential, env_secret};

const OAUTH_PREFIX: &str = "sk-ant-oat";

#[derive(Clone, PartialEq, Eq)]
pub enum Credentials {
    /// Console key, sent as `x-api-key`.
    ApiKey(String),
    /// Subscription OAuth token, sent as `Authorization: Bearer`.
    OAuth(String),
}

impl Credentials {
    pub(crate) fn is_oauth(&self) -> bool {
        matches!(self, Self::OAuth(_))
    }

    /// Classify a bare token by its prefix.
    pub fn from_token(token: impl Into<String>) -> Self {
        let token = token.into();
        if token.starts_with(OAUTH_PREFIX) {
            Self::OAuth(token)
        } else {
            Self::ApiKey(token)
        }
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

/// Renew this long before the access token expires.
pub(crate) const REFRESH_SKEW_SECS: i64 = 60;

/// Refresh state of a keyring OAuth login.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct OAuthMeta {
    pub refresh_token: Option<String>,
    /// Unix seconds.
    pub expires_at: Option<i64>,
}

impl OAuthMeta {
    /// Expired, or expiring within the skew, with a refresh token to renew it.
    pub(crate) fn is_due(&self, now: i64) -> bool {
        self.refresh_token.is_some()
            && self
                .expires_at
                .is_some_and(|e| e.saturating_sub(now) <= REFRESH_SKEW_SECS)
    }

    pub(crate) fn is_expired(&self, now: i64) -> bool {
        self.expires_at.is_some_and(|e| e <= now)
    }
}

impl fmt::Debug for OAuthMeta {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OAuthMeta")
            .field("has_refresh_token", &self.refresh_token.is_some())
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

/// Outcome of a successful lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Resolved {
    pub credentials: Credentials,
    pub status: AuthStatus,
    /// Present only for OAuth logins stored in the keyring.
    pub oauth: Option<OAuthMeta>,
}

#[derive(Debug, thiserror::Error)]
pub enum AuthError {
    #[error(
        "no Anthropic credentials found: run `mot login` (or /login in the TUI), or set \
         ANTHROPIC_OAUTH_TOKEN / ANTHROPIC_API_KEY, or log in with Claude Code \
         (~/.claude/.credentials.json)"
    )]
    NotFound,
    #[error(
        "no Anthropic credentials found, and the OS keyring could not be read ({0}); \
         set ANTHROPIC_API_KEY or ANTHROPIC_OAUTH_TOKEN instead"
    )]
    KeyringUnavailable(String),
    #[error("{0}")]
    Store(StoreError),
    #[error("cannot read {}: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
    #[error("cannot parse {}: {source}", path.display())]
    Parse {
        path: PathBuf,
        source: serde_json::Error,
    },
    #[error("{} has no claudeAiOauth.accessToken", path.display())]
    MissingToken { path: PathBuf },
    #[error(
        "the Claude OAuth token in {} has expired; run `claude` to refresh it, \
         or sign in to mot with `mot login`",
        path.display()
    )]
    Expired { path: PathBuf },
}

/// Environment, then keyring (when `store` is given), then Claude Code's file.
pub(crate) fn resolve(
    env: &dyn Fn(&str) -> Option<String>,
    store: Option<&CredentialStore>,
    home: Option<&Path>,
    now_ms: u64,
) -> Result<Resolved, AuthError> {
    if let Some((var, value)) = env_secret(crate::anthropic::PROVIDER_ID, env) {
        let credentials = if var == "ANTHROPIC_OAUTH_TOKEN" {
            Credentials::OAuth(value)
        } else {
            Credentials::from_token(value)
        };
        return Ok(Resolved {
            credentials,
            status: AuthStatus::Env { var },
            oauth: None,
        });
    }

    let mut keyring_error = None;
    if let Some(store) = store {
        match store.get(crate::anthropic::PROVIDER_ID) {
            Ok(Some(StoredCredential::ApiKey { key })) => {
                return Ok(Resolved {
                    credentials: Credentials::from_token(key),
                    status: AuthStatus::Keyring(crate::credentials::CredentialKind::ApiKey),
                    oauth: None,
                });
            }
            Ok(Some(StoredCredential::OAuth {
                access_token,
                refresh_token,
                expires_at,
            })) => {
                return Ok(Resolved {
                    credentials: Credentials::OAuth(access_token),
                    status: AuthStatus::Keyring(crate::credentials::CredentialKind::OAuth),
                    oauth: Some(OAuthMeta {
                        refresh_token,
                        expires_at,
                    }),
                });
            }
            Ok(None) => {}
            Err(e @ StoreError::Corrupt { .. }) => return Err(AuthError::Store(e)),
            // No keyring on this machine is not fatal: the file may still work.
            Err(e) => keyring_error = Some(e.to_string()),
        }
    }

    if let Some(home) = home {
        let path = home.join(".claude").join(".credentials.json");
        if let Some(token) = read_claude_file(&path, now_ms)? {
            return Ok(Resolved {
                credentials: Credentials::OAuth(token),
                status: AuthStatus::LegacyFile,
                oauth: None,
            });
        }
    }
    Err(match keyring_error {
        Some(e) => AuthError::KeyringUnavailable(e),
        None => AuthError::NotFound,
    })
}

/// Resolve from the real process environment and home directory.
pub(crate) fn resolve_system(store: Option<&CredentialStore>) -> Result<Resolved, AuthError> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    resolve(
        &|k| std::env::var(k).ok(),
        store,
        home.as_deref(),
        now_millis(),
    )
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

pub(crate) fn now_secs() -> i64 {
    (now_millis() / 1000) as i64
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

    fn resolve_creds(
        env: &dyn Fn(&str) -> Option<String>,
        home: Option<&Path>,
        now_ms: u64,
    ) -> Result<Credentials, AuthError> {
        resolve(env, None, home, now_ms).map(|r| r.credentials)
    }

    fn home_with_file(json: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join(".claude")).unwrap();
        std::fs::write(dir.path().join(".claude/.credentials.json"), json).unwrap();
        dir
    }

    #[test]
    fn oauth_env_beats_api_key_env() {
        let c = resolve_creds(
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
        let key = resolve_creds(
            &env(&[("ANTHROPIC_API_KEY", " sk-ant-api03-x \n")]),
            None,
            0,
        )
        .unwrap();
        assert_eq!(key, Credentials::ApiKey("sk-ant-api03-x".into()));

        let oat = resolve_creds(&env(&[("ANTHROPIC_API_KEY", "sk-ant-oat01-x")]), None, 0).unwrap();
        assert_eq!(oat, Credentials::OAuth("sk-ant-oat01-x".into()));
    }

    #[test]
    fn env_wins_over_credentials_file_and_blank_env_is_ignored() {
        let home = home_with_file(r#"{"claudeAiOauth":{"accessToken":"sk-ant-oat01-file"}}"#);
        let c = resolve_creds(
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
        let c = resolve_creds(&env(&[]), Some(home.path()), 1999).unwrap();
        assert_eq!(c, Credentials::OAuth("sk-ant-oat01-file".into()));
    }

    #[test]
    fn expired_file_token_is_an_error_not_a_silent_fallthrough() {
        let home = home_with_file(
            r#"{"claudeAiOauth":{"accessToken":"sk-ant-oat01-file","expiresAt":2000}}"#,
        );
        let err = resolve_creds(&env(&[]), Some(home.path()), 2000).unwrap_err();
        assert!(matches!(err, AuthError::Expired { .. }), "{err}");
    }

    #[test]
    fn malformed_or_tokenless_file_is_reported() {
        let home = home_with_file("{not json");
        assert!(matches!(
            resolve_creds(&env(&[]), Some(home.path()), 0),
            Err(AuthError::Parse { .. })
        ));
        let home = home_with_file(r#"{"claudeAiOauth":{}}"#);
        assert!(matches!(
            resolve_creds(&env(&[]), Some(home.path()), 0),
            Err(AuthError::MissingToken { .. })
        ));
    }

    #[test]
    fn nothing_configured_is_not_found() {
        let home = tempfile::tempdir().unwrap();
        assert!(matches!(
            resolve_creds(&env(&[]), Some(home.path()), 0),
            Err(AuthError::NotFound)
        ));
        assert!(matches!(
            resolve_creds(&env(&[]), None, 0),
            Err(AuthError::NotFound)
        ));
    }

    #[test]
    fn debug_never_leaks_secrets() {
        let s = format!("{:?}", Credentials::OAuth("sk-ant-oat01-secret".into()));
        assert!(!s.contains("secret"));
    }

    // ---- keyring ----------------------------------------------------------------

    use crate::credentials::{CredentialKind, MemoryBackend, SecretBackend};
    use std::sync::Arc;

    fn store_with(cred: Option<StoredCredential>) -> CredentialStore {
        let store = CredentialStore::with_backend(Arc::new(MemoryBackend::default()));
        if let Some(c) = cred {
            store.set("anthropic", &c).unwrap();
        }
        store
    }

    fn oauth_login() -> StoredCredential {
        StoredCredential::OAuth {
            access_token: "sk-ant-oat01-keyring".into(),
            refresh_token: Some("refresh-1".into()),
            expires_at: Some(5000),
        }
    }

    #[test]
    fn keyring_oauth_login_carries_its_refresh_state() {
        let store = store_with(Some(oauth_login()));
        let r = resolve(&env(&[]), Some(&store), None, 0).unwrap();
        assert_eq!(
            r.credentials,
            Credentials::OAuth("sk-ant-oat01-keyring".into())
        );
        assert_eq!(r.status, AuthStatus::Keyring(CredentialKind::OAuth));
        assert_eq!(
            r.oauth,
            Some(OAuthMeta {
                refresh_token: Some("refresh-1".into()),
                expires_at: Some(5000)
            })
        );
    }

    #[test]
    fn keyring_api_key_is_used_as_an_api_key() {
        let store = store_with(Some(StoredCredential::ApiKey {
            key: "sk-ant-api03-keyring".into(),
        }));
        let r = resolve(&env(&[]), Some(&store), None, 0).unwrap();
        assert_eq!(
            r.credentials,
            Credentials::ApiKey("sk-ant-api03-keyring".into())
        );
        assert_eq!(r.status, AuthStatus::Keyring(CredentialKind::ApiKey));
        assert_eq!(r.oauth, None);
    }

    #[test]
    fn precedence_is_env_then_keyring_then_claude_code_file() {
        let home = home_with_file(r#"{"claudeAiOauth":{"accessToken":"sk-ant-oat01-file"}}"#);
        let store = store_with(Some(oauth_login()));

        let r = resolve(
            &env(&[("ANTHROPIC_API_KEY", "sk-ant-api03-env")]),
            Some(&store),
            Some(home.path()),
            0,
        )
        .unwrap();
        assert_eq!(
            r.credentials,
            Credentials::ApiKey("sk-ant-api03-env".into())
        );
        assert_eq!(
            r.status,
            AuthStatus::Env {
                var: "ANTHROPIC_API_KEY".into()
            }
        );
        assert_eq!(r.oauth, None, "env tokens are never refreshed");

        let r = resolve(&env(&[]), Some(&store), Some(home.path()), 0).unwrap();
        assert_eq!(r.status, AuthStatus::Keyring(CredentialKind::OAuth));

        let empty = store_with(None);
        let r = resolve(&env(&[]), Some(&empty), Some(home.path()), 0).unwrap();
        assert_eq!(r.status, AuthStatus::LegacyFile);
        assert_eq!(
            r.credentials,
            Credentials::OAuth("sk-ant-oat01-file".into())
        );
    }

    #[test]
    fn an_expired_claude_code_file_is_not_consulted_when_the_keyring_has_a_login() {
        let home = home_with_file(
            r#"{"claudeAiOauth":{"accessToken":"sk-ant-oat01-file","expiresAt":1}}"#,
        );
        let store = store_with(Some(oauth_login()));
        assert!(resolve(&env(&[]), Some(&store), Some(home.path()), 9999).is_ok());
    }

    struct Broken;
    impl SecretBackend for Broken {
        fn get(&self, _: &str) -> Result<Option<String>, StoreError> {
            Err(StoreError::Backend("no secret service".into()))
        }
        fn set(&self, _: &str, _: &str) -> Result<(), StoreError> {
            Err(StoreError::Backend("no secret service".into()))
        }
        fn delete(&self, _: &str) -> Result<bool, StoreError> {
            Err(StoreError::Backend("no secret service".into()))
        }
    }

    #[test]
    fn an_unavailable_keyring_falls_through_and_is_named_when_nothing_else_works() {
        let broken = CredentialStore::with_backend(Arc::new(Broken));
        let home = home_with_file(r#"{"claudeAiOauth":{"accessToken":"sk-ant-oat01-file"}}"#);
        let r = resolve(&env(&[]), Some(&broken), Some(home.path()), 0).unwrap();
        assert_eq!(r.status, AuthStatus::LegacyFile);

        let err = resolve(&env(&[]), Some(&broken), None, 0).unwrap_err();
        assert!(matches!(err, AuthError::KeyringUnavailable(_)), "{err}");
        assert!(err.to_string().contains("no secret service"), "{err}");
    }

    #[test]
    fn a_corrupt_keyring_entry_is_a_hard_error() {
        let backend = Arc::new(MemoryBackend::default());
        backend.set("anthropic", "garbage").unwrap();
        let store = CredentialStore::with_backend(backend);
        let err = resolve(&env(&[]), Some(&store), None, 0).unwrap_err();
        assert!(
            matches!(err, AuthError::Store(StoreError::Corrupt { .. })),
            "{err}"
        );
    }
}
