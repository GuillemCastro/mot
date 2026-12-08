//! Credential discovery for the Anthropic API.
//!
//! Sources, first match wins:
//! 1. Environment: `ANTHROPIC_OAUTH_TOKEN` (subscription OAuth token), then
//!    `ANTHROPIC_API_KEY` (Console key; a `sk-ant-oat…` value is treated as OAuth)
//! 2. The OS keyring entry written by `mot login` (service `mot`, account `anthropic`)
//!
//! Only keyring logins carry refresh state.

use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::credentials::{
    AuthStatus, CredentialStore, StoreError, StoredCredential, env_secret_in,
};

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
        "not signed in to {id}: run `mot login {id}` (or /login in the TUI), or set {}",
        vars.join(" / ")
    )]
    NotFound { id: String, vars: Vec<String> },
    #[error(
        "not signed in to {id}, and the OS keyring could not be read ({reason}); set {} instead",
        vars.join(" / ")
    )]
    KeyringUnavailable {
        id: String,
        vars: Vec<String>,
        reason: String,
    },
    #[error("{0}")]
    Store(StoreError),
}

/// Environment, then keyring (when `store` is given), for the built-in
/// `anthropic` provider.
#[cfg(test)]
pub(crate) fn resolve(
    env: &dyn Fn(&str) -> Option<String>,
    store: Option<&CredentialStore>,
) -> Result<Resolved, AuthError> {
    let id = crate::anthropic::PROVIDER_ID;
    resolve_for(id, &crate::credentials::env_vars(id), env, store)
}

/// Environment variables `vars` in order, then the keyring entry `id`.
pub(crate) fn resolve_for(
    id: &str,
    vars: &[String],
    env: &dyn Fn(&str) -> Option<String>,
    store: Option<&CredentialStore>,
) -> Result<Resolved, AuthError> {
    if let Some((var, value)) = env_secret_in(vars, env) {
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
        match store.get(id) {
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
            Err(e) => keyring_error = Some(e.to_string()),
        }
    }

    let (id, vars) = (id.to_string(), vars.to_vec());
    Err(match keyring_error {
        Some(reason) => AuthError::KeyringUnavailable { id, vars, reason },
        None => AuthError::NotFound { id, vars },
    })
}

/// Resolve from the real process environment.
pub(crate) fn resolve_system(
    id: &str,
    vars: &[String],
    store: Option<&CredentialStore>,
) -> Result<Resolved, AuthError> {
    resolve_for(id, vars, &|k| std::env::var(k).ok(), store)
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

    fn resolve_creds(env: &dyn Fn(&str) -> Option<String>) -> Result<Credentials, AuthError> {
        resolve(env, None).map(|r| r.credentials)
    }

    #[test]
    fn a_named_instance_reads_only_its_own_variables_and_keyring_account() {
        let vars = vec!["WORK_CLAUDE_API_KEY".to_string()];
        let e = env(&[
            ("ANTHROPIC_API_KEY", "sk-ant-api03-builtin"),
            ("WORK_CLAUDE_API_KEY", "sk-ant-api03-work"),
        ]);
        let r = resolve_for("work-claude", &vars, &e, None).unwrap();
        assert_eq!(
            r.credentials,
            Credentials::ApiKey("sk-ant-api03-work".into())
        );
        assert_eq!(
            r.status,
            AuthStatus::Env {
                var: "WORK_CLAUDE_API_KEY".into()
            }
        );

        // Nothing set for the instance: the built-in's variables are not borrowed.
        let only_builtin = env(&[("ANTHROPIC_API_KEY", "sk-ant-api03-builtin")]);
        let err = resolve_for("work-claude", &vars, &only_builtin, None).unwrap_err();
        assert!(matches!(err, AuthError::NotFound { .. }));
        let msg = err.to_string();
        assert!(
            msg.contains("not signed in to work-claude")
                && msg.contains("mot login work-claude")
                && msg.contains("WORK_CLAUDE_API_KEY")
                && !msg.contains("ANTHROPIC"),
            "{msg}"
        );

        // The keyring entry is the instance's own.
        let backend = Arc::new(MemoryBackend::default());
        let store = CredentialStore::with_backend(backend);
        store
            .set(
                "anthropic",
                &StoredCredential::ApiKey {
                    key: "builtin".into(),
                },
            )
            .unwrap();
        assert!(resolve_for("work-claude", &vars, &env(&[]), Some(&store)).is_err());
        store
            .set(
                "work-claude",
                &StoredCredential::ApiKey { key: "mine".into() },
            )
            .unwrap();
        let r = resolve_for("work-claude", &vars, &env(&[]), Some(&store)).unwrap();
        assert_eq!(r.credentials, Credentials::ApiKey("mine".into()));
    }

    #[test]
    fn oauth_env_beats_api_key_env() {
        let c = resolve_creds(&env(&[
            ("ANTHROPIC_OAUTH_TOKEN", "sk-ant-oat01-aaa"),
            ("ANTHROPIC_API_KEY", "sk-ant-api03-bbb"),
        ]))
        .unwrap();
        assert_eq!(c, Credentials::OAuth("sk-ant-oat01-aaa".into()));
    }

    #[test]
    fn api_key_env_is_classified_by_prefix() {
        let key = resolve_creds(&env(&[("ANTHROPIC_API_KEY", " sk-ant-api03-x \n")])).unwrap();
        assert_eq!(key, Credentials::ApiKey("sk-ant-api03-x".into()));

        let oat = resolve_creds(&env(&[("ANTHROPIC_API_KEY", "sk-ant-oat01-x")])).unwrap();
        assert_eq!(oat, Credentials::OAuth("sk-ant-oat01-x".into()));
    }

    #[test]
    fn blank_env_is_ignored() {
        let c = resolve_creds(&env(&[
            ("ANTHROPIC_OAUTH_TOKEN", "  "),
            ("ANTHROPIC_API_KEY", "sk-ant-api03-env"),
        ]))
        .unwrap();
        assert_eq!(c, Credentials::ApiKey("sk-ant-api03-env".into()));
    }

    #[test]
    fn nothing_configured_is_not_found() {
        assert!(matches!(
            resolve_creds(&env(&[])),
            Err(AuthError::NotFound { .. })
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
        let r = resolve(&env(&[]), Some(&store)).unwrap();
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
        let r = resolve(&env(&[]), Some(&store)).unwrap();
        assert_eq!(
            r.credentials,
            Credentials::ApiKey("sk-ant-api03-keyring".into())
        );
        assert_eq!(r.status, AuthStatus::Keyring(CredentialKind::ApiKey));
        assert_eq!(r.oauth, None);
    }

    #[test]
    fn precedence_is_env_then_keyring() {
        let store = store_with(Some(oauth_login()));

        let r = resolve(
            &env(&[("ANTHROPIC_API_KEY", "sk-ant-api03-env")]),
            Some(&store),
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

        let r = resolve(&env(&[]), Some(&store)).unwrap();
        assert_eq!(r.status, AuthStatus::Keyring(CredentialKind::OAuth));

        let empty = store_with(None);
        assert!(matches!(
            resolve(&env(&[]), Some(&empty)),
            Err(AuthError::NotFound { .. })
        ));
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
    fn an_unavailable_keyring_is_named_when_nothing_else_works() {
        let broken = CredentialStore::with_backend(Arc::new(Broken));
        let err = resolve(&env(&[]), Some(&broken)).unwrap_err();
        assert!(matches!(err, AuthError::KeyringUnavailable { .. }), "{err}");
        assert!(err.to_string().contains("no secret service"), "{err}");

        let r = resolve(
            &env(&[("ANTHROPIC_API_KEY", "sk-ant-api03-env")]),
            Some(&broken),
        )
        .unwrap();
        assert_eq!(
            r.credentials,
            Credentials::ApiKey("sk-ant-api03-env".into())
        );
    }

    #[test]
    fn a_corrupt_keyring_entry_is_a_hard_error() {
        let backend = Arc::new(MemoryBackend::default());
        backend.set("anthropic", "garbage").unwrap();
        let store = CredentialStore::with_backend(backend);
        let err = resolve(&env(&[]), Some(&store)).unwrap_err();
        assert!(
            matches!(err, AuthError::Store(StoreError::Corrupt { .. })),
            "{err}"
        );
    }
}
