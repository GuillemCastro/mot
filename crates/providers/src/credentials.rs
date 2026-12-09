//! Credential storage shared by every provider.
//!
//! Secrets live in the platform keyring (service `"mot"`, account = provider
//! id) as a JSON-serialized [`StoredCredential`]. The keyring is reached
//! through the small [`SecretBackend`] trait so tests (and embedders) can use
//! [`MemoryBackend`] instead.
//!
//! Resolution order for any provider: environment variable, then keyring.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use serde::{Deserialize, Serialize};

/// Keyring service name for every entry.
pub const SERVICE: &str = "mot";
/// Account of the advisory list of providers that have an entry. Keyrings can
/// not be enumerated portably; this is what makes `logout --all` and
/// `auth status` aware of custom provider ids.
const INDEX_ACCOUNT: &str = "__providers__";
const MAX_PROVIDER_ID: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CredentialKind {
    ApiKey,
    OAuth,
}

impl fmt::Display for CredentialKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ApiKey => "api_key",
            Self::OAuth => "oauth",
        })
    }
}

/// What is stored in the keyring for one provider.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum StoredCredential {
    #[serde(rename = "api_key")]
    ApiKey { key: String },
    #[serde(rename = "oauth")]
    OAuth {
        access_token: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        refresh_token: Option<String>,
        /// Unix seconds.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expires_at: Option<i64>,
    },
}

impl StoredCredential {
    pub fn kind(&self) -> CredentialKind {
        match self {
            Self::ApiKey { .. } => CredentialKind::ApiKey,
            Self::OAuth { .. } => CredentialKind::OAuth,
        }
    }

    /// The secret that authenticates requests.
    pub fn secret(&self) -> &str {
        match self {
            Self::ApiKey { key } => key,
            Self::OAuth { access_token, .. } => access_token,
        }
    }
}

/// Never prints a secret.
impl fmt::Debug for StoredCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ApiKey { .. } => f.write_str("StoredCredential::ApiKey(<redacted>)"),
            Self::OAuth {
                refresh_token,
                expires_at,
                ..
            } => f
                .debug_struct("StoredCredential::OAuth")
                .field("access_token", &"<redacted>")
                .field("has_refresh_token", &refresh_token.is_some())
                .field("expires_at", expires_at)
                .finish(),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("invalid provider id {0:?}: use lowercase letters, digits, '.', '_' or '-' (max 64)")]
    InvalidProvider(String),
    #[error("OS keyring unavailable: {0}")]
    Backend(String),
    #[error(
        "the stored credential for {provider} is unreadable ({source}); \
         run `mot logout {provider}` and log in again"
    )]
    Corrupt {
        provider: String,
        source: serde_json::Error,
    },
}

/// Trim, lowercase and validate a provider id (`[a-z0-9][a-z0-9._-]*`).
pub fn normalize_provider(id: &str) -> Result<String, StoreError> {
    let id = id.trim().to_ascii_lowercase();
    let mut chars = id.chars();
    let valid = id.len() <= MAX_PROVIDER_ID
        && chars.next().is_some_and(|c| c.is_ascii_alphanumeric())
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    if valid {
        Ok(id)
    } else {
        Err(StoreError::InvalidProvider(id))
    }
}

// ---- backends -------------------------------------------------------------------

/// Minimal secret storage: one string per account.
pub trait SecretBackend: Send + Sync {
    fn get(&self, account: &str) -> Result<Option<String>, StoreError>;
    fn set(&self, account: &str, secret: &str) -> Result<(), StoreError>;
    /// `Ok(false)` when there was nothing to delete.
    fn delete(&self, account: &str) -> Result<bool, StoreError>;
}

/// The platform keyring: macOS Keychain, Windows Credential Manager, or on
/// Linux the kernel keyring backed by the Secret Service when one is running.
#[derive(Debug, Clone, Copy, Default)]
pub struct OsKeyring;

fn backend_error(e: keyring::Error) -> StoreError {
    let hint = if cfg!(target_os = "linux") {
        " (on Linux a Secret Service provider such as gnome-keyring or KeePassXC must be running; \
         otherwise set the provider's API key environment variable instead)"
    } else {
        ""
    };
    StoreError::Backend(format!("{e}{hint}"))
}

impl OsKeyring {
    fn entry(account: &str) -> Result<keyring::Entry, StoreError> {
        keyring::Entry::new(SERVICE, account).map_err(backend_error)
    }
}

impl SecretBackend for OsKeyring {
    fn get(&self, account: &str) -> Result<Option<String>, StoreError> {
        match Self::entry(account)?.get_password() {
            Ok(secret) => Ok(Some(secret)),
            Err(keyring::Error::NoEntry) => Ok(None),
            Err(e) => Err(backend_error(e)),
        }
    }

    fn set(&self, account: &str, secret: &str) -> Result<(), StoreError> {
        Self::entry(account)?
            .set_password(secret)
            .map_err(backend_error)
    }

    fn delete(&self, account: &str) -> Result<bool, StoreError> {
        match Self::entry(account)?.delete_credential() {
            Ok(()) => Ok(true),
            Err(keyring::Error::NoEntry) => Ok(false),
            Err(e) => Err(backend_error(e)),
        }
    }
}

/// In-process storage for tests and embedders; nothing is persisted.
#[derive(Debug, Default)]
pub struct MemoryBackend(Mutex<HashMap<String, String>>);

impl MemoryBackend {
    fn map(&self) -> std::sync::MutexGuard<'_, HashMap<String, String>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl SecretBackend for MemoryBackend {
    fn get(&self, account: &str) -> Result<Option<String>, StoreError> {
        Ok(self.map().get(account).cloned())
    }

    fn set(&self, account: &str, secret: &str) -> Result<(), StoreError> {
        self.map().insert(account.to_string(), secret.to_string());
        Ok(())
    }

    fn delete(&self, account: &str) -> Result<bool, StoreError> {
        Ok(self.map().remove(account).is_some())
    }
}

// ---- store ----------------------------------------------------------------------

/// Typed access to the credentials of every provider. Cheap to clone.
#[derive(Clone)]
pub struct CredentialStore {
    backend: Arc<dyn SecretBackend>,
}

impl fmt::Debug for CredentialStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CredentialStore")
    }
}

impl CredentialStore {
    /// The platform keyring. No keyring access happens until a method is called.
    pub fn os() -> Self {
        Self::with_backend(Arc::new(OsKeyring))
    }

    pub fn with_backend(backend: Arc<dyn SecretBackend>) -> Self {
        Self { backend }
    }

    pub fn get(&self, provider: &str) -> Result<Option<StoredCredential>, StoreError> {
        let provider = normalize_provider(provider)?;
        let Some(json) = self.backend.get(&provider)? else {
            return Ok(None);
        };
        serde_json::from_str(&json)
            .map(Some)
            .map_err(|source| StoreError::Corrupt { provider, source })
    }

    pub fn set(&self, provider: &str, credential: &StoredCredential) -> Result<(), StoreError> {
        let provider = normalize_provider(provider)?;
        // Serializing plain strings and numbers cannot fail.
        let json = serde_json::to_string(credential)
            .map_err(|e| StoreError::Backend(format!("cannot encode credential: {e}")))?;
        self.backend.set(&provider, &json)?;
        self.update_index(|ids| {
            if !ids.contains(&provider) {
                ids.push(provider.clone());
            }
        });
        Ok(())
    }

    /// `Ok(false)` when the provider had no stored credential.
    pub fn delete(&self, provider: &str) -> Result<bool, StoreError> {
        let provider = normalize_provider(provider)?;
        let existed = self.backend.delete(&provider)?;
        self.update_index(|ids| ids.retain(|id| *id != provider));
        Ok(existed)
    }

    /// Providers that were saved through this store, sorted.
    pub fn providers(&self) -> Vec<String> {
        self.read_index()
    }

    fn read_index(&self) -> Vec<String> {
        let mut ids: Vec<String> = self
            .backend
            .get(INDEX_ACCOUNT)
            .ok()
            .flatten()
            .and_then(|json| serde_json::from_str(&json).ok())
            .unwrap_or_default();
        ids.sort();
        ids.dedup();
        ids
    }

    /// The index is advisory (see `INDEX_ACCOUNT`): the credential itself was
    /// already written or removed, so a failure here only costs enumeration.
    fn update_index(&self, change: impl FnOnce(&mut Vec<String>)) {
        let mut ids = self.read_index();
        change(&mut ids);
        ids.sort();
        ids.dedup();
        let result = if ids.is_empty() {
            self.backend.delete(INDEX_ACCOUNT).map(drop)
        } else {
            serde_json::to_string(&ids)
                .map_err(|e| StoreError::Backend(e.to_string()))
                .and_then(|json| self.backend.set(INDEX_ACCOUNT, &json))
        };
        drop(result);
    }
}

// ---- status & generic resolution -----------------------------------------------

/// Where a provider's credentials currently come from. Never carries secrets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthStatus {
    Keyring(CredentialKind),
    Env { var: String },
    Unauthenticated,
}

impl AuthStatus {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Keyring(CredentialKind::OAuth) => "keyring (oauth)",
            Self::Keyring(CredentialKind::ApiKey) => "keyring (api_key)",
            Self::Env { .. } => "env",
            Self::Unauthenticated => "unauthenticated",
        }
    }
}

/// One row of `auth status`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderAuth {
    pub provider: String,
    pub status: AuthStatus,
    /// Unix seconds, for OAuth logins that expire.
    pub expires_at: Option<i64>,
    /// Why the provider is unauthenticated, when something went wrong (for example an unreadable keyring).
    pub note: Option<String>,
}

/// Environment variables that authenticate `provider`, highest priority first.
pub fn env_vars(provider: &str) -> Vec<String> {
    match provider {
        "anthropic" => vec!["ANTHROPIC_OAUTH_TOKEN".into(), "ANTHROPIC_API_KEY".into()],
        other => {
            let id: String = other
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() {
                        c.to_ascii_uppercase()
                    } else {
                        '_'
                    }
                })
                .collect();
            vec![format!("{id}_API_KEY")]
        }
    }
}

/// First non-blank value among `provider`'s environment variables.
pub fn env_secret(
    provider: &str,
    env: &dyn Fn(&str) -> Option<String>,
) -> Option<(String, String)> {
    env_secret_in(&env_vars(provider), env)
}

/// First non-blank value among the given environment variables.
pub fn env_secret_in(
    vars: &[String],
    env: &dyn Fn(&str) -> Option<String>,
) -> Option<(String, String)> {
    vars.iter().find_map(|var| {
        let value = env(var)?.trim().to_string();
        (!value.is_empty()).then_some((var.clone(), value))
    })
}

/// A resolved secret and where it came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedSecret {
    pub secret: String,
    pub status: AuthStatus,
    pub expires_at: Option<i64>,
}

/// Environment first, then the keyring. `Ok(None)` when neither has anything.
pub fn resolve_secret(
    provider: &str,
    env: &dyn Fn(&str) -> Option<String>,
    store: &CredentialStore,
) -> Result<Option<ResolvedSecret>, StoreError> {
    resolve_secret_with(provider, &env_vars(provider), env, store)
}

/// [`resolve_secret`] with an explicit list of environment variables.
pub fn resolve_secret_with(
    provider: &str,
    vars: &[String],
    env: &dyn Fn(&str) -> Option<String>,
    store: &CredentialStore,
) -> Result<Option<ResolvedSecret>, StoreError> {
    if let Some((var, secret)) = env_secret_in(vars, env) {
        return Ok(Some(ResolvedSecret {
            secret,
            status: AuthStatus::Env { var },
            expires_at: None,
        }));
    }
    Ok(store.get(provider)?.map(|c| ResolvedSecret {
        status: AuthStatus::Keyring(c.kind()),
        expires_at: match &c {
            StoredCredential::OAuth { expires_at, .. } => *expires_at,
            StoredCredential::ApiKey { .. } => None,
        },
        secret: c.secret().to_string(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn store() -> CredentialStore {
        CredentialStore::with_backend(Arc::new(MemoryBackend::default()))
    }

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.to_string())
        }
    }

    #[test]
    fn stored_credentials_use_a_tagged_json_shape_and_round_trip() {
        let key = StoredCredential::ApiKey { key: "k".into() };
        assert_eq!(
            serde_json::to_value(&key).unwrap(),
            json!({"type": "api_key", "key": "k"})
        );

        let oauth = StoredCredential::OAuth {
            access_token: "a".into(),
            refresh_token: Some("r".into()),
            expires_at: Some(1_700_000_000),
        };
        let text = serde_json::to_string(&oauth).unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&text).unwrap(),
            json!({"type": "oauth", "access_token": "a", "refresh_token": "r", "expires_at": 1_700_000_000})
        );
        assert_eq!(
            serde_json::from_str::<StoredCredential>(&text).unwrap(),
            oauth
        );

        // Optional fields may be absent in both directions.
        let bare = StoredCredential::OAuth {
            access_token: "a".into(),
            refresh_token: None,
            expires_at: None,
        };
        let text = serde_json::to_string(&bare).unwrap();
        assert_eq!(text, r#"{"type":"oauth","access_token":"a"}"#);
        assert_eq!(
            serde_json::from_str::<StoredCredential>(&text).unwrap(),
            bare
        );
    }

    #[test]
    fn debug_output_never_contains_secrets() {
        let oauth = StoredCredential::OAuth {
            access_token: "sk-ant-oat01-SECRET".into(),
            refresh_token: Some("REFRESH-SECRET".into()),
            expires_at: None,
        };
        let key = StoredCredential::ApiKey {
            key: "sk-ant-api03-SECRET".into(),
        };
        for s in [format!("{oauth:?}"), format!("{key:?}")] {
            assert!(!s.contains("SECRET"), "{s}");
        }
    }

    #[test]
    fn store_round_trips_and_delete_reports_whether_anything_existed() {
        let store = store();
        assert_eq!(store.get("anthropic").unwrap(), None);
        let cred = StoredCredential::ApiKey { key: "k".into() };
        store.set("anthropic", &cred).unwrap();
        assert_eq!(store.get("anthropic").unwrap(), Some(cred));
        assert!(store.delete("anthropic").unwrap());
        assert!(!store.delete("anthropic").unwrap());
        assert_eq!(store.get("anthropic").unwrap(), None);
    }

    #[test]
    fn provider_ids_are_normalised_and_validated() {
        let store = store();
        let cred = StoredCredential::ApiKey { key: "k".into() };
        store.set("  Gateway ", &cred).unwrap();
        assert_eq!(store.get("gateway").unwrap(), Some(cred.clone()));
        for bad in [
            "",
            "  ",
            "a b",
            "-x",
            "a/b",
            "__providers__",
            &"x".repeat(65),
        ] {
            assert!(
                matches!(store.set(bad, &cred), Err(StoreError::InvalidProvider(_))),
                "{bad:?}"
            );
        }
        assert_eq!(normalize_provider("my-gateway.2").unwrap(), "my-gateway.2");
    }

    #[test]
    fn the_index_tracks_saved_providers_including_custom_ones() {
        let store = store();
        let cred = StoredCredential::ApiKey { key: "k".into() };
        store.set("zeta", &cred).unwrap();
        store.set("anthropic", &cred).unwrap();
        store.set("zeta", &cred).unwrap();
        assert_eq!(store.providers(), ["anthropic", "zeta"]);
        store.delete("zeta").unwrap();
        assert_eq!(store.providers(), ["anthropic"]);
        store.delete("anthropic").unwrap();
        assert!(store.providers().is_empty());
    }

    #[test]
    fn a_corrupt_entry_is_an_error_naming_the_fix() {
        let backend = Arc::new(MemoryBackend::default());
        backend.set("gateway", "{not json").unwrap();
        let store = CredentialStore::with_backend(backend);
        let err = store.get("gateway").unwrap_err().to_string();
        assert!(err.contains("mot logout gateway"), "{err}");
    }

    #[test]
    fn environment_beats_keyring_and_blank_values_are_ignored() {
        let store = store();
        store
            .set(
                "gateway",
                &StoredCredential::ApiKey {
                    key: "from-keyring".into(),
                },
            )
            .unwrap();

        let r = resolve_secret(
            "gateway",
            &env(&[("GATEWAY_API_KEY", " from-env \n")]),
            &store,
        )
        .unwrap()
        .unwrap();
        assert_eq!(r.secret, "from-env");
        assert_eq!(
            r.status,
            AuthStatus::Env {
                var: "GATEWAY_API_KEY".into()
            }
        );

        // A blank variable does not shadow the keyring entry.
        let r = resolve_secret("gateway", &env(&[("GATEWAY_API_KEY", "  ")]), &store)
            .unwrap()
            .unwrap();
        assert_eq!(r.secret, "from-keyring");
        assert_eq!(r.status, AuthStatus::Keyring(CredentialKind::ApiKey));

        assert_eq!(
            resolve_secret("unset-provider", &env(&[]), &store).unwrap(),
            None
        );
    }

    #[test]
    fn custom_providers_read_a_derived_environment_variable() {
        assert_eq!(env_vars("my-gateway.2"), ["MY_GATEWAY_2_API_KEY"]);
        let r = resolve_secret("my-gateway", &env(&[("MY_GATEWAY_API_KEY", "k")]), &store())
            .unwrap()
            .unwrap();
        assert_eq!(
            r.status,
            AuthStatus::Env {
                var: "MY_GATEWAY_API_KEY".into()
            }
        );
    }

    #[test]
    fn status_labels_match_the_documented_wording() {
        assert_eq!(
            AuthStatus::Keyring(CredentialKind::OAuth).label(),
            "keyring (oauth)"
        );
        assert_eq!(
            AuthStatus::Keyring(CredentialKind::ApiKey).label(),
            "keyring (api_key)"
        );
        assert_eq!(AuthStatus::Env { var: "X".into() }.label(), "env");
        assert_eq!(AuthStatus::Unauthenticated.label(), "unauthenticated");
    }
}
