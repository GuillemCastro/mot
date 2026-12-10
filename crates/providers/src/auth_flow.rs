//! Sign-in flows shared by every front end.
//!
//! [`AuthFlow`] has no I/O of its own beyond the keyring and the token
//! endpoint: callers (the `mot login` command, the TUI's `/login` modal) do
//! the prompting and open the browser, then drive these methods.

use std::sync::OnceLock;
use std::time::Duration;

use crate::anthropic::auth::{self, AuthError};
use crate::anthropic::oauth::{self, OAuthError};
use crate::credentials::{
    AuthStatus, CredentialStore, ProviderAuth, StoreError, StoredCredential, env_vars,
    normalize_provider, resolve_secret_with,
};

/// Providers shown in `auth status` even when nothing is configured.
const KNOWN_PROVIDERS: [&str; 1] = ["anthropic"];

#[derive(Debug, thiserror::Error)]
pub enum AuthFlowError {
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    OAuth(#[from] OAuthError),
    #[error("the API key is empty")]
    EmptyKey,
}

/// First half of the OAuth login: open `auth_url` in a browser, keep
/// `verifier` and `state` until the user pastes the code back.
#[derive(Clone, PartialEq, Eq)]
pub struct OAuthStart {
    pub auth_url: String,
    pub verifier: String,
    pub state: String,
}

impl std::fmt::Debug for OAuthStart {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OAuthStart")
            .field("auth_url", &self.auth_url)
            .field("verifier", &"<redacted>")
            .field("state", &self.state)
            .finish()
    }
}

/// A provider the user configured: where its credentials may come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfiguredProvider {
    pub id: String,
    /// Environment variables checked before the keyring, highest priority first.
    pub env_vars: Vec<String>,
}

pub struct AuthFlow {
    store: CredentialStore,
    authorize_url: String,
    token_url: String,
    /// Built on first use so startup never pays for TLS initialization.
    client: OnceLock<reqwest::Client>,
}

impl AuthFlow {
    pub fn new(store: CredentialStore) -> Self {
        Self {
            store,
            authorize_url: oauth::AUTHORIZE_URL.to_string(),
            token_url: oauth::TOKEN_URL.to_string(),
            client: OnceLock::new(),
        }
    }

    pub fn store(&self) -> &CredentialStore {
        &self.store
    }

    /// Point the OAuth flow at other endpoints (tests, staging).
    pub fn with_endpoints(
        mut self,
        authorize_url: impl Into<String>,
        token_url: impl Into<String>,
    ) -> Self {
        self.authorize_url = authorize_url.into();
        self.token_url = token_url.into();
        self
    }

    /// Store an API key for `provider_id` (any valid id; custom ones included).
    pub fn save_api_key(&self, provider_id: &str, key: &str) -> Result<(), AuthFlowError> {
        let key = key.trim();
        if key.is_empty() {
            return Err(AuthFlowError::EmptyKey);
        }
        self.store.set(
            provider_id,
            &StoredCredential::ApiKey {
                key: key.to_string(),
            },
        )?;
        Ok(())
    }

    /// Fresh PKCE verifier/state and the URL to authorize at.
    pub fn begin_anthropic_oauth(&self) -> Result<OAuthStart, AuthFlowError> {
        let pkce = oauth::new_pkce();
        let state = oauth::new_state();
        let auth_url = oauth::authorize_url(&self.authorize_url, &pkce.challenge, &state)?;
        Ok(OAuthStart {
            auth_url,
            verifier: pkce.verifier,
            state,
        })
    }

    /// Finish the login with the `CODE#STATE` the callback page showed:
    /// checks `state`, exchanges the code and stores the tokens.
    pub async fn complete_anthropic_oauth(
        &self,
        provider_id: &str,
        verifier: &str,
        expected_state: &str,
        pasted_code_and_state: &str,
    ) -> Result<(), AuthFlowError> {
        let (code, state) = oauth::parse_pasted(pasted_code_and_state)?;
        if state != expected_state {
            return Err(OAuthError::StateMismatch.into());
        }
        let client = self.client()?;
        let tokens = oauth::exchange_code(client, &self.token_url, &code, &state, verifier).await?;
        let credential = tokens.into_stored(auth::now_secs(), None);
        let store = self.store.clone();
        let provider_id = normalize_provider(provider_id).map_err(AuthFlowError::Store)?;
        tokio::task::spawn_blocking(move || store.set(&provider_id, &credential))
            .await
            .map_err(|e| StoreError::Backend(format!("keyring task failed: {e}")))??;
        Ok(())
    }

    /// `Ok(false)` when the provider had no stored credential.
    pub fn logout(&self, provider_id: &str) -> Result<bool, AuthFlowError> {
        Ok(self.store.delete(provider_id)?)
    }

    /// Remove every stored credential; returns the providers that had one.
    pub fn logout_all(&self) -> Result<Vec<String>, AuthFlowError> {
        let mut ids: Vec<String> = KNOWN_PROVIDERS.iter().map(|s| s.to_string()).collect();
        ids.extend(self.store.providers());
        ids.sort();
        ids.dedup();
        let mut removed = Vec::new();
        for id in ids {
            if self.store.delete(&id)? {
                removed.push(id);
            }
        }
        Ok(removed)
    }

    /// Source of each provider's credentials, from the real environment.
    pub fn auth_status(&self) -> Vec<ProviderAuth> {
        self.auth_status_with(&|k| std::env::var(k).ok())
    }

    pub fn auth_status_with(&self, env: &dyn Fn(&str) -> Option<String>) -> Vec<ProviderAuth> {
        self.auth_status_for(env, &[])
    }

    /// Like [`auth_status_with`](Self::auth_status_with), also listing the
    /// `configured` providers (signed in or not) and honouring their
    /// environment variables.
    pub fn auth_status_for(
        &self,
        env: &dyn Fn(&str) -> Option<String>,
        configured: &[ConfiguredProvider],
    ) -> Vec<ProviderAuth> {
        let mut ids: Vec<String> = KNOWN_PROVIDERS.iter().map(|s| s.to_string()).collect();
        ids.extend(configured.iter().map(|c| c.id.clone()));
        ids.extend(self.store.providers());
        ids.sort();
        ids.dedup();
        ids.into_iter()
            .map(|provider| {
                let vars = configured
                    .iter()
                    .find(|c| c.id == provider)
                    .map_or_else(|| env_vars(&provider), |c| c.env_vars.clone());
                let (status, expires_at, note) = if provider == crate::anthropic::PROVIDER_ID {
                    match auth::resolve_for(&provider, &vars, env, Some(&self.store)) {
                        Ok(r) => (r.status, r.oauth.and_then(|m| m.expires_at), None),
                        Err(AuthError::NotFound { .. }) => {
                            (AuthStatus::Unauthenticated, None, None)
                        }
                        Err(e) => (AuthStatus::Unauthenticated, None, Some(e.to_string())),
                    }
                } else {
                    match resolve_secret_with(&provider, &vars, env, &self.store) {
                        Ok(Some(r)) => (r.status, r.expires_at, None),
                        Ok(None) => (AuthStatus::Unauthenticated, None, None),
                        Err(e) => (AuthStatus::Unauthenticated, None, Some(e.to_string())),
                    }
                };
                ProviderAuth {
                    provider,
                    status,
                    expires_at,
                    note,
                }
            })
            .collect()
    }

    /// Normalised form of a user-typed provider id.
    pub fn normalize_provider_id(id: &str) -> Result<String, AuthFlowError> {
        Ok(normalize_provider(id)?)
    }

    fn client(&self) -> Result<&reqwest::Client, OAuthError> {
        if let Some(c) = self.client.get() {
            return Ok(c);
        }
        let client = reqwest::Client::builder()
            .user_agent(concat!("mot/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(15))
            .build()
            .map_err(|e| OAuthError::Request(e.to_string()))?;
        Ok(self.client.get_or_init(|| client))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::credentials::{CredentialKind, MemoryBackend};
    use crate::test_http::serve;
    use std::sync::Arc;

    fn flow() -> AuthFlow {
        AuthFlow::new(CredentialStore::with_backend(Arc::new(
            MemoryBackend::default(),
        )))
    }

    fn no_env(_: &str) -> Option<String> {
        None
    }

    #[test]
    fn api_keys_are_trimmed_validated_and_stored_under_the_provider() {
        let flow = flow();
        flow.save_api_key(" Gateway ", "  sk-or-1 \n").unwrap();
        assert_eq!(
            flow.store().get("gateway").unwrap(),
            Some(StoredCredential::ApiKey {
                key: "sk-or-1".into()
            })
        );
        assert!(matches!(
            flow.save_api_key("other", "  "),
            Err(AuthFlowError::EmptyKey)
        ));
        assert!(matches!(
            flow.save_api_key("bad id", "k"),
            Err(AuthFlowError::Store(StoreError::InvalidProvider(_)))
        ));
        assert_eq!(flow.store().get("other").unwrap(), None);
    }

    #[test]
    fn begin_returns_a_pkce_url_bound_to_the_verifier_and_state() {
        let flow = flow();
        let a = flow.begin_anthropic_oauth().unwrap();
        let b = flow.begin_anthropic_oauth().unwrap();
        assert_ne!(a.verifier, b.verifier);
        assert_ne!(a.state, b.state);

        let url = reqwest::Url::parse(&a.auth_url).unwrap();
        let q: std::collections::HashMap<_, _> = url.query_pairs().into_owned().collect();
        assert_eq!(url.host_str(), Some("claude.ai"));
        assert_eq!(q["code_challenge"], oauth::challenge_for(&a.verifier));
        assert_eq!(q["code_challenge_method"], "S256");
        assert_eq!(q["state"], a.state);
        assert!(
            !a.auth_url.contains(&a.verifier),
            "the verifier must not be in the URL"
        );
        assert!(!format!("{a:?}").contains(&a.verifier));
    }

    #[tokio::test]
    async fn completing_exchanges_the_code_and_stores_an_oauth_login() {
        let (base, server) = serve(vec![(
            "200 OK",
            r#"{"access_token":"sk-ant-oat01-new","refresh_token":"r-new","expires_in":3600}"#
                .into(),
        )])
        .await;
        let flow = flow().with_endpoints(
            "https://claude.ai/oauth/authorize",
            format!("{base}/v1/oauth/token"),
        );
        let start = flow.begin_anthropic_oauth().unwrap();

        let before = auth::now_secs();
        flow.complete_anthropic_oauth(
            "anthropic",
            &start.verifier,
            &start.state,
            &format!(" thecode#{} \n", start.state),
        )
        .await
        .unwrap();
        let after = auth::now_secs();

        let Some(StoredCredential::OAuth {
            access_token,
            refresh_token,
            expires_at,
        }) = flow.store().get("anthropic").unwrap()
        else {
            panic!("no oauth login stored");
        };
        assert_eq!(access_token, "sk-ant-oat01-new");
        assert_eq!(refresh_token.as_deref(), Some("r-new"));
        let expires_at = expires_at.unwrap();
        assert!(
            (before + 3600..=after + 3600).contains(&expires_at),
            "{expires_at}"
        );

        let req = &server.await.unwrap()[0];
        assert_eq!(req.form_value("code").as_deref(), Some("thecode"));
        assert_eq!(
            req.form_value("code_verifier").as_deref(),
            Some(start.verifier.as_str())
        );
        assert_eq!(
            req.form_value("state").as_deref(),
            Some(start.state.as_str())
        );
    }

    #[tokio::test]
    async fn a_wrong_state_or_malformed_paste_never_reaches_the_token_endpoint() {
        // Nothing listens here: any request would fail with a transport error instead.
        let flow = flow().with_endpoints(
            "https://claude.ai/oauth/authorize",
            "http://127.0.0.1:9/token",
        );
        let start = flow.begin_anthropic_oauth().unwrap();

        let err = flow
            .complete_anthropic_oauth(
                "anthropic",
                &start.verifier,
                &start.state,
                "code#someone-elses-state",
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, AuthFlowError::OAuth(OAuthError::StateMismatch)),
            "{err}"
        );

        let err = flow
            .complete_anthropic_oauth("anthropic", &start.verifier, &start.state, "just-a-code")
            .await
            .unwrap_err();
        assert!(
            matches!(err, AuthFlowError::OAuth(OAuthError::Malformed)),
            "{err}"
        );
        assert_eq!(flow.store().get("anthropic").unwrap(), None);
    }

    #[tokio::test]
    async fn a_rejected_code_stores_nothing_and_reports_the_server_message() {
        let (base, _server) = serve(vec![(
            "400 Bad Request",
            r#"{"error":"invalid_grant","error_description":"Invalid authorization code"}"#.into(),
        )])
        .await;
        let flow = flow().with_endpoints("https://claude.ai/oauth/authorize", format!("{base}/t"));
        let start = flow.begin_anthropic_oauth().unwrap();
        let err = flow
            .complete_anthropic_oauth(
                "anthropic",
                &start.verifier,
                &start.state,
                &format!("bad#{}", start.state),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("invalid_grant: Invalid authorization code"),
            "{err}"
        );
        assert_eq!(flow.store().get("anthropic").unwrap(), None);
    }

    #[test]
    fn logout_removes_one_provider_or_all_of_them() {
        let flow = flow();
        flow.save_api_key("anthropic", "a").unwrap();
        flow.save_api_key("my-gateway", "g").unwrap();
        flow.save_api_key("other", "o").unwrap();

        assert!(flow.logout("other").unwrap());
        assert!(
            !flow.logout("other").unwrap(),
            "second logout finds nothing"
        );

        // `--all` also reaches custom provider ids.
        assert_eq!(flow.logout_all().unwrap(), ["anthropic", "my-gateway"]);
        assert!(flow.store().providers().is_empty());
        assert!(flow.logout_all().unwrap().is_empty());
    }

    #[test]
    fn status_reports_each_source_without_exposing_secrets() {
        let flow = flow();
        flow.store()
            .set(
                "anthropic",
                &StoredCredential::OAuth {
                    access_token: "SECRET-ACCESS".into(),
                    refresh_token: Some("SECRET-REFRESH".into()),
                    expires_at: Some(4242),
                },
            )
            .unwrap();
        flow.save_api_key("other", "SECRET-KEY").unwrap();
        flow.save_api_key("my-gateway", "SECRET-KEYRING").unwrap();
        let env = |k: &str| (k == "MY_GATEWAY_API_KEY").then(|| "SECRET-ENV".to_string());

        let rows = flow.auth_status_with(&env);
        let by = |p: &str| rows.iter().find(|r| r.provider == p).unwrap();
        assert_eq!(
            by("anthropic").status,
            AuthStatus::Keyring(CredentialKind::OAuth)
        );
        assert_eq!(by("anthropic").expires_at, Some(4242));
        // The environment wins over the keyring for custom providers too.
        assert_eq!(
            by("my-gateway").status,
            AuthStatus::Env {
                var: "MY_GATEWAY_API_KEY".into()
            }
        );
        assert_eq!(
            by("other").status,
            AuthStatus::Keyring(CredentialKind::ApiKey)
        );
        assert!(!format!("{rows:?}").contains("SECRET"));
    }

    #[test]
    fn status_prefers_env_over_the_keyring_and_never_errors_on_a_bare_machine() {
        let flow = flow();
        flow.save_api_key("anthropic", "k").unwrap();
        let rows = flow.auth_status_with(&|k: &str| {
            (k == "ANTHROPIC_API_KEY").then(|| "sk-ant-api03-e".to_string())
        });
        assert_eq!(rows[0].provider, "anthropic");
        assert_eq!(rows[0].status.label(), "env");

        let bare = self::flow().auth_status_with(&no_env);
        assert!(bare.iter().all(|r| r.status == AuthStatus::Unauthenticated));
        assert_eq!(
            bare.iter().map(|r| r.provider.as_str()).collect::<Vec<_>>(),
            ["anthropic"]
        );
    }
}
