//! Anthropic Messages API (`/v1/messages`, SSE streaming).

pub(crate) mod auth;
mod catalog;
mod models;
// The login half is used by `auth_flow`, which needs both features.
#[cfg_attr(not(feature = "openai"), allow(dead_code))]
pub(crate) mod oauth;
mod request;
mod signature;
mod sse;
mod tool_names;
mod web;

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::Duration;

use async_trait::async_trait;
use mot_core::{ChatRequest, ChunkStream, ModelInfo, Provider, ProviderError};

pub use auth::{AuthError, Credentials};

use crate::credentials::{CredentialStore, StoredCredential};
use crate::http::{error_chain, send};
use crate::overrides::{ModelOverride, merge};

/// Account name of the Anthropic login in the credential store.
pub(crate) const PROVIDER_ID: &str = models::PROVIDER;

pub const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
const API_VERSION: &str = "2023-06-01";
const OAUTH_BETA: &str =
    "claude-code-20250219,oauth-2025-04-20,fine-grained-tool-streaming-2025-05-14";
/// Claude Code version advertised in the OAuth `user-agent`. Bump this when
/// Anthropic starts rejecting the current one.
pub const CLAUDE_CODE_VERSION: &str = "2.1.339";
/// `max_tokens` is mandatory on this API; used when the request leaves it unset.
const DEFAULT_MAX_TOKENS: u32 = 16_384;
/// Safety cap on `/v1/models` pagination.
const MAX_MODEL_PAGES: usize = 10;
/// Web searches and fetches run server-side and can take a while.
const WEB_TOOL_TIMEOUT: Duration = Duration::from_secs(180);

/// What requests authenticate with right now.
enum AuthState {
    Ready {
        credentials: Credentials,
        /// Only for keyring OAuth logins: what is needed to renew the token.
        oauth: Option<auth::OAuthMeta>,
    },
    /// Nothing usable was found; the text says how to sign in.
    Missing(String),
}

impl AuthState {
    fn from_resolved(resolved: Result<auth::Resolved, AuthError>) -> Self {
        match resolved {
            Ok(r) => Self::Ready {
                credentials: r.credentials,
                oauth: r.oauth,
            },
            Err(e) => Self::Missing(e.to_string()),
        }
    }
}

pub struct AnthropicProvider {
    /// Behind an async lock so concurrent requests share one token refresh
    /// (refresh tokens are single-use).
    auth: tokio::sync::Mutex<AuthState>,
    /// Where keyring logins are persisted and reloaded from; `None` for fixed credentials.
    store: Option<CredentialStore>,
    /// Name of this instance: its keyring account, `Provider::name` and the
    /// `provider` of the models it lists.
    id: String,
    /// Environment variables checked before the keyring, highest priority first.
    env_vars: Vec<String>,
    token_url: String,
    base_url: String,
    overrides: BTreeMap<String, ModelOverride>,
    /// Built on first request so startup never pays for TLS initialization.
    client: OnceLock<reqwest::Client>,
}

impl AnthropicProvider {
    fn with_state(state: AuthState, store: Option<CredentialStore>) -> Self {
        Self {
            auth: tokio::sync::Mutex::new(state),
            store,
            id: PROVIDER_ID.to_string(),
            overrides: BTreeMap::new(),
            env_vars: crate::credentials::env_vars(PROVIDER_ID),
            token_url: oauth::TOKEN_URL.to_string(),
            base_url: DEFAULT_BASE_URL.to_string(),
            client: OnceLock::new(),
        }
    }

    /// Fixed credentials: never refreshed, never reloaded.
    pub fn new(credentials: Credentials) -> Self {
        Self::with_state(
            AuthState::Ready {
                credentials,
                oauth: None,
            },
            None,
        )
    }

    /// Credentials from the environment, then `store` (see `auth`), and the API origin from `ANTHROPIC_BASE_URL` when set.
    ///
    /// Never fails: with nothing to authenticate with, requests fail with
    /// [`ProviderError::Auth`] telling the user to sign in, so a UI can start
    /// and offer to. Keyring logins are renewed transparently shortly before
    /// they expire; [`reload_credentials`](Self::reload_credentials) picks up a
    /// login made while running.
    pub fn from_store(store: CredentialStore) -> Self {
        Self::named(PROVIDER_ID, store)
    }

    /// A named instance: credentials come from the keyring entry `id` and from
    /// the environment variables derived from it (`<ID>_API_KEY`; the built-in
    /// `anthropic` keeps `ANTHROPIC_OAUTH_TOKEN` / `ANTHROPIC_API_KEY`).
    /// Several instances with different ids can hold different accounts.
    pub fn named(id: impl Into<String>, store: CredentialStore) -> Self {
        let id = id.into();
        let vars = crate::credentials::env_vars(&id);
        let state = AuthState::from_resolved(auth::resolve_system(&id, &vars, Some(&store)));
        let mut provider = Self::with_state(state, Some(store));
        provider.id = id;
        provider.env_vars = vars;
        // The environment override belongs to the built-in provider only.
        match std::env::var("ANTHROPIC_BASE_URL") {
            Ok(url) if provider.id == PROVIDER_ID && !url.trim().is_empty() => {
                provider.with_base_url(url.trim())
            }
            _ => provider,
        }
    }

    /// [`from_store`](Self::from_store) with the platform keyring.
    pub fn from_env() -> Self {
        Self::from_store(CredentialStore::os())
    }

    /// Read credentials from these environment variables (highest priority
    /// first) instead of the ones derived from the id, then re-resolve.
    pub fn with_env_vars(mut self, vars: Vec<String>) -> Self {
        self.env_vars = vars;
        let (id, vars) = (self.id.clone(), self.env_vars.clone());
        let resolved = auth::resolve_system(&id, &vars, self.store.as_ref());
        self.auth = tokio::sync::Mutex::new(AuthState::from_resolved(resolved));
        self
    }

    /// The instance name (keyring account and the `provider` of its models).
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Why requests would fail for lack of credentials (how to sign in), or
    /// `None` when there are usable ones. Never touches the network.
    pub async fn auth_problem(&self) -> Option<String> {
        match &*self.auth.lock().await {
            AuthState::Missing(reason) => Some(reason.clone()),
            AuthState::Ready { .. } => None,
        }
    }

    /// Re-resolve credentials, e.g. after `login` or `logout` while running.
    /// No effect on providers built with [`new`](Self::new).
    pub async fn reload_credentials(&self) {
        let (id, vars) = (self.id.clone(), self.env_vars.clone());
        self.reload_using(move |store| auth::resolve_system(&id, &vars, Some(store)))
            .await;
    }

    async fn reload_using(
        &self,
        resolve: impl FnOnce(&CredentialStore) -> Result<auth::Resolved, AuthError> + Send + 'static,
    ) {
        let Some(store) = self.store.clone() else {
            return;
        };
        if let Some(resolved) = blocking(move || resolve(&store)).await {
            *self.auth.lock().await = AuthState::from_resolved(resolved);
        }
    }

    /// Override the OAuth token endpoint (tests).
    #[cfg(test)]
    fn with_token_url(mut self, url: impl Into<String>) -> Self {
        self.token_url = url.into();
        self
    }

    /// Override the API origin (proxies, tests). A trailing `/` is ignored.
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into().trim_end_matches('/').to_string();
        self
    }

    /// Limits that win over what the API reports. These models are always listed.
    pub fn with_model_overrides(mut self, overrides: BTreeMap<String, ModelOverride>) -> Self {
        self.overrides = overrides;
        self
    }

    fn client(&self) -> Result<&reqwest::Client, ProviderError> {
        if let Some(c) = self.client.get() {
            return Ok(c);
        }
        let client = reqwest::Client::builder()
            .user_agent(concat!("mot/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(15))
            // Idle gap between body chunks; the API sends pings while thinking.
            .read_timeout(Duration::from_secs(120))
            .build()
            .map_err(|e| ProviderError::Request(error_chain(&e)))?;
        Ok(self.client.get_or_init(|| client))
    }

    /// Credentials for a request now, renewing an expiring keyring login first.
    async fn credentials(&self) -> Result<Credentials, ProviderError> {
        self.credentials_at(auth::now_secs()).await
    }

    async fn credentials_at(&self, now: i64) -> Result<Credentials, ProviderError> {
        let mut state = self.auth.lock().await;
        let (credentials, oauth) = match &mut *state {
            AuthState::Missing(reason) => return Err(ProviderError::Auth(reason.clone())),
            AuthState::Ready { credentials, oauth } => (credentials, oauth),
        };
        if let Some(meta) = oauth {
            if meta.is_due(now) {
                self.renew(credentials, meta, now).await?;
            } else if meta.is_expired(now) {
                return Err(expired_login(None));
            }
        }
        Ok(credentials.clone())
    }

    /// Exchange the refresh token for a new access token and persist the pair.
    /// Only called when `meta` has a refresh token and expires within the skew.
    async fn renew(
        &self,
        credentials: &mut Credentials,
        meta: &mut auth::OAuthMeta,
        now: i64,
    ) -> Result<(), ProviderError> {
        let Some(refresh_token) = meta.refresh_token.clone() else {
            return Ok(());
        };
        // Another mot process may have rotated the pair already; the refresh
        // token we hold would then be spent, so adopt the stored login instead.
        let id = self.id.clone();
        if let Some(store) = self.store.clone()
            && let Some(Ok(Some(StoredCredential::OAuth {
                access_token,
                refresh_token,
                expires_at,
            }))) = blocking(move || store.get(&id)).await
            && !matches!(&*credentials, Credentials::OAuth(t) if *t == access_token)
            && expires_at.is_some_and(|e| e.saturating_sub(now) > auth::REFRESH_SKEW_SECS)
        {
            *credentials = Credentials::OAuth(access_token);
            *meta = auth::OAuthMeta {
                refresh_token,
                expires_at,
            };
            return Ok(());
        }

        match oauth::refresh(self.client()?, &self.token_url, &refresh_token).await {
            Ok(tokens) => {
                let stored = tokens.into_stored(now, Some(&refresh_token));
                if let StoredCredential::OAuth {
                    access_token,
                    refresh_token,
                    expires_at,
                } = &stored
                {
                    *credentials = Credentials::OAuth(access_token.clone());
                    *meta = auth::OAuthMeta {
                        refresh_token: refresh_token.clone(),
                        expires_at: *expires_at,
                    };
                }
                // The session keeps working from memory if the keyring write
                // fails; the next start would then need a fresh login.
                if let Some(store) = self.store.clone() {
                    let id = self.id.clone();
                    blocking(move || store.set(&id, &stored)).await;
                }
                Ok(())
            }
            // Within the skew window the old token still works.
            Err(_) if !meta.is_expired(now) => Ok(()),
            Err(e) => Err(expired_login(Some(&e))),
        }
    }

    /// Subscription OAuth tokens are only accepted from Claude Code, so those
    /// requests carry its fingerprint (see `authorize` and `request::build_body`).
    fn authorize(
        credentials: &Credentials,
        rb: reqwest::RequestBuilder,
        extra_beta: Option<&str>,
    ) -> reqwest::RequestBuilder {
        match credentials {
            Credentials::ApiKey(key) => {
                let rb = rb.header("x-api-key", key);
                match extra_beta {
                    Some(beta) => rb.header("anthropic-beta", beta),
                    None => rb,
                }
            }
            Credentials::OAuth(token) => {
                let beta = match extra_beta {
                    Some(extra) => format!("{OAUTH_BETA},{extra}"),
                    None => OAUTH_BETA.to_string(),
                };
                rb.bearer_auth(token)
                    .header("anthropic-beta", beta)
                    // Overrides the client's default user agent.
                    .header(
                        "user-agent",
                        format!("claude-cli/{CLAUDE_CODE_VERSION} (external, cli)"),
                    )
                    .header("x-app", "cli")
            }
        }
    }

    /// Request to `path` with the headers every call shares: API version and
    /// credentials (including the OAuth fingerprint). `stream`, `fetch_models`
    /// and the web tools all go through here.
    fn request(
        &self,
        credentials: &Credentials,
        method: reqwest::Method,
        path: &str,
    ) -> Result<reqwest::RequestBuilder, ProviderError> {
        self.request_with_beta(credentials, method, path, None)
    }

    fn request_with_beta(
        &self,
        credentials: &Credentials,
        method: reqwest::Method,
        path: &str,
        extra_beta: Option<&str>,
    ) -> Result<reqwest::RequestBuilder, ProviderError> {
        let rb = self
            .client()?
            .request(method, format!("{}{}", self.base_url, path))
            .header("anthropic-version", API_VERSION);
        Ok(Self::authorize(credentials, rb, extra_beta))
    }

    /// One non-streaming Messages request; the whole response as JSON.
    async fn messages_json(
        &self,
        credentials: &Credentials,
        body: &serde_json::Value,
        extra_beta: Option<&str>,
    ) -> Result<serde_json::Value, ProviderError> {
        let rb = self
            .request_with_beta(
                credentials,
                reqwest::Method::POST,
                "/v1/messages",
                extra_beta,
            )?
            .header("content-type", "application/json")
            .timeout(WEB_TOOL_TIMEOUT)
            .body(body.to_string());
        let text = send(rb)
            .await?
            .text()
            .await
            .map_err(|e| ProviderError::Request(error_chain(&e)))?;
        serde_json::from_str(&text)
            .map_err(|e| ProviderError::Protocol(format!("invalid response body: {e}")))
    }

    /// Live `GET /v1/models`: all pages, retired models dropped, newest first.
    pub async fn fetch_models(&self) -> Result<Vec<ModelInfo>, ProviderError> {
        let credentials = self.credentials().await?;
        let mut models = Vec::new();
        let mut after: Option<String> = None;
        for _ in 0..MAX_MODEL_PAGES {
            let path = match &after {
                Some(id) => format!("/v1/models?limit=1000&after_id={id}"),
                None => "/v1/models?limit=1000".to_string(),
            };
            let rb = self
                .request(&credentials, reqwest::Method::GET, &path)?
                .timeout(Duration::from_secs(10));
            let text = send(rb)
                .await?
                .text()
                .await
                .map_err(|e| ProviderError::Request(error_chain(&e)))?;
            let page = models::parse_page(&text)?;
            models.extend(page.models);
            match page.next {
                Some(next) => after = Some(next),
                None => break,
            }
        }
        Ok(self.relabel(models))
    }

    /// Models attributed to this instance, so `<provider>/<model>` ids use its
    /// name, with configured limits applied.
    fn relabel(&self, mut models: Vec<ModelInfo>) -> Vec<ModelInfo> {
        for m in &mut models {
            m.provider = self.id.clone();
        }
        merge(models, &self.overrides, &self.id)
    }

    /// Curated models used when live discovery is unavailable.
    pub fn fallback_models() -> Vec<ModelInfo> {
        models::fallback_models()
    }

    /// [`fallback_models`](Self::fallback_models) attributed to this instance.
    pub fn builtin_models(&self) -> Vec<ModelInfo> {
        self.relabel(Self::fallback_models())
    }
}

#[async_trait]
impl Provider for AnthropicProvider {
    fn name(&self) -> &str {
        &self.id
    }

    /// Requests ask for the default `ephemeral` cache, which lasts 5 minutes.
    fn cache_ttl(&self) -> std::time::Duration {
        std::time::Duration::from_secs(5 * 60)
    }

    async fn stream(&self, request: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
        let credentials = self.credentials().await?;
        let claude_code = credentials.is_oauth();
        let body = request::build_body(&request, DEFAULT_MAX_TOKENS, claude_code, &self.id)
            .map_err(|e| ProviderError::Request(format!("cannot encode request: {e}")))?;
        let rb = self
            .request(&credentials, reqwest::Method::POST, "/v1/messages")?
            .header("content-type", "application/json")
            .header("accept", "text/event-stream")
            .body(body);
        let response = send(rb).await?;
        Ok(sse::chunk_stream(
            response.bytes_stream(),
            claude_code,
            signature::tag(&self.id),
        ))
    }

    /// Live listing, or the built-in list if the endpoint is unreachable,
    /// rejected (e.g. token scope) or returns nothing usable. Use
    /// [`AnthropicProvider::fetch_models`] to see the failure instead.
    async fn list_models(&self) -> Result<Vec<ModelInfo>, ProviderError> {
        match self.fetch_models().await {
            Ok(models) if !models.is_empty() => Ok(models),
            _ => Ok(self.builtin_models()),
        }
    }

    fn supports_web_search(&self) -> bool {
        true
    }

    fn supports_web_fetch(&self) -> bool {
        true
    }

    async fn web_search(&self, model: &str, query: &str) -> Result<String, ProviderError> {
        let credentials = self.credentials().await?;
        let body = web::search_body(model, query, credentials.is_oauth());
        web::format_search(&self.messages_json(&credentials, &body, None).await?)
    }

    async fn web_fetch(&self, model: &str, url: &str) -> Result<String, ProviderError> {
        let credentials = self.credentials().await?;
        let body = web::fetch_body(model, url, credentials.is_oauth());
        web::format_fetch(
            &self
                .messages_json(&credentials, &body, Some(web::WEB_FETCH_BETA))
                .await?,
        )
    }
}

/// Run blocking keyring IO off the async workers. `None` if the task died.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    tokio::task::spawn_blocking(f).await.ok()
}

fn expired_login(cause: Option<&oauth::OAuthError>) -> ProviderError {
    let why = match cause {
        Some(e) => format!("could not be renewed ({e})"),
        None => "has expired".to_string(),
    };
    ProviderError::Auth(format!(
        "your Anthropic login {why}; run `mot login` (or /login in the TUI) to sign in again"
    ))
}

#[cfg(test)]
mod tests;
