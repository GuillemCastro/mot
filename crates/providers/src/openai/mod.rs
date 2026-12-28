//! OpenAI with an API key or a ChatGPT sign-in, over the Responses API (`/responses`) or Chat
//! Completions (`/chat/completions`), both SSE streaming.
//!
//! Also serves OpenAI-compatible servers through
//! [`with_base_url`](OpenAiProvider::with_base_url), where Chat Completions is
//! the default wire. OpenAI-only request fields are sent to the official
//! endpoint only.
//!
//! A keyring OAuth login is a ChatGPT sign-in: requests then go to the
//! ChatGPT backend ([`chatgpt::BACKEND_URL`]) and the token is refreshed
//! before it expires.

mod catalog;
mod chat;
// The login half is used by `auth_flow`, which needs both features.
#[cfg_attr(not(feature = "anthropic"), allow(dead_code))]
pub mod chatgpt;
mod efforts;
mod models;
mod request;
mod signature;
mod sse;
mod web;

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use mot_core::{ChatRequest, ChunkStream, ModelInfo, Provider, ProviderError};

use crate::credentials::{self, CredentialStore, StoredCredential};
use crate::http::{error_chain, send};
use crate::overrides::{ModelOverride, merge};

/// Account name of the built-in login in the credential store.
pub const PROVIDER_ID: &str = "openai";

pub const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// The request and stream format of an endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireApi {
    /// `POST /responses`.
    Responses,
    /// `POST /chat/completions`.
    Chat,
}

/// Refresh a ChatGPT token this long before it expires.
const REFRESH_SKEW: i64 = 60;

/// A ChatGPT sign-in.
#[derive(Clone)]
struct ChatGptLogin {
    access_token: String,
    refresh_token: Option<String>,
    /// Unix seconds.
    expires_at: Option<i64>,
    account_id: String,
}

/// What requests authenticate with right now.
enum AuthState {
    Key(String),
    ChatGpt(ChatGptLogin),
    /// Nothing usable was found. The text says how to sign in.
    Missing(String),
}

pub struct OpenAiProvider {
    /// Name of this instance: its keyring account, `Provider::name` and the
    /// `provider` of the models it lists.
    id: String,
    /// Environment variables checked before the keyring, highest priority first.
    env_vars: Vec<String>,
    /// Where keyring logins are read from. `None` for fixed credentials.
    store: Option<CredentialStore>,
    auth: Mutex<AuthState>,
    /// The server needs no key (a local one), so no credentials are sent.
    keyless: bool,
    web_search: Option<bool>,

    base_url: String,
    /// `None` picks the endpoint's default (see [`wire_api`](Self::wire_api)).
    wire_api: Option<WireApi>,
    /// Configured limits per model id. Configured ids are always listed.
    overrides: BTreeMap<String, ModelOverride>,
    /// Built on first request so startup never pays for TLS initialization.
    client: OnceLock<reqwest::Client>,
    /// ChatGPT endpoints, overridable for tests.
    chatgpt_url: String,
    token_url: String,
    /// Serializes token refreshes: refresh tokens are single-use.
    refreshing: tokio::sync::Mutex<()>,
}

/// How a request is sent.
struct Route {
    base_url: String,
    bearer: Option<String>,
    /// Set for the ChatGPT backend.
    account_id: Option<String>,
}

impl OpenAiProvider {
    fn with_state(id: String, state: AuthState, store: Option<CredentialStore>) -> Self {
        Self {
            env_vars: credentials::env_vars(&id),
            id,
            store,
            auth: Mutex::new(state),
            keyless: false,
            web_search: None,
            base_url: DEFAULT_BASE_URL.to_string(),
            wire_api: None,
            overrides: BTreeMap::new(),
            client: OnceLock::new(),
            chatgpt_url: chatgpt::BACKEND_URL.to_string(),
            token_url: chatgpt::TOKEN_URL.to_string(),
            refreshing: tokio::sync::Mutex::new(()),
        }
    }

    /// A fixed API key: never reloaded.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self::with_state(
            PROVIDER_ID.to_string(),
            AuthState::Key(api_key.into()),
            None,
        )
    }

    /// A named instance. The key comes from the environment variables derived
    /// from `id` (`<ID>_API_KEY`), then from the keyring entry `id`.
    ///
    /// Never fails: with no key, requests fail with [`ProviderError::Auth`]
    /// telling the user to sign in, so a UI can start and offer to. Reads the
    /// keyring, so call it off the async runtime.
    pub fn named(id: impl Into<String>, store: CredentialStore) -> Self {
        let id = id.into();
        let state = resolve(&id, &credentials::env_vars(&id), &store);
        Self::with_state(id, state, Some(store))
    }

    /// Read the key from these environment variables (highest priority first)
    /// instead of the ones derived from the id, then re-resolve.
    pub fn with_env_vars(mut self, vars: Vec<String>) -> Self {
        self.env_vars = vars;
        if let Some(store) = &self.store {
            *lock(&self.auth) = resolve(&self.id, &self.env_vars, store);
        }
        self
    }

    /// Override the API root (`https://api.openai.com/v1` by default). A
    /// trailing `/` is ignored. Anything but the official root counts as a
    /// custom endpoint: no OpenAI-only request fields and `chat` is the
    /// default wire.
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into().trim_end_matches('/').to_string();
        self
    }

    pub fn with_wire_api(mut self, wire_api: WireApi) -> Self {
        self.wire_api = Some(wire_api);
        self
    }

    /// Limits for these model ids, winning over what the server reports.
    /// Ids the server does not list are listed anyway.
    pub fn with_model_overrides(mut self, overrides: BTreeMap<String, ModelOverride>) -> Self {
        self.overrides = overrides;
        self
    }

    /// Use other ChatGPT backend and token URLs (tests).
    #[doc(hidden)]
    pub fn with_chatgpt_endpoints(
        mut self,
        backend: impl Into<String>,
        token: impl Into<String>,
    ) -> Self {
        self.chatgpt_url = backend.into();
        self.token_url = token.into();
        self
    }

    /// Whether requests go to the ChatGPT backend (a ChatGPT sign-in).
    pub fn is_chatgpt(&self) -> bool {
        !self.keyless && matches!(&*lock(&self.auth), AuthState::ChatGpt(_))
    }

    /// For servers that need no key: nothing is ever sent as credentials.
    pub fn without_auth(mut self) -> Self {
        self.keyless = true;
        self
    }

    /// Override the default native search capability.
    pub fn with_web_search(mut self, enabled: bool) -> Self {
        self.web_search = Some(enabled);
        self
    }

    /// The instance name (keyring account and the `provider` of its models).
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Whether this is the official endpoint, where OpenAI-only features apply.
    fn native(&self) -> bool {
        self.base_url == DEFAULT_BASE_URL
    }

    /// The explicit wire, else `responses` for the official endpoint and
    /// `chat` for any other.
    pub fn wire_api(&self) -> WireApi {
        self.wire_api.unwrap_or(if self.native() {
            WireApi::Responses
        } else {
            WireApi::Chat
        })
    }

    /// Why requests would fail for lack of a key (how to sign in), or `None`
    /// when there is one. Never touches the network.
    pub async fn auth_problem(&self) -> Option<String> {
        if self.keyless {
            return None;
        }
        match &*lock(&self.auth) {
            AuthState::Missing(reason) => Some(reason.clone()),
            AuthState::Key(_) | AuthState::ChatGpt(_) => None,
        }
    }

    /// Re-resolve the key, e.g. after `login` or `logout` while running. No
    /// effect on providers built with [`new`](Self::new).
    pub async fn reload_credentials(&self) {
        let Some(store) = self.store.clone() else {
            return;
        };
        let (id, vars) = (self.id.clone(), self.env_vars.clone());
        if let Ok(state) = tokio::task::spawn_blocking(move || resolve(&id, &vars, &store)).await {
            *lock(&self.auth) = state;
        }
    }

    /// The models offered in pickers without asking the server: the built-in
    /// catalog on the official endpoint, plus configured models. Other ids
    /// can be typed.
    pub fn builtin_models(&self) -> Vec<ModelInfo> {
        merge(self.catalog_models(), &self.overrides, &self.id)
    }

    /// Whether [`fetch_models`](Self::fetch_models) asks a server: custom
    /// endpoints, and ChatGPT sign-ins (whose models depend on the plan). The
    /// official API list is huge and mostly not chat models.
    pub fn discovers_models(&self) -> bool {
        !self.native() || self.is_chatgpt()
    }

    /// A custom endpoint's live list (`GET {base_url}/models`), unfiltered,
    /// with configured overrides applied and configured models appended. The
    /// official endpoint returns [`builtin_models`](Self::builtin_models).
    pub async fn fetch_models(&self) -> Result<Vec<ModelInfo>, ProviderError> {
        if !self.discovers_models() {
            return Ok(self.builtin_models());
        }
        if self.is_chatgpt() {
            return self.fetch_chatgpt_models().await;
        }
        let mut rb = self
            .client()?
            .get(format!("{}/models", self.base_url))
            .timeout(Duration::from_secs(10));
        if let Some(key) = self.api_key()? {
            rb = rb.bearer_auth(key);
        }
        let text = send(rb)
            .await?
            .text()
            .await
            .map_err(|e| ProviderError::Request(error_chain(&e)))?;
        let listed = models::parse(&text, &self.id)?;
        Ok(merge(listed, &self.overrides, &self.id))
    }

    /// The ChatGPT backend's list for this account, with limits from the
    /// built-in catalog where it knows the model.
    async fn fetch_chatgpt_models(&self) -> Result<Vec<ModelInfo>, ProviderError> {
        let route = self.route().await?;
        let mut rb = self
            .client()?
            .get(format!(
                "{}/models?client_version={}",
                route.base_url,
                chatgpt::CLIENT_VERSION
            ))
            .header("originator", chatgpt::ORIGINATOR)
            .timeout(Duration::from_secs(10));
        if let Some(key) = route.bearer {
            rb = rb.bearer_auth(key);
        }
        if let Some(account) = route.account_id {
            rb = rb.header("chatgpt-account-id", account);
        }
        let text = send(rb)
            .await?
            .text()
            .await
            .map_err(|e| ProviderError::Request(error_chain(&e)))?;
        let listed = chatgpt::parse_models(&text).map_err(ProviderError::Protocol)?;
        if listed.is_empty() {
            return Err(ProviderError::Protocol(
                "the ChatGPT backend lists no models".into(),
            ));
        }
        let models = listed
            .into_iter()
            .map(|m| {
                let known = catalog::MODELS.iter().find(|c| c.id == m.id);
                ModelInfo {
                    display_name: m.name,
                    provider: self.id.clone(),
                    context_window: m.context_window.or(known.map(|c| c.context)),
                    max_output_tokens: known.map(|c| c.max_output),
                    id: m.id,
                }
            })
            .collect();
        Ok(merge(models, &self.overrides, &self.id))
    }

    fn catalog_models(&self) -> Vec<ModelInfo> {
        if self.is_chatgpt() {
            return chatgpt::FALLBACK_MODELS
                .iter()
                .map(|id| {
                    let known = catalog::MODELS.iter().find(|c| c.id == *id);
                    ModelInfo {
                        id: id.to_string(),
                        display_name: known.map_or_else(|| id.to_string(), |c| c.name.to_string()),
                        provider: self.id.clone(),
                        context_window: known.map(|c| c.context),
                        max_output_tokens: known.map(|c| c.max_output),
                    }
                })
                .collect();
        }
        if !self.native() {
            return Vec::new();
        }
        catalog::MODELS
            .iter()
            .filter(|m| m.listed)
            .map(|m| ModelInfo {
                id: m.id.to_string(),
                display_name: m.name.to_string(),
                provider: self.id.clone(),
                context_window: Some(m.context),
                max_output_tokens: Some(m.max_output),
            })
            .collect()
    }

    fn client(&self) -> Result<&reqwest::Client, ProviderError> {
        if let Some(c) = self.client.get() {
            return Ok(c);
        }
        let client = reqwest::Client::builder()
            .user_agent(concat!("mot/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(15))
            // Idle gap between body chunks. High-effort reasoning can stay
            // silent for minutes before the first event.
            .read_timeout(Duration::from_secs(300))
            .build()
            .map_err(|e| ProviderError::Request(error_chain(&e)))?;
        Ok(self.client.get_or_init(|| client))
    }

    /// The bearer token for a request: `None` for keyless servers.
    fn api_key(&self) -> Result<Option<String>, ProviderError> {
        if self.keyless {
            return Ok(None);
        }
        match &*lock(&self.auth) {
            AuthState::Key(key) => Ok(Some(key.clone())),
            AuthState::ChatGpt(login) => Ok(Some(login.access_token.clone())),
            AuthState::Missing(reason) => Err(ProviderError::Auth(reason.clone())),
        }
    }

    /// Where and how the next request goes. Refreshes a ChatGPT token that
    /// expires within [`REFRESH_SKEW`].
    async fn route(&self) -> Result<Route, ProviderError> {
        let login = match &*lock(&self.auth) {
            _ if self.keyless => None,
            AuthState::ChatGpt(login) => Some(login.clone()),
            AuthState::Key(key) => {
                return Ok(Route {
                    base_url: self.base_url.clone(),
                    bearer: Some(key.clone()),
                    account_id: None,
                });
            }
            AuthState::Missing(reason) => return Err(ProviderError::Auth(reason.clone())),
        };
        let Some(login) = login else {
            return Ok(Route {
                base_url: self.base_url.clone(),
                bearer: None,
                account_id: None,
            });
        };
        let login = self.fresh(login).await?;
        Ok(Route {
            base_url: self.chatgpt_url.clone(),
            bearer: Some(login.access_token),
            account_id: Some(login.account_id),
        })
    }

    /// `login`, refreshed and persisted when it is due.
    async fn fresh(&self, login: ChatGptLogin) -> Result<ChatGptLogin, ProviderError> {
        let now = crate::oauth::now_secs();
        if login.expires_at.is_none_or(|t| t - REFRESH_SKEW > now) {
            return Ok(login);
        }
        let _guard = self.refreshing.lock().await;
        // Another request may have refreshed while this one waited.
        if let AuthState::ChatGpt(current) = &*lock(&self.auth)
            && current.expires_at.is_none_or(|t| t - REFRESH_SKEW > now)
        {
            return Ok(current.clone());
        }
        let expired = login.expires_at.is_some_and(|t| t <= now);
        let Some(refresh_token) = login.refresh_token.clone() else {
            return if expired {
                Err(ProviderError::Auth(
                    self.relogin("the ChatGPT sign-in expired"),
                ))
            } else {
                Ok(login)
            };
        };
        match chatgpt::refresh(self.client()?, &self.token_url, &refresh_token).await {
            Ok(tokens) => {
                let id_token = tokens.id_token.clone();
                let stored = tokens.into_stored(now, Some(&refresh_token));
                let Some(fresh) = chatgpt_login(&stored, id_token.as_deref()) else {
                    return Err(ProviderError::Auth(
                        self.relogin("the refreshed ChatGPT token names no account"),
                    ));
                };
                if let Some(store) = self.store.clone() {
                    let id = self.id.clone();
                    let _ = tokio::task::spawn_blocking(move || store.set(&id, &stored)).await;
                }
                *lock(&self.auth) = AuthState::ChatGpt(fresh.clone());
                Ok(fresh)
            }
            // A still-valid token keeps working until it expires.
            Err(_) if !expired => Ok(login),
            Err(e) => Err(ProviderError::Auth(
                self.relogin(&format!("the ChatGPT sign-in could not be renewed ({e})")),
            )),
        }
    }

    async fn run_web(
        &self,
        model: &str,
        body: serde_json::Value,
        target: Option<&reqwest::Url>,
    ) -> Result<String, ProviderError> {
        let hint = "Set `web_search_model = \"gpt-6-luna\"` under this provider in config.toml, using a model that supports web search";
        if model.trim().is_empty() {
            return Err(ProviderError::Unsupported(format!(
                "no web search model configured. {hint}"
            )));
        }
        let route = self.route().await?;
        let mut rb = self
            .client()?
            .post(format!("{}/responses", route.base_url))
            .header("accept", "text/event-stream")
            .timeout(Duration::from_secs(90))
            .header("content-type", "application/json")
            .body(body.to_string());
        if let Some(key) = route.bearer {
            rb = rb.bearer_auth(key);
        }
        if let Some(account) = route.account_id {
            rb = rb
                .header("chatgpt-account-id", account)
                .header("openai-beta", "responses=experimental")
                .header("originator", chatgpt::ORIGINATOR);
        }
        let operation = if target.is_some() {
            "web fetch"
        } else {
            "web search"
        };
        let response = send(rb).await.map_err(|e| match e {
            ProviderError::Api { status, message } => {
                let mut message = format!("{operation} with model {model:?} failed: {message}");
                if matches!(status, 400 | 404 | 422) {
                    message.push_str(&format!(". {hint}"));
                }
                ProviderError::Api { status, message }
            }
            ProviderError::Retryable {
                reason,
                message,
                retry_after,
            } => ProviderError::Retryable {
                reason,
                message: format!("{operation} with model {model:?} failed: {message}"),
                retry_after,
            },
            e => e,
        })?;
        web::answer(response, target).await
    }

    fn relogin(&self, why: &str) -> String {
        format!("{why}. Run `mot login {}` (or /login in the TUI)", self.id)
    }
}

/// A ChatGPT login from a stored OAuth credential. The account comes from
/// the ID token when there is one, else from the access token.
fn chatgpt_login(stored: &StoredCredential, id_token: Option<&str>) -> Option<ChatGptLogin> {
    let StoredCredential::OAuth {
        access_token,
        refresh_token,
        expires_at,
    } = stored
    else {
        return None;
    };
    let account_id = id_token
        .and_then(chatgpt::account_id)
        .or_else(|| chatgpt::account_id(access_token))?;
    Some(ChatGptLogin {
        access_token: access_token.clone(),
        refresh_token: refresh_token.clone(),
        expires_at: expires_at.or_else(|| chatgpt::expires_at(access_token)),
        account_id,
    })
}

/// Environment, then keyring. Never fails: a missing or unreadable key becomes
/// a state that explains how to sign in.
fn resolve(id: &str, vars: &[String], store: &CredentialStore) -> AuthState {
    resolve_with(id, vars, &|k| std::env::var(k).ok(), store)
}

fn resolve_with(
    id: &str,
    vars: &[String],
    env: &dyn Fn(&str) -> Option<String>,
    store: &CredentialStore,
) -> AuthState {
    let how = format!(
        "run `mot login {id}` (or /login in the TUI), or set {}",
        vars.join(" / ")
    );
    if credentials::env_secret_in(vars, env).is_none()
        && let Ok(Some(stored @ StoredCredential::OAuth { .. })) = store.get(id)
    {
        return match chatgpt_login(&stored, None) {
            Some(login) => AuthState::ChatGpt(login),
            None => AuthState::Missing(format!(
                "the stored {id} sign-in names no ChatGPT account: {how}"
            )),
        };
    }
    match credentials::resolve_secret_with(id, vars, env, store) {
        Ok(Some(found)) => AuthState::Key(found.secret),
        Ok(None) => AuthState::Missing(format!("not signed in to {id}: {how}")),
        Err(e) => AuthState::Missing(format!(
            "not signed in to {id}, and the OS keyring could not be read ({e}). Set {} instead",
            vars.join(" / ")
        )),
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

#[async_trait]
impl Provider for OpenAiProvider {
    fn name(&self) -> &str {
        &self.id
    }

    async fn stream(&self, request: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
        let route = self.route().await?;
        let chatgpt = route.account_id.is_some();
        let wire = if chatgpt {
            WireApi::Responses
        } else {
            self.wire_api()
        };
        let (path, body) = match wire {
            WireApi::Responses => (
                "responses",
                request::build_body(&request, self.native(), chatgpt, &self.id),
            ),
            WireApi::Chat => (
                "chat/completions",
                chat::build_body(&request, self.native()),
            ),
        };
        let body =
            body.map_err(|e| ProviderError::Request(format!("cannot encode request: {e}")))?;
        let mut rb = self
            .client()?
            .post(format!("{}/{path}", route.base_url))
            .header("content-type", "application/json")
            .header("accept", "text/event-stream")
            .body(body);
        if let Some(key) = route.bearer {
            rb = rb.bearer_auth(key);
        }
        if let Some(account) = route.account_id {
            rb = rb
                .header("chatgpt-account-id", account)
                .header("openai-beta", "responses=experimental")
                .header("originator", chatgpt::ORIGINATOR);
            if let Some(session) = request.session_id.filter(|s| !s.is_empty()) {
                rb = rb.header("session_id", session);
            }
        }
        let response = send(rb).await?;
        Ok(match wire {
            WireApi::Responses => {
                sse::chunk_stream(response.bytes_stream(), signature::tag(&self.id))
            }
            WireApi::Chat => sse::drive(response.bytes_stream(), chat::ChatParser::new()),
        })
    }

    fn supports_web_search(&self) -> bool {
        self.web_search.unwrap_or_else(|| self.native())
    }

    async fn web_search(&self, model: &str, query: &str) -> Result<String, ProviderError> {
        if !self.supports_web_search() {
            return Err(ProviderError::Unsupported(
                "native web search is disabled".into(),
            ));
        }
        self.run_web(model, web::body(model, query), None).await
    }

    fn supports_web_fetch(&self) -> bool {
        self.native() && self.supports_web_search()
    }

    async fn web_fetch(&self, model: &str, url: &str) -> Result<String, ProviderError> {
        if !self.supports_web_fetch() {
            return Err(ProviderError::Unsupported(
                "OpenAI page fetch is disabled".into(),
            ));
        }
        let mut target = reqwest::Url::parse(url)
            .ok()
            .filter(|url| {
                matches!(url.scheme(), "http" | "https")
                    && url.has_host()
                    && url.username().is_empty()
                    && url.password().is_none()
            })
            .ok_or_else(|| {
                ProviderError::Request(
                    "web fetch requires an HTTP or HTTPS URL without credentials".into(),
                )
            })?;
        target.set_fragment(None);
        self.run_web(model, web::fetch_body(model, &target), Some(&target))
            .await
    }

    /// The live list on custom endpoints, falling back to configured models.
    async fn list_models(&self) -> Result<Vec<ModelInfo>, ProviderError> {
        Ok(self
            .fetch_models()
            .await
            .unwrap_or_else(|_| self.builtin_models()))
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod discovery_tests;

#[cfg(test)]
mod chatgpt_tests;
