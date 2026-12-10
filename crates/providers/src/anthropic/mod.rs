//! Anthropic Messages API (`/v1/messages`, SSE streaming).

pub(crate) mod auth;
mod models;
pub(crate) mod oauth;
mod request;
mod signature;
mod sse;
mod tool_names;
mod web;

use std::sync::OnceLock;
use std::time::Duration;

use async_trait::async_trait;
use mot_core::{ChatRequest, ChunkStream, ModelInfo, Provider, ProviderError};
use serde::Deserialize;

pub use auth::{AuthError, Credentials};

use crate::credentials::{CredentialStore, StoredCredential};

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
    /// Built on first request so startup never pays for TLS initialization.
    client: OnceLock<reqwest::Client>,
}

impl AnthropicProvider {
    fn with_state(state: AuthState, store: Option<CredentialStore>) -> Self {
        Self {
            auth: tokio::sync::Mutex::new(state),
            store,
            id: PROVIDER_ID.to_string(),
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

    /// Models attributed to this instance, so `<provider>/<model>` ids use its name.
    fn relabel(&self, mut models: Vec<ModelInfo>) -> Vec<ModelInfo> {
        for m in &mut models {
            m.provider = self.id.clone();
        }
        models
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

/// Send an already-authorized request; non-2xx becomes `ProviderError::Api`.
async fn send(rb: reqwest::RequestBuilder) -> Result<reqwest::Response, ProviderError> {
    let response = rb
        .send()
        .await
        .map_err(|e| ProviderError::Request(error_chain(&e)))?;
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let text = response.text().await.unwrap_or_default();
    Err(ProviderError::Api {
        status: status.as_u16(),
        message: api_error_message(&text),
    })
}

/// `reqwest` hides the root cause behind a generic message; walk the chain.
fn error_chain(e: &dyn std::error::Error) -> String {
    let mut msg = e.to_string();
    let mut source = e.source();
    while let Some(s) = source {
        msg.push_str(": ");
        msg.push_str(&s.to_string());
        source = s.source();
    }
    msg
}

/// `{"type":"error","error":{"type":"...","message":"..."}}` -> `type: message`,
/// falling back to the raw body.
fn api_error_message(body: &str) -> String {
    #[derive(Deserialize)]
    struct Envelope {
        error: Inner,
    }
    #[derive(Deserialize)]
    struct Inner {
        #[serde(rename = "type", default)]
        kind: String,
        message: String,
    }
    match serde_json::from_str::<Envelope>(body) {
        Ok(Envelope { error }) if error.kind.is_empty() => error.message,
        Ok(Envelope { error }) => format!("{}: {}", error.kind, error.message),
        Err(_) => body.trim().chars().take(500).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;
    use mot_core::{Message, StopReason, StreamChunk, ToolSpec};
    use serde_json::{Value, json};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    struct Captured {
        method: String,
        /// Lower-cased header names.
        headers: Vec<(String, String)>,
        path: String,
        /// `Null` for body-less requests.
        body: Value,
    }

    impl Captured {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.as_str())
        }
    }

    type Reply = (&'static str, &'static str, String);

    /// Accept one connection, capture the request, send `reply`.
    async fn serve_conn(listener: &TcpListener, reply: Reply) -> Captured {
        let (status, content_type, body) = reply;
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let (head_end, content_len) = loop {
            let n = sock.read(&mut tmp).await.unwrap();
            assert!(n > 0, "client closed early");
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&buf[..pos]).to_lowercase();
                let len = head
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .map(|v| v.trim().parse::<usize>().unwrap())
                    .unwrap_or(0);
                break (pos + 4, len);
            }
        };
        while buf.len() < head_end + content_len {
            let n = sock.read(&mut tmp).await.unwrap();
            assert!(n > 0, "client closed early");
            buf.extend_from_slice(&tmp[..n]);
        }
        let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
        let mut lines = head.lines();
        let mut request_line = lines.next().unwrap().split_whitespace();
        let method = request_line.next().unwrap().to_string();
        let path = request_line.next().unwrap().to_string();
        let headers = lines
            .filter_map(|l| l.split_once(':'))
            .map(|(k, v)| (k.trim().to_lowercase(), v.trim().to_string()))
            .collect();
        let req_body = if content_len == 0 {
            Value::Null
        } else {
            // Form-encoded (token endpoint) bodies are kept as a string.
            let raw = &buf[head_end..head_end + content_len];
            serde_json::from_slice(raw)
                .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(raw).into_owned()))
        };

        let resp = format!(
            "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        sock.write_all(resp.as_bytes()).await.unwrap();
        sock.shutdown().await.ok();
        Captured {
            method,
            headers,
            path,
            body: req_body,
        }
    }

    /// Local HTTP/1.1 server answering one connection per entry of `replies`,
    /// in order, and returning what it captured.
    async fn serve_seq(replies: Vec<Reply>) -> (String, tokio::task::JoinHandle<Vec<Captured>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let handle = tokio::spawn(async move {
            let mut captured = Vec::new();
            for reply in replies {
                captured.push(serve_conn(&listener, reply).await);
            }
            captured
        });
        (base, handle)
    }

    /// One-shot variant of `serve_seq`.
    async fn serve_once(
        status: &'static str,
        content_type: &'static str,
        body: String,
    ) -> (String, tokio::task::JoinHandle<Captured>) {
        let (base, all) = serve_seq(vec![(status, content_type, body)]).await;
        let first = tokio::spawn(async move { all.await.unwrap().remove(0) });
        (base, first)
    }

    const OK_SSE: &str = concat!(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5,\"output_tokens\":1}}}\n\n",
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"pong\"}}\n\n",
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
    );

    async fn call(creds: Credentials, base: &str) -> Result<Vec<StreamChunk>, ProviderError> {
        let provider = AnthropicProvider::new(creds).with_base_url(format!("{base}/"));
        let msgs = [Message::user("ping")];
        let tools = [ToolSpec {
            name: "read".into(),
            description: "d".into(),
            input_schema: json!({"type":"object"}),
        }];
        let stream = provider
            .stream(ChatRequest {
                model: "claude-test",
                system: Some("be brief"),
                messages: &msgs,
                tools: &tools,
                max_tokens: Some(256),
                thinking: Default::default(),
                session_id: None,
            })
            .await?;
        stream.collect::<Vec<_>>().await.into_iter().collect()
    }

    #[tokio::test]
    async fn api_key_request_headers_body_and_stream() {
        let (base, server) = serve_once("200 OK", "text/event-stream", OK_SSE.into()).await;
        let chunks = call(Credentials::ApiKey("sk-ant-api03-k".into()), &base)
            .await
            .unwrap();

        let got = server.await.unwrap();
        assert_eq!(got.path, "/v1/messages");
        assert_eq!(got.header("x-api-key"), Some("sk-ant-api03-k"));
        assert_eq!(got.header("anthropic-version"), Some("2023-06-01"));
        assert_eq!(got.header("authorization"), None);
        assert_eq!(got.header("anthropic-beta"), None);
        assert_eq!(got.header("x-app"), None);
        assert!(got.header("user-agent").unwrap().starts_with("mot/"));
        assert_eq!(got.header("content-type"), Some("application/json"));
        assert_eq!(got.header("accept"), Some("text/event-stream"));
        assert_eq!(got.body["stream"], true);
        assert_eq!(got.body["model"], "claude-test");
        assert_eq!(got.body["max_tokens"], 256);
        assert_eq!(
            got.body["system"],
            json!([{"type":"text","text":"be brief"}])
        );
        assert_eq!(got.body["tools"][0]["name"], "read");

        assert_eq!(
            chunks.last(),
            Some(&StreamChunk::StopReason(StopReason::EndTurn))
        );
        assert!(chunks.contains(&StreamChunk::TextDelta("pong".into())));
    }

    const TOOL_SSE: &str = concat!(
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"Read\",\"input\":{}}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}}\n\n",
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":3}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
    );

    #[tokio::test]
    async fn oauth_request_carries_the_claude_code_fingerprint() {
        let (base, server) = serve_once("200 OK", "text/event-stream", TOOL_SSE.into()).await;
        let chunks = call(Credentials::OAuth("sk-ant-oat01-tok".into()), &base)
            .await
            .unwrap();

        let got = server.await.unwrap();
        assert_eq!(got.header("authorization"), Some("Bearer sk-ant-oat01-tok"));
        assert_eq!(
            got.header("anthropic-beta"),
            Some("claude-code-20250219,oauth-2025-04-20,fine-grained-tool-streaming-2025-05-14")
        );
        assert_eq!(
            got.header("user-agent"),
            Some(format!("claude-cli/{CLAUDE_CODE_VERSION} (external, cli)").as_str())
        );
        assert_eq!(got.header("x-app"), Some("cli"));
        assert_eq!(got.header("anthropic-version"), Some("2023-06-01"));
        assert_eq!(got.header("x-api-key"), None);

        // Identity block first, then our own system prompt.
        assert_eq!(
            got.body["system"],
            json!([
                {"type":"text","text":"You are Claude Code, Anthropic's official CLI for Claude."},
                {"type":"text","text":"be brief"},
            ])
        );
        // Outbound PascalCase, inbound back to lowercase.
        assert_eq!(got.body["tools"][0]["name"], "Read");
        assert!(chunks.contains(&StreamChunk::ToolUseStart {
            index: 0,
            id: "toolu_1".into(),
            name: "read".into()
        }));
    }

    #[tokio::test]
    async fn http_errors_map_to_api_errors_with_the_server_message() {
        let body = r#"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}"#;
        let (base, _server) = serve_once("401 Unauthorized", "application/json", body.into()).await;
        match call(Credentials::ApiKey("bad".into()), &base).await {
            Err(ProviderError::Api { status, message }) => {
                assert_eq!(status, 401);
                assert_eq!(message, "authentication_error: invalid x-api-key");
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[tokio::test]
    async fn non_json_error_body_is_passed_through() {
        let (base, _server) =
            serve_once("502 Bad Gateway", "text/plain", "upstream down\n".into()).await;
        match call(Credentials::ApiKey("k".into()), &base).await {
            Err(ProviderError::Api {
                status: 502,
                message,
            }) => assert_eq!(message, "upstream down"),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[tokio::test]
    async fn connection_failure_is_a_request_error() {
        // Bind then drop to get a port nothing listens on.
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", l.local_addr().unwrap());
        drop(l);
        assert!(matches!(
            call(Credentials::ApiKey("k".into()), &base).await,
            Err(ProviderError::Request(_))
        ));
    }

    const MODELS_JSON: &str = r#"{"data":[
        {"type":"model","id":"claude-new","display_name":"Claude New","max_input_tokens":1000000,"max_tokens":128000,"lifecycle":"active"},
        {"type":"model","id":"claude-gone","display_name":"Claude Gone","max_input_tokens":100000,"max_tokens":4096,"lifecycle":"retired"}
    ],"has_more":false,"last_id":"claude-gone"}"#;

    fn provider(creds: Credentials, base: &str) -> AnthropicProvider {
        AnthropicProvider::new(creds).with_base_url(base)
    }

    async fn dead_base() -> String {
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        format!("http://{}", l.local_addr().unwrap())
    }

    fn ids(models: &[ModelInfo]) -> Vec<&str> {
        models.iter().map(|m| m.id.as_str()).collect()
    }

    #[tokio::test]
    async fn list_models_with_api_key_hits_v1_models_and_drops_retired() {
        let (base, server) = serve_once("200 OK", "application/json", MODELS_JSON.into()).await;
        let models = provider(Credentials::ApiKey("sk-ant-api03-k".into()), &base)
            .list_models()
            .await
            .unwrap();

        let got = server.await.unwrap();
        assert_eq!(
            (got.method.as_str(), got.path.as_str()),
            ("GET", "/v1/models?limit=1000")
        );
        assert_eq!(got.header("x-api-key"), Some("sk-ant-api03-k"));
        assert_eq!(got.header("anthropic-version"), Some("2023-06-01"));
        assert_eq!(got.header("x-app"), None);

        assert_eq!(ids(&models), ["claude-new"]);
        assert_eq!(
            models[0],
            ModelInfo {
                id: "claude-new".into(),
                display_name: "Claude New".into(),
                provider: "anthropic".into(),
                context_window: Some(1_000_000),
                max_output_tokens: Some(128_000),
            }
        );
    }

    #[tokio::test]
    async fn list_models_with_oauth_sends_the_same_fingerprint_as_stream() {
        let (base, server) = serve_once("200 OK", "application/json", MODELS_JSON.into()).await;
        provider(Credentials::OAuth("sk-ant-oat01-tok".into()), &base)
            .fetch_models()
            .await
            .unwrap();

        let got = server.await.unwrap();
        assert_eq!(got.header("authorization"), Some("Bearer sk-ant-oat01-tok"));
        assert_eq!(
            got.header("anthropic-beta"),
            Some("claude-code-20250219,oauth-2025-04-20,fine-grained-tool-streaming-2025-05-14")
        );
        assert_eq!(
            got.header("user-agent"),
            Some(format!("claude-cli/{CLAUDE_CODE_VERSION} (external, cli)").as_str())
        );
        assert_eq!(got.header("x-app"), Some("cli"));
        assert_eq!(got.header("anthropic-version"), Some("2023-06-01"));
        assert_eq!(got.header("x-api-key"), None);
    }

    #[tokio::test]
    async fn list_models_follows_pagination() {
        let page1 = r#"{"data":[{"type":"model","id":"m1","display_name":"M1"}],"has_more":true,"last_id":"m1"}"#;
        let page2 = r#"{"data":[{"type":"model","id":"m2","display_name":"M2"}],"has_more":false,"last_id":"m2"}"#;
        let (base, server) = serve_seq(vec![
            ("200 OK", "application/json", page1.into()),
            ("200 OK", "application/json", page2.into()),
        ])
        .await;
        let models = provider(Credentials::ApiKey("k".into()), &base)
            .fetch_models()
            .await
            .unwrap();

        assert_eq!(ids(&models), ["m1", "m2"]);
        let reqs = server.await.unwrap();
        assert_eq!(reqs[0].path, "/v1/models?limit=1000");
        assert_eq!(reqs[1].path, "/v1/models?limit=1000&after_id=m1");
    }

    #[tokio::test]
    async fn rejected_listing_falls_back_to_the_builtin_models() {
        let denied = r#"{"type":"error","error":{"type":"permission_error","message":"scope"}}"#;
        let (base, _s) = serve_once("403 Forbidden", "application/json", denied.into()).await;
        let p = provider(Credentials::OAuth("sk-ant-oat01-tok".into()), &base);
        match p.fetch_models().await {
            Err(ProviderError::Api { status: 403, .. }) => {}
            other => panic!("unexpected {other:?}"),
        }

        let (base, _s) = serve_once("403 Forbidden", "application/json", denied.into()).await;
        let models = provider(Credentials::OAuth("sk-ant-oat01-tok".into()), &base)
            .list_models()
            .await
            .unwrap();
        assert_eq!(models, AnthropicProvider::fallback_models());
        assert!(!models.is_empty());
    }

    #[tokio::test]
    async fn unreachable_endpoint_falls_back_to_the_builtin_models() {
        let base = dead_base().await;
        let p = provider(Credentials::ApiKey("k".into()), &base);
        assert!(matches!(
            p.fetch_models().await,
            Err(ProviderError::Request(_))
        ));
        assert_eq!(
            p.list_models().await.unwrap(),
            AnthropicProvider::fallback_models()
        );
    }

    #[tokio::test]
    async fn listing_with_only_retired_models_falls_back_too() {
        let only_retired =
            r#"{"data":[{"type":"model","id":"x","lifecycle":"retired"}],"has_more":false}"#;
        let (base, _s) = serve_once("200 OK", "application/json", only_retired.into()).await;
        let models = provider(Credentials::ApiKey("k".into()), &base)
            .list_models()
            .await
            .unwrap();
        assert_eq!(models, AnthropicProvider::fallback_models());
    }

    // ---- web tools -----------------------------------------------------------

    fn search_reply() -> String {
        json!({
            "type": "message", "role": "assistant", "stop_reason": "end_turn",
            "content": [
                {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "q"}},
                {"type": "web_search_tool_result", "tool_use_id": "s1", "content": [
                    {"type": "web_search_result", "url": "https://blog.rust-lang.org/a",
                     "title": "Announcing Rust 1.95.0", "encrypted_content": "x"}]},
                {"type": "text", "text": "Rust 1.95.0 is the latest stable release."}
            ]
        })
        .to_string()
    }

    fn fetch_reply() -> String {
        json!({
            "type": "message", "role": "assistant", "stop_reason": "end_turn",
            "content": [
                {"type": "server_tool_use", "id": "f1", "name": "web_fetch",
                 "input": {"url": "https://blog.rust-lang.org/a"}},
                {"type": "web_fetch_tool_result", "tool_use_id": "f1", "content": {
                    "type": "web_fetch_result", "url": "https://blog.rust-lang.org/a",
                    "content": {"type": "document", "title": "Announcing Rust 1.95.0",
                        "source": {"type": "text", "media_type": "text/plain", "data": "Release notes body"}}}},
                {"type": "text", "text": "done"}
            ]
        })
        .to_string()
    }

    #[test]
    fn anthropic_advertises_both_web_capabilities() {
        let p = AnthropicProvider::new(Credentials::ApiKey("k".into()));
        assert!(p.supports_web_search() && p.supports_web_fetch());
    }

    #[tokio::test]
    async fn web_search_is_one_request_with_the_server_tool_and_returns_markdown() {
        let (base, server) = serve_once("200 OK", "application/json", search_reply()).await;
        let out = provider(Credentials::ApiKey("sk-ant-api03-k".into()), &base)
            .web_search("claude-test", "latest stable rust")
            .await
            .unwrap();

        let got = server.await.unwrap();
        assert_eq!(
            (got.method.as_str(), got.path.as_str()),
            ("POST", "/v1/messages")
        );
        assert_eq!(got.header("x-api-key"), Some("sk-ant-api03-k"));
        assert_eq!(
            got.header("anthropic-beta"),
            None,
            "web search needs no beta flag"
        );
        assert_eq!(got.body["model"], "claude-test");
        assert_eq!(
            got.body["tools"],
            json!([{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}])
        );
        assert_eq!(
            got.body["messages"],
            json!([{"role": "user", "content": "latest stable rust"}])
        );
        assert!(got.body.get("stream").is_none());
        assert_eq!(
            out,
            "Rust 1.95.0 is the latest stable release.\n\n## Sources\n\
             1. [Announcing Rust 1.95.0](https://blog.rust-lang.org/a)"
        );
    }

    #[tokio::test]
    async fn web_search_with_oauth_reuses_the_claude_code_fingerprint() {
        let (base, server) = serve_once("200 OK", "application/json", search_reply()).await;
        provider(Credentials::OAuth("sk-ant-oat01-tok".into()), &base)
            .web_search("m", "q")
            .await
            .unwrap();

        let got = server.await.unwrap();
        assert_eq!(got.header("authorization"), Some("Bearer sk-ant-oat01-tok"));
        assert_eq!(
            got.header("anthropic-beta"),
            Some("claude-code-20250219,oauth-2025-04-20,fine-grained-tool-streaming-2025-05-14")
        );
        assert_eq!(got.header("x-app"), Some("cli"));
        assert_eq!(got.header("x-api-key"), None);
        assert_eq!(got.body["system"][0]["text"], request::CLAUDE_CODE_IDENTITY);
        // The server tool name is fixed by the API, never PascalCased.
        assert_eq!(got.body["tools"][0]["name"], "web_search");
    }

    #[tokio::test]
    async fn web_fetch_sends_the_beta_header_and_returns_title_url_and_content() {
        let (base, server) = serve_once("200 OK", "application/json", fetch_reply()).await;
        let out = provider(Credentials::ApiKey("k".into()), &base)
            .web_fetch("claude-test", "https://blog.rust-lang.org/a")
            .await
            .unwrap();

        let got = server.await.unwrap();
        assert_eq!(got.header("x-api-key"), Some("k"));
        assert_eq!(got.header("anthropic-beta"), Some("web-fetch-2025-09-10"));
        assert_eq!(
            got.body["tools"],
            json!([{"type": "web_fetch_20250910", "name": "web_fetch", "max_uses": 3}])
        );
        assert_eq!(
            got.body["messages"],
            json!([{"role": "user", "content": "https://blog.rust-lang.org/a"}])
        );
        assert_eq!(
            out,
            "# Announcing Rust 1.95.0\nURL: https://blog.rust-lang.org/a\n\nRelease notes body"
        );
    }

    #[tokio::test]
    async fn web_fetch_with_oauth_appends_the_beta_to_the_fingerprint_list() {
        let (base, server) = serve_once("200 OK", "application/json", fetch_reply()).await;
        provider(Credentials::OAuth("sk-ant-oat01-tok".into()), &base)
            .web_fetch("m", "https://x.dev")
            .await
            .unwrap();

        let got = server.await.unwrap();
        assert_eq!(
            got.header("anthropic-beta"),
            Some(
                "claude-code-20250219,oauth-2025-04-20,fine-grained-tool-streaming-2025-05-14,\
                 web-fetch-2025-09-10"
            )
        );
        assert_eq!(got.header("authorization"), Some("Bearer sk-ant-oat01-tok"));
        assert_eq!(got.body["tools"][0]["name"], "web_fetch");
        assert_eq!(got.body["system"][0]["text"], request::CLAUDE_CODE_IDENTITY);
    }

    #[tokio::test]
    async fn web_tool_http_errors_surface_as_api_errors() {
        let body = r#"{"type":"error","error":{"type":"invalid_request_error","message":"web search is not enabled"}}"#;
        let (base, _s) = serve_once("400 Bad Request", "application/json", body.into()).await;
        match provider(Credentials::ApiKey("k".into()), &base)
            .web_search("m", "q")
            .await
        {
            Err(ProviderError::Api {
                status: 400,
                message,
            }) => {
                assert_eq!(message, "invalid_request_error: web search is not enabled");
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    // ---- managed credentials: refresh, reload ------------------------------------

    use crate::credentials::MemoryBackend;
    use std::sync::Arc;

    const NOW: i64 = 10_000;

    fn login_store(access: &str, refresh: Option<&str>, expires_at: i64) -> CredentialStore {
        let store = CredentialStore::with_backend(Arc::new(MemoryBackend::default()));
        store
            .set(
                "anthropic",
                &StoredCredential::OAuth {
                    access_token: access.into(),
                    refresh_token: refresh.map(str::to_string),
                    expires_at: Some(expires_at),
                },
            )
            .unwrap();
        store
    }

    /// Provider over `store` that ignores the real environment.
    fn managed(store: &CredentialStore, base: &str) -> AnthropicProvider {
        let state = AuthState::from_resolved(auth::resolve(&|_| None, Some(store)));
        AnthropicProvider::with_state(state, Some(store.clone()))
            .with_base_url(base)
            .with_token_url(format!("{base}/v1/oauth/token"))
    }

    const DEAD: &str = "http://127.0.0.1:9";

    fn token_reply() -> Reply {
        (
            "200 OK",
            "application/json",
            r#"{"access_token":"sk-ant-oat01-new","refresh_token":"r2","expires_in":3600}"#.into(),
        )
    }

    fn stored_oauth(store: &CredentialStore) -> (String, Option<String>, Option<i64>) {
        match store.get("anthropic").unwrap() {
            Some(StoredCredential::OAuth {
                access_token,
                refresh_token,
                expires_at,
            }) => (access_token, refresh_token, expires_at),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[tokio::test]
    async fn an_expired_login_is_refreshed_and_the_rotated_pair_is_persisted() {
        let store = login_store("sk-ant-oat01-old", Some("r1"), NOW - 10);
        let (base, server) = serve_seq(vec![token_reply()]).await;
        let provider = managed(&store, &base);

        let creds = provider.credentials_at(NOW).await.unwrap();
        assert_eq!(creds, Credentials::OAuth("sk-ant-oat01-new".into()));

        let sent = &server.await.unwrap()[0];
        assert_eq!(
            (sent.method.as_str(), sent.path.as_str()),
            ("POST", "/v1/oauth/token")
        );
        assert_eq!(
            sent.header("content-type"),
            Some("application/x-www-form-urlencoded")
        );
        let form = sent.body.as_str().unwrap_or_default().to_string();
        assert!(form.contains("grant_type=refresh_token"), "{form}");
        assert!(form.contains("refresh_token=r1"), "{form}");

        assert_eq!(
            stored_oauth(&store),
            (
                "sk-ant-oat01-new".into(),
                Some("r2".into()),
                Some(NOW + 3600)
            )
        );
        // Fresh now: the server is gone, so any further refresh attempt would fail.
        assert_eq!(
            provider.credentials_at(NOW + 1).await.unwrap(),
            Credentials::OAuth("sk-ant-oat01-new".into())
        );
    }

    #[tokio::test]
    async fn refresh_triggers_within_sixty_seconds_of_expiry_and_not_before() {
        // 61s left: untouched (the token endpoint is unreachable, so a refresh would be noticed).
        let store = login_store("sk-ant-oat01-old", Some("r1"), NOW + 61);
        let provider = managed(&store, DEAD);
        assert_eq!(
            provider.credentials_at(NOW).await.unwrap(),
            Credentials::OAuth("sk-ant-oat01-old".into())
        );

        // 60s left: due.
        let store = login_store("sk-ant-oat01-old", Some("r1"), NOW + 60);
        let (base, server) = serve_seq(vec![token_reply()]).await;
        let provider = managed(&store, &base);
        assert_eq!(
            provider.credentials_at(NOW).await.unwrap(),
            Credentials::OAuth("sk-ant-oat01-new".into())
        );
        assert_eq!(server.await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn a_failed_refresh_keeps_a_still_valid_token_but_fails_once_it_expired() {
        let reject = || {
            (
                "400 Bad Request",
                "application/json",
                r#"{"error":"invalid_grant","error_description":"Refresh token not found or invalid"}"#
                    .to_string(),
            )
        };

        let store = login_store("sk-ant-oat01-old", Some("r1"), NOW + 30);
        let (base, _s) = serve_seq(vec![reject()]).await;
        assert_eq!(
            managed(&store, &base).credentials_at(NOW).await.unwrap(),
            Credentials::OAuth("sk-ant-oat01-old".into())
        );

        let store = login_store("sk-ant-oat01-old", Some("r1"), NOW - 1);
        let (base, _s) = serve_seq(vec![reject()]).await;
        let err = managed(&store, &base)
            .credentials_at(NOW)
            .await
            .unwrap_err();
        let ProviderError::Auth(msg) = &err else {
            panic!("unexpected {err:?}")
        };
        assert!(
            msg.contains("invalid_grant") && msg.contains("mot login"),
            "{msg}"
        );
        // The stored login is untouched so the user can still see what failed.
        assert_eq!(stored_oauth(&store).0, "sk-ant-oat01-old");
    }

    /// A named instance over `store` that ignores the real environment.
    fn named_managed(id: &str, store: &CredentialStore, base: &str) -> AnthropicProvider {
        let state = AuthState::from_resolved(auth::resolve_for(id, &[], &|_| None, Some(store)));
        let mut p = AnthropicProvider::with_state(state, Some(store.clone()))
            .with_base_url(base)
            .with_token_url(format!("{base}/v1/oauth/token"));
        p.id = id.to_string();
        p
    }

    #[tokio::test]
    async fn auth_problem_names_the_instance_until_it_is_signed_in() {
        let store = login_store("sk-ant-oat01-x", None, NOW + 3600);
        let p = named_managed("work", &store, DEAD);
        let problem = p.auth_problem().await.unwrap();
        assert!(problem.contains("mot login work"), "{problem}");

        store
            .set("work", &StoredCredential::ApiKey { key: "k".into() })
            .unwrap();
        p.reload_using(|s| auth::resolve_for("work", &[], &|_| None, Some(s)))
            .await;
        assert_eq!(p.auth_problem().await, None);
    }

    #[tokio::test]
    async fn named_instances_use_and_refresh_only_their_own_keyring_entry() {
        let store = login_store("sk-ant-oat01-anon", Some("r0"), NOW + 3600);
        store
            .set(
                "work",
                &StoredCredential::OAuth {
                    access_token: "sk-ant-oat01-work".into(),
                    refresh_token: Some("r1".into()),
                    expires_at: Some(NOW + 30),
                },
            )
            .unwrap();
        store
            .set(
                "personal",
                &StoredCredential::ApiKey {
                    key: "sk-ant-api03-personal".into(),
                },
            )
            .unwrap();

        let (base, server) = serve_seq(vec![token_reply()]).await;
        let work = named_managed("work", &store, &base);
        assert_eq!(work.name(), "work");
        assert_eq!(
            work.credentials_at(NOW).await.unwrap(),
            Credentials::OAuth("sk-ant-oat01-new".into())
        );
        assert_eq!(server.await.unwrap().len(), 1);

        // The refreshed pair went to `work`; the other accounts are untouched.
        assert_eq!(
            store.get("work").unwrap(),
            Some(StoredCredential::OAuth {
                access_token: "sk-ant-oat01-new".into(),
                refresh_token: Some("r2".into()),
                expires_at: Some(NOW + 3600),
            })
        );
        assert_eq!(stored_oauth(&store).0, "sk-ant-oat01-anon");
        let personal = named_managed("personal", &store, DEAD);
        assert_eq!(
            personal.credentials_at(NOW).await.unwrap(),
            Credentials::ApiKey("sk-ant-api03-personal".into())
        );
    }

    #[tokio::test]
    async fn a_named_instance_labels_its_models_with_its_name() {
        let (base, _s) = serve_once("200 OK", "application/json", MODELS_JSON.into()).await;
        let store = login_store("sk-ant-oat01-x", None, NOW + 3600);
        store
            .set("work", &StoredCredential::ApiKey { key: "k".into() })
            .unwrap();
        let live = named_managed("work", &store, &base).fetch_models().await;
        assert!(live.unwrap().iter().all(|m| m.provider == "work"));

        // The built-in list is relabelled too.
        let fallback = named_managed("work", &store, DEAD)
            .list_models()
            .await
            .unwrap();
        assert!(!fallback.is_empty() && fallback.iter().all(|m| m.provider == "work"));
    }

    #[tokio::test]
    async fn an_expired_login_without_a_refresh_token_asks_the_user_to_sign_in() {
        let store = login_store("sk-ant-oat01-old", None, NOW - 1);
        let err = managed(&store, DEAD).credentials_at(NOW).await.unwrap_err();
        assert!(
            matches!(&err, ProviderError::Auth(m) if m.contains("has expired") && m.contains("mot login")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn a_login_rotated_by_another_process_is_adopted_instead_of_replaying_a_spent_refresh_token()
     {
        let store = login_store("sk-ant-oat01-old", Some("r1"), NOW - 5);
        let provider = managed(&store, DEAD);
        // Another mot instance refreshed and stored a new pair meanwhile.
        store
            .set(
                "anthropic",
                &StoredCredential::OAuth {
                    access_token: "sk-ant-oat01-theirs".into(),
                    refresh_token: Some("r9".into()),
                    expires_at: Some(NOW + 3600),
                },
            )
            .unwrap();
        assert_eq!(
            provider.credentials_at(NOW).await.unwrap(),
            Credentials::OAuth("sk-ant-oat01-theirs".into())
        );
    }

    #[tokio::test]
    async fn requests_use_the_refreshed_token() {
        let store = login_store("sk-ant-oat01-old", Some("r1"), 1);
        let (base, server) = serve_seq(vec![
            token_reply(),
            ("200 OK", "text/event-stream", OK_SSE.into()),
        ])
        .await;
        let provider = managed(&store, &base);
        let msgs = [Message::user("ping")];
        let stream = provider
            .stream(ChatRequest {
                model: "m",
                system: None,
                messages: &msgs,
                tools: &[],
                max_tokens: None,
                thinking: Default::default(),
                session_id: None,
            })
            .await
            .unwrap();
        let _: Vec<_> = stream.collect().await;

        let seen = server.await.unwrap();
        assert_eq!(seen[0].path, "/v1/oauth/token");
        assert_eq!(seen[1].path, "/v1/messages");
        assert_eq!(
            seen[1].header("authorization"),
            Some("Bearer sk-ant-oat01-new")
        );
    }

    #[tokio::test]
    async fn without_credentials_requests_fail_with_a_sign_in_hint_instead_of_hitting_the_network()
    {
        let store = CredentialStore::with_backend(Arc::new(MemoryBackend::default()));
        let provider = managed(&store, DEAD);
        let msgs = [Message::user("hi")];
        let err = provider
            .stream(ChatRequest {
                model: "m",
                system: None,
                messages: &msgs,
                tools: &[],
                max_tokens: None,
                thinking: Default::default(),
                session_id: None,
            })
            .await
            .err()
            .unwrap();
        assert!(
            matches!(&err, ProviderError::Auth(m) if m.contains("mot login")),
            "{err:?}"
        );
        assert!(matches!(
            provider.web_search("m", "q").await,
            Err(ProviderError::Auth(_))
        ));
        // Model listing degrades to the built-in list as before.
        assert_eq!(
            provider.list_models().await.unwrap(),
            AnthropicProvider::fallback_models()
        );
    }

    #[tokio::test]
    async fn reloading_picks_up_a_login_made_while_running_and_a_logout() {
        let store = CredentialStore::with_backend(Arc::new(MemoryBackend::default()));
        let provider = managed(&store, DEAD);
        assert!(provider.credentials_at(NOW).await.is_err());

        store
            .set(
                "anthropic",
                &StoredCredential::ApiKey {
                    key: "sk-ant-api03-new".into(),
                },
            )
            .unwrap();
        provider
            .reload_using(|s| auth::resolve(&|_| None, Some(s)))
            .await;
        assert_eq!(
            provider.credentials_at(NOW).await.unwrap(),
            Credentials::ApiKey("sk-ant-api03-new".into())
        );

        store.delete("anthropic").unwrap();
        provider
            .reload_using(|s| auth::resolve(&|_| None, Some(s)))
            .await;
        assert!(matches!(
            provider.credentials_at(NOW).await,
            Err(ProviderError::Auth(_))
        ));
    }

    #[tokio::test]
    async fn fixed_credentials_are_unaffected_by_reload() {
        let provider = AnthropicProvider::new(Credentials::ApiKey("k".into()));
        provider.reload_credentials().await;
        assert_eq!(
            provider.credentials_at(NOW).await.unwrap(),
            Credentials::ApiKey("k".into())
        );
    }
}
