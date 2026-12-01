//! Anthropic Messages API (`/v1/messages`, SSE streaming).

mod auth;
mod models;
mod request;
mod sse;
mod tool_names;
mod web;

use std::sync::OnceLock;
use std::time::Duration;

use async_trait::async_trait;
use mot_core::{ChatRequest, ChunkStream, ModelInfo, Provider, ProviderError};
use serde::Deserialize;

pub use auth::{AuthError, Credentials};

pub const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
const API_VERSION: &str = "2023-06-01";
const OAUTH_BETA: &str =
    "claude-code-20250219,oauth-2025-04-20,fine-grained-tool-streaming-2025-05-14";
/// Claude Code version advertised in the OAuth `user-agent`. Bump this when
/// Anthropic starts rejecting the current one.
pub const CLAUDE_CODE_VERSION: &str = "2.1.2";
/// `max_tokens` is mandatory on this API; used when the request leaves it unset.
const DEFAULT_MAX_TOKENS: u32 = 16_384;
/// Safety cap on `/v1/models` pagination.
const MAX_MODEL_PAGES: usize = 10;
/// Web searches and fetches run server-side and can take a while.
const WEB_TOOL_TIMEOUT: Duration = Duration::from_secs(180);

pub struct AnthropicProvider {
    credentials: Credentials,
    base_url: String,
    default_max_tokens: u32,
    /// Built on first request so startup never pays for TLS initialization.
    client: OnceLock<reqwest::Client>,
}

impl AnthropicProvider {
    pub fn new(credentials: Credentials) -> Self {
        Self {
            credentials,
            base_url: DEFAULT_BASE_URL.to_string(),
            default_max_tokens: DEFAULT_MAX_TOKENS,
            client: OnceLock::new(),
        }
    }

    /// Resolve credentials from env vars / Claude Code's credentials file, and
    /// the API origin from `ANTHROPIC_BASE_URL` when set.
    pub fn from_env() -> Result<Self, AuthError> {
        let provider = Self::new(Credentials::resolve()?);
        Ok(match std::env::var("ANTHROPIC_BASE_URL") {
            Ok(url) if !url.trim().is_empty() => provider.with_base_url(url.trim()),
            _ => provider,
        })
    }

    /// Override the API origin (proxies, tests). A trailing `/` is ignored.
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into().trim_end_matches('/').to_string();
        self
    }

    pub fn with_default_max_tokens(mut self, max_tokens: u32) -> Self {
        self.default_max_tokens = max_tokens;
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

    /// Subscription OAuth tokens are only accepted from Claude Code, so those
    /// requests carry its fingerprint (see `authorize` and `request::build_body`).
    fn uses_claude_code_fingerprint(&self) -> bool {
        matches!(self.credentials, Credentials::OAuth(_))
    }

    /// `extra_beta` is appended to the beta flags the credentials already imply.
    fn authorize(
        &self,
        rb: reqwest::RequestBuilder,
        extra_beta: Option<&str>,
    ) -> reqwest::RequestBuilder {
        match &self.credentials {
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
        method: reqwest::Method,
        path: &str,
    ) -> Result<reqwest::RequestBuilder, ProviderError> {
        self.request_with_beta(method, path, None)
    }

    fn request_with_beta(
        &self,
        method: reqwest::Method,
        path: &str,
        extra_beta: Option<&str>,
    ) -> Result<reqwest::RequestBuilder, ProviderError> {
        let rb = self
            .client()?
            .request(method, format!("{}{}", self.base_url, path))
            .header("anthropic-version", API_VERSION);
        Ok(self.authorize(rb, extra_beta))
    }

    /// One non-streaming Messages request; the whole response as JSON.
    async fn messages_json(
        &self,
        body: &serde_json::Value,
        extra_beta: Option<&str>,
    ) -> Result<serde_json::Value, ProviderError> {
        let rb = self
            .request_with_beta(reqwest::Method::POST, "/v1/messages", extra_beta)?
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
        let mut models = Vec::new();
        let mut after: Option<String> = None;
        for _ in 0..MAX_MODEL_PAGES {
            let path = match &after {
                Some(id) => format!("/v1/models?limit=1000&after_id={id}"),
                None => "/v1/models?limit=1000".to_string(),
            };
            let rb = self
                .request(reqwest::Method::GET, &path)?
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
        Ok(models)
    }

    /// Curated models used when live discovery is unavailable.
    pub fn fallback_models() -> Vec<ModelInfo> {
        models::fallback_models()
    }
}

#[async_trait]
impl Provider for AnthropicProvider {
    fn name(&self) -> &str {
        models::PROVIDER
    }

    async fn stream(&self, request: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
        let claude_code = self.uses_claude_code_fingerprint();
        let body = request::build_body(&request, self.default_max_tokens, claude_code)
            .map_err(|e| ProviderError::Request(format!("cannot encode request: {e}")))?;
        let rb = self
            .request(reqwest::Method::POST, "/v1/messages")?
            .header("content-type", "application/json")
            .header("accept", "text/event-stream")
            .body(body);
        let response = send(rb).await?;
        Ok(sse::chunk_stream(response.bytes_stream(), claude_code))
    }

    /// Live listing, or the built-in list if the endpoint is unreachable,
    /// rejected (e.g. token scope) or returns nothing usable. Use
    /// [`AnthropicProvider::fetch_models`] to see the failure instead.
    async fn list_models(&self) -> Result<Vec<ModelInfo>, ProviderError> {
        match self.fetch_models().await {
            Ok(models) if !models.is_empty() => Ok(models),
            _ => Ok(Self::fallback_models()),
        }
    }

    fn supports_web_search(&self) -> bool {
        true
    }

    fn supports_web_fetch(&self) -> bool {
        true
    }

    async fn web_search(&self, model: &str, query: &str) -> Result<String, ProviderError> {
        let body = web::search_body(model, query, self.uses_claude_code_fingerprint());
        web::format_search(&self.messages_json(&body, None).await?)
    }

    async fn web_fetch(&self, model: &str, url: &str) -> Result<String, ProviderError> {
        let body = web::fetch_body(model, url, self.uses_claude_code_fingerprint());
        web::format_fetch(&self.messages_json(&body, Some(web::WEB_FETCH_BETA)).await?)
    }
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
            serde_json::from_slice(&buf[head_end..head_end + content_len]).unwrap()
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
}
