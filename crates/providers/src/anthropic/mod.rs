//! Anthropic Messages API (`/v1/messages`, SSE streaming).

mod auth;
mod request;
mod sse;
mod tool_names;

use std::sync::OnceLock;
use std::time::Duration;

use async_trait::async_trait;
use mot_core::{ChatRequest, ChunkStream, Provider, ProviderError};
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

    fn authorize(&self, rb: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.credentials {
            Credentials::ApiKey(key) => rb.header("x-api-key", key),
            Credentials::OAuth(token) => rb
                .bearer_auth(token)
                .header("anthropic-beta", OAUTH_BETA)
                // Overrides the client's default user agent.
                .header(
                    "user-agent",
                    format!("claude-cli/{CLAUDE_CODE_VERSION} (external, cli)"),
                )
                .header("x-app", "cli"),
        }
    }
}

#[async_trait]
impl Provider for AnthropicProvider {
    fn name(&self) -> &str {
        "anthropic"
    }

    async fn stream(&self, request: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
        let claude_code = self.uses_claude_code_fingerprint();
        let body = request::build_body(&request, self.default_max_tokens, claude_code)
            .map_err(|e| ProviderError::Request(format!("cannot encode request: {e}")))?;
        let rb = self
            .client()?
            .post(format!("{}/v1/messages", self.base_url))
            .header("anthropic-version", API_VERSION)
            .header("content-type", "application/json")
            .header("accept", "text/event-stream")
            .body(body);
        let response = self
            .authorize(rb)
            .send()
            .await
            .map_err(|e| ProviderError::Request(error_chain(&e)))?;

        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(ProviderError::Api {
                status: status.as_u16(),
                message: api_error_message(&text),
            });
        }
        Ok(sse::chunk_stream(response.bytes_stream(), claude_code))
    }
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
        /// Lower-cased header names.
        headers: Vec<(String, String)>,
        path: String,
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

    /// One-shot HTTP/1.1 server: captures the request, replies with `status` and `body`.
    async fn serve_once(
        status: &'static str,
        content_type: &'static str,
        body: String,
    ) -> (String, tokio::task::JoinHandle<Captured>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let handle = tokio::spawn(async move {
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
            let path = lines
                .next()
                .unwrap()
                .split_whitespace()
                .nth(1)
                .unwrap()
                .to_string();
            let headers = lines
                .filter_map(|l| l.split_once(':'))
                .map(|(k, v)| (k.trim().to_lowercase(), v.trim().to_string()))
                .collect();
            let req_body = serde_json::from_slice(&buf[head_end..head_end + content_len]).unwrap();

            let resp = format!(
                "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
            sock.shutdown().await.ok();
            Captured {
                headers,
                path,
                body: req_body,
            }
        });
        (base, handle)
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
}
