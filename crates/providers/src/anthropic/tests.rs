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
    let body =
        r#"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}"#;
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
        Err(ProviderError::Retryable { message, .. }) => assert_eq!(message, "upstream down"),
        other => panic!("unexpected {other:?}"),
    }
}

/// Nothing listens here. Unlike a port that was bound and released, the OS
/// never gives this one to another test's server.
const DEAD: &str = "http://127.0.0.1:9";

#[tokio::test]
async fn connection_failure_is_a_request_error() {
    assert!(matches!(
        call(Credentials::ApiKey("k".into()), DEAD).await,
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
async fn configured_limits_win_over_the_api_and_the_built_in_list() {
    let (base, _server) = serve_once("200 OK", "application/json", MODELS_JSON.into()).await;
    let builtin = AnthropicProvider::fallback_models()[0].id.clone();
    let limit = ModelOverride {
        context_window: Some(40_000),
        max_output_tokens: None,
    };
    let p =
        provider(Credentials::ApiKey("k".into()), &base).with_model_overrides(BTreeMap::from([
            ("claude-new".to_string(), limit),
            (builtin.clone(), limit),
        ]));
    for (models, id) in [
        (p.fetch_models().await.unwrap(), "claude-new"),
        (p.builtin_models(), builtin.as_str()),
    ] {
        let m = models.iter().find(|m| m.id == id).unwrap();
        assert_eq!(m.context_window, Some(40_000));
        assert!(m.max_output_tokens.is_some(), "unset limits are kept");
    }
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
    let p = provider(Credentials::ApiKey("k".into()), DEAD);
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
async fn without_credentials_requests_fail_with_a_sign_in_hint_instead_of_hitting_the_network() {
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
