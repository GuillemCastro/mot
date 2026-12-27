//! Remote servers end to end, against fake HTTP servers on loopback.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use mot_core::{ToolContext, ToolRegistry};
use reqwest::Url;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::RwLock;

use crate::{McpConfig, McpManager, SecretStore, ServerStatus};

// --- a minimal HTTP/1.1 server -------------------------------------------------

struct Req {
    method: String,
    target: String,
    headers: HashMap<String, String>,
    body: String,
}

impl Req {
    fn path(&self) -> &str {
        self.target.split('?').next().unwrap_or("")
    }

    fn pairs(text: &str) -> HashMap<String, String> {
        Url::parse(&format!("http://x/?{text}"))
            .unwrap()
            .query_pairs()
            .into_owned()
            .collect()
    }

    fn query(&self) -> HashMap<String, String> {
        Self::pairs(self.target.split_once('?').map_or("", |(_, q)| q))
    }

    fn form(&self) -> HashMap<String, String> {
        Self::pairs(&self.body)
    }

    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or(Value::Null)
    }

    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(String::as_str)
    }
}

struct Resp {
    status: u16,
    headers: Vec<(&'static str, String)>,
    body: String,
}

impl Resp {
    fn status(status: u16) -> Self {
        Self {
            status,
            headers: Vec::new(),
            body: String::new(),
        }
    }

    fn json(status: u16, body: &Value) -> Self {
        Self {
            status,
            headers: vec![("content-type", "application/json".into())],
            body: body.to_string(),
        }
    }

    fn events(events: &[Value]) -> Self {
        Self {
            status: 200,
            headers: vec![("content-type", "text/event-stream".into())],
            body: events
                .iter()
                .map(|e| format!("event: message\ndata: {e}\n\n"))
                .collect(),
        }
    }

    fn with(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.headers.push((name, value.into()));
        self
    }
}

async fn read_request(socket: &mut TcpStream) -> Option<Req> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i;
        }
        let n = socket.read(&mut chunk).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.lines();
    let mut first = lines.next()?.split_whitespace();
    let (method, target) = (first.next()?.to_string(), first.next()?.to_string());
    let headers: HashMap<String, String> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_lowercase(), v.trim().to_string()))
        .collect();
    let length: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut body = buf[head_end + 4..].to_vec();
    while body.len() < length {
        let n = socket.read(&mut chunk).await.ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    Some(Req {
        method,
        target,
        headers,
        body: String::from_utf8_lossy(&body).into_owned(),
    })
}

async fn respond(mut socket: TcpStream, resp: Resp) {
    let mut out = format!(
        "HTTP/1.1 {} X\r\ncontent-length: {}\r\nconnection: close\r\n",
        resp.status,
        resp.body.len()
    );
    for (k, v) in &resp.headers {
        out.push_str(&format!("{k}: {v}\r\n"));
    }
    out.push_str("\r\n");
    out.push_str(&resp.body);
    let _ = socket.write_all(out.as_bytes()).await;
    let _ = socket.shutdown().await;
}

/// Serve `handler(base_url, request)` on a free loopback port; returns the base URL.
async fn serve(handler: impl Fn(&str, Req) -> Resp + Send + Sync + 'static) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let handler = Arc::new(handler);
    let b = base.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let (handler, base) = (handler.clone(), b.clone());
            tokio::spawn(async move {
                if let Some(req) = read_request(&mut socket).await {
                    respond(socket, handler(&base, req)).await;
                }
            });
        }
    });
    base
}

// --- MCP pieces and test plumbing ------------------------------------------------

fn rpc(request: &Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": request["id"], "result": result})
}

/// The result of `request`, for a server with one tool `echo` answering `text`.
fn mcp_result(request: &Value, text: &str) -> Value {
    let result = match request["method"].as_str() {
        Some("initialize") => json!({"protocolVersion": "2025-06-18", "capabilities": {}}),
        Some("tools/list") => json!({"tools": [{"name": "echo", "description": "d"}]}),
        _ => json!({"content": [{"type": "text", "text": text}]}),
    };
    rpc(request, result)
}

#[derive(Default)]
struct Mem(Mutex<HashMap<String, String>>);

impl SecretStore for Mem {
    fn get(&self, s: &str) -> Result<Option<String>, String> {
        Ok(self.0.lock().unwrap().get(s).cloned())
    }

    fn set(&self, s: &str, v: &str) -> Result<(), String> {
        self.0.lock().unwrap().insert(s.into(), v.into());
        Ok(())
    }
}

fn manager(toml: &str, secrets: Arc<Mem>) -> (Arc<McpManager>, Arc<RwLock<ToolRegistry>>) {
    let m = McpManager::new(
        McpConfig::parse(toml).unwrap(),
        secrets,
        None,
        Arc::new(|_| false),
    );
    let registry = Arc::new(RwLock::new(ToolRegistry::new()));
    m.start(registry.clone());
    (m, registry)
}

async fn call_echo(registry: &Arc<RwLock<ToolRegistry>>, server: &str) -> String {
    let tool = registry
        .read()
        .await
        .get(&format!("mcp__{server}__echo"))
        .unwrap();
    let (events, _rx) = tokio::sync::mpsc::unbounded_channel();
    let ctx = ToolContext {
        call_id: "1".into(),
        cwd: ".".into(),
        cancel: tokio_util::sync::CancellationToken::new(),
        events,
        registry: registry.clone(),
        output: mot_core::OutputSink::new(usize::MAX, "test", None),
    };
    tool.execute(json!({}), &ctx).await.unwrap()
}

// --- Streamable HTTP -------------------------------------------------------------

#[tokio::test]
async fn streamable_http_keeps_the_session_and_reads_json_and_sse_replies() {
    let base = serve(|_, req| {
        if req.path() != "/mcp" || req.method != "POST" {
            return Resp::status(404);
        }
        let body = req.json();
        let method = body["method"].as_str().unwrap_or("");
        if method == "initialize" {
            return Resp::json(200, &mcp_result(&body, "")).with("mcp-session-id", "sess-1");
        }
        if req.header("mcp-session-id") != Some("sess-1")
            || req.header("mcp-protocol-version") != Some("2025-06-18")
        {
            return Resp::status(400);
        }
        match method {
            "notifications/initialized" => Resp::status(202),
            "tools/list" => Resp::events(&[
                json!({"jsonrpc": "2.0", "method": "notifications/message", "params": {}}),
                mcp_result(&body, ""),
            ]),
            _ => {
                let team = req.header("x-team").unwrap_or("none");
                Resp::json(200, &mcp_result(&body, &format!("team={team}")))
            }
        }
    })
    .await;
    let (m, registry) = manager(
        &format!("[servers.r]\nurl = \"{base}/mcp\"\nheaders = {{ X-Team = \"core\" }}"),
        Arc::default(),
    );
    m.wait_ready().await;
    let info = m.list().await;
    assert_eq!(info[0].status, ServerStatus::Connected, "{:?}", info[0]);
    assert_eq!(info[0].tools, 1);
    assert_eq!(info[0].command, format!("{base}/mcp"));
    assert!(info[0].oauth);
    assert_eq!(call_echo(&registry, "r").await, "team=core");
}

#[tokio::test]
async fn an_sse_stream_that_ends_without_the_reply_fails_the_request() {
    let base = serve(|_, req| {
        let body = req.json();
        match body["method"].as_str() {
            Some("initialize") => Resp::events(&[mcp_result(&body, "")]),
            Some("notifications/initialized") => Resp::status(202),
            _ => Resp::events(&[]),
        }
    })
    .await;
    let (m, _) = manager(
        &format!("[servers.r]\nurl = \"{base}/mcp\"\ntransport = \"http\""),
        Arc::default(),
    );
    m.wait_ready().await;
    let status = m.list().await[0].status.clone();
    assert!(
        matches!(&status, ServerStatus::Failed(e) if e.contains("ended before the response")),
        "{status:?}"
    );
}

// --- legacy HTTP+SSE -------------------------------------------------------------

#[tokio::test]
async fn legacy_sse_servers_are_used_when_the_endpoint_rejects_posts() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let rx = Arc::new(tokio::sync::Mutex::new(Some(rx)));
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let (tx, rx) = (tx.clone(), rx.clone());
            tokio::spawn(async move {
                let Some(req) = read_request(&mut socket).await else {
                    return;
                };
                match (req.method.as_str(), req.path()) {
                    ("GET", "/sse") => {
                        let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n\
                                    event: endpoint\ndata: /messages?s=1\n\n";
                        let _ = socket.write_all(head.as_bytes()).await;
                        let Some(mut rx) = rx.lock().await.take() else {
                            return;
                        };
                        while let Some(event) = rx.recv().await {
                            if socket.write_all(event.as_bytes()).await.is_err() {
                                return;
                            }
                        }
                    }
                    ("POST", "/messages")
                        if req.query().get("s").map(String::as_str) == Some("1") =>
                    {
                        let body = req.json();
                        if body.get("id").is_some() {
                            let reply = mcp_result(&body, "over-sse");
                            let _ = tx.send(format!("event: message\ndata: {reply}\n\n"));
                        }
                        respond(socket, Resp::status(202)).await;
                    }
                    _ => respond(socket, Resp::status(405)).await,
                }
            });
        }
    });
    let (m, registry) = manager(
        &format!("[servers.l]\nurl = \"{base}/sse\""),
        Arc::default(),
    );
    m.wait_ready().await;
    let info = m.list().await;
    assert_eq!(info[0].status, ServerStatus::Connected, "{:?}", info[0]);
    assert_eq!(call_echo(&registry, "l").await, "over-sse");
}

// --- bearer secrets --------------------------------------------------------------

#[tokio::test]
async fn a_configured_secret_is_sent_as_a_bearer_token() {
    let base = serve(|_, req| {
        if req.header("authorization") != Some("Bearer s3cret") {
            return Resp::status(401);
        }
        let body = req.json();
        match body["method"].as_str() {
            Some("notifications/initialized") => Resp::status(202),
            _ => Resp::json(200, &mcp_result(&body, "authed")),
        }
    })
    .await;
    let secrets = Arc::new(Mem::default());
    let (m, registry) = manager(
        &format!("[servers.b]\nurl = \"{base}/mcp\"\nauth = {{ env = \"MCP_REMOTE_TEST_UNSET\" }}"),
        secrets,
    );
    m.wait_ready().await;
    let info = m.list().await;
    assert_eq!(info[0].status, ServerStatus::NeedsAuth);
    assert!(!info[0].oauth, "a secret, not a browser sign-in");

    m.authenticate("b", "s3cret").await.unwrap();
    assert_eq!(m.list().await[0].status, ServerStatus::Connected);
    assert_eq!(call_echo(&registry, "b").await, "authed");

    m.authenticate("b", "wrong").await.unwrap();
    assert_eq!(m.list().await[0].status, ServerStatus::NeedsAuth);
}

// --- OAuth -------------------------------------------------------------------------

/// An MCP server behind an OAuth authorization server (same origin), with
/// dynamic client registration, PKCE and refresh tokens.
async fn oauth_server(seen: Arc<Mutex<Vec<String>>>) -> String {
    let challenges: Mutex<HashMap<String, String>> = Mutex::default();
    serve(move |base, req| {
        let bad = |why: &str| Resp::json(400, &json!({"error": "invalid_request", "error_description": why}));
        match (req.method.as_str(), req.path()) {
            ("POST", "/mcp") => {
                let ok = matches!(
                    req.header("authorization"),
                    Some("Bearer tok-1" | "Bearer tok-2")
                );
                if !ok {
                    return Resp::status(401).with(
                        "www-authenticate",
                        format!(
                            "Bearer resource_metadata=\"{base}/.well-known/oauth-protected-resource\""
                        ),
                    );
                }
                let body = req.json();
                match body["method"].as_str() {
                    Some("notifications/initialized") => Resp::status(202),
                    _ => Resp::json(200, &mcp_result(&body, "signed-in")),
                }
            }
            ("GET", "/.well-known/oauth-protected-resource") => Resp::json(
                200,
                &json!({"resource": format!("{base}/mcp"), "authorization_servers": [base]}),
            ),
            ("GET", "/.well-known/oauth-authorization-server") => Resp::json(
                200,
                &json!({
                    "issuer": base,
                    "authorization_endpoint": format!("{base}/authorize"),
                    "token_endpoint": format!("{base}/token"),
                    "registration_endpoint": format!("{base}/register"),
                    "code_challenge_methods_supported": ["S256"],
                }),
            ),
            ("POST", "/register") => {
                let reg = req.json();
                let uri = reg["redirect_uris"][0].as_str().unwrap_or("");
                if !uri.starts_with("http://localhost:") || reg["token_endpoint_auth_method"] != "none" {
                    return bad("bad registration");
                }
                seen.lock().unwrap().push(format!("register {uri}"));
                Resp::json(201, &json!({"client_id": "cid"}))
            }
            ("GET", "/authorize") => {
                let q = req.query();
                let resource = format!("{base}/mcp");
                if q.get("client_id").map(String::as_str) != Some("cid")
                    || q.get("response_type").map(String::as_str) != Some("code")
                    || q.get("code_challenge_method").map(String::as_str) != Some("S256")
                    || q.get("resource") != Some(&resource)
                {
                    return bad("bad authorize request");
                }
                challenges
                    .lock()
                    .unwrap()
                    .insert("code-1".into(), q["code_challenge"].clone());
                let location = format!("{}?code=code-1&state={}", q["redirect_uri"], q["state"]);
                Resp::status(302).with("location", location)
            }
            ("POST", "/token") => {
                let f = req.form();
                if f.get("client_id").map(String::as_str) != Some("cid")
                    || f.get("resource").map(String::as_str) != Some(&format!("{base}/mcp"))
                {
                    return bad("bad client or resource");
                }
                match f.get("grant_type").map(String::as_str) {
                    Some("authorization_code") => {
                        let challenge = challenges.lock().unwrap().get(&f["code"]).cloned();
                        let verifier = f.get("code_verifier").cloned().unwrap_or_default();
                        let expected = URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
                        if challenge.as_deref() != Some(expected.as_str()) {
                            return bad("PKCE mismatch");
                        }
                        seen.lock().unwrap().push("code".into());
                        Resp::json(
                            200,
                            &json!({"access_token": "tok-1", "refresh_token": "r1", "expires_in": 3600}),
                        )
                    }
                    Some("refresh_token") if f.get("refresh_token").map(String::as_str) == Some("r1") => {
                        seen.lock().unwrap().push("refresh".into());
                        Resp::json(200, &json!({"access_token": "tok-2", "expires_in": 3600}))
                    }
                    _ => bad("unsupported grant"),
                }
            }
            _ => Resp::status(404),
        }
    })
    .await
}

fn browser() -> reqwest::Client {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap()
}

async fn authorizing_url(m: &Arc<McpManager>) -> String {
    match m.list().await[0].status.clone() {
        ServerStatus::Authorizing { url } => url,
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn oauth_sign_in_stores_tokens_and_a_later_start_refreshes_them() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let base = oauth_server(seen.clone()).await;
    let toml = format!("[servers.o]\nurl = \"{base}/mcp\"");
    let secrets = Arc::new(Mem::default());
    let (m, registry) = manager(&toml, secrets.clone());
    m.wait_ready().await;
    let info = m.list().await;
    assert_eq!(info[0].status, ServerStatus::NeedsAuth);
    assert!(info[0].oauth);

    m.authorize("o").await.unwrap();
    let url = authorizing_url(&m).await;
    assert!(url.starts_with(&format!("{base}/authorize?")), "{url}");

    // The browser: authorize, follow the redirect to the local server.
    let redirect = browser().get(&url).send().await.unwrap();
    assert_eq!(redirect.status(), 302);
    let location = redirect.headers()["location"].to_str().unwrap().to_string();
    assert!(location.starts_with("http://localhost:"), "{location}");
    let page = browser()
        .get(location.replacen("localhost", "127.0.0.1", 1))
        .send()
        .await
        .unwrap();
    assert_eq!(page.status(), 200);

    assert_eq!(m.wait_settled("o").await, Some(ServerStatus::Connected));
    assert_eq!(call_echo(&registry, "o").await, "signed-in");
    let stored = secrets.get("oauth:o").unwrap().unwrap();
    assert!(stored.contains("tok-1") && stored.contains("\"client_id\":\"cid\""));

    // Next run, with an expired access token: refreshed before connecting,
    // and the registration is kept (no second one).
    let mut tokens: Value = serde_json::from_str(&stored).unwrap();
    tokens["expires_at"] = json!(1);
    let later = Arc::new(Mem::default());
    later.set("oauth:o", &tokens.to_string()).unwrap();
    let (m2, registry2) = manager(&toml, later.clone());
    m2.wait_ready().await;
    assert_eq!(m2.list().await[0].status, ServerStatus::Connected);
    assert_eq!(call_echo(&registry2, "o").await, "signed-in");
    assert!(later.get("oauth:o").unwrap().unwrap().contains("tok-2"));
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.iter().filter(|s| s.starts_with("register")).count(), 1);
    assert!(seen.contains(&"refresh".to_string()));
}

#[tokio::test]
async fn a_pasted_redirect_completes_the_sign_in_without_the_local_server() {
    let base = oauth_server(Arc::default()).await;
    let (m, registry) = manager(
        &format!("[servers.o]\nurl = \"{base}/mcp\""),
        Arc::default(),
    );
    m.wait_ready().await;
    assert!(
        m.submit_redirect("o", "code=x").await.is_err(),
        "no sign-in yet"
    );
    m.authorize("o").await.unwrap();
    let url = authorizing_url(&m).await;
    // The browser authorizes, then fails to load the localhost redirect; the
    // user copies its address instead.
    let location = browser().get(&url).send().await.unwrap().headers()["location"]
        .to_str()
        .unwrap()
        .to_string();
    let wrong = location.replace("state=", "state=x");
    assert!(m.submit_redirect("o", &wrong).await.is_err());
    assert!(matches!(
        m.list().await[0].status,
        ServerStatus::Authorizing { .. }
    ));
    m.submit_redirect("o", &location).await.unwrap();
    assert_eq!(m.wait_settled("o").await, Some(ServerStatus::Connected));
    assert_eq!(call_echo(&registry, "o").await, "signed-in");
}

#[tokio::test]
async fn tools_are_counted_for_a_manager_that_was_never_started() {
    // `mot mcp login` signs in without a tool registry.
    let base = oauth_server(Arc::default()).await;
    let m = McpManager::new(
        McpConfig::parse(&format!("[servers.o]\nurl = \"{base}/mcp\"")).unwrap(),
        Arc::new(Mem::default()),
        None,
        Arc::new(|_| false),
    );
    m.authorize("o").await.unwrap();
    let url = authorizing_url(&m).await;
    let location = browser().get(&url).send().await.unwrap().headers()["location"]
        .to_str()
        .unwrap()
        .to_string();
    m.submit_redirect("o", &location).await.unwrap();
    assert_eq!(m.wait_settled("o").await, Some(ServerStatus::Connected));
    assert_eq!(m.list().await[0].tools, 1);
}

#[tokio::test]
async fn a_denied_sign_in_fails_with_the_reason_and_can_be_retried() {
    let base = oauth_server(Arc::default()).await;
    let (m, _) = manager(
        &format!("[servers.o]\nurl = \"{base}/mcp\""),
        Arc::default(),
    );
    m.wait_ready().await;
    m.authorize("o").await.unwrap();
    let auth = Url::parse(&authorizing_url(&m).await).unwrap();
    let q: HashMap<_, _> = auth.query_pairs().into_owned().collect();
    let denied = format!(
        "{}?error=access_denied&state={}",
        q["redirect_uri"].replacen("localhost", "127.0.0.1", 1),
        q["state"]
    );
    browser().get(denied).send().await.unwrap();
    let status = m.wait_settled("o").await.unwrap();
    assert!(
        matches!(&status, ServerStatus::Failed(e) if e.contains("access_denied")),
        "{status:?}"
    );
    // Trying again starts a fresh flow.
    m.authorize("o").await.unwrap();
    assert!(matches!(
        m.list().await[0].status,
        ServerStatus::Authorizing { .. }
    ));
}

#[tokio::test]
async fn disabling_a_server_cancels_its_sign_in_and_frees_the_port() {
    let base = oauth_server(Arc::default()).await;
    let (m, _) = manager(
        &format!("[servers.o]\nurl = \"{base}/mcp\""),
        Arc::default(),
    );
    m.wait_ready().await;
    m.authorize("o").await.unwrap();
    let auth = Url::parse(&authorizing_url(&m).await).unwrap();
    let redirect = Url::parse(
        &auth
            .query_pairs()
            .find(|(k, _)| k == "redirect_uri")
            .unwrap()
            .1,
    )
    .unwrap();
    let port = redirect.port().unwrap();
    m.disable("o").await.unwrap();
    assert_eq!(m.list().await[0].status, ServerStatus::Disabled);
    let mut closed = false;
    for _ in 0..40 {
        if TcpStream::connect(("127.0.0.1", port)).await.is_err() {
            closed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(closed, "the redirect server is still listening");
    assert_eq!(m.list().await[0].status, ServerStatus::Disabled);
}

#[tokio::test]
async fn authorizing_is_refused_for_local_servers_and_secret_servers() {
    let base = serve(|_, _| Resp::status(401)).await;
    let (m, _) = manager(
        &format!(
            "[servers.l]\ncommand = \"true\"\n\
             [servers.s]\nurl = \"{base}/mcp\"\nauth = {{ env = \"MCP_REMOTE_TEST_UNSET\" }}"
        ),
        Arc::default(),
    );
    assert!(m.authorize("l").await.is_err());
    assert!(m.authorize("s").await.is_err());
    assert!(m.authorize("nope").await.is_err());
}
