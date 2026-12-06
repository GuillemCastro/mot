//! HTTP transports: Streamable HTTP (one endpoint; replies are JSON or an SSE
//! stream) and the legacy HTTP+SSE transport (an event stream announcing the
//! endpoint that messages are POSTed to).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex as StdMutex, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use reqwest::header::{ACCEPT, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue, WWW_AUTHENTICATE};
use reqwest::{RequestBuilder, Response, StatusCode, Url};
use serde_json::Value;
use tokio::sync::oneshot;
use tokio::task::JoinSet;

use crate::client::{Client, McpError, Outbound, Pending, close, fail, handle_incoming, lock};
use crate::config::Transport;

const SESSION: &str = "mcp-session-id";
const VERSION: &str = "mcp-protocol-version";

/// A source of bearer tokens for a remote server.
#[async_trait]
pub(crate) trait Bearer: Send + Sync {
    /// The token to send, refreshed first if it is about to expire; `None`
    /// when there is none yet.
    async fn token(&self) -> Option<String>;
    /// Called after a `401`: get a new token. `true` if the request is worth retrying.
    async fn refresh(&self) -> bool;
}

/// A fixed secret, sent as is.
pub(crate) struct StaticBearer(pub String);

#[async_trait]
impl Bearer for StaticBearer {
    async fn token(&self) -> Option<String> {
        Some(self.0.clone())
    }

    async fn refresh(&self) -> bool {
        false
    }
}

pub(crate) fn http_client() -> Result<reqwest::Client, McpError> {
    reqwest::Client::builder()
        .user_agent(concat!("mot/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .build()
        .map_err(connect_err)
}

/// The error with its causes, without the URL (it may carry credentials).
pub(crate) fn connect_err(e: reqwest::Error) -> McpError {
    let e = e.without_url();
    let mut message = e.to_string();
    let mut source = std::error::Error::source(&e);
    while let Some(cause) = source {
        message.push_str(": ");
        message.push_str(&cause.to_string());
        source = cause.source();
    }
    McpError::Connect(message)
}

pub(crate) fn header_map(headers: &BTreeMap<String, String>) -> Result<HeaderMap, McpError> {
    let mut map = HeaderMap::new();
    for (name, value) in headers {
        let name = HeaderName::from_bytes(name.as_bytes())
            .map_err(|_| McpError::Connect(format!("invalid header name {name:?}")))?;
        let mut value = HeaderValue::from_str(value)
            .map_err(|_| McpError::Connect(format!("invalid value for header {name}")))?;
        value.set_sensitive(true);
        map.insert(name, value);
    }
    Ok(map)
}

#[derive(Clone)]
pub(crate) struct HttpSpec {
    pub http: reqwest::Client,
    pub url: Url,
    pub headers: HeaderMap,
    pub auth: Option<Arc<dyn Bearer>>,
    pub transport: Transport,
}

/// What both transports share: where to send and how to authenticate.
struct Inner {
    http: reqwest::Client,
    url: Url,
    headers: HeaderMap,
    auth: Option<Arc<dyn Bearer>>,
    /// Where messages are POSTed: `url`, or the endpoint a legacy SSE server announced.
    target: OnceLock<Url>,
    session: StdMutex<Option<HeaderValue>>,
    version: StdMutex<Option<HeaderValue>>,
    pending: Arc<StdMutex<Pending>>,
}

impl Inner {
    fn new(spec: HttpSpec) -> Self {
        Self {
            http: spec.http,
            url: spec.url,
            headers: spec.headers,
            auth: spec.auth,
            target: OnceLock::new(),
            session: StdMutex::new(None),
            version: StdMutex::new(None),
            pending: Arc::default(),
        }
    }

    /// Run the request `build` makes, with the session and credentials
    /// attached. A `401` first gets one token refresh and a retry.
    async fn execute(&self, build: impl Fn() -> RequestBuilder) -> Result<Response, McpError> {
        let mut refreshed = false;
        loop {
            let mut req = build().headers(self.headers.clone());
            if let Some(v) = lock(&self.session).clone() {
                req = req.header(SESSION, v);
            }
            if let Some(v) = lock(&self.version).clone() {
                req = req.header(VERSION, v);
            }
            if let Some(auth) = &self.auth
                && let Some(token) = auth.token().await
            {
                req = req.bearer_auth(token);
            }
            let resp = req.send().await.map_err(connect_err)?;
            if resp.status() != StatusCode::UNAUTHORIZED {
                return Ok(resp);
            }
            if !refreshed
                && let Some(auth) = &self.auth
                && auth.refresh().await
            {
                refreshed = true;
                continue;
            }
            let challenge = resp
                .headers()
                .get(WWW_AUTHENTICATE)
                .and_then(|v| v.to_str().ok())
                .map(str::to_string);
            return Err(McpError::Unauthorized { challenge });
        }
    }

    async fn post(&self, url: &Url, body: &Value) -> Result<Response, McpError> {
        let body = body.to_string();
        self.execute(|| {
            self.http
                .post(url.clone())
                .header(ACCEPT, "application/json, text/event-stream")
                .header(CONTENT_TYPE, "application/json")
                .body(body.clone())
        })
        .await
    }

    /// Route messages from the server, answering its requests.
    async fn dispatch(&self, value: Value) {
        let messages = match value {
            Value::Array(items) => items,
            one => vec![one],
        };
        let target = self.target.get().unwrap_or(&self.url);
        for message in &messages {
            if let Some(reply) = handle_incoming(message, &self.pending) {
                let _ = self.post(target, &reply).await;
            }
        }
    }
}

/// `resp` if it succeeded, else the error it carries.
async fn checked(resp: Response) -> Result<Response, McpError> {
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    let body = resp.text().await.unwrap_or_default();
    let body = body.trim();
    let message = if body.is_empty() {
        status.canonical_reason().unwrap_or("error").to_string()
    } else {
        body.chars().take(300).collect()
    };
    Err(McpError::Http {
        status: status.as_u16(),
        message,
    })
}

fn request_id(message: &Value) -> Option<u64> {
    message.get("method")?;
    message.get("id")?.as_u64()
}

/// Streamable HTTP.
struct HttpOutbound {
    inner: Arc<Inner>,
    /// Readers of SSE replies; aborted when the connection is dropped.
    streams: StdMutex<JoinSet<()>>,
}

#[async_trait]
impl Outbound for HttpOutbound {
    async fn send(&self, message: &Value) -> Result<(), McpError> {
        let id = request_id(message);
        let inner = &self.inner;
        let resp = inner.post(&inner.url, message).await?;
        if resp.status() == StatusCode::NOT_FOUND && lock(&inner.session).is_some() {
            return Err(McpError::Closed(
                ": the session expired; reconnect the server".into(),
            ));
        }
        if let Some(session) = resp.headers().get(SESSION) {
            *lock(&inner.session) = Some(session.clone());
        }
        let resp = checked(resp).await?;
        if matches!(resp.status(), StatusCode::ACCEPTED | StatusCode::NO_CONTENT) {
            return Ok(());
        }
        let is_stream = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|t| t.starts_with("text/event-stream"));
        if is_stream {
            let mut streams = lock(&self.streams);
            while streams.try_join_next().is_some() {}
            streams.spawn(read_reply_stream(inner.clone(), resp, id));
            return Ok(());
        }
        let text = resp.text().await.map_err(connect_err)?;
        if !text.trim().is_empty() {
            match serde_json::from_str::<Value>(&text) {
                Ok(value) => inner.dispatch(value).await,
                Err(e) if id.is_some() => {
                    return Err(McpError::Protocol(format!("invalid JSON reply: {e}")));
                }
                Err(_) => {}
            }
        }
        if let Some(id) = id {
            fail(
                &inner.pending,
                id,
                McpError::Protocol("the reply did not answer the request".into()),
            );
        }
        Ok(())
    }

    fn negotiated(&self, version: &str) {
        if let Ok(v) = HeaderValue::from_str(version) {
            *lock(&self.inner.version) = Some(v);
        }
    }
}

impl Drop for HttpOutbound {
    /// End the session (best effort; servers may refuse).
    fn drop(&mut self) {
        let Some(session) = lock(&self.inner.session).take() else {
            return;
        };
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let inner = self.inner.clone();
        runtime.spawn(async move {
            *lock(&inner.session) = Some(session);
            let _ = tokio::time::timeout(
                Duration::from_secs(3),
                inner.execute(|| inner.http.delete(inner.url.clone())),
            )
            .await;
        });
    }
}

/// An SSE reply to one POST: server messages until the response to `id`.
async fn read_reply_stream(inner: Arc<Inner>, resp: Response, id: Option<u64>) {
    let mut events = resp.bytes_stream().eventsource();
    while let Some(Ok(event)) = events.next().await {
        if event.event != "message" {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<Value>(&event.data) {
            inner.dispatch(value).await;
        }
        if let Some(id) = id
            && !lock(&inner.pending).contains(id)
        {
            return;
        }
    }
    if let Some(id) = id {
        fail(
            &inner.pending,
            id,
            McpError::Closed(": the reply stream ended before the response".into()),
        );
    }
}

/// Legacy HTTP+SSE: replies come over the event stream, not the POST response.
struct SseOutbound {
    inner: Arc<Inner>,
}

#[async_trait]
impl Outbound for SseOutbound {
    async fn send(&self, message: &Value) -> Result<(), McpError> {
        let inner = &self.inner;
        let target = inner
            .target
            .get()
            .ok_or_else(|| McpError::Closed(": no endpoint announced".into()))?;
        checked(inner.post(target, message).await?).await?;
        Ok(())
    }
}

async fn read_event_stream(inner: Arc<Inner>, resp: Response, ready: oneshot::Sender<()>) {
    let mut ready = Some(ready);
    let mut events = resp.bytes_stream().eventsource();
    while let Some(Ok(event)) = events.next().await {
        match event.event.as_str() {
            "endpoint" if inner.target.get().is_none() => {
                // Credentials are only ever sent to the server's own origin.
                let Ok(url) = inner.url.join(event.data.trim()) else {
                    continue;
                };
                if url.origin() != inner.url.origin() {
                    continue;
                }
                let _ = inner.target.set(url);
                if let Some(ready) = ready.take() {
                    let _ = ready.send(());
                }
            }
            "message" => {
                if let Ok(value) = serde_json::from_str::<Value>(&event.data) {
                    inner.dispatch(value).await;
                }
            }
            _ => {}
        }
    }
    close(&inner.pending, || {
        McpError::Closed(": the event stream ended".into())
    });
}

/// Open a connection to a remote server (the MCP handshake is still to do).
pub(crate) async fn connect(spec: HttpSpec, timeout: Duration) -> Result<Client, McpError> {
    let transport = spec.transport;
    let inner = Arc::new(Inner::new(spec));
    let pending = inner.pending.clone();
    match transport {
        Transport::Http => {
            let _ = inner.target.set(inner.url.clone());
            let out = Arc::new(HttpOutbound {
                inner,
                streams: StdMutex::new(JoinSet::new()),
            });
            Ok(Client::from_outbound(out, pending, Vec::new()))
        }
        Transport::Sse => {
            let resp = inner
                .execute(|| {
                    inner
                        .http
                        .get(inner.url.clone())
                        .header(ACCEPT, "text/event-stream")
                })
                .await?;
            let resp = checked(resp).await?;
            let (ready, announced) = oneshot::channel();
            let reader = tokio::spawn(read_event_stream(inner.clone(), resp, ready));
            let failure = match tokio::time::timeout(timeout, announced).await {
                Ok(Ok(())) => None,
                Ok(Err(_)) => Some(McpError::Protocol(
                    "the event stream ended before announcing an endpoint".into(),
                )),
                Err(_) => Some(McpError::Timeout),
            };
            if let Some(e) = failure {
                reader.abort();
                return Err(e);
            }
            Ok(Client::from_outbound(
                Arc::new(SseOutbound { inner }),
                pending,
                vec![reader],
            ))
        }
    }
}
