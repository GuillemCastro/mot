//! JSON-RPC 2.0 over a child process's stdio (newline-delimited messages).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, PoisonError};
use std::time::Duration;

use mot_core::ImageData;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::{Mutex, oneshot};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

const PROTOCOL_VERSION: &str = "2025-06-18";
const STDERR_LINES: usize = 20;
/// Image types models accept.
const IMAGE_TYPES: [&str; 4] = ["image/png", "image/jpeg", "image/gif", "image/webp"];

#[derive(Debug, thiserror::Error)]
pub enum McpError {
    #[error("cannot start {command}: {message}")]
    Spawn { command: String, message: String },
    #[error("server error {code}: {message}")]
    Rpc { code: i64, message: String },
    #[error("server closed the connection{0}")]
    Closed(String),
    #[error("timed out")]
    Timeout,
    #[error("cancelled")]
    Cancelled,
    #[error("protocol error: {0}")]
    Protocol(String),
}

type Reply = Result<Value, McpError>;
type Writer = Arc<Mutex<Box<dyn AsyncWrite + Send + Unpin>>>;

#[derive(Default)]
struct Pending {
    map: HashMap<u64, oneshot::Sender<Reply>>,
    /// Set when the server's output ended.
    closed: bool,
}

/// How to launch a server.
#[derive(Debug, Clone, Default)]
pub struct SpawnSpec {
    pub command: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub cwd: Option<PathBuf>,
}

/// A tool as advertised by `tools/list`.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct RemoteTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default, rename = "inputSchema")]
    pub input_schema: Option<Value>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct CallOutput {
    /// Text blocks; images and other non-text parts appear as `[kind: ...]` placeholders.
    pub text: String,
    pub images: Vec<ImageData>,
    pub is_error: bool,
}

pub struct Client {
    writer: Writer,
    pending: Arc<StdMutex<Pending>>,
    next_id: AtomicU64,
    stderr: Arc<StdMutex<VecDeque<String>>>,
    tasks: Vec<JoinHandle<()>>,
    /// Kept so `kill_on_drop` fires when the client goes away.
    _child: Option<tokio::process::Child>,
}

impl Drop for Client {
    fn drop(&mut self) {
        for t in &self.tasks {
            t.abort();
        }
    }
}

fn lock<T>(m: &StdMutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Client {
    pub fn spawn(spec: &SpawnSpec) -> Result<Self, McpError> {
        let mut cmd = Command::new(&spec.command);
        cmd.args(&spec.args)
            .envs(&spec.env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(cwd) = &spec.cwd {
            cmd.current_dir(cwd);
        }
        let spawn_err = |e: String| McpError::Spawn {
            command: spec.command.clone(),
            message: e,
        };
        let mut child = cmd.spawn().map_err(|e| spawn_err(e.to_string()))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| spawn_err("no stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| spawn_err("no stdout".into()))?;
        let stderr = child.stderr.take();
        let mut client = Self::from_io(stdout, stdin);
        if let Some(stderr) = stderr {
            let tail = client.stderr.clone();
            client.tasks.push(tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let mut tail = lock(&tail);
                    if tail.len() == STDERR_LINES {
                        tail.pop_front();
                    }
                    tail.push_back(line);
                }
            }));
        }
        client._child = Some(child);
        Ok(client)
    }

    /// A client over arbitrary streams (also used by tests).
    pub fn from_io(
        read: impl AsyncRead + Send + Unpin + 'static,
        write: impl AsyncWrite + Send + Unpin + 'static,
    ) -> Self {
        let writer: Writer = Arc::new(Mutex::new(Box::new(write)));
        let pending = Arc::new(StdMutex::new(Pending::default()));
        let stderr = Arc::new(StdMutex::new(VecDeque::new()));
        let reader = tokio::spawn(read_loop(
            read,
            writer.clone(),
            pending.clone(),
            stderr.clone(),
        ));
        Self {
            writer,
            pending,
            next_id: AtomicU64::new(1),
            stderr,
            tasks: vec![reader],
            _child: None,
        }
    }

    async fn send(&self, message: &Value) -> Result<(), McpError> {
        write_message(&self.writer, message)
            .await
            .map_err(|_| McpError::Closed(stderr_note(&self.stderr)))
    }

    pub async fn notify(&self, method: &str, params: Value) -> Result<(), McpError> {
        self.send(&json!({"jsonrpc": "2.0", "method": method, "params": params}))
            .await
    }

    pub async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancel: Option<&CancellationToken>,
    ) -> Result<Value, McpError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        {
            let mut p = lock(&self.pending);
            if p.closed {
                return Err(McpError::Closed(stderr_note(&self.stderr)));
            }
            p.map.insert(id, tx);
        }
        let sent = self
            .send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))
            .await;
        if let Err(e) = sent {
            lock(&self.pending).map.remove(&id);
            return Err(e);
        }
        let cancelled = async {
            match cancel {
                Some(c) => c.cancelled().await,
                None => std::future::pending().await,
            }
        };
        let outcome = tokio::select! {
            r = rx => Some(r.unwrap_or_else(|_| Err(McpError::Closed(stderr_note(&self.stderr))))),
            _ = tokio::time::sleep(timeout) => None,
            _ = cancelled => {
                lock(&self.pending).map.remove(&id);
                let _ = self.notify("notifications/cancelled", json!({"requestId": id})).await;
                return Err(McpError::Cancelled);
            }
        };
        match outcome {
            Some(r) => r,
            None => {
                lock(&self.pending).map.remove(&id);
                let _ = self
                    .notify(
                        "notifications/cancelled",
                        json!({"requestId": id, "reason": "timeout"}),
                    )
                    .await;
                Err(McpError::Timeout)
            }
        }
    }

    /// The MCP handshake.
    pub async fn initialize(&self, timeout: Duration) -> Result<(), McpError> {
        let result = self
            .request(
                "initialize",
                json!({
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "mot", "version": env!("CARGO_PKG_VERSION")},
                }),
                timeout,
                None,
            )
            .await?;
        if result.get("protocolVersion").is_none() {
            return Err(McpError::Protocol(
                "initialize result has no protocolVersion".into(),
            ));
        }
        self.notify("notifications/initialized", json!({})).await
    }

    /// All tools, following pagination.
    pub async fn list_tools(&self, timeout: Duration) -> Result<Vec<RemoteTool>, McpError> {
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..100 {
            let params = match &cursor {
                Some(c) => json!({"cursor": c}),
                None => json!({}),
            };
            let result = self.request("tools/list", params, timeout, None).await?;
            let page = result
                .get("tools")
                .cloned()
                .ok_or_else(|| McpError::Protocol("tools/list result has no tools".into()))?;
            let page: Vec<RemoteTool> =
                serde_json::from_value(page).map_err(|e| McpError::Protocol(e.to_string()))?;
            tools.extend(page);
            match result.get("nextCursor").and_then(Value::as_str) {
                Some(c) if !c.is_empty() => cursor = Some(c.to_string()),
                _ => break,
            }
        }
        Ok(tools)
    }

    pub async fn call_tool(
        &self,
        name: &str,
        arguments: Value,
        timeout: Duration,
        cancel: &CancellationToken,
    ) -> Result<CallOutput, McpError> {
        let result = self
            .request(
                "tools/call",
                json!({"name": name, "arguments": arguments}),
                timeout,
                Some(cancel),
            )
            .await?;
        Ok(render_result(&result))
    }
}

/// Flatten a `tools/call` result into text for the model.
fn render_result(result: &Value) -> CallOutput {
    let mut parts: Vec<String> = Vec::new();
    let mut images: Vec<ImageData> = Vec::new();
    for block in result
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let kind = block.get("type").and_then(Value::as_str).unwrap_or("");
        let text = |v: &Value| v.get("text").and_then(Value::as_str).map(str::to_string);
        match kind {
            "text" => parts.extend(text(block)),
            "image" => {
                let media_type = block.get("mimeType").and_then(Value::as_str);
                let data = block.get("data").and_then(Value::as_str);
                if let (Some(media_type), Some(data)) = (media_type, data)
                    && IMAGE_TYPES.contains(&media_type)
                {
                    images.push(ImageData {
                        media_type: media_type.to_string(),
                        data: data.to_string(),
                    });
                }
                parts.push(format!("[image: {}]", media_type.unwrap_or("unknown type")));
            }
            "audio" => parts.push(format!(
                "[{kind}: {}]",
                block
                    .get("mimeType")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown type")
            )),
            "resource" => {
                let r = block.get("resource").unwrap_or(&Value::Null);
                match text(r) {
                    Some(t) => parts.push(t),
                    None => parts.push(format!(
                        "[resource: {}]",
                        r.get("uri").and_then(Value::as_str).unwrap_or("?")
                    )),
                }
            }
            "resource_link" => parts.push(format!(
                "[resource: {}]",
                block.get("uri").and_then(Value::as_str).unwrap_or("?")
            )),
            _ => {}
        }
    }
    if parts.is_empty()
        && let Some(s) = result.get("structuredContent")
    {
        parts.push(s.to_string());
    }
    CallOutput {
        text: parts.join("\n"),
        images,
        is_error: result
            .get("isError")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    }
}

fn stderr_note(stderr: &StdMutex<VecDeque<String>>) -> String {
    let tail = lock(stderr);
    if tail.is_empty() {
        String::new()
    } else {
        format!(": {}", tail.iter().cloned().collect::<Vec<_>>().join(" | "))
    }
}

async fn write_message(writer: &Writer, message: &Value) -> std::io::Result<()> {
    let mut line = message.to_string();
    line.push('\n');
    let mut w = writer.lock().await;
    w.write_all(line.as_bytes()).await?;
    w.flush().await
}

async fn read_loop(
    read: impl AsyncRead + Unpin,
    writer: Writer,
    pending: Arc<StdMutex<Pending>>,
    stderr: Arc<StdMutex<VecDeque<String>>>,
) {
    let mut lines = BufReader::new(read).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let Ok(msg) = serde_json::from_str::<Value>(&line) else {
            continue; // not JSON-RPC (stray output); ignore
        };
        let id = msg.get("id").cloned();
        let method = msg.get("method").and_then(Value::as_str);
        match (id, method) {
            (Some(id), Some(method)) => {
                // A request from the server; we support nothing but ping.
                let reply = if method == "ping" {
                    json!({"jsonrpc": "2.0", "id": id, "result": {}})
                } else {
                    json!({"jsonrpc": "2.0", "id": id,
                           "error": {"code": -32601, "message": "method not found"}})
                };
                let _ = write_message(&writer, &reply).await;
            }
            (Some(id), None) => {
                let Some(id) = id.as_u64() else { continue };
                let Some(tx) = lock(&pending).map.remove(&id) else {
                    continue;
                };
                let reply = match msg.get("error") {
                    Some(e) => Err(McpError::Rpc {
                        code: e.get("code").and_then(Value::as_i64).unwrap_or(0),
                        message: e
                            .get("message")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown error")
                            .to_string(),
                    }),
                    None => Ok(msg.get("result").cloned().unwrap_or(Value::Null)),
                };
                let _ = tx.send(reply);
            }
            _ => {} // notifications are ignored
        }
    }
    // Give the stderr task a moment to deliver the last lines.
    tokio::time::sleep(Duration::from_millis(20)).await;
    let waiting: Vec<_> = {
        let mut p = lock(&pending);
        p.closed = true;
        p.map.drain().collect()
    };
    for (_, tx) in waiting {
        let _ = tx.send(Err(McpError::Closed(stderr_note(&stderr))));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::duplex;

    /// Serve canned responses: `(method, result)` per request, in order.
    fn serve(script: Vec<(&'static str, Value)>) -> Client {
        let (c_read, s_write) = duplex(8192);
        let (s_read, c_write) = duplex(8192);
        tokio::spawn(async move {
            let mut lines = BufReader::new(s_read).lines();
            let mut out = s_write;
            let mut script = script.into_iter();
            while let Ok(Some(line)) = lines.next_line().await {
                let msg: Value = serde_json::from_str(&line).unwrap();
                let Some(id) = msg.get("id") else { continue };
                let (method, result) = script.next().expect("unexpected request");
                assert_eq!(msg["method"], method);
                let reply = json!({"jsonrpc":"2.0","id":id,"result":result});
                out.write_all(format!("{reply}\n").as_bytes())
                    .await
                    .unwrap();
            }
        });
        Client::from_io(c_read, c_write)
    }

    const T: Duration = Duration::from_secs(5);

    #[tokio::test]
    async fn handshake_listing_with_pagination_and_calls() {
        let c = serve(vec![
            ("initialize", json!({"protocolVersion": "2025-06-18"})),
            (
                "tools/list",
                json!({"tools":[{"name":"a","inputSchema":{"type":"object"}}],"nextCursor":"n"}),
            ),
            (
                "tools/list",
                json!({"tools":[{"name":"b","description":"d"}]}),
            ),
            (
                "tools/call",
                json!({"content":[{"type":"text","text":"hi"},{"type":"image","mimeType":"image/png","data":"QUJD"}],"isError":true}),
            ),
        ]);
        c.initialize(T).await.unwrap();
        let tools = c.list_tools(T).await.unwrap();
        assert_eq!(
            tools.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
            ["a", "b"]
        );
        let out = c
            .call_tool("a", json!({}), T, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(
            out,
            CallOutput {
                text: "hi\n[image: image/png]".into(),
                images: vec![ImageData {
                    media_type: "image/png".into(),
                    data: "QUJD".into()
                }],
                is_error: true
            }
        );
    }

    #[tokio::test]
    async fn requests_fail_when_the_server_goes_away() {
        let (c_read, s_write) = duplex(64);
        let (s_read, c_write) = duplex(64);
        drop((s_write, s_read));
        let c = Client::from_io(c_read, c_write);
        let err = c.request("x", json!({}), T, None).await.unwrap_err();
        assert!(matches!(err, McpError::Closed(_)), "{err}");
    }

    #[tokio::test]
    async fn cancellation_and_timeouts_end_a_silent_request() {
        let (c_read, _s_write) = duplex(64);
        let (_s_read, c_write) = duplex(4096);
        let c = Client::from_io(c_read, c_write);
        let err = c
            .request("x", json!({}), Duration::from_millis(30), None)
            .await
            .unwrap_err();
        assert!(matches!(err, McpError::Timeout));
        let cancel = CancellationToken::new();
        cancel.cancel();
        let err = c
            .request("x", json!({}), T, Some(&cancel))
            .await
            .unwrap_err();
        assert!(matches!(err, McpError::Cancelled));
    }

    #[test]
    fn structured_content_is_used_when_there_is_no_text() {
        let out = render_result(&json!({"structuredContent": {"a": 1}}));
        assert_eq!(out.text, r#"{"a":1}"#);
        assert!(!out.is_error);
    }
}
