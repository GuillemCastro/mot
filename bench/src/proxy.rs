//! Transparent Anthropic Messages API recording proxy.
//!
//! Routes requests from any harness (`mot`, `claude`, `pi`, `omp`, `agy`) to
//! `https://api.anthropic.com` (or a custom upstream) while recording exact,
//! apples-to-apples per-turn telemetry (TTFT, wall time, token counts, prompt
//! cache hits, request size, and estimated USD cost) to a JSONL log.
//!
//! Supports optional path-prefix tagging:
//!   `ANTHROPIC_BASE_URL=http://127.0.0.1:<port>/t/<target>/<trial>`
//! The `/t/<target>/<trial>` prefix is stripped before forwarding upstream and
//! attached to each JSONL telemetry record so concurrent Harbor trials stay
//! cleanly correlated.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

pub const DEFAULT_UPSTREAM: &str = "https://api.anthropic.com";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProxyRecord {
    pub ts_unix_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trial: Option<String>,
    pub method: String,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub request_bytes: usize,
    pub status: u16,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_creation_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    pub estimated_usd: f64,
}

pub struct RecordingProxy {
    pub listen_addr: String,
    handle: JoinHandle<()>,
}

impl RecordingProxy {
    pub async fn start(bind_addr: &str, upstream: String, log_path: PathBuf) -> Result<Self> {
        if let Some(parent) = log_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .with_context(|| format!("cannot open proxy log {}", log_path.display()))?;
        let log = Arc::new(Mutex::new(file));
        let client = reqwest::Client::builder()
            .build()
            .context("cannot build upstream HTTP client")?;

        let listener = TcpListener::bind(bind_addr)
            .await
            .with_context(|| format!("cannot bind recording proxy on {bind_addr}"))?;
        let local = listener.local_addr()?;
        let listen_addr = format!("http://{local}");
        let upstream = upstream.trim_end_matches('/').to_string();

        let handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let client = client.clone();
                let upstream = upstream.clone();
                let log = log.clone();
                tokio::spawn(async move {
                    let _ = handle_connection(stream, &client, &upstream, &log).await;
                });
            }
        });

        Ok(Self {
            listen_addr,
            handle,
        })
    }

    pub fn stop(self) {
        self.handle.abort();
    }
}

async fn handle_connection(
    mut stream: TcpStream,
    client: &reqwest::Client,
    upstream: &str,
    log: &Arc<Mutex<std::fs::File>>,
) -> Result<()> {
    let req = read_http_request(&mut stream).await?;
    let (target, trial, forward_path) = strip_tag_prefix(&req.path);
    let model = extract_model(&req.body);
    let request_bytes = req.body.len();

    let url = format!("{upstream}{forward_path}");
    let method = reqwest::Method::from_bytes(req.method.as_bytes())?;
    let mut builder = client.request(method, &url);
    for (k, v) in &req.headers {
        let lower = k.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "host" | "connection" | "content-length" | "transfer-encoding" | "accept-encoding"
        ) {
            continue;
        }
        builder = builder.header(k.as_str(), v.as_str());
    }
    if !req.body.is_empty() {
        builder = builder.body(req.body);
    }

    let start = Instant::now();
    let resp = match builder.send().await {
        Ok(r) => r,
        Err(e) => {
            let msg = format!("upstream proxy error: {e}");
            let err_resp = format!(
                "HTTP/1.1 502 Bad Gateway\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                msg.len(),
                msg
            );
            let _ = stream.write_all(err_resp.as_bytes()).await;
            return Ok(());
        }
    };

    let status = resp.status();
    let status_u16 = status.as_u16();
    let reason = status.canonical_reason().unwrap_or("OK");
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/octet-stream")
        .to_string();
    let is_sse = content_type.contains("text/event-stream");

    // Stream response back using HTTP/1.1 chunked transfer encoding so SSE flushes immediately.
    let mut head = format!(
        "HTTP/1.1 {status_u16} {reason}\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n"
    );
    for (k, v) in resp.headers() {
        let lower = k.as_str().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "transfer-encoding" | "content-length" | "connection"
        ) {
            continue;
        }
        if let Ok(val) = v.to_str() {
            head.push_str(&format!("{}: {val}\r\n", k.as_str()));
        }
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await?;
    stream.flush().await?;

    let mut telemetry = SseTelemetry::default();
    let mut sse_line_buf = String::new();
    let mut ttft_ms: Option<f64> = None;

    let mut body_stream = resp.bytes_stream();
    while let Some(chunk_res) = body_stream.next().await {
        let chunk = chunk_res?;
        if chunk.is_empty() {
            continue;
        }
        if ttft_ms.is_none() && !is_sse {
            ttft_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        }
        // Write HTTP/1.1 chunk immediately before parsing so we add zero latency.
        let size_line = format!("{:x}\r\n", chunk.len());
        stream.write_all(size_line.as_bytes()).await?;
        stream.write_all(&chunk).await?;
        stream.write_all(b"\r\n").await?;
        stream.flush().await?;

        if is_sse {
            sse_line_buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(pos) = sse_line_buf.find('\n') {
                let line = sse_line_buf[..pos].trim_end_matches('\r').to_string();
                sse_line_buf.drain(..=pos);
                if let Some(json_str) = line.strip_prefix("data:") {
                    let trimmed = json_str.trim();
                    if telemetry.observe_sse_json(trimmed) && ttft_ms.is_none() {
                        ttft_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
                    }
                }
            }
        } else {
            telemetry.observe_non_sse_chunk(&chunk);
        }
    }
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await?;

    let total_ms = start.elapsed().as_secs_f64() * 1000.0;
    if !is_sse {
        telemetry.finalize_non_sse();
    }

    let model_name = model.or_else(|| telemetry.model.clone());
    let estimated_usd = estimate_anthropic_usd(
        model_name.as_deref(),
        telemetry.input_tokens,
        telemetry.output_tokens,
        telemetry.cache_read_tokens,
        telemetry.cache_creation_tokens,
    );

    let record = ProxyRecord {
        ts_unix_ms: unix_ms(),
        target,
        trial,
        method: req.method,
        path: forward_path,
        model: model_name,
        request_bytes,
        status: status_u16,
        ttft_ms: ttft_ms.unwrap_or(total_ms),
        total_ms,
        input_tokens: telemetry.input_tokens,
        output_tokens: telemetry.output_tokens,
        cache_read_tokens: telemetry.cache_read_tokens,
        cache_creation_tokens: telemetry.cache_creation_tokens,
        stop_reason: telemetry.stop_reason,
        estimated_usd,
    };

    if let Ok(line) = serde_json::to_string(&record)
        && let Ok(mut guard) = log.lock()
    {
        let _ = writeln!(guard, "{line}");
        let _ = guard.flush();
    }
    Ok(())
}

struct ParsedRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

async fn read_http_request(stream: &mut TcpStream) -> Result<ParsedRequest> {
    let mut buf = Vec::with_capacity(8192);
    let mut tmp = [0u8; 8192];
    let header_end;
    loop {
        let n = stream.read(&mut tmp).await?;
        if n == 0 {
            anyhow::bail!("unexpected EOF reading HTTP headers");
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
    }

    let head_str = String::from_utf8_lossy(&buf[..header_end - 4]);
    let mut lines = head_str.lines();
    let request_line = lines.next().context("missing HTTP request line")?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next().context("missing HTTP method")?.to_string();
    let path = parts.next().context("missing HTTP path")?.to_string();

    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let k_trim = k.trim().to_string();
            let v_trim = v.trim().to_string();
            if k_trim.eq_ignore_ascii_case("content-length") {
                content_length = v_trim.parse::<usize>().ok();
            } else if k_trim.eq_ignore_ascii_case("transfer-encoding")
                && v_trim.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
            headers.push((k_trim, v_trim));
        }
    }

    let mut body = buf[header_end..].to_vec();
    if is_chunked {
        body = read_chunked_body(stream, body).await?;
    } else if let Some(len) = content_length {
        while body.len() < len {
            let n = stream.read(&mut tmp).await?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&tmp[..n]);
        }
        body.truncate(len);
    }

    Ok(ParsedRequest {
        method,
        path,
        headers,
        body,
    })
}

async fn read_chunked_body(stream: &mut TcpStream, mut raw: Vec<u8>) -> Result<Vec<u8>> {
    let mut decoded = Vec::new();
    let mut tmp = [0u8; 8192];
    let mut cursor = 0usize;
    loop {
        while raw[cursor..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .is_none()
        {
            let n = stream.read(&mut tmp).await?;
            if n == 0 {
                return Ok(decoded);
            }
            raw.extend_from_slice(&tmp[..n]);
        }
        let rel = raw[cursor..].windows(2).position(|w| w == b"\r\n").unwrap();
        let size_str = String::from_utf8_lossy(&raw[cursor..cursor + rel]);
        let size_hex = size_str.split(';').next().unwrap_or("0").trim();
        let size = usize::from_str_radix(size_hex, 16).unwrap_or(0);
        cursor += rel + 2;
        if size == 0 {
            break;
        }
        while raw.len() < cursor + size + 2 {
            let n = stream.read(&mut tmp).await?;
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&tmp[..n]);
        }
        let end = (cursor + size).min(raw.len());
        decoded.extend_from_slice(&raw[cursor..end]);
        cursor = (cursor + size + 2).min(raw.len());
    }
    Ok(decoded)
}

/// Strip `/t/<target>/<trial>` prefix if present.
pub fn strip_tag_prefix(path: &str) -> (Option<String>, Option<String>, String) {
    if let Some(rest) = path.strip_prefix("/t/") {
        let mut parts = rest.splitn(3, '/');
        if let (Some(target), Some(trial), Some(tail)) = (parts.next(), parts.next(), parts.next())
        {
            return (
                Some(target.to_string()),
                Some(trial.to_string()),
                format!("/{tail}"),
            );
        }
    }
    (None, None, path.to_string())
}

fn extract_model(body: &[u8]) -> Option<String> {
    let v: serde_json::Value = serde_json::from_slice(body).ok()?;
    v.get("model")?.as_str().map(str::to_string)
}

#[derive(Default)]
struct SseTelemetry {
    model: Option<String>,
    input_tokens: u64,
    output_tokens: u64,
    cache_read_tokens: u64,
    cache_creation_tokens: u64,
    stop_reason: Option<String>,
    non_sse_buf: Vec<u8>,
}

impl SseTelemetry {
    /// Returns `true` if this SSE event represents the first model output token/delta.
    fn observe_sse_json(&mut self, json: &str) -> bool {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(json) else {
            return false;
        };
        match v.get("type").and_then(|t| t.as_str()) {
            Some("message_start") => {
                if let Some(msg) = v.get("message") {
                    if let Some(m) = msg.get("model").and_then(|m| m.as_str()) {
                        self.model = Some(m.to_string());
                    }
                    if let Some(u) = msg.get("usage") {
                        self.absorb_usage(u);
                    }
                }
                false
            }
            Some("content_block_delta") => true,
            Some("message_delta") => {
                if let Some(sr) = v
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(|s| s.as_str())
                {
                    self.stop_reason = Some(sr.to_string());
                }
                if let Some(u) = v.get("usage") {
                    self.absorb_usage(u);
                }
                false
            }
            _ => false,
        }
    }

    fn observe_non_sse_chunk(&mut self, chunk: &[u8]) {
        if self.non_sse_buf.len() < 1024 * 1024 {
            self.non_sse_buf.extend_from_slice(chunk);
        }
    }

    fn finalize_non_sse(&mut self) {
        if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&self.non_sse_buf) {
            if let Some(m) = v.get("model").and_then(|m| m.as_str()) {
                self.model = Some(m.to_string());
            }
            if let Some(sr) = v.get("stop_reason").and_then(|s| s.as_str()) {
                self.stop_reason = Some(sr.to_string());
            }
            if let Some(u) = v.get("usage") {
                self.absorb_usage(u);
            }
        }
    }

    fn absorb_usage(&mut self, u: &serde_json::Value) {
        if let Some(n) = u.get("input_tokens").and_then(|x| x.as_u64()) {
            self.input_tokens = self.input_tokens.max(n);
        }
        if let Some(n) = u.get("output_tokens").and_then(|x| x.as_u64()) {
            self.output_tokens = self.output_tokens.max(n);
        }
        if let Some(n) = u.get("cache_read_input_tokens").and_then(|x| x.as_u64()) {
            self.cache_read_tokens = self.cache_read_tokens.max(n);
        }
        if let Some(n) = u
            .get("cache_creation_input_tokens")
            .and_then(|x| x.as_u64())
        {
            self.cache_creation_tokens = self.cache_creation_tokens.max(n);
        }
    }
}

/// Published Anthropic per-million-token pricing (USD):
/// (input, output, cache_read = 0.1x input, cache_write = 1.25x input).
pub fn estimate_anthropic_usd(
    model: Option<&str>,
    input: u64,
    output: u64,
    cache_read: u64,
    cache_creation: u64,
) -> f64 {
    let m = model.unwrap_or("").to_ascii_lowercase();
    let (in_per_m, out_per_m) = if m.contains("opus") {
        (15.0, 75.0)
    } else if m.contains("haiku") {
        (0.80, 4.0)
    } else {
        // Default to Sonnet pricing ($3 / $15 per 1M tokens).
        (3.0, 15.0)
    };
    let cache_read_per_m = in_per_m * 0.10;
    let cache_write_per_m = in_per_m * 1.25;
    (input as f64 * in_per_m
        + output as f64 * out_per_m
        + cache_read as f64 * cache_read_per_m
        + cache_creation as f64 * cache_write_per_m)
        / 1_000_000.0
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perf::MockAnthropicServer;
    use tempfile::TempDir;

    #[test]
    fn strips_tag_prefix_cleanly() {
        assert_eq!(
            strip_tag_prefix("/t/mot/task1__trial0/v1/messages"),
            (
                Some("mot".into()),
                Some("task1__trial0".into()),
                "/v1/messages".into()
            )
        );
        assert_eq!(
            strip_tag_prefix("/v1/messages"),
            (None, None, "/v1/messages".into())
        );
    }

    #[tokio::test]
    async fn proxy_forwards_sse_and_records_usage() {
        let upstream = MockAnthropicServer::start().await.unwrap();
        let tmp = TempDir::new().unwrap();
        let log_path = tmp.path().join("proxy.jsonl");
        let proxy =
            RecordingProxy::start("127.0.0.1:0", upstream.base_url.clone(), log_path.clone())
                .await
                .unwrap();

        let client = reqwest::Client::new();
        let resp = client
            .post(format!("{}/t/mot/t1/v1/messages", proxy.listen_addr))
            .header("x-api-key", "sk-ant-secret-do-not-log")
            .body("{\"model\":\"claude-sonnet-4-5-20250929\",\"messages\":[]}")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let text = resp.text().await.unwrap();
        assert!(text.contains("\"text\":\"OK\""));

        // Give the spawned handler a brief moment to flush the log line.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let log_text = std::fs::read_to_string(&log_path).unwrap();
        assert!(!log_text.contains("sk-ant-secret"));
        let rec: ProxyRecord = serde_json::from_str(log_text.lines().next().unwrap()).unwrap();
        assert_eq!(rec.target.as_deref(), Some("mot"));
        assert_eq!(rec.trial.as_deref(), Some("t1"));
        assert_eq!(rec.path, "/v1/messages");
        assert_eq!(rec.input_tokens, 10);
        assert_eq!(rec.output_tokens, 1);
        assert_eq!(rec.stop_reason.as_deref(), Some("end_turn"));

        proxy.stop();
        upstream.stop();
    }
}
