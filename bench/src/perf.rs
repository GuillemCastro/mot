//! Layer 1: Local host performance micro-benchmarks.
//!
//! Measures CLI boot time, TUI first-paint latency (via PTY), deterministic
//! mock-API TTFT (pure harness overhead), optional interleaved live-API TTFT,
//! Peak RSS (`wait4` `ru_maxrss`), and binary size.

use std::ffi::CStr;
use std::io::Read;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

use crate::manifest::{HarnessKind, TargetSpec};

#[derive(Debug, Clone)]
pub struct PerfConfig {
    pub warmup: u32,
    pub boot_runs: u32,
    pub ttft_runs: u32,
    pub tui_runs: u32,
    pub run_mock_ttft: bool,
    pub run_live_ttft: bool,
    pub run_tui_paint: bool,
    pub model: String,
    pub timeout: Duration,
}

impl Default for PerfConfig {
    fn default() -> Self {
        Self {
            warmup: 3,
            boot_runs: 30,
            ttft_runs: 15,
            tui_runs: 10,
            run_mock_ttft: true,
            run_live_ttft: false,
            run_tui_paint: true,
            model: "claude-sonnet-4-5-20250929".to_string(),
            timeout: Duration::from_secs(15),
        }
    }
}

/// Raw samples collected for one target harness.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TargetPerfResult {
    pub target: String,
    pub binary_size_bytes: Option<u64>,
    pub boot_ms: Vec<f64>,
    pub boot_rss_kb: Vec<u64>,
    pub tui_first_paint_ms: Vec<f64>,
    pub ttft_mock_ms: Vec<f64>,
    pub ttft_mock_total_ms: Vec<f64>,
    pub ttft_mock_rss_kb: Vec<u64>,
    pub ttft_live_ms: Vec<f64>,
    pub notes: Vec<String>,
}

/// Collection of perf results across all targets in a run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PerfReport {
    pub results: Vec<TargetPerfResult>,
}

impl PerfReport {
    pub fn save(&self, dir: &Path) -> Result<()> {
        let path = dir.join("perf.json");
        std::fs::write(&path, serde_json::to_string_pretty(self)?)
            .with_context(|| format!("cannot write {}", path.display()))?;
        Ok(())
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("perf.json");
        let data = std::fs::read_to_string(&path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        Ok(serde_json::from_str(&data)?)
    }
}

/// Run all enabled Layer 1 micro-benchmarks for `targets`.
pub async fn run_perf(targets: &[TargetSpec], cfg: &PerfConfig) -> Result<PerfReport> {
    let mut results: Vec<TargetPerfResult> = targets
        .iter()
        .map(|t| {
            let mut notes = Vec::new();
            if t.is_script_binary() {
                notes.push(
                    "binary size omitted: executable is a script wrapper (not a standalone binary)"
                        .to_string(),
                );
            }
            TargetPerfResult {
                target: t.name.clone(),
                binary_size_bytes: t.binary_size_bytes(),
                notes,
                ..Default::default()
            }
        })
        .collect();

    // Isolated empty home/config/data dir so host user config never leaks.
    let sandbox_home = TempDir::new().context("cannot create isolated perf home")?;

    // 1. CLI boot time (--version) + Peak RSS
    for (idx, target) in targets.iter().enumerate() {
        for _ in 0..cfg.warmup {
            let _ = measure_exec(
                &target.binary,
                &target.version_args,
                sandbox_home.path(),
                &[],
            );
        }
        for _ in 0..cfg.boot_runs {
            match measure_exec(
                &target.binary,
                &target.version_args,
                sandbox_home.path(),
                &[],
            ) {
                Ok(sample) => {
                    results[idx].boot_ms.push(sample.wall_ms);
                    if let Some(rss) = sample.max_rss_kb {
                        results[idx].boot_rss_kb.push(rss);
                    }
                }
                Err(e) => {
                    results[idx].notes.push(format!("boot run failed: {e}"));
                    break;
                }
            }
        }
    }

    // 2. TUI first-paint latency via PTY
    if cfg.run_tui_paint {
        for (idx, target) in targets.iter().enumerate() {
            for _ in 0..cfg.warmup.min(2) {
                let _ = measure_tui_first_paint(target, sandbox_home.path(), cfg.timeout);
            }
            for _ in 0..cfg.tui_runs {
                match measure_tui_first_paint(target, sandbox_home.path(), cfg.timeout) {
                    Ok(ms) => results[idx].tui_first_paint_ms.push(ms),
                    Err(e) => {
                        results[idx]
                            .notes
                            .push(format!("tui first-paint skipped/failed: {e}"));
                        break;
                    }
                }
            }
        }
    }

    // 3. Deterministic Mock-API TTFT (pure harness overhead)
    if cfg.run_mock_ttft {
        let mock = MockAnthropicServer::start().await?;
        let envs_base = |t: &TargetSpec| {
            vec![
                (t.base_url_env.clone(), mock.base_url.clone()),
                (
                    "ANTHROPIC_API_KEY".to_string(),
                    "sk-ant-bench-mock".to_string(),
                ),
            ]
        };
        for (idx, target) in targets.iter().enumerate() {
            if target.kind == HarnessKind::Agy && target.base_url_env == "ANTHROPIC_BASE_URL" {
                results[idx]
                    .notes
                    .push("mock TTFT skipped: agy does not use ANTHROPIC_BASE_URL".to_string());
                continue;
            }
            let mut envs = envs_base(target);
            if target.kind == HarnessKind::Pi {
                write_pi_mock_models(sandbox_home.path(), &mock.base_url)?;
                envs.push(("PI_OFFLINE".to_string(), "1".to_string()));
            }
            let args = target.build_headless_args("Reply with OK", &cfg.model);
            for _ in 0..cfg.warmup.min(2) {
                let _ = measure_ttft(
                    &target.binary,
                    &args,
                    sandbox_home.path(),
                    &envs,
                    cfg.timeout,
                );
            }
            for _ in 0..cfg.ttft_runs {
                match measure_ttft(
                    &target.binary,
                    &args,
                    sandbox_home.path(),
                    &envs,
                    cfg.timeout,
                ) {
                    Ok(sample) => {
                        results[idx].ttft_mock_ms.push(sample.ttft_ms);
                        results[idx].ttft_mock_total_ms.push(sample.total_ms);
                        if let Some(rss) = sample.max_rss_kb {
                            results[idx].ttft_mock_rss_kb.push(rss);
                        }
                    }
                    Err(e) => {
                        results[idx].notes.push(format!("mock TTFT failed: {e}"));
                        break;
                    }
                }
            }
        }
        mock.stop();
    }

    // 4. Optional interleaved Live-API TTFT (round-robin to cancel API drift)
    if cfg.run_live_ttft {
        let live_runs = cfg.ttft_runs.min(10);
        for _ in 0..live_runs {
            for (idx, target) in targets.iter().enumerate() {
                let args = target.build_headless_args("Reply with OK", &cfg.model);
                match measure_ttft(&target.binary, &args, sandbox_home.path(), &[], cfg.timeout) {
                    Ok(sample) => results[idx].ttft_live_ms.push(sample.ttft_ms),
                    Err(e) => {
                        results[idx].notes.push(format!("live TTFT failed: {e}"));
                    }
                }
            }
        }
    }

    Ok(PerfReport { results })
}

struct ExecSample {
    wall_ms: f64,
    max_rss_kb: Option<u64>,
}

struct TtftSample {
    ttft_ms: f64,
    total_ms: f64,
    max_rss_kb: Option<u64>,
}

fn apply_isolated_env(cmd: &mut Command, home: &Path, extra_env: &[(String, String)]) {
    cmd.env("HOME", home)
        .env("XDG_CONFIG_HOME", home.join(".config"))
        .env("XDG_DATA_HOME", home.join(".local/share"))
        .env("XDG_CACHE_HOME", home.join(".cache"));
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
}

fn measure_exec(
    binary: &str,
    args: &[String],
    home: &Path,
    extra_env: &[(String, String)],
) -> Result<ExecSample> {
    let mut cmd = Command::new(binary);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    apply_isolated_env(&mut cmd, home, extra_env);

    let start = Instant::now();
    let child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn `{binary}`"))?;
    let (success, max_rss_kb) = wait_with_rusage(child)?;
    let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
    if !success {
        bail!("`{binary}` exited with non-zero status");
    }
    Ok(ExecSample {
        wall_ms,
        max_rss_kb,
    })
}

fn measure_ttft(
    binary: &str,
    args: &[String],
    home: &Path,
    extra_env: &[(String, String)],
    timeout: Duration,
) -> Result<TtftSample> {
    let mut cmd = Command::new(binary);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    apply_isolated_env(&mut cmd, home, extra_env);

    let start = Instant::now();
    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn `{binary}`"))?;
    let mut stdout = child.stdout.take().context("missing stdout pipe")?;
    let mut stderr = child.stderr.take();

    // Poll stdout for the very first byte with a bounded timeout.
    let mut first_byte = [0u8; 1];
    let mut ttft_ms = None;
    let fd = stdout.as_raw_fd();
    let deadline = Instant::now() + timeout;

    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            let _ = child.kill();
            let _ = child.wait();
            bail!("timed out waiting for first token from `{binary}`");
        }
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let timeout_ms = i32::try_from(remaining.as_millis())
            .unwrap_or(1000)
            .min(1000);
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if rc > 0 {
            let n = stdout.read(&mut first_byte)?;
            if n > 0 {
                ttft_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
            }
            break;
        }
    }

    // Drain remaining stdout so the child doesn't hit SIGPIPE.
    let mut sink = Vec::new();
    let _ = stdout.read_to_end(&mut sink);
    let mut err_buf = String::new();
    if let Some(ref mut e) = stderr {
        let _ = e.read_to_string(&mut err_buf);
    }

    let (success, max_rss_kb) = wait_with_rusage(child)?;
    let total_ms = start.elapsed().as_secs_f64() * 1000.0;

    if !success {
        let snippet = err_buf.lines().next().unwrap_or("non-zero exit");
        bail!("`{binary}` failed: {snippet}");
    }
    let Some(ttft_ms) = ttft_ms else {
        bail!("`{binary}` produced no stdout bytes");
    };
    Ok(TtftSample {
        ttft_ms,
        total_ms,
        max_rss_kb,
    })
}

/// Measure interactive TUI first-paint time by spawning the harness inside a Linux PTY
/// and timing from `spawn` until the first visible (non-escape, non-whitespace) character
/// arrives on the master FD. Replies to DSR cursor-position queries (`ESC [ 6 n`) so inline
/// TUIs do not block waiting for a terminal response.
fn measure_tui_first_paint(target: &TargetSpec, home: &Path, timeout: Duration) -> Result<f64> {
    let (master, slave) = open_pty()?;

    let mut cmd = Command::new(&target.binary);
    cmd.stdin(Stdio::from(slave.try_clone()?))
        .stdout(Stdio::from(slave.try_clone()?))
        .stderr(Stdio::from(slave))
        .env("TERM", "xterm-256color")
        .env("ANTHROPIC_API_KEY", "sk-ant-bench-mock");
    apply_isolated_env(&mut cmd, home, &[]);

    let start = Instant::now();
    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn `{}` in PTY", target.binary))?;

    let deadline = start + timeout.min(Duration::from_secs(5));
    let mut buf = [0u8; 512];
    let mut scanner = AnsiScanner::default();
    let mut elapsed = None;

    while Instant::now() < deadline {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        let mut pfd = libc::pollfd {
            fd: master.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let timeout_ms = i32::try_from(remaining.as_millis())
            .unwrap_or(1000)
            .min(1000);
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if rc <= 0 {
            continue;
        }
        if (pfd.revents & libc::POLLIN) != 0 {
            let n = unsafe {
                libc::read(
                    master.as_raw_fd(),
                    buf.as_mut_ptr().cast::<libc::c_void>(),
                    buf.len(),
                )
            };
            if n <= 0 {
                break;
            }
            let chunk = &buf[..n as usize];
            if chunk.windows(4).any(|w| w == b"\x1b[6n") {
                let cpr = b"\x1b[1;1R";
                unsafe {
                    libc::write(
                        master.as_raw_fd(),
                        cpr.as_ptr().cast::<libc::c_void>(),
                        cpr.len(),
                    );
                }
            }
            if scanner.feed_has_visible(chunk) {
                elapsed = Some(start.elapsed().as_secs_f64() * 1000.0);
                break;
            }
        } else if (pfd.revents & (libc::POLLHUP | libc::POLLERR)) != 0 {
            break;
        }
    }

    // Cleanly terminate interactive child.
    let _ = child.kill();
    let _ = child.wait();

    elapsed.context("no visible TUI output received before timeout")
}

/// Write `~/.pi/agent/models.json` inside the isolated perf home so `pi` routes
/// Anthropic requests to the local mock server.
fn write_pi_mock_models(home: &Path, base_url: &str) -> Result<()> {
    let dir = home.join(".pi/agent");
    std::fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
    let body = serde_json::json!({
        "providers": {
            "anthropic": {
                "baseUrl": base_url
            }
        }
    });
    let path = dir.join("models.json");
    std::fs::write(&path, serde_json::to_string_pretty(&body)?)
        .with_context(|| format!("cannot write {}", path.display()))?;
    Ok(())
}

/// Minimal streaming ANSI escape-sequence filter that reports whether any visible
/// non-whitespace byte (ASCII `0x21..=0x7E` or UTF-8 lead/continuation `>= 0x80`)
/// appears outside CSI / OSC / DCS / ESC sequences.
#[derive(Debug, Default)]
struct AnsiScanner {
    state: AnsiState,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum AnsiState {
    #[default]
    Ground,
    Esc,
    Csi,
    Osc,
    OscEsc,
    StringSeq,
    StringEsc,
}

impl AnsiScanner {
    fn feed_has_visible(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            match self.state {
                AnsiState::Ground => match b {
                    0x1b => self.state = AnsiState::Esc,
                    0x21..=0x7e | 0x80..=0xff => return true,
                    _ => {}
                },
                AnsiState::Esc => match b {
                    b'[' => self.state = AnsiState::Csi,
                    b']' => self.state = AnsiState::Osc,
                    b'P' | b'_' | b'^' | b'X' => self.state = AnsiState::StringSeq,
                    0x20..=0x2f => {} // intermediate bytes
                    _ => self.state = AnsiState::Ground,
                },
                AnsiState::Csi => {
                    if (0x40..=0x7e).contains(&b) {
                        self.state = AnsiState::Ground;
                    }
                }
                AnsiState::Osc => match b {
                    0x07 => self.state = AnsiState::Ground,
                    0x1b => self.state = AnsiState::OscEsc,
                    _ => {}
                },
                AnsiState::OscEsc => {
                    self.state = AnsiState::Ground;
                }
                AnsiState::StringSeq => {
                    if b == 0x1b {
                        self.state = AnsiState::StringEsc;
                    }
                }
                AnsiState::StringEsc => {
                    self.state = AnsiState::Ground;
                }
            }
        }
        false
    }
}

fn open_pty() -> Result<(OwnedFd, OwnedFd)> {
    unsafe {
        let master_fd = libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY | libc::O_CLOEXEC);
        if master_fd < 0 {
            bail!("posix_openpt failed");
        }
        let master = OwnedFd::from_raw_fd(master_fd);
        if libc::grantpt(master.as_raw_fd()) != 0 || libc::unlockpt(master.as_raw_fd()) != 0 {
            bail!("grantpt/unlockpt failed");
        }
        let name_ptr = libc::ptsname(master.as_raw_fd());
        if name_ptr.is_null() {
            bail!("ptsname failed");
        }
        let slave_fd = libc::open(name_ptr, libc::O_RDWR | libc::O_NOCTTY | libc::O_CLOEXEC);
        if slave_fd < 0 {
            let name = CStr::from_ptr(name_ptr).to_string_lossy();
            bail!("cannot open PTY slave {name}");
        }
        let slave = OwnedFd::from_raw_fd(slave_fd);
        // Set a standard 80x24 terminal window size so TUIs render normally.
        let ws = libc::winsize {
            ws_row: 24,
            ws_col: 80,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        let _ = libc::ioctl(master.as_raw_fd(), libc::TIOCSWINSZ, &ws);
        Ok((master, slave))
    }
}

/// Wait for `child` using `wait4` on Linux to capture exact `ru_maxrss` (KiB).
fn wait_with_rusage(mut child: std::process::Child) -> Result<(bool, Option<u64>)> {
    let pid = child.id() as libc::pid_t;
    let mut status: libc::c_int = 0;
    let mut rusage: libc::rusage = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::wait4(pid, &mut status, 0, &mut rusage) };
    if rc < 0 {
        let exit = child.wait()?;
        return Ok((exit.success(), None));
    }
    let success = libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0;
    let max_rss_kb = u64::try_from(rusage.ru_maxrss).ok();
    Ok((success, max_rss_kb))
}

/// Zero-jitter local mock Anthropic Messages API SSE server.
///
/// Responds immediately with a valid streaming `message_start` -> `content_block_delta("OK")` ->
/// `message_stop` sequence so TTFT measures pure harness overhead.
pub struct MockAnthropicServer {
    pub base_url: String,
    handle: JoinHandle<()>,
}

const MOCK_SSE_BODY: &str = concat!(
    "event: message_start\n",
    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_bench_01\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-sonnet-4-5-20250929\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n",
    "event: content_block_start\n",
    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"OK\"}}\n\n",
    "event: content_block_stop\n",
    "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
    "event: message_delta\n",
    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":1}}\n\n",
    "event: message_stop\n",
    "data: {\"type\":\"message_stop\"}\n\n"
);

impl MockAnthropicServer {
    pub async fn start() -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .context("cannot bind mock Anthropic server")?;
        let addr = listener.local_addr()?;
        let base_url = format!("http://{addr}");

        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 64 * 1024];
                    // Read request headers (and any buffered body) without stalling.
                    let mut filled = 0usize;
                    let mut header_end = None;
                    while filled < buf.len() {
                        let Ok(n) = socket.read(&mut buf[filled..]).await else {
                            return;
                        };
                        if n == 0 {
                            break;
                        }
                        filled += n;
                        if let Some(pos) = find_header_end(&buf[..filled]) {
                            header_end = Some(pos);
                            break;
                        }
                    }
                    if let Some(end) = header_end {
                        let headers = String::from_utf8_lossy(&buf[..end]);
                        let content_len = parse_content_length(&headers).unwrap_or(0);
                        let body_have = filled.saturating_sub(end);
                        if content_len > body_have {
                            let mut rem = content_len - body_have;
                            let mut discard = [0u8; 8192];
                            while rem > 0 {
                                let to_read = rem.min(discard.len());
                                let Ok(n) = socket.read(&mut discard[..to_read]).await else {
                                    return;
                                };
                                if n == 0 {
                                    break;
                                }
                                rem -= n;
                            }
                        }
                    }
                    let response = format!(
                        "HTTP/1.1 200 OK\r\n\
                         Content-Type: text/event-stream\r\n\
                         Cache-Control: no-cache\r\n\
                         Content-Length: {}\r\n\
                         Connection: close\r\n\r\n{}",
                        MOCK_SSE_BODY.len(),
                        MOCK_SSE_BODY
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                    let _ = socket.flush().await;
                });
            }
        });

        Ok(Self { base_url, handle })
    }

    pub fn stop(self) {
        self.handle.abort();
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

fn parse_content_length(headers: &str) -> Option<usize> {
    for line in headers.lines() {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            return v.trim().parse::<usize>().ok();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn mock_server_returns_valid_anthropic_sse() {
        let server = MockAnthropicServer::start().await.unwrap();
        let client = reqwest::Client::new();
        let resp = client
            .post(format!("{}/v1/messages", server.base_url))
            .header("x-api-key", "sk-ant-test")
            .body("{\"model\":\"m\",\"messages\":[]}")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let text = resp.text().await.unwrap();
        assert!(text.contains("event: message_start"));
        assert!(text.contains("\"text\":\"OK\""));
        assert!(text.contains("event: message_stop"));
        server.stop();
    }

    #[test]
    fn measures_boot_time_and_rusage_of_true() {
        let tmp = TempDir::new().unwrap();
        let sample = measure_exec("/bin/true", &[], tmp.path(), &[]).unwrap();
        assert!(sample.wall_ms >= 0.0);
        assert!(sample.max_rss_kb.unwrap_or(0) > 0);
    }

    #[test]
    fn ansi_scanner_ignores_escape_sequences_until_visible_char() {
        let mut s = AnsiScanner::default();
        assert!(!s.feed_has_visible(b"\x1b[?25l\x1b[?1049h\x1b[6n\x1b]0;title\x07  \r\n"));
        assert!(!s.feed_has_visible(b"\x1b[38;5;"));
        assert!(!s.feed_has_visible(b"244m   "));
        assert!(s.feed_has_visible(b"\x1b[0m>"));
    }
}
