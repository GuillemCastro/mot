//! `bash`: run a shell command in its own process group.
//!
//! stdout and stderr share one pipe, so output arrives interleaved in the
//! order the command produced it. On timeout, cancellation, or if the
//! tool call is dropped mid-run, the whole process group is killed.

use std::fs::File;
use std::os::fd::OwnedFd;
use std::os::unix::process::ExitStatusExt;
use std::process::{ExitStatus, Stdio};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use mot_core::{Tool, ToolContext, ToolError, ToolSpec};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;
use tokio::net::unix::pipe::Receiver;
use tokio::process::Command;

use crate::CodingConfig;

const MAX_TIMEOUT_SECS: u64 = 3600;
/// After the shell exits, how long to wait for output still in flight (and
/// for background children that inherited the pipe) before giving up on it.
const DRAIN_IDLE: Duration = Duration::from_millis(100);

pub struct BashTool {
    config: Arc<CodingConfig>,
}

impl BashTool {
    pub fn new(config: Arc<CodingConfig>) -> Self {
        Self { config }
    }
}

#[derive(Deserialize)]
struct Input {
    command: String,
    timeout_secs: Option<u64>,
}

#[async_trait]
impl Tool for BashTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "bash".into(),
            description: format!(
                "Run programs: builds, tests, git, package managers. NOT for reading, searching, \
                 listing or editing files; use read/grep/glob/edit/write instead of \
                 cat/head/tail/sed/awk/ls/find/grep and redirects. Runs `/bin/sh -c` in the \
                 working directory; stdout and stderr are combined in order. Non-zero exit, \
                 timeout (default {}s) and cancellation are reported as errors; the whole \
                 process group is killed on timeout. Very long output keeps its beginning and end.",
                self.config.bash_timeout.as_secs()
            ),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run"},
                    "timeout_secs": {"type": "integer", "minimum": 1, "description": "Timeout in seconds"}
                },
                "required": ["command"]
            }),
        }
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> Result<String, ToolError> {
        let input: Input = crate::parse_input(input)?;
        if input.command.trim().is_empty() {
            return Err(ToolError::InvalidInput("command must not be empty".into()));
        }
        let timeout = input
            .timeout_secs
            .map(|s| Duration::from_secs(s.clamp(1, MAX_TIMEOUT_SECS)))
            .unwrap_or(self.config.bash_timeout);
        if ctx.cancel.is_cancelled() {
            return Err(ToolError::Cancelled);
        }

        let spawn_err = |e: std::io::Error| ToolError::Failed(format!("cannot start shell: {e}"));
        let (reader, writer) = std::io::pipe().map_err(spawn_err)?;
        let writer_err = writer.try_clone().map_err(spawn_err)?;
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c")
            .arg(&input.command)
            .current_dir(&ctx.cwd)
            .stdin(Stdio::null())
            .stdout(writer)
            .stderr(writer_err)
            .process_group(0)
            .kill_on_drop(true);
        let mut child = cmd.spawn().map_err(spawn_err)?;
        // `cmd` owns our copies of the pipe's write end; without this the
        // read side would never see EOF.
        drop(cmd);
        // Declared after `child` so it drops first, while the shell is still
        // unreaped and its pid still names the group.
        let mut guard = GroupGuard(child.id());
        let mut rx = Receiver::from_file(File::from(OwnedFd::from(reader))).map_err(spawn_err)?;

        let mut capture = Capture::new(self.config.bash_max_output);
        let mut buf = vec![0u8; 16 * 1024];
        let mut eof = false;
        let end = {
            let wait = child.wait();
            tokio::pin!(wait);
            let deadline = tokio::time::sleep(timeout);
            tokio::pin!(deadline);
            loop {
                tokio::select! {
                    biased;
                    _ = ctx.cancel.cancelled() => break End::Cancelled,
                    _ = &mut deadline => break End::TimedOut,
                    status = &mut wait => break End::Exited(status),
                    read = rx.read(&mut buf), if !eof => match read {
                        Ok(0) | Err(_) => eof = true,
                        Ok(n) => capture.push(&buf[..n]),
                    },
                }
            }
        };

        match &end {
            End::Exited(_) => guard.disarm(),
            End::TimedOut | End::Cancelled => {
                guard.kill();
                // Reap the shell so it does not linger as a zombie.
                let _ = child.wait().await;
            }
        }
        if !eof {
            drain(&mut rx, &mut capture, &mut buf).await;
        }

        let output = capture.finish();
        match end {
            End::Cancelled => Err(ToolError::Cancelled),
            End::TimedOut => Err(ToolError::Failed(with_trailer(
                output,
                &format!(
                    "[timed out after {}s; process group killed]",
                    timeout.as_secs()
                ),
            ))),
            End::Exited(Err(e)) => Err(ToolError::Failed(format!("failed waiting for shell: {e}"))),
            End::Exited(Ok(status)) if status.success() => Ok(if output.is_empty() {
                "(no output)".into()
            } else {
                output
            }),
            End::Exited(Ok(status)) => Err(ToolError::Failed(with_trailer(
                output,
                &exit_trailer(status),
            ))),
        }
    }
}

enum End {
    Exited(std::io::Result<ExitStatus>),
    TimedOut,
    Cancelled,
}

fn exit_trailer(status: ExitStatus) -> String {
    match (status.code(), status.signal()) {
        (Some(code), _) => format!("[exit code {code}]"),
        (None, Some(sig)) => format!("[killed by signal {sig}]"),
        _ => "[exited abnormally]".into(),
    }
}

fn with_trailer(mut output: String, trailer: &str) -> String {
    if !output.is_empty() && !output.ends_with('\n') {
        output.push('\n');
    }
    output.push_str(trailer);
    output
}

/// Collect what is still buffered in the pipe, stopping at EOF or after
/// `DRAIN_IDLE` without data (a background child may hold the pipe open).
async fn drain(rx: &mut Receiver, capture: &mut Capture, buf: &mut [u8]) {
    while let Ok(Ok(n)) = tokio::time::timeout(DRAIN_IDLE, rx.read(buf)).await {
        if n == 0 {
            break;
        }
        capture.push(&buf[..n]);
    }
}

/// Kills the shell's process group when dropped while armed.
struct GroupGuard(Option<u32>);

impl GroupGuard {
    fn disarm(&mut self) {
        self.0 = None;
    }

    fn kill(&mut self) {
        if let Some(pid) = self.0.take() {
            kill_group(pid);
        }
    }
}

impl Drop for GroupGuard {
    fn drop(&mut self) {
        self.kill();
    }
}

fn kill_group(pgid: u32) {
    // SAFETY: plain syscall; the group was created by `process_group(0)` so
    // `pgid` is the shell's pid, which is still unreaped (hence not reused).
    unsafe {
        libc::kill(-(pgid as libc::pid_t), libc::SIGKILL);
    }
}

/// Keeps the first and last parts of the output, dropping the middle.
struct Capture {
    head: Vec<u8>,
    tail: Vec<u8>,
    head_cap: usize,
    tail_cap: usize,
    dropped: usize,
}

impl Capture {
    fn new(max: usize) -> Self {
        let head_cap = max / 2;
        Self {
            head: Vec::new(),
            tail: Vec::new(),
            head_cap,
            tail_cap: max - head_cap,
            dropped: 0,
        }
    }

    fn push(&mut self, mut data: &[u8]) {
        if self.head.len() < self.head_cap {
            let take = (self.head_cap - self.head.len()).min(data.len());
            self.head.extend_from_slice(&data[..take]);
            data = &data[take..];
        }
        self.tail.extend_from_slice(data);
        // Trim lazily so the cost stays amortized.
        if self.tail.len() > 2 * self.tail_cap.max(1) {
            self.trim_tail();
        }
    }

    fn trim_tail(&mut self) {
        let excess = self.tail.len().saturating_sub(self.tail_cap);
        self.tail.drain(..excess);
        self.dropped += excess;
    }

    fn finish(mut self) -> String {
        self.trim_tail();
        let mut out = String::from_utf8_lossy(&self.head).into_owned();
        if self.dropped > 0 {
            out.push_str(&format!(
                "\n[... {} bytes of output truncated ...]\n",
                self.dropped
            ));
        }
        out.push_str(&String::from_utf8_lossy(&self.tail));
        out
    }
}
