//! `bash`: run a shell command in its own process group.
//!
//! On Unix the command runs under `/bin/sh -c`. On Windows it runs under
//! Windows PowerShell (`powershell.exe -NoProfile -NonInteractive -Command`).
//!
//! stdout and stderr share one pipe, so output arrives interleaved in the
//! order the command produced it. On timeout, cancellation, or if the
//! tool call is dropped mid-run, the whole process group (process tree on
//! Windows) is killed.

use std::process::{ExitStatus, Stdio};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use mot_core::{AgentEvent, Tool, ToolContext, ToolError, ToolSpec};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::CodingConfig;

const MAX_TIMEOUT_SECS: u64 = 3600;
/// After the shell exits, how long to wait for output still in flight (and
/// for background children that inherited the pipe) before giving up on it.
const DRAIN_IDLE: Duration = Duration::from_millis(100);
/// Shortest time between two progress events of one command.
const PROGRESS_INTERVAL: Duration = Duration::from_millis(100);
/// Most bytes of recent output in one progress event.
const PROGRESS_MAX_BYTES: usize = 4 * 1024;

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
                 cat/head/tail/sed/awk/ls/find/grep and redirects. Runs `{}` in the \
                 working directory; stdout and stderr are combined in order. Non-zero exit, \
                 timeout (default {}s) and cancellation are reported as errors; the whole \
                 process group is killed on timeout.",
                SHELL_DESCRIPTION,
                self.config.bash_timeout.as_secs(),
            ),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run"},
                    "description": {"type": "string", "description": "What the command is for, in a few words (e.g. \"Run unit tests\"). Shown to the user as the title of the output"},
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
        let mut cmd = shell_command(&input.command);
        cmd.current_dir(&ctx.cwd)
            .stdin(Stdio::null())
            .stdout(writer)
            .stderr(writer_err)
            .kill_on_drop(true);
        let mut child = cmd.spawn().map_err(spawn_err)?;
        // `cmd` owns our copies of the pipe's write end; without this the
        // read side would never see EOF.
        drop(cmd);
        // Declared after `child` so it drops first, while the shell is still
        // unreaped and its pid still names the group.
        let mut guard = GroupGuard(child.id());
        let mut rx = OutputPipe::new(reader).map_err(spawn_err)?;

        let mut recent = Recent::default();
        let mut buf = vec![0u8; 16 * 1024];
        let mut eof = false;
        // Output not yet reported, and when the next report may go out.
        let mut unreported = false;
        let mut next_report = tokio::time::Instant::now() + PROGRESS_INTERVAL;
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
                    // Ahead of the read, so constant output cannot starve it.
                    _ = tokio::time::sleep_until(next_report), if unreported => {
                        unreported = false;
                        next_report = tokio::time::Instant::now() + PROGRESS_INTERVAL;
                        ctx.emit(AgentEvent::ToolProgress {
                            id: ctx.call_id.clone(),
                            output: recent.text(),
                        });
                    }
                    read = rx.read(&mut buf), if !eof => match read {
                        Ok(0) | Err(_) => eof = true,
                        Ok(n) => {
                            ctx.output.write(&buf[..n]).await;
                            recent.push(&buf[..n]);
                            unreported = true;
                        }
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
            drain(&mut rx, ctx, &mut recent, &mut buf).await;
        }

        match end {
            End::Cancelled => Err(ToolError::Cancelled),
            End::TimedOut => Err(ToolError::Failed(format!(
                "[timed out after {}s; process group killed]",
                timeout.as_secs()
            ))),
            End::Exited(Err(e)) => Err(ToolError::Failed(format!("failed waiting for shell: {e}"))),
            End::Exited(Ok(status)) if !status.success() => {
                Err(ToolError::Failed(exit_trailer(status)))
            }
            End::Exited(Ok(_)) if recent.0.is_empty() => Ok("(no output)".into()),
            // Everything was already written to `ctx.output`.
            End::Exited(Ok(_)) => Ok(String::new()),
        }
    }
}

enum End {
    Exited(std::io::Result<ExitStatus>),
    TimedOut,
    Cancelled,
}

/// Collect what is still buffered in the pipe, stopping at EOF or after
/// `DRAIN_IDLE` without data (a background child may hold the pipe open).
async fn drain(rx: &mut OutputPipe, ctx: &ToolContext, recent: &mut Recent, buf: &mut [u8]) {
    while let Ok(Ok(n)) = tokio::time::timeout(DRAIN_IDLE, rx.read(buf)).await {
        if n == 0 {
            break;
        }
        ctx.output.write(&buf[..n]).await;
        recent.push(&buf[..n]);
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

#[cfg(unix)]
use unix::*;
#[cfg(windows)]
use windows::*;

#[cfg(unix)]
mod unix {
    use std::fs::File;
    use std::os::fd::OwnedFd;
    use std::os::unix::process::ExitStatusExt;
    use std::process::ExitStatus;

    use tokio::io::AsyncReadExt;
    use tokio::net::unix::pipe::Receiver;
    use tokio::process::Command;

    pub(super) const SHELL_DESCRIPTION: &str = "/bin/sh -c";

    /// The shell, leading its own process group so it can be killed whole.
    pub(super) fn shell_command(command: &str) -> Command {
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c").arg(command).process_group(0);
        cmd
    }

    /// Async read side of the combined stdout/stderr pipe.
    pub(super) struct OutputPipe(Receiver);

    impl OutputPipe {
        pub(super) fn new(reader: std::io::PipeReader) -> std::io::Result<Self> {
            Receiver::from_file(File::from(OwnedFd::from(reader))).map(Self)
        }

        /// Cancel-safe: no data is lost if the future is dropped.
        pub(super) async fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.0.read(buf).await
        }
    }

    pub(super) fn exit_trailer(status: ExitStatus) -> String {
        match (status.code(), status.signal()) {
            (Some(code), _) => format!("[exit code {code}]"),
            (None, Some(sig)) => format!("[killed by signal {sig}]"),
            _ => "[exited abnormally]".into(),
        }
    }

    pub(super) fn kill_group(pgid: u32) {
        // SAFETY: plain syscall; the group was created by `process_group(0)` so
        // `pgid` is the shell's pid, which is still unreaped (hence not reused).
        unsafe {
            libc::kill(-(pgid as libc::pid_t), libc::SIGKILL);
        }
    }
}

#[cfg(windows)]
mod windows {
    use std::io::Read;
    use std::process::ExitStatus;

    use tokio::process::Command;
    use tokio::sync::mpsc;

    pub(super) const SHELL_DESCRIPTION: &str = "powershell.exe -NoProfile -NonInteractive -Command";

    /// Keeps the shell (and `taskkill`) from opening a console window.
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    pub(super) fn shell_command(command: &str) -> Command {
        let mut cmd = Command::new("powershell.exe");
        cmd.args([
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
        ])
        .arg(command)
        .creation_flags(CREATE_NO_WINDOW);
        cmd
    }

    /// Read side of the combined pipe. Anonymous pipes cannot be polled on
    /// Windows, so a plain thread reads them and forwards chunks.
    pub(super) struct OutputPipe {
        rx: mpsc::Receiver<Vec<u8>>,
        pending: Vec<u8>,
        offset: usize,
    }

    impl OutputPipe {
        pub(super) fn new(mut reader: std::io::PipeReader) -> std::io::Result<Self> {
            let (tx, rx) = mpsc::channel::<Vec<u8>>(16);
            // A thread, not `spawn_blocking`: a background child holding the
            // pipe open must not keep the runtime from shutting down.
            std::thread::Builder::new()
                .name("mot-bash-reader".into())
                .spawn(move || {
                    let mut buf = vec![0u8; 16 * 1024];
                    loop {
                        match reader.read(&mut buf) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                if tx.blocking_send(buf[..n].to_vec()).is_err() {
                                    break;
                                }
                            }
                        }
                    }
                })?;
            Ok(Self {
                rx,
                pending: Vec::new(),
                offset: 0,
            })
        }

        /// Cancel-safe: `recv` is, and leftovers stay in `pending`.
        pub(super) async fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.offset >= self.pending.len() {
                match self.rx.recv().await {
                    Some(chunk) => {
                        self.pending = chunk;
                        self.offset = 0;
                    }
                    None => return Ok(0),
                }
            }
            let n = buf.len().min(self.pending.len() - self.offset);
            buf[..n].copy_from_slice(&self.pending[self.offset..self.offset + n]);
            self.offset += n;
            Ok(n)
        }
    }

    pub(super) fn exit_trailer(status: ExitStatus) -> String {
        match status.code() {
            Some(code) => format!("[exit code {code}]"),
            None => "[exited abnormally]".into(),
        }
    }

    /// Kill the shell and every process it started. The shell is unreaped
    /// while we hold its handle, so its pid is not reused.
    pub(super) fn kill_group(pid: u32) {
        use std::os::windows::process::CommandExt;
        let _ = std::process::Command::new("taskkill")
            .args(["/T", "/F", "/PID", &pid.to_string()])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .status();
    }
}

/// The latest output, for progress events.
#[derive(Default)]
struct Recent(Vec<u8>);

impl Recent {
    fn push(&mut self, data: &[u8]) {
        self.0.extend_from_slice(data);
        // Trim lazily so the cost stays amortized.
        if self.0.len() > 8 * PROGRESS_MAX_BYTES {
            self.0.drain(..self.0.len() - PROGRESS_MAX_BYTES);
        }
    }

    /// The last `PROGRESS_MAX_BYTES`, from a line start when something was cut.
    fn text(&self) -> String {
        let cut = self.0.len().saturating_sub(PROGRESS_MAX_BYTES);
        let recent = &self.0[cut..];
        let start = if cut == 0 {
            0
        } else {
            memchr::memchr(b'\n', recent).map_or(0, |nl| nl + 1)
        };
        String::from_utf8_lossy(&recent[start..]).into_owned()
    }
}
