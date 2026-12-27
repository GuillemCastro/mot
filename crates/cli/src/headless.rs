//! `mot --prompt`: run one prompt, stream the reply to stdout.
//!
//! The agent loop runs on the async runtime; events are consumed on a plain
//! thread so a slow or blocked stdout can never stall the runtime, and every
//! token is flushed the moment it arrives.

use std::collections::HashMap;
use std::io::{self, Write};
use std::sync::Arc;
use std::time::Instant;

use mot_core::{
    AgentConfig, AgentError, AgentEvent, AgentLoop, CancellationToken, Message, ModelRef,
    ProviderResolver, RuntimeSettings, SessionId, ThinkingLevel, ToolRegistry, Usage,
};
use tokio::sync::{RwLock, mpsc::UnboundedReceiver};

pub struct Options {
    pub prompt: String,
    pub model: ModelRef,
    pub max_parallel_tools: std::num::NonZeroUsize,
    pub thinking: ThinkingLevel,
    pub system: Option<String>,
    /// Project instructions, sent before the prompt.
    pub context: Option<Message>,
    pub compaction: Option<mot_core::CompactionConfig>,
    pub registry: ToolRegistry,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Ok,
    Cancelled,
    Failed,
}

struct Consumed<O, E> {
    out: O,
    err: E,
    /// Last byte written to `out` was not a newline.
    mid_line: bool,
    /// Writing to `out` failed (closed pipe), which cancelled the run.
    broken: bool,
}

/// Run `opts.prompt` to completion. Replies go to `out`; errors and the usage
/// summary go to `err`.
pub async fn run<O, E>(
    providers: Arc<dyn ProviderResolver>,
    opts: Options,
    cancel: CancellationToken,
    out: O,
    err: E,
) -> Status
where
    O: Write + Send + 'static,
    E: Write + Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let consumer = {
        let cancel = cancel.clone();
        std::thread::spawn(move || consume(rx, out, err, &cancel))
    };

    let mut config = AgentConfig::new();
    config.max_parallel_tools = opts.max_parallel_tools;
    config.spill_dir = crate::tools::spill_dir();
    config.system = opts.system;
    config.compaction = opts.compaction;
    let mut settings = RuntimeSettings::new(opts.model);
    settings.thinking = opts.thinking;
    // A headless run is not persisted, but its requests still share one cache key.
    let agent = AgentLoop::new(
        SessionId::new(),
        providers,
        Arc::new(RwLock::new(opts.registry)),
        tx,
        config,
        settings,
    );
    let mut history: Vec<Message> = opts.context.into_iter().collect();
    history.push(Message::user(opts.prompt));
    let result = agent.run(&mut history, &cancel).await;
    // Dropping the loop drops the last sender, which ends the consumer.
    drop(agent);

    let mut c = match consumer.join() {
        Ok(c) => c,
        Err(panic) => std::panic::resume_unwind(panic),
    };
    match &result {
        // The run may have finished or stopped as cancelled by now. Either way
        // the reply was not delivered; exit quietly.
        _ if c.broken => Status::Failed,
        Ok(summary) => {
            if c.mid_line {
                let _ = c.out.write_all(b"\n");
                let _ = c.out.flush();
            }
            let _ = writeln!(c.err, "{}", format_usage(&summary.usage));
            Status::Ok
        }
        Err(AgentError::Cancelled) => Status::Cancelled,
        Err(_) => Status::Failed, // already reported via AgentEvent::Error
    }
}

fn consume<O: Write, E: Write>(
    mut rx: UnboundedReceiver<AgentEvent>,
    mut out: O,
    mut err: E,
    cancel: &CancellationToken,
) -> Consumed<O, E> {
    let mut mid_line = false;
    // A `[thinking]` line on stderr is still open.
    let mut thinking = false;
    let mut broken = false;
    let mut started = HashMap::new();
    while let Some(event) = rx.blocking_recv() {
        // Status and error lines go to stderr; first end any partial reply
        // line on stdout so the two streams don't interleave mid-line.
        let break_line = |out: &mut O, mid_line: &mut bool| {
            if *mid_line {
                let _ = write_flush(out, b"\n");
                *mid_line = false;
            }
        };
        if thinking && !matches!(event, AgentEvent::ThinkingDelta(_)) {
            let _ = write_flush(&mut err, b"\n");
            thinking = false;
        }
        match event {
            AgentEvent::ThinkingDelta(s) if !broken => {
                if !thinking {
                    break_line(&mut out, &mut mid_line);
                    let _ = write_flush(&mut err, b"[thinking] ");
                    thinking = true;
                }
                let _ = write_flush(&mut err, s.as_bytes());
            }
            AgentEvent::TokenDelta(s) if !broken => {
                if write_flush(&mut out, s.as_bytes()).is_err() {
                    broken = true;
                    cancel.cancel();
                } else if let Some(last) = s.as_bytes().last() {
                    mid_line = *last != b'\n';
                }
            }
            AgentEvent::ToolCallStarted { id, name, input } if !broken => {
                break_line(&mut out, &mut mid_line);
                let label = format!("[{name}] {}", describe_call(&name, &input));
                let _ = writeln!(err, "{label}");
                started.insert(id, (label, Instant::now()));
            }
            AgentEvent::ToolCallFinished {
                id,
                output,
                is_error,
            } if !broken => {
                let (label, took) = started
                    .remove(&id)
                    .map(|(label, t)| (label, format!(" ({})", format_duration(t.elapsed()))))
                    .unwrap_or((id, String::new()));
                if is_error {
                    let first = output.lines().next().unwrap_or("");
                    let _ = writeln!(err, "{label} -> error: {}{took}", truncate(first, 120));
                } else {
                    let _ = writeln!(err, "{label} -> ok{took}");
                }
            }
            AgentEvent::Retrying {
                reason,
                delay,
                attempt,
                max_attempts,
            } if !broken => {
                break_line(&mut out, &mut mid_line);
                let _ = writeln!(
                    err,
                    "mot: {reason}, retrying in {} ({attempt}/{max_attempts})",
                    format_duration(delay)
                );
            }
            AgentEvent::Error(message) if !broken => {
                break_line(&mut out, &mut mid_line);
                let _ = writeln!(err, "mot: error: {message}");
            }
            _ => {}
        }
    }
    if thinking {
        let _ = write_flush(&mut err, b"\n");
    }
    Consumed {
        out,
        err,
        mid_line,
        broken,
    }
}

fn write_flush<W: Write>(w: &mut W, bytes: &[u8]) -> io::Result<()> {
    w.write_all(bytes)?;
    w.flush()
}

/// One-line summary of a tool call's most telling argument.
fn describe_call(name: &str, input: &serde_json::Value) -> String {
    let text = |key: &str| input.get(key).and_then(|v| v.as_str());
    let summary = match name {
        "read" | "edit" | "write" => text("path").map(str::to_string),
        "grep" | "glob" => text("pattern").map(|p| {
            let mut s = p.to_string();
            if let Some(path) = text("path") {
                s.push_str(&format!(" in {path}"));
            }
            if let Some(glob) = text("glob") {
                s.push_str(&format!(" ({glob})"));
            }
            s
        }),
        "bash" => text("command").map(|c| c.lines().next().unwrap_or("").to_string()),
        "web_search" => text("query").map(str::to_string),
        "web_fetch" => text("url").map(str::to_string),
        _ => None,
    };
    truncate(&summary.unwrap_or_else(|| input.to_string()), 100)
}

/// At most `max` characters, ending in `…` when cut.
fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max - 1).collect();
    out.push('…');
    out
}

fn format_duration(d: std::time::Duration) -> String {
    if d.as_millis() >= 1000 {
        format!("{:.1}s", d.as_secs_f64())
    } else {
        format!("{}ms", d.as_millis())
    }
}

fn format_usage(u: &Usage) -> String {
    let mut s = format!("tokens: {} in, {} out", u.input_tokens, u.output_tokens);
    if u.cache_read_tokens > 0 || u.cache_write_tokens > 0 {
        s.push_str(&format!(
            " (cache: {} read, {} written)",
            u.cache_read_tokens, u.cache_write_tokens
        ));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::testing::Fixed as Resolver;
    use async_trait::async_trait;
    use mot_core::{ChatRequest, ChunkStream, Provider, ProviderError, StopReason, StreamChunk};
    use std::sync::{Arc, Mutex};

    /// Writer whose contents stay inspectable after being moved into the consumer thread.
    #[derive(Clone, Default)]
    struct Shared(Arc<Mutex<Vec<u8>>>);

    impl Write for Shared {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Shared {
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
        }
    }

    struct ClosedPipe;

    impl Write for ClosedPipe {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    struct Fixed(Option<Vec<StreamChunk>>);

    #[async_trait]
    impl Provider for Fixed {
        fn name(&self) -> &str {
            "fixed"
        }
        async fn stream(&self, _: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
            let chunks = self
                .0
                .clone()
                .ok_or_else(|| ProviderError::Request("no network".into()))?;
            Ok(Box::pin(futures_util::stream::iter(
                chunks.into_iter().map(Ok),
            )))
        }
    }

    fn opts() -> Options {
        Options {
            prompt: "hi".into(),
            model: ModelRef::new("test", "m"),
            max_parallel_tools: mot_core::DEFAULT_MAX_PARALLEL_TOOLS,
            thinking: ThinkingLevel::Off,
            system: None,
            context: None,
            compaction: None,
            registry: ToolRegistry::new(),
        }
    }

    fn reply(parts: &[&str]) -> Vec<StreamChunk> {
        let mut v: Vec<StreamChunk> = parts
            .iter()
            .map(|p| StreamChunk::TextDelta((*p).into()))
            .collect();
        v.push(StreamChunk::Usage(Usage {
            input_tokens: 12,
            output_tokens: 4,
            cache_read_tokens: 7,
            cache_write_tokens: 0,
        }));
        v.push(StreamChunk::StopReason(StopReason::EndTurn));
        v
    }

    /// Records the messages of every request.
    struct Recording(Mutex<Vec<Vec<Message>>>);

    #[async_trait]
    impl Provider for Recording {
        fn name(&self) -> &str {
            "recording"
        }
        async fn stream(&self, req: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
            self.0.lock().unwrap().push(req.messages.to_vec());
            Ok(Box::pin(futures_util::stream::iter(
                reply(&["ok"]).into_iter().map(Ok),
            )))
        }
    }

    #[tokio::test]
    async fn project_context_precedes_the_prompt() {
        let provider = Arc::new(Recording(Mutex::default()));
        let mut o = opts();
        o.context = Some(Message::project_context("rules"));
        let status = run(
            Resolver::only("test", provider.clone()),
            o,
            CancellationToken::new(),
            Shared::default(),
            Shared::default(),
        )
        .await;
        assert_eq!(status, Status::Ok);
        let seen = provider.0.lock().unwrap();
        assert_eq!(seen[0].len(), 2);
        assert!(seen[0][0].is_project_context());
        assert_eq!(seen[0][1].text_content(), "hi");
    }

    #[tokio::test]
    async fn streams_text_to_stdout_and_usage_to_stderr() {
        let (out, err) = (Shared::default(), Shared::default());
        let status = run(
            Resolver::only(
                "test",
                Arc::new(Fixed(Some(reply(&["Hello", ", ", "world"])))),
            ),
            opts(),
            CancellationToken::new(),
            out.clone(),
            err.clone(),
        )
        .await;

        assert_eq!(status, Status::Ok);
        // Trailing newline added so the shell prompt starts on its own line.
        assert_eq!(out.text(), "Hello, world\n");
        assert_eq!(
            err.text(),
            "tokens: 12 in, 4 out (cache: 7 read, 0 written)\n"
        );
    }

    #[tokio::test]
    async fn no_extra_newline_when_reply_already_ends_with_one() {
        let out = Shared::default();
        run(
            Resolver::only("test", Arc::new(Fixed(Some(reply(&["done\n"]))))),
            opts(),
            CancellationToken::new(),
            out.clone(),
            Shared::default(),
        )
        .await;
        assert_eq!(out.text(), "done\n");
    }

    #[tokio::test]
    async fn provider_failure_goes_to_stderr_with_nothing_on_stdout() {
        let (out, err) = (Shared::default(), Shared::default());
        let status = run(
            Resolver::only("test", Arc::new(Fixed(None))),
            opts(),
            CancellationToken::new(),
            out.clone(),
            err.clone(),
        )
        .await;

        assert_eq!(status, Status::Failed);
        assert_eq!(out.text(), "");
        assert_eq!(err.text(), "mot: error: request failed: no network\n");
    }

    #[tokio::test]
    async fn cancellation_reports_cancelled() {
        let cancel = CancellationToken::new();
        cancel.cancel();
        let status = run(
            Resolver::only("test", Arc::new(Fixed(Some(reply(&["never"]))))),
            opts(),
            cancel,
            Shared::default(),
            Shared::default(),
        )
        .await;
        assert_eq!(status, Status::Cancelled);
    }

    #[tokio::test]
    async fn closed_stdout_cancels_the_run_and_fails_quietly() {
        let err = Shared::default();
        let cancel = CancellationToken::new();
        let status = run(
            Resolver::only("test", Arc::new(Fixed(Some(reply(&["a", "b"]))))),
            opts(),
            cancel.clone(),
            ClosedPipe,
            err.clone(),
        )
        .await;
        assert_eq!(status, Status::Failed);
        assert!(cancel.is_cancelled());
        assert_eq!(err.text(), "", "no noise after the reader went away");
    }

    /// Sends one token, then stalls until the run is cancelled.
    struct Stalling;

    #[async_trait]
    impl Provider for Stalling {
        fn name(&self) -> &str {
            "stalling"
        }
        async fn stream(&self, _: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
            use futures_util::{StreamExt, stream};
            let first = stream::iter([Ok(StreamChunk::TextDelta("a".into()))]);
            Ok(Box::pin(first.chain(stream::pending())))
        }
    }

    #[tokio::test]
    async fn closed_stdout_fails_even_when_the_agent_stops_as_cancelled() {
        let err = Shared::default();
        let status = run(
            Resolver::only("test", Arc::new(Stalling)),
            opts(),
            CancellationToken::new(),
            ClosedPipe,
            err.clone(),
        )
        .await;
        assert_eq!(status, Status::Failed);
        assert_eq!(err.text(), "");
    }

    #[test]
    fn error_after_partial_line_starts_on_a_fresh_line() {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        tx.send(AgentEvent::TokenDelta("partial".into())).unwrap();
        tx.send(AgentEvent::Error("boom".into())).unwrap();
        drop(tx);
        let (out, err) = (Shared::default(), Shared::default());
        let c = consume(rx, out.clone(), err.clone(), &CancellationToken::new());
        assert_eq!(out.text(), "partial\n");
        assert_eq!(err.text(), "mot: error: boom\n");
        assert!(!c.mid_line);
    }

    #[test]
    fn thinking_streams_to_stderr_on_its_own_line() {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        tx.send(AgentEvent::ThinkingDelta(String::new())).unwrap();
        tx.send(AgentEvent::ThinkingDelta("hmm ".into())).unwrap();
        tx.send(AgentEvent::ThinkingDelta("ok".into())).unwrap();
        tx.send(AgentEvent::TokenDelta("answer".into())).unwrap();
        drop(tx);
        let (out, err) = (Shared::default(), Shared::default());
        consume(rx, out.clone(), err.clone(), &CancellationToken::new());
        assert_eq!(out.text(), "answer");
        assert_eq!(err.text(), "[thinking] hmm ok\n");
    }

    /// Strip the volatile `(12ms)` timing so lines can be compared.
    fn untimed(s: &str) -> String {
        s.lines()
            .map(|l| match l.rfind(" (") {
                Some(i) if l.ends_with("ms)") || l.ends_with("s)") => l[..i].to_string(),
                _ => l.to_string(),
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn tool_events_print_status_lines_to_stderr_and_leave_stdout_alone() {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        tx.send(AgentEvent::TokenDelta("Searching".into())).unwrap();
        tx.send(AgentEvent::ToolCallStarted {
            id: "a".into(),
            name: "grep".into(),
            input: serde_json::json!({"pattern": "ToolRegistry", "path": "crates"}),
        })
        .unwrap();
        tx.send(AgentEvent::ToolCallStarted {
            id: "b".into(),
            name: "read".into(),
            input: serde_json::json!({"path": "crates/core/src/lib.rs"}),
        })
        .unwrap();
        tx.send(AgentEvent::ToolCallFinished {
            id: "b".into(),
            output: "Edit rejected\nsecond line".into(),
            is_error: true,
        })
        .unwrap();
        tx.send(AgentEvent::ToolCallFinished {
            id: "a".into(),
            output: "x".into(),
            is_error: false,
        })
        .unwrap();
        tx.send(AgentEvent::TokenDelta("Found it.\n".into()))
            .unwrap();
        drop(tx);
        let (out, err) = (Shared::default(), Shared::default());
        let c = consume(rx, out.clone(), err.clone(), &CancellationToken::new());

        // Text streams unbroken except for the line break before the first status line.
        assert_eq!(out.text(), "Searching\nFound it.\n");
        assert!(!c.mid_line);
        assert_eq!(
            untimed(&err.text()),
            "[grep] ToolRegistry in crates\n[read] crates/core/src/lib.rs\n[read] crates/core/src/lib.rs -> error: Edit rejected\n[grep] ToolRegistry in crates -> ok"
        );
    }

    #[test]
    fn tool_calls_are_described_by_their_most_telling_argument() {
        use serde_json::json;
        let d = |name, input| describe_call(name, &input);
        assert_eq!(d("read", json!({"path": "a.rs"})), "a.rs");
        assert_eq!(
            d("edit", json!({"path": "a.rs", "start_anchor": "1:abcd"})),
            "a.rs"
        );
        assert_eq!(d("write", json!({"path": "n.rs", "content": "x"})), "n.rs");
        assert_eq!(d("grep", json!({"pattern": "foo"})), "foo");
        assert_eq!(
            d(
                "grep",
                json!({"pattern": "foo", "path": "src", "glob": "*.rs"})
            ),
            "foo in src (*.rs)"
        );
        assert_eq!(
            d("glob", json!({"pattern": "**/*.rs", "path": "crates"})),
            "**/*.rs in crates"
        );
        assert_eq!(
            d("bash", json!({"command": "cargo test\nsecond"})),
            "cargo test"
        );
        assert_eq!(
            d("web_search", json!({"query": "latest rust version"})),
            "latest rust version"
        );
        assert_eq!(
            d("web_fetch", json!({"url": "https://blog.rust-lang.org/"})),
            "https://blog.rust-lang.org/"
        );
        assert_eq!(
            d("bash", json!({"command": "x".repeat(300)}))
                .chars()
                .count(),
            100
        );
        // Unknown tools (e.g. MCP) fall back to their compact arguments.
        assert_eq!(d("mcp__fs__stat", json!({"p": 1})), r#"{"p":1}"#);
    }

    #[test]
    fn durations_are_compact() {
        use std::time::Duration;
        assert_eq!(format_duration(Duration::from_micros(400)), "0ms");
        assert_eq!(format_duration(Duration::from_millis(12)), "12ms");
        assert_eq!(format_duration(Duration::from_millis(1500)), "1.5s");
    }

    /// Replays one scripted response per request, recording what it was sent.
    struct Script {
        turns: Mutex<std::collections::VecDeque<Vec<StreamChunk>>>,
        seen: Mutex<Vec<Vec<mot_core::Message>>>,
    }

    #[async_trait]
    impl Provider for Script {
        fn name(&self) -> &str {
            "script"
        }
        async fn stream(&self, req: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
            self.seen.lock().unwrap().push(req.messages.to_vec());
            let chunks = self
                .turns
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| ProviderError::Request("script exhausted".into()))?;
            Ok(Box::pin(futures_util::stream::iter(
                chunks.into_iter().map(Ok),
            )))
        }
    }

    #[tokio::test]
    async fn runs_real_coding_tools_end_to_end() {
        // cwd during tests is this crate's directory, which has a Cargo.toml.
        let turn1 = vec![
            StreamChunk::TextDelta("Looking.".into()),
            StreamChunk::ToolUseStart {
                index: 0,
                id: "t1".into(),
                name: "read".into(),
            },
            StreamChunk::ToolUseDelta {
                index: 0,
                partial_json: r#"{"path":"Cargo.toml","limit":2}"#.into(),
            },
            StreamChunk::ToolUseEnd { index: 0 },
            StreamChunk::StopReason(StopReason::ToolUse),
        ];
        let turn2 = vec![StreamChunk::TextDelta("Done.".into())];
        let provider = Arc::new(Script {
            turns: Mutex::new([turn1, turn2].into()),
            seen: Mutex::default(),
        });
        let mut registry = ToolRegistry::new();
        mot_tools_coding::register_coding_tools(&mut registry);
        let mut o = opts();
        o.registry = registry;
        let (out, err) = (Shared::default(), Shared::default());

        let status = run(
            Resolver::only("test", provider.clone()),
            o,
            CancellationToken::new(),
            out.clone(),
            err.clone(),
        )
        .await;

        assert_eq!(status, Status::Ok);
        assert_eq!(out.text(), "Looking.\nDone.\n");
        let stderr = untimed(&err.text());
        assert!(
            stderr.starts_with("[read] Cargo.toml\n[read] Cargo.toml -> ok\n"),
            "{stderr}"
        );

        // The model's second request carried the real tool output: anchored lines.
        let seen = provider.seen.lock().unwrap();
        let last = seen[1].last().unwrap();
        match &last.content[0] {
            mot_core::ContentBlock::ToolResult {
                output, is_error, ..
            } => {
                assert!(!is_error);
                let first = output.lines().next().unwrap();
                assert!(
                    first.starts_with("1:") && first.ends_with(" | [package]"),
                    "{output}"
                );
            }
            other => panic!("expected a tool result, got {other:?}"),
        }
    }

    #[test]
    fn usage_line_omits_cache_when_unused() {
        let u = Usage {
            input_tokens: 1,
            output_tokens: 2,
            ..Default::default()
        };
        assert_eq!(format_usage(&u), "tokens: 1 in, 2 out");
    }
}
