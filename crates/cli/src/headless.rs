//! `mot --prompt`: run one prompt, stream the reply to stdout.
//!
//! The agent loop runs on the async runtime; events are consumed on a plain
//! thread so a slow or blocked stdout can never stall the runtime, and every
//! token is flushed the moment it arrives.

use std::io::{self, Write};
use std::sync::Arc;

use mot_core::{
    AgentConfig, AgentError, AgentEvent, AgentLoop, CancellationToken, Message, Provider,
    ToolRegistry, Usage,
};
use tokio::sync::{RwLock, mpsc::UnboundedReceiver};

pub struct Options {
    pub prompt: String,
    pub model: String,
    pub max_turns: u32,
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
}

/// Run `opts.prompt` to completion. Replies go to `out`; errors and the usage
/// summary go to `err`.
pub async fn run<O, E>(
    provider: Arc<dyn Provider>,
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

    let mut config = AgentConfig::new(opts.model);
    config.max_turns = opts.max_turns;
    let agent = AgentLoop::new(
        provider,
        Arc::new(RwLock::new(ToolRegistry::new())),
        tx,
        config,
    );
    let mut history = vec![Message::user(opts.prompt)];
    let result = agent.run(&mut history, &cancel).await;
    // Dropping the loop drops the last sender, which ends the consumer.
    drop(agent);

    let mut c = match consumer.join() {
        Ok(c) => c,
        Err(panic) => std::panic::resume_unwind(panic),
    };
    // A failed write to stdout (closed pipe) cancels the run; exit quietly.
    let broken_pipe = cancel.is_cancelled() && !matches!(result, Err(AgentError::Cancelled));
    match &result {
        _ if broken_pipe => Status::Failed,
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
    let mut broken = false;
    while let Some(event) = rx.blocking_recv() {
        match event {
            AgentEvent::TokenDelta(s) if !broken => {
                if write_flush(&mut out, s.as_bytes()).is_err() {
                    broken = true;
                    cancel.cancel();
                } else if let Some(last) = s.as_bytes().last() {
                    mid_line = *last != b'\n';
                }
            }
            AgentEvent::Error(message) if !broken => {
                if mid_line {
                    let _ = write_flush(&mut out, b"\n");
                    mid_line = false;
                }
                let _ = writeln!(err, "mot: error: {message}");
            }
            // Thinking and tool events are not shown headlessly; approval
            // requests are denied by dropping their responder.
            _ => {}
        }
    }
    Consumed { out, err, mid_line }
}

fn write_flush<W: Write>(w: &mut W, bytes: &[u8]) -> io::Result<()> {
    w.write_all(bytes)?;
    w.flush()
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
    use async_trait::async_trait;
    use mot_core::{ChatRequest, ChunkStream, ProviderError, StopReason, StreamChunk};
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
            model: "m".into(),
            max_turns: 5,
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

    #[tokio::test]
    async fn streams_text_to_stdout_and_usage_to_stderr() {
        let (out, err) = (Shared::default(), Shared::default());
        let status = run(
            Arc::new(Fixed(Some(reply(&["Hello", ", ", "world"])))),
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
            Arc::new(Fixed(Some(reply(&["done\n"])))),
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
            Arc::new(Fixed(None)),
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
            Arc::new(Fixed(Some(reply(&["never"])))),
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
            Arc::new(Fixed(Some(reply(&["a", "b"])))),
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
    fn usage_line_omits_cache_when_unused() {
        let u = Usage {
            input_tokens: 1,
            output_tokens: 2,
            ..Default::default()
        };
        assert_eq!(format_usage(&u), "tokens: 1 in, 2 out");
    }
}
