//! Runs the tool calls of one response.

use std::sync::Arc;

use futures_util::future::{FutureExt, Shared, join_all};
use futures_util::{StreamExt, stream::FuturesUnordered};
use serde_json::Value;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use super::AgentLoop;
use super::turn::Call;
use crate::event::AgentEvent;
use crate::message::{ContentBlock, ImageData};
use crate::output::OutputSink;
use crate::tool::{Access, DEFAULT_MAX_OUTPUT_BYTES, Tool, ToolContext, ToolError};

struct ReadyCall {
    index: usize,
    call: Call,
    tool: Result<Option<Arc<dyn Tool>>, ToolError>,
    ctx: ToolContext,
    /// Dropped when the call ends, releasing calls that wait on it.
    finished: oneshot::Sender<()>,
}

impl AgentLoop {
    /// Run the calls of one response concurrently. A call waits for every
    /// earlier call whose declared access conflicts with its own, so
    /// conflicting calls keep model order. Waiting calls hold no execution slot.
    pub(super) async fn run_tools(
        &self,
        calls: Vec<Call>,
        cancel: &CancellationToken,
    ) -> (Vec<ContentBlock>, bool) {
        let pending = FuturesUnordered::new();
        // Access and completion signal of every call so far, in model order.
        let mut earlier: Vec<(Vec<Access>, Shared<oneshot::Receiver<()>>)> = Vec::new();
        for (index, call) in calls.into_iter().enumerate() {
            let sink = |limit| OutputSink::new(limit, &call.name, self.config.spill_dir.clone());
            let mut ctx = ToolContext {
                call_id: call.id.clone(),
                cwd: self.config.cwd.clone(),
                cancel: cancel.clone(),
                events: self.events.clone(),
                registry: self.registry.clone(),
                output: sink(DEFAULT_MAX_OUTPUT_BYTES),
            };
            let (tool, access) = tokio::select! {
                biased;
                _ = cancel.cancelled() => (Ok(None), Vec::new()),
                declared = async {
                    let Ok(input) = &call.input else { return (Ok(None), Vec::new()) };
                    let tool = self.registry.read().await.get(&call.name);
                    match &tool {
                        Some(t) => match t.access(input, &ctx).await {
                            Ok(access) => (Ok(tool), access),
                            Err(err) => (Err(err), Vec::new()),
                        },
                        None => (Ok(None), Vec::new()),
                    }
                } => declared,
            };
            if let Ok(Some(tool)) = &tool {
                ctx.output = sink(tool.max_output_bytes());
            }
            let deps: Vec<_> = earlier
                .iter()
                .filter(|(prev, _)| prev.iter().any(|p| access.iter().any(|a| a.conflicts(p))))
                .map(|(_, done)| done.clone())
                .collect();
            // Dropping the sender, when the call finishes or is dropped,
            // releases the calls that wait on it.
            let (finished, done) = oneshot::channel();
            earlier.push((access, done.shared()));
            pending.push(async move {
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => {}
                    _ = join_all(deps) => {}
                }
                ReadyCall {
                    index,
                    call,
                    tool,
                    ctx,
                    finished,
                }
            });
        }

        let mut results: Vec<_> = pending
            .map(|job: ReadyCall| async move {
                let ReadyCall {
                    index,
                    call,
                    tool,
                    ctx,
                    finished: _finished,
                } = job;
                self.run_call(index, call, tool, &ctx).await
            })
            .buffer_unordered(self.config.max_parallel_tools.get())
            .collect()
            .await;
        results.sort_unstable_by_key(|(index, _)| *index);
        (
            results.into_iter().map(|(_, block)| block).collect(),
            cancel.is_cancelled(),
        )
    }

    async fn run_call(
        &self,
        index: usize,
        call: Call,
        tool: Result<Option<Arc<dyn Tool>>, ToolError>,
        ctx: &ToolContext,
    ) -> (usize, ContentBlock) {
        let (output, images, is_error) = if ctx.cancel.is_cancelled() {
            ("cancelled".into(), Vec::new(), true)
        } else {
            self.emit(AgentEvent::ToolCallStarted {
                id: call.id.clone(),
                name: call.name.clone(),
                input: call.input.as_ref().cloned().unwrap_or(Value::Null),
            });
            let (output, images, is_error) = match tool {
                Ok(tool) => self.execute_call(&call, tool, ctx).await,
                Err(err) => (err.to_string(), Vec::new(), true),
            };
            let output = ctx.output.finish(&output).await;
            self.emit(AgentEvent::ToolCallFinished {
                id: call.id.clone(),
                output: output.clone(),
                is_error,
            });
            (output, images, is_error)
        };
        (
            index,
            ContentBlock::ToolResult {
                tool_use_id: call.id,
                output,
                is_error,
                images,
            },
        )
    }

    /// Never fails: every problem becomes an error result for the model.
    async fn execute_call(
        &self,
        call: &Call,
        tool: Option<Arc<dyn Tool>>,
        ctx: &ToolContext,
    ) -> (String, Vec<ImageData>, bool) {
        let input = match &call.input {
            Ok(v) => v.clone(),
            Err(e) => return (format!("invalid tool arguments: {e}"), Vec::new(), true),
        };
        let Some(tool) = tool else {
            return (format!("unknown tool: {}", call.name), Vec::new(), true);
        };
        tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => ("cancelled".to_string(), Vec::new(), true),
            r = tool.execute_rich(input, ctx) => match r {
                Ok(out) => (out.text, out.images, false),
                Err(e) => (e.to_string(), Vec::new(), true),
            },
        }
    }
}
