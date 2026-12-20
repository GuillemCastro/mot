//! Adapter exposing one remote MCP tool as a `mot_core::Tool`.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use mot_core::{Access, Resource, Tool, ToolContext, ToolError, ToolOutput, ToolSpec};
use serde_json::{Value, json};

use crate::client::{Client, McpError, RemoteTool};

/// Providers accept `[A-Za-z0-9_-]{1,64}` tool names.
const MAX_NAME: usize = 64;

/// `mcp__<server>__<tool>`, sanitized and capped to 64 characters.
pub fn tool_name(server: &str, tool: &str) -> String {
    let clean: String = tool
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let mut name = format!("mcp__{server}__{clean}");
    name.truncate(MAX_NAME);
    name
}

pub(crate) struct McpTool {
    name: String,
    server: String,
    remote: RemoteTool,
    client: Arc<Client>,
    timeout: Duration,
}

impl McpTool {
    pub(crate) fn new(
        server: &str,
        remote: RemoteTool,
        client: Arc<Client>,
        timeout: Duration,
    ) -> Self {
        Self {
            name: tool_name(server, &remote.name),
            server: server.to_string(),
            remote,
            client,
            timeout,
        }
    }
}

#[async_trait]
impl Tool for McpTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name.clone(),
            description: self.remote.description.clone().unwrap_or_default(),
            input_schema: self
                .remote
                .input_schema
                .clone()
                .unwrap_or_else(|| json!({"type": "object"})),
        }
    }

    /// The server is the resource. Tools marked read-only share it, and any
    /// other call runs alone on it, in model order.
    async fn access(&self, _: &Value, _: &ToolContext) -> Result<Vec<Access>, ToolError> {
        let server = Resource::new(["mcp", self.server.as_str()]);
        let read_only = self
            .remote
            .annotations
            .as_ref()
            .is_some_and(|a| a.read_only);
        Ok(vec![if read_only {
            Access::Read(server)
        } else {
            Access::Write(server)
        }])
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> Result<String, ToolError> {
        self.execute_rich(input, ctx).await.map(|o| o.text)
    }

    async fn execute_rich(&self, input: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let arguments = if input.is_null() { json!({}) } else { input };
        match self
            .client
            .call_tool(&self.remote.name, arguments, self.timeout, &ctx.cancel)
            .await
        {
            Ok(out) if out.is_error => Err(ToolError::Failed(out.text)),
            Ok(out) => Ok(ToolOutput {
                text: out.text,
                images: out.images,
            }),
            Err(McpError::Cancelled) => Err(ToolError::Cancelled),
            Err(e) => Err(ToolError::Failed(e.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_prefixed_sanitized_and_capped() {
        assert_eq!(tool_name("gh", "create.issue"), "mcp__gh__create_issue");
        assert_eq!(tool_name("gh", &"x".repeat(100)).len(), 64);
    }
}
