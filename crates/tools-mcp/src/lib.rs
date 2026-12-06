//! `mot-tools-mcp`: MCP client (stdio, Streamable HTTP and legacy SSE
//! transports, with OAuth for remote servers); remote tools are exposed as
//! `mot_core::Tool` adapters named `mcp__<server>__<tool>`.
//!
//! [`McpManager`] owns the configured servers (`mcp.toml`), connects them in
//! the background and registers/unregisters their tools in a shared
//! `ToolRegistry` as servers are enabled, disabled or re-authenticated.

mod client;
mod config;
mod http;
mod manager;
mod oauth;
mod tool;

#[cfg(test)]
mod remote_tests;

pub use client::{CallOutput, Client, McpError, RemoteTool, SpawnSpec};
pub use config::{AuthConfig, ConfigError, McpConfig, OAuthConfig, ServerConfig, Transport};
pub use manager::{McpManager, SecretStore, ServerInfo, ServerStatus, UrlOpener};
pub use tool::tool_name;
