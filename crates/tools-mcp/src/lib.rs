//! `mot-tools-mcp`: MCP client (stdio transport); remote tools are exposed as
//! `mot_core::Tool` adapters named `mcp__<server>__<tool>`.
//!
//! [`McpManager`] owns the configured servers (`mcp.toml`), connects them in
//! the background and registers/unregisters their tools in a shared
//! `ToolRegistry` as servers are enabled, disabled or re-authenticated.

mod client;
mod config;
mod manager;
mod tool;

pub use client::{CallOutput, Client, McpError, RemoteTool, SpawnSpec};
pub use config::{AuthConfig, ConfigError, McpConfig, ServerConfig};
pub use manager::{McpManager, SecretStore, ServerInfo, ServerStatus};
pub use tool::tool_name;
