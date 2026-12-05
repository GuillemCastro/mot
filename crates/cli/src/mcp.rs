//! Wiring for MCP servers: `mcp.toml`, the keyring-backed secret store and
//! the state file remembering which servers the user enabled or disabled.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use mot_providers::{OsKeyring, SecretBackend};
use mot_tools_mcp::{McpConfig, McpManager, SecretStore};

use crate::config::{data_dir, mcp_config_path};

/// Secrets live in the OS keyring under the account `mcp:<server>`; they are
/// kept out of the provider credential index on purpose.
struct KeyringSecrets(Arc<dyn SecretBackend>);

fn account(server: &str) -> String {
    format!("mcp:{server}")
}

impl SecretStore for KeyringSecrets {
    fn get(&self, server: &str) -> Result<Option<String>, String> {
        self.0.get(&account(server)).map_err(|e| e.to_string())
    }

    fn set(&self, server: &str, secret: &str) -> Result<(), String> {
        self.0
            .set(&account(server), secret)
            .map_err(|e| e.to_string())
    }
}

/// Load `mcp.toml` (a missing file means no servers).
pub fn load() -> Result<Arc<McpManager>> {
    let config = match mcp_config_path() {
        Some(path) => McpConfig::load(&path)?,
        None => McpConfig::default(),
    };
    let state: Option<PathBuf> = data_dir().map(|d| d.join("mcp-state.json"));
    Ok(McpManager::new(
        config,
        Arc::new(KeyringSecrets(Arc::new(OsKeyring))),
        state,
    ))
}
