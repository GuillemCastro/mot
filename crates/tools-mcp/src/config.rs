//! `mcp.toml`:
//!
//! ```toml
//! [servers.github]
//! command = "npx"
//! args = ["-y", "@modelcontextprotocol/server-github"]
//! env = { LOG_LEVEL = "warn" }      # optional
//! cwd = "/some/dir"                 # optional
//! enabled = true                    # optional, default true
//! startup_timeout_secs = 30         # optional
//! tool_timeout_secs = 120           # optional
//!
//! [servers.github.auth]             # optional: the server needs a secret
//! env = "GITHUB_PERSONAL_ACCESS_TOKEN"
//! ```
//!
//! With `auth`, the secret is read from that environment variable if set,
//! else from the OS keyring (stored by `/mcp` → re-authenticate), and passed
//! to the server process under the same variable name.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::Deserialize;

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("invalid mcp config: {0}")]
    Invalid(String),
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpConfig {
    #[serde(default)]
    pub servers: BTreeMap<String, ServerConfig>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    pub cwd: Option<PathBuf>,
    #[serde(default = "yes")]
    pub enabled: bool,
    pub auth: Option<AuthConfig>,
    pub startup_timeout_secs: Option<u64>,
    pub tool_timeout_secs: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthConfig {
    /// Environment variable the server reads its secret from.
    pub env: String,
}

fn yes() -> bool {
    true
}

impl McpConfig {
    pub fn parse(text: &str) -> Result<Self, ConfigError> {
        let config: McpConfig =
            toml::from_str(text).map_err(|e| ConfigError::Invalid(e.to_string()))?;
        for (name, server) in &config.servers {
            let ok = !name.is_empty()
                && name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
                && !name.contains("__");
            if !ok {
                return Err(ConfigError::Invalid(format!(
                    "server name {name:?}: use letters, digits, '-' and single '_'"
                )));
            }
            if server.command.trim().is_empty() {
                return Err(ConfigError::Invalid(format!(
                    "server {name:?}: command is empty"
                )));
            }
        }
        Ok(config)
    }

    /// A missing file is an empty config.
    pub fn load(path: &std::path::Path) -> Result<Self, ConfigError> {
        match std::fs::read_to_string(path) {
            Ok(text) => Self::parse(&text).map_err(|ConfigError::Invalid(e)| {
                ConfigError::Invalid(format!("{}: {e}", path.display()))
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(ConfigError::Invalid(format!(
                "cannot read {}: {e}",
                path.display()
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_servers_with_defaults() {
        let c = McpConfig::parse(
            r#"
            [servers.fs]
            command = "npx"
            args = ["-y", "x"]
            [servers.gh]
            command = "gh-mcp"
            enabled = false
            auth = { env = "TOKEN" }
            "#,
        )
        .unwrap();
        assert!(c.servers["fs"].enabled);
        assert_eq!(c.servers["fs"].args, ["-y", "x"]);
        assert!(!c.servers["gh"].enabled);
        assert_eq!(c.servers["gh"].auth.as_ref().unwrap().env, "TOKEN");
    }

    #[test]
    fn rejects_typos_bad_names_and_empty_commands() {
        for bad in [
            "[servers.a]\ncommand = \"x\"\nargz = []",
            "[servers.\"a b\"]\ncommand = \"x\"",
            "[servers.a__b]\ncommand = \"x\"",
            "[servers.a]\ncommand = \" \"",
            "[servers.a]",
        ] {
            assert!(McpConfig::parse(bad).is_err(), "{bad}");
        }
        assert_eq!(McpConfig::parse("").unwrap(), McpConfig::default());
    }
}
