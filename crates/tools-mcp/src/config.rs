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
//!
//! Remote servers use `url` instead of `command`:
//!
//! ```toml
//! [servers.linear]
//! url = "https://mcp.linear.app/mcp"
//! transport = "http"                # optional: "http" (Streamable HTTP) or "sse" (legacy)
//! headers = { X-Team = "core" }     # optional, sent on every request
//!
//! [servers.linear.oauth]            # optional, for servers that need no dynamic registration
//! client_id = "..."
//! client_secret_env = "LINEAR_SECRET"   # confidential clients only
//! scope = "read write"
//! callback_port = 8976              # fixed port for the local redirect server
//! ```
//!
//! Without `transport`, Streamable HTTP is tried first and the legacy SSE
//! transport is the fallback. A server answering `401` is authorized with
//! OAuth 2.1 (discovery, dynamic client registration and PKCE) in the user's
//! browser: `/mcp` → `a`, or `mot mcp login <server>`. The tokens live in the
//! OS keyring. With `auth`, the secret is sent as a bearer token instead.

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
    /// Local server: the program to run (stdio transport).
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    pub cwd: Option<PathBuf>,
    /// Remote server: the MCP endpoint (Streamable HTTP or legacy SSE).
    pub url: Option<String>,
    pub transport: Option<Transport>,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    pub oauth: Option<OAuthConfig>,
    #[serde(default = "yes")]
    pub enabled: bool,
    pub auth: Option<AuthConfig>,
    pub startup_timeout_secs: Option<u64>,
    pub tool_timeout_secs: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthConfig {
    /// Environment variable the server reads its secret from (for remote
    /// servers the secret is sent as a bearer token).
    pub env: String,
}

/// How a remote server is spoken to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Transport {
    /// Streamable HTTP: one endpoint, replies as JSON or an SSE stream.
    Http,
    /// Legacy HTTP+SSE: a long-lived event stream plus a POST endpoint.
    Sse,
}

/// Overrides for the OAuth flow of a remote server.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OAuthConfig {
    /// A pre-registered client; without it the client registers itself.
    pub client_id: Option<String>,
    /// Environment variable holding the client secret, for confidential clients.
    pub client_secret_env: Option<String>,
    /// Space-separated scopes to request; default: what the server advertises.
    pub scope: Option<String>,
    /// Port of the local redirect server (`http://localhost:<port>/callback`);
    /// default: any free port.
    pub callback_port: Option<u16>,
}

fn yes() -> bool {
    true
}

impl ServerConfig {
    fn validate(&self) -> Result<(), String> {
        match (&self.command, &self.url) {
            (Some(_), Some(_)) => return Err("set either command or url, not both".into()),
            (None, None) => return Err("set command (local) or url (remote)".into()),
            (Some(command), None) => {
                if command.trim().is_empty() {
                    return Err("command is empty".into());
                }
                let remote_only = [
                    ("transport", self.transport.is_some()),
                    ("headers", !self.headers.is_empty()),
                    ("oauth", self.oauth.is_some()),
                ];
                if let Some((field, _)) = remote_only.iter().find(|(_, set)| *set) {
                    return Err(format!("{field} only applies to servers with a url"));
                }
            }
            (None, Some(url)) => {
                let parsed = reqwest::Url::parse(url).map_err(|e| format!("bad url: {e}"))?;
                if !matches!(parsed.scheme(), "http" | "https") || parsed.host().is_none() {
                    return Err("url must be http:// or https://".into());
                }
                let local_only = [
                    ("args", !self.args.is_empty()),
                    ("env", !self.env.is_empty()),
                    ("cwd", self.cwd.is_some()),
                ];
                if let Some((field, _)) = local_only.iter().find(|(_, set)| *set) {
                    return Err(format!("{field} only applies to servers with a command"));
                }
                for name in self.headers.keys() {
                    if reqwest::header::HeaderName::from_bytes(name.as_bytes()).is_err() {
                        return Err(format!("invalid header name {name:?}"));
                    }
                }
            }
        }
        Ok(())
    }

    /// What `/mcp` shows for the server: the command line, or the URL without
    /// credentials, query or fragment.
    pub fn display(&self) -> String {
        if let Some(url) = &self.url {
            return match reqwest::Url::parse(url) {
                Ok(mut u) => {
                    let _ = u.set_username("");
                    let _ = u.set_password(None);
                    u.set_query(None);
                    u.set_fragment(None);
                    u.into()
                }
                Err(_) => String::new(),
            };
        }
        self.command
            .iter()
            .chain(&self.args)
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(" ")
    }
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
            server
                .validate()
                .map_err(|e| ConfigError::Invalid(format!("server {name:?}: {e}")))?;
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
    fn parses_remote_servers() {
        let c = McpConfig::parse(
            r#"
            [servers.a]
            url = "https://user:pw@example.com/mcp?key=1"
            transport = "sse"
            headers = { X-Team = "core" }
            oauth = { client_id = "id", callback_port = 8976 }
            "#,
        )
        .unwrap();
        let a = &c.servers["a"];
        assert_eq!(a.transport, Some(Transport::Sse));
        assert_eq!(a.oauth.as_ref().unwrap().callback_port, Some(8976));
        assert_eq!(a.display(), "https://example.com/mcp");
    }

    #[test]
    fn rejects_ambiguous_or_misplaced_transport_settings() {
        for bad in [
            "[servers.a]\ncommand = \"x\"\nurl = \"https://e.com\"",
            "[servers.a]\ncommand = \"x\"\ntransport = \"http\"",
            "[servers.a]\ncommand = \"x\"\nheaders = { A = \"b\" }",
            "[servers.a]\nurl = \"https://e.com\"\nargs = [\"x\"]",
            "[servers.a]\nurl = \"ftp://e.com\"",
            "[servers.a]\nurl = \"not a url\"",
            "[servers.a]\nurl = \"https://e.com\"\ntransport = \"ws\"",
            "[servers.a]\nurl = \"https://e.com\"\nheaders = { \"a b\" = \"c\" }",
        ] {
            assert!(McpConfig::parse(bad).is_err(), "{bad}");
        }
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
