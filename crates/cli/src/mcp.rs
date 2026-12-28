//! Wiring for MCP servers: `mcp.toml`, the keyring-backed secret store and
//! the state file remembering which servers the user enabled or disabled.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Result, bail};
use mot_core::ToolRegistry;
use mot_providers::{OsKeyring, SecretBackend};
use mot_tools_mcp::{McpConfig, McpManager, SecretStore, ServerInfo, ServerStatus};

use crate::browser;
use crate::config::mcp_config_path;
use crate::paths::data_dir;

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
        Arc::new(browser::open),
    ))
}

/// `mot mcp login <server>`: sign in to a remote server in the browser. The
/// URL is always printed in full, for browsers that cannot be opened from here;
/// when the redirect cannot reach this machine, the redirected URL can be
/// pasted on stdin instead.
pub async fn login(mcp: &Arc<McpManager>, server: &str) -> Result<()> {
    mcp.authorize(server).await.map_err(anyhow::Error::msg)?;
    for info in mcp.list().await {
        if let (true, ServerStatus::Authorizing { url }) = (info.name == server, info.status) {
            eprintln!(
                "Signing in to {server}. Your browser should open on its own; if it does not, \
                 open this link:\n\n{url}\n\n\
                 Waiting for you to approve access in the browser. If the sign-in does not \
                 finish by itself, paste the URL you were redirected to and press Enter."
            );
        }
    }
    // A plain thread: a blocking read on stdin must not hold the runtime open.
    let (lines_tx, mut lines) = tokio::sync::mpsc::unbounded_channel();
    std::thread::spawn(move || {
        for line in std::io::stdin().lines().map_while(Result::ok) {
            if lines_tx.send(line).is_err() {
                break;
            }
        }
    });
    let settled = mcp.wait_settled(server);
    tokio::pin!(settled);
    let status = loop {
        tokio::select! {
            status = &mut settled => break status,
            Some(line) = lines.recv() => {
                if line.trim().is_empty() {
                    continue;
                }
                if let Err(e) = mcp.submit_redirect(server, &line).await {
                    eprintln!("{e}");
                }
            }
        }
    };
    match status {
        Some(ServerStatus::Connected) => {
            let tools = mcp
                .list()
                .await
                .iter()
                .find(|i| i.name == server)
                .map_or(0, |i| i.tools);
            println!("Signed in to {server}; {tools} tools available.");
            Ok(())
        }
        Some(ServerStatus::Failed(e)) => bail!("sign-in to {server} failed: {e}"),
        other => bail!("sign-in to {server} did not complete ({other:?})"),
    }
}

/// `mot mcp list`: connect every enabled server and report how it went.
pub async fn list(mcp: &Arc<McpManager>, out: &mut impl Write) -> Result<()> {
    mcp.start(Arc::new(tokio::sync::RwLock::new(ToolRegistry::new())));
    mcp.wait_ready().await;
    let infos = mcp.list().await;
    mcp.shutdown().await;
    render_list(&infos, out)?;
    Ok(())
}

fn render_list(infos: &[ServerInfo], out: &mut impl Write) -> std::io::Result<()> {
    if infos.is_empty() {
        return writeln!(out, "No MCP servers configured (add them to mcp.toml).");
    }
    let status = |i: &ServerInfo| match &i.status {
        ServerStatus::Connected => "connected",
        ServerStatus::Disabled => "disabled",
        ServerStatus::Connecting => "connecting",
        ServerStatus::Authorizing { .. } => "signing in",
        ServerStatus::NeedsAuth if i.oauth => "needs sign-in",
        ServerStatus::NeedsAuth => "needs secret",
        ServerStatus::Failed(_) => "failed",
    };
    let width =
        |f: &dyn Fn(&ServerInfo) -> usize, min: usize| infos.iter().map(f).fold(min, usize::max);
    let (name_w, status_w) = (width(&|i| i.name.len(), 4), width(&|i| status(i).len(), 6));
    writeln!(
        out,
        "{:name_w$}  {:status_w$}  {:>5}  TARGET",
        "NAME", "STATUS", "TOOLS"
    )?;
    for i in infos {
        let tools = if i.status == ServerStatus::Connected {
            i.tools.to_string()
        } else {
            "-".to_string()
        };
        writeln!(
            out,
            "{:name_w$}  {:status_w$}  {tools:>5}  {}",
            i.name,
            status(i),
            i.command
        )?;
    }
    for i in infos {
        match (&i.status, &i.auth_env) {
            (ServerStatus::Failed(e), _) => {
                let reason = e.lines().next().unwrap_or("");
                writeln!(out, "\n{}: {reason}", i.name)?;
            }
            (ServerStatus::NeedsAuth, _) if i.oauth => {
                writeln!(out, "\n{0}: run `mot mcp login {0}`", i.name)?;
            }
            (ServerStatus::NeedsAuth, Some(env)) => {
                writeln!(out, "\n{}: set ${env}, or store it with /mcp → a", i.name)?;
            }
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(name: &str, status: ServerStatus, oauth: bool, env: Option<&str>) -> ServerInfo {
        ServerInfo {
            name: name.into(),
            status,
            tools: 3,
            command: format!("{name}-target"),
            auth_env: env.map(Into::into),
            oauth,
        }
    }

    fn render(infos: &[ServerInfo]) -> String {
        let mut out = Vec::new();
        render_list(infos, &mut out).unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn lists_status_tools_and_what_to_do_about_each_problem() {
        let out = render(&[
            info("fs", ServerStatus::Connected, false, None),
            info("old", ServerStatus::Disabled, false, None),
            info("linear", ServerStatus::NeedsAuth, true, None),
            info("gh", ServerStatus::NeedsAuth, false, Some("GH_TOKEN")),
            info(
                "bad",
                ServerStatus::Failed("boom\nsecond line".into()),
                false,
                None,
            ),
        ]);
        let rows: Vec<&str> = out.lines().collect();
        assert_eq!(
            rows[0].split_whitespace().collect::<Vec<_>>(),
            ["NAME", "STATUS", "TOOLS", "TARGET"]
        );
        assert_eq!(
            rows[1].split_whitespace().collect::<Vec<_>>(),
            ["fs", "connected", "3", "fs-target"]
        );
        assert_eq!(
            rows[2].split_whitespace().collect::<Vec<_>>(),
            ["old", "disabled", "-", "old-target"]
        );
        assert!(rows[3].contains("needs sign-in") && rows[4].contains("needs secret"));
        assert!(rows[5].contains("failed"));
        assert!(out.contains("linear: run `mot mcp login linear`"), "{out}");
        assert!(out.contains("gh: set $GH_TOKEN"), "{out}");
        assert!(
            out.contains("bad: boom\n") && !out.contains("second line"),
            "{out}"
        );
    }

    #[test]
    fn says_so_when_nothing_is_configured() {
        assert!(render(&[]).contains("No MCP servers configured"));
    }
}
