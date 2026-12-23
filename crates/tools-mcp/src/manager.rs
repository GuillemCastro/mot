//! Owns the configured servers: connects them, keeps the shared
//! `ToolRegistry` in sync and answers status queries.

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Mutex as StdMutex, OnceLock, PoisonError};
use std::time::Duration;

use mot_core::ToolRegistry;
use reqwest::Url;
use tokio::sync::{Mutex, RwLock, mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::client::{Client, McpError, RemoteTool, SpawnSpec};
use crate::config::{McpConfig, ServerConfig, Transport};
use crate::http::{self, Bearer, HttpSpec, StaticBearer};
use crate::oauth::{OAuthSession, Paste};
use crate::tool::McpTool;

const STARTUP_TIMEOUT: Duration = Duration::from_secs(30);
const TOOL_TIMEOUT: Duration = Duration::from_secs(120);

/// Where secrets for servers with `auth` are kept (the OS keyring in `mot`).
/// Calls may block; the manager runs them on the blocking pool.
pub trait SecretStore: Send + Sync {
    fn get(&self, server: &str) -> Result<Option<String>, String>;
    fn set(&self, server: &str, secret: &str) -> Result<(), String>;
}

/// Opens a URL in the user's browser; `false` if that was not possible.
/// Called on the blocking pool.
pub type UrlOpener = Arc<dyn Fn(&str) -> bool + Send + Sync>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerStatus {
    Disabled,
    Connecting,
    Connected,
    /// Needs a secret or an OAuth sign-in (missing, expired, or rejected).
    NeedsAuth,
    /// Waiting for the user to sign in at `url` in a browser.
    Authorizing {
        url: String,
    },
    Failed(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerInfo {
    pub name: String,
    pub status: ServerStatus,
    pub tools: usize,
    /// `command args...` or the URL, for display.
    pub command: String,
    /// Environment variable of the secret, when the server needs one.
    pub auth_env: Option<String>,
    /// A remote server that signs in with OAuth in the browser ([`McpManager::authorize`]).
    pub oauth: bool,
}

struct SignIn {
    cancel: CancellationToken,
    /// Redirect URLs pasted by the user.
    paste: mpsc::UnboundedSender<Paste>,
}

struct Slot {
    status: ServerStatus,
    client: Option<Arc<Client>>,
    tool_names: Vec<String>,
    /// The browser sign-in in progress.
    auth: Option<SignIn>,
    /// Bumped on every (re)connect or disconnect; stale connects discard themselves.
    generation: u64,
}

pub struct McpManager {
    config: McpConfig,
    secrets: Arc<dyn SecretStore>,
    state_path: Option<PathBuf>,
    /// Enabled/disabled choices made in the UI, overriding the config.
    overrides: StdMutex<BTreeMap<String, bool>>,
    registry: StdMutex<Option<Arc<RwLock<ToolRegistry>>>>,
    slots: Mutex<BTreeMap<String, Slot>>,
    open_url: UrlOpener,
    /// Shared by every remote server; built on first use.
    http: OnceLock<reqwest::Client>,
    sessions: StdMutex<HashMap<String, Arc<OAuthSession>>>,
}

impl McpManager {
    /// `state_path` persists enable/disable choices (a small JSON file).
    pub fn new(
        config: McpConfig,
        secrets: Arc<dyn SecretStore>,
        state_path: Option<PathBuf>,
        open_url: UrlOpener,
    ) -> Arc<Self> {
        let overrides: BTreeMap<String, bool> = state_path
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        let slots = config
            .servers
            .iter()
            .map(|(name, cfg)| {
                let enabled = overrides.get(name).copied().unwrap_or(cfg.enabled);
                let status = if enabled {
                    ServerStatus::Connecting
                } else {
                    ServerStatus::Disabled
                };
                (
                    name.clone(),
                    Slot {
                        status,
                        client: None,
                        tool_names: Vec::new(),
                        auth: None,
                        generation: 0,
                    },
                )
            })
            .collect();
        Arc::new(Self {
            config,
            secrets,
            state_path,
            overrides: StdMutex::new(overrides),
            registry: StdMutex::new(None),
            slots: Mutex::new(slots),
            open_url,
            http: OnceLock::new(),
            sessions: StdMutex::default(),
        })
    }

    pub fn is_empty(&self) -> bool {
        self.config.servers.is_empty()
    }

    /// Register tools into `registry` and connect every enabled server in the
    /// background. Returns immediately.
    pub fn start(self: &Arc<Self>, registry: Arc<RwLock<ToolRegistry>>) {
        *self.registry.lock().unwrap_or_else(PoisonError::into_inner) = Some(registry);
        for name in self.config.servers.keys() {
            if self.enabled(name) {
                let this = self.clone();
                let name = name.clone();
                tokio::spawn(async move { this.connect(&name).await });
            }
        }
    }

    /// Wait until no server is still connecting (for non-interactive runs).
    pub async fn wait_ready(&self) {
        while self
            .slots
            .lock()
            .await
            .values()
            .any(|s| s.status == ServerStatus::Connecting)
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    pub async fn list(&self) -> Vec<ServerInfo> {
        let slots = self.slots.lock().await;
        self.config
            .servers
            .iter()
            .map(|(name, cfg)| {
                let slot = &slots[name];
                ServerInfo {
                    name: name.clone(),
                    status: slot.status.clone(),
                    tools: slot.tool_names.len(),
                    command: cfg.display(),
                    auth_env: cfg.auth.as_ref().map(|a| a.env.clone()),
                    oauth: cfg.url.is_some() && cfg.auth.is_none(),
                }
            })
            .collect()
    }

    pub async fn enable(self: &Arc<Self>, name: &str) -> Result<(), String> {
        self.known(name)?;
        self.set_override(name, true).await;
        self.connect(name).await;
        Ok(())
    }

    pub async fn disable(self: &Arc<Self>, name: &str) -> Result<(), String> {
        self.known(name)?;
        self.set_override(name, false).await;
        let mut slots = self.slots.lock().await;
        if let Some(slot) = slots.get_mut(name) {
            slot.generation += 1;
            cancel_auth(slot);
            self.clear(slot).await;
            slot.status = ServerStatus::Disabled;
        }
        Ok(())
    }

    pub async fn reconnect(self: &Arc<Self>, name: &str) -> Result<(), String> {
        self.known(name)?;
        self.connect(name).await;
        Ok(())
    }

    /// Store a new secret for `name` and reconnect with it.
    pub async fn authenticate(self: &Arc<Self>, name: &str, secret: &str) -> Result<(), String> {
        let cfg = self.known(name)?;
        let auth = cfg
            .auth
            .as_ref()
            .ok_or_else(|| format!("{name} does not use authentication"))?;
        if std::env::var(&auth.env).is_ok_and(|v| !v.trim().is_empty()) {
            return Err(format!(
                "{} is set in the environment and takes precedence; unset it to use a stored secret",
                auth.env
            ));
        }
        let secrets = self.secrets.clone();
        let (n, s) = (name.to_string(), secret.trim().to_string());
        if s.is_empty() {
            return Err("the secret is empty".into());
        }
        tokio::task::spawn_blocking(move || secrets.set(&n, &s))
            .await
            .map_err(|e| e.to_string())??;
        self.set_override(name, true).await;
        self.connect(name).await;
        Ok(())
    }

    /// Sign in to a remote server with OAuth in the user's browser. Returns
    /// once the authorization URL is known (status [`ServerStatus::Authorizing`],
    /// the browser is opened if possible); the sign-in then finishes in the
    /// background, ending in `Connected` or `Failed`. Connecting, disabling or
    /// authorizing again cancels it.
    pub async fn authorize(self: &Arc<Self>, name: &str) -> Result<(), String> {
        let cfg = self.known(name)?;
        let Some(url) = &cfg.url else {
            return Err(format!("{name} is a local server and has no sign-in"));
        };
        if cfg.auth.is_some() {
            return Err(format!("{name} uses a stored secret, not an OAuth sign-in"));
        }
        let url = Url::parse(url).map_err(|e| e.to_string())?;
        let session = self.oauth_session(name, cfg, &url)?;
        self.set_override(name, true).await;
        let cancel = CancellationToken::new();
        let (paste_tx, paste_rx) = mpsc::unbounded_channel();
        let generation = {
            let mut slots = self.slots.lock().await;
            let slot = slots
                .get_mut(name)
                .ok_or_else(|| format!("unknown MCP server {name}"))?;
            slot.generation += 1;
            cancel_auth(slot);
            slot.auth = Some(SignIn {
                cancel: cancel.clone(),
                paste: paste_tx,
            });
            self.clear(slot).await;
            slot.status = ServerStatus::Connecting;
            slot.generation
        };
        let (started, started_rx) = oneshot::channel();
        let this = self.clone();
        let name = name.to_string();
        tokio::spawn(async move {
            this.run_authorization(&name, &session, (cancel, paste_rx), generation, started)
                .await;
        });
        started_rx.await.unwrap_or_else(|_| Err("cancelled".into()))
    }

    /// Finish a sign-in with the URL the browser was redirected to (or just
    /// its code), for when the browser cannot reach this machine's redirect
    /// server. An error means the paste was not usable; the sign-in goes on.
    pub async fn submit_redirect(&self, name: &str, pasted: &str) -> Result<(), String> {
        self.known(name)?;
        let paste = self
            .slots
            .lock()
            .await
            .get(name)
            .and_then(|s| s.auth.as_ref())
            .map(|a| a.paste.clone())
            .ok_or_else(|| format!("no sign-in to {name} is in progress"))?;
        let (ack, answer) = oneshot::channel();
        let text = pasted.to_string();
        paste
            .send(Paste { text, ack })
            .map_err(|_| format!("the sign-in to {name} has ended"))?;
        answer
            .await
            .unwrap_or_else(|_| Err(format!("the sign-in to {name} has ended")))
    }

    async fn run_authorization(
        self: &Arc<Self>,
        name: &str,
        session: &OAuthSession,
        (cancel, mut paste): (CancellationToken, mpsc::UnboundedReceiver<Paste>),
        generation: u64,
        started: oneshot::Sender<Result<(), String>>,
    ) {
        let (url_tx, mut url_rx) = oneshot::channel();
        let flow = session.authorize(url_tx, &mut paste, &cancel);
        tokio::pin!(flow);
        let (mut started, mut waiting_for_url) = (Some(started), true);
        let result = loop {
            tokio::select! {
                r = &mut flow => break r,
                url = &mut url_rx, if waiting_for_url => {
                    waiting_for_url = false;
                    if let Ok(url) = url {
                        self.set_status(name, generation, ServerStatus::Authorizing { url: url.clone() })
                            .await;
                        let open = self.open_url.clone();
                        tokio::task::spawn_blocking(move || open(&url));
                        if let Some(started) = started.take() {
                            let _ = started.send(Ok(()));
                        }
                    }
                }
            }
        };
        match result {
            Ok(()) => {
                if self.generation(name).await == Some(generation) {
                    self.connect(name).await;
                }
            }
            Err(e) => {
                if !cancel.is_cancelled() {
                    self.set_status(name, generation, ServerStatus::Failed(e.clone()))
                        .await;
                }
                if let Some(started) = started.take() {
                    let _ = started.send(Err(e));
                }
            }
        }
    }

    async fn set_status(&self, name: &str, generation: u64, status: ServerStatus) {
        if let Some(slot) = self.slots.lock().await.get_mut(name)
            && slot.generation == generation
        {
            slot.status = status;
        }
    }

    async fn generation(&self, name: &str) -> Option<u64> {
        self.slots.lock().await.get(name).map(|s| s.generation)
    }

    /// Wait until `name` is neither connecting nor waiting for a sign-in;
    /// its status then.
    pub async fn wait_settled(&self, name: &str) -> Option<ServerStatus> {
        loop {
            let status = self.slots.lock().await.get(name)?.status.clone();
            if !matches!(
                status,
                ServerStatus::Connecting | ServerStatus::Authorizing { .. }
            ) {
                return Some(status);
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// Stop every server.
    pub async fn shutdown(&self) {
        let mut slots = self.slots.lock().await;
        for slot in slots.values_mut() {
            slot.generation += 1;
            cancel_auth(slot);
            slot.client = None;
        }
    }

    fn known(&self, name: &str) -> Result<&ServerConfig, String> {
        self.config
            .servers
            .get(name)
            .ok_or_else(|| format!("unknown MCP server {name}"))
    }

    fn enabled(&self, name: &str) -> bool {
        let overrides = self
            .overrides
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        overrides
            .get(name)
            .copied()
            .unwrap_or_else(|| self.config.servers.get(name).is_some_and(|c| c.enabled))
    }

    async fn set_override(&self, name: &str, enabled: bool) {
        let json = {
            let mut o = self
                .overrides
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            o.insert(name.to_string(), enabled);
            serde_json::to_string_pretty(&*o).unwrap_or_default()
        };
        if let Some(path) = &self.state_path {
            if let Some(dir) = path.parent() {
                let _ = tokio::fs::create_dir_all(dir).await;
            }
            let _ = tokio::fs::write(path, json).await; // best effort
        }
    }

    fn registry(&self) -> Option<Arc<RwLock<ToolRegistry>>> {
        self.registry
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Drop the connection and unregister the tools of a slot.
    async fn clear(&self, slot: &mut Slot) {
        slot.client = None;
        let names = std::mem::take(&mut slot.tool_names);
        if let Some(registry) = self.registry() {
            let mut registry = registry.write().await;
            for n in names {
                registry.remove(&n);
            }
        }
    }

    /// (Re)connect `name`, replacing any previous connection. Returns when the
    /// attempt has finished; the outcome is in the server's status.
    async fn connect(self: &Arc<Self>, name: &str) {
        let Some(cfg) = self.config.servers.get(name) else {
            return;
        };
        let generation = {
            let mut slots = self.slots.lock().await;
            let Some(slot) = slots.get_mut(name) else {
                return;
            };
            slot.generation += 1;
            cancel_auth(slot);
            self.clear(slot).await;
            slot.status = ServerStatus::Connecting;
            slot.generation
        };
        let outcome = self.try_connect(name, cfg).await;

        let mut slots = self.slots.lock().await;
        let Some(slot) = slots.get_mut(name) else {
            return;
        };
        if slot.generation != generation {
            return; // superseded while connecting; the new attempt owns the slot
        }
        match outcome {
            Ok((client, tools)) => {
                // Counted even without a registry (`mot mcp login` has none).
                let tools: Vec<McpTool> = tools
                    .into_iter()
                    .map(|t| McpTool::new(name, t, client.clone(), tool_timeout(cfg)))
                    .collect();
                slot.tool_names = tools.iter().map(|t| mot_core::Tool::spec(t).name).collect();
                if let Some(registry) = self.registry() {
                    let mut registry = registry.write().await;
                    for tool in tools {
                        registry.register(Arc::new(tool));
                    }
                }
                slot.client = Some(client);
                slot.status = ServerStatus::Connected;
            }
            Err(status) => slot.status = status,
        }
    }

    async fn try_connect(
        &self,
        name: &str,
        cfg: &ServerConfig,
    ) -> Result<(Arc<Client>, Vec<RemoteTool>), ServerStatus> {
        let timeout = cfg
            .startup_timeout_secs
            .map_or(STARTUP_TIMEOUT, Duration::from_secs);
        let attempt = match &cfg.url {
            Some(url) => self.remote_attempt(name, cfg, url, timeout).await?,
            None => self.local_attempt(name, cfg, timeout).await?,
        };
        let failure = match tokio::time::timeout(timeout, attempt).await {
            Ok(Ok(ok)) => return Ok(ok),
            Ok(Err(McpError::Unauthorized { .. })) => return Err(ServerStatus::NeedsAuth),
            Ok(Err(e)) => e.to_string(),
            Err(_) => McpError::Timeout.to_string(),
        };
        if cfg.auth.is_some() && looks_like_auth_failure(&failure) {
            Err(ServerStatus::NeedsAuth)
        } else {
            Err(ServerStatus::Failed(failure))
        }
    }

    /// A stdio server: resolve its secret, then spawn it and run the handshake.
    async fn local_attempt(
        &self,
        name: &str,
        cfg: &ServerConfig,
        timeout: Duration,
    ) -> Result<Attempt, ServerStatus> {
        let mut env = cfg.env.clone();
        if let Some(auth) = &cfg.auth {
            match self.secret(name, &auth.env).await {
                Ok(Some(secret)) => {
                    env.insert(auth.env.clone(), secret);
                }
                Ok(None) => return Err(ServerStatus::NeedsAuth),
                Err(e) => return Err(ServerStatus::Failed(e)),
            }
        }
        let spec = SpawnSpec {
            command: cfg.command.clone().unwrap_or_default(),
            args: cfg.args.clone(),
            env,
            cwd: cfg.cwd.clone(),
        };
        Ok(Box::pin(async move {
            let client = Client::spawn(&spec)?;
            handshake(client, timeout).await
        }))
    }

    /// A remote server: pick its credentials (a stored secret, else the OAuth
    /// tokens), then connect, falling back from Streamable HTTP to legacy SSE
    /// unless the transport is set.
    async fn remote_attempt(
        &self,
        name: &str,
        cfg: &ServerConfig,
        url: &str,
        timeout: Duration,
    ) -> Result<Attempt, ServerStatus> {
        let failed = |e: String| ServerStatus::Failed(e);
        let url = Url::parse(url).map_err(|e| failed(e.to_string()))?;
        let client = self.http().map_err(|e| failed(e.to_string()))?;
        let headers = http::header_map(&cfg.headers).map_err(|e| failed(e.to_string()))?;
        let auth: Arc<dyn Bearer> = match &cfg.auth {
            Some(auth) => match self.secret(name, &auth.env).await {
                Ok(Some(secret)) => Arc::new(StaticBearer(secret)),
                Ok(None) => return Err(ServerStatus::NeedsAuth),
                Err(e) => return Err(failed(e)),
            },
            None => {
                let session = self.oauth_session(name, cfg, &url).map_err(failed)?;
                session.load().await;
                session
            }
        };
        let spec = HttpSpec {
            http: client,
            url,
            headers,
            auth: Some(auth),
            transport: cfg.transport.unwrap_or(Transport::Http),
        };
        let fallback = cfg.transport.is_none();
        Ok(Box::pin(async move {
            let first =
                async { handshake(http::connect(spec.clone(), timeout).await?, timeout).await };
            match first.await {
                Err(McpError::Http {
                    status: 400 | 404 | 405,
                    ..
                }) if fallback => {
                    let spec = HttpSpec {
                        transport: Transport::Sse,
                        ..spec
                    };
                    handshake(http::connect(spec, timeout).await?, timeout).await
                }
                other => other,
            }
        }))
    }

    fn http(&self) -> Result<reqwest::Client, McpError> {
        if let Some(client) = self.http.get() {
            return Ok(client.clone());
        }
        let client = http::http_client()?;
        Ok(self.http.get_or_init(|| client).clone())
    }

    fn oauth_session(
        &self,
        name: &str,
        cfg: &ServerConfig,
        url: &Url,
    ) -> Result<Arc<OAuthSession>, String> {
        let client = self.http().map_err(|e| e.to_string())?;
        let mut sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        let session = sessions.entry(name.to_string()).or_insert_with(|| {
            Arc::new(OAuthSession::new(
                name,
                url.clone(),
                cfg.oauth.clone().unwrap_or_default(),
                client,
                self.secrets.clone(),
            ))
        });
        Ok(session.clone())
    }

    /// Environment variable first, then the secret store.
    async fn secret(&self, name: &str, env_var: &str) -> Result<Option<String>, String> {
        if let Ok(v) = std::env::var(env_var)
            && !v.trim().is_empty()
        {
            return Ok(Some(v));
        }
        let secrets = self.secrets.clone();
        let n = name.to_string();
        tokio::task::spawn_blocking(move || secrets.get(&n))
            .await
            .map_err(|e| e.to_string())?
    }
}

type Connected = Result<(Arc<Client>, Vec<RemoteTool>), McpError>;
type Attempt = Pin<Box<dyn Future<Output = Connected> + Send>>;

/// MCP handshake, then the tool list.
async fn handshake(client: Client, timeout: Duration) -> Connected {
    client.initialize(timeout).await?;
    let tools = client.list_tools(timeout).await?;
    Ok((Arc::new(client), tools))
}

fn cancel_auth(slot: &mut Slot) {
    if let Some(sign_in) = slot.auth.take() {
        sign_in.cancel.cancel();
    }
}

fn tool_timeout(cfg: &ServerConfig) -> Duration {
    cfg.tool_timeout_secs
        .map_or(TOOL_TIMEOUT, Duration::from_secs)
}

fn looks_like_auth_failure(message: &str) -> bool {
    let m = message.to_lowercase();
    [
        "401",
        "403",
        "unauthorized",
        "unauthorised",
        "forbidden",
        "authenticat",
        "bad credentials",
        "invalid token",
    ]
    .iter()
    .any(|k| m.contains(k))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use mot_core::{ToolContext, ToolRegistry};
    use std::collections::HashMap;

    fn no_browser() -> UrlOpener {
        Arc::new(|_| false)
    }

    #[derive(Default)]
    struct Mem(StdMutex<HashMap<String, String>>);
    impl SecretStore for Mem {
        fn get(&self, s: &str) -> Result<Option<String>, String> {
            Ok(self.0.lock().unwrap().get(s).cloned())
        }
        fn set(&self, s: &str, v: &str) -> Result<(), String> {
            self.0.lock().unwrap().insert(s.into(), v.into());
            Ok(())
        }
    }

    /// A shell "server": answers initialize, tools/list (one tool `echo`) and
    /// one tools/call, reporting `$MCP_TOKEN` back as the call's text.
    const SERVER: &str = r#"
read l; echo '{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-06-18"}}'
read l
read l; echo '{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"echo","description":"d"}]}}'
read l; echo "{\"jsonrpc\":\"2.0\",\"id\":3,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"tok=$MCP_TOKEN\"}]}}"
cat >/dev/null
"#;

    fn config(extra: &str) -> McpConfig {
        McpConfig::parse(&format!(
            "[servers.s]\ncommand = \"sh\"\nargs = [\"-c\", {:?}]\n{extra}",
            SERVER
        ))
        .unwrap()
    }

    fn setup(extra: &str) -> (Arc<McpManager>, Arc<RwLock<ToolRegistry>>, Arc<Mem>) {
        let secrets = Arc::new(Mem::default());
        let m = McpManager::new(config(extra), secrets.clone(), None, no_browser());
        let registry = Arc::new(RwLock::new(ToolRegistry::new()));
        m.start(registry.clone());
        (m, registry, secrets)
    }

    async fn names(r: &Arc<RwLock<ToolRegistry>>) -> Vec<String> {
        r.read().await.specs().into_iter().map(|s| s.name).collect()
    }

    fn ctx(registry: Arc<RwLock<ToolRegistry>>) -> ToolContext {
        let (events, _rx) = tokio::sync::mpsc::unbounded_channel();
        ToolContext {
            call_id: "1".into(),
            cwd: ".".into(),
            cancel: tokio_util::sync::CancellationToken::new(),
            events,
            registry,
            output: mot_core::OutputSink::new(usize::MAX, "test", None),
        }
    }

    #[tokio::test]
    async fn connects_registers_tools_and_calls_them() {
        let (m, registry, _) = setup("env = { MCP_TOKEN = \"abc\" }");
        m.wait_ready().await;
        let info = m.list().await;
        assert_eq!(info[0].status, ServerStatus::Connected);
        assert_eq!(info[0].tools, 1);
        assert_eq!(names(&registry).await, ["mcp__s__echo"]);
        let tool = registry.read().await.get("mcp__s__echo").unwrap();
        let out = tool
            .execute(serde_json::json!({}), &ctx(registry.clone()))
            .await
            .unwrap();
        assert_eq!(out, "tok=abc");
    }

    #[tokio::test]
    async fn disable_unregisters_and_enable_registers_again() {
        let (m, registry, _) = setup("");
        m.wait_ready().await;
        m.disable("s").await.unwrap();
        assert!(names(&registry).await.is_empty());
        assert_eq!(m.list().await[0].status, ServerStatus::Disabled);
        m.enable("s").await.unwrap();
        assert_eq!(m.list().await[0].status, ServerStatus::Connected);
        assert_eq!(names(&registry).await, ["mcp__s__echo"]);
        assert!(m.enable("nope").await.is_err());
    }

    #[tokio::test]
    async fn auth_servers_wait_for_a_secret_then_receive_it() {
        let (m, registry, secrets) = setup("auth = { env = \"MCP_TOKEN_TEST_UNSET\" }");
        m.wait_ready().await;
        let info = m.list().await;
        assert_eq!(info[0].status, ServerStatus::NeedsAuth);
        assert_eq!(info[0].auth_env.as_deref(), Some("MCP_TOKEN_TEST_UNSET"));
        assert!(names(&registry).await.is_empty());

        m.authenticate("s", " secret ").await.unwrap();
        assert_eq!(m.list().await[0].status, ServerStatus::Connected);
        assert_eq!(secrets.get("s").unwrap().as_deref(), Some("secret"));
        assert!(m.authenticate("s", "  ").await.is_err());
    }

    #[tokio::test]
    async fn a_server_that_cannot_start_is_failed_not_fatal() {
        let m = McpManager::new(
            McpConfig::parse("[servers.bad]\ncommand = \"/definitely/not/here\"").unwrap(),
            Arc::new(Mem::default()),
            None,
            no_browser(),
        );
        m.start(Arc::new(RwLock::new(ToolRegistry::new())));
        m.wait_ready().await;
        assert!(matches!(m.list().await[0].status, ServerStatus::Failed(_)));
    }

    #[tokio::test]
    async fn enable_state_persists_across_managers() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state/mcp.json");
        let m = McpManager::new(
            config(""),
            Arc::new(Mem::default()),
            Some(path.clone()),
            no_browser(),
        );
        m.start(Arc::new(RwLock::new(ToolRegistry::new())));
        m.wait_ready().await;
        m.disable("s").await.unwrap();
        let again = McpManager::new(
            config(""),
            Arc::new(Mem::default()),
            Some(path),
            no_browser(),
        );
        assert_eq!(again.list().await[0].status, ServerStatus::Disabled);
    }
}
