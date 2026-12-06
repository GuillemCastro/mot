//! OAuth 2.1 for remote MCP servers, following the MCP authorization spec:
//! protected-resource and authorization-server discovery (RFC 9728, RFC 8414,
//! OIDC), dynamic client registration (RFC 7591), the authorization-code flow
//! with PKCE and a loopback redirect (RFC 8252), resource indicators (RFC 8707)
//! and token refresh.
//!
//! [`OAuthSession`] is also the [`Bearer`] of the server's HTTP connection: it
//! hands out the stored access token and refreshes it before it expires. The
//! tokens (with the client registration) live in the [`SecretStore`] as JSON.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use reqwest::Url;
use reqwest::header::{ACCEPT, WWW_AUTHENTICATE};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Mutex, mpsc, oneshot};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use crate::config::OAuthConfig;
use crate::http::{Bearer, connect_err};
use crate::manager::SecretStore;

/// How long the user has to finish signing in.
const FLOW_TIMEOUT: Duration = Duration::from_secs(300);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Tokens this close to expiry are refreshed before use.
const EXPIRY_MARGIN: i64 = 60;

#[derive(Serialize, Deserialize, Clone)]
struct Stored {
    client_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    client_secret: Option<String>,
    /// Redirect URI a dynamically registered client was registered with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    redirect_uri: Option<String>,
    token_endpoint: String,
    access_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    refresh_token: Option<String>,
    /// Unix time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expires_at: Option<i64>,
}

impl Stored {
    /// From a token response; the refresh token is kept when not rotated.
    fn from_response(
        response: &Value,
        previous: Option<&Stored>,
        client_id: String,
        client_secret: Option<String>,
        redirect_uri: Option<String>,
        token_endpoint: String,
    ) -> Result<Self, String> {
        let access_token = response
            .get("access_token")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
            .ok_or("the token response has no access_token")?
            .to_string();
        let refresh_token = response
            .get("refresh_token")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| previous.and_then(|p| p.refresh_token.clone()));
        let expires_in = response.get("expires_in").and_then(|v| {
            v.as_i64()
                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        });
        Ok(Self {
            client_id,
            client_secret,
            redirect_uri,
            token_endpoint,
            access_token,
            refresh_token,
            expires_at: expires_in.map(|s| now().saturating_add(s)),
        })
    }

    fn expiring(&self) -> bool {
        self.expires_at
            .is_some_and(|t| t <= now().saturating_add(EXPIRY_MARGIN))
    }
}

fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

/// A redirect URL (or code) the user pasted because the browser could not
/// reach the local redirect server. `ack` tells them whether it was usable.
pub(crate) struct Paste {
    pub text: String,
    pub ack: oneshot::Sender<Result<(), String>>,
}

pub(crate) struct OAuthSession {
    name: String,
    url: Url,
    config: OAuthConfig,
    http: reqwest::Client,
    secrets: Arc<dyn SecretStore>,
    state: Mutex<Option<Stored>>,
}

/// What discovery found out about the server.
struct Discovery {
    /// The MCP server, as the `resource` parameter names it.
    resource: String,
    scope: Option<String>,
    authorization_endpoint: String,
    token_endpoint: String,
    registration_endpoint: Option<String>,
}

impl OAuthSession {
    pub(crate) fn new(
        name: &str,
        url: Url,
        config: OAuthConfig,
        http: reqwest::Client,
        secrets: Arc<dyn SecretStore>,
    ) -> Self {
        Self {
            name: name.to_string(),
            url,
            config,
            http,
            secrets,
            state: Mutex::new(None),
        }
    }

    fn key(&self) -> String {
        format!("oauth:{}", self.name)
    }

    /// Read the stored tokens.
    pub(crate) async fn load(&self) {
        let (secrets, key) = (self.secrets.clone(), self.key());
        let stored = tokio::task::spawn_blocking(move || secrets.get(&key))
            .await
            .ok()
            .and_then(Result::ok)
            .flatten()
            .and_then(|json| serde_json::from_str::<Stored>(&json).ok());
        *self.state.lock().await = stored;
    }

    async fn persist(&self, stored: &Stored) -> Result<(), String> {
        let json = serde_json::to_string(stored).map_err(|e| e.to_string())?;
        let (secrets, key) = (self.secrets.clone(), self.key());
        tokio::task::spawn_blocking(move || secrets.set(&key, &json))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("cannot store the tokens: {e}"))
    }

    /// Client id and secret to present to the token endpoint.
    fn client_credentials(&self, stored: &Stored) -> Result<(String, Option<String>), String> {
        match &self.config.client_id {
            Some(id) => Ok((id.clone(), self.configured_secret()?)),
            None => Ok((stored.client_id.clone(), stored.client_secret.clone())),
        }
    }

    fn configured_secret(&self) -> Result<Option<String>, String> {
        let Some(var) = &self.config.client_secret_env else {
            return Ok(None);
        };
        std::env::var(var)
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(Some)
            .ok_or_else(|| format!("{var} (oauth.client_secret_env) is not set"))
    }

    /// Exchange the refresh token for a new access token.
    async fn do_refresh(&self, state: &mut Option<Stored>) -> bool {
        let Some(stored) = state.clone() else {
            return false;
        };
        let Some(refresh_token) = stored.refresh_token.clone() else {
            return false;
        };
        let Ok((client_id, client_secret)) = self.client_credentials(&stored) else {
            return false;
        };
        let resource = resource_of(&self.url);
        let mut form = vec![
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh_token.as_str()),
            ("client_id", client_id.as_str()),
            ("resource", resource.as_str()),
        ];
        if let Some(secret) = &client_secret {
            form.push(("client_secret", secret));
        }
        let Ok(response) = self.token_request(&stored.token_endpoint, &form).await else {
            return false;
        };
        let Ok(renewed) = Stored::from_response(
            &response,
            Some(&stored),
            stored.client_id.clone(),
            stored.client_secret.clone(),
            stored.redirect_uri.clone(),
            stored.token_endpoint.clone(),
        ) else {
            return false;
        };
        let _ = self.persist(&renewed).await; // the session still works unsaved
        *state = Some(renewed);
        true
    }

    /// Run the browser flow: send the authorization URL on `urls` as soon as
    /// it is known, then wait for the redirect (at the local server, or
    /// pasted on `pasted`) and store the tokens.
    pub(crate) async fn authorize(
        &self,
        urls: oneshot::Sender<String>,
        pasted: &mut mpsc::UnboundedReceiver<Paste>,
        cancel: &CancellationToken,
    ) -> Result<(), String> {
        let challenge = self.probe().await;
        let discovery = self.discover(challenge.as_deref()).await?;
        let previous = self.state.lock().await.clone();

        let (listener, redirect_uri) = self.listen(previous.as_ref()).await?;
        let (client_id, client_secret, registered) = match &self.config.client_id {
            Some(id) => (id.clone(), self.configured_secret()?, None),
            None => match previous.as_ref().filter(|p| {
                p.redirect_uri.as_deref() == Some(redirect_uri.as_str())
                    && p.token_endpoint == discovery.token_endpoint
            }) {
                Some(p) => (
                    p.client_id.clone(),
                    p.client_secret.clone(),
                    p.redirect_uri.clone(),
                ),
                None => {
                    let endpoint = discovery.registration_endpoint.as_deref().ok_or(
                        "the server does not support dynamic client registration; \
                         set oauth.client_id in mcp.toml",
                    )?;
                    let (id, secret) = self.register(endpoint, &redirect_uri).await?;
                    (id, secret, Some(redirect_uri.clone()))
                }
            },
        };

        let verifier = random_token();
        let state = random_token();
        let mut auth_url = Url::parse(&discovery.authorization_endpoint)
            .map_err(|e| format!("bad authorization endpoint: {e}"))?;
        {
            let mut q = auth_url.query_pairs_mut();
            q.append_pair("response_type", "code")
                .append_pair("client_id", &client_id)
                .append_pair("redirect_uri", &redirect_uri)
                .append_pair("code_challenge", &challenge_for(&verifier))
                .append_pair("code_challenge_method", "S256")
                .append_pair("state", &state)
                .append_pair("resource", &discovery.resource);
            if let Some(scope) = &discovery.scope {
                q.append_pair("scope", scope);
            }
        }
        if urls.send(auth_url.into()).is_err() {
            return Err("cancelled".into());
        }

        let code = wait_for_redirect(listener, &state, pasted, cancel).await?;

        let mut form = vec![
            ("grant_type", "authorization_code"),
            ("code", code.as_str()),
            ("redirect_uri", redirect_uri.as_str()),
            ("client_id", client_id.as_str()),
            ("code_verifier", verifier.as_str()),
            ("resource", discovery.resource.as_str()),
        ];
        if let Some(secret) = &client_secret {
            form.push(("client_secret", secret));
        }
        let response = self.token_request(&discovery.token_endpoint, &form).await?;
        let stored = Stored::from_response(
            &response,
            None,
            client_id,
            client_secret.filter(|_| self.config.client_id.is_none()),
            registered,
            discovery.token_endpoint,
        )?;
        self.persist(&stored).await?;
        *self.state.lock().await = Some(stored);
        Ok(())
    }

    /// Bind the redirect server: the configured port, else the port a
    /// registered client was registered with (so the registration stays
    /// valid), else any free one.
    async fn listen(&self, previous: Option<&Stored>) -> Result<(TcpListener, String), String> {
        let remembered = previous
            .and_then(|p| p.redirect_uri.as_deref())
            .and_then(|u| Url::parse(u).ok()?.port());
        let listener = match (self.config.callback_port, remembered) {
            (Some(port), _) => TcpListener::bind(("127.0.0.1", port))
                .await
                .map_err(|e| format!("cannot listen on port {port} (oauth.callback_port): {e}"))?,
            (None, Some(port)) => match TcpListener::bind(("127.0.0.1", port)).await {
                Ok(l) => l,
                Err(_) => bind_any().await?,
            },
            (None, None) => bind_any().await?,
        };
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();
        Ok((listener, format!("http://localhost:{port}/callback")))
    }

    /// The `WWW-Authenticate` challenge of an unauthenticated request, if the
    /// server gives one.
    async fn probe(&self) -> Option<String> {
        let init = json!({
            "jsonrpc": "2.0", "id": 0, "method": "initialize",
            "params": {
                "protocolVersion": crate::client::PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "mot", "version": env!("CARGO_PKG_VERSION")},
            },
        });
        let post = self
            .http
            .post(self.url.clone())
            .header(ACCEPT, "application/json, text/event-stream")
            .header("content-type", "application/json")
            .timeout(REQUEST_TIMEOUT)
            .body(init.to_string());
        let get = self
            .http
            .get(self.url.clone())
            .header(ACCEPT, "text/event-stream")
            .timeout(REQUEST_TIMEOUT);
        for request in [post, get] {
            let Ok(resp) = request.send().await else {
                continue;
            };
            if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
                return resp
                    .headers()
                    .get(WWW_AUTHENTICATE)
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
            }
        }
        None
    }

    async fn discover(&self, challenge: Option<&str>) -> Result<Discovery, String> {
        let mut candidates: Vec<String> = challenge
            .and_then(|c| challenge_param(c, "resource_metadata"))
            .into_iter()
            .collect();
        candidates.extend(well_known(&self.url, "oauth-protected-resource"));
        let mut resource_meta = None;
        for url in &candidates {
            if let Some(meta) = self.get_json(url).await {
                resource_meta = Some(meta);
                break;
            }
        }

        let origin = origin_of(&self.url);
        let issuer = resource_meta
            .as_ref()
            .and_then(|m| {
                m.get("authorization_servers")?
                    .as_array()?
                    .first()?
                    .as_str()
            })
            .map(str::to_string)
            .unwrap_or_else(|| origin.clone());
        let issuer_url =
            Url::parse(&issuer).map_err(|e| format!("bad authorization server: {e}"))?;

        let mut meta = None;
        for url in authorization_server_metadata_urls(&issuer_url) {
            if let Some(found) = self.get_json(&url).await {
                meta = Some(found);
                break;
            }
        }
        let field = |m: &Value, k: &str| m.get(k).and_then(Value::as_str).map(str::to_string);
        let (authorization_endpoint, token_endpoint, registration_endpoint) = match &meta {
            Some(m) => {
                if let Some(methods) = m
                    .get("code_challenge_methods_supported")
                    .and_then(Value::as_array)
                    && !methods.iter().any(|v| v.as_str() == Some("S256"))
                {
                    return Err("the authorization server does not support PKCE (S256)".into());
                }
                (
                    field(m, "authorization_endpoint"),
                    field(m, "token_endpoint"),
                    field(m, "registration_endpoint"),
                )
            }
            // Servers predating metadata discovery use fixed paths on their origin.
            None if issuer.trim_end_matches('/') == origin => (
                Some(format!("{origin}/authorize")),
                Some(format!("{origin}/token")),
                Some(format!("{origin}/register")),
            ),
            None => {
                return Err(format!(
                    "cannot read the metadata of the authorization server {issuer}"
                ));
            }
        };
        let authorization_endpoint =
            authorization_endpoint.ok_or("the server metadata has no authorization_endpoint")?;
        let token_endpoint = token_endpoint.ok_or("the server metadata has no token_endpoint")?;
        for endpoint in [&authorization_endpoint, &token_endpoint]
            .into_iter()
            .chain(registration_endpoint.as_ref())
        {
            secure_url(endpoint)?;
        }

        let scope = self
            .config
            .scope
            .clone()
            .or_else(|| challenge.and_then(|c| challenge_param(c, "scope")))
            .or_else(|| {
                let scopes = resource_meta
                    .as_ref()?
                    .get("scopes_supported")?
                    .as_array()?;
                let scopes: Vec<&str> = scopes.iter().filter_map(Value::as_str).collect();
                (!scopes.is_empty()).then(|| scopes.join(" "))
            });
        Ok(Discovery {
            resource: resource_of(&self.url),
            scope,
            authorization_endpoint,
            token_endpoint,
            registration_endpoint,
        })
    }

    /// A JSON document, or `None` if it cannot be had (discovery tries alternatives).
    async fn get_json(&self, url: &str) -> Option<Value> {
        secure_url(url).ok()?;
        let resp = self
            .http
            .get(url)
            .header(ACCEPT, "application/json")
            .timeout(REQUEST_TIMEOUT)
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        serde_json::from_str(&resp.text().await.ok()?).ok()
    }

    /// Dynamic client registration for a public client.
    async fn register(
        &self,
        endpoint: &str,
        redirect_uri: &str,
    ) -> Result<(String, Option<String>), String> {
        let body = json!({
            "client_name": "mot",
            "redirect_uris": [redirect_uri],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        });
        let resp = self
            .http
            .post(endpoint)
            .header(ACCEPT, "application/json")
            .header("content-type", "application/json")
            .timeout(REQUEST_TIMEOUT)
            .body(body.to_string())
            .send()
            .await
            .map_err(|e| format!("client registration failed: {}", connect_message(e)))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(format!(
                "client registration was rejected ({status}): {}",
                rejection(&text)
            ));
        }
        let value: Value = serde_json::from_str(&text)
            .map_err(|e| format!("unexpected registration response: {e}"))?;
        let id = value
            .get("client_id")
            .and_then(Value::as_str)
            .ok_or("the registration response has no client_id")?;
        let secret = value
            .get("client_secret")
            .and_then(Value::as_str)
            .map(str::to_string);
        Ok((id.to_string(), secret))
    }

    async fn token_request(&self, endpoint: &str, form: &[(&str, &str)]) -> Result<Value, String> {
        let resp = self
            .http
            .post(endpoint)
            .header(ACCEPT, "application/json")
            .timeout(REQUEST_TIMEOUT)
            .form(form)
            .send()
            .await
            .map_err(|e| format!("token request failed: {}", connect_message(e)))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(format!(
                "the token endpoint rejected the request ({status}): {}",
                rejection(&text)
            ));
        }
        serde_json::from_str(&text).map_err(|e| format!("unexpected token response: {e}"))
    }
}

#[async_trait]
impl Bearer for OAuthSession {
    async fn token(&self) -> Option<String> {
        let mut state = self.state.lock().await;
        if state.as_ref()?.expiring() {
            self.do_refresh(&mut state).await;
        }
        state.as_ref().map(|s| s.access_token.clone())
    }

    async fn refresh(&self) -> bool {
        let mut state = self.state.lock().await;
        self.do_refresh(&mut state).await
    }
}

fn connect_message(e: reqwest::Error) -> String {
    match connect_err(e) {
        crate::client::McpError::Connect(m) => m,
        other => other.to_string(),
    }
}

async fn bind_any() -> Result<TcpListener, String> {
    TcpListener::bind(("127.0.0.1", 0))
        .await
        .map_err(|e| format!("cannot start the redirect server: {e}"))
}

/// `{"error":"invalid_grant","error_description":"..."}` as text; anything
/// else, truncated.
fn rejection(body: &str) -> String {
    let parsed: Option<Value> = serde_json::from_str(body).ok();
    let message = parsed.as_ref().and_then(|v| {
        let code = v.get("error")?.as_str()?;
        Some(match v.get("error_description").and_then(Value::as_str) {
            Some(d) => format!("{code}: {d}"),
            None => code.to_string(),
        })
    });
    message.unwrap_or_else(|| body.trim().chars().take(300).collect())
}

/// 32 random bytes as unpadded base64url.
fn random_token() -> String {
    let mut bytes = [0u8; 32];
    rand::fill(&mut bytes);
    URL_SAFE_NO_PAD.encode(bytes)
}

/// PKCE `code_challenge` (RFC 7636, method `S256`).
fn challenge_for(verifier: &str) -> String {
    URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()))
}

/// OAuth endpoints must be HTTPS; plain HTTP is for the local machine only.
fn secure_url(url: &str) -> Result<Url, String> {
    let parsed = Url::parse(url).map_err(|e| format!("bad URL {url:?}: {e}"))?;
    let loopback = matches!(parsed.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"));
    match parsed.scheme() {
        "https" => Ok(parsed),
        "http" if loopback => Ok(parsed),
        _ => Err(format!("refusing to use {url} for OAuth: it must be https")),
    }
}

fn origin_of(url: &Url) -> String {
    url.origin().ascii_serialization()
}

/// The canonical URI of the MCP server (RFC 8707): no fragment.
fn resource_of(url: &Url) -> String {
    let mut url = url.clone();
    url.set_fragment(None);
    url.into()
}

/// Where a server's protected-resource metadata may live: path-specific,
/// then at the root.
fn well_known(url: &Url, suffix: &str) -> Vec<String> {
    let origin = origin_of(url);
    let path = url.path().trim_end_matches('/');
    let mut urls = Vec::new();
    if !path.is_empty() {
        urls.push(format!("{origin}/.well-known/{suffix}{path}"));
    }
    urls.push(format!("{origin}/.well-known/{suffix}"));
    urls
}

/// RFC 8414 and OpenID discovery locations for an issuer.
fn authorization_server_metadata_urls(issuer: &Url) -> Vec<String> {
    let origin = origin_of(issuer);
    let path = issuer.path().trim_end_matches('/');
    if path.is_empty() {
        return vec![
            format!("{origin}/.well-known/oauth-authorization-server"),
            format!("{origin}/.well-known/openid-configuration"),
        ];
    }
    vec![
        format!("{origin}/.well-known/oauth-authorization-server{path}"),
        format!("{origin}/.well-known/openid-configuration{path}"),
        format!("{origin}{path}/.well-known/openid-configuration"),
    ]
}

/// A parameter of a `WWW-Authenticate` header, e.g. `resource_metadata`.
fn challenge_param(header: &str, name: &str) -> Option<String> {
    let mut rest = header;
    while let Some(i) = rest.find(name) {
        let boundary = i == 0 || matches!(rest.as_bytes()[i - 1], b' ' | b',' | b'\t');
        let after = &rest[i + name.len()..];
        if boundary && let Some(value) = after.strip_prefix('=') {
            let value = match value.strip_prefix('"') {
                Some(quoted) => quoted.split('"').next()?,
                None => value.split([',', ' ']).next()?,
            };
            return Some(value.to_string());
        }
        rest = after;
    }
    None
}

/// What a pasted redirect holds.
#[derive(Debug, PartialEq, Eq)]
enum Redirect {
    Code(String),
    Denied(String),
}

/// Read the redirect URL the browser ended up at, as pasted by the user:
/// the full URL, its query string, or just the code. Terminals wrap long
/// pastes, so whitespace is dropped. A `state` that is present must match.
fn parse_redirect(pasted: &str, state: &str) -> Result<Redirect, String> {
    let text: String = pasted.split_whitespace().collect();
    if text.is_empty() {
        return Err("nothing was pasted".into());
    }
    let query = match text.split_once('?') {
        Some((_, query)) => query.split('#').next().unwrap_or(""),
        None if text.contains('=') => text.as_str(),
        None if text.contains("://") => "",
        None => return Ok(Redirect::Code(text)), // the bare code
    };
    let params = Url::parse(&format!("http://localhost/?{query}"))
        .map(|u| u.query_pairs().into_owned().collect::<HashMap<_, _>>())
        .map_err(|e| e.to_string())?;
    if params.get("state").is_some_and(|s| s != state) {
        return Err("this URL belongs to a different sign-in attempt".into());
    }
    if let Some(error) = params.get("error") {
        let detail = params
            .get("error_description")
            .map(|d| format!(": {d}"))
            .unwrap_or_default();
        return Ok(Redirect::Denied(format!("{error}{detail}")));
    }
    match params.get("code") {
        Some(code) if !code.is_empty() => Ok(Redirect::Code(code.clone())),
        _ => Err("no authorization code found in what was pasted".into()),
    }
}

/// Serve the loopback redirect until it carries the authorization code, or
/// the user pastes the redirect instead.
async fn wait_for_redirect(
    listener: TcpListener,
    state: &str,
    pasted: &mut mpsc::UnboundedReceiver<Paste>,
    cancel: &CancellationToken,
) -> Result<String, String> {
    let mut connections: JoinSet<Option<Result<String, String>>> = JoinSet::new();
    let deadline = tokio::time::sleep(FLOW_TIMEOUT);
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            _ = cancel.cancelled() => return Err("cancelled".into()),
            _ = &mut deadline => return Err("timed out waiting for the browser".into()),
            accepted = listener.accept() => {
                if let Ok((socket, _)) = accepted {
                    connections.spawn(handle_redirect(socket, state.to_string()));
                }
            }
            Some(done) = connections.join_next() => {
                if let Ok(Some(result)) = done {
                    return result;
                }
            }
            Some(paste) = pasted.recv() => match parse_redirect(&paste.text, state) {
                Ok(redirect) => {
                    let _ = paste.ack.send(Ok(()));
                    return match redirect {
                        Redirect::Code(code) => Ok(code),
                        Redirect::Denied(why) => Err(format!("authorization denied: {why}")),
                    };
                }
                Err(e) => {
                    let _ = paste.ack.send(Err(e));
                }
            },
        }
    }
}

/// `Some(result)` once the request was the redirect itself; stray requests
/// (favicons, probes, a wrong `state`) are answered and ignored.
async fn handle_redirect(mut socket: TcpStream, state: String) -> Option<Result<String, String>> {
    let line = tokio::time::timeout(Duration::from_secs(5), request_line(&mut socket))
        .await
        .ok()??;
    let mut parts = line.split_whitespace();
    let (method, target) = (parts.next()?, parts.next()?);
    let url = Url::parse(&format!("http://localhost{target}")).ok()?;
    if method != "GET" || url.path() != "/callback" {
        respond(&mut socket, "404 Not Found", "Not found.").await;
        return None;
    }
    let params: HashMap<String, String> = url.query_pairs().into_owned().collect();
    if params.get("state") != Some(&state) {
        respond(&mut socket, "400 Bad Request", "Unknown sign-in attempt.").await;
        return None;
    }
    if let Some(error) = params.get("error") {
        let detail = params
            .get("error_description")
            .map(|d| format!(": {d}"))
            .unwrap_or_default();
        respond(
            &mut socket,
            "400 Bad Request",
            &format!("Sign-in failed ({error}{detail}). You can close this tab."),
        )
        .await;
        return Some(Err(format!("authorization denied: {error}{detail}")));
    }
    let Some(code) = params.get("code") else {
        respond(&mut socket, "400 Bad Request", "No authorization code.").await;
        return None;
    };
    respond(
        &mut socket,
        "200 OK",
        "Signed in. You can close this tab and return to mot.",
    )
    .await;
    Some(Ok(code.clone()))
}

/// The first line of an HTTP request.
async fn request_line(socket: &mut TcpStream) -> Option<String> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 1024];
    while !buf.contains(&b'\n') && buf.len() < 8192 {
        let n = socket.read(&mut chunk).await.ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let end = buf.iter().position(|&b| b == b'\n')?;
    Some(String::from_utf8_lossy(&buf[..end]).trim().to_string())
}

async fn respond(socket: &mut TcpStream, status: &str, message: &str) {
    let escaped = message
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    let body = format!(
        "<!doctype html><meta charset=utf-8><title>mot</title>\
         <body style=\"font-family:sans-serif;margin:3em\"><p>{escaped}</p>"
    );
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\n\
         Content-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = socket.write_all(response.as_bytes()).await;
    let _ = socket.shutdown().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn s256_challenge_matches_the_rfc_7636_vector() {
        assert_eq!(
            challenge_for("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"),
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
    }

    #[test]
    fn challenge_params_are_found_quoted_or_bare_and_only_by_whole_name() {
        let h = r#"Bearer realm="mcp", resource_metadata="https://e.com/.well-known/oauth-protected-resource", scope="a b""#;
        assert_eq!(
            challenge_param(h, "resource_metadata").as_deref(),
            Some("https://e.com/.well-known/oauth-protected-resource")
        );
        assert_eq!(challenge_param(h, "scope").as_deref(), Some("a b"));
        assert_eq!(
            challenge_param("Bearer scope=read,x=1", "scope").as_deref(),
            Some("read")
        );
        assert_eq!(challenge_param("Bearer xscope=\"no\"", "scope"), None);
        assert_eq!(challenge_param("Bearer", "scope"), None);
    }

    #[test]
    fn discovery_urls_follow_the_specs() {
        let u = Url::parse("https://e.com/v1/mcp/").unwrap();
        assert_eq!(
            well_known(&u, "oauth-protected-resource"),
            [
                "https://e.com/.well-known/oauth-protected-resource/v1/mcp",
                "https://e.com/.well-known/oauth-protected-resource"
            ]
        );
        assert_eq!(
            well_known(&Url::parse("https://e.com").unwrap(), "x"),
            ["https://e.com/.well-known/x"]
        );
        assert_eq!(
            authorization_server_metadata_urls(&Url::parse("https://as.com/tenant").unwrap()),
            [
                "https://as.com/.well-known/oauth-authorization-server/tenant",
                "https://as.com/.well-known/openid-configuration/tenant",
                "https://as.com/tenant/.well-known/openid-configuration"
            ]
        );
        assert_eq!(
            authorization_server_metadata_urls(&Url::parse("https://as.com/").unwrap()).len(),
            2
        );
    }

    #[test]
    fn endpoints_must_be_https_unless_local() {
        assert!(secure_url("https://e.com/token").is_ok());
        assert!(secure_url("http://localhost:1/token").is_ok());
        assert!(secure_url("http://127.0.0.1:1/token").is_ok());
        assert!(secure_url("http://e.com/token").is_err());
        assert!(secure_url("javascript:alert(1)").is_err());
    }

    #[test]
    fn token_responses_keep_the_old_refresh_token_and_accept_string_lifetimes() {
        let previous = Stored {
            client_id: "c".into(),
            client_secret: None,
            redirect_uri: None,
            token_endpoint: "t".into(),
            access_token: "old".into(),
            refresh_token: Some("r1".into()),
            expires_at: None,
        };
        let s = Stored::from_response(
            &json!({"access_token": "new", "expires_in": "3600"}),
            Some(&previous),
            "c".into(),
            None,
            None,
            "t".into(),
        )
        .unwrap();
        assert_eq!(s.refresh_token.as_deref(), Some("r1"));
        assert!(!s.expiring());
        let s = Stored::from_response(
            &json!({"access_token": "new", "refresh_token": "r2", "expires_in": 5}),
            Some(&previous),
            "c".into(),
            None,
            None,
            "t".into(),
        )
        .unwrap();
        assert_eq!(s.refresh_token.as_deref(), Some("r2"));
        assert!(s.expiring(), "within the safety margin");
        assert!(
            Stored::from_response(&json!({}), None, "c".into(), None, None, "t".into()).is_err()
        );
    }

    fn idle() -> mpsc::UnboundedReceiver<Paste> {
        mpsc::unbounded_channel().1
    }

    #[test]
    fn pasted_redirects_may_be_the_url_the_query_or_the_code() {
        let code = |c: &str| Ok(Redirect::Code(c.into()));
        for text in [
            "http://localhost:8976/callback?code=a%20b&state=S",
            "  http://localhost:8976/callback?code=a%20b\n&state=S  ",
            "localhost:8976/callback?code=a%20b&state=S#frag",
            "code=a%20b&state=S",
            "code=a%20b",
        ] {
            assert_eq!(parse_redirect(text, "S"), code("a b"), "{text}");
        }
        assert_eq!(parse_redirect("abc123", "S"), code("abc123"));
        assert_eq!(
            parse_redirect(
                "http://localhost/callback?state=S&error=access_denied&error_description=no",
                "S"
            ),
            Ok(Redirect::Denied("access_denied: no".into()))
        );
        for bad in [
            "",
            "http://localhost/callback?code=x&state=other",
            "http://localhost/callback?state=S",
            "http://localhost/callback",
        ] {
            assert!(parse_redirect(bad, "S").is_err(), "{bad}");
        }
    }

    #[tokio::test]
    async fn a_pasted_redirect_finishes_the_wait_and_bad_pastes_are_refused() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let cancel = CancellationToken::new();
        let waiter =
            tokio::spawn(async move { wait_for_redirect(listener, "S", &mut rx, &cancel).await });
        let paste = |text: &str| {
            let (ack, answer) = oneshot::channel();
            tx.send(Paste {
                text: text.into(),
                ack,
            })
            .unwrap();
            answer
        };
        assert!(
            paste("http://localhost/callback?code=x&state=other")
                .await
                .unwrap()
                .is_err()
        );
        assert!(!waiter.is_finished());
        assert!(
            paste("http://localhost/callback?code=x&state=S")
                .await
                .unwrap()
                .is_ok()
        );
        assert_eq!(waiter.await.unwrap().unwrap(), "x");
    }

    async fn get(port: u16, target: &str) -> String {
        let mut s = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        s.write_all(format!("GET {target} HTTP/1.1\r\nHost: localhost\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).await.unwrap();
        out
    }

    #[tokio::test]
    async fn the_redirect_server_ignores_strays_and_returns_the_code() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let cancel = CancellationToken::new();
        let waiter =
            tokio::spawn(
                async move { wait_for_redirect(listener, "S", &mut idle(), &cancel).await },
            );
        assert!(get(port, "/favicon.ico").await.contains("404"));
        assert!(
            get(port, "/callback?code=evil&state=other")
                .await
                .contains("400")
        );
        assert!(get(port, "/callback?state=S").await.contains("400"));
        assert!(!waiter.is_finished());
        // An idle connection must not block the real redirect.
        let _idle = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let ok = get(port, "/callback?code=a%20b&state=S").await;
        assert!(ok.contains("200 OK"), "{ok}");
        assert_eq!(waiter.await.unwrap().unwrap(), "a b");
    }

    #[tokio::test]
    async fn a_denied_redirect_fails_with_the_reason_escaped_in_the_page() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let cancel = CancellationToken::new();
        let waiter =
            tokio::spawn(
                async move { wait_for_redirect(listener, "S", &mut idle(), &cancel).await },
            );
        let page = get(
            port,
            "/callback?state=S&error=access_denied&error_description=%3Cb%3Eno",
        )
        .await;
        assert!(
            page.contains("&lt;b&gt;no") && !page.contains("<b>"),
            "{page}"
        );
        let err = waiter.await.unwrap().unwrap_err();
        assert!(err.contains("access_denied"), "{err}");
    }

    #[tokio::test]
    async fn cancelling_stops_the_redirect_server() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let cancel = CancellationToken::new();
        cancel.cancel();
        assert_eq!(
            wait_for_redirect(listener, "S", &mut idle(), &cancel)
                .await
                .unwrap_err(),
            "cancelled"
        );
    }
}
