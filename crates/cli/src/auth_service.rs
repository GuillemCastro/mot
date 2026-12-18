//! Backend side of the TUI's `/login` and `/logout`: the same `AuthFlow` the
//! CLI commands use, plus adding providers to `config.toml` and the running
//! registry, and hot-reloading credentials.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use mot_providers::{AuthFlow, AuthStatus, CredentialKind, Loopback, ProviderAuth};
use mot_tui::{AuthEntry, AuthSource, CredentialKind as UiKind, OAuthStart, ProviderKind};
use tokio::sync::Notify;

use crate::config::Kind;
use crate::provider_setup::{self, COMPATIBLE_ID, COMPATIBLE_LABEL, NewProvider};
use crate::providers::ProviderRegistry;

type Env = Box<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// The provider types `/login` offers, for the TUI: every kind, then
/// OpenAI-compatible servers (no default model: the server decides).
pub fn provider_kinds() -> Vec<ProviderKind> {
    let mut kinds: Vec<ProviderKind> = Kind::ALL
        .into_iter()
        .map(|k| ProviderKind {
            id: k.id().to_string(),
            label: k.label().to_string(),
            oauth: k.supports_oauth(),
            oauth_label: k.oauth_label().to_string(),
            base_url: false,
            default_model: k.default_model().to_string(),
        })
        .collect();
    kinds.push(ProviderKind {
        id: COMPATIBLE_ID.to_string(),
        label: COMPATIBLE_LABEL.to_string(),
        oauth: false,
        oauth_label: String::new(),
        base_url: true,
        default_model: String::new(),
    });
    kinds
}

pub struct AuthService {
    flow: Arc<AuthFlow>,
    providers: Arc<ProviderRegistry>,
    /// Where new providers are written. `None` when it cannot be located.
    config_path: Option<PathBuf>,
    env: Env,
    open_browser: fn(&str) -> bool,
    /// The browser login in progress. One at a time: a new one replaces it.
    pending: Mutex<Option<Pending>>,
    /// Wakes a callback wait when its login is pasted, cancelled or replaced.
    cancel: Notify,
}

/// A started browser login, kept here so the TUI never holds the verifier.
struct Pending {
    start: mot_providers::OAuthStart,
    /// Taken by the callback wait, dropped when the code is pasted instead.
    callback: Option<Loopback>,
}

/// How long `/login` waits for the browser before giving up on it.
const CALLBACK_TIMEOUT: Duration = Duration::from_secs(600);

impl AuthService {
    pub fn new(
        flow: Arc<AuthFlow>,
        providers: Arc<ProviderRegistry>,
        config_path: Option<PathBuf>,
    ) -> Self {
        Self {
            flow,
            providers,
            config_path,
            env: Box::new(|k| std::env::var(k).ok()),
            open_browser: crate::browser::open,
            pending: Mutex::new(None),
            cancel: Notify::new(),
        }
    }

    fn pending(&self) -> std::sync::MutexGuard<'_, Option<Pending>> {
        self.pending.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The pending login with this `state`: its start, and its listener when
    /// `take_callback`. Otherwise the listener is dropped and its wait is
    /// woken, so the port is freed.
    fn take(
        &self,
        state: &str,
        take_callback: bool,
    ) -> Result<(mot_providers::OAuthStart, Option<Loopback>), String> {
        let mut pending = self.pending();
        let p = pending
            .as_mut()
            .filter(|p| p.start.state == state)
            .ok_or("this sign-in has expired. Start it again")?;
        let callback = p.callback.take();
        let start = p.start.clone();
        drop(pending);
        if take_callback {
            return Ok((start, callback));
        }
        self.cancel.notify_waiters();
        Ok((start, None))
    }

    /// Forget the browser login in progress and free its port.
    pub fn cancel_oauth(&self) {
        *self.pending() = None;
        self.cancel.notify_waiters();
    }

    /// The kind a login targets: the configured provider's, or the one a new
    /// provider is being added with (plus what to write for it). New names
    /// must be valid and free.
    fn target(
        &self,
        provider: &str,
        new_kind: Option<&str>,
        base_url: Option<&str>,
        keyless: bool,
    ) -> Result<(Kind, Option<NewProvider>), String> {
        match new_kind {
            None => self
                .providers
                .kind(provider)
                .map(|k| (k, None))
                .ok_or_else(|| format!("unknown provider {provider:?}")),
            Some(id) => {
                let new = if id == COMPATIBLE_ID {
                    let url = base_url.ok_or("an OpenAI-compatible provider needs a base URL")?;
                    NewProvider::compatible(url, keyless).map_err(|e| format!("{e:#}"))?
                } else {
                    let kind =
                        Kind::from_id(id).ok_or_else(|| format!("unknown provider type {id:?}"))?;
                    NewProvider::of(kind)
                };
                if keyless && !new.keyless {
                    return Err("only OpenAI-compatible servers can skip the key".into());
                }
                if provider_setup::valid_name(provider).is_none() {
                    return Err(format!("invalid provider name {provider:?}"));
                }
                if self.providers.kind(provider).is_some() {
                    return Err(format!("{provider:?} is already set up"));
                }
                if self.config_path.is_none() {
                    return Err("cannot locate config.toml (set HOME or XDG_CONFIG_HOME)".into());
                }
                Ok((new.kind, Some(new)))
            }
        }
    }

    fn check_oauth(&self, kind: Kind, provider: &str) -> Result<(), String> {
        if kind.supports_oauth() && !self.providers.is_compatible(provider) {
            Ok(())
        } else {
            Err(format!("OAuth login is not available for {provider}"))
        }
    }

    /// After a login: write a new provider to `config.toml` and start using
    /// it, make running providers re-read credentials, report the new state.
    async fn finish(
        self: &Arc<Self>,
        provider: &str,
        new: Option<NewProvider>,
    ) -> Result<Vec<AuthEntry>, String> {
        if let (Some(new), Some(path)) = (new, self.config_path.clone()) {
            let name = provider.to_string();
            let spec = new.config();
            tokio::task::spawn_blocking(move || {
                provider_setup::append_provider(&path, &name, &new)
            })
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("Signed in, but config.toml was not updated: {e:#}"))?;
            self.providers
                .add(provider, spec)
                .map_err(|e| format!("Signed in, but {e}"))?;
        }
        self.providers.reload().await;
        Ok(self.entries().await)
    }

    #[cfg(test)]
    pub(crate) fn with_env(
        mut self,
        env: impl Fn(&str) -> Option<String> + Send + Sync + 'static,
    ) -> Self {
        self.env = Box::new(env);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_browser(mut self, open: fn(&str) -> bool) -> Self {
        self.open_browser = open;
        self
    }

    /// Current source of each configured provider's credentials, plus stored
    /// logins of providers that are no longer configured (empty `kind`).
    /// Keyring IO runs off the async workers.
    pub async fn entries(self: &Arc<Self>) -> Vec<AuthEntry> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.entries_blocking())
            .await
            .unwrap_or_default()
    }

    fn entries_blocking(&self) -> Vec<AuthEntry> {
        self.flow
            .auth_status_for(&self.env, &self.providers.configured())
            .iter()
            .filter_map(|row| {
                let kind = self.providers.kind(&row.provider).map(|k| {
                    if self.providers.is_compatible(&row.provider) {
                        COMPATIBLE_ID
                    } else {
                        k.id()
                    }
                });
                // Leftover keyring logins of providers that are not configured
                // stay listed so `/logout` can remove them.
                let orphan = matches!(row.status, AuthStatus::Keyring(_));
                (kind.is_some() || orphan).then(|| entry(row, kind))
            })
            .collect()
    }

    /// Store a key for `provider`. When `new_kind` is set the provider is
    /// added too, at `base_url` for OpenAI-compatible servers.
    pub async fn save_api_key(
        self: &Arc<Self>,
        provider: &str,
        new_kind: Option<&str>,
        base_url: Option<&str>,
        key: &str,
    ) -> Result<Vec<AuthEntry>, String> {
        let (_, new) = self.target(provider, new_kind, base_url, false)?;
        let (this, name, key) = (self.clone(), provider.to_string(), key.to_string());
        tokio::task::spawn_blocking(move || this.flow.save_api_key(&name, &key))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        self.finish(provider, new).await
    }

    /// Add an OpenAI-compatible server that takes no key. Nothing is stored
    /// in the keyring.
    pub async fn add_keyless(
        self: &Arc<Self>,
        provider: &str,
        new_kind: &str,
        base_url: &str,
    ) -> Result<Vec<AuthEntry>, String> {
        let (_, new) = self.target(provider, Some(new_kind), Some(base_url), true)?;
        self.finish(provider, new).await
    }

    /// Start the browser login. Opens the URL best-effort.
    pub async fn begin_oauth(
        self: &Arc<Self>,
        provider: &str,
        new_kind: Option<&str>,
    ) -> Result<OAuthStart, String> {
        let (kind, _) = self.target(provider, new_kind, None, false)?;
        self.check_oauth(kind, provider)?;
        self.cancel_oauth();
        let pending = self
            .flow
            .begin_oauth(kind.oauth_kind())
            .await
            .map_err(|e| e.to_string())?;
        let start = OAuthStart {
            auth_url: pending.start.auth_url.clone(),
            state: pending.start.state.clone(),
            listening: pending.callback.is_some(),
        };
        *self.pending() = Some(Pending {
            start: pending.start,
            callback: pending.callback,
        });
        let (open, url) = (self.open_browser, start.auth_url.clone());
        // Launching a browser can take a moment. The URL is shown regardless.
        let _ = tokio::task::spawn_blocking(move || open(&url)).await;
        Ok(start)
    }

    /// Wait for the browser to hit the loopback, then finish the login. Ends
    /// with an error when the code is pasted instead, or the login is
    /// cancelled or replaced.
    pub async fn await_oauth(
        self: &Arc<Self>,
        provider: &str,
        new_kind: Option<&str>,
        start: &OAuthStart,
    ) -> Result<Vec<AuthEntry>, String> {
        let (kind, new) = self.target(provider, new_kind, None, false)?;
        self.check_oauth(kind, provider)?;
        let cancelled = self.cancel.notified();
        tokio::pin!(cancelled);
        cancelled.as_mut().enable();
        let (full, callback) = self.take(&start.state, true)?;
        let callback = callback.ok_or("no browser callback for this sign-in")?;
        let code = tokio::select! {
            waited = tokio::time::timeout(CALLBACK_TIMEOUT, callback.wait(&full.state)) => waited
                .map_err(|_| "no answer from the browser in 10 minutes. Paste the redirected URL instead".to_string())?
                .map_err(|e| e.to_string())?,
            _ = cancelled => return Err("the browser sign-in was cancelled".into()),
        };
        self.flow
            .finish_oauth(provider, &full, &code)
            .await
            .map_err(|e| e.to_string())?;
        *self.pending() = None;
        self.finish(provider, new).await
    }

    pub async fn complete_oauth(
        self: &Arc<Self>,
        provider: &str,
        new_kind: Option<&str>,
        start: &OAuthStart,
        pasted: &str,
    ) -> Result<Vec<AuthEntry>, String> {
        let (kind, new) = self.target(provider, new_kind, None, false)?;
        self.check_oauth(kind, provider)?;
        // Pasting ends the callback wait. The login stays pending so a
        // failed paste can be retried.
        let (full, _) = self.take(&start.state, false)?;
        self.flow
            .complete_oauth(provider, &full, pasted)
            .await
            .map_err(|e| e.to_string())?;
        *self.pending() = None;
        self.finish(provider, new).await
    }

    pub async fn logout(self: &Arc<Self>, provider: &str) -> Result<Vec<AuthEntry>, String> {
        let (this, name) = (self.clone(), provider.to_string());
        tokio::task::spawn_blocking(move || this.flow.logout(&name))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        self.finish(provider, None).await
    }
}

/// `kind` is the id of its [`ProviderKind`].
fn entry(row: &ProviderAuth, kind: Option<&str>) -> AuthEntry {
    let ui = |k: CredentialKind| match k {
        CredentialKind::OAuth => UiKind::OAuth,
        CredentialKind::ApiKey => UiKind::ApiKey,
    };
    AuthEntry {
        provider: row.provider.clone(),
        kind: kind.unwrap_or_default().to_string(),
        source: match &row.status {
            AuthStatus::Keyring(k) => AuthSource::Keyring(ui(*k)),
            AuthStatus::Env { .. } => AuthSource::Env,
            AuthStatus::Unauthenticated => AuthSource::None,
        },
    }
}

/// A service over an in-memory keyring and a registry with the given
/// `anthropic`-kind providers, for tests here and in `interactive`.
#[cfg(test)]
pub(crate) fn for_test(
    providers: &[&str],
    config_path: Option<PathBuf>,
    env: &'static [(&'static str, &'static str)],
) -> (Arc<AuthService>, Arc<ProviderRegistry>) {
    use mot_providers::{CredentialStore, MemoryBackend};
    let store = CredentialStore::with_backend(Arc::new(MemoryBackend::default()));
    let lookup = move |k: &str| {
        env.iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
    };
    let configured = providers
        .iter()
        .map(|n| {
            (
                n.to_string(),
                crate::config::ProviderConfig::of(Kind::Anthropic),
            )
        })
        .collect();
    let registry = Arc::new(
        ProviderRegistry::new(configured, store.clone())
            .unwrap()
            .with_env(lookup),
    );
    let service = AuthService::new(
        Arc::new(AuthFlow::new(store)),
        registry.clone(),
        config_path,
    )
    .with_env(lookup)
    .with_browser(|_| true);
    (Arc::new(service), registry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use mot_core::ProviderResolver;
    use mot_providers::StoredCredential;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn source(entries: &[AuthEntry], provider: &str) -> AuthSource {
        entries
            .iter()
            .find(|e| e.provider == provider)
            .unwrap_or_else(|| panic!("no entry for {provider}: {entries:?}"))
            .source
            .clone()
    }

    #[tokio::test]
    async fn entries_list_only_configured_providers_with_their_kind() {
        let (svc, _) = for_test(&["work"], None, &[]);
        let entries = svc.entries().await;
        assert_eq!(entries.len(), 1);
        assert_eq!(
            (entries[0].provider.as_str(), entries[0].kind.as_str()),
            ("work", "anthropic")
        );
        assert_eq!(entries[0].source, AuthSource::None);
        let (empty, _) = for_test(&[], None, &[]);
        assert!(empty.entries().await.is_empty());

        // A stored login nobody configured is kept, without a kind.
        empty.flow.save_api_key("old", "k").unwrap();
        let entries = empty.entries().await;
        assert_eq!(entries.len(), 1);
        assert_eq!(
            (entries[0].provider.as_str(), entries[0].kind.as_str()),
            ("old", "")
        );
    }

    #[tokio::test]
    async fn saving_a_key_reloads_the_provider_and_reports_the_new_source() {
        let (svc, registry) = for_test(&["work"], None, &[]);
        assert!(registry.resolve("work").await.is_err(), "not signed in yet");

        let entries = svc
            .save_api_key("work", None, None, " sk-ant-api03-k ")
            .await
            .unwrap();
        assert_eq!(
            source(&entries, "work"),
            AuthSource::Keyring(UiKind::ApiKey)
        );
        assert!(
            registry.resolve("work").await.is_ok(),
            "reload picked it up"
        );
        assert_eq!(
            svc.flow.store().get("work").unwrap(),
            Some(StoredCredential::ApiKey {
                key: "sk-ant-api03-k".into()
            })
        );
    }

    #[tokio::test]
    async fn logout_reloads_and_flips_the_badge_to_no_auth() {
        let (svc, registry) = for_test(&["work"], None, &[]);
        svc.save_api_key("work", None, None, "k").await.unwrap();
        assert!(registry.resolve("work").await.is_ok());
        let entries = svc.logout("work").await.unwrap();
        assert_eq!(source(&entries, "work"), AuthSource::None);
        assert!(registry.resolve("work").await.is_err());
    }

    #[tokio::test]
    async fn environment_credentials_show_as_env_and_survive_logout() {
        let (svc, _) = for_test(
            &["anthropic"],
            None,
            &[("ANTHROPIC_API_KEY", "sk-ant-api03-e")],
        );
        svc.save_api_key("anthropic", None, None, "k")
            .await
            .unwrap();
        assert_eq!(source(&svc.entries().await, "anthropic"), AuthSource::Env);
        let entries = svc.logout("anthropic").await.unwrap();
        assert_eq!(source(&entries, "anthropic"), AuthSource::Env);
    }

    #[tokio::test]
    async fn invalid_input_is_an_error_string_and_changes_nothing() {
        let (svc, _) = for_test(&["work"], None, &[]);
        assert!(svc.save_api_key("work", None, None, "   ").await.is_err());
        assert!(
            svc.save_api_key("not valid!", None, None, "k")
                .await
                .is_err()
        );
        let err = svc
            .save_api_key("ghost", None, None, "k")
            .await
            .unwrap_err();
        assert!(err.contains("unknown provider"), "{err}");
        assert_eq!(svc.flow.store().get("ghost").unwrap(), None);
        assert_eq!(source(&svc.entries().await, "work"), AuthSource::None);
    }

    #[tokio::test]
    async fn adding_a_provider_writes_the_config_and_registers_it_after_the_login() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mot/config.toml");
        let (svc, registry) = for_test(&[], Some(path.clone()), &[]);

        let entries = svc
            .save_api_key("team", Some("anthropic"), None, "sk-ant-api03-k")
            .await
            .unwrap();
        assert_eq!(
            source(&entries, "team"),
            AuthSource::Keyring(UiKind::ApiKey)
        );
        assert_eq!(registry.kind("team"), Some(Kind::Anthropic));
        assert!(registry.resolve("team").await.is_ok());
        let config = Config::load_from(&path).unwrap();
        assert_eq!(config.providers["team"].kind, Kind::Anthropic);
    }

    #[tokio::test]
    async fn adding_an_openai_provider_registers_it_and_offers_chatgpt_but_not_for_servers() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mot/config.toml");
        let (svc, registry) = for_test(&[], Some(path.clone()), &[]);

        let start = svc.begin_oauth("openai", Some("openai")).await.unwrap();
        assert!(
            start
                .auth_url
                .starts_with("https://auth.openai.com/oauth/authorize?")
        );
        svc.cancel_oauth();
        assert_eq!(svc.flow.store().get("openai").unwrap(), None);

        let entries = svc
            .save_api_key("openai", Some("openai"), None, "sk-test")
            .await
            .unwrap();
        assert_eq!(
            source(&entries, "openai"),
            AuthSource::Keyring(UiKind::ApiKey)
        );
        assert_eq!(registry.kind("openai"), Some(Kind::OpenAi));
        assert!(registry.resolve("openai").await.is_ok());
        let config = Config::load_from(&path).unwrap();
        assert_eq!(config.providers["openai"].kind, Kind::OpenAi);

        svc.add_keyless("local", COMPATIBLE_ID, "http://localhost:11434/v1")
            .await
            .unwrap();
        let err = svc.begin_oauth("local", None).await.unwrap_err();
        assert!(err.contains("OAuth login is not available"), "{err}");
    }

    /// A service whose Anthropic token endpoint is `token_url`.
    fn with_token_endpoint(token_url: &str) -> Arc<AuthService> {
        use mot_providers::{CredentialStore, MemoryBackend};
        let store = CredentialStore::with_backend(Arc::new(MemoryBackend::default()));
        let registry = Arc::new(
            ProviderRegistry::new(
                [(
                    "anthropic".to_string(),
                    crate::config::ProviderConfig::of(Kind::Anthropic),
                )]
                .into(),
                store.clone(),
            )
            .unwrap(),
        );
        let flow =
            AuthFlow::new(store).with_endpoints("https://claude.ai/oauth/authorize", token_url);
        Arc::new(AuthService::new(Arc::new(flow), registry, None).with_browser(|_| true))
    }

    /// Play the browser: follow the start's redirect with its state.
    async fn redirect(start: &OAuthStart, code: &str) {
        let url = reqwest::Url::parse(&start.auth_url).unwrap();
        let q: std::collections::HashMap<_, _> = url.query_pairs().into_owned().collect();
        let to = format!("{}?code={code}&state={}", q["redirect_uri"], start.state);
        let port = reqwest::Url::parse(&to).unwrap().port().unwrap();
        let path = &to[to.find("/callback").unwrap()..];
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut sock = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .unwrap();
        sock.write_all(format!("GET {path} HTTP/1.1\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let mut page = String::new();
        sock.read_to_string(&mut page).await.unwrap();
    }

    #[tokio::test]
    async fn the_browser_callback_finishes_a_tui_login() {
        let token = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let token_url = format!("http://{}/t", token.local_addr().unwrap());
        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let (mut sock, _) = token.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let _ = sock.read(&mut buf).await.unwrap();
            let body = r#"{"access_token":"sk-ant-oat01-tui","expires_in":3600}"#;
            let reply = format!(
                "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(reply.as_bytes()).await.unwrap();
        });
        let svc = with_token_endpoint(&token_url);
        let start = svc.begin_oauth("anthropic", None).await.unwrap();
        assert!(start.listening);
        let waiting = tokio::spawn({
            let (svc, start) = (svc.clone(), start.clone());
            async move { svc.await_oauth("anthropic", None, &start).await }
        });
        redirect(&start, "c1").await;
        let entries = waiting.await.unwrap().unwrap();
        assert_eq!(
            source(&entries, "anthropic"),
            AuthSource::Keyring(UiKind::OAuth)
        );
    }

    #[tokio::test]
    async fn pasting_or_cancelling_ends_the_browser_wait() {
        let svc = with_token_endpoint("http://127.0.0.1:9/t");
        let start = svc.begin_oauth("anthropic", None).await.unwrap();
        let waiting = tokio::spawn({
            let (svc, start) = (svc.clone(), start.clone());
            async move { svc.await_oauth("anthropic", None, &start).await }
        });
        tokio::task::yield_now().await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        let err = svc
            .complete_oauth("anthropic", None, &start, "code#forged")
            .await
            .unwrap_err();
        assert!(err.contains("does not match"), "{err}");
        let err = waiting.await.unwrap().unwrap_err();
        assert!(err.contains("cancelled"), "{err}");

        let start = svc.begin_oauth("anthropic", None).await.unwrap();
        let waiting = tokio::spawn({
            let (svc, start) = (svc.clone(), start.clone());
            async move { svc.await_oauth("anthropic", None, &start).await }
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        svc.cancel_oauth();
        assert!(waiting.await.unwrap().unwrap_err().contains("cancelled"));
        let err = svc
            .complete_oauth("anthropic", None, &start, "x#y")
            .await
            .unwrap_err();
        assert!(err.contains("expired"), "{err}");
    }

    #[tokio::test]
    async fn compatible_servers_are_added_with_or_without_a_key() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mot/config.toml");
        let (svc, registry) = for_test(&[], Some(path.clone()), &[]);

        let entries = svc
            .add_keyless("localhost", COMPATIBLE_ID, "http://localhost:11434/v1")
            .await
            .unwrap();
        let local = entries.iter().find(|e| e.provider == "localhost").unwrap();
        assert_eq!(
            local.kind, COMPATIBLE_ID,
            "labelled as compatible, not OpenAI"
        );
        assert_eq!(local.source, AuthSource::None);
        assert!(registry.is_compatible("localhost"));
        assert!(
            registry.resolve("localhost").await.is_ok(),
            "usable without a key"
        );
        assert_eq!(svc.flow.store().get("localhost").unwrap(), None);

        svc.save_api_key(
            "openrouter",
            Some(COMPATIBLE_ID),
            Some("https://openrouter.ai/api/v1"),
            "sk-or",
        )
        .await
        .unwrap();
        let config = Config::load_from(&path).unwrap();
        assert_eq!(
            config.providers["localhost"].auth,
            Some(crate::config::AuthMode::None)
        );
        assert_eq!(
            config.providers["openrouter"].base_url.as_deref(),
            Some("https://openrouter.ai/api/v1")
        );
        assert_eq!(config.providers["openrouter"].auth, None);
    }

    #[tokio::test]
    async fn compatible_servers_need_a_valid_url_and_only_they_skip_the_key() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let (svc, _) = for_test(&[], Some(path.clone()), &[]);
        let err = svc
            .add_keyless("x", COMPATIBLE_ID, "ftp://x")
            .await
            .unwrap_err();
        assert!(err.contains("http://"), "{err}");
        let err = svc
            .save_api_key("x", Some(COMPATIBLE_ID), None, "k")
            .await
            .unwrap_err();
        assert!(err.contains("base URL"), "{err}");
        let err = svc
            .add_keyless("x", "anthropic", "http://h")
            .await
            .unwrap_err();
        assert!(err.contains("skip the key"), "{err}");
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn adding_a_provider_is_refused_before_anything_is_stored_when_it_cannot_work() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let (svc, _) = for_test(&["taken"], Some(path.clone()), &[]);
        for (name, kind, expect) in [
            ("taken", "anthropic", "already set up"),
            ("Bad/Name", "anthropic", "invalid provider name"),
            ("fresh", "nope", "unknown provider type"),
        ] {
            let err = svc
                .save_api_key(name, Some(kind), None, "k")
                .await
                .unwrap_err();
            assert!(err.contains(expect), "{err}");
            if name != "Bad/Name" {
                assert_eq!(svc.flow.store().get(name).unwrap(), None, "{name}");
            }
        }
        assert!(!path.exists());

        let (no_path, _) = for_test(&[], None, &[]);
        let err = no_path
            .save_api_key("fresh", Some("anthropic"), None, "k")
            .await
            .unwrap_err();
        assert!(err.contains("config.toml"), "{err}");
        assert_eq!(no_path.flow.store().get("fresh").unwrap(), None);
    }

    #[tokio::test]
    async fn a_failed_config_write_is_reported_after_the_login() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "= broken").unwrap();
        let (svc, registry) = for_test(&[], Some(path), &[]);
        let err = svc
            .save_api_key("team", Some("anthropic"), None, "k")
            .await
            .unwrap_err();
        assert!(
            err.contains("Signed in, but config.toml was not updated"),
            "{err}"
        );
        assert_eq!(registry.kind("team"), None);
    }

    #[tokio::test]
    async fn oauth_begin_opens_the_browser_for_kinds_that_have_it() {
        static OPENED: AtomicUsize = AtomicUsize::new(0);
        let dir = tempfile::tempdir().unwrap();
        let (svc, _) = for_test(&["work"], Some(dir.path().join("c.toml")), &[]);
        let svc = Arc::new(Arc::try_unwrap(svc).ok().unwrap().with_browser(|url| {
            assert!(url.starts_with("https://claude.ai/oauth/authorize?"));
            OPENED.fetch_add(1, Ordering::SeqCst);
            true
        }));
        let start = svc.begin_oauth("work", None).await.unwrap();
        assert_eq!(OPENED.load(Ordering::SeqCst), 1);
        assert!(start.auth_url.contains(&format!("state={}", start.state)));
        let fresh = svc.begin_oauth("fresh", Some("anthropic")).await.unwrap();
        // One browser login at a time: the new one replaced the first.
        let err = svc
            .complete_oauth("work", None, &start, &format!("c#{}", start.state))
            .await
            .unwrap_err();
        assert!(err.contains("expired"), "{err}");
        let start = fresh;

        assert!(svc.begin_oauth("gateway", None).await.is_err());
        assert!(
            svc.complete_oauth("gateway", None, &start, "c#s")
                .await
                .is_err()
        );
        // A forged state fails locally, before any network access.
        let err = svc
            .complete_oauth("fresh", Some("anthropic"), &start, "code#forged")
            .await
            .unwrap_err();
        assert!(err.contains("does not match"), "{err}");
    }

    #[test]
    fn the_tui_offers_a_chatgpt_sign_in_for_openai_only() {
        let kinds = provider_kinds();
        let ids: Vec<_> = kinds.iter().map(|k| k.id.as_str()).collect();
        assert_eq!(ids, ["anthropic", "openai", "openai-compatible"]);
        assert!(kinds[2].base_url && !kinds[2].oauth);
        assert!(kinds[2].default_model.is_empty(), "the server decides");
        let openai = &kinds[1];
        assert_eq!(openai.label, "OpenAI");
        assert!(openai.oauth);
        assert_eq!(openai.oauth_label, "ChatGPT Plus/Pro account");
        assert_eq!(openai.default_model, "gpt-6.2-sol");
    }
}
