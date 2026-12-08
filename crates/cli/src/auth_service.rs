//! Backend side of the TUI's `/login` and `/logout`: the same `AuthFlow` the
//! CLI commands use, plus hot-reloading of the running provider.

use std::sync::Arc;

use async_trait::async_trait;
use mot_providers::anthropic::AnthropicProvider;
use mot_providers::{AuthFlow, AuthStatus, ConfiguredProvider, CredentialKind, ProviderAuth};
use mot_tui::{AuthEntry, AuthSource, CredentialKind as UiKind, OAuthStart};

/// Something that re-reads its credentials after a login or logout.
#[async_trait]
pub trait Reload: Send + Sync {
    async fn reload(&self);
}

#[async_trait]
impl Reload for AnthropicProvider {
    async fn reload(&self) {
        self.reload_credentials().await;
    }
}

type Env = Box<dyn Fn(&str) -> Option<String> + Send + Sync>;

pub struct AuthService {
    flow: Arc<AuthFlow>,
    reload: Arc<dyn Reload>,
    env: Env,
    open_browser: fn(&str) -> bool,
    /// Configured providers and where their credentials may come from.
    configured: Vec<ConfiguredProvider>,
    /// Providers that offer the browser login.
    oauth: Vec<String>,
}

impl AuthService {
    pub fn new(flow: Arc<AuthFlow>, reload: Arc<dyn Reload>) -> Self {
        Self {
            flow,
            reload,
            env: Box::new(|k| std::env::var(k).ok()),
            open_browser: crate::browser::open,
            configured: Vec::new(),
            oauth: vec!["anthropic".to_string()],
        }
    }

    /// The providers from `config.toml`: listed even when signed out, with
    /// their own environment variables, and `oauth` ones may use the browser login.
    pub fn with_providers(
        mut self,
        configured: Vec<ConfiguredProvider>,
        oauth: Vec<String>,
    ) -> Self {
        self.configured = configured;
        self.oauth = oauth;
        self
    }

    fn check_oauth(&self, provider: &str) -> Result<(), String> {
        if self.oauth.iter().any(|p| p == provider) {
            Ok(())
        } else {
            Err(format!("OAuth login is not available for {provider}"))
        }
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

    /// Current source of each provider's credentials (keyring IO runs off the
    /// async workers).
    pub async fn entries(self: &Arc<Self>) -> Vec<AuthEntry> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.entries_blocking())
            .await
            .unwrap_or_default()
    }

    fn entries_blocking(&self) -> Vec<AuthEntry> {
        self.flow
            .auth_status_for(&self.env, &self.configured)
            .iter()
            .map(entry)
            .collect()
    }

    pub async fn save_api_key(
        self: &Arc<Self>,
        provider: &str,
        key: &str,
    ) -> Result<Vec<AuthEntry>, String> {
        let (this, provider, key) = (self.clone(), provider.to_string(), key.to_string());
        tokio::task::spawn_blocking(move || this.flow.save_api_key(&provider, &key))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        Ok(self.after_change().await)
    }

    /// Start the browser login; opens the URL best-effort.
    pub async fn begin_oauth(self: &Arc<Self>, provider: &str) -> Result<OAuthStart, String> {
        self.check_oauth(provider)?;
        let start = self
            .flow
            .begin_anthropic_oauth()
            .map_err(|e| e.to_string())?;
        let (open, url) = (self.open_browser, start.auth_url.clone());
        // Launching a browser can take a moment; the URL is shown regardless.
        let _ = tokio::task::spawn_blocking(move || open(&url)).await;
        Ok(OAuthStart {
            auth_url: start.auth_url,
            verifier: start.verifier,
            state: start.state,
        })
    }

    pub async fn complete_oauth(
        self: &Arc<Self>,
        provider: &str,
        start: &OAuthStart,
        pasted: &str,
    ) -> Result<Vec<AuthEntry>, String> {
        self.check_oauth(provider)?;
        self.flow
            .complete_anthropic_oauth(provider, &start.verifier, &start.state, pasted)
            .await
            .map_err(|e| e.to_string())?;
        Ok(self.after_change().await)
    }

    pub async fn logout(self: &Arc<Self>, provider: &str) -> Result<Vec<AuthEntry>, String> {
        let (this, provider) = (self.clone(), provider.to_string());
        tokio::task::spawn_blocking(move || this.flow.logout(&provider))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        Ok(self.after_change().await)
    }

    /// Make the running provider see the change, then report the new state.
    async fn after_change(self: &Arc<Self>) -> Vec<AuthEntry> {
        self.reload.reload().await;
        self.entries().await
    }
}

fn entry(row: &ProviderAuth) -> AuthEntry {
    let kind = |k: CredentialKind| match k {
        CredentialKind::OAuth => UiKind::OAuth,
        CredentialKind::ApiKey => UiKind::ApiKey,
    };
    AuthEntry {
        provider: row.provider.clone(),
        source: match &row.status {
            AuthStatus::Keyring(k) => AuthSource::Keyring(kind(*k)),
            AuthStatus::Env { .. } => AuthSource::Env,
            AuthStatus::Unauthenticated => AuthSource::None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mot_providers::{CredentialStore, MemoryBackend, StoredCredential};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct Counter(AtomicUsize);

    #[async_trait]
    impl Reload for Counter {
        async fn reload(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn service(env: &'static [(&'static str, &'static str)]) -> (Arc<AuthService>, Arc<Counter>) {
        let store = CredentialStore::with_backend(Arc::new(MemoryBackend::default()));
        let counter = Arc::new(Counter::default());
        let service = AuthService::new(Arc::new(AuthFlow::new(store)), counter.clone())
            .with_env(move |k| {
                env.iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| v.to_string())
            })
            .with_browser(|_| true);
        (Arc::new(service), counter)
    }

    fn source(entries: &[AuthEntry], provider: &str) -> AuthSource {
        entries
            .iter()
            .find(|e| e.provider == provider)
            .unwrap_or_else(|| panic!("no entry for {provider}: {entries:?}"))
            .source
            .clone()
    }

    #[tokio::test]
    async fn saving_a_key_reloads_the_provider_and_reports_the_new_source() {
        let (svc, reloads) = service(&[]);
        assert_eq!(source(&svc.entries().await, "anthropic"), AuthSource::None);

        let entries = svc
            .save_api_key("anthropic", " sk-ant-api03-k ")
            .await
            .unwrap();
        assert_eq!(
            source(&entries, "anthropic"),
            AuthSource::Keyring(UiKind::ApiKey)
        );
        assert_eq!(reloads.0.load(Ordering::SeqCst), 1);
        assert_eq!(
            svc.flow.store().get("anthropic").unwrap(),
            Some(StoredCredential::ApiKey {
                key: "sk-ant-api03-k".into()
            })
        );
    }

    #[tokio::test]
    async fn logout_reloads_and_flips_the_badge_to_no_auth() {
        let (svc, reloads) = service(&[]);
        svc.save_api_key("anthropic", "k").await.unwrap();
        let entries = svc.logout("anthropic").await.unwrap();
        assert_eq!(source(&entries, "anthropic"), AuthSource::None);
        assert_eq!(reloads.0.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn environment_credentials_show_as_env_and_survive_logout() {
        let (svc, _) = service(&[("ANTHROPIC_API_KEY", "sk-ant-api03-e")]);
        svc.save_api_key("anthropic", "k").await.unwrap();
        assert_eq!(source(&svc.entries().await, "anthropic"), AuthSource::Env);
        let entries = svc.logout("anthropic").await.unwrap();
        assert_eq!(source(&entries, "anthropic"), AuthSource::Env);
    }

    #[tokio::test]
    async fn invalid_input_is_an_error_string_and_changes_nothing() {
        let (svc, reloads) = service(&[]);
        assert!(svc.save_api_key("anthropic", "   ").await.is_err());
        assert!(svc.save_api_key("not valid!", "k").await.is_err());
        assert_eq!(reloads.0.load(Ordering::SeqCst), 0);
        assert_eq!(source(&svc.entries().await, "anthropic"), AuthSource::None);
    }

    #[tokio::test]
    async fn oauth_begin_opens_the_browser_and_only_exists_for_anthropic() {
        static OPENED: AtomicUsize = AtomicUsize::new(0);
        let store = CredentialStore::with_backend(Arc::new(MemoryBackend::default()));
        let svc = Arc::new(
            AuthService::new(Arc::new(AuthFlow::new(store)), Arc::new(Counter::default()))
                .with_browser(|url| {
                    assert!(url.starts_with("https://claude.ai/oauth/authorize?"));
                    OPENED.fetch_add(1, Ordering::SeqCst);
                    true
                }),
        );
        let start = svc.begin_oauth("anthropic").await.unwrap();
        assert_eq!(OPENED.load(Ordering::SeqCst), 1);
        assert!(start.auth_url.contains(&format!("state={}", start.state)));

        assert!(svc.begin_oauth("gateway").await.is_err());
        assert!(svc.complete_oauth("gateway", &start, "c#s").await.is_err());
        // A forged state fails locally, before any network access.
        let err = svc
            .complete_oauth("anthropic", &start, "code#forged")
            .await
            .unwrap_err();
        assert!(err.contains("does not match"), "{err}");
    }
}
