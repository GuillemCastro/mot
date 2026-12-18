//! The named providers behind [`ProviderResolver`].
//!
//! [`ProviderRegistry`] is built from `[providers.*]` alone: there are no
//! built-in providers, `mot login` adds them. It constructs each provider the first time it is asked for
//! (keyring access never happens at startup) and keeps it. The agent, `/model`
//! and the web tools all reach providers through it, by name.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{Result, bail};
use async_trait::async_trait;
use mot_core::{ModelInfo, ModelRef, ModelRefError, Provider, ProviderError, ProviderResolver};
use mot_providers::anthropic::AnthropicProvider;
use mot_providers::credentials::{env_vars, normalize_provider};
use mot_providers::openai::{self, ModelOverride, OpenAiProvider};
use mot_providers::{AuthFlow, AuthStatus, ConfiguredProvider, CredentialStore};

use crate::config::{AuthMode, Kind, ModelConfig, ProviderConfig, WireApi};

/// What to tell a user who has no provider yet.
pub const NO_PROVIDERS: &str = "no providers are configured. Run `mot login` to add one";

type Env = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// Parse `id` as `<provider>/<model>` against the known provider `names`.
/// `source` says where the id came from (`--model`, a config key) for the error.
pub fn parse_model(names: &[String], id: &str, source: &str) -> Result<ModelRef, String> {
    let model: ModelRef = match id.parse() {
        Ok(model) => model,
        Err(ModelRefError::MissingProvider(_)) => {
            return Err(format!(
                "{source} {id:?} has no provider. Use <provider>/<model>, e.g. {}/{}",
                names.first().map_or("<provider>", String::as_str),
                id.trim_matches('/')
            ));
        }
        Err(e) => return Err(format!("{source} {e}")),
    };
    if names.is_empty() {
        return Err(format!("{source} {id:?}: {NO_PROVIDERS}"));
    }
    if !names.contains(&model.provider) {
        return Err(format!(
            "{source} {id:?}: unknown provider {:?}. Configured providers: {}",
            model.provider,
            names.join(", ")
        ));
    }
    Ok(model)
}

/// Whether `model` can be switched to now: its provider exists and has
/// credentials. A failure leaves the caller's current model untouched.
pub async fn validate_switch(
    providers: &dyn ProviderResolver,
    model: &ModelRef,
) -> Result<(), String> {
    providers
        .resolve(&model.provider)
        .await
        .map(drop)
        .map_err(|e| e.to_string())
}

/// Every usable provider's models: the ones that can be resolved, i.e. that
/// are signed in. Each keeps its bare id and names its provider.
pub async fn list_models(providers: &Arc<dyn ProviderResolver>) -> Result<Vec<ModelInfo>, String> {
    let mut tasks = Vec::new();
    for name in providers.names() {
        let providers = providers.clone();
        tasks.push(tokio::spawn(async move {
            let provider = providers.resolve(&name).await.ok()?;
            let models = provider.list_models().await.ok()?;
            Some((name, models))
        }));
    }
    let mut all = Vec::new();
    for task in tasks {
        if let Ok(Some((name, models))) = task.await {
            all.extend(models.into_iter().map(|m| ModelInfo {
                provider: name.clone(),
                ..m
            }));
        }
    }
    if all.is_empty() {
        return Err(format!(
            "no models available: sign in to a provider with `mot login <name>` or /login ({})",
            providers.names().join(", ")
        ));
    }
    Ok(all)
}

/// A live provider and the capabilities the CLI needs beyond [`Provider`].
#[derive(Clone)]
enum Built {
    Anthropic(Arc<AnthropicProvider>),
    OpenAi(Arc<OpenAiProvider>),
}

impl Built {
    fn provider(&self) -> Arc<dyn Provider> {
        match self {
            Self::Anthropic(p) => p.clone(),
            Self::OpenAi(p) => p.clone(),
        }
    }

    /// Why this provider cannot serve requests (how to sign in), if it cannot.
    async fn problem(&self) -> Option<String> {
        match self {
            Self::Anthropic(p) => p.auth_problem().await,
            Self::OpenAi(p) => p.auth_problem().await,
        }
    }

    async fn reload(&self) {
        match self {
            Self::Anthropic(p) => p.reload_credentials().await,
            Self::OpenAi(p) => p.reload_credentials().await,
        }
    }
}

/// Models one provider offers, and why it fell back to its built-in list.
pub struct Listing {
    pub provider: String,
    pub models: Vec<ModelInfo>,
    pub note: Option<String>,
}

pub struct ProviderRegistry {
    /// Grows when `/login` adds a provider.
    specs: Mutex<BTreeMap<String, ProviderConfig>>,
    store: CredentialStore,
    env: Env,
    built: Mutex<HashMap<String, Built>>,
}

impl ProviderRegistry {
    /// The configured providers.
    pub fn new(
        configured: BTreeMap<String, ProviderConfig>,
        store: CredentialStore,
    ) -> Result<Self> {
        let mut specs = BTreeMap::new();
        for (name, spec) in configured {
            if normalize_provider(&name).ok().as_deref() != Some(name.as_str()) {
                bail!(
                    "providers.{name}: invalid name. Use lowercase letters, digits, '.', '_' or '-' \
                     (no '/')"
                );
            }
            if spec.kind != Kind::OpenAi && (spec.wire_api.is_some() || spec.auth.is_some()) {
                bail!("providers.{name}: wire_api and auth apply to kind = \"openai\" only");
            }
            specs.insert(name, spec);
        }
        Ok(Self {
            specs: Mutex::new(specs),
            store,
            env: Arc::new(|k| std::env::var(k).ok()),
            built: Mutex::default(),
        })
    }

    #[cfg(test)]
    pub(crate) fn with_env(
        mut self,
        env: impl Fn(&str) -> Option<String> + Send + Sync + 'static,
    ) -> Self {
        self.env = Arc::new(env);
        self
    }

    pub fn kind(&self, name: &str) -> Option<Kind> {
        lock(&self.specs).get(name).map(|s| s.kind)
    }

    /// Add a provider while running. The name must be valid and free.
    pub fn add(&self, name: &str, spec: ProviderConfig) -> Result<(), String> {
        if normalize_provider(name).ok().as_deref() != Some(name) {
            return Err(format!("invalid provider name {name:?}"));
        }
        match lock(&self.specs).entry(name.to_string()) {
            std::collections::btree_map::Entry::Occupied(_) => {
                Err(format!("provider {name:?} already exists"))
            }
            std::collections::btree_map::Entry::Vacant(v) => {
                v.insert(spec);
                Ok(())
            }
        }
    }

    /// Whether `name` is an OpenAI-compatible server: `openai` with a `base_url`.
    pub fn is_compatible(&self, name: &str) -> bool {
        lock(&self.specs)
            .get(name)
            .is_some_and(|s| s.kind == Kind::OpenAi && s.base_url.is_some())
    }

    /// The model to start with when none is named: the first provider's
    /// default, or `None` when nothing is configured.
    pub fn default_model(&self) -> Option<ModelRef> {
        lock(&self.specs)
            .iter()
            .next()
            .map(|(name, s)| ModelRef::new(name, s.kind.default_model()))
    }

    /// Environment variables that authenticate `name`, highest priority first.
    pub fn env_vars(&self, name: &str) -> Vec<String> {
        match lock(&self.specs)
            .get(name)
            .and_then(|s| s.api_key_env.clone())
        {
            Some(var) => vec![var],
            None => env_vars(name),
        }
    }

    pub fn configured(&self) -> Vec<ConfiguredProvider> {
        self.names()
            .into_iter()
            .map(|name| ConfiguredProvider {
                env_vars: self.env_vars(&name),
                id: name,
            })
            .collect()
    }

    /// Check a `<provider>/<model>` id from `source` (a flag or a config key).
    pub fn check_model(&self, id: &str, source: &str) -> Result<ModelRef> {
        parse_model(&self.names(), id, source).map_err(anyhow::Error::msg)
    }

    /// Capabilities from config without resolving credentials or building clients.
    pub fn supports_web(&self, name: &str, fetch: bool) -> bool {
        lock(&self.specs).get(name).is_some_and(|s| match s.kind {
            Kind::Anthropic => !fetch || s.kind.supports_web_fetch(),
            Kind::OpenAi => {
                let official = official_openai(s);
                (!fetch || official) && s.web_search.unwrap_or(official)
            }
        })
    }

    /// OpenAI search never uses the active chat model. Custom endpoints
    /// must name a search-capable model explicitly.
    pub fn web_model(&self, name: &str, active: &ModelRef) -> String {
        let specs = lock(&self.specs);
        let Some(spec) = specs.get(name) else {
            return String::new();
        };
        if let Some(model) = &spec.web_search_model {
            return model.clone();
        }
        match spec.kind {
            Kind::OpenAi if !official_openai(spec) => String::new(),
            Kind::Anthropic if active.provider == name => active.model.clone(),
            kind => kind.default_web_model().to_string(),
        }
    }

    // ---- building -------------------------------------------------------------

    async fn build(&self, name: &str) -> Result<Built, ProviderError> {
        if let Some(built) = lock(&self.built).get(name) {
            return Ok(built.clone());
        }
        let spec = lock(&self.specs).get(name).cloned();
        let Some(spec) = spec else {
            return Err(ProviderError::Request(format!(
                "unknown provider {name:?}. Configured providers: {}",
                self.names().join(", ")
            )));
        };
        let (id, store) = (name.to_string(), self.store.clone());
        // Resolving credentials reads the OS keyring.
        let built = tokio::task::spawn_blocking(move || build(&id, &spec, store))
            .await
            .map_err(|e| ProviderError::Request(format!("cannot start provider {name}: {e}")))?;
        Ok(lock(&self.built)
            .entry(name.to_string())
            .or_insert(built)
            .clone())
    }

    // ---- model discovery ------------------------------------------------------

    /// Providers worth listing: the signed-in ones, or all of them when none is.
    async fn listed(&self) -> Vec<String> {
        let all = self.names();
        let (flow, configured, env) = (
            AuthFlow::new(self.store.clone()),
            self.configured(),
            self.env.clone(),
        );
        let rows = tokio::task::spawn_blocking(move || flow.auth_status_for(&*env, &configured))
            .await
            .unwrap_or_default();
        let signed_in: Vec<String> = rows
            .into_iter()
            .filter(|r| r.status != AuthStatus::Unauthenticated && all.contains(&r.provider))
            .map(|r| r.provider)
            .collect();
        if signed_in.is_empty() { all } else { signed_in }
    }

    /// Every listed provider's models, with why a provider showed its built-in
    /// list instead of the live one.
    pub async fn discover(&self) -> Vec<Listing> {
        let mut listings = Vec::new();
        for name in self.listed().await {
            let (models, note) = match self.build(&name).await {
                Err(e) => (Vec::new(), Some(e.to_string())),
                Ok(Built::Anthropic(p)) => match p.fetch_models().await {
                    Ok(models) if !models.is_empty() => (models, None),
                    Ok(_) => (
                        p.builtin_models(),
                        Some("no models returned; showing the built-in list".to_string()),
                    ),
                    Err(e) => (
                        p.builtin_models(),
                        Some(format!(
                            "live model list unavailable ({e}); showing the built-in list"
                        )),
                    ),
                },
                Ok(Built::OpenAi(p)) if p.discovers_models() => match p.fetch_models().await {
                    Ok(models) if !models.is_empty() => (models, None),
                    Ok(_) => (
                        Vec::new(),
                        Some("the server lists no models. Model ids can be typed".to_string()),
                    ),
                    Err(e) => {
                        let configured = p.builtin_models();
                        let shown = if configured.is_empty() {
                            "Model ids can be typed"
                        } else if p.is_chatgpt() {
                            "Showing the built-in list"
                        } else {
                            "Showing the models from config"
                        };
                        (
                            configured,
                            Some(format!("live model list unavailable ({e}). {shown}")),
                        )
                    }
                },
                Ok(Built::OpenAi(p)) => (
                    p.builtin_models(),
                    Some("showing the built-in list. Other model ids can be typed".to_string()),
                ),
            };
            let models = models
                .into_iter()
                .map(|m| ModelInfo {
                    provider: name.clone(),
                    ..m
                })
                .collect();
            listings.push(Listing {
                provider: name,
                models,
                note,
            });
        }
        listings
    }
}

fn build(name: &str, spec: &ProviderConfig, store: CredentialStore) -> Built {
    match spec.kind {
        Kind::Anthropic => {
            let mut p = AnthropicProvider::named(name, store);
            if let Some(var) = &spec.api_key_env {
                p = p.with_env_vars(vec![var.clone()]);
            }
            if let Some(url) = &spec.base_url {
                p = p.with_base_url(url);
            }
            Built::Anthropic(Arc::new(p))
        }
        Kind::OpenAi => {
            let mut p = OpenAiProvider::named(name, store);
            if let Some(enabled) = spec.web_search {
                p = p.with_web_search(enabled);
            }
            if let Some(var) = &spec.api_key_env {
                p = p.with_env_vars(vec![var.clone()]);
            }
            if let Some(url) = &spec.base_url {
                p = p.with_base_url(url);
            }
            if let Some(wire) = spec.wire_api {
                p = p.with_wire_api(match wire {
                    WireApi::Responses => openai::WireApi::Responses,
                    WireApi::Chat => openai::WireApi::Chat,
                });
            }
            if spec.auth == Some(AuthMode::None) {
                p = p.without_auth();
            }
            if !spec.models.is_empty() {
                p = p.with_model_overrides(model_overrides(&spec.models));
            }
            Built::OpenAi(Arc::new(p))
        }
    }
}

fn model_overrides(models: &BTreeMap<String, ModelConfig>) -> BTreeMap<String, ModelOverride> {
    models
        .iter()
        .map(|(id, m)| {
            (
                id.clone(),
                ModelOverride {
                    context_window: m.context_window,
                    max_output_tokens: m.max_output_tokens,
                },
            )
        })
        .collect()
}

fn official_openai(spec: &ProviderConfig) -> bool {
    spec.base_url
        .as_deref()
        .is_none_or(|url| url.trim_end_matches('/') == openai::DEFAULT_BASE_URL)
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

#[async_trait]
impl ProviderResolver for ProviderRegistry {
    /// The provider called `name`, built on first use. A provider with no
    /// credentials is an `Auth` error that says how to sign in.
    async fn resolve(&self, name: &str) -> Result<Arc<dyn Provider>, ProviderError> {
        let built = self.build(name).await?;
        match built.problem().await {
            Some(problem) => Err(ProviderError::Auth(problem)),
            None => Ok(built.provider()),
        }
    }

    fn names(&self) -> Vec<String> {
        lock(&self.specs).keys().cloned().collect()
    }
}

impl ProviderRegistry {
    /// After a login or logout, built providers re-read their credentials.
    pub async fn reload(&self) {
        let built: Vec<Built> = lock(&self.built).values().cloned().collect();
        for b in built {
            b.reload().await;
        }
    }
}

/// Resolvers over fixed providers, for tests elsewhere in this crate.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use mot_providers::{MemoryBackend, StoredCredential};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[derive(Default)]
    pub struct Fixed(BTreeMap<String, Result<Arc<dyn Provider>, String>>);

    impl Fixed {
        pub fn with(mut self, name: &str, provider: Arc<dyn Provider>) -> Self {
            self.0.insert(name.into(), Ok(provider));
            self
        }

        /// A provider that exists but cannot be used (e.g. not signed in).
        pub fn failing(mut self, name: &str, message: &str) -> Self {
            self.0.insert(name.into(), Err(message.into()));
            self
        }

        pub fn only(name: &str, provider: Arc<dyn Provider>) -> Arc<dyn ProviderResolver> {
            Arc::new(Self::default().with(name, provider))
        }
    }

    #[async_trait]
    impl ProviderResolver for Fixed {
        async fn resolve(&self, name: &str) -> Result<Arc<dyn Provider>, ProviderError> {
            match self.0.get(name) {
                Some(Ok(p)) => Ok(p.clone()),
                Some(Err(m)) => Err(ProviderError::Auth(m.clone())),
                None => Err(ProviderError::Request(format!("unknown provider {name:?}"))),
            }
        }

        fn names(&self) -> Vec<String> {
            self.0.keys().cloned().collect()
        }
    }
    /// One request as the fake server saw it.
    #[derive(Debug, Clone)]
    pub struct Seen {
        pub path: String,
        pub api_key: Option<String>,
        pub body: serde_json::Value,
    }

    /// Answers every request with `status`/`body` and records them.
    pub struct Server {
        pub url: String,
        seen: Arc<Mutex<Vec<Seen>>>,
    }

    impl Server {
        pub async fn start(status: &'static str, body: &'static str) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let seen = Arc::new(Mutex::new(Vec::new()));
            let log = seen.clone();
            tokio::spawn(async move {
                loop {
                    let Ok((mut sock, _)) = listener.accept().await else {
                        return;
                    };
                    let log = log.clone();
                    tokio::spawn(async move {
                        let mut buf = Vec::new();
                        let mut chunk = [0u8; 4096];
                        let (head_end, len) = loop {
                            let n = sock.read(&mut chunk).await.unwrap_or(0);
                            if n == 0 {
                                return;
                            }
                            buf.extend_from_slice(&chunk[..n]);
                            if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                let head = String::from_utf8_lossy(&buf[..i]).to_ascii_lowercase();
                                let len = head
                                    .lines()
                                    .find_map(|l| l.strip_prefix("content-length:"))
                                    .and_then(|v| v.trim().parse::<usize>().ok())
                                    .unwrap_or(0);
                                break (i + 4, len);
                            }
                        };
                        while buf.len() < head_end + len {
                            let n = sock.read(&mut chunk).await.unwrap_or(0);
                            if n == 0 {
                                break;
                            }
                            buf.extend_from_slice(&chunk[..n]);
                        }
                        let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
                        let path = head
                            .lines()
                            .next()
                            .and_then(|l| l.split(' ').nth(1))
                            .unwrap_or("")
                            .to_string();
                        let api_key = head.lines().find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("x-api-key:")
                                .map(|v| v.trim().to_string())
                        });
                        let sent = serde_json::from_slice(&buf[head_end..]).unwrap_or_default();
                        lock(&log).push(Seen {
                            path,
                            api_key,
                            body: sent,
                        });
                        let resp = format!(
                            "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                        let _ = sock.shutdown().await;
                    });
                }
            });
            Self { url, seen }
        }

        pub fn requests(&self) -> Vec<Seen> {
            lock(&self.seen).clone()
        }
    }

    pub const MODELS: &str = r#"{"data":[{"type":"model","id":"claude-x","display_name":"Claude X","max_input_tokens":1000,"max_tokens":500,"lifecycle":"active"}],"has_more":false}"#;

    pub fn spec(base: Option<&str>, web_model: Option<&str>) -> ProviderConfig {
        ProviderConfig {
            kind: Kind::Anthropic,
            base_url: base.map(str::to_string),
            api_key_env: None,
            web_search_model: web_model.map(str::to_string),
            web_search: None,
            wire_api: None,
            auth: None,
            models: Default::default(),
        }
    }

    /// A registry over an in-memory keyring holding the given `(name, key)`
    /// API-key logins, ignoring the real environment.
    pub fn registry(
        specs: &[(&str, ProviderConfig)],
        logins: &[(&str, &str)],
    ) -> (Arc<ProviderRegistry>, CredentialStore) {
        let store = CredentialStore::with_backend(Arc::new(MemoryBackend::default()));
        for (name, key) in logins {
            store
                .set(
                    name,
                    &StoredCredential::ApiKey {
                        key: key.to_string(),
                    },
                )
                .unwrap();
        }
        let configured = specs
            .iter()
            .map(|(n, s)| (n.to_string(), s.clone()))
            .collect();
        let registry = ProviderRegistry::new(configured, store.clone())
            .unwrap()
            .with_env(|_| None);
        (Arc::new(registry), store)
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;
    use mot_core::{ChatRequest, Message};
    use mot_providers::StoredCredential;

    /// Send one chat request to provider `name` with the bare `model`.
    async fn ask(r: &ProviderRegistry, name: &str, model: &str) -> String {
        let provider = match r.resolve(name).await {
            Ok(p) => p,
            Err(e) => return e.to_string(),
        };
        let messages = [Message::user("hi")];
        let request = ChatRequest {
            model,
            system: None,
            messages: &messages,
            tools: &[],
            max_tokens: Some(100),
            thinking: Default::default(),
            session_id: None,
        };
        match provider.stream(request).await {
            Ok(_) => "ok".to_string(),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn provider_names_must_be_valid_and_nothing_exists_unless_configured() {
        let (r, store) = registry(&[("work-claude", spec(None, None))], &[]);
        assert_eq!(r.names(), ["work-claude"]);
        let (none, _) = registry(&[], &[]);
        assert!(none.names().is_empty() && none.default_model().is_none());
        assert_eq!(
            r.default_model(),
            Some(ModelRef::new(
                "work-claude",
                Kind::Anthropic.default_model()
            ))
        );
        for bad in ["a/b", "Work", "has space", ""] {
            let err =
                ProviderRegistry::new([(bad.to_string(), spec(None, None))].into(), store.clone())
                    .err()
                    .unwrap()
                    .to_string();
            assert!(err.contains("invalid name"), "{bad}: {err}");
        }
    }

    #[test]
    fn without_any_provider_a_model_id_says_to_log_in() {
        let (r, _) = registry(&[], &[]);
        let err = r.check_model("a/b", "--model").unwrap_err().to_string();
        assert!(err.contains("mot login"), "{err}");
    }

    #[test]
    fn model_ids_are_checked_against_the_configured_names() {
        let (r, _) = registry(&[("work", spec(None, None))], &[]);
        assert_eq!(
            r.check_model("work/vendor/m", "--model").unwrap(),
            ModelRef::new("work", "vendor/m")
        );
        let err = r
            .check_model("claude-x", "--model")
            .unwrap_err()
            .to_string();
        assert_eq!(
            err,
            "--model \"claude-x\" has no provider. Use <provider>/<model>, e.g. work/claude-x"
        );
        let err = r
            .check_model("nope/claude-x", "config.toml model")
            .unwrap_err()
            .to_string();
        assert!(
            err.starts_with("config.toml model \"nope/claude-x\": unknown provider \"nope\"")
                && err.contains("Configured providers: work"),
            "{err}"
        );
        let err = r.check_model("work/", "--model").unwrap_err().to_string();
        assert!(err.contains("no model after the provider"), "{err}");
    }

    #[tokio::test]
    async fn providers_are_built_lazily_and_then_reused() {
        let (r, _) = registry(&[("work", spec(None, None))], &[("work", "k")]);
        assert!(lock(&r.built).is_empty(), "nothing is built up front");
        let first = r.resolve("work").await.unwrap();
        assert_eq!(lock(&r.built).keys().collect::<Vec<_>>(), ["work"]);
        let second = r.resolve("work").await.unwrap();
        assert!(Arc::ptr_eq(&first, &second), "the same instance is reused");
    }

    #[tokio::test]
    async fn resolving_an_unknown_name_lists_the_configured_ones() {
        let (r, _) = registry(&[("work", spec(None, None))], &[]);
        let err = r.resolve("nope").await.err().unwrap().to_string();
        assert!(
            err.contains("unknown provider \"nope\"") && err.contains("work"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn a_signed_out_provider_does_not_resolve_until_it_signs_in() {
        let (r, store) = registry(&[("work", spec(None, None))], &[]);
        let err = r.resolve("work").await.err().unwrap();
        assert!(matches!(err, ProviderError::Auth(_)), "{err}");
        assert!(err.to_string().contains("mot login work"), "{err}");

        store
            .set("work", &StoredCredential::ApiKey { key: "k".into() })
            .unwrap();
        r.reload().await;
        assert!(r.resolve("work").await.is_ok(), "reload picks up the login");
        // Signing out again is picked up too.
        store.delete("work").unwrap();
        r.reload().await;
        assert!(r.resolve("work").await.is_err());
    }

    #[tokio::test]
    async fn each_name_reaches_its_own_endpoint_with_its_own_credentials() {
        let (a, b) = (
            Server::start("500 Internal Server Error", "{}").await,
            Server::start("500 Internal Server Error", "{}").await,
        );
        let (r, _) = registry(
            &[
                ("work", spec(Some(&a.url), None)),
                ("personal", spec(Some(&b.url), None)),
            ],
            &[
                ("work", "sk-ant-api03-work"),
                ("personal", "sk-ant-api03-me"),
            ],
        );
        ask(&r, "work", "claude-x").await;
        ask(&r, "personal", "claude-y").await;
        let (ra, rb) = (a.requests(), b.requests());
        assert_eq!((ra.len(), rb.len()), (1, 1));
        assert_eq!(ra[0].path, "/v1/messages");
        assert_eq!(ra[0].api_key.as_deref(), Some("sk-ant-api03-work"));
        assert_eq!(ra[0].body["model"], "claude-x");
        assert_eq!(rb[0].api_key.as_deref(), Some("sk-ant-api03-me"));
        assert_eq!(rb[0].body["model"], "claude-y");
    }

    #[tokio::test]
    async fn switching_validates_the_provider_before_committing() {
        let (r, _) = registry(
            &[("work", spec(None, None)), ("idle", spec(None, None))],
            &[("work", "k")],
        );
        let to = |p: &str| ModelRef::new(p, "claude-x");
        assert_eq!(validate_switch(&*r, &to("work")).await, Ok(()));
        let err = validate_switch(&*r, &to("idle")).await.unwrap_err();
        assert!(err.contains("mot login idle"), "{err}");
        let err = validate_switch(&*r, &to("nope")).await.unwrap_err();
        assert!(err.contains("unknown provider \"nope\""), "{err}");
    }

    #[tokio::test]
    async fn listing_shows_prefixed_ids_for_signed_in_providers_only() {
        let server = Server::start("200 OK", MODELS).await;
        let (r, _) = registry(
            &[
                ("work", spec(Some(&server.url), None)),
                ("idle", spec(Some("http://127.0.0.1:9"), None)),
            ],
            &[("work", "sk-ant-api03-w")],
        );
        let resolver: Arc<dyn ProviderResolver> = r;
        let models = list_models(&resolver).await.unwrap();
        assert_eq!(models.len(), 1, "signed-out providers are skipped");
        assert_eq!(models[0].id, "claude-x", "the id stays bare");
        assert_eq!(models[0].provider, "work");
        assert_eq!(models[0].model_ref(), ModelRef::new("work", "claude-x"));
        assert_eq!(models[0].context_window, Some(1000));
        assert_eq!(
            server.requests()[0].api_key.as_deref(),
            Some("sk-ant-api03-w")
        );
    }

    #[tokio::test]
    async fn listing_with_nobody_signed_in_says_how_to_sign_in() {
        let (r, _) = registry(&[("work", spec(None, None))], &[]);
        let resolver: Arc<dyn ProviderResolver> = r;
        let err = list_models(&resolver).await.unwrap_err();
        assert!(err.contains("mot login") && err.contains("work"), "{err}");
    }

    #[tokio::test]
    async fn discovery_reports_why_it_shows_the_built_in_list() {
        let server = Server::start("500 Internal Server Error", "{}").await;
        let (r, _) = registry(&[("work", spec(Some(&server.url), None))], &[("work", "k")]);
        let listings = r.discover().await;
        let work = listings.iter().find(|l| l.provider == "work").unwrap();
        assert!(work.note.as_deref().unwrap().contains("built-in list"));
        assert!(!work.models.is_empty());
        assert!(
            work.models
                .iter()
                .all(|m| m.provider == "work" && !m.id.contains('/'))
        );
    }

    fn local_openai(url: &str) -> ProviderConfig {
        let mut spec = ProviderConfig::of(Kind::OpenAi);
        spec.base_url = Some(url.to_string());
        spec.auth = Some(AuthMode::None);
        spec.models.insert(
            "pinned".into(),
            ModelConfig {
                context_window: Some(8192),
                max_output_tokens: None,
            },
        );
        spec
    }

    #[tokio::test]
    async fn a_custom_openai_endpoint_lists_its_servers_models_and_config_ones() {
        let server = Server::start("200 OK", r#"{"data":[{"id":"qwen3:8b"}]}"#).await;
        let (r, _) = registry(&[("local", local_openai(&server.url))], &[]);
        let listings = r.discover().await;
        let local = listings.iter().find(|l| l.provider == "local").unwrap();
        assert_eq!(local.note, None);
        let ids: Vec<&str> = local.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["qwen3:8b", "pinned"]);
        assert_eq!(local.models[1].context_window, Some(8192));
    }

    #[tokio::test]
    async fn a_down_custom_endpoint_still_shows_the_models_from_config() {
        let server = Server::start("500 Internal Server Error", "{}").await;
        let (r, _) = registry(&[("local", local_openai(&server.url))], &[]);
        let listings = r.discover().await;
        let local = listings.iter().find(|l| l.provider == "local").unwrap();
        let note = local.note.as_deref().unwrap();
        assert!(note.contains("models from config"), "{note}");
        let ids: Vec<&str> = local.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["pinned"]);
    }

    #[tokio::test]
    async fn discovery_with_nobody_signed_in_still_lists_every_provider() {
        let (r, _) = registry(&[("work", spec(Some("http://127.0.0.1:9"), None))], &[]);
        let names: Vec<String> = r.discover().await.into_iter().map(|l| l.provider).collect();
        assert_eq!(names, ["work"]);
    }

    #[test]
    fn the_web_model_is_the_setting_else_the_active_model_else_the_default() {
        let (r, _) = registry(
            &[
                ("pinned", spec(None, Some("claude-haiku-pinned"))),
                ("plain", spec(None, None)),
            ],
            &[],
        );
        let active = ModelRef::new("plain", "claude-big");
        assert_eq!(r.web_model("pinned", &active), "claude-haiku-pinned");
        assert_eq!(r.web_model("plain", &active), "claude-big");
        // A provider that is not active does not borrow the active model.
        let elsewhere = ModelRef::new("pinned", "claude-big");
        assert_eq!(
            r.web_model("plain", &elsewhere),
            Kind::Anthropic.default_web_model()
        );
        assert_eq!(r.web_model("pinned", &elsewhere), "claude-haiku-pinned");
        assert_eq!(r.web_model("ghost", &active), "");
    }

    fn openai_spec() -> ProviderConfig {
        ProviderConfig::of(Kind::OpenAi)
    }

    #[test]
    fn an_openai_provider_starts_on_its_default_model() {
        let (r, _) = registry(&[("openai", openai_spec())], &[]);
        assert_eq!(r.kind("openai"), Some(Kind::OpenAi));
        assert_eq!(
            r.default_model(),
            Some(ModelRef::new("openai", Kind::OpenAi.default_model()))
        );
        assert_eq!(r.env_vars("openai"), ["OPENAI_API_KEY"]);
    }

    #[test]
    fn the_openai_default_models_are_in_the_catalog() {
        let models = mot_providers::openai::OpenAiProvider::new("k").builtin_models();
        for id in [
            Kind::OpenAi.default_model(),
            Kind::OpenAi.default_web_model(),
        ] {
            assert!(models.iter().any(|m| m.id == id), "{id} is not listed");
        }
    }

    #[tokio::test]
    async fn an_openai_provider_without_a_key_says_how_to_sign_in() {
        let (r, store) = registry(&[("openai", openai_spec())], &[]);
        let err = r.resolve("openai").await.err().unwrap();
        assert!(matches!(err, ProviderError::Auth(_)), "{err}");
        assert!(err.to_string().contains("mot login openai"), "{err}");

        store
            .set("openai", &StoredCredential::ApiKey { key: "k".into() })
            .unwrap();
        r.reload().await;
        assert!(r.resolve("openai").await.is_ok());
    }

    #[tokio::test]
    async fn keyless_openai_providers_resolve_without_credentials() {
        let mut spec = openai_spec();
        spec.base_url = Some("http://localhost:1/v1".into());
        spec.auth = Some(AuthMode::None);
        let (r, _) = registry(&[("local", spec)], &[]);
        assert!(r.resolve("local").await.is_ok());
    }

    #[tokio::test]
    async fn a_custom_openai_endpoint_defaults_to_the_chat_wire() {
        let mut spec = openai_spec();
        spec.base_url = Some("http://localhost:1/v1".into());
        spec.auth = Some(AuthMode::None);
        let (r, _) = registry(&[("local", spec.clone())], &[]);
        let err = ask(&r, "local", "m").await;
        assert!(err.contains("/v1/chat/completions"), "{err}");

        spec.wire_api = Some(WireApi::Responses);
        let (r, _) = registry(&[("local", spec)], &[]);
        let err = ask(&r, "local", "m").await;
        assert!(err.contains("/v1/responses"), "{err}");
    }

    #[test]
    fn wire_api_and_auth_belong_to_openai_providers() {
        let store =
            CredentialStore::with_backend(Arc::new(mot_providers::MemoryBackend::default()));
        for edit in [
            (|s: &mut ProviderConfig| s.wire_api = Some(WireApi::Chat)) as fn(&mut ProviderConfig),
            |s| s.auth = Some(AuthMode::None),
        ] {
            let mut spec = spec(None, None);
            edit(&mut spec);
            let err = ProviderRegistry::new([("work".to_string(), spec)].into(), store.clone())
                .err()
                .unwrap()
                .to_string();
            assert!(err.contains("kind = \"openai\""), "{err}");
        }
    }
}
