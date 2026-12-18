//! OpenAI with an API key, over the Responses API (`/responses`) or Chat
//! Completions (`/chat/completions`), both SSE streaming.
//!
//! Also serves OpenAI-compatible servers through
//! [`with_base_url`](OpenAiProvider::with_base_url), where Chat Completions is
//! the default wire. OpenAI-only request fields are sent to the official
//! endpoint only.

mod catalog;
mod chat;
mod efforts;
mod models;
mod request;
mod signature;
mod sse;

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use mot_core::{ChatRequest, ChunkStream, ModelInfo, Provider, ProviderError};

use crate::credentials::{self, CredentialStore};
use crate::http::{error_chain, send};

pub use models::ModelOverride;

/// Account name of the built-in login in the credential store.
pub const PROVIDER_ID: &str = "openai";

pub const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// The request and stream format of an endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireApi {
    /// `POST /responses`.
    Responses,
    /// `POST /chat/completions`.
    Chat,
}

/// What requests authenticate with right now.
enum AuthState {
    Key(String),
    /// Nothing usable was found. The text says how to sign in.
    Missing(String),
}

pub struct OpenAiProvider {
    /// Name of this instance: its keyring account, `Provider::name` and the
    /// `provider` of the models it lists.
    id: String,
    /// Environment variables checked before the keyring, highest priority first.
    env_vars: Vec<String>,
    /// Where keyring logins are read from. `None` for fixed credentials.
    store: Option<CredentialStore>,
    auth: Mutex<AuthState>,
    /// The server needs no key (a local one), so no credentials are sent.
    keyless: bool,
    base_url: String,
    /// `None` picks the endpoint's default (see [`wire_api`](Self::wire_api)).
    wire_api: Option<WireApi>,
    /// Configured limits per model id. Configured ids are always listed.
    overrides: BTreeMap<String, ModelOverride>,
    /// Built on first request so startup never pays for TLS initialization.
    client: OnceLock<reqwest::Client>,
}

impl OpenAiProvider {
    fn with_state(id: String, state: AuthState, store: Option<CredentialStore>) -> Self {
        Self {
            env_vars: credentials::env_vars(&id),
            id,
            store,
            auth: Mutex::new(state),
            keyless: false,
            base_url: DEFAULT_BASE_URL.to_string(),
            wire_api: None,
            overrides: BTreeMap::new(),
            client: OnceLock::new(),
        }
    }

    /// A fixed API key: never reloaded.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self::with_state(
            PROVIDER_ID.to_string(),
            AuthState::Key(api_key.into()),
            None,
        )
    }

    /// A named instance. The key comes from the environment variables derived
    /// from `id` (`<ID>_API_KEY`), then from the keyring entry `id`.
    ///
    /// Never fails: with no key, requests fail with [`ProviderError::Auth`]
    /// telling the user to sign in, so a UI can start and offer to. Reads the
    /// keyring, so call it off the async runtime.
    pub fn named(id: impl Into<String>, store: CredentialStore) -> Self {
        let id = id.into();
        let state = resolve(&id, &credentials::env_vars(&id), &store);
        Self::with_state(id, state, Some(store))
    }

    /// Read the key from these environment variables (highest priority first)
    /// instead of the ones derived from the id, then re-resolve.
    pub fn with_env_vars(mut self, vars: Vec<String>) -> Self {
        self.env_vars = vars;
        if let Some(store) = &self.store {
            *lock(&self.auth) = resolve(&self.id, &self.env_vars, store);
        }
        self
    }

    /// Override the API root (`https://api.openai.com/v1` by default). A
    /// trailing `/` is ignored. Anything but the official root counts as a
    /// custom endpoint: no OpenAI-only request fields and `chat` is the
    /// default wire.
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into().trim_end_matches('/').to_string();
        self
    }

    pub fn with_wire_api(mut self, wire_api: WireApi) -> Self {
        self.wire_api = Some(wire_api);
        self
    }

    /// Limits for these model ids, winning over what the server reports.
    /// Ids the server does not list are listed anyway.
    pub fn with_model_overrides(mut self, overrides: BTreeMap<String, ModelOverride>) -> Self {
        self.overrides = overrides;
        self
    }

    /// For servers that need no key: nothing is ever sent as credentials.
    pub fn without_auth(mut self) -> Self {
        self.keyless = true;
        self
    }

    /// The instance name (keyring account and the `provider` of its models).
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Whether this is the official endpoint, where OpenAI-only features apply.
    fn native(&self) -> bool {
        self.base_url == DEFAULT_BASE_URL
    }

    /// The explicit wire, else `responses` for the official endpoint and
    /// `chat` for any other.
    pub fn wire_api(&self) -> WireApi {
        self.wire_api.unwrap_or(if self.native() {
            WireApi::Responses
        } else {
            WireApi::Chat
        })
    }

    /// Why requests would fail for lack of a key (how to sign in), or `None`
    /// when there is one. Never touches the network.
    pub async fn auth_problem(&self) -> Option<String> {
        if self.keyless {
            return None;
        }
        match &*lock(&self.auth) {
            AuthState::Missing(reason) => Some(reason.clone()),
            AuthState::Key(_) => None,
        }
    }

    /// Re-resolve the key, e.g. after `login` or `logout` while running. No
    /// effect on providers built with [`new`](Self::new).
    pub async fn reload_credentials(&self) {
        let Some(store) = self.store.clone() else {
            return;
        };
        let (id, vars) = (self.id.clone(), self.env_vars.clone());
        if let Ok(state) = tokio::task::spawn_blocking(move || resolve(&id, &vars, &store)).await {
            *lock(&self.auth) = state;
        }
    }

    /// The models offered in pickers without asking the server: the built-in
    /// catalog on the official endpoint, plus configured models. Other ids
    /// can be typed.
    pub fn builtin_models(&self) -> Vec<ModelInfo> {
        models::merge(self.catalog_models(), &self.overrides, &self.id)
    }

    /// Whether [`fetch_models`](Self::fetch_models) asks the server. Only
    /// custom endpoints: the official list is huge and mostly not chat models.
    pub fn discovers_models(&self) -> bool {
        !self.native()
    }

    /// A custom endpoint's live list (`GET {base_url}/models`), unfiltered,
    /// with configured overrides applied and configured models appended. The
    /// official endpoint returns [`builtin_models`](Self::builtin_models).
    pub async fn fetch_models(&self) -> Result<Vec<ModelInfo>, ProviderError> {
        if !self.discovers_models() {
            return Ok(self.builtin_models());
        }
        let mut rb = self
            .client()?
            .get(format!("{}/models", self.base_url))
            .timeout(Duration::from_secs(10));
        if let Some(key) = self.api_key()? {
            rb = rb.bearer_auth(key);
        }
        let text = send(rb)
            .await?
            .text()
            .await
            .map_err(|e| ProviderError::Request(error_chain(&e)))?;
        let listed = models::parse(&text, &self.id)?;
        Ok(models::merge(listed, &self.overrides, &self.id))
    }

    fn catalog_models(&self) -> Vec<ModelInfo> {
        if !self.native() {
            return Vec::new();
        }
        catalog::MODELS
            .iter()
            .filter(|m| m.listed)
            .map(|m| ModelInfo {
                id: m.id.to_string(),
                display_name: m.name.to_string(),
                provider: self.id.clone(),
                context_window: Some(m.context),
                max_output_tokens: Some(m.max_output),
            })
            .collect()
    }

    fn client(&self) -> Result<&reqwest::Client, ProviderError> {
        if let Some(c) = self.client.get() {
            return Ok(c);
        }
        let client = reqwest::Client::builder()
            .user_agent(concat!("mot/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(15))
            // Idle gap between body chunks. High-effort reasoning can stay
            // silent for minutes before the first event.
            .read_timeout(Duration::from_secs(300))
            .build()
            .map_err(|e| ProviderError::Request(error_chain(&e)))?;
        Ok(self.client.get_or_init(|| client))
    }

    /// The bearer token for a request: `None` for keyless servers.
    fn api_key(&self) -> Result<Option<String>, ProviderError> {
        if self.keyless {
            return Ok(None);
        }
        match &*lock(&self.auth) {
            AuthState::Key(key) => Ok(Some(key.clone())),
            AuthState::Missing(reason) => Err(ProviderError::Auth(reason.clone())),
        }
    }
}

/// Environment, then keyring. Never fails: a missing or unreadable key becomes
/// a state that explains how to sign in.
fn resolve(id: &str, vars: &[String], store: &CredentialStore) -> AuthState {
    resolve_with(id, vars, &|k| std::env::var(k).ok(), store)
}

fn resolve_with(
    id: &str,
    vars: &[String],
    env: &dyn Fn(&str) -> Option<String>,
    store: &CredentialStore,
) -> AuthState {
    let how = format!(
        "run `mot login {id}` (or /login in the TUI), or set {}",
        vars.join(" / ")
    );
    match credentials::resolve_secret_with(id, vars, env, store) {
        Ok(Some(found)) => AuthState::Key(found.secret),
        Ok(None) => AuthState::Missing(format!("not signed in to {id}: {how}")),
        Err(e) => AuthState::Missing(format!(
            "not signed in to {id}, and the OS keyring could not be read ({e}). Set {} instead",
            vars.join(" / ")
        )),
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

#[async_trait]
impl Provider for OpenAiProvider {
    fn name(&self) -> &str {
        &self.id
    }

    async fn stream(&self, request: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
        let key = self.api_key()?;
        let wire = self.wire_api();
        let (path, body) = match wire {
            WireApi::Responses => (
                "responses",
                request::build_body(&request, self.native(), &self.id),
            ),
            WireApi::Chat => (
                "chat/completions",
                chat::build_body(&request, self.native()),
            ),
        };
        let body =
            body.map_err(|e| ProviderError::Request(format!("cannot encode request: {e}")))?;
        let mut rb = self
            .client()?
            .post(format!("{}/{path}", self.base_url))
            .header("content-type", "application/json")
            .header("accept", "text/event-stream")
            .body(body);
        if let Some(key) = key {
            rb = rb.bearer_auth(key);
        }
        let response = send(rb).await?;
        Ok(match wire {
            WireApi::Responses => {
                sse::chunk_stream(response.bytes_stream(), signature::tag(&self.id))
            }
            WireApi::Chat => sse::drive(response.bytes_stream(), chat::ChatParser::new()),
        })
    }

    /// The live list on custom endpoints. If that fails, the configured
    /// models alone, so a down server still offers what config names.
    async fn list_models(&self) -> Result<Vec<ModelInfo>, ProviderError> {
        Ok(self
            .fetch_models()
            .await
            .unwrap_or_else(|_| self.builtin_models()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_http;
    use crate::{MemoryBackend, StoredCredential};
    use futures_util::StreamExt;
    use mot_core::{ContentBlock, Message, Role, StopReason, StreamChunk, ThinkingLevel};
    use std::sync::Arc;

    fn store() -> CredentialStore {
        CredentialStore::with_backend(Arc::new(MemoryBackend::default()))
    }

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.to_string())
        }
    }

    fn key(state: &AuthState) -> Option<&str> {
        match state {
            AuthState::Key(k) => Some(k),
            AuthState::Missing(_) => None,
        }
    }

    fn vars() -> Vec<String> {
        credentials::env_vars("openai")
    }

    #[test]
    fn the_environment_wins_over_the_keyring() {
        let store = store();
        store
            .set(
                "openai",
                &StoredCredential::ApiKey {
                    key: "stored".into(),
                },
            )
            .unwrap();
        let from_env = resolve_with(
            "openai",
            &vars(),
            &env(&[("OPENAI_API_KEY", " sk-env ")]),
            &store,
        );
        assert_eq!(key(&from_env), Some("sk-env"));
        let from_store = resolve_with("openai", &vars(), &env(&[]), &store);
        assert_eq!(key(&from_store), Some("stored"));
    }

    #[test]
    fn named_instances_use_their_own_keyring_entry_and_variable() {
        let store = store();
        store
            .set("openai", &StoredCredential::ApiKey { key: "main".into() })
            .unwrap();
        let vars = credentials::env_vars("my.router");
        assert_eq!(vars, ["MY_ROUTER_API_KEY"]);
        let other = resolve_with("my.router", &vars, &env(&[("OPENAI_API_KEY", "x")]), &store);
        assert_eq!(key(&other), None);
        let set = resolve_with(
            "my.router",
            &vars,
            &env(&[("MY_ROUTER_API_KEY", "k")]),
            &store,
        );
        assert_eq!(key(&set), Some("k"));
    }

    #[test]
    fn a_missing_key_says_how_to_sign_in() {
        let AuthState::Missing(text) = resolve_with("openai", &vars(), &env(&[]), &store()) else {
            panic!("expected a missing key");
        };
        assert!(text.contains("mot login openai"), "{text}");
        assert!(text.contains("OPENAI_API_KEY"), "{text}");
    }

    #[tokio::test]
    async fn without_a_key_requests_fail_with_an_auth_error() {
        let p =
            OpenAiProvider::with_state("openai".into(), AuthState::Missing("sign in".into()), None);
        assert_eq!(p.auth_problem().await.as_deref(), Some("sign in"));
        let err = p.stream(chat("gpt-6.2-sol", &[])).await.err().unwrap();
        assert!(matches!(err, ProviderError::Auth(m) if m == "sign in"));
    }

    #[tokio::test]
    async fn keyless_providers_need_no_credentials() {
        let p =
            OpenAiProvider::with_state("local".into(), AuthState::Missing("sign in".into()), None)
                .without_auth();
        assert_eq!(p.auth_problem().await, None);
        assert_eq!(p.api_key().unwrap(), None);
    }

    #[tokio::test]
    async fn reloading_picks_up_a_login_made_while_running() {
        let store = store();
        let p = OpenAiProvider::with_state(
            "keyring-only".into(),
            AuthState::Missing("sign in".into()),
            Some(store.clone()),
        );
        // No such variable in any environment.
        let p = p.with_env_vars(vec!["MOT_TEST_NO_SUCH_KEY".into()]);
        assert!(p.auth_problem().await.is_some());
        store
            .set(
                "keyring-only",
                &StoredCredential::ApiKey { key: "late".into() },
            )
            .unwrap();
        p.reload_credentials().await;
        assert_eq!(p.auth_problem().await, None);
        assert_eq!(p.api_key().unwrap().as_deref(), Some("late"));
    }

    #[test]
    fn only_the_official_root_is_native_and_it_picks_the_default_wire() {
        let official = OpenAiProvider::new("k");
        assert!(official.native());
        assert_eq!(official.wire_api(), WireApi::Responses);
        let same = OpenAiProvider::new("k").with_base_url("https://api.openai.com/v1/");
        assert!(same.native());
        let custom = OpenAiProvider::new("k").with_base_url("http://localhost:11434/v1");
        assert!(!custom.native());
        assert_eq!(custom.wire_api(), WireApi::Chat);
        assert_eq!(
            custom.with_wire_api(WireApi::Responses).wire_api(),
            WireApi::Responses
        );
    }

    #[test]
    fn builtin_models_carry_limits_and_skip_unlisted_ones() {
        let official = OpenAiProvider::new("k").builtin_models();
        assert!(official.iter().all(|m| m.provider == "openai"));
        let sol = official.iter().find(|m| m.id == "gpt-6.2-sol").unwrap();
        assert_eq!(sol.display_name, "GPT-6.2 Sol");
        assert_eq!(sol.context_window, Some(1_050_000));
        assert_eq!(sol.max_output_tokens, Some(128_000));
        assert!(
            official.iter().all(|m| !m.id.ends_with("-healthcare")),
            "restricted variants are not listed"
        );
        // Newest first, so the picker leads with current models.
        assert_eq!(official[0].id, "gpt-6.3-astra");
    }

    #[test]
    fn a_custom_endpoint_lists_no_builtin_models() {
        let custom = OpenAiProvider::new("k").with_base_url("http://localhost:1/v1");
        assert!(custom.builtin_models().is_empty());
    }

    fn chat<'a>(model: &'a str, messages: &'a [Message]) -> ChatRequest<'a> {
        ChatRequest {
            model,
            system: None,
            messages,
            tools: &[],
            max_tokens: None,
            thinking: ThinkingLevel::High,
            session_id: Some("s1"),
        }
    }

    fn hello() -> Vec<Message> {
        vec![Message {
            role: Role::User,
            content: vec![ContentBlock::Text { text: "hi".into() }],
        }]
    }

    const REPLY: &str = concat!(
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"Hello\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"usage\":",
        "{\"input_tokens\":10,\"output_tokens\":2,\"input_tokens_details\":{\"cached_tokens\":4}}}}\n\n",
    );

    #[tokio::test]
    async fn streams_a_response_from_a_custom_responses_endpoint() {
        let (base, server) = test_http::serve(vec![("200 OK", REPLY.to_string())]).await;
        let p = OpenAiProvider::new("sk-test")
            .with_base_url(format!("{base}/v1"))
            .with_wire_api(WireApi::Responses);
        let messages = hello();
        let chunks: Vec<_> = p
            .stream(chat("some-model", &messages))
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(chunks.len(), 3);
        assert!(matches!(&chunks[0], StreamChunk::TextDelta(t) if t == "Hello"));
        assert!(
            matches!(&chunks[1], StreamChunk::Usage(u) if u.input_tokens == 6 && u.cache_read_tokens == 4)
        );
        assert!(matches!(
            &chunks[2],
            StreamChunk::StopReason(StopReason::EndTurn)
        ));

        let seen = server.await.unwrap();
        assert_eq!(seen[0].method, "POST");
        assert_eq!(seen[0].path, "/v1/responses");
        assert_eq!(seen[0].header("authorization"), Some("Bearer sk-test"));
        assert_eq!(seen[0].header("accept"), Some("text/event-stream"));
        let body: serde_json::Value = serde_json::from_str(&seen[0].body).unwrap();
        assert_eq!(body["model"], "some-model");
        assert_eq!(body["stream"], true);
        assert!(body.get("prompt_cache_key").is_none(), "custom endpoint");
    }

    #[tokio::test]
    async fn keyless_requests_carry_no_authorization() {
        let (base, server) = test_http::serve(vec![("200 OK", REPLY.to_string())]).await;
        let p = OpenAiProvider::new("unused")
            .with_base_url(base)
            .with_wire_api(WireApi::Responses)
            .without_auth();
        let messages = hello();
        let stream = p.stream(chat("m", &messages)).await.unwrap();
        stream.collect::<Vec<_>>().await;
        let seen = server.await.unwrap();
        assert_eq!(seen[0].path, "/responses");
        assert_eq!(seen[0].header("authorization"), None);
    }

    #[tokio::test]
    async fn api_errors_carry_the_servers_message() {
        let body = r#"{"error":{"message":"Unsupported value: 'max'.","type":"invalid_request_error","param":"reasoning.effort","code":"unsupported_value"}}"#;
        let (base, _server) = test_http::serve(vec![("400 Bad Request", body.to_string())]).await;
        let p = OpenAiProvider::new("k")
            .with_base_url(base)
            .with_wire_api(WireApi::Responses);
        let messages = hello();
        let err = p.stream(chat("m", &messages)).await.err().unwrap();
        match err {
            ProviderError::Api { status, message } => {
                assert_eq!(status, 400);
                assert_eq!(message, "invalid_request_error: Unsupported value: 'max'.");
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_custom_endpoint_streams_over_chat_completions() {
        let reply = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Hm.\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],",
            "\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\n",
            "data: [DONE]\n\n",
        );
        let (base, server) = test_http::serve(vec![("200 OK", reply.to_string())]).await;
        let p = OpenAiProvider::new("unused")
            .with_base_url(format!("{base}/v1"))
            .without_auth();
        let messages = hello();
        let chunks: Vec<_> = p
            .stream(chat("llama3.1", &messages))
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        assert!(matches!(&chunks[0], StreamChunk::ThinkingDelta(t) if t == "Hm."));
        assert!(matches!(&chunks[1], StreamChunk::TextDelta(t) if t == "Hello"));
        assert!(matches!(&chunks[2], StreamChunk::Usage(u) if u.input_tokens == 10));
        assert!(matches!(
            &chunks[3],
            StreamChunk::StopReason(StopReason::EndTurn)
        ));

        let seen = server.await.unwrap();
        assert_eq!(seen[0].path, "/v1/chat/completions");
        assert_eq!(seen[0].header("authorization"), None);
        let body: serde_json::Value = serde_json::from_str(&seen[0].body).unwrap();
        assert_eq!(body["model"], "llama3.1");
        assert_eq!(body["messages"][0]["role"], "user");
        assert!(body.get("reasoning_effort").is_none(), "custom endpoint");
    }
}

#[cfg(test)]
mod discovery_tests {
    use super::*;
    use crate::test_http;

    fn overrides() -> BTreeMap<String, ModelOverride> {
        BTreeMap::from([(
            "pinned".to_string(),
            ModelOverride {
                context_window: Some(8192),
                max_output_tokens: None,
            },
        )])
    }

    #[tokio::test]
    async fn a_custom_endpoint_lists_what_its_server_serves() {
        let body = r#"{"data":[{"id":"llama3.1","context_length":4096},{"id":"pinned"}]}"#;
        let (base, server) = test_http::serve(vec![("200 OK", body.to_string())]).await;
        let p = OpenAiProvider::named(
            "local",
            crate::CredentialStore::with_backend(std::sync::Arc::new(
                crate::MemoryBackend::default(),
            )),
        )
        .with_base_url(format!("{base}/v1"))
        .with_model_overrides(overrides())
        .without_auth();
        let models = p.list_models().await.unwrap();
        let ids: Vec<_> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["llama3.1", "pinned"]);
        assert_eq!(models[0].context_window, Some(4096));
        assert_eq!(models[0].provider, "local");
        assert_eq!(models[1].context_window, Some(8192));
        let seen = server.await.unwrap();
        assert_eq!(seen[0].method, "GET");
        assert_eq!(seen[0].path, "/v1/models");
        assert_eq!(seen[0].header("authorization"), None);
    }

    #[tokio::test]
    async fn the_key_is_sent_when_the_server_needs_one() {
        let (base, server) = test_http::serve(vec![("200 OK", r#"{"data":[]}"#.into())]).await;
        let p = OpenAiProvider::new("sk-or").with_base_url(base);
        assert!(p.fetch_models().await.unwrap().is_empty());
        assert_eq!(
            server.await.unwrap()[0].header("authorization"),
            Some("Bearer sk-or")
        );
    }

    #[tokio::test]
    async fn a_failing_server_still_lists_configured_models() {
        let (base, _server) =
            test_http::serve(vec![("503 Service Unavailable", "{}".into())]).await;
        let p = OpenAiProvider::new("k")
            .with_base_url(base)
            .with_model_overrides(overrides());
        assert!(matches!(
            p.fetch_models().await,
            Err(ProviderError::Api { status: 503, .. })
        ));
        let models = p.list_models().await.unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "pinned");
    }

    #[tokio::test]
    async fn the_official_endpoint_never_asks_the_server() {
        let p = OpenAiProvider::new("k");
        assert!(!p.discovers_models());
        let models = p.list_models().await.unwrap();
        assert!(!models.is_empty());
        assert_eq!(models, p.builtin_models());
    }
}
