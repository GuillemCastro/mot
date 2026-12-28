//! `web_search` / `web_fetch` over whichever configured provider can serve them.
//!
//! The tools in `mot-tools-web` want one `Provider`. [`WebSearch`] is that
//! provider: it asks the registry for the active provider first, then every
//! other configured one alphabetically, skips those without native web support
//! or credentials, and returns the first answer. It is a pure view over the
//! registry and a `watch` of the active model: it never makes chat requests.

use std::sync::Arc;

use async_trait::async_trait;
use mot_core::{ChatRequest, ChunkStream, ModelRef, Provider, ProviderError, ProviderResolver};
use tokio::sync::watch;

use crate::providers::ProviderRegistry;

pub struct WebSearch {
    registry: Arc<ProviderRegistry>,
    /// The model of the conversation: its provider is asked first.
    active: watch::Receiver<ModelRef>,
}

impl WebSearch {
    pub fn new(registry: Arc<ProviderRegistry>, active: watch::Receiver<ModelRef>) -> Self {
        Self { registry, active }
    }

    /// The active provider, then the rest alphabetically.
    fn order(&self, active: &ModelRef) -> Vec<String> {
        let names = self.registry.names();
        let mut order = Vec::with_capacity(names.len());
        if names.contains(&active.provider) {
            order.push(active.provider.clone());
        }
        order.extend(names.into_iter().filter(|n| *n != active.provider));
        order
    }

    async fn run(&self, fetch: bool, arg: &str) -> Result<String, ProviderError> {
        let what = if fetch { "web fetch" } else { "web search" };
        let active = self.active.borrow().clone();
        let mut unauthenticated = Vec::new();
        for name in self.order(&active) {
            if !self.registry.supports_web(&name, fetch) {
                continue;
            }
            let provider = match self.registry.resolve(&name).await {
                Ok(p) => p,
                Err(ProviderError::Auth(msg)) => {
                    unauthenticated.push(msg);
                    continue;
                }
                Err(e) => return Err(e),
            };
            let model = self.registry.web_model(&name, &active);
            let result = if fetch {
                provider.web_fetch(&model, arg).await
            } else {
                provider.web_search(&model, arg).await
            };
            match result {
                Err(ProviderError::Auth(msg)) => unauthenticated.push(msg),
                other => return other.map_err(|e| prefixed(e, &name)),
            }
        }
        Err(if unauthenticated.is_empty() {
            ProviderError::Unsupported(format!("no configured provider supports {what}"))
        } else {
            ProviderError::Auth(format!(
                "{what} needs a signed-in provider that supports it. {}",
                unauthenticated.join(" | ")
            ))
        })
    }
}

/// Say which provider produced a failure; with several, it is not obvious.
fn prefixed(e: ProviderError, name: &str) -> ProviderError {
    use ProviderError::*;
    match e {
        Request(m) => Request(format!("{name}: {m}")),
        ContextOverflow(m) => ContextOverflow(format!("{name}: {m}")),
        Stream(m) => Stream(format!("{name}: {m}")),
        Protocol(m) => Protocol(format!("{name}: {m}")),
        Unsupported(m) => Unsupported(format!("{name}: {m}")),
        Auth(m) => Auth(format!("{name}: {m}")),
        Retryable {
            reason,
            message,
            retry_after,
        } => Retryable {
            reason,
            message: format!("{name}: {message}"),
            retry_after,
        },
        Api { status, message } => Api {
            status,
            message: format!("{name}: {message}"),
        },
    }
}

#[async_trait]
impl Provider for WebSearch {
    fn name(&self) -> &str {
        "web"
    }

    async fn stream(&self, _: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
        Err(ProviderError::Unsupported(
            "the web tools provider does not chat".into(),
        ))
    }

    fn supports_web_search(&self) -> bool {
        self.registry
            .names()
            .iter()
            .any(|n| self.registry.supports_web(n, false))
    }

    fn supports_web_fetch(&self) -> bool {
        self.registry
            .names()
            .iter()
            .any(|n| self.registry.supports_web(n, true))
    }

    async fn web_search(&self, _model: &str, query: &str) -> Result<String, ProviderError> {
        self.run(false, query).await
    }

    async fn web_fetch(&self, _model: &str, url: &str) -> Result<String, ProviderError> {
        self.run(true, url).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::testing::*;

    const FAIL: &str = "500 Internal Server Error";

    /// The web provider over `registry`, with `active` as the conversation's model.
    fn web(r: Arc<ProviderRegistry>, active: ModelRef) -> (WebSearch, watch::Sender<ModelRef>) {
        let (tx, rx) = watch::channel(active);
        (WebSearch::new(r, rx), tx)
    }

    async fn servers(n: usize) -> Vec<Server> {
        let mut v = Vec::new();
        for _ in 0..n {
            v.push(Server::start(FAIL, "{}").await);
        }
        v
    }

    #[tokio::test]
    async fn the_active_provider_goes_first_then_the_rest_alphabetically() {
        let (r, _) = registry(
            &[
                ("zed", spec(None, None)),
                ("alpha", spec(None, None)),
                ("mid", spec(None, None)),
            ],
            &[],
        );
        let (w, tx) = web(r, ModelRef::new("zed", "m"));
        assert_eq!(w.order(&ModelRef::new("zed", "m")), ["zed", "alpha", "mid"]);
        // Following the conversation's model.
        tx.send_replace(ModelRef::new("mid", "m"));
        assert_eq!(w.order(&w.active.borrow().clone()), ["mid", "alpha", "zed"]);
        // An unknown active provider is ignored, not an error.
        assert_eq!(
            w.order(&ModelRef::new("ghost", "m")),
            ["alpha", "mid", "zed"]
        );
    }

    #[tokio::test]
    async fn the_first_signed_in_provider_answers_even_if_the_answer_is_an_error() {
        let s = servers(3).await;
        let (r, _) = registry(
            &[
                ("zed", spec(Some(&s[0].url), None)),
                ("alpha", spec(Some(&s[1].url), None)),
                ("mid", spec(Some(&s[2].url), None)),
            ],
            &[("alpha", "ka"), ("mid", "km"), ("zed", "kz")],
        );
        let (w, _tx) = web(r, ModelRef::new("zed", "claude-big"));
        let err = w.web_search("ignored", "q").await.unwrap_err().to_string();
        assert!(err.contains("zed"), "the error names the provider: {err}");
        assert_eq!(s[0].requests().len(), 1);
        assert!(s[1].requests().is_empty() && s[2].requests().is_empty());
        // No silent retry elsewhere: the model is the active session's.
        assert_eq!(s[0].requests()[0].body["model"], "claude-big");
    }

    #[tokio::test]
    async fn providers_without_credentials_are_skipped() {
        let s = servers(2).await;
        let (r, _) = registry(
            &[
                ("alpha", spec(Some(&s[0].url), None)),
                ("beta", spec(Some(&s[1].url), None)),
            ],
            &[("beta", "kb")],
        );
        let (w, _tx) = web(r, ModelRef::new("alpha", "m"));
        // `alpha` is active but signed out, so `beta` answers.
        let err = w
            .web_fetch("ignored", "https://example.com")
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("beta"), "{err}");
        assert!(s[0].requests().is_empty());
        assert_eq!(s[1].requests().len(), 1);
    }

    #[tokio::test]
    async fn with_nobody_signed_in_the_error_says_how_to_sign_in() {
        let (r, _) = registry(&[("work", spec(None, None))], &[]);
        let (w, _tx) = web(r, ModelRef::new("work", "m"));
        let err = w.web_search("ignored", "q").await.unwrap_err();
        assert!(matches!(err, ProviderError::Auth(_)), "{err}");
        let msg = err.to_string();
        assert!(
            msg.contains("web search needs a signed-in provider") && msg.contains("mot login work"),
            "{msg}"
        );
    }

    #[tokio::test]
    async fn each_provider_uses_its_own_web_model() {
        let s = servers(2).await;
        let (r, _) = registry(
            &[
                ("pinned", spec(Some(&s[0].url), Some("claude-haiku-pinned"))),
                ("plain", spec(Some(&s[1].url), None)),
            ],
            &[("pinned", "k"), ("plain", "k")],
        );
        let (w, tx) = web(r, ModelRef::new("pinned", "claude-big"));
        let _ = w.web_search("ignored", "q").await;
        assert_eq!(s[0].requests()[0].body["model"], "claude-haiku-pinned");

        tx.send_replace(ModelRef::new("plain", "claude-big"));
        let _ = w.web_search("ignored", "q").await;
        assert_eq!(s[1].requests()[0].body["model"], "claude-big");
    }

    #[tokio::test]
    async fn openai_search_is_separate_from_fetch_and_never_retries_with_chat_model() {
        use crate::config::{AuthMode, Kind, ProviderConfig};

        let mut official = ProviderConfig::of(Kind::OpenAi);
        let active = ModelRef::new("official", "chat-model");
        let (r, _) = registry(&[("official", official.clone())], &[]);
        assert_eq!(r.web_model("official", &active), "gpt-6-luna");
        let (w, _) = web(r, active);
        assert!(w.supports_web_search());
        assert!(w.supports_web_fetch());

        let server = Server::start(
            "400 Bad Request",
            r#"{"error":{"message":"tool not supported"}}"#,
        )
        .await;
        official.base_url = Some(server.url.clone());
        official.auth = Some(AuthMode::None);
        official.web_search_model = Some("search-model".into());
        let (r, _) = registry(&[("custom", official.clone())], &[]);
        let (w, _) = web(r, ModelRef::new("custom", "chat-model"));
        assert!(!w.supports_web_search());
        assert!(w.web_search("ignored", "query").await.is_err());
        assert!(server.requests().is_empty());

        official.web_search = Some(true);
        let (r, _) = registry(&[("custom", official)], &[]);
        let (w, _) = web(r, ModelRef::new("custom", "chat-model"));
        assert!(w.supports_web_search());
        let err = w
            .web_search("ignored", "query")
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("custom") && err.contains("search-model"),
            "{err}"
        );
        assert!(err.contains("web_search_model = \"gpt-6-luna\""), "{err}");
        let requests = server.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].body["model"], "search-model");
        assert_eq!(requests[0].body["tools"][0]["type"], "web_search");
        assert_eq!(
            requests[0].body["include"][0],
            "web_search_call.action.sources"
        );
    }
    #[tokio::test]
    async fn the_web_provider_never_chats_but_advertises_web_support() {
        let (r, _) = registry(&[("work", spec(None, None))], &[]);
        let (w, _tx) = web(r, ModelRef::new("work", "m"));
        assert!(w.supports_web_search() && w.supports_web_fetch());
        let messages = [mot_core::Message::user("hi")];
        let err = w
            .stream(ChatRequest {
                model: "m",
                system: None,
                messages: &messages,
                tools: &[],
                max_tokens: None,
                thinking: Default::default(),
                session_id: None,
            })
            .await
            .err()
            .unwrap();
        assert!(matches!(err, ProviderError::Unsupported(_)));
    }
}
