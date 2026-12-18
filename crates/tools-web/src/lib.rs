//! `mot-tools-web`: `web_search` and `web_fetch` as plain `mot_core::Tool`s.
//!
//! The tools do no networking themselves. Each holds an ordered list of
//! `(provider, model)` pairs and delegates to the first provider that reports
//! native support (`Provider::supports_web_search` / `supports_web_fetch`).
//! `AgentLoop` never sees any of this: the tools live in the `ToolRegistry`
//! like every other tool.

use std::sync::Arc;

use async_trait::async_trait;
use mot_core::{Provider, ProviderError, Tool, ToolContext, ToolError, ToolRegistry, ToolSpec};
use serde::Deserialize;
use serde_json::{Value, json};

/// A provider together with the model it should use for web requests.
pub type WebProvider = (Arc<dyn Provider>, String);

/// Longest tool result returned to the model, in characters.
const MAX_OUTPUT_CHARS: usize = 30_000;

/// Register `web_search` and/or `web_fetch`, each only if at least one of
/// `providers` supports it, so the model is never offered a tool that cannot
/// work. Providers are tried in the given order.
pub fn register_web_tools(registry: &mut ToolRegistry, providers: Vec<WebProvider>) {
    if providers.iter().any(|(p, _)| p.supports_web_search()) {
        registry.register(Arc::new(WebSearchTool::new(providers.clone())));
    }
    if providers.iter().any(|(p, _)| p.supports_web_fetch()) {
        registry.register(Arc::new(WebFetchTool::new(providers)));
    }
}

#[derive(Clone, Copy)]
enum Capability {
    Search,
    Fetch,
}

impl Capability {
    fn tool(self) -> &'static str {
        match self {
            Self::Search => "web_search",
            Self::Fetch => "web_fetch",
        }
    }

    fn noun(self) -> &'static str {
        match self {
            Self::Search => "web search",
            Self::Fetch => "web fetch",
        }
    }

    fn supported_by(self, provider: &dyn Provider) -> bool {
        match self {
            Self::Search => provider.supports_web_search(),
            Self::Fetch => provider.supports_web_fetch(),
        }
    }
}

/// First configured provider with the capability, or an actionable error.
fn select(providers: &[WebProvider], cap: Capability) -> Result<&WebProvider, ToolError> {
    providers
        .iter()
        .find(|(p, _)| cap.supported_by(p.as_ref()))
        .ok_or_else(|| {
            let names: Vec<&str> = providers.iter().map(|(p, _)| p.name()).collect();
            let configured = if names.is_empty() {
                "no providers are configured".to_string()
            } else {
                format!(
                    "none of the configured providers ({}) supports it",
                    names.join(", ")
                )
            };
            ToolError::Failed(format!(
                "{} is unavailable: {configured}. {} needs a provider with native web support \
                 (for example Anthropic); add one under [providers.<name>] in \
                 ~/.config/mot/config.toml.",
                cap.tool(),
                cap.noun()
            ))
        })
}

/// Run the provider call, giving up promptly on cancellation, and shape the result.
async fn delegate(
    cap: Capability,
    provider: &dyn Provider,
    ctx: &ToolContext,
    call: impl Future<Output = Result<String, ProviderError>>,
) -> Result<String, ToolError> {
    let result = tokio::select! {
        biased;
        _ = ctx.cancel.cancelled() => return Err(ToolError::Cancelled),
        r = call => r,
    };
    let text = result.map_err(|e| {
        ToolError::Failed(format!(
            "{} via {} failed: {e}",
            cap.tool(),
            provider.name()
        ))
    })?;
    Ok(cap_output(text))
}

fn cap_output(text: String) -> String {
    match text.char_indices().nth(MAX_OUTPUT_CHARS) {
        None => text,
        Some((cut, _)) => format!(
            "{}\n\n[… {} more characters truncated]",
            &text[..cut],
            text[cut..].chars().count()
        ),
    }
}

fn parse<T: for<'de> Deserialize<'de>>(input: Value) -> Result<T, ToolError> {
    serde_json::from_value(input).map_err(|e| ToolError::InvalidInput(e.to_string()))
}

// ---- web_search ---------------------------------------------------------------

pub struct WebSearchTool {
    providers: Vec<WebProvider>,
}

impl WebSearchTool {
    pub fn new(providers: Vec<WebProvider>) -> Self {
        Self { providers }
    }
}

#[derive(Deserialize)]
struct SearchInput {
    query: String,
}

#[async_trait]
impl Tool for WebSearchTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "web_search".into(),
            description: "Search the web for current information (releases, docs, news, \
                error messages). Returns a short answer followed by a list of source titles and \
                URLs; use web_fetch to read a source in full."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to search for"}
                },
                "required": ["query"]
            }),
        }
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> Result<String, ToolError> {
        let input: SearchInput = parse(input)?;
        let query = input.query.trim();
        if query.is_empty() {
            return Err(ToolError::InvalidInput("query must not be empty".into()));
        }
        let (provider, model) = select(&self.providers, Capability::Search)?;
        delegate(
            Capability::Search,
            provider.as_ref(),
            ctx,
            provider.web_search(model, query),
        )
        .await
    }
}

// ---- web_fetch ----------------------------------------------------------------

pub struct WebFetchTool {
    providers: Vec<WebProvider>,
}

impl WebFetchTool {
    pub fn new(providers: Vec<WebProvider>) -> Self {
        Self { providers }
    }
}

#[derive(Deserialize)]
struct FetchInput {
    url: String,
}

fn is_http_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    (lower.starts_with("http://") || lower.starts_with("https://"))
        && !url.contains(char::is_whitespace)
}

#[async_trait]
impl Tool for WebFetchTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "web_fetch".into(),
            description: "Read a web page by URL. Returns the source and page text or a summary, \
                depending on the provider. Only HTTP or HTTPS URLs. Use it for a page found \
                with web_search or named by the user."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full http(s) URL of the page"}
                },
                "required": ["url"]
            }),
        }
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> Result<String, ToolError> {
        let input: FetchInput = parse(input)?;
        let url = input.url.trim();
        if !is_http_url(url) {
            return Err(ToolError::InvalidInput(format!(
                "url must be a full http(s) URL without spaces, got {url:?}"
            )));
        }
        let (provider, model) = select(&self.providers, Capability::Fetch)?;
        delegate(
            Capability::Fetch,
            provider.as_ref(),
            ctx,
            provider.web_fetch(model, url),
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mot_core::{CancellationToken, ChatRequest, ChunkStream};
    use std::sync::Mutex;
    use tokio::sync::{RwLock, mpsc};

    /// Provider with configurable web support that records the calls it gets.
    struct Mock {
        name: &'static str,
        search: bool,
        fetch: bool,
        fail: bool,
        hang: bool,
        calls: Mutex<Vec<String>>,
    }

    impl Mock {
        fn new(name: &'static str, search: bool, fetch: bool) -> Arc<Self> {
            Arc::new(Self {
                name,
                search,
                fetch,
                fail: false,
                hang: false,
                calls: Mutex::default(),
            })
        }

        fn failing(name: &'static str) -> Arc<Self> {
            Arc::new(Self {
                fail: true,
                ..Self::unwrapped(name, true, true)
            })
        }

        fn hanging(name: &'static str) -> Arc<Self> {
            Arc::new(Self {
                hang: true,
                ..Self::unwrapped(name, true, true)
            })
        }

        fn unwrapped(name: &'static str, search: bool, fetch: bool) -> Self {
            Self {
                name,
                search,
                fetch,
                fail: false,
                hang: false,
                calls: Mutex::default(),
            }
        }

        fn calls(&self) -> Vec<String> {
            self.calls.lock().unwrap().clone()
        }

        async fn answer(
            &self,
            kind: &str,
            model: &str,
            arg: &str,
        ) -> Result<String, ProviderError> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("{kind}:{model}:{arg}"));
            if self.hang {
                std::future::pending::<()>().await;
            }
            if self.fail {
                return Err(ProviderError::Request("boom".into()));
            }
            Ok(format!("{} {kind} result", self.name))
        }
    }

    #[async_trait]
    impl Provider for Mock {
        fn name(&self) -> &str {
            self.name
        }
        async fn stream(&self, _: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
            Err(ProviderError::Request("not used".into()))
        }
        fn supports_web_search(&self) -> bool {
            self.search
        }
        fn supports_web_fetch(&self) -> bool {
            self.fetch
        }
        async fn web_search(&self, model: &str, query: &str) -> Result<String, ProviderError> {
            self.answer("search", model, query).await
        }
        async fn web_fetch(&self, model: &str, url: &str) -> Result<String, ProviderError> {
            self.answer("fetch", model, url).await
        }
    }

    fn pair(p: &Arc<Mock>, model: &str) -> WebProvider {
        (p.clone() as Arc<dyn Provider>, model.to_string())
    }

    fn ctx() -> ToolContext {
        let (events, _rx) = mpsc::unbounded_channel();
        ToolContext {
            call_id: "t".into(),
            cwd: std::env::temp_dir(),
            cancel: CancellationToken::new(),
            events,
            registry: Arc::new(RwLock::new(ToolRegistry::new())),
        }
    }

    async fn search(tool: &WebSearchTool, query: &str) -> Result<String, ToolError> {
        tool.execute(json!({"query": query}), &ctx()).await
    }

    async fn fetch(tool: &WebFetchTool, url: &str) -> Result<String, ToolError> {
        tool.execute(json!({"url": url}), &ctx()).await
    }

    // ---- delegation ----------------------------------------------------------

    #[tokio::test]
    async fn search_skips_incapable_providers_and_uses_the_first_capable_one() {
        let primary = Mock::new("primary", false, false);
        let second = Mock::new("second", true, true);
        let third = Mock::new("third", true, true);
        let tool = WebSearchTool::new(vec![
            pair(&primary, "m-primary"),
            pair(&second, "m-second"),
            pair(&third, "m-third"),
        ]);

        let out = search(&tool, "  rust release  ").await.unwrap();

        assert_eq!(out, "second search result");
        // The chosen provider got its own model and the trimmed query.
        assert_eq!(second.calls(), ["search:m-second:rust release"]);
        assert!(
            primary.calls().is_empty(),
            "unsupported provider is never called"
        );
        assert!(
            third.calls().is_empty(),
            "later providers are not consulted"
        );
    }

    #[tokio::test]
    async fn fetch_selection_is_independent_of_search_support() {
        let search_only = Mock::new("search-only", true, false);
        let fetcher = Mock::new("fetcher", false, true);
        let tool = WebFetchTool::new(vec![pair(&search_only, "a"), pair(&fetcher, "b")]);

        let out = fetch(&tool, "https://example.com/page").await.unwrap();

        assert_eq!(out, "fetcher fetch result");
        assert_eq!(fetcher.calls(), ["fetch:b:https://example.com/page"]);
        assert!(search_only.calls().is_empty());
    }

    #[tokio::test]
    async fn the_primary_provider_wins_when_it_is_capable() {
        let primary = Mock::new("primary", true, true);
        let backup = Mock::new("backup", true, true);
        let tool = WebSearchTool::new(vec![pair(&primary, "p"), pair(&backup, "b")]);
        assert_eq!(search(&tool, "q").await.unwrap(), "primary search result");
        assert!(backup.calls().is_empty());
    }

    // ---- unavailable ---------------------------------------------------------

    #[tokio::test]
    async fn no_capable_provider_gives_a_clear_actionable_error() {
        let a = Mock::new("alpha", false, false);
        let b = Mock::new("beta", false, true);

        let err = search(&WebSearchTool::new(vec![pair(&a, "m"), pair(&b, "m")]), "q")
            .await
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("web_search is unavailable"), "{err}");
        assert!(
            err.contains("alpha, beta"),
            "names the configured providers: {err}"
        );
        assert!(
            err.contains("web search") && err.contains("config.toml"),
            "{err}"
        );
        assert!(a.calls().is_empty() && b.calls().is_empty());

        // beta can fetch but nobody can search; alpha cannot fetch.
        let err = fetch(&WebFetchTool::new(vec![pair(&a, "m")]), "https://x.dev")
            .await
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("web_fetch is unavailable"), "{err}");
        assert!(err.contains("(alpha)"), "{err}");
    }

    #[tokio::test]
    async fn an_empty_provider_list_is_reported_as_unconfigured() {
        let err = search(&WebSearchTool::new(Vec::new()), "q")
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("no providers are configured"), "{err}");
    }

    // ---- errors and input ----------------------------------------------------

    #[tokio::test]
    async fn provider_failures_become_tool_errors_naming_the_provider() {
        let p = Mock::failing("flaky");
        let tool = WebSearchTool::new(vec![pair(&p, "m")]);
        let err = search(&tool, "q").await.unwrap_err().to_string();
        assert_eq!(err, "web_search via flaky failed: request failed: boom");
    }

    #[tokio::test]
    async fn invalid_input_is_rejected_before_any_provider_call() {
        let p = Mock::new("p", true, true);
        let s = WebSearchTool::new(vec![pair(&p, "m")]);
        let f = WebFetchTool::new(vec![pair(&p, "m")]);

        assert!(matches!(
            search(&s, "   ").await,
            Err(ToolError::InvalidInput(_))
        ));
        for bad in [
            "example.com",
            "ftp://example.com",
            "file:///etc/passwd",
            "https://a b",
            "",
        ] {
            assert!(
                matches!(fetch(&f, bad).await, Err(ToolError::InvalidInput(_))),
                "{bad:?}"
            );
        }
        assert!(matches!(
            s.execute(json!({}), &ctx()).await,
            Err(ToolError::InvalidInput(_))
        ));
        assert!(p.calls().is_empty());
        // Scheme matching is case-insensitive.
        assert!(fetch(&f, "HTTPS://Example.com").await.is_ok());
    }

    #[tokio::test]
    async fn cancellation_interrupts_a_slow_provider_call() {
        let p = Mock::hanging("slow");
        let tool = WebSearchTool::new(vec![pair(&p, "m")]);
        let ctx = ctx();
        let cancel = ctx.cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            cancel.cancel();
        });
        let r = tool.execute(json!({"query": "q"}), &ctx).await;
        assert!(matches!(r, Err(ToolError::Cancelled)), "{r:?}");
    }

    #[test]
    fn very_long_results_are_truncated_on_a_char_boundary() {
        let long = "é".repeat(MAX_OUTPUT_CHARS + 7);
        let out = cap_output(long);
        assert_eq!(out.matches('é').count(), MAX_OUTPUT_CHARS);
        assert!(out.ends_with("[… 7 more characters truncated]"));
        assert_eq!(cap_output("short".into()), "short");
    }

    // ---- registration --------------------------------------------------------

    fn names(registry: &ToolRegistry) -> Vec<String> {
        registry.specs().into_iter().map(|s| s.name).collect()
    }

    #[test]
    fn only_tools_some_provider_can_serve_are_registered() {
        let both = Mock::new("both", true, true);
        let search_only = Mock::new("s", true, false);
        let none = Mock::new("none", false, false);

        let mut r = ToolRegistry::new();
        register_web_tools(&mut r, vec![pair(&none, "m"), pair(&both, "m")]);
        assert_eq!(names(&r), ["web_fetch", "web_search"]);

        let mut r = ToolRegistry::new();
        register_web_tools(&mut r, vec![pair(&search_only, "m")]);
        assert_eq!(names(&r), ["web_search"]);

        let mut r = ToolRegistry::new();
        register_web_tools(&mut r, vec![pair(&none, "m")]);
        assert!(names(&r).is_empty());
        register_web_tools(&mut r, Vec::new());
        assert!(names(&r).is_empty());
    }

    #[tokio::test]
    async fn registered_tools_dispatch_through_the_registry() {
        let p = Mock::new("p", true, true);
        let mut registry = ToolRegistry::new();
        register_web_tools(&mut registry, vec![pair(&p, "model-x")]);

        let tool = registry.get("web_search").expect("registered");
        let out = tool
            .execute(json!({"query": "hello"}), &ctx())
            .await
            .unwrap();
        assert_eq!(out, "p search result");
        assert_eq!(p.calls(), ["search:model-x:hello"]);
    }

    #[test]
    fn specs_have_the_documented_names_and_required_inputs() {
        let s = WebSearchTool::new(Vec::new()).spec();
        assert_eq!(s.name, "web_search");
        assert_eq!(s.input_schema["required"], json!(["query"]));
        let f = WebFetchTool::new(Vec::new()).spec();
        assert_eq!(f.name, "web_fetch");
        assert_eq!(f.input_schema["required"], json!(["url"]));
    }
}
