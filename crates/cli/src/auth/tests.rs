use super::*;
use mot_providers::{CredentialKind, CredentialStore, MemoryBackend, StoredCredential};
use std::collections::VecDeque;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

fn flow() -> AuthFlow {
    AuthFlow::new(CredentialStore::with_backend(Arc::new(
        MemoryBackend::default(),
    )))
}

fn no_env(_: &str) -> Option<String> {
    None
}

// Test shorthands: a terminal, no config file.
async fn login(
    flow: &AuthFlow,
    providers: &ProviderRegistry,
    provider: Option<&str>,
    p: &mut dyn Prompter,
    env: Env<'_>,
    out: &mut dyn Write,
) -> Result<()> {
    super::login(flow, providers, None, provider, true, p, env, out).await
}

fn logout(
    flow: &AuthFlow,
    providers: &ProviderRegistry,
    provider: Option<&str>,
    all: bool,
    env: Env<'_>,
    out: &mut dyn Write,
) -> Result<()> {
    super::logout(
        flow,
        providers,
        provider,
        all,
        true,
        &mut Script::new(&[], &[]),
        env,
        out,
    )
}

/// `anthropic`, `personal` and `work` (own env var) and `personal`.
fn providers() -> ProviderRegistry {
    let table = |env: Option<&str>| crate::config::ProviderConfig {
        kind: crate::config::Kind::Anthropic,
        base_url: None,
        api_key_env: env.map(str::to_string),
        web_search_model: None,
        web_search: None,
        wire_api: None,
        auth: None,
        models: Default::default(),
    };
    ProviderRegistry::new(
        [
            ("anthropic".to_string(), table(None)),
            ("work".to_string(), table(Some("WORK_KEY"))),
            ("personal".to_string(), table(None)),
        ]
        .into(),
        CredentialStore::with_backend(Arc::new(MemoryBackend::default())),
    )
    .unwrap()
}

/// Scripted answers; records what was asked.
#[derive(Default)]
struct Script {
    lines: VecDeque<String>,
    secrets: VecDeque<String>,
    asked: Vec<String>,
    opened: Vec<String>,
}

impl Script {
    fn new(lines: &[&str], secrets: &[&str]) -> Self {
        Self {
            lines: lines.iter().map(|s| s.to_string()).collect(),
            secrets: secrets.iter().map(|s| s.to_string()).collect(),
            ..Self::default()
        }
    }
}

impl Prompter for Script {
    fn line(&mut self, prompt: &str) -> Result<String> {
        self.asked.push(prompt.to_string());
        self.lines.pop_front().context("unexpected line prompt")
    }
    fn secret(&mut self, prompt: &str) -> Result<String> {
        self.asked.push(prompt.to_string());
        self.secrets.pop_front().context("unexpected secret prompt")
    }
    fn open_browser(&mut self, url: &str) -> bool {
        self.opened.push(url.to_string());
        true
    }
}

fn text(out: Vec<u8>) -> String {
    String::from_utf8(out).unwrap()
}

#[tokio::test]
async fn anthropic_api_key_login_stores_the_key_and_never_echoes_it() {
    let flow = flow();
    let mut p = Script::new(&["2"], &["sk-ant-api03-SECRET"]);
    let mut out = Vec::new();
    login(
        &flow,
        &providers(),
        Some("anthropic"),
        &mut p,
        &no_env,
        &mut out,
    )
    .await
    .unwrap();

    assert_eq!(
        flow.store().get("anthropic").unwrap(),
        Some(StoredCredential::ApiKey {
            key: "sk-ant-api03-SECRET".into()
        })
    );
    let out = text(out);
    assert!(out.contains("Saved the anthropic API key"), "{out}");
    assert!(!out.contains("SECRET"), "{out}");
    assert!(p.opened.is_empty());
}

#[tokio::test]
async fn a_named_provider_logs_in_to_its_own_keyring_entry() {
    let flow = flow();
    let mut p = Script::new(&["2"], &["sk-ant-api03-work"]);
    let mut out = Vec::new();
    login(
        &flow,
        &providers(),
        Some(" Work "),
        &mut p,
        &no_env,
        &mut out,
    )
    .await
    .unwrap();
    assert_eq!(
        flow.store().get("work").unwrap(),
        Some(StoredCredential::ApiKey {
            key: "sk-ant-api03-work".into()
        })
    );
    assert_eq!(flow.store().get("anthropic").unwrap(), None);
    let out = text(out);
    assert!(out.contains("Saved the work API key"), "{out}");
}

#[tokio::test]
async fn an_unknown_provider_lists_the_configured_ones_and_stores_nothing() {
    let flow = flow();
    let mut p = Script::new(&[], &["k"]);
    let err = login(
        &flow,
        &providers(),
        Some("gateway"),
        &mut p,
        &no_env,
        &mut Vec::new(),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("gateway") && err.contains("anthropic, personal, work"),
        "{err}"
    );
    assert!(err.contains("mot login"), "{err}");
    assert!(flow.store().providers().is_empty());
}

#[tokio::test]
async fn a_providers_own_variable_is_the_one_that_shadows_its_login() {
    let flow = flow();
    let env = |k: &str| (k == "WORK_KEY").then(|| "sk-ant-api03-env".to_string());
    let mut out = Vec::new();
    login(
        &flow,
        &providers(),
        Some("work"),
        &mut Script::new(&["2"], &["k"]),
        &env,
        &mut out,
    )
    .await
    .unwrap();
    assert!(text(out).contains("WORK_KEY is set and takes precedence"));

    // Another provider's variable says nothing about `work`.
    let env = |k: &str| (k == "ANTHROPIC_API_KEY").then(|| "sk-ant-api03-env".to_string());
    let mut out = Vec::new();
    login(
        &flow,
        &providers(),
        Some("work"),
        &mut Script::new(&["2"], &["k"]),
        &env,
        &mut out,
    )
    .await
    .unwrap();
    assert!(!text(out).contains("takes precedence"));
}

#[tokio::test]
async fn oauth_login_opens_the_browser_validates_state_and_stores_the_tokens() {
    // One-shot token endpoint.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let n = sock.read(&mut buf).await.unwrap();
        let body = r#"{"access_token":"sk-ant-oat01-n","refresh_token":"r","expires_in":3600}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        sock.write_all(resp.as_bytes()).await.unwrap();
        sock.shutdown().await.ok();
        String::from_utf8_lossy(&buf[..n]).into_owned()
    });
    let flow = flow().with_endpoints(
        "https://claude.ai/oauth/authorize",
        format!("{base}/v1/oauth/token"),
    );

    // The state is generated inside `login`, so the paste answer is built
    // from the state in the URL the prompter was handed.
    struct Paster {
        opened: Vec<String>,
    }
    impl Prompter for Paster {
        fn line(&mut self, prompt: &str) -> Result<String> {
            if prompt.contains("Choose") {
                return Ok("1".into());
            }
            let url = self.opened.last().context("no url opened")?;
            let state = url
                .split(['?', '&'])
                .find_map(|kv| kv.strip_prefix("state="))
                .context("no state in the URL")?;
            Ok(format!(
                "http://localhost/callback?code=the-code&state={state}"
            ))
        }
        fn secret(&mut self, _: &str) -> Result<String> {
            bail!("no secret expected")
        }
        fn open_browser(&mut self, url: &str) -> bool {
            self.opened.push(url.to_string());
            true
        }
    }

    let mut p = Paster { opened: Vec::new() };
    let mut out = Vec::new();
    login(
        &flow,
        &providers(),
        Some("anthropic"),
        &mut p,
        &no_env,
        &mut out,
    )
    .await
    .unwrap();

    assert!(p.opened[0].starts_with("https://claude.ai/oauth/authorize?"));
    let out = text(out);
    assert!(out.contains("Signed in to anthropic (oauth)."), "{out}");
    assert!(
        out.contains(&p.opened[0]),
        "the URL is printed for manual opening"
    );
    assert!(matches!(
        flow.store().get("anthropic").unwrap(),
        Some(StoredCredential::OAuth { ref access_token, .. }) if access_token == "sk-ant-oat01-n"
    ));
    let request = server.await.unwrap();
    assert!(request.contains("code=the-code"), "{request}");
}

#[tokio::test]
async fn oauth_login_finishes_when_the_browser_hits_the_loopback() {
    let (base, server) = mot_test_token_server().await;
    let flow = flow().with_endpoints(
        "https://claude.ai/oauth/authorize",
        format!("{base}/v1/oauth/token"),
    );

    /// Picks OAuth, then "authorizes" by calling the redirect itself and
    /// never answers the paste prompt.
    struct Browser;
    impl Prompter for Browser {
        fn line(&mut self, _: &str) -> Result<String> {
            Ok("1".into())
        }
        fn line_async(&mut self, _: &str) -> BoxFuture<'static, Result<String>> {
            Box::pin(std::future::pending())
        }
        fn secret(&mut self, _: &str) -> Result<String> {
            bail!("no secret expected")
        }
        fn open_browser(&mut self, url: &str) -> bool {
            let url = reqwest::Url::parse(url).unwrap();
            let q: std::collections::HashMap<_, _> = url.query_pairs().into_owned().collect();
            let redirect = format!("{}?code=cb-code&state={}", q["redirect_uri"], q["state"]);
            tokio::spawn(async move {
                let port = reqwest::Url::parse(&redirect).unwrap().port().unwrap();
                let path = &redirect[redirect.find("/callback").unwrap()..];
                let mut sock = tokio::net::TcpStream::connect(("127.0.0.1", port))
                    .await
                    .unwrap();
                sock.write_all(format!("GET {path} HTTP/1.1\r\n\r\n").as_bytes())
                    .await
                    .unwrap();
                let mut page = String::new();
                sock.read_to_string(&mut page).await.unwrap();
            });
            true
        }
    }

    let mut out = Vec::new();
    login(
        &flow,
        &providers(),
        Some("anthropic"),
        &mut Browser,
        &no_env,
        &mut out,
    )
    .await
    .unwrap();
    assert!(text(out).contains("Waiting for the browser."));
    let request = server.await.unwrap();
    assert!(request.contains("code=cb-code"), "{request}");
    assert!(
        request.contains("redirect_uri=http%3A%2F%2Flocalhost%3A"),
        "{request}"
    );
    assert!(flow.store().get("anthropic").unwrap().is_some());
}

/// One-shot token endpoint. Returns the raw request it got.
async fn mot_test_token_server() -> (String, tokio::task::JoinHandle<String>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let n = sock.read(&mut buf).await.unwrap();
        let body = r#"{"access_token":"sk-ant-oat01-n","refresh_token":"r","expires_in":3600}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        sock.write_all(resp.as_bytes()).await.unwrap();
        sock.shutdown().await.ok();
        String::from_utf8_lossy(&buf[..n]).into_owned()
    });
    (base, server)
}

#[tokio::test]
async fn a_state_mismatch_fails_the_login_and_stores_nothing() {
    let flow = flow().with_endpoints("https://claude.ai/oauth/authorize", "http://127.0.0.1:9/t");
    let mut p = Script::new(&["1", "code#forged-state"], &[]);
    let err = login(
        &flow,
        &providers(),
        Some("anthropic"),
        &mut p,
        &no_env,
        &mut Vec::new(),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("does not match"), "{err}");
    assert_eq!(flow.store().get("anthropic").unwrap(), None);
}

#[tokio::test]
async fn an_unknown_menu_choice_is_rejected_before_anything_is_stored() {
    let flow = flow();
    let mut p = Script::new(&["7"], &[]);
    let err = login(
        &flow,
        &providers(),
        Some("anthropic"),
        &mut p,
        &no_env,
        &mut Vec::new(),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("unknown choice"), "{err}");
}

#[tokio::test]
async fn login_warns_when_an_environment_variable_will_shadow_the_new_login() {
    let flow = flow();
    let env = |k: &str| (k == "ANTHROPIC_API_KEY").then(|| "sk-ant-api03-env".to_string());
    let mut out = Vec::new();
    login(
        &flow,
        &providers(),
        Some("anthropic"),
        &mut Script::new(&["2"], &["k"]),
        &env,
        &mut out,
    )
    .await
    .unwrap();
    assert!(text(out).contains("ANTHROPIC_API_KEY is set and takes precedence"));
}

#[test]
fn logout_removes_one_provider_reports_missing_ones_and_supports_all() {
    let flow = flow();
    flow.save_api_key("anthropic", "a").unwrap();
    flow.save_api_key("other", "o").unwrap();
    flow.save_api_key("my-gateway", "g").unwrap();

    let mut out = Vec::new();
    logout(&flow, &providers(), Some("other"), false, &no_env, &mut out).unwrap();
    logout(&flow, &providers(), Some("other"), false, &no_env, &mut out).unwrap();
    let out = text(out);
    assert!(out.contains("Signed out of other."), "{out}");
    assert!(out.contains("No stored credentials for other."), "{out}");

    let mut out = Vec::new();
    logout(&flow, &providers(), None, true, &no_env, &mut out).unwrap();
    logout(&flow, &providers(), None, true, &no_env, &mut out).unwrap();
    let out = text(out);
    assert!(
        out.contains("Removed stored credentials for: anthropic, my-gateway."),
        "{out}"
    );
    assert!(out.contains("No stored credentials."), "{out}");
}

#[test]
fn logout_picker_lists_only_stored_credentials_and_mentions_a_lingering_env_var() {
    let flow = flow();
    flow.save_api_key("anthropic", "a").unwrap();
    flow.save_api_key("work", "w").unwrap();
    let env = |k: &str| (k == "ANTHROPIC_API_KEY").then(|| "x".to_string());
    let mut out = Vec::new();
    let mut p = Script::new(&["1"], &[]);
    super::logout(
        &flow,
        &providers(),
        None,
        false,
        true,
        &mut p,
        &env,
        &mut out,
    )
    .unwrap();
    let out = text(out);
    assert!(out.contains("Signed out of anthropic."), "{out}");
    assert!(out.contains("ANTHROPIC_API_KEY is still set"), "{out}");
    assert!(p.asked[0].contains("1) anthropic") && p.asked[0].contains("2) work"));
    assert_eq!(flow.store().get("anthropic").unwrap(), None);
    assert!(flow.store().get("work").unwrap().is_some());

    // Nothing stored: no menu at all.
    let flow = self::flow();
    let mut out = Vec::new();
    super::logout(
        &flow,
        &providers(),
        None,
        false,
        true,
        &mut Script::new(&[], &[]),
        &no_env,
        &mut out,
    )
    .unwrap();
    assert!(text(out).contains("No stored credentials."));
}

#[tokio::test]
async fn without_a_terminal_a_bare_login_or_logout_asks_for_a_name() {
    let flow = flow();
    let mut p = Script::new(&[], &[]);
    let err = super::login(
        &flow,
        &providers(),
        None,
        None,
        false,
        &mut p,
        &no_env,
        &mut Vec::new(),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("Pass a name: mot login <provider>"), "{err}");
    let err = super::logout(
        &flow,
        &providers(),
        None,
        false,
        false,
        &mut p,
        &no_env,
        &mut Vec::new(),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("Pass a name: mot logout <provider>"), "{err}");
    assert!(p.asked.is_empty());
}

#[tokio::test]
async fn the_login_picker_lists_providers_then_asks_for_the_method() {
    let flow = flow();
    // Providers: anthropic, personal, work, then "Add a new provider".
    let mut p = Script::new(&["3", "2"], &["sk-work"]);
    let mut out = Vec::new();
    super::login(
        &flow,
        &providers(),
        None,
        None,
        true,
        &mut p,
        &no_env,
        &mut out,
    )
    .await
    .unwrap();
    assert!(
        p.asked[0].contains("1) [anthropic]  Anthropic   Not signed in.")
            && p.asked[0].contains("3) [work]")
            && p.asked[0].contains("4) Add another provider..."),
        "{}",
        p.asked[0]
    );
    assert!(flow.store().get("work").unwrap().is_some());
}

#[tokio::test]
async fn adding_a_provider_asks_the_name_until_valid_and_free_then_appends_the_table() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");
    std::fs::write(&path, "# mine\nmax_parallel_tools = 3\n").unwrap();
    let flow = flow();
    // new provider, type 1, then: taken, invalid, valid, then the API key method.
    let mut p = Script::new(&["4", "1", "", "Bad/Name", "team-claude", "2"], &["k"]);
    let mut out = Vec::new();
    super::login(
        &flow,
        &providers(),
        Some(&path),
        None,
        true,
        &mut p,
        &no_env,
        &mut out,
    )
    .await
    .unwrap();
    let out = text(out);
    assert!(out.contains("\"anthropic\" is already set up"), "{out}");
    assert!(out.contains("Invalid name"), "{out}");
    let written = std::fs::read_to_string(&path).unwrap();
    assert!(
        written.starts_with("# mine\nmax_parallel_tools = 3\n"),
        "{written}"
    );
    assert!(written.contains("[providers.team-claude]\nkind = \"anthropic\""));
    assert!(flow.store().get("team-claude").unwrap().is_some());
    assert_eq!(flow.store().get("anthropic").unwrap(), None);
}

#[tokio::test]
async fn the_type_selector_offers_anthropic_openai_and_compatible_servers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");
    // Add a provider, then an unknown type number to stop after the prompt.
    let mut p = Script::new(&["4", "9"], &[]);
    let _ = super::login(
        &flow(),
        &providers(),
        Some(&path),
        None,
        true,
        &mut p,
        &no_env,
        &mut Vec::new(),
    )
    .await;
    let types = &p.asked[1];
    assert!(
        types.contains("1) Anthropic") && types.contains("2) OpenAI"),
        "{types}"
    );
    assert!(types.contains("3) OpenAI-compatible"), "{types}");
    assert!(!types.contains("4)"), "{types}");
}

#[tokio::test]
async fn adding_openai_goes_straight_to_an_api_key_and_writes_the_table() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");
    let flow = flow();
    // Add a provider, type 2 (OpenAI), default name, method 2 (API key).
    let mut p = Script::new(&["4", "2", "", "2"], &["sk-openai"]);
    let mut out = Vec::new();
    super::login(
        &flow,
        &providers(),
        Some(&path),
        None,
        true,
        &mut p,
        &no_env,
        &mut out,
    )
    .await
    .unwrap();
    let out = text(out);
    assert!(out.contains("Signing in to \"openai\" (OpenAI)."), "{out}");
    assert!(out.contains("Saved the openai API key"), "{out}");
    assert!(
        p.asked
            .iter()
            .any(|q| q.contains("ChatGPT Plus/Pro account")),
        "OpenAI offers a ChatGPT sign-in: {:?}",
        p.asked
    );
    assert!(matches!(
        flow.store().get("openai").unwrap(),
        Some(mot_providers::StoredCredential::ApiKey { key }) if key == "sk-openai"
    ));
    let config = crate::config::Config::load_from(&path).unwrap();
    assert_eq!(
        config.providers["openai"],
        crate::config::ProviderConfig::of(crate::config::Kind::OpenAi)
    );
}

#[tokio::test]
async fn adding_a_keyless_compatible_server_asks_url_and_key_then_stores_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");
    let flow = flow();
    // Add a provider, type 3 (OpenAI-compatible), a bad URL then a good
    // one, no key, and the default name (from the host).
    let mut p = Script::new(
        &[
            "4",
            "3",
            "localhost:11434",
            "http://localhost:11434/v1",
            "",
            "",
        ],
        &[],
    );
    let mut out = Vec::new();
    super::login(
        &flow,
        &providers(),
        Some(&path),
        None,
        true,
        &mut p,
        &no_env,
        &mut out,
    )
    .await
    .unwrap();
    let out = text(out);
    assert!(out.contains("Invalid URL."), "{out}");
    assert!(
        out.contains("Added \"localhost\". It needs no key."),
        "{out}"
    );
    assert_eq!(flow.store().get("localhost").unwrap(), None);
    let config = crate::config::Config::load_from(&path).unwrap();
    assert_eq!(
        config.providers["localhost"],
        provider_setup::NewProvider::compatible("http://localhost:11434/v1", true)
            .unwrap()
            .config()
    );
}

#[tokio::test]
async fn adding_a_compatible_server_with_a_key_stores_it_under_the_derived_name() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");
    let flow = flow();
    let mut p = Script::new(
        &["4", "3", "https://openrouter.ai/api/v1", "y", ""],
        &["sk-or"],
    );
    let mut out = Vec::new();
    super::login(
        &flow,
        &providers(),
        Some(&path),
        None,
        true,
        &mut p,
        &no_env,
        &mut out,
    )
    .await
    .unwrap();
    assert!(matches!(
        flow.store().get("openrouter").unwrap(),
        Some(mot_providers::StoredCredential::ApiKey { key }) if key == "sk-or"
    ));
    let config = crate::config::Config::load_from(&path).unwrap();
    let spec = &config.providers["openrouter"];
    assert_eq!(
        spec.base_url.as_deref(),
        Some("https://openrouter.ai/api/v1")
    );
    assert_eq!(spec.auth, None);
}

#[tokio::test]
async fn a_configured_openai_provider_signs_in_with_an_api_key() {
    let flow = flow();
    let registry = ProviderRegistry::new(
        [(
            "openai".to_string(),
            crate::config::ProviderConfig::of(crate::config::Kind::OpenAi),
        )]
        .into(),
        CredentialStore::with_backend(Arc::new(MemoryBackend::default())),
    )
    .unwrap();
    let mut p = Script::new(&["2"], &["sk-1"]);
    super::login(
        &flow,
        &registry,
        None,
        Some("openai"),
        false,
        &mut p,
        &no_env,
        &mut Vec::new(),
    )
    .await
    .unwrap();
    assert!(flow.store().get("openai").unwrap().is_some());
    assert!(p.asked.iter().any(|q| q.contains("Sign in with")));
}

#[tokio::test]
async fn the_picker_shows_login_state_and_a_relogin_says_it_replaces_the_old_one() {
    let flow = flow();
    flow.save_api_key("work", "old").unwrap();
    let mut p = Script::new(&["3", "2"], &["new"]);
    let mut out = Vec::new();
    super::login(
        &flow,
        &providers(),
        None,
        None,
        true,
        &mut p,
        &no_env,
        &mut out,
    )
    .await
    .unwrap();
    assert!(
        p.asked[0].contains(
            "3) [work]       Anthropic   Signed in with an API key. Pick to sign in again."
        ),
        "{}",
        p.asked[0]
    );
    let out = text(out);
    assert!(
        out.contains("Signing in to \"work\" (Anthropic). This replaces its stored api_key login."),
        "{out}"
    );
}

#[tokio::test]
async fn with_no_providers_login_goes_straight_to_adding_one_and_writes_after_signing_in() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");
    let empty = ProviderRegistry::new(
        Default::default(),
        CredentialStore::with_backend(Arc::new(MemoryBackend::default())),
    )
    .unwrap();
    let flow = flow();

    // Aborting at the method prompt writes nothing.
    let mut p = Script::new(&["1", ""], &[]);
    let err = super::login(
        &flow,
        &empty,
        Some(&path),
        None,
        true,
        &mut p,
        &no_env,
        &mut Vec::new(),
    )
    .await;
    assert!(err.is_err());
    assert!(!path.exists(), "no table without a login");

    let mut p = Script::new(&["1", "", "2"], &["sk"]);
    let mut out = Vec::new();
    super::login(
        &flow,
        &empty,
        Some(&path),
        None,
        true,
        &mut p,
        &no_env,
        &mut out,
    )
    .await
    .unwrap();
    assert!(p.asked[0].starts_with("Provider type:"), "{}", p.asked[0]);
    assert!(text(out).contains("No providers are configured yet"));
    let config = crate::config::Config::load_from(&path).unwrap();
    assert!(config.providers.contains_key("anthropic"));
    assert!(flow.store().get("anthropic").unwrap().is_some());
}

#[tokio::test]
async fn adding_a_provider_needs_a_config_location() {
    let mut p = Script::new(&["4", "1"], &[]);
    let err = super::login(
        &flow(),
        &providers(),
        None,
        None,
        true,
        &mut p,
        &no_env,
        &mut Vec::new(),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("config.toml"), "{err}");
}

#[test]
fn status_table_lists_sources_expiry_and_no_secrets() {
    let flow = flow();
    flow.store()
        .set(
            "anthropic",
            &StoredCredential::OAuth {
                access_token: "SECRET-A".into(),
                refresh_token: Some("SECRET-R".into()),
                expires_at: Some(1_000 + 2 * 3600 + 5 * 60),
            },
        )
        .unwrap();
    flow.save_api_key("my-gateway", "SECRET-G").unwrap();
    flow.save_api_key("other", "SECRET-O").unwrap();
    let env = |k: &str| (k == "MY_GATEWAY_API_KEY").then(|| "SECRET-E".to_string());
    let rows = flow.auth_status_with(&env);
    assert_eq!(
        rows.iter()
            .find(|r| r.provider == "anthropic")
            .unwrap()
            .status,
        AuthStatus::Keyring(CredentialKind::OAuth)
    );

    let mut out = Vec::new();
    status(&rows, 1_000, &mut out).unwrap();
    let out = text(out);
    let lines: Vec<&str> = out.lines().collect();
    assert!(lines[0].starts_with("PROVIDER"), "{out}");
    let row = |p: &str| lines.iter().find(|l| l.starts_with(p)).copied().unwrap();
    assert!(row("anthropic").contains("keyring (oauth)"), "{out}");
    assert!(
        row("anthropic").contains("access token expires in 2h 5m"),
        "{out}"
    );
    assert!(row("other").contains("keyring (api_key)"), "{out}");
    assert!(
        row("my-gateway").contains("env") && row("my-gateway").contains("MY_GATEWAY_API_KEY"),
        "{out}"
    );
    assert!(!out.contains("SECRET"), "{out}");

    // Nothing configured: Anthropic is still listed, as unauthenticated.
    let mut out = Vec::new();
    status(&self::flow().auth_status_with(&no_env), 0, &mut out).unwrap();
    assert!(text(out).contains("anthropic  unauthenticated"));
}

#[test]
fn expiry_wording() {
    assert!(expiry(100, 200).contains("expired"));
    assert!(expiry(230, 200).contains("<1m"));
    assert!(expiry(200 + 600, 200).contains("10m"));
}
