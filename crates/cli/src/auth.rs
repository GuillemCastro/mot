//! `mot login`, `mot logout` and `mot auth status`: terminal front ends over
//! `mot_providers::AuthFlow`, the same flow the TUI's `/login` modal drives.

use std::io::{BufRead, Write};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use mot_core::ProviderResolver;
use mot_providers::credentials::env_secret_in;
use mot_providers::{AuthFlow, AuthStatus, ProviderAuth};

use crate::providers::{DEFAULT_PROVIDER, ProviderRegistry};

/// The user-facing side of a login: prompts and the browser.
pub trait Prompter {
    /// Visible single-line answer.
    fn line(&mut self, prompt: &str) -> Result<String>;
    /// Answer that must not be echoed (API keys).
    fn secret(&mut self, prompt: &str) -> Result<String>;
    /// Best effort; `false` means the user has to open the URL themselves.
    fn open_browser(&mut self, url: &str) -> bool;
}

/// stdin/tty and the system browser.
pub struct Terminal;

impl Prompter for Terminal {
    fn line(&mut self, prompt: &str) -> Result<String> {
        let mut err = std::io::stderr();
        write!(err, "{prompt}")?;
        err.flush()?;
        let mut line = String::new();
        let n = std::io::stdin().lock().read_line(&mut line)?;
        if n == 0 {
            bail!("no input (stdin closed)");
        }
        Ok(line.trim().to_string())
    }

    fn secret(&mut self, prompt: &str) -> Result<String> {
        rpassword::prompt_password(prompt)
            .context("cannot read the key without echo (is there a terminal?); set the provider's API key environment variable instead")
    }

    fn open_browser(&mut self, url: &str) -> bool {
        crate::browser::open(url)
    }
}

type Env<'a> = &'a dyn Fn(&str) -> Option<String>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Method {
    OAuth,
    ApiKey,
}

fn choose_method(p: &mut dyn Prompter) -> Result<Method> {
    let answer = p.line(
        "Sign in with:\n  1) Claude Pro/Max account (browser OAuth)\n  2) API key\nChoose [1]: ",
    )?;
    match answer.to_ascii_lowercase().as_str() {
        "" | "1" | "oauth" | "browser" => Ok(Method::OAuth),
        "2" | "key" | "api" | "api key" | "api_key" => Ok(Method::ApiKey),
        other => bail!("unknown choice {other:?}; enter 1 or 2"),
    }
}

/// A configured provider's name, or an error listing the configured ones.
fn configured_name(providers: &ProviderRegistry, given: Option<&str>) -> Result<String> {
    let name = AuthFlow::normalize_provider_id(given.unwrap_or(DEFAULT_PROVIDER))?;
    if providers.kind(&name).is_none() {
        bail!(
            "unknown provider {name:?}. Configured providers: {}. Add one under \
             [providers.{name}] in config.toml",
            providers.names().join(", ")
        );
    }
    Ok(name)
}

/// `mot login [provider]`.
pub async fn login(
    flow: &AuthFlow,
    providers: &ProviderRegistry,
    provider: Option<&str>,
    p: &mut dyn Prompter,
    env: Env<'_>,
    out: &mut dyn Write,
) -> Result<()> {
    let provider = configured_name(providers, provider)?;
    let method = if providers.oauth_providers().contains(&provider) {
        choose_method(p)?
    } else {
        Method::ApiKey
    };

    match method {
        Method::ApiKey => {
            let key = p.secret(&format!("{provider} API key (input hidden): "))?;
            flow.save_api_key(&provider, &key)?;
            writeln!(out, "Saved the {provider} API key in the OS keyring.")?;
        }
        Method::OAuth => {
            let start = flow.begin_anthropic_oauth()?;
            writeln!(
                out,
                "Open this URL in your browser and authorize mot:\n\n{}\n",
                start.auth_url
            )?;
            if p.open_browser(&start.auth_url) {
                writeln!(out, "(opened in your browser)")?;
            }
            let pasted = p.line("Paste the code shown after authorizing (CODE#STATE): ")?;
            flow.complete_anthropic_oauth(&provider, &start.verifier, &start.state, &pasted)
                .await?;
            writeln!(out, "Signed in to {provider} (oauth).")?;
        }
    }
    if let Some((var, _)) = env_secret_in(&providers.env_vars(&provider), env) {
        writeln!(
            out,
            "Note: {var} is set and takes precedence over the stored login."
        )?;
    }
    Ok(())
}

/// `mot logout [provider] [--all]`.
pub fn logout(
    flow: &AuthFlow,
    providers: &ProviderRegistry,
    provider: Option<&str>,
    all: bool,
    env: Env<'_>,
    out: &mut dyn Write,
) -> Result<()> {
    if all {
        let removed = flow.logout_all()?;
        if removed.is_empty() {
            writeln!(out, "No stored credentials.")?;
        } else {
            writeln!(
                out,
                "Removed stored credentials for: {}.",
                removed.join(", ")
            )?;
        }
        return Ok(());
    }
    // A name that is no longer configured can still hold stored credentials.
    let provider = match provider {
        Some(given) => AuthFlow::normalize_provider_id(given)?,
        None => DEFAULT_PROVIDER.to_string(),
    };
    if flow.logout(&provider)? {
        writeln!(out, "Signed out of {provider}.")?;
    } else {
        writeln!(out, "No stored credentials for {provider}.")?;
    }
    if let Some((var, _)) = env_secret_in(&providers.env_vars(&provider), env) {
        writeln!(
            out,
            "Note: {var} is still set in the environment and will keep being used."
        )?;
    }
    Ok(())
}

/// `mot auth status`.
pub fn status(rows: &[ProviderAuth], now: i64, out: &mut dyn Write) -> Result<()> {
    const HEADER: [&str; 3] = ["PROVIDER", "STATUS", "DETAIL"];
    let table: Vec<[String; 3]> = rows
        .iter()
        .map(|r| {
            [
                r.provider.clone(),
                r.status.label().to_string(),
                detail(r, now),
            ]
        })
        .collect();
    let mut widths = HEADER.map(str::len);
    for row in &table {
        for (w, cell) in widths.iter_mut().zip(row) {
            *w = (*w).max(cell.chars().count());
        }
    }
    let line = |cells: [&str; 3]| {
        format!(
            "{:<w0$}  {:<w1$}  {}",
            cells[0],
            cells[1],
            cells[2],
            w0 = widths[0],
            w1 = widths[1]
        )
        .trim_end()
        .to_string()
    };
    writeln!(out, "{}", line(HEADER))?;
    for row in &table {
        writeln!(out, "{}", line([&row[0], &row[1], &row[2]]))?;
    }
    Ok(())
}

fn detail(r: &ProviderAuth, now: i64) -> String {
    match &r.status {
        AuthStatus::Env { var } => var.clone(),
        AuthStatus::Keyring(_) => r.expires_at.map(|e| expiry(e, now)).unwrap_or_default(),
        AuthStatus::Unauthenticated => r.note.clone().unwrap_or_default(),
    }
}

fn expiry(expires_at: i64, now: i64) -> String {
    let left = expires_at - now;
    if left <= 0 {
        return "access token expired (renewed on next use)".to_string();
    }
    let (h, m) = (left / 3600, left % 3600 / 60);
    match (h, m) {
        (0, 0) => "access token expires in <1m (renewed automatically)".to_string(),
        (0, m) => format!("access token expires in {m}m (renewed automatically)"),
        (h, m) => format!("access token expires in {h}h {m}m (renewed automatically)"),
    }
}

pub fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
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

    /// The built-in `anthropic` plus `work` (own env var) and `personal`.
    fn providers() -> ProviderRegistry {
        let table = |env: Option<&str>| crate::config::ProviderConfig {
            kind: crate::config::Kind::Anthropic,
            base_url: None,
            api_key_env: env.map(str::to_string),
            web_search_model: None,
        };
        ProviderRegistry::new(
            [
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
        login(&flow, &providers(), None, &mut p, &no_env, &mut out)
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
        assert!(err.contains("[providers.gateway]"), "{err}");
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

        // The built-in's variable says nothing about `work`.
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
                Ok(format!("the-code#{state}"))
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
    async fn a_state_mismatch_fails_the_login_and_stores_nothing() {
        let flow =
            flow().with_endpoints("https://claude.ai/oauth/authorize", "http://127.0.0.1:9/t");
        let mut p = Script::new(&["1", "code#forged-state"], &[]);
        let err = login(&flow, &providers(), None, &mut p, &no_env, &mut Vec::new())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("does not match"), "{err}");
        assert_eq!(flow.store().get("anthropic").unwrap(), None);
    }

    #[tokio::test]
    async fn an_unknown_menu_choice_is_rejected_before_anything_is_stored() {
        let flow = flow();
        let mut p = Script::new(&["7"], &[]);
        let err = login(&flow, &providers(), None, &mut p, &no_env, &mut Vec::new())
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
            None,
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
    fn logout_defaults_to_anthropic_and_mentions_a_lingering_env_var() {
        let flow = flow();
        flow.save_api_key("anthropic", "a").unwrap();
        let env = |k: &str| (k == "ANTHROPIC_API_KEY").then(|| "x".to_string());
        let mut out = Vec::new();
        logout(&flow, &providers(), None, false, &env, &mut out).unwrap();
        let out = text(out);
        assert!(out.contains("Signed out of anthropic."), "{out}");
        assert!(out.contains("ANTHROPIC_API_KEY is still set"), "{out}");
        assert_eq!(flow.store().get("anthropic").unwrap(), None);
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
}
