//! `mot login`, `mot logout` and `mot auth status`: terminal front ends over
//! `mot_providers::AuthFlow`, the same flow the TUI's `/login` modal drives.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures_util::future::BoxFuture;

use anyhow::{Context, Result, bail};
use mot_core::ProviderResolver;
use mot_providers::credentials::env_secret_in;
use mot_providers::{AuthFlow, AuthStatus, CredentialKind, ProviderAuth};

use crate::config::Kind;
use crate::provider_setup::{self, COMPATIBLE_LABEL, NewProvider};
use crate::providers::{NO_PROVIDERS, ProviderRegistry};

/// The user-facing side of a login: prompts and the browser.
pub trait Prompter {
    /// Visible single-line answer.
    fn line(&mut self, prompt: &str) -> Result<String>;
    /// A visible line read without blocking, so a login can race it against
    /// the browser callback. The default reads [`line`](Self::line) at once.
    fn line_async(&mut self, prompt: &str) -> BoxFuture<'static, Result<String>> {
        let answer = self.line(prompt);
        Box::pin(async move { answer })
    }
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

    /// Reads on a thread of its own. If the callback wins, the thread stays
    /// blocked on stdin until the process exits, which `mot login` does next.
    fn line_async(&mut self, prompt: &str) -> BoxFuture<'static, Result<String>> {
        let mut err = std::io::stderr();
        let _ = write!(err, "{prompt}");
        let _ = err.flush();
        let (tx, rx) = tokio::sync::oneshot::channel();
        std::thread::spawn(move || {
            let mut line = String::new();
            let answer = match std::io::stdin().lock().read_line(&mut line) {
                Ok(0) => Err(anyhow::anyhow!("no input (stdin closed)")),
                Ok(_) => Ok(line.trim().to_string()),
                Err(e) => Err(e.into()),
            };
            let _ = tx.send(answer);
        });
        Box::pin(async move { rx.await.context("stdin reader stopped")? })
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

/// How long a login waits for the browser before giving up.
const CALLBACK_TIMEOUT: Duration = Duration::from_secs(600);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Method {
    OAuth,
    ApiKey,
    /// A keyless server: nothing to store.
    None,
}

/// Print a numbered menu and read the choice (1-based, Enter takes the first
/// entry). Returns the zero-based index.
fn pick(p: &mut dyn Prompter, title: &str, options: &[String]) -> Result<usize> {
    let mut menu = format!("{title}\n");
    for (i, o) in options.iter().enumerate() {
        menu.push_str(&format!("  {}) {o}\n", i + 1));
    }
    menu.push_str("Choose [1]: ");
    let answer = p.line(&menu)?;
    if answer.is_empty() {
        return Ok(0);
    }
    match answer.parse::<usize>() {
        Ok(n) if (1..=options.len()).contains(&n) => Ok(n - 1),
        _ => bail!(
            "unknown choice {answer:?}. Enter a number from 1 to {}",
            options.len()
        ),
    }
}

fn choose_method(p: &mut dyn Prompter, kind: Kind) -> Result<Method> {
    let options = [
        format!("{} (browser OAuth)", kind.oauth_label()),
        "API key".to_string(),
    ];
    Ok(match pick(p, "Sign in with:", &options)? {
        0 => Method::OAuth,
        _ => Method::ApiKey,
    })
}

/// A configured provider's name, or an error listing the configured ones.
fn configured_name(providers: &ProviderRegistry, given: &str) -> Result<String> {
    let name = AuthFlow::normalize_provider_id(given)?;
    if providers.kind(&name).is_none() {
        let names = providers.names();
        if names.is_empty() {
            bail!("unknown provider {name:?}: {NO_PROVIDERS}");
        }
        bail!(
            "unknown provider {name:?}. Configured providers: {}. Run `mot login` to add one",
            names.join(", ")
        );
    }
    Ok(name)
}

/// What a login needs to know about its provider.
struct Target {
    name: String,
    kind: Kind,
    env_vars: Vec<String>,
    /// Still to be written to `config.toml`, once the login succeeded.
    new_in: Option<(PathBuf, NewProvider)>,
    /// An OpenAI-compatible server: no browser login.
    compatible: bool,
}

impl Target {
    fn configured(providers: &ProviderRegistry, name: String) -> Option<Self> {
        Some(Self {
            kind: providers.kind(&name)?,
            env_vars: providers.env_vars(&name),
            compatible: providers.is_compatible(&name),
            name,
            new_in: None,
        })
    }
}

const ADD_PROVIDER: &str = "Add another provider...";

/// One picker row: the name, its kind and whether it is signed in.
fn provider_rows(flow: &AuthFlow, providers: &ProviderRegistry, env: Env<'_>) -> Vec<String> {
    let status = flow.auth_status_for(env, &providers.configured());
    let names = providers.names();
    let width = names.iter().map(|n| n.len()).max().unwrap_or(0) + 2;
    names
        .iter()
        .map(|name| {
            let kind = providers.kind(name).map_or("", Kind::label);
            let state = match status
                .iter()
                .find(|r| &r.provider == name)
                .map(|r| &r.status)
            {
                Some(AuthStatus::Keyring(CredentialKind::OAuth)) => {
                    "Signed in with OAuth. Pick to sign in again.".to_string()
                }
                Some(AuthStatus::Keyring(CredentialKind::ApiKey)) => {
                    "Signed in with an API key. Pick to sign in again.".to_string()
                }
                Some(AuthStatus::Env { var }) => format!("Using {var} from the environment."),
                _ => "Not signed in.".to_string(),
            };
            format!("{:<width$}  {kind:<10}  {state}", format!("[{name}]"))
        })
        .collect()
}

/// The "Add another provider" steps: its kind, then a name that is free. The
/// `[providers.<name>]` table is written after the login succeeds.
fn add_provider(
    providers: &ProviderRegistry,
    config_path: Option<&Path>,
    p: &mut dyn Prompter,
    out: &mut dyn Write,
) -> Result<Target> {
    let path = config_path.context("cannot locate config.toml (set HOME or XDG_CONFIG_HOME)")?;
    let mut labels: Vec<String> = Kind::ALL.iter().map(|k| k.label().to_string()).collect();
    labels.push(COMPATIBLE_LABEL.to_string());
    let choice = pick(p, "Provider type:", &labels)?;
    let (new, default) = match Kind::ALL.get(choice) {
        Some(&kind) => (NewProvider::of(kind), kind.label().to_ascii_lowercase()),
        None => {
            let new = compatible_server(p, out)?;
            let url = new.base_url.as_deref().unwrap_or_default();
            let default = provider_setup::name_from_url(url)
                .unwrap_or_else(|| provider_setup::COMPATIBLE_ID.to_string());
            (new, default)
        }
    };
    let taken = providers.names();
    let name = loop {
        let answer = p.line(&format!("Name for this provider [{default}]: "))?;
        let name = if answer.is_empty() { &default } else { &answer };
        if provider_setup::valid_name(name).is_none() {
            writeln!(
                out,
                "Invalid name {name:?}: use lowercase letters, digits, '.', '_' or '-'."
            )?;
        } else if taken.contains(name) {
            writeln!(
                out,
                "{name:?} is already set up. Pick another name, or choose it from the list to sign in again."
            )?;
        } else {
            break name.clone();
        }
    };
    Ok(Target {
        env_vars: mot_providers::credentials::env_vars(&name),
        name,
        kind: new.kind,
        compatible: new.base_url.is_some(),
        new_in: Some((path.to_path_buf(), new)),
    })
}

/// The OpenAI-compatible steps: the server's URL, asked again until it is
/// valid, then whether it needs a key.
fn compatible_server(p: &mut dyn Prompter, out: &mut dyn Write) -> Result<NewProvider> {
    let url = loop {
        let answer = p.line("Base URL (e.g. http://localhost:11434/v1): ")?;
        match provider_setup::check_base_url(&answer) {
            Ok(url) => break url,
            Err(e) => writeln!(out, "Invalid URL. {e}")?,
        }
    };
    let keyless = loop {
        let answer = p.line("Does this server need an API key? [y/N]: ")?;
        match answer.to_ascii_lowercase().as_str() {
            "" | "n" | "no" => break true,
            "y" | "yes" => break false,
            _ => writeln!(out, "Answer y or n.")?,
        }
    };
    NewProvider::compatible(&url, keyless)
}

/// `mot login [provider]`: sign in to a configured provider, storing the
/// credential under its name. Without a name, an interactive picker (needs
/// `tty`) that can also add a provider to `config.toml`.
#[allow(clippy::too_many_arguments)]
pub async fn login(
    flow: &AuthFlow,
    providers: &ProviderRegistry,
    config_path: Option<&Path>,
    provider: Option<&str>,
    tty: bool,
    p: &mut dyn Prompter,
    env: Env<'_>,
    out: &mut dyn Write,
) -> Result<()> {
    let target = match provider {
        Some(given) => {
            let name = configured_name(providers, given)?;
            Target::configured(providers, name).context("provider vanished")?
        }
        None => {
            if !tty {
                bail!(
                    "no provider given and stdin is not a terminal. Pass a name: mot login <provider>"
                );
            }
            let mut names = providers.names();
            if names.is_empty() {
                writeln!(out, "No providers are configured yet. Let's add one.")?;
                add_provider(providers, config_path, p, out)?
            } else {
                let mut options = provider_rows(flow, providers, env);
                options.push(ADD_PROVIDER.to_string());
                let i = pick(p, "Sign in to:", &options)?;
                if i == names.len() {
                    add_provider(providers, config_path, p, out)?
                } else {
                    let name = names.swap_remove(i);
                    Target::configured(providers, name).context("provider vanished")?
                }
            }
        }
    };
    sign_in(flow, target, p, env, out).await
}

async fn sign_in(
    flow: &AuthFlow,
    target: Target,
    p: &mut dyn Prompter,
    env: Env<'_>,
    out: &mut dyn Write,
) -> Result<()> {
    let provider = &target.name;
    let kind = target.kind.label();
    let existing = flow.store().get(provider).ok().flatten();
    match existing {
        Some(c) => writeln!(
            out,
            "Signing in to \"{provider}\" ({kind}). This replaces its stored {} login.",
            c.kind()
        )?,
        None => writeln!(out, "Signing in to \"{provider}\" ({kind}).")?,
    }
    let keyless = target.new_in.as_ref().is_some_and(|(_, new)| new.keyless);
    let method = if keyless {
        Method::None
    } else if target.kind.supports_oauth() && !target.compatible {
        choose_method(p, target.kind)?
    } else {
        Method::ApiKey
    };

    match method {
        Method::None => {}
        Method::ApiKey => {
            let key = p.secret(&format!("{provider} API key (input hidden): "))?;
            flow.save_api_key(provider, &key)?;
            writeln!(out, "Saved the {provider} API key in the OS keyring.")?;
        }
        Method::OAuth => {
            let pending = flow.begin_oauth(target.kind.oauth_kind()).await?;
            let start = pending.start;
            writeln!(
                out,
                "Open this URL in your browser and authorize mot:\n\n{}\n",
                start.auth_url
            )?;
            if p.open_browser(&start.auth_url) {
                writeln!(out, "(opened in your browser)")?;
            }
            match pending.callback {
                Some(callback) => {
                    writeln!(
                        out,
                        "Waiting for the browser. If it runs on another machine, paste the URL it was redirected to."
                    )?;
                    out.flush()?;
                    let waited =
                        tokio::time::timeout(CALLBACK_TIMEOUT, callback.wait(&start.state));
                    tokio::select! {
                        waited = waited => {
                            let code = waited.map_err(|_| {
                                anyhow::anyhow!("no answer from the browser in 10 minutes. Run `mot login` again")
                            })??;
                            flow.finish_oauth(provider, &start, &code).await?;
                        }
                        pasted = p.line_async("Redirected URL: ") => {
                            flow.complete_oauth(provider, &start, &pasted?).await?;
                        }
                    }
                }
                None => {
                    let pasted = p.line("Paste the code shown after authorizing (CODE#STATE): ")?;
                    flow.complete_oauth(provider, &start, &pasted).await?;
                }
            }
            writeln!(out, "Signed in to {provider} (oauth).")?;
        }
    }
    if let Some((path, new)) = &target.new_in {
        provider_setup::append_provider(path, provider, new)?;
        if new.keyless {
            writeln!(out, "Added \"{provider}\". It needs no key.")?;
        }
    }
    if let Some((var, _)) = env_secret_in(&target.env_vars, env) {
        writeln!(
            out,
            "Note: {var} is set and takes precedence over the stored login."
        )?;
    }
    Ok(())
}

/// `mot logout [provider] [--all]`. Without a name, a picker of the providers
/// that have stored credentials (needs `tty`).
#[allow(clippy::too_many_arguments)]
pub fn logout(
    flow: &AuthFlow,
    providers: &ProviderRegistry,
    provider: Option<&str>,
    all: bool,
    tty: bool,
    p: &mut dyn Prompter,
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
        None => {
            if !tty {
                bail!(
                    "no provider given and stdin is not a terminal. Pass a name: mot logout <provider>"
                );
            }
            let mut stored = flow.store().providers();
            if stored.is_empty() {
                writeln!(out, "No stored credentials.")?;
                return Ok(());
            }
            let i = pick(p, "Sign out of:", &stored)?;
            stored.swap_remove(i)
        }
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
        let flow =
            flow().with_endpoints("https://claude.ai/oauth/authorize", "http://127.0.0.1:9/t");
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
            out.contains(
                "Signing in to \"work\" (Anthropic). This replaces its stored api_key login."
            ),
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
}
