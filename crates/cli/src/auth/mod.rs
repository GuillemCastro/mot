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
    let path =
        config_path.context("cannot locate config.toml because your home directory is unknown")?;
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
mod tests;
