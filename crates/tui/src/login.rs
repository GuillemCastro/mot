//! The `/login` and `/logout` modals as pure state machines. Keys, pastes and
//! backend replies go in; [`Effect`]s (carrying a request id) and finished
//! results come out. Nothing here touches I/O or the terminal.
//!
//! Every request gets a fresh id from [`ReqIds`]; a modal only accepts the
//! reply to the request it is currently waiting for, so a late reply for an
//! abandoned flow can never affect a newer one.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use crate::state::Effect;
use crate::{AuthEntry, AuthSource, OAuthStart, ProviderKind, Secret};

const BACKEND_STOPPED: &str = "The backend stopped responding.";

/// Source of unique request ids.
#[derive(Debug, Default)]
pub struct ReqIds(u64);

impl ReqIds {
    pub fn next(&mut self) -> u64 {
        self.0 += 1;
        self.0
    }
}

/// A backend reply, already detached from its oneshot channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthReply {
    Status(Vec<AuthEntry>),
    /// Result of saving a key, completing OAuth or logging out.
    Entries(Result<Vec<AuthEntry>, String>),
    Oauth(Result<OAuthStart, String>),
    /// The backend dropped the reply channel.
    Dropped,
}

/// What a key did to a modal.
#[derive(Debug, PartialEq, Eq)]
pub enum ModalKey {
    Stay,
    Close,
    Send(Effect),
}

/// A finished flow: the refreshed provider status and what to tell the user.
#[derive(Debug, PartialEq, Eq)]
pub struct AuthDone {
    pub entries: Vec<AuthEntry>,
    pub notice: String,
    /// The provider that was just signed in to, for a login.
    pub signed_in: Option<String>,
}

/// One `•` per character, never the characters.
pub fn masked(secret: &Secret) -> String {
    "•".repeat(secret.char_count())
}

/// Why `name` cannot be a provider name, if it cannot. Same rule as
/// `mot login`: lowercase letters, digits, '.', '_' and '-', starting with a
/// letter or digit.
pub fn name_problem(name: &str) -> Option<&'static str> {
    let mut chars = name.chars();
    let valid = chars
        .next()
        .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        && chars
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-'));
    (!valid).then_some("Use lowercase letters, digits, '.', '_' or '-'.")
}

/// A provider name taken from an endpoint's host: `api.` and `www.` and the
/// TLD are dropped (`openrouter.ai` gives `openrouter`, `localhost` gives
/// `localhost`). IP addresses give nothing.
pub fn name_from_url(url: &str) -> Option<String> {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let authority = rest.split(['/', '?', '#']).next()?;
    let authority = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    if authority.starts_with('[') {
        return None; // IPv6
    }
    let host = authority.split(':').next()?.to_ascii_lowercase();
    if host.is_empty() || host.chars().all(|c| c.is_ascii_digit() || c == '.') {
        return None; // empty or IPv4
    }
    let mut labels: Vec<&str> = host.split('.').filter(|l| !l.is_empty()).collect();
    while labels.len() > 1 && matches!(labels[0], "api" | "www") {
        labels.remove(0);
    }
    if labels.len() > 1 {
        labels.pop(); // TLD
    }
    let name = labels.last()?;
    name_problem(name).is_none().then(|| name.to_string())
}

/// Why `url` cannot be a base URL, if it cannot. The backend checks again.
fn url_problem(url: &str) -> Option<&'static str> {
    let host = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .map(|rest| rest.split(['/', '?', '#']).next().unwrap_or(""));
    match host {
        None => Some("Start with http:// or https://."),
        Some("") => Some("Add a host, e.g. http://localhost:11434/v1."),
        Some(_) if url.contains(char::is_whitespace) => Some("Remove the spaces."),
        Some(_) => None,
    }
}

fn cycle(i: usize, n: usize, down: bool) -> usize {
    if down { (i + 1) % n } else { (i + n - 1) % n }
}

fn plain(key: &KeyEvent) -> bool {
    !key.modifiers
        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
}

fn is_ctrl_u(key: &KeyEvent) -> bool {
    key.code == KeyCode::Char('u') && key.modifiers.contains(KeyModifiers::CONTROL)
}

// ---- /login ----------------------------------------------------------------

pub enum LoginStep {
    /// The configured providers, then "Add another provider...".
    Provider {
        selected: usize,
    },
    /// Which kind of provider to add.
    Kind {
        selected: usize,
    },
    /// Base URL of the server being added (kinds with `base_url`).
    BaseUrl {
        input: String,
    },
    /// Name for the provider being added.
    Name {
        input: String,
    },
    /// Whether the server being added needs a key: `0` = yes, `1` = no.
    KeyNeeded {
        selected: usize,
    },
    /// Kinds with a browser login only: `0` = OAuth, `1` = API key.
    Method {
        selected: usize,
    },
    ApiKey {
        key: Secret,
    },
    /// `BeginOAuth` in flight.
    Starting,
    Code {
        start: OAuthStart,
        input: String,
    },
    /// `SaveApiKey` in flight.
    Saving,
    /// `AddKeyless` in flight.
    Adding,
    /// `CompleteOAuth` in flight. The start is kept so a failure can retry.
    SigningIn {
        start: OAuthStart,
    },
}

pub struct LoginModal {
    pub step: LoginStep,
    /// Configured providers when the modal opened.
    pub providers: Vec<AuthEntry>,
    pub kinds: Vec<ProviderKind>,
    /// Provider chosen or named so far (empty on the first steps).
    pub provider: String,
    /// Kind of the chosen provider.
    pub kind: Option<ProviderKind>,
    /// The provider is being added, not just signed in to again.
    pub is_new: bool,
    /// Base URL of the server being added, once entered.
    pub base_url: String,
    pub error: Option<String>,
    pending: Option<u64>,
    /// The `AwaitOAuth` request waiting for the browser, while on `Code`.
    callback: Option<u64>,
    /// An effect a reply produced, for [`take_effect`](Self::take_effect).
    outbox: Option<Effect>,
}

impl LoginModal {
    /// With no provider yet, goes straight to adding one.
    pub fn new(providers: &[AuthEntry], kinds: &[ProviderKind]) -> Self {
        let mut modal = Self {
            step: LoginStep::Provider { selected: 0 },
            providers: providers
                .iter()
                .filter(|e| !e.kind.is_empty())
                .cloned()
                .collect(),
            kinds: kinds.to_vec(),
            provider: String::new(),
            kind: None,
            is_new: false,
            base_url: String::new(),
            error: None,
            pending: None,
            callback: None,
            outbox: None,
        };
        if modal.providers.is_empty() {
            modal.begin_add();
        }
        modal
    }

    /// Rows of the provider list: one per provider, plus the add row when a
    /// kind can be added.
    pub fn rows(&self) -> usize {
        self.providers.len() + usize::from(!self.kinds.is_empty())
    }

    /// Index of the "Add another provider..." row.
    pub fn add_row(&self) -> usize {
        self.providers.len()
    }

    /// Label of a kind id, falling back to the id.
    pub fn kind_label<'a>(&'a self, id: &'a str) -> &'a str {
        self.kinds
            .iter()
            .find(|k| k.id == id)
            .map_or(id, |k| k.label.as_str())
    }

    /// The stored login the chosen provider already has, if any.
    pub fn existing(&self) -> Option<&AuthEntry> {
        self.providers
            .iter()
            .find(|e| e.provider == self.provider && !self.is_new)
    }

    /// Waiting for the backend. Only Esc does anything.
    pub fn is_busy(&self) -> bool {
        matches!(
            self.step,
            LoginStep::Starting
                | LoginStep::Saving
                | LoginStep::Adding
                | LoginStep::SigningIn { .. }
        )
    }

    pub fn key(&mut self, key: KeyEvent, ids: &mut ReqIds) -> ModalKey {
        if self.is_busy() {
            return if key.code == KeyCode::Esc {
                ModalKey::Close
            } else {
                ModalKey::Stay
            };
        }
        self.error = None;
        match key.code {
            KeyCode::Esc => return self.back(),
            KeyCode::Enter => return self.enter(ids),
            KeyCode::Up => self.select(false),
            KeyCode::Down => self.select(true),
            KeyCode::Backspace => self.backspace(),
            _ if is_ctrl_u(&key) => self.clear_input(),
            KeyCode::Char(c) if plain(&key) => self.type_char(c),
            _ => {}
        }
        ModalKey::Stay
    }

    /// Bracketed paste into the focused input. Line breaks are dropped.
    pub fn paste(&mut self, text: &str) {
        if self.is_busy() {
            return;
        }
        self.error = None;
        for c in text.trim().chars().filter(|c| !matches!(c, '\r' | '\n')) {
            self.type_char(c);
        }
    }

    fn select(&mut self, down: bool) {
        let rows = self.rows();
        let kinds = self.kinds.len();
        match &mut self.step {
            LoginStep::Provider { selected } if rows > 0 => {
                *selected = cycle(*selected, rows, down)
            }
            LoginStep::Kind { selected } if kinds > 0 => *selected = cycle(*selected, kinds, down),
            LoginStep::Method { selected } | LoginStep::KeyNeeded { selected } => {
                *selected = cycle(*selected, 2, down)
            }
            _ => {}
        }
    }

    fn type_char(&mut self, c: char) {
        match &mut self.step {
            LoginStep::Name { input }
            | LoginStep::BaseUrl { input }
            | LoginStep::Code { input, .. } => input.push(c),
            LoginStep::ApiKey { key } => key.push(c),
            _ => {}
        }
    }

    fn backspace(&mut self) {
        match &mut self.step {
            LoginStep::Name { input }
            | LoginStep::BaseUrl { input }
            | LoginStep::Code { input, .. } => {
                input.pop();
            }
            LoginStep::ApiKey { key } => key.pop(),
            _ => {}
        }
    }

    fn clear_input(&mut self) {
        match &mut self.step {
            LoginStep::Name { input }
            | LoginStep::BaseUrl { input }
            | LoginStep::Code { input, .. } => input.clear(),
            LoginStep::ApiKey { key } => key.clear(),
            _ => {}
        }
    }

    /// The kind id to send along when the provider does not exist yet.
    fn new_kind(&self) -> Option<String> {
        self.kind
            .as_ref()
            .filter(|_| self.is_new)
            .map(|k| k.id.clone())
    }

    fn oauth(&self) -> bool {
        self.kind.as_ref().is_some_and(|k| k.oauth)
    }

    /// Adding a kind that asks for a base URL.
    fn adds_server(&self) -> bool {
        self.is_new && self.kind.as_ref().is_some_and(|k| k.base_url)
    }

    /// The base URL to send along when adding a server.
    fn new_base_url(&self) -> Option<String> {
        self.adds_server().then(|| self.base_url.clone())
    }

    /// Name suggested for the provider being added: from the server's host,
    /// else the kind id.
    pub fn default_name(&self) -> String {
        let kind = self.kind.as_ref().map_or("", |k| k.id.as_str());
        if self.adds_server() {
            name_from_url(&self.base_url).unwrap_or_else(|| kind.to_string())
        } else {
            kind.to_string()
        }
    }

    /// Start adding a provider: its kind first.
    fn begin_add(&mut self) {
        self.is_new = true;
        self.provider.clear();
        self.base_url.clear();
        if self.kinds.is_empty() {
            self.is_new = false;
            self.step = LoginStep::Provider { selected: 0 };
        } else {
            self.step = LoginStep::Kind { selected: 0 };
        }
    }

    /// The step the provider was chosen or named on.
    fn before_method(&self) -> LoginStep {
        if self.is_new {
            LoginStep::Name {
                input: self.provider.clone(),
            }
        } else {
            let selected = self
                .providers
                .iter()
                .position(|e| e.provider == self.provider)
                .unwrap_or(0);
            LoginStep::Provider { selected }
        }
    }

    /// Back to the provider list, on its "Add" row.
    fn list(&self) -> LoginStep {
        LoginStep::Provider {
            selected: self.add_row(),
        }
    }

    /// The kind list, on the chosen kind.
    fn kind_step(&self) -> LoginStep {
        let selected = self
            .kinds
            .iter()
            .position(|k| Some(&k.id) == self.kind.as_ref().map(|k| &k.id))
            .unwrap_or(0);
        LoginStep::Kind { selected }
    }

    fn back(&mut self) -> ModalKey {
        self.step = match &self.step {
            LoginStep::Provider { .. } => return ModalKey::Close,
            LoginStep::Kind { .. } if self.providers.is_empty() => return ModalKey::Close,
            LoginStep::Kind { .. } => self.list(),
            LoginStep::BaseUrl { .. } => self.kind_step(),
            LoginStep::Name { .. } if self.adds_server() => LoginStep::BaseUrl {
                input: self.base_url.clone(),
            },
            LoginStep::KeyNeeded { .. } => self.before_method(),
            LoginStep::Name { .. } if self.kind.is_some() => {
                let selected = self
                    .kinds
                    .iter()
                    .position(|k| Some(&k.id) == self.kind.as_ref().map(|k| &k.id))
                    .unwrap_or(0);
                LoginStep::Kind { selected }
            }
            LoginStep::Name { .. } if self.providers.is_empty() => return ModalKey::Close,
            LoginStep::Name { .. } => self.list(),
            LoginStep::Method { .. } => self.before_method(),
            LoginStep::ApiKey { .. } if self.oauth() => LoginStep::Method { selected: 1 },
            LoginStep::ApiKey { .. } if self.adds_server() => LoginStep::KeyNeeded { selected: 0 },
            LoginStep::ApiKey { .. } => self.before_method(),
            LoginStep::Code { .. } => {
                self.step = LoginStep::Method { selected: 0 };
                self.callback = None;
                return ModalKey::Send(Effect::CancelOAuth);
            }
            LoginStep::Starting
            | LoginStep::Saving
            | LoginStep::Adding
            | LoginStep::SigningIn { .. } => {
                return ModalKey::Close;
            }
        };
        ModalKey::Stay
    }

    /// The provider is decided: kinds with a browser login offer a method,
    /// servers being added ask whether they need a key.
    fn after_target(&mut self) {
        self.step = if self.adds_server() {
            LoginStep::KeyNeeded { selected: 0 }
        } else if self.oauth() {
            LoginStep::Method { selected: 0 }
        } else {
            LoginStep::ApiKey {
                key: Secret::new(""),
            }
        };
    }

    fn send(&mut self, ids: &mut ReqIds, effect: impl FnOnce(u64) -> Effect) -> ModalKey {
        let req = ids.next();
        self.pending = Some(req);
        ModalKey::Send(effect(req))
    }

    fn enter(&mut self, ids: &mut ReqIds) -> ModalKey {
        match &mut self.step {
            LoginStep::Provider { selected } => {
                let selected = *selected;
                if let Some(entry) = self.providers.get(selected) {
                    self.provider = entry.provider.clone();
                    self.kind = self.kinds.iter().find(|k| k.id == entry.kind).cloned();
                    self.is_new = false;
                    self.after_target();
                } else if !self.kinds.is_empty() {
                    self.begin_add();
                }
            }
            LoginStep::Kind { selected } => {
                if let Some(kind) = self.kinds.get(*selected) {
                    self.step = if kind.base_url {
                        LoginStep::BaseUrl {
                            input: String::new(),
                        }
                    } else {
                        LoginStep::Name {
                            input: String::new(),
                        }
                    };
                    self.kind = Some(kind.clone());
                }
            }
            LoginStep::BaseUrl { input } => {
                let url = input.trim().trim_end_matches('/');
                if url.is_empty() {
                    return ModalKey::Stay;
                }
                if let Some(problem) = url_problem(url) {
                    self.error = Some(format!("Invalid URL {url:?}. {problem}"));
                } else {
                    self.base_url = url.to_string();
                    self.step = LoginStep::Name {
                        input: String::new(),
                    };
                }
            }
            LoginStep::KeyNeeded { selected } => {
                if *selected == 0 {
                    self.step = LoginStep::ApiKey {
                        key: Secret::new(""),
                    };
                    return ModalKey::Stay;
                }
                self.step = LoginStep::Adding;
                let provider = self.provider.clone();
                let kind = self
                    .kind
                    .as_ref()
                    .map_or_else(String::new, |k| k.id.clone());
                let base_url = self.base_url.clone();
                return self.send(ids, |req| Effect::AddKeyless {
                    req,
                    provider,
                    kind,
                    base_url,
                });
            }
            LoginStep::Name { input } => {
                let typed = input.trim().to_string();
                let name = match typed.as_str() {
                    "" => self.default_name(),
                    typed => typed.to_string(),
                };
                if let Some(problem) = name_problem(&name) {
                    self.error = Some(format!("Invalid name {name:?}. {problem}"));
                } else if self.providers.iter().any(|e| e.provider == name) {
                    self.error = Some(format!(
                        "{name:?} is already set up. Pick another name, or choose it from the list to sign in again."
                    ));
                } else {
                    self.provider = name;
                    self.after_target();
                }
            }
            LoginStep::Method { selected } => {
                if *selected == 0 {
                    self.step = LoginStep::Starting;
                    let provider = self.provider.clone();
                    let new_kind = self.new_kind();
                    return self.send(ids, |req| Effect::BeginOAuth {
                        req,
                        provider,
                        new_kind,
                    });
                }
                self.step = LoginStep::ApiKey {
                    key: Secret::new(""),
                };
            }
            LoginStep::ApiKey { key } => {
                if key.is_empty() {
                    return ModalKey::Stay;
                }
                // The key leaves the state here. Only the command holds it.
                let key = key.take();
                self.step = LoginStep::Saving;
                let provider = self.provider.clone();
                let new_kind = self.new_kind();
                let base_url = self.new_base_url();
                return self.send(ids, |req| Effect::SaveApiKey {
                    req,
                    provider,
                    new_kind,
                    base_url,
                    key,
                });
            }
            LoginStep::Code { start, input } => {
                let pasted = input.trim();
                if pasted.is_empty() {
                    return ModalKey::Stay;
                }
                let pasted = Secret::new(pasted);
                let start = start.clone();
                // The backend ends the browser wait. Its reply is not news.
                self.callback = None;
                self.step = LoginStep::SigningIn {
                    start: start.clone(),
                };
                let provider = self.provider.clone();
                let new_kind = self.new_kind();
                return self.send(ids, |req| Effect::CompleteOAuth {
                    req,
                    provider,
                    new_kind,
                    start,
                    pasted,
                });
            }
            LoginStep::Starting
            | LoginStep::Saving
            | LoginStep::Adding
            | LoginStep::SigningIn { .. } => {}
        }
        ModalKey::Stay
    }

    /// Apply a backend reply. Returns the finished flow on success. Failures
    /// become an inline error on the step that can retry.
    pub fn reply(&mut self, req: u64, reply: AuthReply) -> Option<AuthDone> {
        if self.callback == Some(req) {
            return self.callback_reply(reply);
        }
        if self.pending != Some(req) {
            return None;
        }
        let reply = match reply {
            AuthReply::Dropped if matches!(self.step, LoginStep::Starting) => {
                AuthReply::Oauth(Err(BACKEND_STOPPED.into()))
            }
            AuthReply::Dropped => AuthReply::Entries(Err(BACKEND_STOPPED.into())),
            other => other,
        };
        match (&self.step, reply) {
            (LoginStep::Starting, AuthReply::Oauth(result)) => {
                self.pending = None;
                match result {
                    Ok(start) => {
                        if start.listening {
                            self.callback = Some(req);
                            self.outbox = Some(Effect::AwaitOAuth {
                                req,
                                provider: self.provider.clone(),
                                new_kind: self.new_kind(),
                                start: start.clone(),
                            });
                        }
                        self.step = LoginStep::Code {
                            start,
                            input: String::new(),
                        }
                    }
                    Err(e) => {
                        self.step = LoginStep::Method { selected: 0 };
                        self.error = Some(e);
                    }
                }
                None
            }
            (LoginStep::Saving, AuthReply::Entries(result)) => {
                self.pending = None;
                match result {
                    Ok(entries) => Some(self.done(
                        entries,
                        format!("Saved API key for {} (api-key).", self.provider),
                    )),
                    Err(e) => {
                        self.step = LoginStep::ApiKey {
                            key: Secret::new(""),
                        };
                        self.error = Some(e);
                        None
                    }
                }
            }
            (LoginStep::Adding, AuthReply::Entries(result)) => {
                self.pending = None;
                match result {
                    Ok(entries) => Some(self.done(
                        entries,
                        format!("Added {}. It needs no key.", self.provider),
                    )),
                    Err(e) => {
                        self.step = LoginStep::KeyNeeded { selected: 1 };
                        self.error = Some(e);
                        None
                    }
                }
            }
            (LoginStep::SigningIn { start }, AuthReply::Entries(result)) => {
                self.pending = None;
                match result {
                    Ok(entries) => {
                        Some(self.done(entries, format!("Signed in to {} (oauth).", self.provider)))
                    }
                    Err(e) => {
                        self.step = LoginStep::Code {
                            start: start.clone(),
                            input: String::new(),
                        };
                        self.error = Some(e);
                        None
                    }
                }
            }
            _ => None,
        }
    }

    /// The browser reached the backend (or gave up) while the user could
    /// still paste. A failure leaves the paste path open.
    fn callback_reply(&mut self, reply: AuthReply) -> Option<AuthDone> {
        self.callback = None;
        if !matches!(self.step, LoginStep::Code { .. }) {
            return None;
        }
        match reply {
            AuthReply::Entries(Ok(entries)) => {
                Some(self.done(entries, format!("Signed in to {} (oauth).", self.provider)))
            }
            AuthReply::Entries(Err(e)) => {
                self.error = Some(e);
                None
            }
            _ => None,
        }
    }

    /// An effect produced by the last reply (waiting for the browser).
    pub fn take_effect(&mut self) -> Option<Effect> {
        self.outbox.take()
    }

    fn done(&self, entries: Vec<AuthEntry>, notice: String) -> AuthDone {
        AuthDone {
            entries,
            notice,
            signed_in: Some(self.provider.clone()),
        }
    }
}

// ---- /logout ---------------------------------------------------------------

pub struct LogoutModal {
    /// `None` while the fresh status is loading.
    pub entries: Option<Vec<AuthEntry>>,
    /// Index into [`LogoutModal::removable`].
    pub selected: usize,
    pub error: Option<String>,
    /// Provider whose removal is in flight.
    pub removing: Option<String>,
    pending: Option<u64>,
}

impl LogoutModal {
    /// A loading modal plus the status request that fills it.
    pub fn open(ids: &mut ReqIds) -> (Self, Effect) {
        let req = ids.next();
        let modal = Self {
            entries: None,
            selected: 0,
            error: None,
            removing: None,
            pending: Some(req),
        };
        (modal, Effect::AuthStatus { req })
    }

    /// Providers with a stored credential, which `/logout` can remove.
    pub fn removable(&self) -> Vec<&AuthEntry> {
        self.entries
            .iter()
            .flatten()
            .filter(|e| matches!(e.source, AuthSource::Keyring(_)))
            .collect()
    }

    /// Providers authenticated some other way; listed but not removable here.
    pub fn external(&self) -> Vec<&AuthEntry> {
        self.entries
            .iter()
            .flatten()
            .filter(|e| matches!(e.source, AuthSource::Env))
            .collect()
    }

    pub fn is_busy(&self) -> bool {
        self.entries.is_none() || self.removing.is_some()
    }

    pub fn key(&mut self, key: KeyEvent, ids: &mut ReqIds) -> ModalKey {
        if key.code == KeyCode::Esc {
            return ModalKey::Close;
        }
        if self.is_busy() {
            return ModalKey::Stay;
        }
        let n = self.removable().len();
        match key.code {
            KeyCode::Up if n > 0 => self.selected = cycle(self.selected, n, false),
            KeyCode::Down if n > 0 => self.selected = cycle(self.selected, n, true),
            KeyCode::Enter => {
                let Some(provider) = self
                    .removable()
                    .get(self.selected)
                    .map(|e| e.provider.clone())
                else {
                    return ModalKey::Stay;
                };
                let req = ids.next();
                self.pending = Some(req);
                self.error = None;
                self.removing = Some(provider.clone());
                return ModalKey::Send(Effect::Logout { req, provider });
            }
            _ => {}
        }
        ModalKey::Stay
    }

    /// Apply a backend reply. `stored` is the status the app already has,
    /// used if the backend never answers the status request.
    pub fn reply(&mut self, req: u64, reply: AuthReply, stored: &[AuthEntry]) -> Option<AuthDone> {
        if self.pending != Some(req) {
            return None;
        }
        match (&self.removing, reply) {
            (None, AuthReply::Status(entries)) if self.entries.is_none() => {
                self.pending = None;
                self.entries = Some(entries);
                self.selected = 0;
                None
            }
            (None, AuthReply::Dropped) if self.entries.is_none() => {
                self.pending = None;
                self.entries = Some(stored.to_vec());
                self.selected = 0;
                self.error = Some(BACKEND_STOPPED.into());
                None
            }
            (Some(provider), AuthReply::Entries(Ok(entries))) => {
                let notice = format!("Signed out of {provider}.");
                self.pending = None;
                Some(AuthDone {
                    entries,
                    notice,
                    signed_in: None,
                })
            }
            (Some(_), AuthReply::Entries(Err(e))) => {
                self.pending = None;
                self.removing = None;
                self.error = Some(e);
                None
            }
            (Some(_), AuthReply::Dropped) => {
                self.pending = None;
                self.removing = None;
                self.error = Some(BACKEND_STOPPED.into());
                None
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CredentialKind, ProviderKind};

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn press(m: &mut LoginModal, ids: &mut ReqIds, code: KeyCode) -> ModalKey {
        m.key(key(code), ids)
    }

    fn type_str(m: &mut LoginModal, ids: &mut ReqIds, text: &str) {
        for c in text.chars() {
            m.key(key(KeyCode::Char(c)), ids);
        }
    }

    fn entry(provider: &str, source: AuthSource) -> AuthEntry {
        AuthEntry {
            provider: provider.into(),
            kind: "anthropic".into(),
            source,
        }
    }

    fn start() -> OAuthStart {
        OAuthStart {
            auth_url: "https://claude.example/authorize?x=1".into(),
            state: "state-1".into(),
            listening: false,
        }
    }

    fn anthropic() -> ProviderKind {
        ProviderKind {
            id: "anthropic".into(),
            label: "Anthropic".into(),
            oauth: true,
            oauth_label: "Claude Pro/Max account".into(),
            base_url: false,
            default_model: "claude-sonnet-5-5".into(),
        }
    }

    /// A kind that only takes API keys.
    fn keyed() -> ProviderKind {
        ProviderKind {
            id: "keyed".into(),
            label: "Keyed".into(),
            oauth: false,
            oauth_label: "Claude Pro/Max account".into(),
            base_url: false,
            default_model: "k-1".into(),
        }
    }

    fn entry_of(provider: &str, kind: &str, source: AuthSource) -> AuthEntry {
        AuthEntry {
            provider: provider.into(),
            kind: kind.into(),
            source,
        }
    }

    /// `work` (Anthropic, not signed in) and `gw` (Keyed, signed in with a key).
    fn configured() -> Vec<AuthEntry> {
        vec![
            entry_of("work", "anthropic", AuthSource::None),
            entry_of("gw", "keyed", AuthSource::Keyring(CredentialKind::ApiKey)),
        ]
    }

    fn modal() -> (LoginModal, ReqIds) {
        (
            LoginModal::new(&configured(), &[anthropic(), keyed()]),
            ReqIds::default(),
        )
    }

    /// Open on `work`, pick API key, type `k` and send it.
    fn sent_key() -> (LoginModal, ReqIds) {
        let (mut m, mut ids) = modal();
        press(&mut m, &mut ids, KeyCode::Enter); // work -> method
        press(&mut m, &mut ids, KeyCode::Down);
        press(&mut m, &mut ids, KeyCode::Enter); // API key
        type_str(&mut m, &mut ids, "k");
        press(&mut m, &mut ids, KeyCode::Enter);
        (m, ids)
    }

    /// Add a provider called `name` of the second kind (`keyed`), up to its key step.
    fn at_new_key(name: &str) -> (LoginModal, ReqIds) {
        let (mut m, mut ids) = modal();
        press(&mut m, &mut ids, KeyCode::Up); // Add another provider...
        press(&mut m, &mut ids, KeyCode::Enter);
        press(&mut m, &mut ids, KeyCode::Down); // Keyed
        press(&mut m, &mut ids, KeyCode::Enter);
        type_str(&mut m, &mut ids, name);
        press(&mut m, &mut ids, KeyCode::Enter);
        assert!(matches!(m.step, LoginStep::ApiKey { .. }), "name step done");
        (m, ids)
    }

    fn selected(m: &LoginModal) -> usize {
        match m.step {
            LoginStep::Provider { selected }
            | LoginStep::Kind { selected }
            | LoginStep::Method { selected } => selected,
            _ => panic!("not a list step"),
        }
    }

    fn compatible() -> ProviderKind {
        ProviderKind {
            id: "openai-compatible".into(),
            label: "OpenAI-compatible".into(),
            oauth: false,
            oauth_label: "Claude Pro/Max account".into(),
            base_url: true,
            default_model: String::new(),
        }
    }

    /// Add a server at `url` with the default name, up to the key question.
    fn at_key_needed(url: &str) -> (LoginModal, ReqIds) {
        let mut m = LoginModal::new(&configured(), &[anthropic(), compatible()]);
        let mut ids = ReqIds::default();
        press(&mut m, &mut ids, KeyCode::Up); // Add another provider...
        press(&mut m, &mut ids, KeyCode::Enter);
        press(&mut m, &mut ids, KeyCode::Down); // OpenAI-compatible
        press(&mut m, &mut ids, KeyCode::Enter);
        assert!(matches!(m.step, LoginStep::BaseUrl { .. }));
        m.paste(url);
        press(&mut m, &mut ids, KeyCode::Enter);
        assert!(matches!(m.step, LoginStep::Name { .. }), "{:?}", m.error);
        press(&mut m, &mut ids, KeyCode::Enter); // default name
        (m, ids)
    }

    fn listening() -> OAuthStart {
        OAuthStart {
            listening: true,
            ..start()
        }
    }

    /// Open on `work`, pick OAuth and get a start that listens.
    fn at_code_listening() -> (LoginModal, ReqIds) {
        let (mut m, mut ids) = modal();
        press(&mut m, &mut ids, KeyCode::Enter); // work
        press(&mut m, &mut ids, KeyCode::Enter); // OAuth: BeginOAuth req 1
        assert!(m.reply(1, AuthReply::Oauth(Ok(listening()))).is_none());
        (m, ids)
    }

    #[test]
    fn a_listening_start_waits_for_the_browser_and_its_answer_signs_in() {
        let (mut m, _) = at_code_listening();
        assert_eq!(
            m.take_effect(),
            Some(Effect::AwaitOAuth {
                req: 1,
                provider: "work".into(),
                new_kind: None,
                start: listening(),
            })
        );
        assert!(
            matches!(m.step, LoginStep::Code { .. }),
            "paste stays possible"
        );
        let done = m.reply(1, AuthReply::Entries(Ok(Vec::new()))).unwrap();
        assert_eq!(done.notice, "Signed in to work (oauth).");
    }

    #[test]
    fn a_failed_wait_keeps_the_paste_path_and_pasting_ignores_the_wait() {
        let (mut m, mut ids) = at_code_listening();
        assert!(
            m.reply(1, AuthReply::Entries(Err("refused".into())))
                .is_none()
        );
        assert!(matches!(m.step, LoginStep::Code { .. }));
        assert_eq!(m.error.as_deref(), Some("refused"));

        let (mut m, mut ids2) = at_code_listening();
        type_str(
            &mut m,
            &mut ids2,
            "http://localhost/callback?code=c&state=state-1",
        );
        let sent = press(&mut m, &mut ids2, KeyCode::Enter);
        assert!(matches!(
            sent,
            ModalKey::Send(Effect::CompleteOAuth { req: 2, .. })
        ));
        assert!(
            m.reply(1, AuthReply::Entries(Err("cancelled".into())))
                .is_none()
        );
        assert!(
            m.reply(2, AuthReply::Entries(Err("bad code".into())))
                .is_none()
        );
        assert_eq!(
            m.error.as_deref(),
            Some("bad code"),
            "the wait's end is not shown"
        );
        let _ = &mut ids;
    }

    #[test]
    fn going_back_from_the_code_cancels_the_browser_login() {
        let (mut m, mut ids) = at_code_listening();
        assert_eq!(
            press(&mut m, &mut ids, KeyCode::Esc),
            ModalKey::Send(Effect::CancelOAuth)
        );
        assert!(matches!(m.step, LoginStep::Method { selected: 0 }));
        assert!(
            m.reply(1, AuthReply::Entries(Ok(Vec::new()))).is_none(),
            "stale"
        );
    }

    #[test]
    fn names_are_derived_from_the_host() {
        let n = |u| name_from_url(u);
        assert_eq!(
            n("https://openrouter.ai/api/v1").as_deref(),
            Some("openrouter")
        );
        assert_eq!(n("https://api.openai.com/v1").as_deref(), Some("openai"));
        assert_eq!(n("https://www.example.co").as_deref(), Some("example"));
        assert_eq!(n("http://localhost:11434/v1").as_deref(), Some("localhost"));
        assert_eq!(n("https://user:pw@Api.Groq.com").as_deref(), Some("groq"));
        assert_eq!(n("http://192.168.1.5:8000/v1"), None);
        assert_eq!(n("http://[::1]:8000"), None);
        assert_eq!(n(""), None);
    }

    #[test]
    fn a_keyless_server_is_added_without_a_key() {
        let (mut m, mut ids) = at_key_needed("http://localhost:11434/v1/");
        assert_eq!(m.provider, "localhost", "named from the host");
        assert!(matches!(m.step, LoginStep::KeyNeeded { selected: 0 }));
        press(&mut m, &mut ids, KeyCode::Down); // No key
        let sent = press(&mut m, &mut ids, KeyCode::Enter);
        assert_eq!(
            sent,
            ModalKey::Send(Effect::AddKeyless {
                req: 1,
                provider: "localhost".into(),
                kind: "openai-compatible".into(),
                base_url: "http://localhost:11434/v1".into(),
            })
        );
        let done = m.reply(1, AuthReply::Entries(Ok(Vec::new()))).unwrap();
        assert_eq!(done.notice, "Added localhost. It needs no key.");
        assert_eq!(done.signed_in.as_deref(), Some("localhost"));
    }

    #[test]
    fn a_server_with_a_key_sends_its_base_url_along() {
        let (mut m, mut ids) = at_key_needed("https://openrouter.ai/api/v1");
        press(&mut m, &mut ids, KeyCode::Enter); // Needs a key
        type_str(&mut m, &mut ids, "sk-or");
        match press(&mut m, &mut ids, KeyCode::Enter) {
            ModalKey::Send(Effect::SaveApiKey {
                provider,
                new_kind,
                base_url,
                ..
            }) => {
                assert_eq!(provider, "openrouter");
                assert_eq!(new_kind.as_deref(), Some("openai-compatible"));
                assert_eq!(base_url.as_deref(), Some("https://openrouter.ai/api/v1"));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn bad_urls_stay_on_the_url_step_and_esc_walks_back() {
        let mut m = LoginModal::new(&[], &[compatible()]);
        let mut ids = ReqIds::default();
        press(&mut m, &mut ids, KeyCode::Enter);
        type_str(&mut m, &mut ids, "localhost:11434");
        press(&mut m, &mut ids, KeyCode::Enter);
        assert!(matches!(m.step, LoginStep::BaseUrl { .. }));
        assert!(m.error.as_deref().unwrap().contains("http://"));

        m.key(
            KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL),
            &mut ids,
        );
        type_str(&mut m, &mut ids, "http://10.0.0.2:8000/v1");
        press(&mut m, &mut ids, KeyCode::Enter);
        assert_eq!(m.default_name(), "openai-compatible", "an IP gives no name");
        press(&mut m, &mut ids, KeyCode::Esc);
        assert!(
            matches!(&m.step, LoginStep::BaseUrl { input } if input == "http://10.0.0.2:8000/v1")
        );
        press(&mut m, &mut ids, KeyCode::Esc);
        assert!(matches!(m.step, LoginStep::Kind { selected: 0 }));
    }

    #[test]
    fn esc_from_the_key_returns_to_the_key_question_and_failures_keep_the_choice() {
        let (mut m, mut ids) = at_key_needed("http://localhost:1234/v1");
        press(&mut m, &mut ids, KeyCode::Enter);
        press(&mut m, &mut ids, KeyCode::Esc);
        assert!(matches!(m.step, LoginStep::KeyNeeded { selected: 0 }));
        press(&mut m, &mut ids, KeyCode::Esc);
        assert!(matches!(m.step, LoginStep::Name { .. }));

        let (mut m, mut ids) = at_key_needed("http://localhost:1234/v1");
        press(&mut m, &mut ids, KeyCode::Down);
        press(&mut m, &mut ids, KeyCode::Enter);
        assert!(m.is_busy());
        assert!(
            m.reply(1, AuthReply::Entries(Err("disk full".into())))
                .is_none()
        );
        assert!(matches!(m.step, LoginStep::KeyNeeded { selected: 1 }));
        assert_eq!(m.error.as_deref(), Some("disk full"));
    }

    #[test]
    fn provider_list_ends_with_the_add_row_and_wraps() {
        let (mut m, mut ids) = modal();
        assert_eq!(m.rows(), 3);
        assert_eq!(m.add_row(), 2);
        assert_eq!(selected(&m), 0);
        press(&mut m, &mut ids, KeyCode::Up);
        assert_eq!(selected(&m), 2, "wraps up to the add row");
        press(&mut m, &mut ids, KeyCode::Down);
        assert_eq!(selected(&m), 0);
        assert_eq!(press(&mut m, &mut ids, KeyCode::Esc), ModalKey::Close);

        // Nothing can be added without a kind: no add row.
        let m = LoginModal::new(&configured(), &[]);
        assert_eq!(m.rows(), 2);
    }

    #[test]
    fn picking_a_provider_asks_for_a_method_only_when_its_kind_has_a_browser_login() {
        let (mut m, mut ids) = modal();
        press(&mut m, &mut ids, KeyCode::Enter);
        assert_eq!((m.provider.as_str(), m.is_new), ("work", false));
        assert!(matches!(m.step, LoginStep::Method { selected: 0 }));

        let (mut m, mut ids) = modal();
        press(&mut m, &mut ids, KeyCode::Down);
        press(&mut m, &mut ids, KeyCode::Enter);
        assert_eq!(m.provider, "gw");
        assert!(matches!(m.step, LoginStep::ApiKey { .. }));
    }

    #[test]
    fn leftover_logins_of_unconfigured_providers_are_not_login_targets() {
        let old = entry_of("old", "", AuthSource::Keyring(CredentialKind::ApiKey));
        let m = LoginModal::new(&[old], &[anthropic()]);
        assert!(m.providers.is_empty());
        assert!(matches!(m.step, LoginStep::Kind { .. }));
    }

    #[test]
    fn with_no_provider_it_starts_by_adding_one() {
        let m = LoginModal::new(&[], &[anthropic(), keyed()]);
        assert!(matches!(m.step, LoginStep::Kind { selected: 0 }));
        assert!(m.is_new);

        // Even a single kind is asked, so more can join later.
        let mut m = LoginModal::new(&[], &[anthropic()]);
        assert!(matches!(m.step, LoginStep::Kind { selected: 0 }));
        press(&mut m, &mut ReqIds::default(), KeyCode::Enter);
        assert!(matches!(&m.step, LoginStep::Name { input } if input.is_empty()));
        assert_eq!(m.kind, Some(anthropic()));
    }

    #[test]
    fn esc_goes_back_one_step_at_a_time() {
        let (mut m, mut ids) = modal();
        press(&mut m, &mut ids, KeyCode::Enter); // work -> method
        press(&mut m, &mut ids, KeyCode::Down);
        press(&mut m, &mut ids, KeyCode::Enter); // api key
        assert_eq!(press(&mut m, &mut ids, KeyCode::Esc), ModalKey::Stay);
        assert!(matches!(m.step, LoginStep::Method { selected: 1 }));
        press(&mut m, &mut ids, KeyCode::Esc);
        assert!(matches!(m.step, LoginStep::Provider { selected: 0 }));
        assert_eq!(press(&mut m, &mut ids, KeyCode::Esc), ModalKey::Close);

        // Adding: key -> name (kept) -> kind -> list -> closed.
        let (mut m, mut ids) = at_new_key("mine");
        press(&mut m, &mut ids, KeyCode::Esc);
        assert!(matches!(&m.step, LoginStep::Name { input } if input == "mine"));
        press(&mut m, &mut ids, KeyCode::Esc);
        assert!(matches!(m.step, LoginStep::Kind { selected: 1 }));
        press(&mut m, &mut ids, KeyCode::Esc);
        assert!(matches!(m.step, LoginStep::Provider { selected: 2 }));
        assert_eq!(press(&mut m, &mut ids, KeyCode::Esc), ModalKey::Close);

        // With nothing configured, backing out of the first step closes.
        let mut m = LoginModal::new(&[], &[anthropic()]);
        press(&mut m, &mut ids, KeyCode::Enter);
        press(&mut m, &mut ids, KeyCode::Esc);
        assert_eq!(press(&mut m, &mut ids, KeyCode::Esc), ModalKey::Close);
        let mut m = LoginModal::new(&[], &[anthropic(), keyed()]);
        assert_eq!(press(&mut m, &mut ids, KeyCode::Esc), ModalKey::Close);
    }

    #[test]
    fn names_default_to_the_kind_and_are_checked_before_moving_on() {
        let mut ids = ReqIds::default();
        let mut m = LoginModal::new(&configured(), &[anthropic()]);
        press(&mut m, &mut ids, KeyCode::Up);
        press(&mut m, &mut ids, KeyCode::Enter);
        press(&mut m, &mut ids, KeyCode::Enter); // Anthropic
        assert!(matches!(m.step, LoginStep::Name { .. }));

        // Enter on an empty input takes the default, here the kind id.
        press(&mut m, &mut ids, KeyCode::Enter);
        assert_eq!(m.provider, "anthropic");
        assert!(matches!(m.step, LoginStep::Method { selected: 0 }));
        assert!(m.is_new && m.existing().is_none());

        // Taken: inline error that says what to do, input kept.
        let mut m = LoginModal::new(&configured(), &[anthropic()]);
        press(&mut m, &mut ids, KeyCode::Up);
        press(&mut m, &mut ids, KeyCode::Enter);
        press(&mut m, &mut ids, KeyCode::Enter);
        type_str(&mut m, &mut ids, "work");
        press(&mut m, &mut ids, KeyCode::Enter);
        let error = m.error.clone().unwrap();
        assert!(error.contains("already set up"), "{error}");
        assert!(!error.contains(';'));
        assert!(matches!(&m.step, LoginStep::Name { input } if input == "work"));

        // Invalid is rejected, never fixed. The next key clears the message.
        m.key(
            KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL),
            &mut ids,
        );
        assert!(m.error.is_none());
        type_str(&mut m, &mut ids, "Bad/Name");
        press(&mut m, &mut ids, KeyCode::Enter);
        assert!(m.error.as_deref().unwrap().contains("Invalid name"));
        assert!(matches!(&m.step, LoginStep::Name { input } if input == "Bad/Name"));
        for bad in ["", "-x", "has space", "é"] {
            assert!(name_problem(bad).is_some(), "{bad:?}");
        }
        for good in ["a", "my-claude", "x.y_z", "9lives"] {
            assert!(name_problem(good).is_none(), "{good:?}");
        }
    }

    #[test]
    fn effects_name_the_provider_and_carry_the_kind_only_when_it_is_new() {
        // Existing provider: no kind.
        let (mut m, mut ids) = modal();
        let sent = press(&mut m, &mut ids, KeyCode::Enter);
        assert_eq!(sent, ModalKey::Stay);
        let sent = press(&mut m, &mut ids, KeyCode::Enter); // OAuth
        assert_eq!(
            sent,
            ModalKey::Send(Effect::BeginOAuth {
                req: 1,
                provider: "work".into(),
                new_kind: None,
            })
        );

        // New provider: the kind id, for OAuth and for a key.
        let (mut m, mut ids) = modal();
        press(&mut m, &mut ids, KeyCode::Up);
        press(&mut m, &mut ids, KeyCode::Enter);
        press(&mut m, &mut ids, KeyCode::Enter); // Anthropic
        type_str(&mut m, &mut ids, "team");
        press(&mut m, &mut ids, KeyCode::Enter);
        let sent = press(&mut m, &mut ids, KeyCode::Enter);
        assert_eq!(
            sent,
            ModalKey::Send(Effect::BeginOAuth {
                req: 1,
                provider: "team".into(),
                new_kind: Some("anthropic".into()),
            })
        );
        m.reply(1, AuthReply::Oauth(Ok(start())));
        m.paste("abc#state-1");
        let sent = press(&mut m, &mut ids, KeyCode::Enter);
        assert!(matches!(
            sent,
            ModalKey::Send(Effect::CompleteOAuth { new_kind: Some(ref k), .. }) if k == "anthropic"
        ));

        let (mut m, mut ids) = at_new_key("gw2");
        type_str(&mut m, &mut ids, "sk");
        let sent = press(&mut m, &mut ids, KeyCode::Enter);
        assert!(matches!(
            sent,
            ModalKey::Send(Effect::SaveApiKey { provider: ref p, new_kind: Some(ref k), .. })
                if p == "gw2" && k == "keyed"
        ));
    }

    #[test]
    fn a_known_login_is_reported_so_the_ui_can_say_it_will_be_replaced() {
        let (mut m, mut ids) = modal();
        press(&mut m, &mut ids, KeyCode::Down);
        press(&mut m, &mut ids, KeyCode::Enter);
        assert_eq!(
            m.existing().map(|e| &e.source),
            Some(&AuthSource::Keyring(CredentialKind::ApiKey))
        );
    }

    #[test]
    fn api_key_enter_moves_the_exact_key_into_the_effect() {
        let (mut m, mut ids) = at_new_key("gw2");
        // Empty: nothing happens.
        assert_eq!(press(&mut m, &mut ids, KeyCode::Enter), ModalKey::Stay);
        m.paste("  sk-secret\n");
        let sent = press(&mut m, &mut ids, KeyCode::Enter);
        assert_eq!(
            sent,
            ModalKey::Send(Effect::SaveApiKey {
                req: 1,
                provider: "gw2".into(),
                new_kind: Some("keyed".into()),
                base_url: None,
                key: Secret::new("sk-secret"),
            })
        );
        assert!(m.is_busy());
    }

    #[test]
    fn ctrl_u_clears_the_key_and_masking_never_shows_it() {
        let (mut m, mut ids) = at_new_key("gw2");
        type_str(&mut m, &mut ids, "hunter2");
        let LoginStep::ApiKey { key } = &m.step else {
            panic!("api key step");
        };
        assert_eq!(masked(key), "•••••••");
        m.key(
            KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL),
            &mut ids,
        );
        let LoginStep::ApiKey { key: k } = &m.step else {
            panic!("api key step");
        };
        assert!(k.is_empty());
    }

    #[test]
    fn saving_a_key_finishes_with_a_notice_and_names_the_provider() {
        let (mut m, mut ids) = at_new_key("gw2");
        type_str(&mut m, &mut ids, "k");
        press(&mut m, &mut ids, KeyCode::Enter);
        // Typing while busy is ignored.
        type_str(&mut m, &mut ids, "zzz");
        let entries = vec![entry_of(
            "gw2",
            "keyed",
            AuthSource::Keyring(CredentialKind::ApiKey),
        )];
        let done = m.reply(1, AuthReply::Entries(Ok(entries.clone()))).unwrap();
        assert_eq!(done.entries, entries);
        assert_eq!(done.notice, "Saved API key for gw2 (api-key).");
        assert_eq!(done.signed_in.as_deref(), Some("gw2"));
    }

    #[test]
    fn key_save_errors_show_inline_and_allow_retry() {
        let (mut m, mut ids) = sent_key();
        assert!(
            m.reply(1, AuthReply::Entries(Err("keyring locked".into())))
                .is_none()
        );
        assert_eq!(m.error.as_deref(), Some("keyring locked"));
        assert!(matches!(&m.step, LoginStep::ApiKey { key } if key.is_empty()));

        type_str(&mut m, &mut ids, "good");
        assert!(m.error.is_none(), "typing clears the error");
        let sent = press(&mut m, &mut ids, KeyCode::Enter);
        assert!(matches!(
            sent,
            ModalKey::Send(Effect::SaveApiKey { req: 2, .. })
        ));
        assert!(m.reply(2, AuthReply::Entries(Ok(Vec::new()))).is_some());
    }

    #[test]
    fn oauth_flow_begin_then_code_then_complete() {
        let (mut m, mut ids) = modal();
        press(&mut m, &mut ids, KeyCode::Enter); // work
        let sent = press(&mut m, &mut ids, KeyCode::Enter); // OAuth
        assert!(matches!(
            sent,
            ModalKey::Send(Effect::BeginOAuth { req: 1, .. })
        ));
        assert!(matches!(m.step, LoginStep::Starting));

        assert!(m.reply(1, AuthReply::Oauth(Ok(start()))).is_none());
        assert!(matches!(&m.step, LoginStep::Code { start: s, .. } if *s == start()));

        // Empty code: nothing happens.
        assert_eq!(press(&mut m, &mut ids, KeyCode::Enter), ModalKey::Stay);
        m.paste("abc#state-1\n");
        let sent = press(&mut m, &mut ids, KeyCode::Enter);
        assert_eq!(
            sent,
            ModalKey::Send(Effect::CompleteOAuth {
                req: 2,
                provider: "work".into(),
                new_kind: None,
                start: start(),
                pasted: Secret::new("abc#state-1"),
            })
        );
        assert!(matches!(m.step, LoginStep::SigningIn { .. }));

        let entries = vec![entry("work", AuthSource::Keyring(CredentialKind::OAuth))];
        let done = m.reply(2, AuthReply::Entries(Ok(entries.clone()))).unwrap();
        assert_eq!(done.entries, entries);
        assert_eq!(done.notice, "Signed in to work (oauth).");
        assert_eq!(done.signed_in.as_deref(), Some("work"));
    }

    #[test]
    fn oauth_errors_show_inline_and_allow_retry() {
        let (mut m, mut ids) = modal();
        press(&mut m, &mut ids, KeyCode::Enter);
        press(&mut m, &mut ids, KeyCode::Enter);
        m.reply(1, AuthReply::Oauth(Err("no browser".into())));
        assert_eq!(m.error.as_deref(), Some("no browser"));
        assert!(matches!(m.step, LoginStep::Method { selected: 0 }));

        // Retry begins a new request.
        let sent = press(&mut m, &mut ids, KeyCode::Enter);
        assert!(matches!(
            sent,
            ModalKey::Send(Effect::BeginOAuth { req: 2, .. })
        ));
        m.reply(2, AuthReply::Oauth(Ok(start())));
        m.paste("wrong#code");
        press(&mut m, &mut ids, KeyCode::Enter);
        m.reply(3, AuthReply::Entries(Err("invalid code".into())));
        assert_eq!(m.error.as_deref(), Some("invalid code"));
        // Back on the code step with the same start: paste again and retry.
        assert!(
            matches!(&m.step, LoginStep::Code { start: s, input } if *s == start() && input.is_empty())
        );
        m.paste("right#state-1");
        let sent = press(&mut m, &mut ids, KeyCode::Enter);
        let ModalKey::Send(Effect::CompleteOAuth {
            req,
            start: sent_start,
            ..
        }) = sent
        else {
            panic!("expected CompleteOAuth");
        };
        assert_eq!(req, 4);
        assert_eq!(sent_start, start());
    }

    #[test]
    fn dropped_replies_surface_as_errors() {
        let (mut m, mut ids) = modal();
        press(&mut m, &mut ids, KeyCode::Enter);
        press(&mut m, &mut ids, KeyCode::Enter);
        m.reply(1, AuthReply::Dropped);
        assert_eq!(m.error.as_deref(), Some(BACKEND_STOPPED));
        assert!(matches!(m.step, LoginStep::Method { .. }));
    }

    #[test]
    fn stale_and_mismatched_replies_are_ignored() {
        let (mut old, mut ids) = modal();
        press(&mut old, &mut ids, KeyCode::Enter);
        press(&mut old, &mut ids, KeyCode::Enter); // BeginOAuth req 1
        assert_eq!(press(&mut old, &mut ids, KeyCode::Esc), ModalKey::Close);

        // A new flow starts its own request...
        let (mut new, _) = modal();
        press(&mut new, &mut ids, KeyCode::Enter);
        press(&mut new, &mut ids, KeyCode::Enter); // req 2
        // ...and the abandoned flow's late reply must not touch it.
        assert!(new.reply(1, AuthReply::Oauth(Ok(start()))).is_none());
        assert!(matches!(new.step, LoginStep::Starting));
        // Right request id, wrong kind of reply: also ignored.
        assert!(new.reply(2, AuthReply::Entries(Ok(Vec::new()))).is_none());
        assert!(matches!(new.step, LoginStep::Starting));
        new.reply(2, AuthReply::Oauth(Ok(start())));
        assert!(matches!(new.step, LoginStep::Code { .. }));
        // A duplicate of the answered request no longer applies.
        assert!(new.reply(2, AuthReply::Oauth(Err("late".into()))).is_none());
        assert!(matches!(new.step, LoginStep::Code { .. }));
    }

    // ---- logout -----------------------------------------------------------

    fn status() -> Vec<AuthEntry> {
        vec![
            entry("anthropic", AuthSource::Keyring(CredentialKind::OAuth)),
            entry("corp-proxy", AuthSource::Env),
            entry("my-gateway", AuthSource::Keyring(CredentialKind::ApiKey)),
            entry("nothing", AuthSource::None),
        ]
    }

    #[test]
    fn logout_loads_then_lists_only_keyring_entries() {
        let mut ids = ReqIds::default();
        let (mut m, effect) = LogoutModal::open(&mut ids);
        assert_eq!(effect, Effect::AuthStatus { req: 1 });
        assert!(m.entries.is_none());
        // While loading, Enter does nothing; Esc closes.
        assert_eq!(m.key(key(KeyCode::Enter), &mut ids), ModalKey::Stay);

        assert!(m.reply(1, AuthReply::Status(status()), &[]).is_none());
        let removable: Vec<_> = m.removable().iter().map(|e| e.provider.as_str()).collect();
        assert_eq!(removable, ["anthropic", "my-gateway"]);
        let external: Vec<_> = m.external().iter().map(|e| e.provider.as_str()).collect();
        assert_eq!(external, ["corp-proxy"]);
        assert_eq!(m.key(key(KeyCode::Esc), &mut ids), ModalKey::Close);
    }

    #[test]
    fn logout_enter_emits_the_selected_provider_and_success_finishes() {
        let mut ids = ReqIds::default();
        let (mut m, _) = LogoutModal::open(&mut ids);
        m.reply(1, AuthReply::Status(status()), &[]);
        m.key(key(KeyCode::Down), &mut ids);
        let sent = m.key(key(KeyCode::Enter), &mut ids);
        assert_eq!(
            sent,
            ModalKey::Send(Effect::Logout {
                req: 2,
                provider: "my-gateway".into()
            })
        );
        assert!(m.is_busy());
        // Busy: further Enter is ignored.
        assert_eq!(m.key(key(KeyCode::Enter), &mut ids), ModalKey::Stay);

        let after = vec![entry("my-gateway", AuthSource::None)];
        let done = m
            .reply(2, AuthReply::Entries(Ok(after.clone())), &[])
            .unwrap();
        assert_eq!(done.entries, after);
        assert_eq!(done.notice, "Signed out of my-gateway.");
    }

    #[test]
    fn logout_errors_are_inline_and_selection_wraps() {
        let mut ids = ReqIds::default();
        let (mut m, _) = LogoutModal::open(&mut ids);
        m.reply(1, AuthReply::Status(status()), &[]);
        m.key(key(KeyCode::Up), &mut ids);
        assert_eq!(m.selected, 1, "wraps to the last removable entry");
        m.key(key(KeyCode::Enter), &mut ids);
        assert!(
            m.reply(2, AuthReply::Entries(Err("denied".into())), &[])
                .is_none()
        );
        assert_eq!(m.error.as_deref(), Some("denied"));
        assert!(!m.is_busy());
        let again = m.key(key(KeyCode::Enter), &mut ids);
        assert!(matches!(
            again,
            ModalKey::Send(Effect::Logout { req: 3, .. })
        ));
    }

    #[test]
    fn logout_with_nothing_stored_does_nothing_on_enter() {
        let mut ids = ReqIds::default();
        let (mut m, _) = LogoutModal::open(&mut ids);
        m.reply(
            1,
            AuthReply::Status(vec![entry("anthropic", AuthSource::Env)]),
            &[],
        );
        assert!(m.removable().is_empty());
        assert_eq!(m.external().len(), 1);
        assert_eq!(m.key(key(KeyCode::Enter), &mut ids), ModalKey::Stay);
        assert_eq!(m.key(key(KeyCode::Down), &mut ids), ModalKey::Stay);
        assert!(m.removing.is_none());
    }

    #[test]
    fn logout_ignores_stale_replies_and_falls_back_when_the_backend_is_gone() {
        let mut ids = ReqIds::default();
        let (mut m, _) = LogoutModal::open(&mut ids);
        assert!(m.reply(99, AuthReply::Status(status()), &[]).is_none());
        assert!(m.entries.is_none());
        m.reply(1, AuthReply::Dropped, &status());
        assert_eq!(m.entries.as_deref(), Some(status().as_slice()));
        assert!(m.error.is_some());
    }
}
