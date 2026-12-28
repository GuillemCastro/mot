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
mod tests;
