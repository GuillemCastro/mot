//! The `/login` and `/logout` modals as pure state machines. Keys, pastes and
//! backend replies go in; [`Effect`]s (carrying a request id) and finished
//! results come out. Nothing here touches I/O or the terminal.
//!
//! Every request gets a fresh id from [`ReqIds`]; a modal only accepts the
//! reply to the request it is currently waiting for, so a late reply for an
//! abandoned flow can never affect a newer one.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use crate::state::Effect;
use crate::{AuthEntry, AuthSource, OAuthStart, Secret};

/// Appended to the success notice for providers the build cannot use yet.
pub const UNSUPPORTED_HINT: &str = "(stored; only Anthropic is usable in this build)";
const BACKEND_STOPPED: &str = "The backend stopped responding.";

const ANTHROPIC: &str = "anthropic";
/// `(id, label)` of the providers offered in the list, before "Custom provider…".
pub const PROVIDERS: [(&str, &str); 3] = [
    (ANTHROPIC, "Anthropic"),
    ("openai", "OpenAI"),
    ("openrouter", "OpenRouter"),
];
/// Index of the "Custom provider…" row.
pub const CUSTOM_ROW: usize = PROVIDERS.len();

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
}

/// One `•` per character, never the characters.
pub fn masked(secret: &Secret) -> String {
    "•".repeat(secret.char_count())
}

/// Trim and lowercase a custom provider id; it must be `[a-z0-9._-]+`.
pub fn normalise_provider(input: &str) -> Result<String, &'static str> {
    let id = input.trim().to_lowercase();
    if id.is_empty() {
        return Err("Enter a provider id.");
    }
    if !id
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-'))
    {
        return Err("Use only letters, digits, '.', '_' and '-'.");
    }
    Ok(id)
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
    Provider {
        selected: usize,
    },
    Custom {
        input: String,
    },
    /// Anthropic only: `0` = OAuth, `1` = API key.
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
    /// `CompleteOAuth` in flight; the start is kept so a failure can retry.
    SigningIn {
        start: OAuthStart,
    },
}

pub struct LoginModal {
    pub step: LoginStep,
    /// Provider chosen so far (empty on the first steps).
    pub provider: String,
    pub error: Option<String>,
    /// The provider came from "Custom provider…".
    custom: bool,
    pending: Option<u64>,
}

impl Default for LoginModal {
    fn default() -> Self {
        Self::new()
    }
}

impl LoginModal {
    pub fn new() -> Self {
        Self {
            step: LoginStep::Provider { selected: 0 },
            provider: String::new(),
            error: None,
            custom: false,
            pending: None,
        }
    }

    /// Waiting for the backend; only Esc does anything.
    pub fn is_busy(&self) -> bool {
        matches!(
            self.step,
            LoginStep::Starting | LoginStep::Saving | LoginStep::SigningIn { .. }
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

    /// Bracketed paste into the focused input; line breaks are dropped.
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
        match &mut self.step {
            LoginStep::Provider { selected } => {
                *selected = cycle(*selected, PROVIDERS.len() + 1, down)
            }
            LoginStep::Method { selected } => *selected = cycle(*selected, 2, down),
            _ => {}
        }
    }

    fn type_char(&mut self, c: char) {
        match &mut self.step {
            LoginStep::Custom { input } | LoginStep::Code { input, .. } => input.push(c),
            LoginStep::ApiKey { key } => key.push(c),
            _ => {}
        }
    }

    fn backspace(&mut self) {
        match &mut self.step {
            LoginStep::Custom { input } | LoginStep::Code { input, .. } => {
                input.pop();
            }
            LoginStep::ApiKey { key } => key.pop(),
            _ => {}
        }
    }

    fn clear_input(&mut self) {
        match &mut self.step {
            LoginStep::Custom { input } | LoginStep::Code { input, .. } => input.clear(),
            LoginStep::ApiKey { key } => key.clear(),
            _ => {}
        }
    }

    /// The step the provider choice was made on.
    fn provider_step(&self) -> LoginStep {
        if self.custom {
            LoginStep::Custom {
                input: self.provider.clone(),
            }
        } else {
            let selected = PROVIDERS
                .iter()
                .position(|(id, _)| *id == self.provider)
                .unwrap_or(0);
            LoginStep::Provider { selected }
        }
    }

    fn back(&mut self) -> ModalKey {
        self.step = match &self.step {
            LoginStep::Provider { .. } => return ModalKey::Close,
            LoginStep::Custom { .. } => LoginStep::Provider {
                selected: CUSTOM_ROW,
            },
            LoginStep::Method { .. } => self.provider_step(),
            LoginStep::ApiKey { .. } if self.provider == ANTHROPIC => {
                LoginStep::Method { selected: 1 }
            }
            LoginStep::ApiKey { .. } => self.provider_step(),
            LoginStep::Code { .. } => LoginStep::Method { selected: 0 },
            LoginStep::Starting | LoginStep::Saving | LoginStep::SigningIn { .. } => {
                return ModalKey::Close;
            }
        };
        ModalKey::Stay
    }

    /// Provider is decided: Anthropic offers a method, the rest take a key.
    fn after_provider(&mut self) {
        self.step = if self.provider == ANTHROPIC {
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
                if let Some((id, _)) = PROVIDERS.get(selected) {
                    self.custom = false;
                    self.provider = (*id).to_string();
                    self.after_provider();
                } else {
                    self.custom = true;
                    self.step = LoginStep::Custom {
                        input: String::new(),
                    };
                }
            }
            LoginStep::Custom { input } => match normalise_provider(input) {
                Ok(id) => {
                    self.provider = id;
                    self.after_provider();
                }
                Err(e) => self.error = Some(e.to_string()),
            },
            LoginStep::Method { selected } => {
                if *selected == 0 {
                    self.step = LoginStep::Starting;
                    let provider = self.provider.clone();
                    return self.send(ids, |req| Effect::BeginOAuth { req, provider });
                }
                self.step = LoginStep::ApiKey {
                    key: Secret::new(""),
                };
            }
            LoginStep::ApiKey { key } => {
                if key.is_empty() {
                    return ModalKey::Stay;
                }
                // The key leaves the state here; only the command holds it.
                let key = key.take();
                self.step = LoginStep::Saving;
                let provider = self.provider.clone();
                return self.send(ids, |req| Effect::SaveApiKey { req, provider, key });
            }
            LoginStep::Code { start, input } => {
                let pasted = input.trim();
                if pasted.is_empty() {
                    return ModalKey::Stay;
                }
                let pasted = Secret::new(pasted);
                let start = start.clone();
                self.step = LoginStep::SigningIn {
                    start: start.clone(),
                };
                let provider = self.provider.clone();
                return self.send(ids, |req| Effect::CompleteOAuth {
                    req,
                    provider,
                    start,
                    pasted,
                });
            }
            LoginStep::Starting | LoginStep::Saving | LoginStep::SigningIn { .. } => {}
        }
        ModalKey::Stay
    }

    /// Apply a backend reply. Returns the finished flow on success; failures
    /// become an inline error on the step that can retry.
    pub fn reply(&mut self, req: u64, reply: AuthReply) -> Option<AuthDone> {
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
        let hint = |base: String, provider: &str| {
            if provider == ANTHROPIC {
                base
            } else {
                format!("{base} {UNSUPPORTED_HINT}")
            }
        };
        match (&self.step, reply) {
            (LoginStep::Starting, AuthReply::Oauth(result)) => {
                self.pending = None;
                match result {
                    Ok(start) => {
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
                    Ok(entries) => Some(AuthDone {
                        entries,
                        notice: hint(
                            format!("Saved API key for {} (api-key).", self.provider),
                            &self.provider,
                        ),
                    }),
                    Err(e) => {
                        self.step = LoginStep::ApiKey {
                            key: Secret::new(""),
                        };
                        self.error = Some(e);
                        None
                    }
                }
            }
            (LoginStep::SigningIn { start }, AuthReply::Entries(result)) => {
                self.pending = None;
                match result {
                    Ok(entries) => Some(AuthDone {
                        entries,
                        notice: hint(
                            format!("Signed in to {} (oauth).", self.provider),
                            &self.provider,
                        ),
                    }),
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
            .filter(|e| matches!(e.source, AuthSource::Env | AuthSource::Legacy))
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
                Some(AuthDone { entries, notice })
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
    use crate::CredentialKind;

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
            source,
        }
    }

    fn start() -> OAuthStart {
        OAuthStart {
            auth_url: "https://claude.example/authorize?x=1".into(),
            verifier: "verifier-1".into(),
            state: "state-1".into(),
        }
    }

    /// A modal on the API key step for `provider` (listed provider index).
    fn at_api_key(index: usize) -> (LoginModal, ReqIds) {
        let mut ids = ReqIds::default();
        let mut m = LoginModal::new();
        for _ in 0..index {
            press(&mut m, &mut ids, KeyCode::Down);
        }
        press(&mut m, &mut ids, KeyCode::Enter);
        if m.provider == ANTHROPIC {
            press(&mut m, &mut ids, KeyCode::Down);
            press(&mut m, &mut ids, KeyCode::Enter);
        }
        assert!(matches!(m.step, LoginStep::ApiKey { .. }));
        (m, ids)
    }

    fn selected(m: &LoginModal) -> usize {
        match m.step {
            LoginStep::Provider { selected } | LoginStep::Method { selected } => selected,
            _ => panic!("not a list step"),
        }
    }

    #[test]
    fn provider_list_wraps_in_both_directions() {
        let mut ids = ReqIds::default();
        let mut m = LoginModal::new();
        assert_eq!(selected(&m), 0);
        press(&mut m, &mut ids, KeyCode::Up);
        assert_eq!(selected(&m), CUSTOM_ROW, "wraps up to Custom provider…");
        press(&mut m, &mut ids, KeyCode::Down);
        assert_eq!(selected(&m), 0);
        press(&mut m, &mut ids, KeyCode::Down);
        assert_eq!(selected(&m), 1);
        assert_eq!(press(&mut m, &mut ids, KeyCode::Esc), ModalKey::Close);
    }

    #[test]
    fn anthropic_asks_for_a_method_other_providers_go_straight_to_the_key() {
        let mut ids = ReqIds::default();
        let mut m = LoginModal::new();
        press(&mut m, &mut ids, KeyCode::Enter);
        assert_eq!(m.provider, "anthropic");
        assert!(matches!(m.step, LoginStep::Method { selected: 0 }));

        let mut m = LoginModal::new();
        press(&mut m, &mut ids, KeyCode::Down);
        press(&mut m, &mut ids, KeyCode::Enter);
        assert_eq!(m.provider, "openai");
        assert!(matches!(m.step, LoginStep::ApiKey { .. }));
    }

    #[test]
    fn esc_goes_back_one_step_at_a_time() {
        let mut ids = ReqIds::default();
        let mut m = LoginModal::new();
        press(&mut m, &mut ids, KeyCode::Enter); // anthropic -> method
        press(&mut m, &mut ids, KeyCode::Down);
        press(&mut m, &mut ids, KeyCode::Enter); // api key
        assert!(matches!(m.step, LoginStep::ApiKey { .. }));
        assert_eq!(press(&mut m, &mut ids, KeyCode::Esc), ModalKey::Stay);
        assert!(matches!(m.step, LoginStep::Method { selected: 1 }));
        press(&mut m, &mut ids, KeyCode::Esc);
        assert!(matches!(m.step, LoginStep::Provider { selected: 0 }));

        // openai: key -> provider list (on its own row) -> closed.
        let (mut m, mut ids) = at_api_key(1);
        press(&mut m, &mut ids, KeyCode::Esc);
        assert!(matches!(m.step, LoginStep::Provider { selected: 1 }));
        assert_eq!(press(&mut m, &mut ids, KeyCode::Esc), ModalKey::Close);

        // custom: key -> id input (id kept) -> list.
        let mut m = LoginModal::new();
        press(&mut m, &mut ids, KeyCode::Up);
        press(&mut m, &mut ids, KeyCode::Enter);
        type_str(&mut m, &mut ids, "acme");
        press(&mut m, &mut ids, KeyCode::Enter);
        assert!(matches!(m.step, LoginStep::ApiKey { .. }));
        press(&mut m, &mut ids, KeyCode::Esc);
        assert!(matches!(&m.step, LoginStep::Custom { input } if input == "acme"));
        press(&mut m, &mut ids, KeyCode::Esc);
        assert!(matches!(
            m.step,
            LoginStep::Provider {
                selected: CUSTOM_ROW
            }
        ));
    }

    #[test]
    fn custom_provider_ids_are_validated_and_normalised() {
        assert_eq!(
            normalise_provider("  My-Prov.1_x "),
            Ok("my-prov.1_x".into())
        );
        assert!(normalise_provider("   ").is_err());
        assert!(normalise_provider("has space").is_err());
        assert!(normalise_provider("a/b").is_err());
        assert!(normalise_provider("é").is_err());

        let mut ids = ReqIds::default();
        let mut m = LoginModal::new();
        press(&mut m, &mut ids, KeyCode::Up);
        press(&mut m, &mut ids, KeyCode::Enter);
        assert!(matches!(m.step, LoginStep::Custom { .. }));

        // Empty: inline error, stays put.
        press(&mut m, &mut ids, KeyCode::Enter);
        assert!(m.error.is_some());
        assert!(matches!(m.step, LoginStep::Custom { .. }));

        // Invalid: inline error, input kept; the next key clears the error.
        type_str(&mut m, &mut ids, "Bad Id!");
        press(&mut m, &mut ids, KeyCode::Enter);
        assert!(m.error.is_some());
        assert!(matches!(m.step, LoginStep::Custom { .. }));
        m.key(
            KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL),
            &mut ids,
        );
        assert!(m.error.is_none());
        assert!(matches!(&m.step, LoginStep::Custom { input } if input.is_empty()));

        // Normalised: trimmed + lowercased.
        type_str(&mut m, &mut ids, "  OpenAI-Compat ");
        press(&mut m, &mut ids, KeyCode::Enter);
        assert_eq!(m.provider, "openai-compat");
        assert!(matches!(m.step, LoginStep::ApiKey { .. }));

        // A custom id of "anthropic" still gets the method step.
        let mut m = LoginModal::new();
        press(&mut m, &mut ids, KeyCode::Up);
        press(&mut m, &mut ids, KeyCode::Enter);
        type_str(&mut m, &mut ids, "ANTHROPIC");
        press(&mut m, &mut ids, KeyCode::Enter);
        assert!(matches!(m.step, LoginStep::Method { .. }));
    }

    #[test]
    fn api_key_enter_moves_the_exact_key_into_the_effect() {
        let (mut m, mut ids) = at_api_key(1);
        // Empty key: Enter does nothing.
        assert_eq!(press(&mut m, &mut ids, KeyCode::Enter), ModalKey::Stay);

        type_str(&mut m, &mut ids, "sk-abcX");
        press(&mut m, &mut ids, KeyCode::Backspace);
        type_str(&mut m, &mut ids, "Z");
        m.paste("  -tail\r\n");
        let sent = press(&mut m, &mut ids, KeyCode::Enter);
        assert_eq!(
            sent,
            ModalKey::Send(Effect::SaveApiKey {
                req: 1,
                provider: "openai".into(),
                key: Secret::new("sk-abcZ-tail"),
            })
        );
        assert!(
            matches!(m.step, LoginStep::Saving),
            "the key is no longer held by the state"
        );
        assert!(m.is_busy());
    }

    #[test]
    fn ctrl_u_clears_the_key_and_masking_never_shows_it() {
        let (mut m, mut ids) = at_api_key(1);
        type_str(&mut m, &mut ids, "sk-secret");
        let LoginStep::ApiKey { key: k } = &m.step else {
            panic!("api key step");
        };
        let shown = masked(k);
        assert_eq!(shown, "•".repeat(9));
        assert!(!shown.chars().any(|c| "sk-secret".contains(c)));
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
    fn saving_a_key_succeeds_with_a_notice_and_the_unsupported_hint() {
        let (mut m, mut ids) = at_api_key(1);
        type_str(&mut m, &mut ids, "k");
        press(&mut m, &mut ids, KeyCode::Enter);
        // Typing while busy is ignored; Esc is not (abandon).
        type_str(&mut m, &mut ids, "zzz");
        let entries = vec![entry("openai", AuthSource::Keyring(CredentialKind::ApiKey))];
        let done = m.reply(1, AuthReply::Entries(Ok(entries.clone()))).unwrap();
        assert_eq!(done.entries, entries);
        assert_eq!(
            done.notice,
            format!("Saved API key for openai (api-key). {UNSUPPORTED_HINT}")
        );
    }

    #[test]
    fn anthropic_key_notice_has_no_hint() {
        let mut ids = ReqIds::default();
        let mut m = LoginModal::new();
        press(&mut m, &mut ids, KeyCode::Enter);
        press(&mut m, &mut ids, KeyCode::Down);
        press(&mut m, &mut ids, KeyCode::Enter);
        type_str(&mut m, &mut ids, "k");
        press(&mut m, &mut ids, KeyCode::Enter);
        let done = m.reply(1, AuthReply::Entries(Ok(Vec::new()))).unwrap();
        assert_eq!(done.notice, "Saved API key for anthropic (api-key).");
    }

    #[test]
    fn key_save_errors_show_inline_and_allow_retry() {
        let (mut m, mut ids) = at_api_key(2);
        type_str(&mut m, &mut ids, "bad");
        press(&mut m, &mut ids, KeyCode::Enter);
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
        let mut ids = ReqIds::default();
        let mut m = LoginModal::new();
        press(&mut m, &mut ids, KeyCode::Enter); // anthropic
        let sent = press(&mut m, &mut ids, KeyCode::Enter); // OAuth
        assert_eq!(
            sent,
            ModalKey::Send(Effect::BeginOAuth {
                req: 1,
                provider: "anthropic".into()
            })
        );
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
                provider: "anthropic".into(),
                start: start(),
                pasted: Secret::new("abc#state-1"),
            })
        );
        assert!(matches!(m.step, LoginStep::SigningIn { .. }));

        let entries = vec![entry(
            "anthropic",
            AuthSource::Keyring(CredentialKind::OAuth),
        )];
        let done = m.reply(2, AuthReply::Entries(Ok(entries.clone()))).unwrap();
        assert_eq!(done.entries, entries);
        assert_eq!(done.notice, "Signed in to anthropic (oauth).");
    }

    #[test]
    fn oauth_errors_show_inline_and_allow_retry() {
        let mut ids = ReqIds::default();
        let mut m = LoginModal::new();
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
        let mut ids = ReqIds::default();
        let mut m = LoginModal::new();
        press(&mut m, &mut ids, KeyCode::Enter);
        press(&mut m, &mut ids, KeyCode::Enter);
        m.reply(1, AuthReply::Dropped);
        assert_eq!(m.error.as_deref(), Some(BACKEND_STOPPED));
        assert!(matches!(m.step, LoginStep::Method { .. }));
    }

    #[test]
    fn stale_and_mismatched_replies_are_ignored() {
        let mut ids = ReqIds::default();
        let mut old = LoginModal::new();
        press(&mut old, &mut ids, KeyCode::Enter);
        press(&mut old, &mut ids, KeyCode::Enter); // BeginOAuth req 1
        assert_eq!(press(&mut old, &mut ids, KeyCode::Esc), ModalKey::Close);

        // A new flow starts its own request...
        let mut new = LoginModal::new();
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
            entry("openai", AuthSource::Env),
            entry("openrouter", AuthSource::Keyring(CredentialKind::ApiKey)),
            entry("legacy", AuthSource::Legacy),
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
        assert_eq!(removable, ["anthropic", "openrouter"]);
        let external: Vec<_> = m.external().iter().map(|e| e.provider.as_str()).collect();
        assert_eq!(external, ["openai", "legacy"]);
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
                provider: "openrouter".into()
            })
        );
        assert!(m.is_busy());
        // Busy: further Enter is ignored.
        assert_eq!(m.key(key(KeyCode::Enter), &mut ids), ModalKey::Stay);

        let after = vec![entry("openrouter", AuthSource::None)];
        let done = m
            .reply(2, AuthReply::Entries(Ok(after.clone())), &[])
            .unwrap();
        assert_eq!(done.entries, after);
        assert_eq!(done.notice, "Signed out of openrouter.");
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
