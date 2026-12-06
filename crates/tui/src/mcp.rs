//! The `/mcp` modal as a pure state machine (see `login.rs` for the pattern):
//! keys and backend replies go in, [`Effect`]s come out.

use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use crate::login::{ModalKey, ReqIds};
use crate::state::Effect;
use crate::{McpAction, McpEntry, McpStatus, Secret};

const BACKEND_STOPPED: &str = "The backend stopped responding.";
/// How often servers that are still connecting are re-queried.
const POLL: Duration = Duration::from_millis(400);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpReply {
    List(Vec<McpEntry>),
    Done(Result<Vec<McpEntry>, String>),
    Dropped,
}

pub enum McpStep {
    List,
    /// Typing a new secret for `server`.
    Secret {
        server: String,
        env: String,
        secret: Secret,
    },
    /// Pasting the URL the browser was redirected to, for `server`'s sign-in.
    Redirect {
        server: String,
        input: Secret,
    },
}

pub struct McpModal {
    /// `None` while the first listing loads.
    pub entries: Option<Vec<McpEntry>>,
    pub selected: usize,
    pub step: McpStep,
    pub error: Option<String>,
    /// Server an action is in flight for.
    pub busy: Option<String>,
    pending: Option<u64>,
    last_poll: Instant,
}

impl McpModal {
    pub fn open(ids: &mut ReqIds, now: Instant) -> (Self, Effect) {
        let req = ids.next();
        let modal = Self {
            entries: None,
            selected: 0,
            step: McpStep::List,
            error: None,
            busy: None,
            pending: Some(req),
            last_poll: now,
        };
        (modal, Effect::McpList { req })
    }

    pub fn selected_entry(&self) -> Option<&McpEntry> {
        self.entries.as_ref()?.get(self.selected)
    }

    pub fn paste(&mut self, text: &str) {
        if let McpStep::Secret { secret: input, .. } | McpStep::Redirect { input, .. } =
            &mut self.step
        {
            for c in text.chars().filter(|c| !c.is_control()) {
                input.push(c);
            }
        }
    }

    fn act(&mut self, ids: &mut ReqIds, name: String, action: McpAction) -> ModalKey {
        let req = ids.next();
        self.pending = Some(req);
        self.error = None;
        self.busy = Some(name.clone());
        ModalKey::Send(Effect::McpAction { req, name, action })
    }

    pub fn key(&mut self, key: KeyEvent, ids: &mut ReqIds) -> ModalKey {
        if let McpStep::Secret { server, secret, .. } = &mut self.step {
            match key.code {
                KeyCode::Esc => self.step = McpStep::List,
                KeyCode::Enter if !secret.is_empty() => {
                    let (name, secret) = (server.clone(), secret.take());
                    self.step = McpStep::List;
                    return self.act(ids, name, McpAction::Authenticate(secret));
                }
                _ => edit(secret, &key),
            }
            return ModalKey::Stay;
        }
        if let McpStep::Redirect { server, input } = &mut self.step {
            match key.code {
                KeyCode::Esc => self.step = McpStep::List,
                KeyCode::Enter if !input.is_empty() => {
                    let (name, pasted) = (server.clone(), input.take());
                    self.step = McpStep::List;
                    return self.act(ids, name, McpAction::SubmitRedirect(pasted));
                }
                _ => edit(input, &key),
            }
            return ModalKey::Stay;
        }
        if key.code == KeyCode::Esc {
            return ModalKey::Close;
        }
        let (Some(entries), None) = (&self.entries, &self.busy) else {
            return ModalKey::Stay;
        };
        let n = entries.len();
        if n == 0 {
            return ModalKey::Stay;
        }
        let Some(entry) = entries.get(self.selected).cloned() else {
            return ModalKey::Stay;
        };
        match key.code {
            KeyCode::Up => self.selected = (self.selected + n - 1) % n,
            KeyCode::Down => self.selected = (self.selected + 1) % n,
            // While signing in, Enter gives up: reconnecting cancels the sign-in.
            KeyCode::Enter if matches!(entry.status, McpStatus::Authorizing(_)) => {
                return self.act(ids, entry.name, McpAction::Reconnect);
            }
            KeyCode::Enter | KeyCode::Char(' ') | KeyCode::Char('e') => {
                let action = if entry.status == McpStatus::Disabled {
                    McpAction::Enable
                } else {
                    McpAction::Disable
                };
                return self.act(ids, entry.name, action);
            }
            KeyCode::Char('r') if entry.status != McpStatus::Disabled => {
                return self.act(ids, entry.name, McpAction::Reconnect);
            }
            KeyCode::Char('p') => {
                if matches!(entry.status, McpStatus::Authorizing(_)) {
                    self.error = None;
                    self.step = McpStep::Redirect {
                        server: entry.name,
                        input: Secret::new(""),
                    };
                } else {
                    self.error = Some(format!("{} is not waiting for a sign-in.", entry.name));
                }
            }
            KeyCode::Char('a') if entry.oauth => {
                return self.act(ids, entry.name, McpAction::Authorize);
            }
            KeyCode::Char('a') => match entry.auth_env {
                Some(env) => {
                    self.error = None;
                    self.step = McpStep::Secret {
                        server: entry.name,
                        env,
                        secret: Secret::new(""),
                    };
                }
                None => self.error = Some(format!("{} does not use authentication.", entry.name)),
            },
            _ => {}
        }
        ModalKey::Stay
    }

    /// Ask for fresh state while any server is still connecting or signing in.
    pub fn poll(&mut self, now: Instant, ids: &mut ReqIds) -> Option<Effect> {
        let connecting = self
            .entries
            .iter()
            .flatten()
            .any(|e| matches!(e.status, McpStatus::Connecting | McpStatus::Authorizing(_)));
        if self.pending.is_some() || !connecting || now.duration_since(self.last_poll) < POLL {
            return None;
        }
        self.last_poll = now;
        let req = ids.next();
        self.pending = Some(req);
        Some(Effect::McpList { req })
    }

    pub fn reply(&mut self, req: u64, reply: McpReply) {
        if self.pending != Some(req) {
            return;
        }
        self.pending = None;
        match reply {
            McpReply::List(entries) | McpReply::Done(Ok(entries)) => {
                self.busy = None;
                self.set_entries(entries);
            }
            McpReply::Done(Err(e)) => {
                self.busy = None;
                self.error = Some(e);
            }
            McpReply::Dropped => {
                self.busy = None;
                self.error = Some(BACKEND_STOPPED.into());
                self.entries.get_or_insert_with(Vec::new);
            }
        }
    }

    fn set_entries(&mut self, entries: Vec<McpEntry>) {
        // Keep the cursor on the same server across refreshes.
        if let Some(name) = self.selected_entry().map(|e| e.name.clone())
            && let Some(i) = entries.iter().position(|e| e.name == name)
        {
            self.selected = i;
        }
        self.selected = self.selected.min(entries.len().saturating_sub(1));
        self.entries = Some(entries);
    }
}

/// Typing into a one-line input: backspace, Ctrl+U and plain characters.
fn edit(input: &mut Secret, key: &KeyEvent) {
    match key.code {
        KeyCode::Backspace => input.pop(),
        KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => input.clear(),
        KeyCode::Char(c)
            if !key
                .modifiers
                .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
        {
            input.push(c);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(name: &str, status: McpStatus, auth: bool) -> McpEntry {
        McpEntry {
            name: name.into(),
            status,
            tools: 0,
            command: "cmd".into(),
            auth_env: auth.then(|| "TOKEN".to_string()),
            oauth: false,
        }
    }

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn loaded(entries: Vec<McpEntry>) -> (McpModal, ReqIds) {
        let mut ids = ReqIds::default();
        let (mut m, effect) = McpModal::open(&mut ids, Instant::now());
        let Effect::McpList { req } = effect else {
            panic!()
        };
        m.reply(req, McpReply::List(entries));
        (m, ids)
    }

    #[test]
    fn keys_are_ignored_while_loading_except_esc() {
        let mut ids = ReqIds::default();
        let (mut m, _) = McpModal::open(&mut ids, Instant::now());
        assert_eq!(m.key(key(KeyCode::Enter), &mut ids), ModalKey::Stay);
        assert_eq!(m.key(key(KeyCode::Esc), &mut ids), ModalKey::Close);
    }

    #[test]
    fn enter_toggles_between_enable_and_disable_and_waits_for_the_reply() {
        let (mut m, mut ids) = loaded(vec![
            entry("a", McpStatus::Connected, false),
            entry("b", McpStatus::Disabled, false),
        ]);
        let ModalKey::Send(Effect::McpAction { req, name, action }) =
            m.key(key(KeyCode::Enter), &mut ids)
        else {
            panic!()
        };
        assert_eq!((name.as_str(), action), ("a", McpAction::Disable));
        // Busy: further keys do nothing until the reply.
        assert_eq!(m.key(key(KeyCode::Down), &mut ids), ModalKey::Stay);
        m.reply(
            req,
            McpReply::Done(Ok(vec![
                entry("a", McpStatus::Disabled, false),
                entry("b", McpStatus::Disabled, false),
            ])),
        );
        assert!(m.busy.is_none());
        m.key(key(KeyCode::Down), &mut ids);
        let ModalKey::Send(Effect::McpAction { name, action, .. }) =
            m.key(key(KeyCode::Enter), &mut ids)
        else {
            panic!()
        };
        assert_eq!((name.as_str(), action), ("b", McpAction::Enable));
    }

    #[test]
    fn reauth_asks_for_a_secret_and_sends_it_only_on_enter() {
        let (mut m, mut ids) = loaded(vec![entry("a", McpStatus::NeedsAuth, true)]);
        assert_eq!(m.key(key(KeyCode::Char('a')), &mut ids), ModalKey::Stay);
        for c in "tok".chars() {
            m.key(key(KeyCode::Char(c)), &mut ids);
        }
        m.paste("en\n");
        let ModalKey::Send(Effect::McpAction { action, .. }) = m.key(key(KeyCode::Enter), &mut ids)
        else {
            panic!()
        };
        assert_eq!(action, McpAction::Authenticate(Secret::new("token")));
        assert!(!format!("{action:?}").contains("token"));
    }

    #[test]
    fn reauth_is_refused_for_servers_without_auth_and_esc_goes_back_a_step() {
        let (mut m, mut ids) = loaded(vec![entry("a", McpStatus::Connected, false)]);
        m.key(key(KeyCode::Char('a')), &mut ids);
        assert!(m.error.is_some());
        let (mut m, mut ids) = loaded(vec![entry("a", McpStatus::Connected, true)]);
        m.key(key(KeyCode::Char('a')), &mut ids);
        assert!(matches!(m.step, McpStep::Secret { .. }));
        assert_eq!(m.key(key(KeyCode::Esc), &mut ids), ModalKey::Stay);
        assert!(matches!(m.step, McpStep::List));
    }

    #[test]
    fn oauth_servers_sign_in_with_a_for_a_url_and_enter_cancels_it() {
        let mut e = entry("a", McpStatus::NeedsAuth, false);
        e.oauth = true;
        let (mut m, mut ids) = loaded(vec![e.clone()]);
        let ModalKey::Send(Effect::McpAction { req, action, .. }) =
            m.key(key(KeyCode::Char('a')), &mut ids)
        else {
            panic!()
        };
        assert_eq!(action, McpAction::Authorize);
        e.status = McpStatus::Authorizing("https://as/authorize?x=1".into());
        m.reply(req, McpReply::Done(Ok(vec![e])));
        // The URL is shown until it settles, so the modal keeps asking.
        let later = Instant::now() + Duration::from_secs(1);
        let Some(Effect::McpList { req }) = m.poll(later, &mut ids) else {
            panic!("polls while signing in")
        };
        m.reply(req, McpReply::List(m.entries.clone().unwrap()));
        let ModalKey::Send(Effect::McpAction { action, .. }) = m.key(key(KeyCode::Enter), &mut ids)
        else {
            panic!()
        };
        assert_eq!(action, McpAction::Reconnect);
    }

    #[test]
    fn a_redirect_can_be_pasted_while_signing_in_and_is_sent_on_enter() {
        let mut e = entry(
            "a",
            McpStatus::Authorizing("https://as/authorize".into()),
            false,
        );
        e.oauth = true;
        let (mut m, mut ids) = loaded(vec![e]);
        assert_eq!(m.key(key(KeyCode::Char('p')), &mut ids), ModalKey::Stay);
        assert!(matches!(m.step, McpStep::Redirect { .. }));
        m.paste("http://localhost:1/callback?code=c\n&state=s");
        let ModalKey::Send(Effect::McpAction { action, .. }) = m.key(key(KeyCode::Enter), &mut ids)
        else {
            panic!()
        };
        assert_eq!(
            action,
            McpAction::SubmitRedirect(Secret::new("http://localhost:1/callback?code=c&state=s"))
        );
        assert!(!format!("{action:?}").contains("code=c"));

        let (mut m, mut ids) = loaded(vec![entry("a", McpStatus::Connected, false)]);
        m.key(key(KeyCode::Char('p')), &mut ids);
        assert!(m.error.is_some() && matches!(m.step, McpStep::List));
    }

    #[test]
    fn polling_runs_only_while_something_is_connecting_and_idle() {
        let (mut m, mut ids) = loaded(vec![entry("a", McpStatus::Connecting, false)]);
        let later = Instant::now() + Duration::from_secs(1);
        let Some(Effect::McpList { req }) = m.poll(later, &mut ids) else {
            panic!()
        };
        assert!(
            m.poll(later + POLL * 2, &mut ids).is_none(),
            "one in flight"
        );
        m.reply(
            req,
            McpReply::List(vec![entry("a", McpStatus::Connected, false)]),
        );
        assert!(m.poll(later + POLL * 4, &mut ids).is_none(), "all settled");
    }

    #[test]
    fn stale_replies_are_ignored_and_errors_are_inline() {
        let (mut m, mut ids) = loaded(vec![entry("a", McpStatus::Connected, false)]);
        m.reply(999, McpReply::Done(Err("x".into())));
        assert!(m.error.is_none());
        let ModalKey::Send(Effect::McpAction { req, .. }) = m.key(key(KeyCode::Enter), &mut ids)
        else {
            panic!()
        };
        m.reply(req, McpReply::Done(Err("boom".into())));
        assert_eq!(m.error.as_deref(), Some("boom"));
        assert!(m.busy.is_none());
    }
}
