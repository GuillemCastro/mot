//! Keys, pastes and slash commands.

use std::time::Instant;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use mot_core::{ModelInfo, ThinkingLevel, Usage};

use super::{AppState, Effect, ModelPicker, Overlay, skill_notice};
use crate::commands::{self, ArgSource, Command, Input, PopupItem, PopupKind};
use crate::fuzzy::Match;
use crate::keymap::{Action, Context};
use crate::login::{LoginModal, LogoutModal, ModalKey};
use crate::mcp::McpModal;
use crate::stats::Stats;

impl AppState {
    pub(super) fn set_hint(&mut self, text: impl Into<String>) {
        self.hint = Some((text.into(), Instant::now()));
    }

    /// Completions for the slash command being typed: names while the composer
    /// holds only `/word`, then values if the command has an argument list.
    pub fn popup(&self) -> Option<Vec<(PopupItem, Match)>> {
        let body = self.composer.text().strip_prefix('/')?;
        if body.starts_with('/') {
            return None;
        }
        let items = match body.split_once(char::is_whitespace) {
            None => commands::suggestions(body, &self.skills),
            Some((name, arg)) => commands::argument_suggestions(name, arg.trim(), self.thinking),
        };
        (!items.is_empty()).then_some(items)
    }

    /// Select the best match, or the value in effect while a thinking level
    /// has yet to be typed. Call after every composer edit.
    fn reset_popup_selection(&mut self) {
        let current = (self.composer.text().trim_end() == "/thinking")
            .then(|| self.popup())
            .flatten()
            .and_then(|items| {
                let level = self.thinking.as_str();
                items.iter().position(|(i, _)| i.name == level)
            });
        self.popup_selected = current.unwrap_or(0);
    }

    pub fn handle_paste(&mut self, text: &str) {
        if matches!(self.overlay, Overlay::None) {
            self.composer.insert_str(text);
            self.reset_popup_selection();
        } else if let Overlay::Models(p) = &mut self.overlay {
            p.query.push_str(&text.replace(['\r', '\n'], " "));
            p.selected = 0;
        } else if let Overlay::Login(m) = &mut self.overlay {
            m.paste(text);
        } else if let Overlay::Mcp(m) = &mut self.overlay {
            m.paste(text);
        }
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let ctx = Context {
            // Overlays have no composer to protect.
            // The stats overlay shares the keyboard with the composer.
            input_empty: !matches!(self.overlay, Overlay::None | Overlay::Stats { .. })
                || self.composer.is_empty(),
        };
        if let Some(action) = self.keymap.resolve(&key, ctx) {
            return self.run_action(action);
        }
        if let Overlay::Stats { scroll } = &mut self.overlay {
            // Typing goes to the composer. Only these keys belong to the overlay.
            let page = self.view.overlay_rows.max(1);
            match key.code {
                KeyCode::Esc => self.overlay = Overlay::None,
                KeyCode::PageUp => *scroll = scroll.saturating_sub(page),
                KeyCode::PageDown => *scroll += page,
                _ => return self.main_key(key),
            }
            return Vec::new();
        }
        if !matches!(self.overlay, Overlay::None) {
            return self.overlay_key(key);
        }
        self.main_key(key)
    }

    fn run_action(&mut self, action: Action) -> Vec<Effect> {
        match action {
            Action::Interrupt => {
                if !self.composer.is_empty() {
                    self.composer.clear();
                    self.reset_popup_selection();
                    return Vec::new();
                }
                if !matches!(self.overlay, Overlay::None) {
                    self.overlay = Overlay::None;
                    return Vec::new();
                }
                if self.busy {
                    self.set_hint("Cancelling…");
                    vec![Effect::Cancel]
                } else {
                    self.set_hint("Nothing is running. Ctrl+D quits.");
                    Vec::new()
                }
            }
            Action::Quit => self.quit(),
        }
    }

    fn quit(&mut self) -> Vec<Effect> {
        self.should_quit = true;
        let mut effects = Vec::new();
        if self.busy {
            effects.push(Effect::Cancel);
        }
        effects.push(Effect::Quit);
        effects
    }

    fn main_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        let popup = self.popup();

        match key.code {
            KeyCode::Esc => {
                if popup.is_some() {
                    self.composer.clear();
                    Vec::new()
                } else if self.busy {
                    self.set_hint("Cancelling…");
                    vec![Effect::Cancel]
                } else {
                    Vec::new()
                }
            }
            KeyCode::Enter if alt || shift => {
                self.composer.newline();
                Vec::new()
            }
            KeyCode::Enter => {
                if let Some(items) = &popup {
                    let idx = self.popup_selected.min(items.len() - 1);
                    let item = &items[idx].0;
                    let completed = item.completed();
                    let run = match item.kind {
                        PopupKind::Command(args) => args == ArgSource::None,
                        // A skill takes a message: complete it and wait, unless
                        // the whole name is typed already.
                        PopupKind::Skill => self.composer.text().trim() == completed.trim(),
                        PopupKind::Argument(_) => true,
                    };
                    if !run {
                        self.composer.set_text(&completed);
                        self.reset_popup_selection();
                        return Vec::new();
                    }
                    if !matches!(item.kind, PopupKind::Command(_)) {
                        self.composer.set_text(&completed);
                        return self.submit();
                    }
                    self.composer.take();
                    self.reset_popup_selection();
                    return match commands::parse(&completed) {
                        Input::Command(command) => self.run_command(command),
                        _ => Vec::new(),
                    };
                }
                if self.composer.is_empty() {
                    return Vec::new();
                }
                self.submit()
            }
            KeyCode::Tab => {
                if let Some(items) = &popup {
                    let idx = self.popup_selected.min(items.len() - 1);
                    self.composer.set_text(&items[idx].0.completed());
                    self.reset_popup_selection();
                }
                Vec::new()
            }
            KeyCode::Up => {
                if let Some(items) = &popup {
                    let n = items.len();
                    self.popup_selected = (self.popup_selected + n - 1) % n;
                } else if !self.composer.up() {
                    self.composer.history_prev();
                }
                Vec::new()
            }
            KeyCode::Down => {
                if let Some(items) = &popup {
                    self.popup_selected = (self.popup_selected + 1) % items.len();
                } else if !self.composer.down() {
                    self.composer.history_next();
                }
                Vec::new()
            }
            KeyCode::Left if ctrl || alt => {
                self.composer.word_left();
                Vec::new()
            }
            KeyCode::Right if ctrl || alt => {
                self.composer.word_right();
                Vec::new()
            }
            KeyCode::Left => {
                self.composer.left();
                Vec::new()
            }
            KeyCode::Right => {
                self.composer.right();
                Vec::new()
            }
            KeyCode::Home => {
                self.composer.home();
                Vec::new()
            }
            KeyCode::End => {
                self.composer.end();
                Vec::new()
            }
            KeyCode::Backspace => {
                self.composer.backspace();
                self.reset_popup_selection();
                Vec::new()
            }
            KeyCode::Delete => {
                self.composer.delete();
                self.reset_popup_selection();
                Vec::new()
            }
            KeyCode::Char(c) if ctrl => {
                match c {
                    'a' => self.composer.home(),
                    'd' => self.composer.delete(),
                    'e' => self.composer.end(),
                    'w' => self.composer.delete_word_back(),
                    'u' => self.composer.kill_to_line_start(),
                    'k' => self.composer.kill_to_line_end(),
                    'j' => self.composer.newline(),
                    _ => {}
                }
                self.reset_popup_selection();
                Vec::new()
            }
            KeyCode::Char('b') if alt => {
                self.composer.word_left();
                Vec::new()
            }
            KeyCode::Char('f') if alt => {
                self.composer.word_right();
                Vec::new()
            }
            KeyCode::Char(c) if !alt => {
                self.composer.insert_char(c);
                self.reset_popup_selection();
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    fn submit(&mut self) -> Vec<Effect> {
        let text = self.composer.text().to_string();
        match commands::parse(&text) {
            Input::Message(m) if m.trim().is_empty() => Vec::new(),
            Input::Message(_) if self.model.is_none() => {
                self.set_hint(self.no_model_hint());
                Vec::new()
            }
            Input::Message(m) => {
                if self.busy {
                    self.set_hint("A turn is in progress. Esc cancels it.");
                    return Vec::new();
                }
                self.composer.take();
                self.entries.push_user(m.clone());
                self.busy = true;
                vec![Effect::Submit(m)]
            }
            Input::Command(c) => {
                self.composer.take();
                self.run_command(c)
            }
            Input::Unknown(name) => {
                self.composer.take();
                self.push_notice(format!("Unknown command /{name}. Try /help."), true);
                Vec::new()
            }
        }
    }

    pub(super) fn run_command(&mut self, command: Command) -> Vec<Effect> {
        match command {
            Command::Model { query } => {
                self.overlay = Overlay::Models(ModelPicker::new(self.model.as_ref(), &query));
                vec![Effect::RequestModels]
            }
            Command::Thinking { arg } => match arg.parse::<ThinkingLevel>() {
                Ok(level) => {
                    self.thinking = level;
                    self.push_notice(format!("Thinking set to {level}"), false);
                    vec![Effect::SetThinking(level)]
                }
                Err(e) => {
                    self.push_notice(e, true);
                    Vec::new()
                }
            },
            Command::Compact { focus } => {
                if self.busy {
                    self.set_hint("A turn is in progress. Esc cancels it.");
                    return Vec::new();
                }
                if self.model.is_none() {
                    self.set_hint(self.no_model_hint());
                    return Vec::new();
                }
                self.busy = true;
                self.compacting = true;
                vec![Effect::Compact { focus }]
            }
            Command::Clear => {
                self.compacting = false;
                self.entries.clear();
                self.flushed = 0;
                self.flushed_lines = 0;
                self.needs_screen_clear = true;
                self.usage = Usage::default();
                let window = self.stats.window.take();
                self.stats = Stats::default();
                self.stats.window = window;
                if self.busy {
                    self.busy = false;
                    self.discard_until_finished = true;
                }
                vec![Effect::Clear]
            }
            Command::Tools => {
                self.overlay = Overlay::Tools {
                    specs: None,
                    scroll: 0,
                };
                vec![Effect::RequestTools]
            }
            Command::Skills => {
                self.overlay = Overlay::Skills { scroll: 0 };
                Vec::new()
            }
            Command::Skill { name, args } => self.activate_skill(name, args),
            Command::Mcp => {
                let (modal, effect) = McpModal::open(&mut self.auth_ids, Instant::now());
                self.overlay = Overlay::Mcp(modal);
                vec![effect]
            }
            Command::Login => {
                self.overlay = Overlay::Login(Box::new(LoginModal::new(&self.auth, &self.kinds)));
                Vec::new()
            }
            Command::Logout => {
                let (modal, effect) = LogoutModal::open(&mut self.auth_ids);
                self.overlay = Overlay::Logout(modal);
                vec![effect]
            }
            Command::NerdStats => {
                self.overlay = Overlay::Stats { scroll: 0 };
                // The context window comes from the model list.
                if self.model.is_some() && self.stats.window_of(self.model.as_ref()).is_none() {
                    vec![Effect::RequestModels]
                } else {
                    Vec::new()
                }
            }
            Command::Help => {
                self.overlay = Overlay::Help { scroll: 0 };
                Vec::new()
            }
            Command::Quit => self.quit(),
        }
    }

    fn activate_skill(&mut self, name: String, args: String) -> Vec<Effect> {
        if self.busy {
            self.set_hint("A turn is in progress. Esc cancels it.");
            return Vec::new();
        }
        if self.model.is_none() && !args.is_empty() {
            self.set_hint(self.no_model_hint());
            return Vec::new();
        }
        if !self.skills.iter().any(|s| s.name == name) {
            self.push_notice(format!("Unknown skill {name}. Try /skills."), true);
            return Vec::new();
        }
        // The instructions go to the model only; the user sees this one line.
        self.push_notice(skill_notice(&name), false);
        if !args.is_empty() {
            self.entries.push_user(args.clone());
            self.busy = true;
        }
        vec![Effect::ActivateSkill { name, input: args }]
    }

    fn overlay_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let page = self.page().unsigned_abs();
        match &mut self.overlay {
            Overlay::None | Overlay::Stats { .. } => Vec::new(),
            Overlay::Help { scroll }
            | Overlay::Skills { scroll }
            | Overlay::Tools { scroll, .. } => {
                match key.code {
                    KeyCode::Esc | KeyCode::Enter | KeyCode::Char('q') => {
                        self.overlay = Overlay::None;
                    }
                    KeyCode::Up | KeyCode::Char('k') => *scroll = scroll.saturating_sub(1),
                    KeyCode::Down | KeyCode::Char('j') => *scroll += 1,
                    KeyCode::PageUp => *scroll = scroll.saturating_sub(page),
                    KeyCode::PageDown => *scroll += page,
                    _ => {}
                }
                Vec::new()
            }
            Overlay::Models(picker) => {
                match key.code {
                    KeyCode::Esc => self.overlay = Overlay::None,
                    KeyCode::Enter => {
                        let Some(model) = picker.selected_model().map(ModelInfo::model_ref) else {
                            return Vec::new();
                        };
                        self.overlay = Overlay::None;
                        // The status line follows `ModelChanged`: the backend may refuse.
                        return vec![Effect::SetModel(model)];
                    }
                    _ => picker.key(key, page),
                }
                Vec::new()
            }
            Overlay::Login(modal) => {
                let outcome = modal.key(key, &mut self.auth_ids);
                self.modal_key(outcome)
            }
            Overlay::Logout(modal) => {
                let outcome = modal.key(key, &mut self.auth_ids);
                self.modal_key(outcome)
            }
            Overlay::Mcp(modal) => {
                let outcome = modal.key(key, &mut self.auth_ids);
                self.modal_key(outcome)
            }
        }
    }

    fn modal_key(&mut self, outcome: ModalKey) -> Vec<Effect> {
        match outcome {
            ModalKey::Stay => Vec::new(),
            ModalKey::Close => {
                self.overlay = Overlay::None;
                Vec::new()
            }
            ModalKey::Send(effect) => vec![effect],
        }
    }
}
