//! Declarative keyboard shortcuts, in the same spirit as the slash-command
//! table in `commands.rs`: one table maps key chords to [`Action`]s, the
//! `/help` overlay is generated from it, and `AppState` only ever sees actions.
//!
//! Bindings are tried in table order and each can be conditional ([`When`]),
//! so a chord can mean different things in different situations (`Ctrl+D`
//! quits only when nothing is typed; otherwise it stays a text-editing key).
//! Copy and paste are deliberately absent: the terminal owns selection and
//! its own copy/paste shortcuts. Composer editing keys (`Ctrl+A`, `Ctrl+W`,
//! arrows…) are not shortcuts in this sense and stay with the editor.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

/// What a shortcut does. Handled by `AppState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Cancel the running turn (and close any overlay).
    Interrupt,
    Quit,
    /// Expand or collapse the selected (else latest) tool/thinking block.
    ToggleBlock,
    ScrollTop,
    ScrollBottom,
}

impl Action {
    /// One line for `/help`.
    pub fn description(self) -> &'static str {
        match self {
            Self::Interrupt => "cancel the running turn",
            Self::Quit => "quit (when the input is empty)",
            Self::ToggleBlock => "expand or collapse a tool / thinking block",
            Self::ScrollTop => "jump to the start of the transcript",
            Self::ScrollBottom => "jump to the latest output",
        }
    }
}

/// Extra condition for a binding to apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum When {
    Always,
    /// Nothing is typed (so the key cannot be eating input).
    InputEmpty,
}

/// Facts about the UI that [`When`] conditions look at.
#[derive(Debug, Clone, Copy, Default)]
pub struct Context {
    pub input_empty: bool,
}

impl When {
    fn holds(self, ctx: Context) -> bool {
        match self {
            Self::Always => true,
            Self::InputEmpty => ctx.input_empty,
        }
    }
}

struct Binding {
    keys: &'static str,
    action: Action,
    when: When,
}

const fn bind(keys: &'static str, action: Action, when: When) -> Binding {
    Binding { keys, action, when }
}

/// Order matters: the first binding whose chord matches and whose condition
/// holds wins.
const BINDINGS: &[Binding] = &[
    bind("ctrl+c", Action::Interrupt, When::Always),
    bind("ctrl+d", Action::Quit, When::InputEmpty),
    bind("ctrl+o", Action::ToggleBlock, When::Always),
    bind("ctrl+home", Action::ScrollTop, When::Always),
    bind("ctrl+end", Action::ScrollBottom, When::Always),
];

const MODS: KeyModifiers = KeyModifiers::CONTROL
    .union(KeyModifiers::ALT)
    .union(KeyModifiers::SHIFT)
    .union(KeyModifiers::SUPER);

/// A key plus modifiers, e.g. `ctrl+shift+c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chord {
    code: KeyCode,
    mods: KeyModifiers,
}

impl Chord {
    /// `+`-separated modifiers (`ctrl`, `alt`, `shift`, `super`/`cmd`) then one
    /// key: a character, or `esc`, `enter`, `tab`, `space`, `backspace`,
    /// `delete`, `insert`, `home`, `end`, `pageup`, `pagedown`, arrows.
    pub fn parse(spec: &str) -> Option<Self> {
        let mut mods = KeyModifiers::NONE;
        let mut parts = spec.split('+').peekable();
        let mut key = None;
        while let Some(part) = parts.next() {
            let part = part.trim().to_ascii_lowercase();
            if parts.peek().is_some() {
                mods |= match part.as_str() {
                    "ctrl" | "control" => KeyModifiers::CONTROL,
                    "alt" | "opt" | "option" => KeyModifiers::ALT,
                    "shift" => KeyModifiers::SHIFT,
                    "super" | "cmd" | "meta" => KeyModifiers::SUPER,
                    _ => return None,
                };
            } else {
                key = Some(part);
            }
        }
        let code = match key?.as_str() {
            "esc" | "escape" => KeyCode::Esc,
            "enter" | "return" => KeyCode::Enter,
            "tab" => KeyCode::Tab,
            "space" => KeyCode::Char(' '),
            "backspace" => KeyCode::Backspace,
            "delete" | "del" => KeyCode::Delete,
            "insert" | "ins" => KeyCode::Insert,
            "home" => KeyCode::Home,
            "end" => KeyCode::End,
            "pageup" => KeyCode::PageUp,
            "pagedown" => KeyCode::PageDown,
            "up" => KeyCode::Up,
            "down" => KeyCode::Down,
            "left" => KeyCode::Left,
            "right" => KeyCode::Right,
            s => {
                let mut chars = s.chars();
                match (chars.next(), chars.next()) {
                    (Some(c), None) => KeyCode::Char(c),
                    _ => return None,
                }
            }
        };
        Some(Self { code, mods })
    }

    /// Exact modifier match (so `ctrl+c` does not fire for `ctrl+shift+c`);
    /// letters compare case-insensitively because terminals disagree on
    /// whether Shift reports `c` or `C`.
    pub fn matches(&self, key: &KeyEvent) -> bool {
        if key.modifiers & MODS != self.mods {
            return false;
        }
        match (self.code, key.code) {
            (KeyCode::Char(a), KeyCode::Char(b)) => a.to_lowercase().eq(b.to_lowercase()),
            (a, b) => a == b,
        }
    }

    /// Human-readable, e.g. `Ctrl+Shift+C`.
    pub fn label(&self) -> String {
        let mut out = String::new();
        for (flag, name) in [
            (KeyModifiers::CONTROL, "Ctrl+"),
            (KeyModifiers::ALT, "Alt+"),
            (KeyModifiers::SHIFT, "Shift+"),
            (KeyModifiers::SUPER, "Super+"),
        ] {
            if self.mods.contains(flag) {
                out.push_str(name);
            }
        }
        match self.code {
            KeyCode::Char(' ') => out.push_str("Space"),
            KeyCode::Char(c) => out.extend(c.to_uppercase()),
            KeyCode::Esc => out.push_str("Esc"),
            KeyCode::Enter => out.push_str("Enter"),
            KeyCode::Tab => out.push_str("Tab"),
            KeyCode::Backspace => out.push_str("Backspace"),
            KeyCode::Delete => out.push_str("Delete"),
            KeyCode::Insert => out.push_str("Insert"),
            KeyCode::Home => out.push_str("Home"),
            KeyCode::End => out.push_str("End"),
            KeyCode::PageUp => out.push_str("PageUp"),
            KeyCode::PageDown => out.push_str("PageDown"),
            KeyCode::Up => out.push_str("Up"),
            KeyCode::Down => out.push_str("Down"),
            KeyCode::Left => out.push_str("Left"),
            KeyCode::Right => out.push_str("Right"),
            other => out.push_str(&format!("{other:?}")),
        }
        out
    }
}

struct Resolved {
    chord: Chord,
    action: Action,
    when: When,
}

pub struct Keymap {
    bindings: Vec<Resolved>,
}

impl Default for Keymap {
    fn default() -> Self {
        Self::new()
    }
}

impl Keymap {
    pub fn new() -> Self {
        let bindings = BINDINGS
            .iter()
            // A malformed spec is caught by `every_binding_parses`.
            .filter_map(|b| {
                Some(Resolved {
                    chord: Chord::parse(b.keys)?,
                    action: b.action,
                    when: b.when,
                })
            })
            .collect();
        Self { bindings }
    }

    pub fn resolve(&self, key: &KeyEvent, ctx: Context) -> Option<Action> {
        self.bindings
            .iter()
            .find(|b| b.chord.matches(key) && b.when.holds(ctx))
            .map(|b| b.action)
    }

    /// `(keys, description)` per action, in table order, for `/help`.
    pub fn help(&self) -> Vec<(String, &'static str)> {
        let mut rows: Vec<(Action, Vec<String>)> = Vec::new();
        for b in &self.bindings {
            let label = b.chord.label();
            match rows.iter_mut().find(|(a, _)| *a == b.action) {
                Some((_, labels)) => labels.push(label),
                None => rows.push((b.action, vec![label])),
            }
        }
        rows.into_iter()
            .map(|(action, labels)| (labels.join(" / "), action.description()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chr(c: char, mods: KeyModifiers) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), mods)
    }

    const CTRL: KeyModifiers = KeyModifiers::CONTROL;
    const SHIFT: KeyModifiers = KeyModifiers::SHIFT;
    const SUPER: KeyModifiers = KeyModifiers::SUPER;

    fn ctx(input_empty: bool) -> Context {
        Context { input_empty }
    }

    #[test]
    fn every_binding_parses() {
        for b in BINDINGS {
            assert!(Chord::parse(b.keys).is_some(), "{}", b.keys);
        }
        assert_eq!(Keymap::new().bindings.len(), BINDINGS.len());
    }

    #[test]
    fn chords_parse_modifiers_and_named_keys() {
        assert_eq!(
            Chord::parse("Ctrl+Shift+C"),
            Some(Chord {
                code: KeyCode::Char('c'),
                mods: CTRL | SHIFT
            })
        );
        assert_eq!(Chord::parse("cmd+v"), Chord::parse("super+v"));
        assert_eq!(
            Chord::parse("ctrl+end"),
            Some(Chord {
                code: KeyCode::End,
                mods: CTRL
            })
        );
        for bad in ["", "ctrl+", "ctrl+ab", "hyper+c", "ctrl+shift"] {
            assert_eq!(Chord::parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn matching_needs_the_exact_modifiers_and_ignores_letter_case() {
        let c = Chord::parse("ctrl+c").unwrap();
        assert!(c.matches(&chr('c', CTRL)));
        assert!(c.matches(&chr('C', CTRL)));
        assert!(!c.matches(&chr('c', CTRL | SHIFT)));
        assert!(!c.matches(&chr('c', KeyModifiers::NONE)));
        assert!(!c.matches(&chr('c', CTRL | SUPER)));
    }

    #[test]
    fn ctrl_c_always_interrupts_and_never_quits() {
        let map = Keymap::new();
        let k = chr('c', CTRL);
        assert_eq!(map.resolve(&k, ctx(true)), Some(Action::Interrupt));
        assert_eq!(map.resolve(&k, ctx(false)), Some(Action::Interrupt));
    }

    #[test]
    fn ctrl_d_quits_only_when_nothing_is_typed() {
        let map = Keymap::new();
        let k = chr('d', CTRL);
        assert_eq!(map.resolve(&k, ctx(true)), Some(Action::Quit));
        assert_eq!(map.resolve(&k, ctx(false)), None);
    }

    #[test]
    fn copy_and_paste_chords_are_left_to_the_terminal() {
        let map = Keymap::new();
        for k in [
            chr('v', CTRL),
            chr('V', CTRL | SHIFT),
            chr('C', CTRL | SHIFT),
            chr('c', SUPER),
            chr('v', SUPER),
            KeyEvent::new(KeyCode::Insert, SHIFT),
        ] {
            assert_eq!(map.resolve(&k, ctx(true)), None, "{k:?}");
        }
    }

    #[test]
    fn help_lists_each_action_once() {
        let rows = Keymap::new().help();
        let find = |needle: &str| {
            rows.iter()
                .find(|(_, d)| d.contains(needle))
                .map(|(k, _)| k.as_str())
        };
        assert_eq!(find("cancel"), Some("Ctrl+C"));
        assert_eq!(find("quit"), Some("Ctrl+D"));
        assert_eq!(find("latest"), Some("Ctrl+End"));
        let mut descriptions: Vec<&str> = rows.iter().map(|(_, d)| *d).collect();
        let n = descriptions.len();
        descriptions.sort_unstable();
        descriptions.dedup();
        assert_eq!(descriptions.len(), n);
    }
}
