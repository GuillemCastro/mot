//! The `/model` picker.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use mot_core::{ModelInfo, ModelRef};

use crate::fuzzy::{self, Match};

pub struct ModelPicker {
    pub query: String,
    /// `None` while the list is loading.
    pub models: Option<Vec<ModelInfo>>,
    pub selected: usize,
    pub current: Option<ModelRef>,
    pub error: Option<String>,
}

impl ModelPicker {
    pub(super) fn new(current: Option<&ModelRef>, query: &str) -> Self {
        Self {
            query: query.to_string(),
            models: None,
            selected: 0,
            current: current.cloned(),
            error: None,
        }
    }

    /// Models matching the query, best first, as indices into `models`.
    pub fn matches(&self) -> Vec<(usize, Match)> {
        match &self.models {
            Some(models) => fuzzy::filter(&self.query, models, |m| {
                format!("{} {}", m.model_ref(), m.display_name)
            }),
            None => Vec::new(),
        }
    }

    pub fn selected_model(&self) -> Option<&ModelInfo> {
        let models = self.models.as_ref()?;
        let (idx, _) = self.matches().into_iter().nth(self.selected)?;
        models.get(idx)
    }

    pub(super) fn clamp(&mut self) {
        let n = self.matches().len();
        self.selected = self.selected.min(n.saturating_sub(1));
    }

    /// Move the selection or edit the query. `page` is the PageUp/PageDown step.
    pub(super) fn key(&mut self, key: KeyEvent, page: usize) {
        match key.code {
            KeyCode::Up => {
                let n = self.matches().len().max(1);
                self.selected = (self.selected + n - 1) % n;
            }
            KeyCode::Down => {
                let n = self.matches().len().max(1);
                self.selected = (self.selected + 1) % n;
            }
            KeyCode::PageUp => {
                self.selected = self.selected.saturating_sub(page);
            }
            KeyCode::PageDown => {
                self.selected += page;
                self.clamp();
            }
            KeyCode::Home => {
                self.selected = 0;
            }
            KeyCode::End => {
                self.selected = self.matches().len().saturating_sub(1);
            }
            KeyCode::Backspace => {
                self.query.pop();
                self.selected = 0;
            }
            KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.query.clear();
                self.selected = 0;
            }
            KeyCode::Char(c)
                if !key
                    .modifiers
                    .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
            {
                self.query.push(c);
                self.selected = 0;
            }
            _ => {}
        }
    }
}
