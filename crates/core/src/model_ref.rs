//! A model together with the provider that serves it.

use std::fmt;
use std::str::FromStr;

/// `<provider>/<model>`: which named provider to ask, and the model id to send it.
///
/// Only the first `/` separates the two, because model ids may contain slashes
/// (`openrouter/anthropic/claude-sonnet-4` is provider `openrouter`, model
/// `anthropic/claude-sonnet-4`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ModelRef {
    pub provider: String,
    pub model: String,
}

impl ModelRef {
    pub fn new(provider: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ModelRefError {
    #[error("{0:?} has no provider. Use <provider>/<model>")]
    MissingProvider(String),
    #[error("{0:?} has no model after the provider. Use <provider>/<model>")]
    MissingModel(String),
}

impl FromStr for ModelRef {
    type Err = ModelRefError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim();
        match s.split_once('/') {
            None => Err(ModelRefError::MissingProvider(s.to_string())),
            Some(("", _)) => Err(ModelRefError::MissingProvider(s.to_string())),
            Some((_, "")) => Err(ModelRefError::MissingModel(s.to_string())),
            Some((provider, model)) => Ok(Self::new(provider, model)),
        }
    }
}

impl fmt::Display for ModelRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.provider, self.model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_displays_provider_slash_model() {
        let m: ModelRef = "anthropic/claude-x".parse().unwrap();
        assert_eq!(m, ModelRef::new("anthropic", "claude-x"));
        assert_eq!(m.to_string(), "anthropic/claude-x");
    }

    #[test]
    fn only_the_first_slash_separates() {
        let m: ModelRef = "openrouter/anthropic/claude-x".parse().unwrap();
        assert_eq!(m, ModelRef::new("openrouter", "anthropic/claude-x"));
        assert_eq!(m.to_string(), "openrouter/anthropic/claude-x");
    }

    #[test]
    fn surrounding_whitespace_is_ignored() {
        assert_eq!(
            " a/b ".parse::<ModelRef>().unwrap(),
            ModelRef::new("a", "b")
        );
    }

    #[test]
    fn a_bare_or_half_empty_id_is_rejected() {
        for bad in ["claude-x", "", "/claude-x"] {
            assert_eq!(
                bad.parse::<ModelRef>(),
                Err(ModelRefError::MissingProvider(bad.to_string())),
                "{bad:?}"
            );
        }
        assert_eq!(
            "anthropic/".parse::<ModelRef>(),
            Err(ModelRefError::MissingModel("anthropic/".to_string()))
        );
        let msg = "claude-x".parse::<ModelRef>().unwrap_err().to_string();
        assert!(msg.contains("has no provider") && msg.contains("<provider>/<model>"));
    }
}
