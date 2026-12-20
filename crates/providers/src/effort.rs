use mot_core::ThinkingLevel;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Effort {
    None,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl From<ThinkingLevel> for Effort {
    fn from(level: ThinkingLevel) -> Self {
        match level {
            ThinkingLevel::Off => Self::None,
            ThinkingLevel::Low => Self::Low,
            ThinkingLevel::Medium => Self::Medium,
            ThinkingLevel::High => Self::High,
            ThinkingLevel::XHigh => Self::XHigh,
            ThinkingLevel::Max => Self::Max,
        }
    }
}

impl Effort {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }

    /// Use the greatest supported effort no higher than requested, or the
    /// model's floor. Catalog efforts are sorted from lowest to highest.
    pub(crate) fn clamp_to(self, accepted: &[Self]) -> Option<Self> {
        accepted
            .iter()
            .rfind(|effort| **effort <= self)
            .or(accepted.first())
            .copied()
    }
}

/// The longest matching catalog ID, allowing suffixes on a hyphen boundary.
pub(crate) fn lookup<'a, M>(
    models: &'a [M],
    model: &str,
    id: impl Fn(&M) -> &str,
) -> Option<&'a M> {
    models
        .iter()
        .filter(|m| {
            model
                .strip_prefix(id(m))
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('-'))
        })
        .max_by_key(|m| id(m).len())
}
