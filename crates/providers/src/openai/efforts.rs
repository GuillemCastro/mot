//! Which `reasoning.effort` values each OpenAI model accepts.
//!
//! The API answers an unsupported value with a 400, so requests only carry
//! values from this table. Models that are not listed get no `reasoning`
//! field at all.

use mot_core::ThinkingLevel;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Effort {
    None,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl Effort {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }
}

use Effort::{High, Low, Max, Medium, None as NoEffort, XHigh};

const NONE_TO_XHIGH: &[Effort] = &[NoEffort, Low, Medium, High, XHigh];
const NONE_TO_MAX: &[Effort] = &[NoEffort, Low, Medium, High, XHigh, Max];
const LOW_TO_MAX: &[Effort] = &[Low, Medium, High, XHigh, Max];
const PRO: &[Effort] = &[Medium, High, XHigh];

/// Model id prefixes, matched on a `-` boundary so dated snapshots
/// (`gpt-5.5-2026-04-23`) follow their family. The longest match wins, which
/// lets `gpt-5.5-pro` override `gpt-5.5`.
const TABLE: &[(&str, &[Effort])] = &[
    ("gpt-5.2", NONE_TO_XHIGH),
    ("gpt-5.4", NONE_TO_XHIGH),
    ("gpt-5.5", NONE_TO_XHIGH),
    ("gpt-5.2-pro", PRO),
    ("gpt-5.4-pro", PRO),
    ("gpt-5.5-pro", PRO),
    ("gpt-5.6", NONE_TO_MAX),
    ("gpt-6-sol", NONE_TO_MAX),
    ("gpt-6-luna", NONE_TO_MAX),
    ("gpt-6.1-terra", NONE_TO_MAX),
    ("gpt-6-astra", LOW_TO_MAX),
    ("gpt-6.1-sol", LOW_TO_MAX),
    ("gpt-6.2-astra", LOW_TO_MAX),
    ("gpt-6.2-sol", LOW_TO_MAX),
    ("gpt-6.3-astra", LOW_TO_MAX),
];

fn accepted(model: &str) -> Option<&'static [Effort]> {
    TABLE
        .iter()
        .filter(|(prefix, _)| {
            model
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('-'))
        })
        .max_by_key(|(prefix, _)| prefix.len())
        .map(|(_, efforts)| *efforts)
}

/// The effort to request for `level` on `model`, or `None` when the model is
/// not in the table.
///
/// `Off` is `none` where the model accepts it, otherwise its lowest effort.
/// A level above the model's ceiling clamps down to it, and one below its
/// floor (`low` on a Pro model) rises to it.
pub(super) fn effort_for(model: &str, level: ThinkingLevel) -> Option<Effort> {
    let accepted = accepted(model)?;
    let wanted = match level {
        ThinkingLevel::Off => NoEffort,
        ThinkingLevel::Low => Low,
        ThinkingLevel::Medium => Medium,
        ThinkingLevel::High => High,
        ThinkingLevel::XHigh => XHigh,
        ThinkingLevel::Max => Max,
    };
    accepted
        .iter()
        .rev()
        .find(|e| **e <= wanted)
        .or(accepted.first())
        .copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ThinkingLevel as T;

    fn effort(model: &str, level: ThinkingLevel) -> Option<&'static str> {
        effort_for(model, level).map(Effort::as_str)
    }

    #[test]
    fn off_is_none_where_accepted_and_the_lowest_effort_elsewhere() {
        assert_eq!(effort("gpt-5.5", T::Off), Some("none"));
        assert_eq!(effort("gpt-6-luna", T::Off), Some("none"));
        assert_eq!(effort("gpt-6.2-sol", T::Off), Some("low"));
        assert_eq!(effort("gpt-6.3-astra", T::Off), Some("low"));
        assert_eq!(effort("gpt-5.5-pro", T::Off), Some("medium"));
    }

    #[test]
    fn levels_above_the_ceiling_clamp_down() {
        assert_eq!(effort("gpt-5.5", T::Max), Some("xhigh"));
        assert_eq!(effort("gpt-5.4-mini", T::Max), Some("xhigh"));
        assert_eq!(effort("gpt-5.5-pro", T::Max), Some("xhigh"));
        assert_eq!(effort("gpt-6.2-sol", T::Max), Some("max"));
        assert_eq!(effort("gpt-6-luna", T::XHigh), Some("xhigh"));
    }

    #[test]
    fn levels_below_the_floor_rise_to_it() {
        assert_eq!(effort("gpt-5.5-pro", T::Low), Some("medium"));
    }

    #[test]
    fn middle_levels_map_directly() {
        for (level, want) in [(T::Low, "low"), (T::Medium, "medium"), (T::High, "high")] {
            assert_eq!(effort("gpt-6.2-sol", level), Some(want));
            assert_eq!(effort("gpt-5.5", level), Some(want));
        }
    }

    #[test]
    fn the_longest_prefix_wins_and_snapshots_follow_their_family() {
        assert_eq!(effort("gpt-5.5-pro-2026-04-23", T::Low), Some("medium"));
        assert_eq!(effort("gpt-5.5-2026-04-23", T::Off), Some("none"));
        assert_eq!(effort("gpt-6.1-sol-healthcare", T::Off), Some("low"));
    }

    #[test]
    fn unknown_models_get_no_effort() {
        assert_eq!(effort("gpt-4.1", T::High), None);
        assert_eq!(effort("o3", T::High), None);
        // A prefix only matches on a boundary.
        assert_eq!(effort("gpt-6-solar", T::High), None);
        assert_eq!(effort("gpt-5.50", T::High), None);
        assert_eq!(effort("", T::High), None);
    }
}
