//! Which `reasoning.effort` values each OpenAI model accepts.
//!
//! The API answers an unsupported value with a 400, so requests only carry
//! values from the generated catalog (`catalog.rs`). Models that are not in it
//! get no `reasoning` field at all.

use mot_core::ThinkingLevel;

use super::catalog;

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

/// The catalog entry for `model`. Ids match as prefixes on a `-` boundary, so
/// dated snapshots (`gpt-5.5-2026-04-23`) follow their family. The longest
/// match wins, which lets `gpt-5.5-pro` override `gpt-5.5`.
pub(super) fn lookup(model: &str) -> Option<&'static catalog::Model> {
    catalog::MODELS
        .iter()
        .filter(|m| {
            model
                .strip_prefix(m.id)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('-'))
        })
        .max_by_key(|m| m.id.len())
}

fn accepted(model: &str) -> Option<&'static [Effort]> {
    lookup(model)
        .map(|m| m.efforts)
        .filter(|efforts| !efforts.is_empty())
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

    #[test]
    fn the_catalog_is_well_formed() {
        let mut seen = std::collections::HashSet::new();
        for m in catalog::MODELS {
            assert!(seen.insert(m.id), "duplicate id {}", m.id);
            assert!(m.context > 0 && m.max_output > 0, "{} has no limits", m.id);
            assert!(
                m.efforts.windows(2).all(|w| w[0] < w[1]),
                "{} efforts are not strictly ascending",
                m.id
            );
        }
        assert!(catalog::MODELS.iter().any(|m| m.listed));
    }

    #[test]
    fn snapshots_and_unlisted_ids_resolve_to_their_catalog_entry() {
        let family = lookup("gpt-5.5").unwrap();
        let snapshot = lookup("gpt-5.5-2026-04-23").unwrap();
        assert_eq!(snapshot.id, family.id);
        assert_eq!(snapshot.context, family.context);
        // Unlisted models are still known when typed.
        let typed = lookup("gpt-6.2-sol-healthcare").unwrap();
        assert!(!typed.listed);
        assert_eq!(effort("gpt-6.2-sol-healthcare", T::Off), Some("low"));
        assert!(
            lookup("gpt-4.1").is_none(),
            "deprecated models are not catalogued"
        );
    }
}
