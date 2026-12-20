//! Which `reasoning.effort` values each OpenAI model accepts.
//!
//! Known models use a catalog-supported effort. Uncatalogued models get the
//! requested value unchanged.

use mot_core::ThinkingLevel;

use super::catalog;
use crate::effort::{self, Effort};

pub(super) fn lookup(model: &str) -> Option<&'static catalog::Model> {
    effort::lookup(catalog::MODELS, model, |m| m.id)
}

pub(super) fn effort_for(model: &str, level: ThinkingLevel) -> Option<Effort> {
    let wanted = Effort::from(level);
    match lookup(model) {
        Some(model) => wanted.clamp_to(model.efforts),
        None => Some(wanted),
    }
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
    fn unknown_models_get_the_requested_effort() {
        for model in ["gpt-4.1", "o3", "gpt-6-solar", "gpt-5.50"] {
            assert!(lookup(model).is_none());
            assert_eq!(effort(model, T::Max), Some("max"));
            assert_eq!(effort(model, T::Off), Some("none"));
        }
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
