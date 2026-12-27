//! Model limits set in the config, applied over what a server reports.

use std::collections::BTreeMap;

use mot_core::ModelInfo;

/// Limits configured for one model (`[providers.<name>.models."<id>"]`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModelOverride {
    pub context_window: Option<u32>,
    pub max_output_tokens: Option<u32>,
}

/// Apply `overrides` to `models`, then append configured models the server
/// did not list, in config order.
pub(crate) fn merge(
    mut models: Vec<ModelInfo>,
    overrides: &BTreeMap<String, ModelOverride>,
    provider: &str,
) -> Vec<ModelInfo> {
    for m in &mut models {
        if let Some(o) = overrides.get(&m.id) {
            m.context_window = o.context_window.or(m.context_window);
            m.max_output_tokens = o.max_output_tokens.or(m.max_output_tokens);
        }
    }
    let extra: Vec<ModelInfo> = overrides
        .iter()
        .filter(|(id, _)| !models.iter().any(|m| &m.id == *id))
        .map(|(id, o)| ModelInfo {
            id: id.clone(),
            display_name: id.clone(),
            provider: provider.to_string(),
            context_window: o.context_window,
            max_output_tokens: o.max_output_tokens,
        })
        .collect();
    models.extend(extra);
    models
}
