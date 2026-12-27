//! The tool set the agent runs with: coding tools plus the web tools.

use std::path::PathBuf;
use std::sync::Arc;

use mot_core::{Provider, ToolRegistry};
use mot_tools_coding::{CodingConfig, register_coding_tools_with};
use mot_tools_web::register_web_tools;

use crate::config::data_dir;

/// Where the agent loop saves tool output that is too long for the model.
pub fn spill_dir() -> Option<PathBuf> {
    data_dir().map(|d| d.join("spill"))
}

/// Coding tools plus the web tools. The web tools delegate to `web`, which picks
/// the provider and model per request (see `crate::web`).
pub fn build_registry(web: Arc<dyn Provider>, read_roots: Vec<PathBuf>) -> ToolRegistry {
    let mut registry = ToolRegistry::new();
    // `read` and `grep` may open saved tool output.
    let mut read_roots = read_roots;
    read_roots.extend(spill_dir());
    register_coding_tools_with(
        &mut registry,
        CodingConfig {
            read_roots,
            ..CodingConfig::default()
        },
    );
    // The model argument is ignored: `WebSearch` chooses one per provider.
    register_web_tools(&mut registry, vec![(web, String::new())]);
    registry
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::ProviderRegistry;
    use crate::web::WebSearch;
    use mot_core::ModelRef;
    use mot_providers::{CredentialStore, MemoryBackend};

    fn providers() -> Arc<dyn Provider> {
        let store = CredentialStore::with_backend(Arc::new(MemoryBackend::default()));
        let work = crate::config::ProviderConfig {
            kind: crate::config::Kind::Anthropic,
            base_url: None,
            api_key_env: None,
            web_search_model: None,
            web_search: None,
            wire_api: None,
            auth: None,
            models: Default::default(),
        };
        let registry =
            Arc::new(ProviderRegistry::new([("work".to_string(), work)].into(), store).unwrap());
        let (_tx, rx) = tokio::sync::watch::channel(ModelRef::new("work", "m"));
        Arc::new(WebSearch::new(registry, rx))
    }

    #[test]
    fn the_registry_has_coding_and_web_tools() {
        let registry = build_registry(providers(), Vec::new());
        let names: Vec<String> = registry.specs().into_iter().map(|s| s.name).collect();
        assert_eq!(
            names,
            [
                "bash",
                "edit",
                "glob",
                "grep",
                "read",
                "web_fetch",
                "web_search",
                "write"
            ]
        );
    }
}
