//! Dynamic tool registry.

use std::collections::HashMap;
use std::sync::Arc;

use crate::tool::{Tool, ToolSpec};

#[derive(Default, Clone)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register under `tool.spec().name`, returning any tool it replaced.
    pub fn register(&mut self, tool: Arc<dyn Tool>) -> Option<Arc<dyn Tool>> {
        self.tools.insert(tool.spec().name, tool)
    }

    pub fn remove(&mut self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.remove(name)
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }

    pub fn len(&self) -> usize {
        self.tools.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Specs sorted by name, so request bodies are stable (cache-friendly).
    pub fn specs(&self) -> Vec<ToolSpec> {
        let mut specs: Vec<ToolSpec> = self.tools.values().map(|t| t.spec()).collect();
        specs.sort_by(|a, b| a.name.cmp(&b.name));
        specs
    }

    /// New registry with only the named tools; unknown names are skipped.
    pub fn subset(&self, names: &[String]) -> ToolRegistry {
        let tools = names
            .iter()
            .filter_map(|n| self.tools.get(n).map(|t| (n.clone(), t.clone())))
            .collect();
        ToolRegistry { tools }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::{ToolContext, ToolError};
    use async_trait::async_trait;
    use serde_json::{Value, json};

    struct Named(&'static str);

    #[async_trait]
    impl Tool for Named {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: self.0.into(),
                description: String::new(),
                input_schema: json!({"type":"object"}),
            }
        }
        async fn execute(&self, _: Value, _: &ToolContext) -> Result<String, ToolError> {
            Ok(String::new())
        }
    }

    fn registry(names: &[&'static str]) -> ToolRegistry {
        let mut r = ToolRegistry::new();
        for n in names {
            r.register(Arc::new(Named(n)));
        }
        r
    }

    fn names(r: &ToolRegistry) -> Vec<String> {
        r.specs().into_iter().map(|s| s.name).collect()
    }

    #[test]
    fn specs_are_sorted_regardless_of_insertion_order() {
        let r = registry(&["zeta", "alpha", "mid"]);
        assert_eq!(names(&r), ["alpha", "mid", "zeta"]);
    }

    #[test]
    fn subset_keeps_only_known_requested_tools() {
        let r = registry(&["read", "edit", "bash"]);
        let sub = r.subset(&["bash".into(), "read".into(), "nope".into()]);
        assert_eq!(names(&sub), ["bash", "read"]);
        assert!(sub.get("edit").is_none());
        // Original untouched.
        assert_eq!(r.len(), 3);
    }

    #[test]
    fn register_replaces_by_name() {
        let mut r = registry(&["a"]);
        assert!(r.register(Arc::new(Named("a"))).is_some());
        assert_eq!(r.len(), 1);
    }
}
