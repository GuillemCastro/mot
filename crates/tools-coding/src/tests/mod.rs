//! Behavior tests for the tools, driven through the public `Tool` interface.

#[cfg(unix)]
mod bash;
#[cfg(windows)]
mod bash_windows;
mod edit;
mod glob;
mod grep;
mod read;
mod write;

use std::sync::Arc;

use mot_core::{OutputSink, Tool, ToolContext, ToolError, ToolRegistry};
use serde_json::Value;

use crate::{CodingConfig, register_coding_tools};

pub(crate) fn cfg() -> Arc<CodingConfig> {
    Arc::new(CodingConfig::default())
}

/// Run one call and build its result as the agent loop does, without a limit.
pub(crate) async fn run(
    tool: &dyn Tool,
    ctx: &ToolContext,
    input: Value,
) -> Result<String, ToolError> {
    let ctx = ToolContext {
        output: OutputSink::new(usize::MAX, "test", None),
        ..ctx.clone()
    };
    match tool.execute(input, &ctx).await {
        Ok(text) => Ok(ctx.output.finish(&text).await),
        Err(ToolError::Failed(text)) => Err(ToolError::Failed(ctx.output.finish(&text).await)),
        Err(e) => Err(e),
    }
}

/// Error text of a failed call; panics if the call succeeded.
pub(crate) fn err_text(r: Result<String, ToolError>) -> String {
    match r {
        Err(e) => e.to_string(),
        Ok(out) => panic!("expected an error, got Ok({out:?})"),
    }
}

#[test]
fn register_coding_tools_registers_exactly_the_six_builtin_names() {
    let mut registry = ToolRegistry::new();
    register_coding_tools(&mut registry);
    let names: Vec<String> = registry.specs().into_iter().map(|s| s.name).collect();
    assert_eq!(names, ["bash", "edit", "glob", "grep", "read", "write"]);
    // Every spec must be a usable JSON-schema object.
    for spec in registry.specs() {
        assert_eq!(spec.input_schema["type"], "object", "{}", spec.name);
        assert!(!spec.description.is_empty());
    }
}
