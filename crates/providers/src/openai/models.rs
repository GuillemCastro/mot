//! Model listing for custom `base_url` endpoints: `GET {base_url}/models`.
//!
//! The list is authoritative and unfiltered: whatever the server serves can be
//! picked. Limits are read when a server happens to report them, then config
//! overrides win.

use std::collections::BTreeMap;

use mot_core::{ModelInfo, ProviderError};
use serde::Deserialize;

/// Limits configured for one model (`[providers.<name>.models."<id>"]`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModelOverride {
    pub context_window: Option<u32>,
    pub max_output_tokens: Option<u32>,
}

#[derive(Deserialize)]
struct List {
    #[serde(default)]
    data: Vec<Entry>,
}

/// One entry. Only `id` is standard. The rest are extensions some servers add.
#[derive(Deserialize)]
struct Entry {
    id: String,
    /// OpenRouter.
    name: Option<String>,
    /// OpenRouter, Together, DeepInfra.
    context_length: Option<u64>,
    /// Groq, some proxies.
    context_window: Option<u64>,
    /// vLLM.
    max_model_len: Option<u64>,
    /// LM Studio (`/api/v0/models` shape, also seen on proxies).
    max_context_length: Option<u64>,
    /// Groq, some proxies.
    max_completion_tokens: Option<u64>,
    max_output_tokens: Option<u64>,
    /// OpenRouter.
    top_provider: Option<TopProvider>,
}

#[derive(Deserialize)]
struct TopProvider {
    context_length: Option<u64>,
    max_completion_tokens: Option<u64>,
}

/// Positive values that fit, else unknown.
fn limit(v: Option<u64>) -> Option<u32> {
    v.filter(|n| *n > 0).and_then(|n| u32::try_from(n).ok())
}

/// Parse a `/models` body into models of `provider`, in the server's order.
pub(super) fn parse(body: &str, provider: &str) -> Result<Vec<ModelInfo>, ProviderError> {
    let list: List = serde_json::from_str(body)
        .map_err(|e| ProviderError::Protocol(format!("invalid model list: {e}")))?;
    Ok(list
        .data
        .into_iter()
        .filter(|e| !e.id.is_empty())
        .map(|e| {
            let top = e.top_provider.as_ref();
            ModelInfo {
                display_name: e
                    .name
                    .filter(|n| !n.is_empty())
                    .unwrap_or_else(|| e.id.clone()),
                context_window: limit(e.context_length)
                    .or(limit(e.context_window))
                    .or(limit(e.max_model_len))
                    .or(limit(e.max_context_length))
                    .or(limit(top.and_then(|t| t.context_length))),
                max_output_tokens: limit(e.max_completion_tokens)
                    .or(limit(e.max_output_tokens))
                    .or(limit(top.and_then(|t| t.max_completion_tokens))),
                id: e.id,
                provider: provider.to_string(),
            }
        })
        .collect())
}

/// Apply `overrides` to `models`, then append configured models the server
/// did not list, in config order.
pub(super) fn merge(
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

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(models: &[ModelInfo]) -> Vec<&str> {
        models.iter().map(|m| m.id.as_str()).collect()
    }

    #[test]
    fn ollama_lists_bare_ids_without_limits() {
        let body = r#"{"object":"list","data":[
            {"id":"llama3.1:latest","object":"model","created":1,"owned_by":"library"},
            {"id":"qwen3:8b","object":"model","created":1,"owned_by":"library"}]}"#;
        let models = parse(body, "ollama").unwrap();
        assert_eq!(ids(&models), ["llama3.1:latest", "qwen3:8b"]);
        assert_eq!(models[0].display_name, "llama3.1:latest");
        assert_eq!(models[0].provider, "ollama");
        assert_eq!(models[0].context_window, None);
        assert_eq!(models[0].max_output_tokens, None);
    }

    #[test]
    fn openrouter_names_and_limits_are_read() {
        let body = r#"{"data":[{"id":"anthropic/claude-sonnet-4","name":"Anthropic: Claude Sonnet 4",
            "context_length":200000,"top_provider":{"context_length":200000,"max_completion_tokens":64000}}]}"#;
        let m = &parse(body, "openrouter").unwrap()[0];
        assert_eq!(m.id, "anthropic/claude-sonnet-4");
        assert_eq!(m.display_name, "Anthropic: Claude Sonnet 4");
        assert_eq!(m.context_window, Some(200_000));
        assert_eq!(m.max_output_tokens, Some(64_000));
    }

    #[test]
    fn vllm_and_groq_limit_fields_are_read() {
        let body = r#"{"data":[
            {"id":"meta-llama/Llama-3.1-8B","max_model_len":131072},
            {"id":"llama-3.3-70b","context_window":131072,"max_completion_tokens":32768},
            {"id":"weird","context_length":0,"max_output_tokens":99999999999}]}"#;
        let models = parse(body, "p").unwrap();
        assert_eq!(models[0].context_window, Some(131_072));
        assert_eq!(models[1].max_output_tokens, Some(32_768));
        assert_eq!(models[2].context_window, None, "zero is unknown");
        assert_eq!(models[2].max_output_tokens, None, "out of range is unknown");
    }

    #[test]
    fn a_body_that_is_not_a_model_list_is_an_error() {
        assert!(parse("<html>", "p").is_err());
        assert!(parse("{}", "p").unwrap().is_empty());
    }

    #[test]
    fn overrides_win_and_configured_models_are_appended() {
        let listed = parse(
            r#"{"data":[{"id":"a","context_length":1000,"max_completion_tokens":10},{"id":"b"}]}"#,
            "p",
        )
        .unwrap();
        let overrides = BTreeMap::from([
            (
                "a".to_string(),
                ModelOverride {
                    context_window: Some(2000),
                    max_output_tokens: None,
                },
            ),
            (
                "z".to_string(),
                ModelOverride {
                    context_window: Some(5),
                    max_output_tokens: Some(1),
                },
            ),
        ]);
        let models = merge(listed, &overrides, "p");
        assert_eq!(ids(&models), ["a", "b", "z"]);
        assert_eq!(models[0].context_window, Some(2000), "override wins");
        assert_eq!(
            models[0].max_output_tokens,
            Some(10),
            "unset keeps the server's"
        );
        assert_eq!(models[2].context_window, Some(5));
        assert_eq!(models[2].provider, "p");
    }
}
