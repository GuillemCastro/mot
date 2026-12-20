//! `GET /v1/models` parsing and the built-in fallback list.

use mot_core::{ModelInfo, ProviderError};
use serde::Deserialize;

pub(super) const PROVIDER: &str = "anthropic";

#[derive(Deserialize)]
struct Page {
    data: Vec<WireModel>,
    #[serde(default)]
    has_more: bool,
    last_id: Option<String>,
}

#[derive(Deserialize)]
struct WireModel {
    id: String,
    display_name: Option<String>,
    max_input_tokens: Option<u32>,
    max_tokens: Option<u32>,
    /// `active`, `deprecated`, `retired`.
    lifecycle: Option<String>,
}

pub(super) struct ParsedPage {
    pub models: Vec<ModelInfo>,
    /// `after_id` for the next page, when there is one.
    pub next: Option<String>,
}

/// Parse one page, dropping retired models. API order (newest first) is kept.
pub(super) fn parse_page(body: &str) -> Result<ParsedPage, ProviderError> {
    let page: Page = serde_json::from_str(body)
        .map_err(|e| ProviderError::Protocol(format!("invalid models response: {e}")))?;
    let models = page
        .data
        .into_iter()
        .filter(|m| m.lifecycle.as_deref() != Some("retired"))
        .map(|m| ModelInfo {
            display_name: m
                .display_name
                .filter(|n| !n.is_empty())
                .unwrap_or_else(|| m.id.clone()),
            id: m.id,
            provider: PROVIDER.to_string(),
            context_window: m.max_input_tokens,
            max_output_tokens: m.max_tokens,
        })
        .collect();
    let next = if page.has_more { page.last_id } else { None };
    Ok(ParsedPage { models, next })
}

pub(super) fn fallback_models() -> Vec<ModelInfo> {
    super::catalog::MODELS
        .iter()
        .filter(|m| m.listed)
        .map(|m| ModelInfo {
            id: m.id.to_string(),
            display_name: m.name.to_string(),
            provider: PROVIDER.to_string(),
            context_window: Some(m.context),
            max_output_tokens: Some(m.max_output),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shape of the real response, trimmed.
    const PAGE: &str = r#"{
        "data": [
            {"type":"model","id":"claude-sonnet-5-5","display_name":"Claude Sonnet 5.5",
             "created_at":"2026-11-09T18:30:00Z","line":"sonnet","max_input_tokens":1000000,
             "max_tokens":128000,"lifecycle":"active","deprecated_at":null,"retires_at":null,
             "capabilities":{"batch":{"supported":true}}},
            {"type":"model","id":"claude-old-1","display_name":"Claude Old 1",
             "max_input_tokens":200000,"max_tokens":8192,"lifecycle":"retired"},
            {"type":"model","id":"claude-opus-4-5-20251101","display_name":"Claude Opus 4.5",
             "max_input_tokens":200000,"max_tokens":64000,"lifecycle":"deprecated"},
            {"type":"model","id":"claude-bare"}
        ],
        "has_more": false,
        "first_id": "claude-sonnet-5-5",
        "last_id": "claude-bare"
    }"#;

    #[test]
    fn maps_fields_and_filters_retired_models() {
        let page = parse_page(PAGE).unwrap();
        let ids: Vec<&str> = page.models.iter().map(|m| m.id.as_str()).collect();
        // Retired dropped, deprecated kept, API order preserved.
        assert_eq!(
            ids,
            [
                "claude-sonnet-5-5",
                "claude-opus-4-5-20251101",
                "claude-bare"
            ]
        );
        assert_eq!(
            page.models[0],
            ModelInfo {
                id: "claude-sonnet-5-5".into(),
                display_name: "Claude Sonnet 5.5".into(),
                provider: "anthropic".into(),
                context_window: Some(1_000_000),
                max_output_tokens: Some(128_000),
            }
        );
        assert_eq!(page.models[1].context_window, Some(200_000));
        assert_eq!(page.models[1].max_output_tokens, Some(64_000));
    }

    #[test]
    fn missing_optional_fields_degrade_gracefully() {
        let page = parse_page(PAGE).unwrap();
        let bare = &page.models[2];
        assert_eq!(bare.display_name, "claude-bare");
        assert_eq!((bare.context_window, bare.max_output_tokens), (None, None));
    }

    #[test]
    fn pagination_cursor_only_when_more_pages_exist() {
        assert_eq!(parse_page(PAGE).unwrap().next, None);
        let more = r#"{"data":[],"has_more":true,"last_id":"claude-x"}"#;
        assert_eq!(parse_page(more).unwrap().next.as_deref(), Some("claude-x"));
    }

    #[test]
    fn malformed_body_is_a_protocol_error() {
        assert!(matches!(
            parse_page("<html>gateway</html>"),
            Err(ProviderError::Protocol(_))
        ));
    }

    #[test]
    fn fallback_list_is_sane() {
        let models = fallback_models();
        assert!(!models.is_empty());
        let mut ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), models.len(), "duplicate ids");
        assert!(models.iter().all(|m| m.provider == "anthropic"
            && m.context_window.is_some()
            && m.max_output_tokens.is_some()));
    }
}
