use super::*;
use crate::test_http;

fn overrides() -> BTreeMap<String, ModelOverride> {
    BTreeMap::from([(
        "pinned".to_string(),
        ModelOverride {
            context_window: Some(8192),
            max_output_tokens: None,
        },
    )])
}

#[tokio::test]
async fn a_custom_endpoint_lists_what_its_server_serves() {
    let body = r#"{"data":[{"id":"llama3.1","context_length":4096},{"id":"pinned"}]}"#;
    let (base, server) = test_http::serve(vec![("200 OK", body.to_string())]).await;
    let p = OpenAiProvider::named(
        "local",
        crate::CredentialStore::with_backend(std::sync::Arc::new(crate::MemoryBackend::default())),
    )
    .with_base_url(format!("{base}/v1"))
    .with_model_overrides(overrides())
    .without_auth();
    let models = p.list_models().await.unwrap();
    let ids: Vec<_> = models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["llama3.1", "pinned"]);
    assert_eq!(models[0].context_window, Some(4096));
    assert_eq!(models[0].provider, "local");
    assert_eq!(models[1].context_window, Some(8192));
    let seen = server.await.unwrap();
    assert_eq!(seen[0].method, "GET");
    assert_eq!(seen[0].path, "/v1/models");
    assert_eq!(seen[0].header("authorization"), None);
}

#[tokio::test]
async fn the_key_is_sent_when_the_server_needs_one() {
    let (base, server) = test_http::serve(vec![("200 OK", r#"{"data":[]}"#.into())]).await;
    let p = OpenAiProvider::new("sk-or").with_base_url(base);
    assert!(p.fetch_models().await.unwrap().is_empty());
    assert_eq!(
        server.await.unwrap()[0].header("authorization"),
        Some("Bearer sk-or")
    );
}

#[tokio::test]
async fn a_failing_server_still_lists_configured_models() {
    let (base, _server) = test_http::serve(vec![("503 Service Unavailable", "{}".into())]).await;
    let p = OpenAiProvider::new("k")
        .with_base_url(base)
        .with_model_overrides(overrides());
    assert!(matches!(
        p.fetch_models().await,
        Err(ProviderError::Retryable { .. })
    ));
    let models = p.list_models().await.unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].id, "pinned");
}

#[tokio::test]
async fn the_official_endpoint_never_asks_the_server() {
    let p = OpenAiProvider::new("k");
    assert!(!p.discovers_models());
    let models = p.list_models().await.unwrap();
    assert!(!models.is_empty());
    assert_eq!(models, p.builtin_models());
}
