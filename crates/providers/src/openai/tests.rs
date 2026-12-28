use super::*;
use crate::test_http;
use crate::{MemoryBackend, StoredCredential};
use futures_util::StreamExt;
use mot_core::{ContentBlock, Message, Role, StopReason, StreamChunk, ThinkingLevel};
use std::sync::Arc;

fn store() -> CredentialStore {
    CredentialStore::with_backend(Arc::new(MemoryBackend::default()))
}

fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    move |k| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
    }
}

fn key(state: &AuthState) -> Option<&str> {
    match state {
        AuthState::Key(k) => Some(k),
        AuthState::ChatGpt(_) | AuthState::Missing(_) => None,
    }
}

fn vars() -> Vec<String> {
    credentials::env_vars("openai")
}

#[test]
fn the_environment_wins_over_the_keyring() {
    let store = store();
    store
        .set(
            "openai",
            &StoredCredential::ApiKey {
                key: "stored".into(),
            },
        )
        .unwrap();
    let from_env = resolve_with(
        "openai",
        &vars(),
        &env(&[("OPENAI_API_KEY", " sk-env ")]),
        &store,
    );
    assert_eq!(key(&from_env), Some("sk-env"));
    let from_store = resolve_with("openai", &vars(), &env(&[]), &store);
    assert_eq!(key(&from_store), Some("stored"));
}

#[test]
fn named_instances_use_their_own_keyring_entry_and_variable() {
    let store = store();
    store
        .set("openai", &StoredCredential::ApiKey { key: "main".into() })
        .unwrap();
    let vars = credentials::env_vars("my.router");
    assert_eq!(vars, ["MY_ROUTER_API_KEY"]);
    let other = resolve_with("my.router", &vars, &env(&[("OPENAI_API_KEY", "x")]), &store);
    assert_eq!(key(&other), None);
    let set = resolve_with(
        "my.router",
        &vars,
        &env(&[("MY_ROUTER_API_KEY", "k")]),
        &store,
    );
    assert_eq!(key(&set), Some("k"));
}

#[test]
fn a_missing_key_says_how_to_sign_in() {
    let AuthState::Missing(text) = resolve_with("openai", &vars(), &env(&[]), &store()) else {
        panic!("expected a missing key");
    };
    assert!(text.contains("mot login openai"), "{text}");
    assert!(text.contains("OPENAI_API_KEY"), "{text}");
}

#[tokio::test]
async fn without_a_key_requests_fail_with_an_auth_error() {
    let p = OpenAiProvider::with_state("openai".into(), AuthState::Missing("sign in".into()), None);
    assert_eq!(p.auth_problem().await.as_deref(), Some("sign in"));
    let err = p.stream(chat("gpt-6.2-sol", &[])).await.err().unwrap();
    assert!(matches!(err, ProviderError::Auth(m) if m == "sign in"));
}

#[tokio::test]
async fn keyless_providers_need_no_credentials() {
    let p = OpenAiProvider::with_state("local".into(), AuthState::Missing("sign in".into()), None)
        .without_auth();
    assert_eq!(p.auth_problem().await, None);
    assert_eq!(p.api_key().unwrap(), None);
}

#[tokio::test]
async fn reloading_picks_up_a_login_made_while_running() {
    let store = store();
    let p = OpenAiProvider::with_state(
        "keyring-only".into(),
        AuthState::Missing("sign in".into()),
        Some(store.clone()),
    );
    // No such variable in any environment.
    let p = p.with_env_vars(vec!["MOT_TEST_NO_SUCH_KEY".into()]);
    assert!(p.auth_problem().await.is_some());
    store
        .set(
            "keyring-only",
            &StoredCredential::ApiKey { key: "late".into() },
        )
        .unwrap();
    p.reload_credentials().await;
    assert_eq!(p.auth_problem().await, None);
    assert_eq!(p.api_key().unwrap().as_deref(), Some("late"));
}

#[test]
fn only_the_official_root_is_native_and_it_picks_the_default_wire() {
    let official = OpenAiProvider::new("k");
    assert!(official.native());
    assert_eq!(official.wire_api(), WireApi::Responses);
    let same = OpenAiProvider::new("k").with_base_url("https://api.openai.com/v1/");
    assert!(same.native());
    let custom = OpenAiProvider::new("k").with_base_url("http://localhost:11434/v1");
    assert!(!custom.native());
    assert_eq!(custom.wire_api(), WireApi::Chat);
    assert_eq!(
        custom.with_wire_api(WireApi::Responses).wire_api(),
        WireApi::Responses
    );
}

#[test]
fn builtin_models_carry_limits_and_skip_unlisted_ones() {
    let official = OpenAiProvider::new("k").builtin_models();
    assert!(official.iter().all(|m| m.provider == "openai"));
    let sol = official.iter().find(|m| m.id == "gpt-6.2-sol").unwrap();
    assert_eq!(sol.display_name, "GPT-6.2 Sol");
    assert_eq!(sol.context_window, Some(1_050_000));
    assert_eq!(sol.max_output_tokens, Some(128_000));
    assert!(
        official.iter().all(|m| !m.id.ends_with("-healthcare")),
        "restricted variants are not listed"
    );
    // Newest first, so the picker leads with current models.
    assert_eq!(official[0].id, "gpt-6.3-astra");
}

#[test]
fn a_custom_endpoint_lists_no_builtin_models() {
    let custom = OpenAiProvider::new("k").with_base_url("http://localhost:1/v1");
    assert!(custom.builtin_models().is_empty());
}

fn chat<'a>(model: &'a str, messages: &'a [Message]) -> ChatRequest<'a> {
    ChatRequest {
        model,
        system: None,
        messages,
        tools: &[],
        max_tokens: None,
        thinking: ThinkingLevel::High,
        session_id: Some("s1"),
    }
}

fn hello() -> Vec<Message> {
    vec![Message {
        role: Role::User,
        content: vec![ContentBlock::Text { text: "hi".into() }],
    }]
}

const REPLY: &str = concat!(
    "event: response.output_text.delta\n",
    "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"Hello\"}\n\n",
    "event: response.completed\n",
    "data: {\"type\":\"response.completed\",\"response\":{\"usage\":",
    "{\"input_tokens\":10,\"output_tokens\":2,\"input_tokens_details\":{\"cached_tokens\":4}}}}\n\n",
);

#[tokio::test]
async fn streams_a_response_from_a_custom_responses_endpoint() {
    let (base, server) = test_http::serve(vec![("200 OK", REPLY.to_string())]).await;
    let p = OpenAiProvider::new("sk-test")
        .with_base_url(format!("{base}/v1"))
        .with_wire_api(WireApi::Responses);
    let messages = hello();
    let chunks: Vec<_> = p
        .stream(chat("some-model", &messages))
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(chunks.len(), 3);
    assert!(matches!(&chunks[0], StreamChunk::TextDelta(t) if t == "Hello"));
    assert!(
        matches!(&chunks[1], StreamChunk::Usage(u) if u.input_tokens == 6 && u.cache_read_tokens == 4)
    );
    assert!(matches!(
        &chunks[2],
        StreamChunk::StopReason(StopReason::EndTurn)
    ));

    let seen = server.await.unwrap();
    assert_eq!(seen[0].method, "POST");
    assert_eq!(seen[0].path, "/v1/responses");
    assert_eq!(seen[0].header("authorization"), Some("Bearer sk-test"));
    assert_eq!(seen[0].header("accept"), Some("text/event-stream"));
    let body: serde_json::Value = serde_json::from_str(&seen[0].body).unwrap();
    assert_eq!(body["model"], "some-model");
    assert_eq!(body["stream"], true);
    assert!(body.get("prompt_cache_key").is_none(), "custom endpoint");
}

#[tokio::test]
async fn keyless_requests_carry_no_authorization() {
    let (base, server) = test_http::serve(vec![("200 OK", REPLY.to_string())]).await;
    let p = OpenAiProvider::new("unused")
        .with_base_url(base)
        .with_wire_api(WireApi::Responses)
        .without_auth();
    let messages = hello();
    let stream = p.stream(chat("m", &messages)).await.unwrap();
    stream.collect::<Vec<_>>().await;
    let seen = server.await.unwrap();
    assert_eq!(seen[0].path, "/responses");
    assert_eq!(seen[0].header("authorization"), None);
}

#[tokio::test]
async fn api_errors_carry_the_servers_message() {
    let body = r#"{"error":{"message":"Unsupported value: 'max'.","type":"invalid_request_error","param":"reasoning.effort","code":"unsupported_value"}}"#;
    let (base, _server) = test_http::serve(vec![("400 Bad Request", body.to_string())]).await;
    let p = OpenAiProvider::new("k")
        .with_base_url(base)
        .with_wire_api(WireApi::Responses);
    let messages = hello();
    let err = p.stream(chat("m", &messages)).await.err().unwrap();
    match err {
        ProviderError::Api { status, message } => {
            assert_eq!(status, 400);
            assert_eq!(message, "invalid_request_error: Unsupported value: 'max'.");
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[tokio::test]
async fn a_custom_endpoint_streams_over_chat_completions() {
    let reply = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Hm.\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],",
        "\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\n",
        "data: [DONE]\n\n",
    );
    let (base, server) = test_http::serve(vec![("200 OK", reply.to_string())]).await;
    let p = OpenAiProvider::new("unused")
        .with_base_url(format!("{base}/v1"))
        .without_auth();
    let messages = hello();
    let chunks: Vec<_> = p
        .stream(chat("llama3.1", &messages))
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<_, _>>()
        .unwrap();
    assert!(matches!(&chunks[0], StreamChunk::ThinkingDelta(t) if t == "Hm."));
    assert!(matches!(&chunks[1], StreamChunk::TextDelta(t) if t == "Hello"));
    assert!(matches!(&chunks[2], StreamChunk::Usage(u) if u.input_tokens == 10));
    assert!(matches!(
        &chunks[3],
        StreamChunk::StopReason(StopReason::EndTurn)
    ));

    let seen = server.await.unwrap();
    assert_eq!(seen[0].path, "/v1/chat/completions");
    assert_eq!(seen[0].header("authorization"), None);
    let body: serde_json::Value = serde_json::from_str(&seen[0].body).unwrap();
    assert_eq!(body["model"], "llama3.1");
    assert_eq!(body["messages"][0]["role"], "user");
    assert!(body.get("reasoning_effort").is_none(), "custom endpoint");
}
