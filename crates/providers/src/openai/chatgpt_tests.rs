use super::*;
use crate::test_http;
use crate::{MemoryBackend, StoredCredential};
use futures_util::StreamExt;
use mot_core::{ContentBlock, Message, Role, ThinkingLevel};
use std::sync::Arc;

const DONE: &str = concat!(
    "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",",
    "\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n"
);

fn signed_in(expires_at: i64) -> CredentialStore {
    let store = CredentialStore::with_backend(Arc::new(MemoryBackend::default()));
    store
        .set(
            "chatgpt",
            &StoredCredential::OAuth {
                access_token: chatgpt::test_jwt("acc-1", expires_at),
                refresh_token: Some("r1".into()),
                expires_at: Some(expires_at),
            },
        )
        .unwrap();
    store
}

async fn ask(p: &OpenAiProvider) {
    let messages = [Message {
        role: Role::User,
        content: vec![ContentBlock::Text { text: "hi".into() }],
    }];
    let request = ChatRequest {
        model: "gpt-6.2-sol",
        system: Some("Be brief."),
        messages: &messages,
        tools: &[],
        max_tokens: Some(100),
        thinking: ThinkingLevel::Off,
        session_id: Some("sess-9"),
    };
    let chunks: Vec<_> = p.stream(request).await.unwrap().collect().await;
    assert!(chunks.iter().all(Result::is_ok), "{chunks:?}");
}

#[tokio::test]
async fn chatgpt_search_uses_streamed_answer_when_completion_has_no_output() {
    let reply = concat!(
        "data: {\"type\":\"response.output_item.done\",\"item\":",
        "{\"type\":\"web_search_call\",\"action\":{\"sources\":[{\"url\":\"https://example.test/\"}]}}}\n\n",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"The \"}\n\n",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"answer\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"output\":[]}}\n\n"
    );
    let (base, server) = test_http::serve(vec![("200 OK", reply.into())]).await;
    let p = OpenAiProvider::named("chatgpt", signed_in(crate::oauth::now_secs() + 3600))
        .with_chatgpt_endpoints(format!("{base}/codex"), format!("{base}/token"));
    let answer = p.web_search("gpt-6-luna", "test query").await.unwrap();
    assert!(answer.starts_with("The answer\n\nSources:"));
    let seen = &server.await.unwrap()[0];
    assert_eq!(seen.path, "/codex/responses");
    assert_eq!(seen.header("chatgpt-account-id"), Some("acc-1"));
    let body: serde_json::Value = serde_json::from_str(&seen.body).unwrap();
    assert_eq!(body["input"][0]["content"][0]["text"], "test query");
    assert_eq!(body["store"], false);
}

#[tokio::test]
async fn chatgpt_fetch_requires_a_completed_open_for_the_requested_url() {
    let requested = "https://example.test/article";
    let reply = |opened| {
        format!(
            "data: {}\n\ndata: {}\n\ndata: {}\n\n",
            serde_json::json!({"type":"response.output_item.done","item":{
                "type":"web_search_call","status":"completed",
                "action":{"type":"open_page","url":opened}
            }}),
            serde_json::json!({"type":"response.output_text.delta","delta":"Page content"}),
            serde_json::json!({"type":"response.completed","response":{}}),
        )
    };
    let (base, server) = test_http::serve(vec![
        ("200 OK", reply(requested)),
        ("200 OK", reply("https://example.test/other")),
    ])
    .await;
    let provider = OpenAiProvider::named("chatgpt", signed_in(crate::oauth::now_secs() + 3600))
        .with_chatgpt_endpoints(format!("{base}/codex"), format!("{base}/token"));
    assert!(provider.supports_web_fetch());
    assert!(
        provider
            .web_fetch("gpt-6-luna", "file:///tmp/test")
            .await
            .is_err()
    );
    let summary = provider.web_fetch("gpt-6-luna", requested).await.unwrap();
    assert!(summary.contains("Model-generated page summary"));
    assert!(summary.contains("Page content"));
    assert!(
        provider
            .web_fetch("gpt-6-luna", requested)
            .await
            .unwrap_err()
            .to_string()
            .contains("did not confirm opening the requested URL")
    );
    let seen = server.await.unwrap();
    assert_eq!(seen[0].path, "/codex/responses");
    let body: serde_json::Value = serde_json::from_str(&seen[0].body).unwrap();
    assert_eq!(body["input"][0]["content"][0]["text"], requested);
}
#[tokio::test]
async fn a_chatgpt_login_talks_to_the_backend_with_its_account() {
    let far = crate::oauth::now_secs() + 3600;
    let (base, server) = test_http::serve(vec![("200 OK", DONE.into())]).await;
    let p = OpenAiProvider::named("chatgpt", signed_in(far))
        .with_chatgpt_endpoints(format!("{base}/codex"), "http://127.0.0.1:9/t");
    assert!(p.is_chatgpt());
    assert_eq!(p.auth_problem().await, None);
    ask(&p).await;
    let seen = &server.await.unwrap()[0];
    assert_eq!(seen.path, "/codex/responses");
    assert_eq!(seen.header("chatgpt-account-id"), Some("acc-1"));
    assert_eq!(seen.header("originator"), Some("codex_cli_rs"));
    assert_eq!(seen.header("session_id"), Some("sess-9"));
    let body: serde_json::Value = serde_json::from_str(&seen.body).unwrap();
    assert_eq!(body["instructions"], "Be brief.");
    assert_eq!(body["prompt_cache_key"], "sess-9");
    assert!(body.get("max_output_tokens").is_none());
}

#[tokio::test]
async fn an_expiring_login_is_refreshed_and_persisted_first() {
    let soon = crate::oauth::now_secs() + 10;
    let later = crate::oauth::now_secs() + 7200;
    let new_access = chatgpt::test_jwt("acc-1", later);
    let (base, server) = test_http::serve(vec![
        (
            "200 OK",
            format!(r#"{{"access_token":"{new_access}","refresh_token":"r2","expires_in":7200}}"#),
        ),
        ("200 OK", DONE.into()),
    ])
    .await;
    let store = signed_in(soon);
    let p = OpenAiProvider::named("chatgpt", store.clone())
        .with_chatgpt_endpoints(format!("{base}/codex"), format!("{base}/token"));
    ask(&p).await;
    let seen = server.await.unwrap();
    assert_eq!(seen[0].form_value("refresh_token").as_deref(), Some("r1"));
    assert_eq!(
        seen[1].header("authorization"),
        Some(format!("Bearer {new_access}").as_str())
    );
    assert!(matches!(
        store.get("chatgpt").unwrap(),
        Some(StoredCredential::OAuth { refresh_token: Some(r), .. }) if r == "r2"
    ));
}

#[tokio::test]
async fn an_expired_login_that_cannot_renew_asks_to_sign_in_again() {
    let past = crate::oauth::now_secs() - 10;
    let p = OpenAiProvider::named("chatgpt", signed_in(past))
        .with_chatgpt_endpoints("http://127.0.0.1:9/codex", "http://127.0.0.1:9/t");
    let messages: [Message; 0] = [];
    let err = p
        .stream(ChatRequest {
            model: "m",
            system: None,
            messages: &messages,
            tools: &[],
            max_tokens: None,
            thinking: ThinkingLevel::Off,
            session_id: None,
        })
        .await
        .err()
        .unwrap();
    assert!(
        matches!(&err, ProviderError::Auth(m) if m.contains("mot login chatgpt")),
        "{err:?}"
    );
}

#[tokio::test]
async fn a_chatgpt_login_lists_its_accounts_models() {
    let far = crate::oauth::now_secs() + 3600;
    let body = r#"{"models":[{"slug":"gpt-6.2-sol","display_name":"Sol","visibility":"list","priority":1},
            {"slug":"codex-x","visibility":"list","priority":2,"context_window":1000}]}"#;
    let (base, server) = test_http::serve(vec![("200 OK", body.into())]).await;
    let p = OpenAiProvider::named("chatgpt", signed_in(far))
        .with_chatgpt_endpoints(format!("{base}/codex"), "http://127.0.0.1:9/t");
    assert!(p.discovers_models());
    let models = p.list_models().await.unwrap();
    let ids: Vec<_> = models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["gpt-6.2-sol", "codex-x"]);
    assert_eq!(models[0].display_name, "Sol");
    assert!(models[0].context_window.is_some(), "from the catalog");
    assert_eq!(models[1].context_window, Some(1000));
    let seen = &server.await.unwrap()[0];
    assert!(
        seen.path.starts_with("/codex/models?client_version="),
        "{}",
        seen.path
    );
    assert_eq!(seen.header("chatgpt-account-id"), Some("acc-1"));
}

#[tokio::test]
async fn a_failed_chatgpt_listing_falls_back_to_the_built_in_list() {
    let far = crate::oauth::now_secs() + 3600;
    let (base, _server) = test_http::serve(vec![("403 Forbidden", "{}".into())]).await;
    let p = OpenAiProvider::named("chatgpt", signed_in(far))
        .with_chatgpt_endpoints(format!("{base}/codex"), "http://127.0.0.1:9/t");
    assert!(p.fetch_models().await.is_err());
    let ids: Vec<String> = p
        .list_models()
        .await
        .unwrap()
        .into_iter()
        .map(|m| m.id)
        .collect();
    assert_eq!(ids, chatgpt::FALLBACK_MODELS);
}

#[test]
fn an_api_key_in_the_environment_wins_over_the_sign_in() {
    let state = resolve_with(
        "chatgpt",
        &credentials::env_vars("chatgpt"),
        &|k| (k == "CHATGPT_API_KEY").then(|| "sk".to_string()),
        &signed_in(0),
    );
    assert!(matches!(state, AuthState::Key(_)));
}
