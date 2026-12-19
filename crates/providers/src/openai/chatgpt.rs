//! Sign in with a ChatGPT plan, as the Codex CLI does: OAuth 2.0 with PKCE
//! against `auth.openai.com` using Codex's public client id, then requests to
//! the ChatGPT backend instead of `api.openai.com`. Unofficial.

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde_json::Value;

use crate::oauth::{OAuthError, Tokens, post_form};

/// Public OAuth client id of the Codex CLI.
pub(crate) const CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
pub(crate) const AUTHORIZE_URL: &str = "https://auth.openai.com/oauth/authorize";
pub(crate) const TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
pub(crate) const SCOPE: &str = "openid profile email offline_access";
/// The redirect must be one the client allows: `localhost` on these ports.
pub(crate) const CALLBACK_PORTS: [u16; 2] = [1455, 1457];
pub(crate) const CALLBACK_PATH: &str = "/auth/callback";
/// Root of the Codex endpoints (`/responses`, `/models`).
pub const BACKEND_URL: &str = "https://chatgpt.com/backend-api/codex";
/// Sent as `originator`, as the backend expects from Codex clients.
pub(crate) const ORIGINATOR: &str = "codex_cli_rs";

/// The catalog requires a client version and hides models that need a newer
/// client. Keep this pinned to a recent stable Codex release.
pub(crate) const CLIENT_VERSION: &str = "0.179.0";

/// The models a ChatGPT account may use, offered when the live list cannot
/// be fetched. Ids only: names and limits come from the built-in catalog,
/// which a test checks they are in.
pub(crate) const FALLBACK_MODELS: &[&str] = &["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-terra"];

#[derive(serde::Deserialize)]
struct ModelList {
    #[serde(default)]
    models: Vec<ModelEntry>,
}

#[derive(serde::Deserialize)]
struct ModelEntry {
    slug: String,
    #[serde(default)]
    display_name: Option<String>,
    /// `list`, `hide` or `none`. Only listed models are offered.
    #[serde(default)]
    visibility: Option<String>,
    /// Lower sorts first.
    #[serde(default)]
    priority: Option<i64>,
    #[serde(default)]
    context_window: Option<i64>,
    #[serde(default)]
    max_context_window: Option<i64>,
}

/// A model the Codex endpoint offers: id, name and context window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CodexModel {
    pub id: String,
    pub name: String,
    pub context_window: Option<u32>,
}

/// Parse `GET {backend}/models`: listed models, by priority then server order.
pub(crate) fn parse_models(body: &str) -> Result<Vec<CodexModel>, String> {
    let list: ModelList =
        serde_json::from_str(body).map_err(|e| format!("invalid model list: {e}"))?;
    let mut entries: Vec<(usize, ModelEntry)> = list
        .models
        .into_iter()
        .filter(|m| !m.slug.is_empty())
        .filter(|m| m.visibility.as_deref().is_none_or(|v| v == "list"))
        .enumerate()
        .collect();
    entries.sort_by_key(|(i, m)| (m.priority.unwrap_or(i64::MAX), *i));
    Ok(entries
        .into_iter()
        .map(|(_, m)| CodexModel {
            name: m
                .display_name
                .filter(|n| !n.is_empty())
                .unwrap_or_else(|| m.slug.clone()),
            context_window: [m.max_context_window, m.context_window]
                .into_iter()
                .flatten()
                .find_map(|n| u32::try_from(n).ok().filter(|n| *n > 0)),
            id: m.slug,
        })
        .collect())
}

/// The redirect used when no port could be bound: the browser then lands on
/// a page that does not load, and the user pastes its URL.
pub(crate) fn fallback_redirect_uri() -> String {
    format!("http://localhost:{}{CALLBACK_PATH}", CALLBACK_PORTS[0])
}

pub(crate) fn authorize_url(
    base: &str,
    challenge: &str,
    state: &str,
    redirect_uri: &str,
) -> Result<String, OAuthError> {
    let mut url = reqwest::Url::parse(base)
        .map_err(|e| OAuthError::Request(format!("bad authorize URL {base:?}: {e}")))?;
    url.query_pairs_mut()
        .append_pair("response_type", "code")
        .append_pair("client_id", CLIENT_ID)
        .append_pair("redirect_uri", redirect_uri)
        .append_pair("scope", SCOPE)
        .append_pair("code_challenge", challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("id_token_add_organizations", "true")
        .append_pair("codex_cli_simplified_flow", "true")
        .append_pair("originator", ORIGINATOR)
        .append_pair("state", state);
    Ok(url.into())
}

pub(crate) async fn exchange_code(
    client: &reqwest::Client,
    token_url: &str,
    code: &str,
    verifier: &str,
    redirect_uri: &str,
) -> Result<Tokens, OAuthError> {
    post_form(
        client,
        token_url,
        &[
            ("grant_type", "authorization_code"),
            ("code", code),
            ("redirect_uri", redirect_uri),
            ("client_id", CLIENT_ID),
            ("code_verifier", verifier),
        ],
    )
    .await
}

pub(crate) async fn refresh(
    client: &reqwest::Client,
    token_url: &str,
    refresh_token: &str,
) -> Result<Tokens, OAuthError> {
    post_form(
        client,
        token_url,
        &[
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh_token),
            ("client_id", CLIENT_ID),
            ("scope", "openid profile email"),
        ],
    )
    .await
}

/// The claims of a JWT, unverified: only read to route requests.
fn claims(jwt: &str) -> Option<Value> {
    let payload = jwt.split('.').nth(1)?;
    let bytes = URL_SAFE_NO_PAD.decode(payload.trim_end_matches('=')).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// The ChatGPT account a token belongs to, sent as `chatgpt-account-id`.
pub fn account_id(jwt: &str) -> Option<String> {
    claims(jwt)?
        .get("https://api.openai.com/auth")?
        .get("chatgpt_account_id")?
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// When a token expires (`exp`, Unix seconds), for responses without
/// `expires_in`.
pub(crate) fn expires_at(jwt: &str) -> Option<i64> {
    claims(jwt)?.get("exp")?.as_i64()
}

#[cfg(test)]
pub(crate) fn test_jwt(account: &str, exp: i64) -> String {
    let payload = serde_json::json!({
        "exp": exp,
        "https://api.openai.com/auth": {"chatgpt_account_id": account},
    });
    format!(
        "eyJhbGciOiJub25lIn0.{}.sig",
        URL_SAFE_NO_PAD.encode(payload.to_string())
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_http::serve;

    #[test]
    fn the_authorize_url_asks_for_a_codex_login() {
        let url = authorize_url(
            AUTHORIZE_URL,
            "CH",
            "ST",
            "http://localhost:1455/auth/callback",
        )
        .unwrap();
        let url = reqwest::Url::parse(&url).unwrap();
        assert_eq!(url.host_str(), Some("auth.openai.com"));
        let q: std::collections::HashMap<_, _> = url.query_pairs().into_owned().collect();
        assert_eq!(q["client_id"], CLIENT_ID);
        assert_eq!(q["redirect_uri"], "http://localhost:1455/auth/callback");
        assert_eq!(q["scope"], SCOPE);
        assert_eq!(q["code_challenge"], "CH");
        assert_eq!(q["code_challenge_method"], "S256");
        assert_eq!(q["codex_cli_simplified_flow"], "true");
        assert_eq!(q["state"], "ST");
    }

    #[test]
    fn the_account_and_expiry_come_from_the_token() {
        let jwt = test_jwt("acc-1", 1_900_000_000);
        assert_eq!(account_id(&jwt).as_deref(), Some("acc-1"));
        assert_eq!(expires_at(&jwt), Some(1_900_000_000));
        assert_eq!(account_id("not-a-jwt"), None);
        assert_eq!(account_id("a.e30.c"), None, "no auth claim");
    }

    #[test]
    fn listed_models_come_by_priority_and_hidden_ones_are_dropped() {
        let body = r#"{"models":[
            {"slug":"gpt-b","display_name":"GPT B","visibility":"list","priority":5,"context_window":272000},
            {"slug":"gpt-hidden","visibility":"hide","priority":0},
            {"slug":"gpt-a","visibility":"list","priority":1,"max_context_window":400000,"extra":{"x":1}},
            {"slug":"gpt-c"}]}"#;
        let models = parse_models(body).unwrap();
        let ids: Vec<_> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["gpt-a", "gpt-b", "gpt-c"]);
        assert_eq!(models[0].name, "gpt-a");
        assert_eq!(models[0].context_window, Some(400_000));
        assert_eq!(models[1].name, "GPT B");
        assert!(parse_models("<html>").is_err());
    }

    #[test]
    fn context_prefers_the_live_maximum_and_falls_back_to_the_default() {
        let models = parse_models(
            r#"{"models":[
            {"slug":"both","context_window":272000,"max_context_window":1050000},
            {"slug":"default","context_window":500000},
            {"slug":"zero","context_window":272000,"max_context_window":0},
            {"slug":"negative","context_window":272000,"max_context_window":-1},
            {"slug":"overflow","context_window":272000,"max_context_window":4294967296},
            {"slug":"unknown","context_window":0}]}"#,
        )
        .unwrap();
        let windows: Vec<_> = models.iter().map(|m| m.context_window).collect();
        assert_eq!(
            windows,
            [
                Some(1_050_000),
                Some(500_000),
                Some(272_000),
                Some(272_000),
                Some(272_000),
                None
            ]
        );
    }

    #[test]
    fn fallback_models_are_in_the_catalog() {
        for id in FALLBACK_MODELS {
            assert!(
                super::super::catalog::MODELS.iter().any(|m| m.id == *id),
                "{id}"
            );
        }
    }

    #[tokio::test]
    async fn the_code_and_refresh_requests_carry_the_codex_client() {
        let (base, server) = serve(vec![
            (
                "200 OK",
                r#"{"access_token":"a","refresh_token":"r","id_token":"i","expires_in":10}"#.into(),
            ),
            ("200 OK", r#"{"access_token":"a2"}"#.into()),
        ])
        .await;
        let c = reqwest::Client::new();
        let t = exchange_code(
            &c,
            &format!("{base}/t"),
            "code",
            "ver",
            "http://localhost:1455/auth/callback",
        )
        .await
        .unwrap();
        assert_eq!(t.id_token.as_deref(), Some("i"));
        refresh(&c, &format!("{base}/t"), "r").await.unwrap();
        let seen = server.await.unwrap();
        assert_eq!(
            seen[0].form_value("grant_type").as_deref(),
            Some("authorization_code")
        );
        assert_eq!(seen[0].form_value("client_id").as_deref(), Some(CLIENT_ID));
        assert_eq!(seen[0].form_value("code_verifier").as_deref(), Some("ver"));
        assert_eq!(
            seen[1].form_value("grant_type").as_deref(),
            Some("refresh_token")
        );
        assert_eq!(seen[1].form_value("refresh_token").as_deref(), Some("r"));
    }
}
