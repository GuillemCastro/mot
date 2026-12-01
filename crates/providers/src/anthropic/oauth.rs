//! Anthropic OAuth 2.0 authorization-code flow with PKCE (`S256`), as used by
//! Claude Pro/Max logins: the user authorizes in a browser, the callback page
//! shows a `CODE#STATE` string, and the user pastes it back.

use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::credentials::StoredCredential;

/// Public OAuth client id of Claude Code, the only client whose tokens the
/// inference API accepts (hence the Claude Code request fingerprint).
pub(crate) const CLIENT_ID: &str = "9d1c250a-e61b-44d9-88ed-5944d1962f5e";
pub(crate) const AUTHORIZE_URL: &str = "https://claude.ai/oauth/authorize";
pub(crate) const TOKEN_URL: &str = "https://platform.claude.com/v1/oauth/token";
pub(crate) const REDIRECT_URI: &str = "https://platform.claude.com/oauth/code/callback";
pub(crate) const SCOPE: &str = "user:inference user:profile";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, thiserror::Error)]
pub enum OAuthError {
    #[error("expected the pasted text to look like CODE#STATE")]
    Malformed,
    #[error("the pasted state does not match this login attempt; start `login` again")]
    StateMismatch,
    #[error("token request failed: {0}")]
    Request(String),
    #[error("token endpoint rejected the request ({status}): {message}")]
    Rejected { status: u16, message: String },
    #[error("unexpected token response: {0}")]
    Response(String),
}

/// 32 random bytes as unpadded base64url (43 characters).
fn random_token() -> String {
    let mut bytes = [0u8; 32];
    rand::fill(&mut bytes);
    URL_SAFE_NO_PAD.encode(bytes)
}

/// PKCE `code_challenge` (RFC 7636, method `S256`).
pub(crate) fn challenge_for(verifier: &str) -> String {
    URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()))
}

pub(crate) struct Pkce {
    pub verifier: String,
    pub challenge: String,
}

/// Fresh verifier/challenge pair.
pub(crate) fn new_pkce() -> Pkce {
    let verifier = random_token();
    let challenge = challenge_for(&verifier);
    Pkce {
        verifier,
        challenge,
    }
}

pub(crate) fn new_state() -> String {
    random_token()
}

pub(crate) fn authorize_url(
    base: &str,
    challenge: &str,
    state: &str,
) -> Result<String, OAuthError> {
    let mut url = reqwest::Url::parse(base)
        .map_err(|e| OAuthError::Request(format!("bad authorize URL {base:?}: {e}")))?;
    url.query_pairs_mut()
        .append_pair("code", "true")
        .append_pair("client_id", CLIENT_ID)
        .append_pair("response_type", "code")
        .append_pair("redirect_uri", REDIRECT_URI)
        .append_pair("scope", SCOPE)
        .append_pair("code_challenge", challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("state", state);
    Ok(url.into())
}

/// Split the pasted `CODE#STATE`. Whitespace is dropped entirely: terminals
/// wrap long pastes, and neither part can contain any.
pub(crate) fn parse_pasted(pasted: &str) -> Result<(String, String), OAuthError> {
    let compact: String = pasted.split_whitespace().collect();
    match compact.split_once('#') {
        Some((code, state)) if !code.is_empty() && !state.is_empty() => {
            Ok((code.to_string(), state.to_string()))
        }
        _ => Err(OAuthError::Malformed),
    }
}

#[derive(Deserialize)]
pub(crate) struct Tokens {
    access_token: String,
    #[serde(default)]
    refresh_token: Option<String>,
    /// Lifetime in seconds.
    #[serde(default)]
    expires_in: Option<i64>,
}

impl Tokens {
    /// `previous_refresh` is kept when the server does not rotate it.
    pub(crate) fn into_stored(self, now: i64, previous_refresh: Option<&str>) -> StoredCredential {
        StoredCredential::OAuth {
            access_token: self.access_token,
            refresh_token: self
                .refresh_token
                .or_else(|| previous_refresh.map(str::to_string)),
            expires_at: self.expires_in.map(|s| now.saturating_add(s)),
        }
    }
}

pub(crate) async fn exchange_code(
    client: &reqwest::Client,
    token_url: &str,
    code: &str,
    state: &str,
    verifier: &str,
) -> Result<Tokens, OAuthError> {
    post_form(
        client,
        token_url,
        &[
            ("grant_type", "authorization_code"),
            ("code", code),
            ("state", state),
            ("client_id", CLIENT_ID),
            ("redirect_uri", REDIRECT_URI),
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
        ],
    )
    .await
}

async fn post_form(
    client: &reqwest::Client,
    token_url: &str,
    form: &[(&str, &str)],
) -> Result<Tokens, OAuthError> {
    let response = client
        .post(token_url)
        .header("accept", "application/json")
        .timeout(REQUEST_TIMEOUT)
        .form(form)
        .send()
        .await
        .map_err(|e| OAuthError::Request(super::error_chain(&e)))?;
    let status = response.status();
    let text = response
        .text()
        .await
        .map_err(|e| OAuthError::Request(super::error_chain(&e)))?;
    if !status.is_success() {
        return Err(OAuthError::Rejected {
            status: status.as_u16(),
            message: rejection_message(&text),
        });
    }
    serde_json::from_str(&text).map_err(|e| OAuthError::Response(e.to_string()))
}

/// Understands both `{"error":"invalid_grant","error_description":"…"}` and
/// `{"error":{"type":"…","message":"…"}}`; anything else is shown truncated.
fn rejection_message(body: &str) -> String {
    let parsed: Option<serde_json::Value> = serde_json::from_str(body).ok();
    let message = parsed.as_ref().and_then(|v| match v.get("error")? {
        serde_json::Value::String(code) => {
            Some(match v.get("error_description").and_then(|d| d.as_str()) {
                Some(desc) => format!("{code}: {desc}"),
                None => code.clone(),
            })
        }
        serde_json::Value::Object(o) => {
            let kind = o.get("type").and_then(|t| t.as_str()).unwrap_or("error");
            let msg = o.get("message").and_then(|m| m.as_str())?;
            Some(format!("{kind}: {msg}"))
        }
        _ => None,
    });
    message.unwrap_or_else(|| body.trim().chars().take(300).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_http::serve;

    #[test]
    fn s256_challenge_matches_the_rfc_7636_vector() {
        assert_eq!(
            challenge_for("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"),
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
    }

    #[test]
    fn generated_verifiers_are_url_safe_long_enough_and_unique() {
        let a = new_pkce();
        let b = new_pkce();
        assert_ne!(a.verifier, b.verifier);
        assert_ne!(new_state(), new_state());
        // RFC 7636: 43..=128 chars from the unreserved set.
        assert_eq!(a.verifier.len(), 43);
        assert!(
            a.verifier
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        );
        assert_eq!(a.challenge, challenge_for(&a.verifier));
        assert!(!a.challenge.contains('='));
    }

    #[test]
    fn authorize_url_carries_every_required_parameter() {
        let url = authorize_url(AUTHORIZE_URL, "CHAL", "STATE").unwrap();
        let url = reqwest::Url::parse(&url).unwrap();
        assert_eq!(url.origin().ascii_serialization(), "https://claude.ai");
        assert_eq!(url.path(), "/oauth/authorize");
        let q: std::collections::HashMap<_, _> = url.query_pairs().into_owned().collect();
        assert_eq!(q["client_id"], CLIENT_ID);
        assert_eq!(q["response_type"], "code");
        assert_eq!(
            q["redirect_uri"],
            "https://platform.claude.com/oauth/code/callback"
        );
        assert_eq!(q["scope"], "user:inference user:profile");
        assert_eq!(q["code_challenge"], "CHAL");
        assert_eq!(q["code_challenge_method"], "S256");
        assert_eq!(q["state"], "STATE");
        assert_eq!(q["code"], "true");
    }

    #[test]
    fn pasted_code_must_be_code_hash_state() {
        assert_eq!(
            parse_pasted("  abc123#st_4te\n").unwrap(),
            ("abc123".into(), "st_4te".into())
        );
        // A terminal-wrapped paste still parses.
        assert_eq!(
            parse_pasted("abc\n123#st\n_4te").unwrap(),
            ("abc123".into(), "st_4te".into())
        );
        for bad in ["", "abc", "#state", "code#", "   "] {
            assert!(
                matches!(parse_pasted(bad), Err(OAuthError::Malformed)),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn tokens_become_a_stored_credential_with_an_absolute_expiry() {
        let tokens: Tokens = serde_json::from_str(
            r#"{"access_token":"a","refresh_token":"r2","expires_in":28800,"token_type":"Bearer","scope":"x"}"#,
        )
        .unwrap();
        assert_eq!(
            tokens.into_stored(1000, Some("r1")),
            StoredCredential::OAuth {
                access_token: "a".into(),
                refresh_token: Some("r2".into()),
                expires_at: Some(29_800),
            }
        );
        // No rotation: keep the previous refresh token.
        let tokens: Tokens = serde_json::from_str(r#"{"access_token":"a"}"#).unwrap();
        assert_eq!(
            tokens.into_stored(1000, Some("r1")),
            StoredCredential::OAuth {
                access_token: "a".into(),
                refresh_token: Some("r1".into()),
                expires_at: None,
            }
        );
    }

    #[tokio::test]
    async fn code_exchange_posts_a_form_with_the_verifier() {
        let (base, server) = serve(vec![(
            "200 OK",
            r#"{"access_token":"A","refresh_token":"R","expires_in":60}"#.into(),
        )])
        .await;
        let url = format!("{base}/v1/oauth/token");
        let t = exchange_code(
            &reqwest::Client::new(),
            &url,
            "the-code",
            "the-state",
            "the-verifier",
        )
        .await
        .unwrap();
        assert_eq!(
            t.into_stored(0, None),
            StoredCredential::OAuth {
                access_token: "A".into(),
                refresh_token: Some("R".into()),
                expires_at: Some(60),
            }
        );
        let req = &server.await.unwrap()[0];
        assert_eq!(
            (req.method.as_str(), req.path.as_str()),
            ("POST", "/v1/oauth/token")
        );
        assert_eq!(
            req.header("content-type"),
            Some("application/x-www-form-urlencoded")
        );
        for (k, v) in [
            ("grant_type", "authorization_code"),
            ("code", "the-code"),
            ("state", "the-state"),
            ("client_id", CLIENT_ID),
            ("redirect_uri", REDIRECT_URI),
            ("code_verifier", "the-verifier"),
        ] {
            assert_eq!(req.form_value(k).as_deref(), Some(v), "{k}");
        }
    }

    #[tokio::test]
    async fn refresh_posts_the_refresh_grant_and_rejections_are_readable() {
        let (base, server) = serve(vec![
            ("200 OK", r#"{"access_token":"A2","expires_in":10}"#.into()),
            (
                "400 Bad Request",
                r#"{"error":"invalid_grant","error_description":"Refresh token not found or invalid"}"#.into(),
            ),
            (
                "429 Too Many Requests",
                r#"{"error":{"type":"rate_limit_error","message":"slow down"}}"#.into(),
            ),
        ])
        .await;
        let client = reqwest::Client::new();
        let url = format!("{base}/t");

        refresh(&client, &url, "r-old").await.unwrap();
        let err = refresh(&client, &url, "r-old").await.err().unwrap();
        assert_eq!(
            err.to_string(),
            "token endpoint rejected the request (400): invalid_grant: Refresh token not found or invalid"
        );
        let err = refresh(&client, &url, "r-old").await.err().unwrap();
        assert!(
            err.to_string().contains("rate_limit_error: slow down"),
            "{err}"
        );

        let seen = server.await.unwrap();
        assert_eq!(
            seen[0].form_value("grant_type").as_deref(),
            Some("refresh_token")
        );
        assert_eq!(
            seen[0].form_value("refresh_token").as_deref(),
            Some("r-old")
        );
        assert_eq!(seen[0].form_value("client_id").as_deref(), Some(CLIENT_ID));
    }
}
