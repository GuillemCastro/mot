//! OAuth 2.0 pieces every provider login shares: PKCE (`S256`), `state`, and
//! the token endpoint's form request and response.

use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::credentials::StoredCredential;

/// Current Unix time in seconds.
pub(crate) fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, thiserror::Error)]
pub enum OAuthError {
    #[error("token request failed: {0}")]
    Request(String),
    #[error("token endpoint rejected the request ({status}): {message}")]
    Rejected { status: u16, message: String },
    #[error("unexpected token response: {0}")]
    Response(String),
}

/// 32 random bytes as unpadded base64url (43 characters).
pub(crate) fn random_token() -> String {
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

/// Also the `state` of OAuth logins to other providers.
pub(crate) fn new_state() -> String {
    random_token()
}

#[derive(Deserialize)]
pub(crate) struct Tokens {
    pub access_token: String,
    #[serde(default)]
    refresh_token: Option<String>,
    /// Lifetime in seconds.
    #[serde(default)]
    expires_in: Option<i64>,
    /// OpenID Connect identity token (ChatGPT logins).
    #[serde(default)]
    pub id_token: Option<String>,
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

pub(crate) async fn post_form(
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
        .map_err(|e| OAuthError::Request(crate::http::error_chain(&e)))?;
    let status = response.status();
    let text = response
        .text()
        .await
        .map_err(|e| OAuthError::Request(crate::http::error_chain(&e)))?;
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
pub(crate) fn rejection_message(body: &str) -> String {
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
