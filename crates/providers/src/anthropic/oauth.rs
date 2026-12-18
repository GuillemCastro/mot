//! Anthropic OAuth 2.0 authorization-code flow with PKCE (`S256`), as used by
//! Claude Pro/Max logins: the user authorizes in a browser, which redirects
//! to mot's loopback listener. Without a listener, the redirect goes to
//! Anthropic's callback page, which shows `CODE#STATE` for the user to paste.

#[cfg(test)]
use crate::credentials::StoredCredential;

/// Public OAuth client id of Claude Code, the only client whose tokens the
/// inference API accepts (hence the Claude Code request fingerprint).
pub(crate) const CLIENT_ID: &str = "9d1c250a-e61b-44d9-88ed-5944d1962f5e";
pub(crate) const AUTHORIZE_URL: &str = "https://claude.ai/oauth/authorize";
pub(crate) const TOKEN_URL: &str = "https://platform.claude.com/v1/oauth/token";
/// The manual redirect: a page that shows `CODE#STATE` to paste back.
pub(crate) const MANUAL_REDIRECT_URI: &str = "https://platform.claude.com/oauth/code/callback";
/// Path of the loopback redirect, `http://localhost:<port>/callback`.
pub(crate) const CALLBACK_PATH: &str = "/callback";
pub(crate) const SCOPE: &str = "user:inference user:profile";

pub use crate::oauth::OAuthError;
#[cfg(test)]
pub(crate) use crate::oauth::challenge_for;
pub(crate) use crate::oauth::{Tokens, post_form};
#[cfg(any(test, feature = "openai"))]
pub(crate) use crate::oauth::{new_pkce, new_state};

pub(crate) fn authorize_url(
    base: &str,
    challenge: &str,
    state: &str,
    redirect_uri: &str,
) -> Result<String, OAuthError> {
    let mut url = reqwest::Url::parse(base)
        .map_err(|e| OAuthError::Request(format!("bad authorize URL {base:?}: {e}")))?;
    let mut q = url.query_pairs_mut();
    if redirect_uri == MANUAL_REDIRECT_URI {
        // Asks the callback page to show the code for pasting.
        q.append_pair("code", "true");
    }
    q.append_pair("client_id", CLIENT_ID)
        .append_pair("response_type", "code")
        .append_pair("redirect_uri", redirect_uri)
        .append_pair("scope", SCOPE)
        .append_pair("code_challenge", challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("state", state);
    drop(q);
    Ok(url.into())
}

pub(crate) async fn exchange_code(
    client: &reqwest::Client,
    token_url: &str,
    code: &str,
    state: &str,
    verifier: &str,
    redirect_uri: &str,
) -> Result<Tokens, OAuthError> {
    post_form(
        client,
        token_url,
        &[
            ("grant_type", "authorization_code"),
            ("code", code),
            ("state", state),
            ("client_id", CLIENT_ID),
            ("redirect_uri", redirect_uri),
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
        let url = authorize_url(AUTHORIZE_URL, "CHAL", "STATE", MANUAL_REDIRECT_URI).unwrap();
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

        let url = authorize_url(AUTHORIZE_URL, "C", "S", "http://localhost:4321/callback").unwrap();
        let url = reqwest::Url::parse(&url).unwrap();
        let q: std::collections::HashMap<_, _> = url.query_pairs().into_owned().collect();
        assert_eq!(q["redirect_uri"], "http://localhost:4321/callback");
        assert!(!q.contains_key("code"), "the loopback gets the code itself");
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
            MANUAL_REDIRECT_URI,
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
            ("redirect_uri", MANUAL_REDIRECT_URI),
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
