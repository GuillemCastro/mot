//! HTTP helpers shared by the provider clients.

use std::time::Duration;

use mot_core::{ProviderError, RetryReason};
use reqwest::header::HeaderMap;
use serde::Deserialize;

/// Send an already-authorized request; non-2xx becomes `ProviderError::Api`,
/// or `Retryable` for a status that waiting can fix.
pub(crate) async fn send(rb: reqwest::RequestBuilder) -> Result<reqwest::Response, ProviderError> {
    let response = rb
        .send()
        .await
        .map_err(|e| ProviderError::Request(error_chain(&e)))?;
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let retry_after = retry_after(response.headers());
    let text = response.text().await.unwrap_or_default();
    if let Some(reason) = RetryReason::from_status(status.as_u16())
        && !(reason == RetryReason::RateLimited && quota_exhausted(&text))
    {
        return Err(ProviderError::Retryable {
            reason,
            message: api_error_message(&text),
            retry_after,
        });
    }
    let message = api_error_message(&text);
    if status == 413 || (status == 400 && is_context_overflow(&text)) {
        return Err(ProviderError::ContextOverflow(message));
    }
    Err(ProviderError::Api {
        status: status.as_u16(),
        message,
    })
}

/// Whether an error says the input is over the model's limit. There is no
/// common error code, so this knows the wording of the servers `mot` talks to.
pub(crate) fn is_context_overflow(text: &str) -> bool {
    let text = text.to_lowercase();
    [
        "context_length_exceeded",
        "prompt is too long",
        "maximum context length",
        "exceeds the context window",
        "exceed context limit",
        "exceeds the available context size",
    ]
    .iter()
    .any(|known| text.contains(known))
}

/// `retry-after-ms` (OpenAI) or `retry-after` in seconds. The HTTP date form is
/// ignored: the caller then picks its own wait.
fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    let number =
        |name: &str| -> Option<f64> { headers.get(name)?.to_str().ok()?.trim().parse().ok() };
    let secs = number("retry-after-ms")
        .map(|ms| ms / 1000.0)
        .or_else(|| number("retry-after"))?;
    Duration::try_from_secs_f64(secs).ok()
}

/// OpenAI also answers 429 when the account is out of credit or the ChatGPT
/// plan is used up. Trying again soon cannot help there.
fn quota_exhausted(body: &str) -> bool {
    let Ok(body) = serde_json::from_str::<serde_json::Value>(body) else {
        return false;
    };
    ["type", "code"].iter().any(|key| {
        matches!(
            body["error"][key].as_str(),
            Some("insufficient_quota" | "usage_limit_reached" | "usage_not_included")
        )
    })
}

/// `reqwest` hides the root cause behind a generic message; walk the chain.
pub(crate) fn error_chain(e: &dyn std::error::Error) -> String {
    let mut msg = e.to_string();
    let mut source = e.source();
    while let Some(s) = source {
        msg.push_str(": ");
        msg.push_str(&s.to_string());
        source = s.source();
    }
    msg
}

/// `{"type":"error","error":{"type":"...","message":"..."}}` -> `type: message`,
/// falling back to the raw body.
pub(crate) fn api_error_message(body: &str) -> String {
    #[derive(Deserialize)]
    struct Envelope {
        error: Inner,
    }
    #[derive(Deserialize)]
    struct Inner {
        #[serde(rename = "type", default)]
        kind: Option<String>,
        message: String,
    }
    match serde_json::from_str::<Envelope>(body) {
        Ok(Envelope { error }) => match error.kind.filter(|k| !k.is_empty()) {
            Some(kind) => format!("{kind}: {}", error.message),
            None => error.message,
        },
        Err(_) => body.trim().chars().take(500).collect(),
    }
}

#[cfg(test)]
mod overflow_tests {
    use super::is_context_overflow;

    #[test]
    fn overflow_wording_is_told_apart_from_other_bad_requests() {
        for text in [
            "prompt is too long: 210000 tokens > 200000 maximum",
            r#"{"error":{"code":"context_length_exceeded","message":"x"}}"#,
            "This model's maximum context length is 8192 tokens.",
            "the request exceeds the available context size",
        ] {
            assert!(is_context_overflow(text), "{text}");
        }
        assert!(!is_context_overflow("max_tokens: must be at least 1"));
        assert!(!is_context_overflow("Unsupported value: 'max'."));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_http;

    async fn error_for(status: &'static str, body: &str) -> ProviderError {
        let (base, _server) = test_http::serve(vec![(status, body.to_string())]).await;
        send(reqwest::Client::new().get(base)).await.unwrap_err()
    }

    #[tokio::test]
    async fn a_429_is_a_rate_limit_with_the_servers_wait() {
        let body = r#"{"error":{"type":"rate_limit_error","message":"slow down"}}"#;
        for (status, expect) in [
            ("429 Too Many Requests", None),
            ("429 Too Many Requests\r\nretry-after: 7", Some(7000)),
            (
                "429 Too Many Requests\r\nretry-after: 7\r\nretry-after-ms: 1500",
                Some(1500),
            ),
            (
                "429 Too Many Requests\r\nretry-after: Wed, 21 Oct 2026 07:28:00 GMT",
                None,
            ),
            ("429 Too Many Requests\r\nretry-after: -1", None),
        ] {
            match error_for(status, body).await {
                ProviderError::Retryable {
                    reason: RetryReason::RateLimited,
                    message,
                    retry_after,
                } => {
                    assert_eq!(message, "rate_limit_error: slow down");
                    assert_eq!(retry_after, expect.map(Duration::from_millis), "{status}");
                }
                other => panic!("unexpected {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn only_transient_server_errors_are_retryable() {
        for (status, expect) in [
            ("500 Internal Server Error", Some(RetryReason::ServerError)),
            ("502 Bad Gateway", Some(RetryReason::Gateway(502))),
            (
                "503 Service Unavailable",
                Some(RetryReason::Overloaded(503)),
            ),
            ("504 Gateway Timeout", Some(RetryReason::Gateway(504))),
            ("529 Overloaded", Some(RetryReason::Overloaded(529))),
            ("501 Not Implemented", None),
            ("505 HTTP Version Not Supported", None),
            ("400 Bad Request", None),
        ] {
            let got = match error_for(status, "{}").await {
                ProviderError::Retryable { reason, .. } => Some(reason),
                ProviderError::Api { .. } => None,
                other => panic!("unexpected {other:?}"),
            };
            assert_eq!(got, expect, "{status}");
        }
    }

    #[tokio::test]
    async fn a_server_error_carries_the_servers_wait() {
        let err = error_for("503 Service Unavailable\r\nretry-after: 7", "{}").await;
        assert!(
            matches!(err, ProviderError::Retryable { retry_after: Some(d), .. } if d.as_secs() == 7),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn an_exhausted_quota_is_not_a_rate_limit() {
        let body = r#"{"error":{"type":"insufficient_quota","code":"insufficient_quota","message":"check your billing"}}"#;
        let err = error_for("429 Too Many Requests", body).await;
        assert!(
            matches!(err, ProviderError::Api { status: 429, .. }),
            "{err:?}"
        );
    }
}
