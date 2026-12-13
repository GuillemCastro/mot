//! HTTP helpers shared by the provider clients.

use mot_core::ProviderError;
use serde::Deserialize;

/// Send an already-authorized request; non-2xx becomes `ProviderError::Api`.
pub(crate) async fn send(rb: reqwest::RequestBuilder) -> Result<reqwest::Response, ProviderError> {
    let response = rb
        .send()
        .await
        .map_err(|e| ProviderError::Request(error_chain(&e)))?;
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let text = response.text().await.unwrap_or_default();
    Err(ProviderError::Api {
        status: status.as_u16(),
        message: api_error_message(&text),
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
