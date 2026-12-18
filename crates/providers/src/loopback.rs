//! The browser half of an OAuth login, shared by every provider: a loopback
//! listener that catches the authorization redirect, and the paste fallback
//! for when the browser cannot reach it (SSH, containers).
//!
//! Both paths check `state` against the login attempt before a code is used.

use std::io;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// How long one connection may take to send its request line and headers.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
/// Largest request head read. Redirects are a few hundred bytes.
const MAX_HEAD: usize = 16 * 1024;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum CallbackError {
    #[error("expected the redirected URL (http://localhost/...?code=...&state=...) or CODE#STATE")]
    Malformed,
    #[error("the state does not match this login attempt. Start the login again")]
    StateMismatch,
    #[error("the sign-in was refused: {0}")]
    Denied(String),
    #[error("the login callback failed: {0}")]
    Io(String),
}

/// What an authorization redirect carries.
#[derive(Debug, PartialEq, Eq)]
enum Redirect {
    Code { code: String, state: String },
    Error(String),
}

/// A listener on `127.0.0.1` for one login's redirect.
pub struct Loopback {
    listener: TcpListener,
    path: String,
    redirect_uri: String,
}

impl std::fmt::Debug for Loopback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Loopback")
            .field("redirect_uri", &self.redirect_uri)
            .finish()
    }
}

impl Loopback {
    /// Listen on `port` (`0` picks a free one) for requests to `path`. Fails
    /// when the port is taken: the caller then offers the paste path only.
    pub async fn bind(port: u16, path: &str) -> io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", port)).await?;
        let port = listener.local_addr()?.port();
        Ok(Self {
            listener,
            path: path.to_string(),
            redirect_uri: format!("http://localhost:{port}{path}"),
        })
    }

    /// The `redirect_uri` to authorize with: `http://localhost:<port><path>`.
    pub fn redirect_uri(&self) -> &str {
        &self.redirect_uri
    }

    /// Wait for the redirect and return its code once `state` matches.
    ///
    /// Requests to other paths (a favicon) and redirects without a code are
    /// answered and ignored. A refused sign-in or a wrong `state` ends the
    /// wait with an error. Never times out: race it against the paste path
    /// and a deadline.
    pub async fn wait(self, expected_state: &str) -> Result<String, CallbackError> {
        loop {
            let (mut sock, _) = self
                .listener
                .accept()
                .await
                .map_err(|e| CallbackError::Io(e.to_string()))?;
            let target = match tokio::time::timeout(REQUEST_TIMEOUT, read_target(&mut sock)).await {
                Ok(Ok(target)) => target,
                _ => continue,
            };
            let (path, query) = target.split_once('?').unwrap_or((&target, ""));
            if path != self.path {
                respond(&mut sock, "404 Not Found", "Not found.").await;
                continue;
            }
            match parse_query(query) {
                None => {
                    respond(&mut sock, "400 Bad Request", "No authorization code here.").await;
                }
                Some(Redirect::Error(e)) => {
                    respond(
                        &mut sock,
                        "200 OK",
                        "Sign-in refused. You can close this tab.",
                    )
                    .await;
                    return Err(CallbackError::Denied(e));
                }
                Some(Redirect::Code { state, .. }) if state != expected_state => {
                    respond(
                        &mut sock,
                        "400 Bad Request",
                        "This sign-in link is stale. Start the login in mot again.",
                    )
                    .await;
                    return Err(CallbackError::StateMismatch);
                }
                Some(Redirect::Code { code, .. }) => {
                    respond(
                        &mut sock,
                        "200 OK",
                        "Signed in to mot. You can close this tab.",
                    )
                    .await;
                    return Ok(code);
                }
            }
        }
    }
}

/// The request target of a `GET`, from the request line.
async fn read_target(sock: &mut TcpStream) -> io::Result<String> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 2048];
    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
        let n = sock.read(&mut tmp).await?;
        if n == 0 || buf.len() + n > MAX_HEAD {
            return Err(io::ErrorKind::InvalidData.into());
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let head = String::from_utf8_lossy(&buf);
    let mut parts = head.lines().next().unwrap_or("").split_whitespace();
    match (parts.next(), parts.next()) {
        (Some("GET"), Some(target)) => Ok(target.to_string()),
        _ => Err(io::ErrorKind::InvalidData.into()),
    }
}

async fn respond(sock: &mut TcpStream, status: &str, message: &str) {
    let body = format!(
        "<!doctype html><meta charset=utf-8><title>mot</title>\
         <body style=\"font-family:sans-serif;margin:4em\"><p>{message}</p></body>"
    );
    let reply = format!(
        "HTTP/1.1 {status}\r\ncontent-type: text/html; charset=utf-8\r\n\
         content-length: {}\r\ncache-control: no-store\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = sock.write_all(reply.as_bytes()).await;
    let _ = sock.shutdown().await;
}

/// `code` and `state` (or `error`) from a query string.
fn parse_query(query: &str) -> Option<Redirect> {
    let url = reqwest::Url::parse(&format!("http://x/?{query}")).ok()?;
    let mut code = None;
    let mut state = None;
    let mut error = None;
    let mut description = None;
    for (k, v) in url.query_pairs() {
        match &*k {
            "code" => code = Some(v.into_owned()),
            "state" => state = Some(v.into_owned()),
            "error" => error = Some(v.into_owned()),
            "error_description" => description = Some(v.into_owned()),
            _ => {}
        }
    }
    if let Some(e) = error {
        return Some(Redirect::Error(match description {
            Some(d) => format!("{e}: {d}"),
            None => e,
        }));
    }
    match (code, state) {
        (Some(code), Some(state)) if !code.is_empty() && !state.is_empty() => {
            Some(Redirect::Code { code, state })
        }
        _ => None,
    }
}

/// The code from what the user pasted, once its `state` matches.
///
/// Accepts the redirected URL from the browser's address bar, its bare query
/// (`code=...&state=...`), or `CODE#STATE` as some callback pages show it.
/// Whitespace is dropped entirely: terminals wrap long pastes.
pub fn parse_pasted(pasted: &str, expected_state: &str) -> Result<String, CallbackError> {
    let compact: String = pasted.split_whitespace().collect();
    let redirect = if let Some((_, query)) = compact.split_once('?') {
        parse_query(query.split('#').next().unwrap_or(""))
    } else if compact.contains("code=") {
        parse_query(&compact)
    } else {
        match compact.split_once('#') {
            Some((code, state)) if !code.is_empty() && !state.is_empty() => Some(Redirect::Code {
                code: code.to_string(),
                state: state.to_string(),
            }),
            _ => None,
        }
    };
    match redirect {
        None => Err(CallbackError::Malformed),
        Some(Redirect::Error(e)) => Err(CallbackError::Denied(e)),
        Some(Redirect::Code { state, .. }) if state != expected_state => {
            Err(CallbackError::StateMismatch)
        }
        Some(Redirect::Code { code, .. }) => Ok(code),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn get(uri: &str, target: &str) -> (u16, String) {
        let port = reqwest::Url::parse(uri).unwrap().port().unwrap();
        let mut sock = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        sock.write_all(format!("GET {target} HTTP/1.1\r\nhost: localhost\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let mut out = String::new();
        sock.read_to_string(&mut out).await.unwrap();
        let status = out[9..12].parse().unwrap();
        (status, out)
    }

    #[tokio::test]
    async fn the_callback_returns_the_code_after_ignoring_other_requests() {
        let lb = Loopback::bind(0, "/auth/callback").await.unwrap();
        let uri = lb.redirect_uri().to_string();
        assert!(uri.starts_with("http://localhost:") && uri.ends_with("/auth/callback"));
        let waiting = tokio::spawn(lb.wait("st-1"));
        assert_eq!(get(&uri, "/favicon.ico").await.0, 404);
        assert_eq!(get(&uri, "/auth/callback?state=st-1").await.0, 400);
        let (status, page) = get(&uri, "/auth/callback?code=c%2B1&state=st-1&scope=x").await;
        assert_eq!(status, 200);
        assert!(page.contains("You can close this tab."));
        assert_eq!(waiting.await.unwrap(), Ok("c+1".to_string()));
    }

    #[tokio::test]
    async fn a_wrong_state_or_a_refusal_ends_the_wait() {
        let lb = Loopback::bind(0, "/cb").await.unwrap();
        let uri = lb.redirect_uri().to_string();
        let waiting = tokio::spawn(lb.wait("good"));
        assert_eq!(get(&uri, "/cb?code=c&state=evil").await.0, 400);
        assert_eq!(waiting.await.unwrap(), Err(CallbackError::StateMismatch));

        let lb = Loopback::bind(0, "/cb").await.unwrap();
        let uri = lb.redirect_uri().to_string();
        let waiting = tokio::spawn(lb.wait("good"));
        get(
            &uri,
            "/cb?error=access_denied&error_description=no&state=good",
        )
        .await;
        assert_eq!(
            waiting.await.unwrap(),
            Err(CallbackError::Denied("access_denied: no".into()))
        );
    }

    #[tokio::test]
    async fn a_taken_port_is_an_error() {
        let lb = Loopback::bind(0, "/cb").await.unwrap();
        let port = reqwest::Url::parse(lb.redirect_uri())
            .unwrap()
            .port()
            .unwrap();
        assert!(Loopback::bind(port, "/cb").await.is_err());
    }

    #[test]
    fn pasted_urls_queries_and_code_hash_state_are_accepted() {
        let url = "http://localhost:1455/auth/callback?code=abc&state=s1";
        assert_eq!(parse_pasted(url, "s1"), Ok("abc".into()));
        let wrapped = "http://localhost:1455/auth/cal\n  lback?code=abc&st\nate=s1";
        assert_eq!(parse_pasted(wrapped, "s1"), Ok("abc".into()));
        assert_eq!(parse_pasted("code=abc&state=s1", "s1"), Ok("abc".into()));
        assert_eq!(parse_pasted(" abc#s1 ", "s1"), Ok("abc".into()));
    }

    #[test]
    fn pasted_input_needs_a_matching_state() {
        assert_eq!(
            parse_pasted("abc#other", "s1"),
            Err(CallbackError::StateMismatch)
        );
        assert_eq!(parse_pasted("abc", "s1"), Err(CallbackError::Malformed));
        assert_eq!(parse_pasted("", "s1"), Err(CallbackError::Malformed));
        assert_eq!(
            parse_pasted("http://localhost/cb?code=abc", "s1"),
            Err(CallbackError::Malformed)
        );
        assert_eq!(
            parse_pasted("http://localhost/cb?error=access_denied", "s1"),
            Err(CallbackError::Denied("access_denied".into()))
        );
    }
}
