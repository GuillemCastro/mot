//! Anthropic's server-side web tools (`web_search`, `web_fetch`): request
//! bodies and the Markdown rendering of their results.
//!
//! These are *server tools*: one Messages request makes the model search or
//! fetch on Anthropic's side and returns the whole exchange, so there is no
//! client-side tool loop. Their names are fixed by the API and are never
//! remapped like the client-side coding tools.

use mot_core::ProviderError;
use serde_json::{Value, json};

use super::request::CLAUDE_CODE_IDENTITY;

/// Beta flag required by `web_fetch_20250910`.
pub(super) const WEB_FETCH_BETA: &str = "web-fetch-2025-09-10";

const SEARCH_MAX_USES: u32 = 5;
const FETCH_MAX_USES: u32 = 3;
const SEARCH_MAX_TOKENS: u32 = 4096;
/// The model only has to call the tool; the page content comes from the result.
const FETCH_MAX_TOKENS: u32 = 1024;
/// Sources listed after a search answer.
const MAX_SOURCES: usize = 15;
/// Characters of fetched page content returned.
pub(super) const MAX_FETCH_CHARS: usize = 60_000;

const SEARCH_SYSTEM: &str = "You are the web search backend of a coding agent. Use the web_search \
tool to answer the user's query with current information. Be concise and factual, and quote \
versions, dates and numbers exactly as the sources state them.";

const FETCH_SYSTEM: &str = "You are the web fetch backend of a coding agent. Call the web_fetch \
tool once on the URL the user sends. Do not summarize or comment; after the fetch, reply with \
just: done.";

/// System prompt blocks, with the Claude Code identity first for OAuth.
fn system(claude_code: bool, text: &str) -> Value {
    let mut blocks = Vec::new();
    if claude_code {
        blocks.push(json!({"type": "text", "text": CLAUDE_CODE_IDENTITY}));
    }
    blocks.push(json!({"type": "text", "text": text}));
    Value::Array(blocks)
}

pub(super) fn search_body(model: &str, query: &str, claude_code: bool) -> Value {
    json!({
        "model": model,
        "max_tokens": SEARCH_MAX_TOKENS,
        "system": system(claude_code, SEARCH_SYSTEM),
        "messages": [{"role": "user", "content": query}],
        "tools": [{
            "type": "web_search_20250305",
            "name": "web_search",
            "max_uses": SEARCH_MAX_USES,
        }],
    })
}

pub(super) fn fetch_body(model: &str, url: &str, claude_code: bool) -> Value {
    json!({
        "model": model,
        "max_tokens": FETCH_MAX_TOKENS,
        "system": system(claude_code, FETCH_SYSTEM),
        "messages": [{"role": "user", "content": url}],
        "tools": [{
            "type": "web_fetch_20250910",
            "name": "web_fetch",
            "max_uses": FETCH_MAX_USES,
        }],
    })
}

fn blocks(response: &Value) -> Result<&Vec<Value>, ProviderError> {
    response["content"]
        .as_array()
        .ok_or_else(|| ProviderError::Protocol("response has no content array".into()))
}

fn str_of<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

/// Markdown answer followed by the sources the search returned.
///
/// The answer is the model's text after the last search result (what comes
/// before is narration like "I'll search for that"); sources come from the
/// `web_search_tool_result` blocks, de-duplicated by URL.
pub(super) fn format_search(response: &Value) -> Result<String, ProviderError> {
    let blocks = blocks(response)?;
    let last_result = blocks
        .iter()
        .rposition(|b| str_of(b, "type") == Some("web_search_tool_result"));
    let answer_from = last_result.map_or(0, |i| i + 1);

    let mut answer = String::new();
    for b in &blocks[answer_from..] {
        if str_of(b, "type") == Some("text") {
            answer.push_str(str_of(b, "text").unwrap_or(""));
        }
    }

    let mut sources: Vec<(String, String)> = Vec::new();
    let mut error: Option<String> = None;
    for b in blocks {
        if str_of(b, "type") != Some("web_search_tool_result") {
            continue;
        }
        match &b["content"] {
            Value::Array(items) => {
                for item in items {
                    let Some(url) = str_of(item, "url") else {
                        continue;
                    };
                    if sources.iter().any(|(_, u)| u == url) {
                        continue;
                    }
                    let title = str_of(item, "title").filter(|t| !t.trim().is_empty());
                    sources.push((title.unwrap_or(url).to_string(), url.to_string()));
                }
            }
            // `{"type": "web_search_tool_result_error", "error_code": ...}`
            other => {
                error = Some(
                    str_of(other, "error_code")
                        .unwrap_or("unknown_error")
                        .to_string(),
                );
            }
        }
    }

    let answer = answer.trim();
    if answer.is_empty() && sources.is_empty() {
        return match error {
            Some(code) => Err(ProviderError::Request(format!(
                "web search failed: {}",
                describe_error(&code)
            ))),
            None => Ok("The search returned no results.".to_string()),
        };
    }

    let mut out = answer.to_string();
    if !sources.is_empty() {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str("## Sources\n");
        for (i, (title, url)) in sources.iter().take(MAX_SOURCES).enumerate() {
            out.push_str(&format!("{}. [{}]({url})\n", i + 1, link_text(title)));
        }
        if sources.len() > MAX_SOURCES {
            out.push_str(&format!("_(+{} more)_\n", sources.len() - MAX_SOURCES));
        }
    }
    let mut notes = Vec::new();
    if let Some(code) = error {
        notes.push(format!(
            "part of the search failed: {}",
            describe_error(&code)
        ));
    }
    match str_of(response, "stop_reason") {
        Some("pause_turn") => notes.push("the search was paused before it finished".to_string()),
        Some("max_tokens") => notes.push("the answer was cut off".to_string()),
        _ => {}
    }
    if !notes.is_empty() {
        out = out.trim_end().to_string();
        out.push_str(&format!("\n\n_Note: {}._", notes.join("; ")));
    }
    Ok(out.trim_end().to_string())
}

/// Keep link text on one line and free of brackets.
fn link_text(title: &str) -> String {
    title
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace('[', "(")
        .replace(']', ")")
}

/// Title/URL header plus the extracted page text, for each fetched page.
pub(super) fn format_fetch(response: &Value) -> Result<String, ProviderError> {
    let mut pages: Vec<String> = Vec::new();
    let mut error: Option<String> = None;
    for b in blocks(response)? {
        if str_of(b, "type") != Some("web_fetch_tool_result") {
            continue;
        }
        let content = &b["content"];
        match str_of(content, "type") {
            Some("web_fetch_tool_error") => {
                error = Some(
                    str_of(content, "error_code")
                        .unwrap_or("unknown_error")
                        .to_string(),
                );
            }
            _ => pages.push(format_page(content)),
        }
    }
    if pages.is_empty() {
        return Err(match error {
            Some(code) => {
                ProviderError::Request(format!("web fetch failed: {}", describe_error(&code)))
            }
            None => ProviderError::Protocol("the response contained no fetched page".into()),
        });
    }
    Ok(pages.join("\n\n---\n\n"))
}

fn format_page(result: &Value) -> String {
    let document = &result["content"];
    let url = str_of(result, "url").unwrap_or("(unknown URL)");
    let title = str_of(document, "title").filter(|t| !t.trim().is_empty());

    let mut out = format!("# {}\nURL: {url}\n", title.unwrap_or(url));
    if let Some(at) = str_of(result, "retrieved_at") {
        out.push_str(&format!("Retrieved: {at}\n"));
    }
    out.push('\n');

    let source = &document["source"];
    match str_of(source, "type") {
        Some("text") => out.push_str(&truncate_chars(str_of(source, "data").unwrap_or(""))),
        _ => out.push_str(&format!(
            "[Binary document ({}); its content cannot be shown as text.]",
            str_of(source, "media_type").unwrap_or("unknown type")
        )),
    }
    out
}

fn truncate_chars(text: &str) -> String {
    match text.char_indices().nth(MAX_FETCH_CHARS) {
        None => text.to_string(),
        Some((cut, _)) => format!(
            "{}\n\n[… {} more characters truncated]",
            &text[..cut],
            text[cut..].chars().count()
        ),
    }
}

/// Human-readable meaning of a web tool `error_code`.
fn describe_error(code: &str) -> String {
    let text = match code {
        "invalid_tool_input" | "invalid_input" => "the request was not valid",
        "url_too_long" => "the URL is too long",
        "url_not_allowed" => "the URL is not allowed",
        "url_not_accessible" => "the page could not be retrieved",
        "unsupported_content_type" => "the page's content type is not supported",
        "too_many_requests" => "rate limited, try again shortly",
        "max_uses_exceeded" => "the tool use limit was reached",
        "query_too_long" => "the query is too long",
        "unavailable" => "the web tool is temporarily unavailable",
        other => return other.to_string(),
    };
    format!("{text} ({code})")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn search_response() -> Value {
        json!({
            "id": "msg_1", "type": "message", "role": "assistant", "stop_reason": "end_turn",
            "content": [
                {"type": "text", "text": "I'll search for that."},
                {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
                 "input": {"query": "latest stable rust"}},
                {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [
                    {"type": "web_search_result", "url": "https://blog.rust-lang.org/a",
                     "title": "Announcing Rust 1.95.0", "encrypted_content": "EqgfC", "page_age": "Nov 20, 2026"},
                    {"type": "web_search_result", "url": "https://www.rust-lang.org/",
                     "title": "Rust [Programming]\n Language", "encrypted_content": "x", "page_age": null}
                ]},
                {"type": "text", "text": "The latest stable Rust is ", "citations": []},
                {"type": "text", "text": "1.95.0", "citations": [
                    {"type": "web_search_result_location", "url": "https://blog.rust-lang.org/a",
                     "title": "Announcing Rust 1.95.0", "encrypted_index": "Eo8B", "cited_text": "..."}]},
                {"type": "text", "text": ", released on Nov 20."}
            ]
        })
    }

    fn fetch_response() -> Value {
        json!({
            "type": "message", "stop_reason": "end_turn",
            "content": [
                {"type": "server_tool_use", "id": "srvtoolu_2", "name": "web_fetch",
                 "input": {"url": "https://blog.rust-lang.org/a"}},
                {"type": "web_fetch_tool_result", "tool_use_id": "srvtoolu_2", "content": {
                    "type": "web_fetch_result", "url": "https://blog.rust-lang.org/a",
                    "retrieved_at": "2026-12-01T10:00:00Z",
                    "content": {"type": "document", "title": "Announcing Rust 1.95.0",
                        "source": {"type": "text", "media_type": "text/plain",
                                   "data": "Rust 1.95.0 is out.\n\n- let chains\n- more"}}}},
                {"type": "text", "text": "done"}
            ]
        })
    }

    // ---- request bodies -----------------------------------------------------

    #[test]
    fn search_body_declares_the_server_tool_with_its_exact_name_and_limit() {
        let body = search_body("claude-sonnet-5-5", "rust release", false);
        assert_eq!(body["model"], "claude-sonnet-5-5");
        assert_eq!(
            body["tools"],
            json!([{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}])
        );
        assert_eq!(
            body["messages"],
            json!([{"role": "user", "content": "rust release"}])
        );
        assert_eq!(body["system"].as_array().unwrap().len(), 1);
        assert!(
            body.get("stream").is_none(),
            "a single non-streaming request"
        );
    }

    #[test]
    fn fetch_body_declares_the_server_tool_and_sends_only_the_url() {
        let body = fetch_body("m", "https://example.com/p?q=1", false);
        assert_eq!(
            body["tools"],
            json!([{"type": "web_fetch_20250910", "name": "web_fetch", "max_uses": 3}])
        );
        assert_eq!(
            body["messages"],
            json!([{"role": "user", "content": "https://example.com/p?q=1"}])
        );
    }

    #[test]
    fn oauth_requests_lead_with_the_claude_code_identity_block() {
        for body in [
            search_body("m", "q", true),
            fetch_body("m", "https://x", true),
        ] {
            let system = body["system"].as_array().unwrap();
            assert_eq!(system.len(), 2);
            assert_eq!(system[0]["text"], CLAUDE_CODE_IDENTITY);
        }
    }

    // ---- search formatting ----------------------------------------------------

    #[test]
    fn search_answer_is_the_text_after_the_last_result_followed_by_sources() {
        let out = format_search(&search_response()).unwrap();
        assert_eq!(
            out,
            "The latest stable Rust is 1.95.0, released on Nov 20.\n\n\
             ## Sources\n\
             1. [Announcing Rust 1.95.0](https://blog.rust-lang.org/a)\n\
             2. [Rust (Programming) Language](https://www.rust-lang.org/)"
        );
        assert!(
            !out.contains("I'll search"),
            "narration before the results is dropped"
        );
    }

    #[test]
    fn sources_are_deduplicated_across_searches_and_capped() {
        let results: Vec<Value> = (0..20)
            .map(|i| json!({"type": "web_search_result", "url": format!("https://e.com/{}", i % 18), "title": format!("T{i}")}))
            .collect();
        let response = json!({"content": [
            {"type": "web_search_tool_result", "content": results},
            {"type": "web_search_tool_result", "content": [
                {"type": "web_search_result", "url": "https://e.com/0", "title": "again"}]},
            {"type": "text", "text": "answer"},
        ]});
        let out = format_search(&response).unwrap();
        // 18 unique URLs, 15 listed, the rest counted.
        assert_eq!(out.matches("](https://e.com/").count(), 15, "{out}");
        assert!(out.contains("_(+3 more)_"), "{out}");
        assert!(out.contains("1. [T0](https://e.com/0)"));
    }

    #[test]
    fn a_missing_title_falls_back_to_the_url() {
        let response = json!({"content": [
            {"type": "web_search_tool_result", "content": [
                {"type": "web_search_result", "url": "https://e.com/x", "title": "  "}]},
            {"type": "text", "text": "a"}]});
        assert!(
            format_search(&response)
                .unwrap()
                .contains("[https://e.com/x](https://e.com/x)")
        );
    }

    #[test]
    fn search_errors_are_reported_and_partial_results_keep_a_note() {
        let failed = json!({"content": [
            {"type": "web_search_tool_result",
             "content": {"type": "web_search_tool_result_error", "error_code": "too_many_requests"}}]});
        let err = format_search(&failed).unwrap_err().to_string();
        assert!(
            err.contains("rate limited") && err.contains("too_many_requests"),
            "{err}"
        );

        let partial = json!({"content": [
            {"type": "web_search_tool_result", "content": [
                {"type": "web_search_result", "url": "https://e.com", "title": "E"}]},
            {"type": "web_search_tool_result",
             "content": {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"}},
            {"type": "text", "text": "Partial answer."}]});
        let out = format_search(&partial).unwrap();
        assert!(out.starts_with("Partial answer."));
        assert!(
            out.contains("_Note: part of the search failed: the tool use limit was reached"),
            "{out}"
        );
    }

    #[test]
    fn paused_or_truncated_searches_say_so_and_empty_ones_are_plain() {
        let mut r = search_response();
        r["stop_reason"] = json!("pause_turn");
        assert!(
            format_search(&r)
                .unwrap()
                .ends_with("_Note: the search was paused before it finished._")
        );
        r["stop_reason"] = json!("max_tokens");
        assert!(
            format_search(&r)
                .unwrap()
                .contains("the answer was cut off")
        );

        let empty = json!({"content": [{"type": "text", "text": "  "}]});
        assert_eq!(
            format_search(&empty).unwrap(),
            "The search returned no results."
        );
        assert!(matches!(
            format_search(&json!({"nope": 1})),
            Err(ProviderError::Protocol(_))
        ));
    }

    // ---- fetch formatting -----------------------------------------------------

    #[test]
    fn fetch_returns_title_url_metadata_and_the_page_text() {
        let out = format_fetch(&fetch_response()).unwrap();
        assert_eq!(
            out,
            "# Announcing Rust 1.95.0\nURL: https://blog.rust-lang.org/a\n\
             Retrieved: 2026-12-01T10:00:00Z\n\nRust 1.95.0 is out.\n\n- let chains\n- more"
        );
        assert!(
            !out.contains("done"),
            "the model's own reply is not part of the page"
        );
    }

    #[test]
    fn long_pages_are_truncated_with_a_count() {
        let mut r = fetch_response();
        let big = "x".repeat(MAX_FETCH_CHARS + 123);
        r["content"][1]["content"]["content"]["source"]["data"] = json!(big);
        let out = format_fetch(&r).unwrap();
        assert!(
            out.ends_with("[… 123 more characters truncated]"),
            "{}",
            &out[out.len() - 60..]
        );
        assert!(out.matches('x').count() == MAX_FETCH_CHARS);
    }

    #[test]
    fn truncation_never_splits_a_multibyte_character() {
        let big = "é".repeat(MAX_FETCH_CHARS + 5);
        let out = truncate_chars(&big);
        assert_eq!(out.matches('é').count(), MAX_FETCH_CHARS);
        assert!(out.contains("5 more characters"));
    }

    #[test]
    fn binary_documents_are_described_not_dumped() {
        let mut r = fetch_response();
        r["content"][1]["content"]["content"]["source"] =
            json!({"type": "base64", "media_type": "application/pdf", "data": "JVBERi0x"});
        let out = format_fetch(&r).unwrap();
        assert!(out.contains("Binary document (application/pdf)"), "{out}");
        assert!(!out.contains("JVBERi0x"));
    }

    #[test]
    fn fetch_errors_name_the_reason_and_missing_results_are_protocol_errors() {
        let failed = json!({"content": [
            {"type": "web_fetch_tool_result", "content": {
                "type": "web_fetch_tool_error", "error_code": "url_not_accessible"}}]});
        let err = format_fetch(&failed).unwrap_err().to_string();
        assert!(err.contains("the page could not be retrieved"), "{err}");

        let none = json!({"content": [{"type": "text", "text": "I cannot do that."}]});
        assert!(matches!(
            format_fetch(&none),
            Err(ProviderError::Protocol(_))
        ));
    }

    #[test]
    fn several_fetched_pages_are_separated() {
        let mut r = fetch_response();
        let second = r["content"][1].clone();
        r["content"].as_array_mut().unwrap().push(second);
        let out = format_fetch(&r).unwrap();
        assert_eq!(out.matches("\n\n---\n\n").count(), 1);
    }
}
