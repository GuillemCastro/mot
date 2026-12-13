//! Provider-tagged reasoning items.
//!
//! A reasoning item (with its `encrypted_content`) is stored whole in a
//! thinking block's `signature` as `openai:<provider-name>:<json>`. A provider
//! replays only signatures with its own tag, so history survives switching
//! providers without sending one account's encrypted reasoning to another.

/// The prefix `provider` puts on the signatures it produces.
pub(super) fn tag(provider: &str) -> String {
    format!("openai:{provider}:")
}

/// The reasoning item JSON if `stored` was produced by `provider`. `None` for
/// blocks from any other provider, which stay in history but are not replayed.
pub(super) fn own<'a>(stored: &'a str, provider: &str) -> Option<&'a str> {
    stored.strip_prefix(&tag(provider))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_provider_replays_only_its_own_tag() {
        assert_eq!(own("openai:work:{\"id\":1}", "work"), Some("{\"id\":1}"));
        assert_eq!(own("openai:work:{}", "openai"), None);
        assert_eq!(own("openai:openai:{}", "work"), None);
        assert_eq!(own("anthropic:work:SIG", "work"), None);
        assert_eq!(own("EqQBCgIYAhIM", "openai"), None);
    }

    #[test]
    fn names_with_colons_in_the_json_still_split_on_the_tag() {
        let stored = format!("{}{}", tag("a"), r#"{"x":"b:c"}"#);
        assert_eq!(own(&stored, "a"), Some(r#"{"x":"b:c"}"#));
        // `a` must not claim a provider whose name merely starts with it.
        assert_eq!(own(&format!("{}{{}}", tag("ab")), "a"), None);
    }
}
