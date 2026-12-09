//! Provider-tagged thinking signatures.
//!
//! A thinking block's `signature` is opaque and only valid for the provider that
//! produced it. Providers prefix what they store (`anthropic:<name>:<signature>`)
//! and replay only blocks that carry their own prefix, so history survives
//! switching between providers without sending one's signature to another.
//!
//! Sessions saved before tagging hold the bare signature; those belong to the
//! built-in `anthropic` provider.

use super::PROVIDER_ID;

/// The prefix `provider` puts on the signatures it produces.
pub(super) fn tag(provider: &str) -> String {
    format!("anthropic:{provider}:")
}

/// The bare signature if `stored` was produced by `provider`; `None` for blocks
/// from any other provider (they stay in history but are not replayed).
pub(super) fn own<'a>(stored: &'a str, provider: &str) -> Option<&'a str> {
    if let Some(bare) = stored.strip_prefix(&tag(provider)) {
        return Some(bare);
    }
    // Untagged, from before tagging: real signatures are base64 and never hold ':'.
    (provider == PROVIDER_ID && !stored.contains(':')).then_some(stored)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_provider_replays_only_its_own_tag() {
        assert_eq!(own("anthropic:work:SIG", "work"), Some("SIG"));
        assert_eq!(own("anthropic:work:SIG", "anthropic"), None);
        assert_eq!(own("anthropic:anthropic:SIG", "work"), None);
        assert_eq!(own("openai:work:SIG", "work"), None);
    }

    #[test]
    fn untagged_signatures_belong_to_the_builtin_provider() {
        assert_eq!(own("EqQBCgIYAhIM+/=", "anthropic"), Some("EqQBCgIYAhIM+/="));
        assert_eq!(own("EqQBCgIYAhIM", "work"), None);
    }

    #[test]
    fn tags_name_the_kind_and_the_instance() {
        assert_eq!(tag("work-claude"), "anthropic:work-claude:");
    }
}
