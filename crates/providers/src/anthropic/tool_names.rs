//! Tool-name mapping for the Claude Code request fingerprint.
//!
//! Subscription OAuth requests carry Claude Code's PascalCase names for the
//! built-in coding tools. mot's tools are lowercase, so names are mapped on
//! the way out (tool definitions and replayed `tool_use` blocks) and back on
//! the way in. Any other name, such as `mcp__server__tool`, passes through.

use std::borrow::Cow;

/// `(mot name, wire name)`.
const NAMES: [(&str, &str); 6] = [
    ("read", "Read"),
    ("write", "Write"),
    ("edit", "Edit"),
    ("bash", "Bash"),
    ("grep", "Grep"),
    ("glob", "Glob"),
];

/// Outbound: `read` -> `Read`.
pub(super) fn to_wire(name: &str) -> Cow<'_, str> {
    match NAMES.iter().find(|(ours, _)| *ours == name) {
        Some((_, wire)) => Cow::Borrowed(wire),
        None => Cow::Borrowed(name),
    }
}

/// Inbound: `Read` -> `read`.
pub(super) fn from_wire(name: &str) -> Cow<'_, str> {
    match NAMES.iter().find(|(_, wire)| *wire == name) {
        Some((ours, _)) => Cow::Borrowed(ours),
        None => Cow::Borrowed(name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_names_round_trip() {
        for (ours, wire) in NAMES {
            assert_eq!(to_wire(ours), wire);
            assert_eq!(from_wire(wire), ours);
        }
    }

    #[test]
    fn other_names_pass_through_unchanged() {
        for n in [
            "mcp__fs__read",
            "use_skill",
            "Task",
            "READ",
            "web_search",
            "web_fetch",
            "",
        ] {
            assert_eq!(to_wire(n), n);
        }
        // Only exact PascalCase built-ins are mapped back; a lowercase name
        // coming from the server is already ours.
        assert_eq!(from_wire("read"), "read");
        assert_eq!(from_wire("mcp__fs__Read"), "mcp__fs__Read");
    }

    #[test]
    fn web_tool_names_are_never_remapped_in_either_direction() {
        for n in ["web_search", "web_fetch"] {
            assert_eq!(to_wire(n), n);
            assert_eq!(from_wire(n), n);
        }
    }
}
