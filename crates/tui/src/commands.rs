//! Slash commands: parsing and the autocomplete list.

use crate::fuzzy::{Match, filter};

pub struct CommandSpec {
    pub name: &'static str,
    pub description: &'static str,
}

pub const COMMANDS: [CommandSpec; 5] = [
    CommandSpec {
        name: "model",
        description: "Switch the active model",
    },
    CommandSpec {
        name: "clear",
        description: "Clear the conversation and start a new session",
    },
    CommandSpec {
        name: "tools",
        description: "List the registered tools",
    },
    CommandSpec {
        name: "help",
        description: "Show commands and key bindings",
    },
    CommandSpec {
        name: "quit",
        description: "Exit mot",
    },
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    /// `/model [filter]`: open the picker, optionally pre-filtered.
    Model {
        query: String,
    },
    Clear,
    Tools,
    Help,
    Quit,
}

/// What a submitted line means.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Input {
    /// A normal message for the agent.
    Message(String),
    Command(Command),
    /// Starts with `/` but names no command.
    Unknown(String),
}

/// Classify a submitted line. A leading `//` sends a literal `/...` message.
pub fn parse(line: &str) -> Input {
    let trimmed = line.trim();
    if let Some(rest) = trimmed.strip_prefix("//") {
        return Input::Message(format!("/{rest}"));
    }
    let Some(body) = trimmed.strip_prefix('/') else {
        return Input::Message(line.trim_end().to_string());
    };
    let (name, args) = match body.split_once(char::is_whitespace) {
        Some((name, args)) => (name, args.trim()),
        None => (body, ""),
    };
    match name {
        "model" => Input::Command(Command::Model {
            query: args.to_string(),
        }),
        "clear" => Input::Command(Command::Clear),
        "tools" => Input::Command(Command::Tools),
        "help" | "?" => Input::Command(Command::Help),
        "quit" | "exit" => Input::Command(Command::Quit),
        other => Input::Unknown(other.to_string()),
    }
}

/// Commands matching what is typed after the `/`, best first.
pub fn suggestions(query: &str) -> Vec<(&'static CommandSpec, Match)> {
    filter(query, &COMMANDS, |c| c.name.to_string())
        .into_iter()
        .map(|(i, m)| (&COMMANDS[i], m))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_text_is_a_message() {
        assert_eq!(parse("hello there"), Input::Message("hello there".into()));
        assert_eq!(
            parse("fix /etc/hosts"),
            Input::Message("fix /etc/hosts".into())
        );
        // Trailing whitespace is dropped, internal newlines are kept.
        assert_eq!(parse("a\nb  \n"), Input::Message("a\nb".into()));
    }

    #[test]
    fn known_commands_parse_with_and_without_arguments() {
        assert_eq!(parse("/clear"), Input::Command(Command::Clear));
        assert_eq!(parse("  /tools "), Input::Command(Command::Tools));
        assert_eq!(parse("/help"), Input::Command(Command::Help));
        assert_eq!(parse("/quit"), Input::Command(Command::Quit));
        assert_eq!(parse("/exit"), Input::Command(Command::Quit));
        assert_eq!(
            parse("/model"),
            Input::Command(Command::Model { query: "".into() })
        );
        assert_eq!(
            parse("/model  son net "),
            Input::Command(Command::Model {
                query: "son net".into()
            })
        );
    }

    #[test]
    fn unknown_commands_are_reported_not_sent_to_the_model() {
        assert_eq!(parse("/nope arg"), Input::Unknown("nope".into()));
        assert_eq!(parse("/"), Input::Unknown("".into()));
    }

    #[test]
    fn double_slash_escapes_a_literal_slash_message() {
        assert_eq!(
            parse("//usr/bin is where?"),
            Input::Message("/usr/bin is where?".into())
        );
    }

    #[test]
    fn suggestions_fuzzy_filter_and_rank() {
        let names = |q: &str| -> Vec<&str> { suggestions(q).iter().map(|(c, _)| c.name).collect() };
        assert_eq!(names(""), ["model", "clear", "tools", "help", "quit"]);
        assert_eq!(names("mo"), ["model"]);
        assert_eq!(names("cl"), ["clear"]);
        assert_eq!(names("hp"), ["help"]);
        // "t" is a prefix of tools; it also occurs inside quit, but ranks lower.
        assert_eq!(names("t"), ["tools", "quit"]);
        assert!(names("zzz").is_empty());
    }
}
