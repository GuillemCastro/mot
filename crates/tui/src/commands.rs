//! Slash commands: parsing and the autocomplete list.

use crate::SkillSummary;
use crate::fuzzy::{Match, filter};

pub struct CommandSpec {
    pub name: &'static str,
    pub description: &'static str,
}

pub const COMMANDS: [CommandSpec; 11] = [
    CommandSpec {
        name: "model",
        description: "Switch the active model",
    },
    CommandSpec {
        name: "thinking",
        description: "Show or set the thinking level (off, low, medium, high)",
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
        name: "skills",
        description: "List skills (activate one with /skill:<name> [message])",
    },
    CommandSpec {
        name: "mcp",
        description: "List MCP servers; enable, disable or re-authenticate them",
    },
    CommandSpec {
        name: "login",
        description: "Sign in to a provider (OAuth or API key)",
    },
    CommandSpec {
        name: "logout",
        description: "Remove a stored credential",
    },
    CommandSpec {
        name: "stats",
        description: "Show timing, token, cache and prompt burn stats",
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
    /// `/thinking [level]`: show the level, or set it.
    Thinking {
        arg: String,
    },
    Clear,
    Tools,
    Skills,
    Mcp,
    /// `/skill:<name> [message]`: load the skill for the model, then send
    /// `args` (if any) as the user's message.
    Skill {
        name: String,
        args: String,
    },
    Login,
    Logout,
    NerdStats,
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
        "thinking" => Input::Command(Command::Thinking {
            arg: args.to_string(),
        }),
        "clear" => Input::Command(Command::Clear),
        "tools" => Input::Command(Command::Tools),
        "skills" => Input::Command(Command::Skills),
        "mcp" => Input::Command(Command::Mcp),
        other if other.starts_with("skill:") => Input::Command(Command::Skill {
            name: other["skill:".len()..].to_string(),
            args: args.to_string(),
        }),
        "login" => Input::Command(Command::Login),
        "logout" => Input::Command(Command::Logout),
        "stats" => Input::Command(Command::NerdStats),
        "help" | "?" => Input::Command(Command::Help),
        "quit" | "exit" => Input::Command(Command::Quit),
        other => Input::Unknown(other.to_string()),
    }
}

/// One row of the slash popup: a built-in command or a `skill:<name>` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PopupItem {
    /// What follows the `/`: `model`, `skill:pdf`, ...
    pub name: String,
    pub description: String,
    /// Built-in commands run on Enter; skills are completed so a message can follow.
    pub builtin: bool,
}

/// Commands and `skill:<name>` entries matching what is typed after the `/`,
/// best first.
pub fn suggestions(query: &str, skills: &[SkillSummary]) -> Vec<(PopupItem, Match)> {
    let items: Vec<PopupItem> = COMMANDS
        .iter()
        .map(|c| PopupItem {
            name: c.name.to_string(),
            description: c.description.to_string(),
            builtin: true,
        })
        .chain(skills.iter().map(|s| PopupItem {
            name: format!("skill:{}", s.name),
            description: s.description.lines().next().unwrap_or("").to_string(),
            builtin: false,
        }))
        .collect();
    filter(query, &items, |i| i.name.clone())
        .into_iter()
        .map(|(i, m)| (items[i].clone(), m))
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
    fn thinking_takes_an_optional_level_argument() {
        assert_eq!(
            parse("/thinking"),
            Input::Command(Command::Thinking { arg: "".into() })
        );
        assert_eq!(
            parse("/thinking  high "),
            Input::Command(Command::Thinking { arg: "high".into() })
        );
    }

    #[test]
    fn mcp_parses() {
        assert_eq!(parse("/mcp"), Input::Command(Command::Mcp));
    }

    #[test]
    fn login_and_logout_parse() {
        assert_eq!(parse("/login"), Input::Command(Command::Login));
        assert_eq!(parse(" /logout "), Input::Command(Command::Logout));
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
        let names = |q: &str| -> Vec<String> {
            suggestions(q, &[])
                .into_iter()
                .map(|(c, _)| c.name)
                .collect()
        };
        assert_eq!(
            names(""),
            [
                "model", "thinking", "clear", "tools", "skills", "mcp", "login", "logout", "stats",
                "help", "quit"
            ]
        );
        assert_eq!(names("mo"), ["model"]);
        assert_eq!(names("cl"), ["clear"]);
        assert_eq!(names("hp"), ["help"]);
        assert_eq!(names("lo"), ["login", "logout"], "both match, prefix order");
        assert_eq!(names("logo"), ["logout"]);
        // "t" prefixes thinking and tools; it also occurs inside logout and quit, but ranks lower.
        let t = names("t");
        let has = |range: &[String], n: &str| range.iter().any(|x| x == n);
        assert!(has(&t[..2], "thinking") && has(&t[..2], "tools"));
        assert_eq!(t.len(), 5);
        assert!(has(&t, "quit") && has(&t, "logout"));
        assert!(names("zzz").is_empty());
    }

    #[test]
    fn skill_commands_carry_the_name_and_the_message() {
        assert_eq!(parse("/skills"), Input::Command(Command::Skills));
        assert_eq!(
            parse("/skill:pdf"),
            Input::Command(Command::Skill {
                name: "pdf".into(),
                args: "".into()
            })
        );
        assert_eq!(
            parse("/skill:pdf  merge a and b\nplease"),
            Input::Command(Command::Skill {
                name: "pdf".into(),
                args: "merge a and b\nplease".into()
            })
        );
    }
}
