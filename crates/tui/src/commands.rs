//! Slash commands: parsing and the autocomplete list.

use mot_core::ThinkingLevel;

use crate::SkillSummary;
use crate::fuzzy::{Match, filter};

/// What the popup offers once a command's name and a space are typed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgSource {
    None,
    ThinkingLevels,
}

pub struct CommandSpec {
    pub name: &'static str,
    /// Other names that run the same command. Suggested only once typed.
    pub aliases: &'static [&'static str],
    pub description: &'static str,
    pub args: ArgSource,
}

pub static COMMANDS: [CommandSpec; 12] = [
    CommandSpec {
        name: "model",
        aliases: &["switch"],
        description: "Switch the active model",
        args: ArgSource::None,
    },
    CommandSpec {
        name: "thinking",
        aliases: &[],
        description: "Set the thinking level",
        args: ArgSource::ThinkingLevels,
    },
    CommandSpec {
        name: "clear",
        aliases: &["new"],
        description: "Clear the conversation and start a new session",
        args: ArgSource::None,
    },
    CommandSpec {
        name: "compact",
        aliases: &[],
        description: "Summarize older messages to free context (/compact [focus])",
        args: ArgSource::None,
    },
    CommandSpec {
        name: "tools",
        aliases: &[],
        description: "List the registered tools",
        args: ArgSource::None,
    },
    CommandSpec {
        name: "skills",
        aliases: &[],
        description: "List skills (activate one with /skill:<name> [message])",
        args: ArgSource::None,
    },
    CommandSpec {
        name: "mcp",
        aliases: &[],
        description: "List MCP servers; enable, disable or re-authenticate them",
        args: ArgSource::None,
    },
    CommandSpec {
        name: "login",
        aliases: &[],
        description: "Sign in to a provider (OAuth or API key)",
        args: ArgSource::None,
    },
    CommandSpec {
        name: "logout",
        aliases: &[],
        description: "Remove a stored credential",
        args: ArgSource::None,
    },
    CommandSpec {
        name: "stats",
        aliases: &[],
        description: "Show timing, token, cache and prompt burn stats",
        args: ArgSource::None,
    },
    CommandSpec {
        name: "help",
        aliases: &[],
        description: "Show commands and key bindings",
        args: ArgSource::None,
    },
    CommandSpec {
        name: "quit",
        aliases: &["exit"],
        description: "Exit mot",
        args: ArgSource::None,
    },
];

/// The command called `name`, by its own name or an alias.
fn find(name: &str) -> Option<&'static CommandSpec> {
    COMMANDS
        .iter()
        .find(|c| c.name == name || c.aliases.contains(&name))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    /// `/model [filter]`: open the picker, optionally pre-filtered.
    Model {
        query: String,
    },
    /// `/thinking <level>`: set the level.
    Thinking {
        arg: String,
    },
    Clear,
    /// `/compact [focus]`: summarize the older part of the conversation.
    Compact {
        focus: String,
    },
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
    match find(name).map_or(name, |c| c.name) {
        "model" => Input::Command(Command::Model {
            query: args.to_string(),
        }),
        "thinking" => Input::Command(Command::Thinking {
            arg: args.to_string(),
        }),
        "clear" => Input::Command(Command::Clear),
        "compact" => Input::Command(Command::Compact {
            focus: args.to_string(),
        }),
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
        "quit" => Input::Command(Command::Quit),
        other => Input::Unknown(other.to_string()),
    }
}

/// What a popup row stands for, which decides what Enter does with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PopupKind {
    /// Runs on Enter, or opens its argument list if it has one.
    Command(ArgSource),
    /// Completed on Enter so a message can follow.
    Skill,
    /// A value for the named command: Enter runs the command with it.
    Argument(&'static str),
}

/// One row of the slash popup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PopupItem {
    /// `model`, `skill:pdf`, or an argument value such as `high`.
    pub name: String,
    pub description: String,
    pub kind: PopupKind,
}

impl PopupItem {
    /// Composer text with this row filled in.
    pub fn completed(&self) -> String {
        match self.kind {
            PopupKind::Command(_) | PopupKind::Skill => format!("/{} ", self.name),
            PopupKind::Argument(command) => format!("/{command} {}", self.name),
        }
    }
}

/// Commands and `skill:<name>` entries matching what is typed after the `/`,
/// best first. Aliases are listed only when the query is a prefix of one.
pub fn suggestions(query: &str, skills: &[SkillSummary]) -> Vec<(PopupItem, Match)> {
    let typed = query.to_lowercase();
    let row = |c: &CommandSpec, name: &str| PopupItem {
        name: name.to_string(),
        description: c.description.to_string(),
        kind: PopupKind::Command(c.args),
    };
    let aliases = COMMANDS
        .iter()
        .flat_map(|c| c.aliases.iter().map(move |a| (c, *a)))
        .filter(|(_, a)| !typed.is_empty() && a.starts_with(&typed));
    let items: Vec<PopupItem> = COMMANDS
        .iter()
        .map(|c| row(c, c.name))
        .chain(aliases.map(|(c, a)| row(c, a)))
        .chain(skills.iter().map(|s| PopupItem {
            name: format!("skill:{}", s.name),
            description: s.description.lines().next().unwrap_or("").to_string(),
            kind: PopupKind::Skill,
        }))
        .collect();
    rank(query, &items)
}

/// Values for `command`'s argument matching `query`, best first. Empty for
/// commands without an argument list.
pub fn argument_suggestions(
    command: &str,
    query: &str,
    thinking: ThinkingLevel,
) -> Vec<(PopupItem, Match)> {
    let Some(spec) = find(command) else {
        return Vec::new();
    };
    let items: Vec<PopupItem> = match spec.args {
        ArgSource::None => return Vec::new(),
        ArgSource::ThinkingLevels => ThinkingLevel::ALL
            .into_iter()
            .map(|level| {
                let current = if level == thinking { " (current)" } else { "" };
                PopupItem {
                    name: level.to_string(),
                    description: format!("{}{current}", describe(level)),
                    kind: PopupKind::Argument(spec.name),
                }
            })
            .collect(),
    };
    rank(query, &items)
}

fn describe(level: ThinkingLevel) -> &'static str {
    match level {
        ThinkingLevel::Off => "No extended reasoning",
        ThinkingLevel::Low => "Light reasoning",
        ThinkingLevel::Medium => "Moderate reasoning",
        ThinkingLevel::High => "Deep reasoning",
        ThinkingLevel::XHigh => "Extra deep reasoning",
        ThinkingLevel::Max => "Maximum reasoning",
    }
}

fn rank(query: &str, items: &[PopupItem]) -> Vec<(PopupItem, Match)> {
    filter(query, items, |i| i.name.clone())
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
    fn aliases_run_their_command_and_keep_its_arguments() {
        assert_eq!(parse("/new"), Input::Command(Command::Clear));
        assert_eq!(parse("/exit"), Input::Command(Command::Quit));
        assert_eq!(
            parse("/switch sonnet"),
            Input::Command(Command::Model {
                query: "sonnet".into()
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
                "model", "thinking", "clear", "compact", "tools", "skills", "mcp", "login",
                "logout", "stats", "help", "quit"
            ]
        );
        assert_eq!(names("mo"), ["model"]);
        assert_eq!(names("cl"), ["clear"]);
        assert_eq!(names("hp"), ["help"]);
        assert_eq!(names("ne"), ["new"], "aliases appear once typed");
        assert_eq!(names("sw"), ["switch"]);
        assert_eq!(names("ex"), ["exit"]);
        assert_eq!(names("lo"), ["login", "logout"], "both match, prefix order");
        assert_eq!(names("logo"), ["logout"]);
        // "t" prefixes thinking and tools; it also occurs inside compact, logout and quit, but ranks lower.
        let t = names("t");
        let has = |range: &[String], n: &str| range.iter().any(|x| x == n);
        assert!(has(&t[..2], "thinking") && has(&t[..2], "tools"));
        assert_eq!(t.len(), 6);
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
