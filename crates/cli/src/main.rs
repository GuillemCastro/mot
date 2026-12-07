//! `mot` binary entrypoint: config, interactive TUI (default) and `--prompt` headless mode.

mod agents_md;
mod auth;
mod auth_service;
mod browser;
mod config;
mod headless;
mod interactive;
mod mcp;
mod models;
mod tools;
mod update;

use std::io::IsTerminal;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::builder::NonEmptyStringValueParser;
use clap::{Parser, Subcommand};
use mot_core::{CancellationToken, SessionStore, ThinkingLevel};
use mot_providers::anthropic::AnthropicProvider;
use mot_providers::{AuthFlow, CredentialStore};

use auth_service::AuthService;
use config::Config;
use headless::{Options, Status};

const DEFAULT_MODEL: &str = "claude-sonnet-5-5";
const DEFAULT_MAX_TURNS: u32 = 50;

/// mot: a fast, lightweight AI agent harness.
///
/// Without --prompt, opens the interactive terminal UI.
#[derive(Parser)]
#[command(name = "mot", version)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,

    /// Run this prompt non-interactively and stream the reply to stdout
    #[arg(short, long, value_parser = NonEmptyStringValueParser::new())]
    prompt: Option<String>,

    /// Model to use [default: claude-sonnet-5-5]
    #[arg(short, long, value_parser = NonEmptyStringValueParser::new())]
    model: Option<String>,

    /// Maximum model requests per run [default: 50]
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    max_turns: Option<u32>,

    /// Reasoning effort: off, low, medium or high [default: off]
    #[arg(long, value_name = "LEVEL")]
    thinking: Option<ThinkingLevel>,

    /// Write structured JSONL trace events to PATH (headless --prompt mode only)
    #[arg(long, value_name = "PATH", requires = "prompt")]
    trace: Option<PathBuf>,

    /// Reopen a previous session in the interactive UI
    #[arg(
        long,
        value_name = "SESSION_ID",
        conflicts_with = "prompt",
        value_parser = NonEmptyStringValueParser::new()
    )]
    resume: Option<String>,
}

#[derive(Subcommand)]
enum Command {
    /// List the models available from configured providers
    Models,
    /// Sign in to a provider; credentials go to the OS keyring
    Login {
        /// Provider id [default: anthropic]
        #[arg(value_parser = NonEmptyStringValueParser::new())]
        provider: Option<String>,
    },
    /// Remove stored credentials from the OS keyring
    Logout {
        /// Provider id [default: anthropic]
        #[arg(value_parser = NonEmptyStringValueParser::new())]
        provider: Option<String>,
        /// Remove the credentials of every provider
        #[arg(long, conflicts_with = "provider")]
        all: bool,
    },
    /// Inspect credentials
    Auth {
        #[command(subcommand)]
        command: AuthCommand,
    },
    /// Manage MCP servers
    Mcp {
        #[command(subcommand)]
        command: McpCommand,
    },
    /// Download and install the latest release over this binary
    Update {
        /// Only report whether a newer release exists
        #[arg(long)]
        check: bool,
    },
}

#[derive(Subcommand)]
enum McpCommand {
    /// List the configured MCP servers and whether they connect
    List,
    /// Sign in to a remote MCP server (OAuth) in the browser
    Login {
        /// Server name from mcp.toml
        #[arg(value_parser = NonEmptyStringValueParser::new())]
        server: String,
    },
}

#[derive(Subcommand)]
enum AuthCommand {
    /// Show where each provider's credentials come from (never prints secrets)
    Status,
}

fn main() -> ExitCode {
    match real_main() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("mot: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn real_main() -> Result<ExitCode> {
    let Cli {
        command,
        prompt,
        model,
        max_turns,
        thinking,
        trace,
        resume,
    } = Cli::parse();
    match (command, prompt) {
        (Some(Command::Models), _) => {
            let provider = AnthropicProvider::from_env();
            let status = runtime()?.block_on(models::run(
                &provider,
                &mut std::io::stdout(),
                &mut std::io::stderr(),
            ));
            Ok(exit_code(status))
        }
        (Some(Command::Login { provider }), _) => {
            let flow = AuthFlow::new(CredentialStore::os());
            runtime()?.block_on(auth::login(
                &flow,
                provider.as_deref(),
                &mut auth::Terminal,
                &|k| std::env::var(k).ok(),
                &mut std::io::stdout(),
            ))?;
            Ok(ExitCode::SUCCESS)
        }
        (Some(Command::Logout { provider, all }), _) => {
            let flow = AuthFlow::new(CredentialStore::os());
            auth::logout(
                &flow,
                provider.as_deref(),
                all,
                &|k| std::env::var(k).ok(),
                &mut std::io::stdout(),
            )?;
            Ok(ExitCode::SUCCESS)
        }
        (
            Some(Command::Auth {
                command: AuthCommand::Status,
            }),
            _,
        ) => {
            let flow = AuthFlow::new(CredentialStore::os());
            auth::status(
                &flow.auth_status(),
                auth::now_secs(),
                &mut std::io::stdout(),
            )?;
            Ok(ExitCode::SUCCESS)
        }
        (
            Some(Command::Mcp {
                command: McpCommand::List,
            }),
            _,
        ) => {
            let mcp = mcp::load()?;
            runtime()?.block_on(mcp::list(&mcp, &mut std::io::stdout()))?;
            Ok(ExitCode::SUCCESS)
        }
        (
            Some(Command::Mcp {
                command: McpCommand::Login { server },
            }),
            _,
        ) => {
            let mcp = mcp::load()?;
            runtime()?.block_on(mcp::login(&mcp, &server))?;
            Ok(ExitCode::SUCCESS)
        }
        (Some(Command::Update { check }), _) => {
            runtime()?.block_on(update::run(check, &mut std::io::stdout()))?;
            Ok(ExitCode::SUCCESS)
        }
        (None, Some(prompt)) => headless_mode(prompt, model, max_turns, thinking, trace),
        (None, None) => interactive_mode(model, max_turns, thinking, resume),
    }
}

/// `mot --prompt ...`: one turn, reply streamed to stdout.
fn headless_mode(
    prompt: String,
    model: Option<String>,
    max_turns: Option<u32>,
    thinking: Option<ThinkingLevel>,
    trace: Option<PathBuf>,
) -> Result<ExitCode> {
    let trace_writer: Option<Box<dyn std::io::Write + Send>> = match trace {
        Some(path) => {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("cannot create trace directory {}", parent.display())
                })?;
            }
            let file = std::fs::File::create(&path)
                .with_context(|| format!("cannot create trace file {}", path.display()))?;
            Some(Box::new(std::io::BufWriter::new(file)))
        }
        None => None,
    };
    let mut config = Config::load()?;
    let web = std::mem::take(&mut config.web);
    let (model, max_turns, thinking) = resolve(model, max_turns, thinking, config)?;
    let provider = Arc::new(AnthropicProvider::from_env());
    let cwd = std::env::current_dir().context("cannot determine working directory")?;
    let project = agents_md::load_project(&cwd);
    let registry = tools::build_registry(provider.clone(), &model, &web, project.read_roots)?;
    let mcp = mcp::load()?;
    let status = runtime()?.block_on(async {
        // Non-interactive runs wait for the servers so the model sees their tools.
        let mut registry = registry;
        if !mcp.is_empty() {
            let shared = Arc::new(tokio::sync::RwLock::new(registry));
            mcp.start(shared.clone());
            mcp.wait_ready().await;
            for s in mcp.list().await {
                match s.status {
                    mot_tools_mcp::ServerStatus::Failed(e) => {
                        eprintln!("mcp: {} failed to start: {e}", s.name)
                    }
                    mot_tools_mcp::ServerStatus::NeedsAuth => {
                        eprintln!(
                            "mcp: {} needs authentication (use /mcp in the TUI, or `mot mcp login {}` for OAuth servers)",
                            s.name, s.name
                        )
                    }
                    _ => {}
                }
            }
            registry = shared.read().await.clone();
        }
        let cancel = CancellationToken::new();
        spawn_ctrl_c_handler(cancel.clone());
        headless::run(
            provider,
            Options {
                prompt,
                model,
                max_turns,
                thinking,
                system: Some(system_prompt(&cwd)),
                context: project.message,
                registry,
                trace: trace_writer,
            },
            cancel,
            std::io::stdout(),
            std::io::stderr(),
        )
        .await
    });
    Ok(exit_code(status))
}

/// `mot` with no prompt: the terminal UI.
fn interactive_mode(
    model: Option<String>,
    max_turns: Option<u32>,
    thinking: Option<ThinkingLevel>,
    resume: Option<String>,
) -> Result<ExitCode> {
    if !(std::io::stdin().is_terminal() && std::io::stdout().is_terminal()) {
        bail!(
            "no --prompt given and stdin/stdout is not a terminal; \
             use `mot --prompt \"...\"` for non-interactive runs"
        );
    }
    let mut config = Config::load()?;
    let web = std::mem::take(&mut config.web);
    let (model, max_turns, thinking) = resolve(model, max_turns, thinking, config)?;
    let provider = Arc::new(AnthropicProvider::from_env());
    let cwd = std::env::current_dir().context("cannot determine working directory")?;
    let project = agents_md::load_project(&cwd);
    let registry = tools::build_registry(provider.clone(), &model, &web, project.read_roots)?;
    let auth = Arc::new(AuthService::new(
        Arc::new(AuthFlow::new(CredentialStore::os())),
        provider.clone(),
    ));
    let mcp = mcp::load()?;
    let store = SessionStore::default_location().context("cannot locate the session directory")?;

    // Two workers keep rendering responsive while the backend parses streams.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .context("cannot start async runtime")?;
    let outcome = runtime.block_on(interactive::run(
        provider,
        interactive::Options {
            model,
            max_turns,
            thinking,
            system: Some(system_prompt(&cwd)),
            context: project.message,
            skills: project.skills,
            registry,
            store,
            resume,
            cwd,
            auth: Some(auth),
            mcp: Some(mcp),
        },
    ));
    // Don't let a stray background task keep the process alive.
    runtime.shutdown_timeout(Duration::from_millis(500));
    let outcome = outcome?;
    if outcome.saved > 0 {
        println!(
            "Resume this session with: mot --resume {}",
            outcome.session_id
        );
    }
    Ok(ExitCode::SUCCESS)
}

/// Short instructions for the model; the tool schemas carry the details.
fn system_prompt(cwd: &std::path::Path) -> String {
    format!(
        "You are mot, a fast terminal coding agent. Working directory: {}.\n\
         Use the tools instead of guessing: grep and glob to find code, read to view files, \
         edit and write to change them, bash to run commands, web_search and web_fetch for \
         current information online. `read` and `grep` print \
         `line:hash` anchors; pass them to `edit` as start_anchor/end_anchor. Be concise.",
        cwd.display()
    )
}

/// Single-threaded runtime: no worker threads to spawn at startup.
fn runtime() -> Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("cannot start async runtime")
}

fn exit_code(status: Status) -> ExitCode {
    match status {
        Status::Ok => ExitCode::SUCCESS,
        Status::Cancelled => ExitCode::from(130),
        Status::Failed => ExitCode::FAILURE,
    }
}

/// First Ctrl+C cancels the run gracefully; a second one exits immediately.
fn spawn_ctrl_c_handler(cancel: CancellationToken) {
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            cancel.cancel();
            if tokio::signal::ctrl_c().await.is_ok() {
                std::process::exit(130);
            }
        }
    });
}

/// Precedence: command line, then config file, then built-in defaults.
fn resolve(
    cli_model: Option<String>,
    cli_max_turns: Option<u32>,
    cli_thinking: Option<ThinkingLevel>,
    config: Config,
) -> Result<(String, u32, ThinkingLevel)> {
    if config.max_turns == Some(0) {
        bail!("config: max_turns must be at least 1");
    }
    Ok((
        cli_model
            .or(config.model)
            .unwrap_or_else(|| DEFAULT_MODEL.to_string()),
        cli_max_turns
            .or(config.max_turns)
            .unwrap_or(DEFAULT_MAX_TURNS),
        cli_thinking.or(config.thinking).unwrap_or_default(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_definition_is_valid() {
        Cli::command().debug_assert();
    }

    #[test]
    fn flags_parse() {
        let cli =
            Cli::try_parse_from(["mot", "-p", "hi", "--model", "m1", "--max-turns", "3"]).unwrap();
        assert_eq!(cli.prompt.as_deref(), Some("hi"));
        assert!(cli.command.is_none());
        assert_eq!(cli.model.as_deref(), Some("m1"));
        assert_eq!(cli.max_turns, Some(3));
    }

    #[test]
    fn no_arguments_means_the_interactive_ui() {
        let cli = Cli::try_parse_from(["mot"]).unwrap();
        assert!(cli.prompt.is_none() && cli.command.is_none() && cli.resume.is_none());
        let cli = Cli::try_parse_from(["mot", "--model", "m"]).unwrap();
        assert!(cli.prompt.is_none());
    }

    #[test]
    fn zero_turns_and_empty_values_are_rejected() {
        assert!(Cli::try_parse_from(["mot", "-p", ""]).is_err());
        assert!(Cli::try_parse_from(["mot", "-p", "x", "--max-turns", "0"]).is_err());
        assert!(Cli::try_parse_from(["mot", "--resume", ""]).is_err());
    }

    #[test]
    fn resume_takes_a_session_id_and_excludes_prompt() {
        let cli = Cli::try_parse_from(["mot", "--resume", "0192abc-1f2e"]).unwrap();
        assert_eq!(cli.resume.as_deref(), Some("0192abc-1f2e"));
        assert!(Cli::try_parse_from(["mot", "--resume", "x", "-p", "hi"]).is_err());
        assert!(Cli::try_parse_from(["mot", "--resume"]).is_err());
    }

    #[test]
    fn system_prompt_names_the_workspace_and_the_anchor_workflow() {
        let p = system_prompt(std::path::Path::new("/work/proj"));
        assert!(p.contains("/work/proj"));
        for needle in ["grep", "read", "edit", "start_anchor"] {
            assert!(p.contains(needle), "{needle}");
        }
    }

    #[test]
    fn models_subcommand_needs_no_prompt() {
        let cli = Cli::try_parse_from(["mot", "models"]).unwrap();
        assert!(matches!(cli.command, Some(Command::Models)));
        assert!(cli.prompt.is_none());
    }

    #[test]
    fn precedence_is_cli_then_config_then_default() {
        let cfg = || Config {
            model: Some("from-config".into()),
            max_turns: Some(9),
            thinking: Some(ThinkingLevel::Low),
            ..Config::default()
        };
        assert_eq!(
            resolve(
                Some("from-cli".into()),
                Some(2),
                Some(ThinkingLevel::High),
                cfg()
            )
            .unwrap(),
            ("from-cli".into(), 2, ThinkingLevel::High)
        );
        assert_eq!(
            resolve(None, None, None, cfg()).unwrap(),
            ("from-config".into(), 9, ThinkingLevel::Low)
        );
        assert_eq!(
            resolve(None, None, None, Config::default()).unwrap(),
            ("claude-sonnet-5-5".into(), 50, ThinkingLevel::Off)
        );
    }

    #[test]
    fn thinking_flag_parses_levels_and_rejects_others() {
        let cli = Cli::try_parse_from(["mot", "--thinking", "medium"]).unwrap();
        assert_eq!(cli.thinking, Some(ThinkingLevel::Medium));
        assert!(Cli::try_parse_from(["mot", "--thinking", "extreme"]).is_err());
    }

    #[test]
    fn zero_max_turns_in_config_is_rejected() {
        let cfg = Config {
            max_turns: Some(0),
            ..Config::default()
        };
        assert!(resolve(None, None, None, cfg).is_err());
    }
}
