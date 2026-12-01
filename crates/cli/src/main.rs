//! `mot` binary entrypoint: config, `--prompt` headless mode.

mod config;
mod headless;
mod models;

use std::process::ExitCode;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use clap::builder::NonEmptyStringValueParser;
use clap::{Parser, Subcommand};
use mot_core::{CancellationToken, ToolRegistry};
use mot_providers::anthropic::AnthropicProvider;
use mot_tools_coding::register_coding_tools;

use config::Config;
use headless::{Options, Status};

const DEFAULT_MODEL: &str = "claude-sonnet-5-5";
const DEFAULT_MAX_TURNS: u32 = 50;

/// mot: a fast, lightweight AI agent harness.
#[derive(Parser)]
#[command(name = "mot", version, subcommand_negates_reqs = true)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,

    /// Run this prompt non-interactively and stream the reply to stdout
    #[arg(short, long, required = true, value_parser = NonEmptyStringValueParser::new())]
    prompt: Option<String>,

    /// Model to use [default: claude-sonnet-5-5]
    #[arg(short, long, value_parser = NonEmptyStringValueParser::new())]
    model: Option<String>,

    /// Maximum model requests per run [default: 50]
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    max_turns: Option<u32>,
}

#[derive(Subcommand)]
enum Command {
    /// List the models available from configured providers
    Models,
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
    let cli = Cli::parse();
    match cli.command {
        Some(Command::Models) => {
            let provider = AnthropicProvider::from_env()?;
            let status = runtime()?.block_on(models::run(
                &provider,
                &mut std::io::stdout(),
                &mut std::io::stderr(),
            ));
            Ok(exit_code(status))
        }
        None => {
            let Some(prompt) = cli.prompt else {
                bail!("--prompt is required");
            };
            let config = Config::load()?;
            let (model, max_turns) = resolve(cli.model, cli.max_turns, config)?;
            let provider = AnthropicProvider::from_env()?;
            let mut registry = ToolRegistry::new();
            register_coding_tools(&mut registry);
            let cwd = std::env::current_dir().context("cannot determine working directory")?;
            let status = runtime()?.block_on(async {
                let cancel = CancellationToken::new();
                spawn_ctrl_c_handler(cancel.clone());
                headless::run(
                    Arc::new(provider),
                    Options {
                        prompt,
                        model,
                        max_turns,
                        system: Some(system_prompt(&cwd)),
                        registry,
                    },
                    cancel,
                    std::io::stdout(),
                    std::io::stderr(),
                )
                .await
            });
            Ok(exit_code(status))
        }
    }
}

/// Short instructions for the model; the tool schemas carry the details.
fn system_prompt(cwd: &std::path::Path) -> String {
    format!(
        "You are mot, a fast terminal coding agent. Working directory: {}.\n\
         Use the tools instead of guessing: grep and glob to find code, read to view files, \
         edit and write to change them, bash to run commands. `read` and `grep` print \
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
    config: Config,
) -> Result<(String, u32)> {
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
    fn prompt_is_required_and_zero_turns_or_empty_prompt_rejected() {
        assert!(Cli::try_parse_from(["mot"]).is_err());
        assert!(Cli::try_parse_from(["mot", "--model", "m"]).is_err());
        assert!(Cli::try_parse_from(["mot", "-p", ""]).is_err());
        assert!(Cli::try_parse_from(["mot", "-p", "x", "--max-turns", "0"]).is_err());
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
        };
        assert_eq!(
            resolve(Some("from-cli".into()), Some(2), cfg()).unwrap(),
            ("from-cli".into(), 2)
        );
        assert_eq!(
            resolve(None, None, cfg()).unwrap(),
            ("from-config".into(), 9)
        );
        assert_eq!(
            resolve(None, None, Config::default()).unwrap(),
            ("claude-sonnet-5-5".into(), 50)
        );
    }

    #[test]
    fn zero_max_turns_in_config_is_rejected() {
        let cfg = Config {
            model: None,
            max_turns: Some(0),
        };
        assert!(resolve(None, None, cfg).is_err());
    }
}
