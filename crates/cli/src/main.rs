//! `mot` binary entrypoint: config, `--prompt` headless mode.

mod config;
mod headless;

use std::process::ExitCode;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use clap::Parser;
use clap::builder::NonEmptyStringValueParser;
use mot_core::CancellationToken;
use mot_providers::anthropic::AnthropicProvider;

use config::Config;
use headless::{Options, Status};

const DEFAULT_MODEL: &str = "claude-sonnet-4-6";
const DEFAULT_MAX_TURNS: u32 = 50;

/// mot: a fast, lightweight AI agent harness.
#[derive(Parser)]
#[command(name = "mot", version)]
struct Cli {
    /// Run this prompt non-interactively and stream the reply to stdout
    #[arg(short, long, required = true, value_parser = NonEmptyStringValueParser::new())]
    prompt: String,

    /// Model to use [default: claude-sonnet-4-6]
    #[arg(short, long, value_parser = NonEmptyStringValueParser::new())]
    model: Option<String>,

    /// Maximum model requests per run [default: 50]
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    max_turns: Option<u32>,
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
    let config = Config::load()?;
    let (model, max_turns) = resolve(cli.model, cli.max_turns, config)?;
    let provider = AnthropicProvider::from_env()?;

    // Single-threaded runtime: no worker threads to spawn at startup.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("cannot start async runtime")?;
    let status = runtime.block_on(async {
        let cancel = CancellationToken::new();
        spawn_ctrl_c_handler(cancel.clone());
        headless::run(
            Arc::new(provider),
            Options {
                prompt: cli.prompt,
                model,
                max_turns,
            },
            cancel,
            std::io::stdout(),
            std::io::stderr(),
        )
        .await
    });
    Ok(match status {
        Status::Ok => ExitCode::SUCCESS,
        Status::Cancelled => ExitCode::from(130),
        Status::Failed => ExitCode::FAILURE,
    })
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
        assert_eq!(cli.prompt, "hi");
        assert_eq!(cli.model.as_deref(), Some("m1"));
        assert_eq!(cli.max_turns, Some(3));
    }

    #[test]
    fn prompt_is_required_and_zero_turns_or_empty_prompt_rejected() {
        assert!(Cli::try_parse_from(["mot"]).is_err());
        assert!(Cli::try_parse_from(["mot", "-p", ""]).is_err());
        assert!(Cli::try_parse_from(["mot", "-p", "x", "--max-turns", "0"]).is_err());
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
            ("claude-sonnet-4-6".into(), 50)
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
