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
mod provider_setup;
mod providers;
mod runtime_state;
mod tools;
mod update;
mod web;

use std::io::IsTerminal;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::builder::NonEmptyStringValueParser;
use clap::{Parser, Subcommand};
use mot_core::{CancellationToken, ModelRef, ProviderResolver, SessionStore, ThinkingLevel};
use mot_providers::{AuthFlow, CredentialStore};

use auth_service::AuthService;
use config::Config;
use headless::{Options, Status};
use providers::{NO_PROVIDERS, ProviderRegistry};
use web::WebSearch;

const DEFAULT_MAX_TURNS: u32 = 50;
const DEFAULT_MAX_PARALLEL_TOOLS: usize = 8;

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

    /// Model to use, as <provider>/<model>. Otherwise use config or the last-used model
    #[arg(short, long, value_parser = NonEmptyStringValueParser::new())]
    model: Option<String>,

    /// Maximum model requests per run [default: 50]
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    max_turns: Option<u32>,

    /// Reasoning effort: off, low, medium, high, xhigh or max. Otherwise use config or the saved level
    #[arg(long, value_name = "LEVEL")]
    thinking: Option<ThinkingLevel>,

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
        /// Provider name [default: anthropic]
        #[arg(value_parser = NonEmptyStringValueParser::new())]
        provider: Option<String>,
    },
    /// Remove stored credentials from the OS keyring
    Logout {
        /// Provider name [default: anthropic]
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
        resume,
    } = Cli::parse();
    match (command, prompt) {
        (Some(Command::Models), _) => {
            let providers = load_providers(&mut Config::load()?)?;
            let status = runtime()?.block_on(models::run(
                &providers,
                &mut std::io::stdout(),
                &mut std::io::stderr(),
            ));
            Ok(exit_code(status))
        }
        (Some(Command::Login { provider }), _) => {
            let providers = load_providers(&mut Config::load()?)?;
            let flow = AuthFlow::new(CredentialStore::os());
            runtime()?.block_on(auth::login(
                &flow,
                &providers,
                config::default_path().as_deref(),
                provider.as_deref(),
                std::io::stdin().is_terminal(),
                &mut auth::Terminal,
                &|k| std::env::var(k).ok(),
                &mut std::io::stdout(),
            ))?;
            Ok(ExitCode::SUCCESS)
        }
        (Some(Command::Logout { provider, all }), _) => {
            let providers = load_providers(&mut Config::load()?)?;
            let flow = AuthFlow::new(CredentialStore::os());
            auth::logout(
                &flow,
                &providers,
                provider.as_deref(),
                all,
                std::io::stdin().is_terminal(),
                &mut auth::Terminal,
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
            let providers = load_providers(&mut Config::load()?)?;
            let flow = AuthFlow::new(CredentialStore::os());
            auth::status(
                &flow.auth_status_for(&|k| std::env::var(k).ok(), &providers.configured()),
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
        (None, Some(prompt)) => headless_mode(prompt, model, max_turns, thinking),
        (None, None) => interactive_mode(model, max_turns, thinking, resume),
    }
}

/// `mot --prompt ...`: one turn, reply streamed to stdout.
fn headless_mode(
    prompt: String,
    model: Option<String>,
    max_turns: Option<u32>,
    thinking: Option<ThinkingLevel>,
) -> Result<ExitCode> {
    let mut config = Config::load()?;
    let providers = load_providers(&mut config)?;
    let mut runtime_state = runtime_state::RuntimeState::load(config::data_dir());
    let max_parallel_tools = config
        .max_parallel_tools
        .unwrap_or(DEFAULT_MAX_PARALLEL_TOOLS);
    let (model, max_turns, thinking) = resolve(
        model,
        max_turns,
        thinking,
        config,
        &providers,
        (None, runtime_state.last_model()),
        runtime_state.thinking(),
    )?;
    let model = model.with_context(|| {
        if providers.names().is_empty() {
            NO_PROVIDERS
        } else {
            "no model selected. Pass `--model <provider>/<model>` or choose one with `/model` in the TUI"
        }
    })?;
    let (_active, active_rx) = tokio::sync::watch::channel(model.clone());
    let web = Arc::new(WebSearch::new(providers.clone(), active_rx));
    let cwd = std::env::current_dir().context("cannot determine working directory")?;
    let project = agents_md::load_project(&cwd);
    let registry = tools::build_registry(web, project.read_roots);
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
        let status = headless::run(
            providers,
            Options {
                prompt,
                model: model.clone(),
                max_turns,
                max_parallel_tools,
                thinking,
                system: Some(system_prompt(&cwd)),
                context: project.message,
                registry,
            },
            cancel,
            std::io::stdout(),
            std::io::stderr(),
        )
        .await;
        if status == Status::Ok
            && let Err(e) = runtime_state.remember(Some(&model), Some(thinking)).await
        {
            eprintln!("cannot save runtime state: {e}");
        }
        status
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
    let providers = load_providers(&mut config)?;
    let runtime_state = runtime_state::RuntimeState::load(config::data_dir());
    let store = SessionStore::default_location().context("cannot locate the session directory")?;
    let resume = resume
        .map(|id| {
            let id = mot_core::SessionId::parse(&id)?;
            store
                .resume(&id)
                .with_context(|| format!("cannot resume session {id}"))
        })
        .transpose()?;
    let session_model = resume.as_ref().map(|(session, _)| &session.model);
    let max_parallel_tools = config
        .max_parallel_tools
        .unwrap_or(DEFAULT_MAX_PARALLEL_TOOLS);
    let (model, max_turns, thinking) = resolve(
        model,
        max_turns,
        thinking,
        config,
        &providers,
        (session_model, runtime_state.last_model()),
        runtime_state.thinking(),
    )?;
    // Until a model is chosen, the TUI refuses prompts and the web tools
    // have no active provider to prioritize.
    let (active, active_rx) = tokio::sync::watch::channel(
        model
            .clone()
            .unwrap_or_else(|| ModelRef::new("none", "none")),
    );
    let web = Arc::new(WebSearch::new(providers.clone(), active_rx));
    let cwd = std::env::current_dir().context("cannot determine working directory")?;
    let project = agents_md::load_project(&cwd);
    let registry = tools::build_registry(web, project.read_roots);
    let auth = Arc::new(AuthService::new(
        Arc::new(AuthFlow::new(CredentialStore::os())),
        providers.clone(),
        config::default_path(),
    ));
    let mcp = mcp::load()?;

    // Two workers keep rendering responsive while the backend parses streams.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .context("cannot start async runtime")?;
    let outcome = runtime.block_on(interactive::run(
        providers,
        active,
        interactive::Options {
            model,
            max_turns,
            max_parallel_tools,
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
        runtime_state,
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

/// The configured providers behind one `Provider`.
fn load_providers(config: &mut Config) -> Result<Arc<ProviderRegistry>> {
    Ok(Arc::new(ProviderRegistry::new(
        std::mem::take(&mut config.providers),
        CredentialStore::os(),
    )?))
}

/// Explicit choices win over the remembered model. Ignore stale preferences
/// for providers that are no longer configured without contacting any provider.
fn resolve(
    cli_model: Option<String>,
    cli_max_turns: Option<u32>,
    cli_thinking: Option<ThinkingLevel>,
    config: Config,
    providers: &ProviderRegistry,
    (session_model, last_model): (Option<&ModelRef>, Option<&ModelRef>),
    last_thinking: Option<ThinkingLevel>,
) -> Result<(Option<ModelRef>, u32, ThinkingLevel)> {
    if config.max_turns == Some(0) {
        bail!("config: max_turns must be at least 1");
    }
    if config.max_parallel_tools == Some(0) {
        bail!("config: max_parallel_tools must be at least 1");
    }
    let model = if let Some(model) = cli_model {
        Some(providers.check_model(&model, "--model")?)
    } else if let Some(model) = session_model {
        Some(providers.check_model(&model.to_string(), "saved session model").with_context(|| {
            format!("cannot use saved session model {model}. Pass --model <provider>/<model> to override it")
        })?)
    } else if let Some(model) = config.model {
        Some(providers.check_model(&model, "config.toml model")?)
    } else {
        last_model
            .filter(|m| providers.kind(&m.provider).is_some())
            .cloned()
    };
    Ok((
        model,
        cli_max_turns
            .or(config.max_turns)
            .unwrap_or(DEFAULT_MAX_TURNS),
        cli_thinking
            .or(config.thinking)
            .or(last_thinking)
            .unwrap_or_default(),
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

    fn providers() -> ProviderRegistry {
        let work = config::ProviderConfig {
            kind: config::Kind::Anthropic,
            base_url: None,
            api_key_env: None,
            web_search_model: None,
            web_search: None,
            wire_api: None,
            auth: None,
            models: Default::default(),
        };
        ProviderRegistry::new(
            [("work".to_string(), work)].into(),
            CredentialStore::with_backend(Arc::new(mot_providers::MemoryBackend::default())),
        )
        .unwrap()
    }

    #[test]
    fn precedence_is_cli_then_config_then_last_used_model() {
        let cfg = || Config {
            model: Some("work/from-config".into()),
            max_turns: Some(9),
            thinking: Some(ThinkingLevel::Low),
            ..Config::default()
        };
        let p = providers();
        let remembered = ModelRef::new("work", "from-history");
        assert_eq!(
            resolve(
                Some("work/from-cli".into()),
                Some(2),
                Some(ThinkingLevel::High),
                cfg(),
                &p,
                (
                    Some(&ModelRef::new("work", "from-session")),
                    Some(&remembered)
                ),
                Some(ThinkingLevel::Medium),
            )
            .unwrap(),
            (
                Some(ModelRef::new("work", "from-cli")),
                2,
                ThinkingLevel::High
            )
        );
        assert_eq!(
            resolve(
                None,
                None,
                None,
                cfg(),
                &p,
                (None, Some(&remembered)),
                Some(ThinkingLevel::Medium)
            )
            .unwrap(),
            (
                Some(ModelRef::new("work", "from-config")),
                9,
                ThinkingLevel::Low
            )
        );
        assert_eq!(
            resolve(
                None,
                None,
                None,
                Config::default(),
                &p,
                (None, Some(&remembered)),
                Some(ThinkingLevel::Medium)
            )
            .unwrap(),
            (Some(remembered.clone()), 50, ThinkingLevel::Medium)
        );
    }

    #[test]
    fn resumed_session_model_beats_config_and_global_state() {
        let session = ModelRef::new("work", "from-session");
        let global = ModelRef::new("work", "from-state");
        let config = || Config {
            model: Some("work/from-config".into()),
            ..Config::default()
        };
        let p = providers();
        let (model, ..) = resolve(
            None,
            None,
            None,
            config(),
            &p,
            (Some(&session), Some(&global)),
            None,
        )
        .unwrap();
        assert_eq!(model.as_ref(), Some(&session));

        let removed = ModelRef::new("removed", "from-session");
        let err = resolve(
            None,
            None,
            None,
            config(),
            &p,
            (Some(&removed), Some(&global)),
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("Pass --model"));
    }

    #[test]
    fn a_model_without_a_provider_is_an_error_naming_where_it_came_from() {
        let p = providers();
        let err = resolve(
            Some("claude-sonnet-5-5".into()),
            None,
            None,
            Config::default(),
            &p,
            (None, None),
            None,
        )
        .unwrap_err()
        .to_string();
        assert_eq!(
            err,
            "--model \"claude-sonnet-5-5\" has no provider. Use <provider>/<model>, \
             e.g. work/claude-sonnet-5-5"
        );

        let config = Config {
            model: Some("claude-sonnet-5-5".into()),
            ..Config::default()
        };
        let err = resolve(None, None, None, config, &p, (None, None), None)
            .unwrap_err()
            .to_string();
        assert!(
            err.starts_with("config.toml model \"claude-sonnet-5-5\" has no provider."),
            "{err}"
        );
    }

    #[test]
    fn an_unknown_provider_prefix_lists_the_configured_names() {
        let err = resolve(
            Some("antropic/x".into()),
            None,
            None,
            Config::default(),
            &providers(),
            (None, None),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("unknown provider \"antropic\"")
                && err.contains("Configured providers: work"),
            "{err}"
        );
    }

    #[test]
    fn with_no_provider_and_no_model_resolution_gives_none_for_the_tui_to_handle() {
        let empty = ProviderRegistry::new(
            Default::default(),
            CredentialStore::with_backend(Arc::new(mot_providers::MemoryBackend::default())),
        )
        .unwrap();
        let (model, _, thinking) = resolve(
            None,
            None,
            None,
            Config::default(),
            &empty,
            (None, None),
            None,
        )
        .unwrap();
        assert_eq!(thinking, ThinkingLevel::Off);
        assert_eq!(model, None);
    }

    #[test]
    fn a_fresh_custom_endpoint_does_not_pick_a_chat_model() {
        let config: Config = toml::from_str(
            "[providers.local]\nkind = 'openai'\nbase_url = 'http://127.0.0.1:11434/v1'\n",
        )
        .unwrap();
        let providers = ProviderRegistry::new(
            config.providers.clone(),
            CredentialStore::with_backend(Arc::new(mot_providers::MemoryBackend::default())),
        )
        .unwrap();
        let removed = ModelRef::new("old-provider", "old-model");
        for last in [None, Some(&removed)] {
            let config = Config {
                providers: config.providers.clone(),
                ..Config::default()
            };
            let (model, ..) =
                resolve(None, None, None, config, &providers, (None, last), None).unwrap();
            assert_eq!(model, None);
        }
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
        assert!(resolve(None, None, None, cfg, &providers(), (None, None), None).is_err());
    }

    #[test]
    fn zero_max_parallel_tools_in_config_is_rejected() {
        let cfg = Config {
            max_parallel_tools: Some(0),
            ..Config::default()
        };
        assert!(resolve(None, None, None, cfg, &providers(), (None, None), None).is_err());
    }
}
