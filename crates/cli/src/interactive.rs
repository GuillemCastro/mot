//! Interactive mode: owns the agent loop and session, and serves the TUI.
//!
//! `mot-tui` only sees `AgentEvent`s going out and `UiCommand`s coming in;
//! everything else (provider, tools, persistence, model choice) lives here.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use mot_core::{
    AgentConfig, AgentEvent, AgentLoop, CancellationToken, CompactionConfig, LogEntry, Message,
    ModelRef, ProviderResolver, RuntimeSettings, SessionId, SessionStore, SessionWriter,
    ThinkingLevel, ToolRegistry,
};
use mot_skills::Skill;
use mot_tools_mcp::{McpManager, ServerInfo, ServerStatus};
use mot_tui::{McpAction, McpEntry, McpStatus, SkillSummary, TuiConfig, UiCommand};

use crate::auth_service::AuthService;
use crate::runtime_state::RuntimeState;
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::{RwLock, oneshot, watch};
use tokio::task::{JoinError, JoinHandle};

pub struct Options {
    /// `None` until a model has been selected.
    pub model: Option<ModelRef>,
    pub max_parallel_tools: std::num::NonZeroUsize,
    pub thinking: ThinkingLevel,
    pub system: Option<String>,
    /// Project instructions seeding every new session, right after the system prompt.
    pub context: Option<Message>,
    /// Skills `/skill:<name>` can activate.
    pub skills: Vec<Skill>,
    /// Serves `/compact`.
    pub compaction: Option<CompactionConfig>,
    pub registry: ToolRegistry,
    pub store: SessionStore,
    /// Session to continue instead of starting a new one.
    pub resume: Option<(mot_core::Session, SessionWriter)>,
    pub cwd: PathBuf,
    /// Serves `/login` and `/logout`; `None` when credentials are not managed here.
    pub auth: Option<Arc<AuthService>>,
    /// Serves `/mcp`; its tools are registered into the registry in the background.
    pub mcp: Option<Arc<McpManager>>,
}

fn mcp_entry(info: ServerInfo) -> McpEntry {
    McpEntry {
        name: info.name,
        status: match info.status {
            ServerStatus::Disabled => McpStatus::Disabled,
            ServerStatus::Connecting => McpStatus::Connecting,
            ServerStatus::Connected => McpStatus::Connected,
            ServerStatus::NeedsAuth => McpStatus::NeedsAuth,
            ServerStatus::Authorizing { url } => McpStatus::Authorizing(url),
            ServerStatus::Failed(e) => McpStatus::Failed(e),
        },
        tools: info.tools,
        command: info.command,
        auth_env: info.auth_env,
        oauth: info.oauth,
    }
}

/// What is left of the session when the UI closes.
pub struct Outcome {
    pub session_id: String,
    /// Messages in the session file; `0` means it was removed.
    pub saved: usize,
}

/// `active` follows the conversation's model, for whoever needs to know which
/// provider is in use (the web tools ask it first).
pub async fn run(
    providers: Arc<dyn ProviderResolver>,
    active: watch::Sender<ModelRef>,
    opts: Options,
    runtime_state: RuntimeState,
) -> Result<Outcome> {
    // A new session is seeded with the project instructions but writes them
    // to disk only with its first message, so an unused session leaves no file.
    let last_request = opts
        .resume
        .as_ref()
        .and_then(|(s, _)| Some((s.model.clone(), s.last_active?)));
    let (session_id, history, transcript, writer, saved) = match opts.resume {
        Some((session, writer)) => {
            let saved = session.messages.len();
            let transcript = session.messages;
            let history = session.compacted.unwrap_or_else(|| transcript.clone());
            (session.header.id, history, transcript, writer, saved)
        }
        None => {
            let id = SessionId::new();
            let writer = opts
                .store
                .create(&id, &opts.cwd)
                .context("cannot create a session file")?;
            let history: Vec<Message> = opts.context.iter().cloned().collect();
            (id, history.clone(), history, writer, 0)
        }
    };

    let (event_tx, event_rx) = mpsc::unbounded_channel();
    let (command_tx, command_rx) = mpsc::unbounded_channel();
    let auth_entries = match &opts.auth {
        Some(auth) => auth.entries().await,
        None => Vec::new(),
    };
    let tui_config = TuiConfig {
        model: opts.model.clone(),
        session_id: session_id.to_string(),
        thinking: opts.thinking,
        cwd: opts.cwd.clone(),
        history: transcript,
        auth: auth_entries,
        kinds: crate::auth_service::provider_kinds(),
        skills: opts
            .skills
            .iter()
            .map(|s| SkillSummary {
                name: s.name.clone(),
                description: s.description.clone(),
                path: s.path.clone(),
            })
            .collect(),
    };
    let registry = Arc::new(RwLock::new(opts.registry));
    if let Some(mcp) = &opts.mcp {
        mcp.start(registry.clone());
    }
    let mut config = AgentConfig::new();
    config.max_parallel_tools = opts.max_parallel_tools;
    config.spill_dir = crate::tools::spill_dir();
    config.system = opts.system;
    config.compaction = opts.compaction;
    config.cwd = opts.cwd;
    let mut settings = RuntimeSettings::new(opts.model.unwrap_or_else(|| active.borrow().clone()));
    settings.thinking = opts.thinking;
    let agent = Arc::new(AgentLoop::new(
        session_id,
        providers.clone(),
        registry.clone(),
        event_tx.clone(),
        config.clone(),
        settings,
    ));
    if let Some((model, at)) = last_request {
        agent.set_last_request(model, at);
    }
    let backend = Backend {
        providers,
        active,
        auth: opts.auth,
        mcp: opts.mcp.clone(),
        registry,
        skills: opts.skills,
        store: opts.store,
        saved,
        writer,
        history,
        agent,
        config,
        context: opts.context,
        events: event_tx,
        cancel: CancellationToken::new(),
        unsaved: mpsc::unbounded_channel().1,
        runtime_state,
    };
    let backend = tokio::spawn(backend.serve(command_rx));

    // `run` owns the command sender: when the UI returns, the backend sees the
    // channel close, cancels any running turn and finishes.
    let ui = mot_tui::run(tui_config, event_rx, command_tx).await;
    let outcome = backend.await.context("backend task failed")?;
    if let Some(mcp) = &opts.mcp {
        mcp.shutdown().await;
    }
    ui.context("terminal error")?;
    Ok(outcome)
}

struct Backend {
    providers: Arc<dyn ProviderResolver>,
    /// Mirrors the agent's model for the web tools.
    active: watch::Sender<ModelRef>,
    auth: Option<Arc<AuthService>>,
    mcp: Option<Arc<McpManager>>,
    registry: Arc<RwLock<ToolRegistry>>,
    skills: Vec<Skill>,
    store: SessionStore,
    writer: SessionWriter,
    /// Messages in the session file.
    saved: usize,
    history: Vec<Message>,
    /// The conversation's agent: it owns the session id and the live model and
    /// thinking settings. `/clear` replaces it.
    agent: Arc<AgentLoop>,
    /// Template for the agent a new session gets.
    config: AgentConfig,
    /// Seeds each new session (`/clear` included).
    context: Option<Message>,
    events: UnboundedSender<AgentEvent>,
    /// Cancels the run in flight.
    cancel: CancellationToken,
    /// Messages and compactions the current run has completed, still to be written to the file.
    unsaved: UnboundedReceiver<LogEntry>,
    runtime_state: RuntimeState,
}

type Run = JoinHandle<Vec<Message>>;

/// Resolves when the run finishes; never while there is none.
async fn finished(run: &mut Option<Run>) -> Result<Vec<Message>, JoinError> {
    match run {
        Some(handle) => handle.await,
        None => std::future::pending().await,
    }
}

impl Backend {
    async fn serve(mut self, mut commands: UnboundedReceiver<UiCommand>) -> Outcome {
        let mut run: Option<Run> = None;
        loop {
            tokio::select! {
                // Settle what the run has done before acting on a new command.
                biased;
                Some(entry) = self.unsaved.recv() => self.save_completed(entry),
                done = finished(&mut run) => {
                    run = None;
                    self.finish_run(done);
                }
                command = commands.recv() => match command {
                    Some(command) => self.handle(command, &mut run).await,
                    None => break,
                },
            }
        }
        if let Some(handle) = run.take() {
            self.cancel.cancel();
            self.finish_run(handle.await);
        }
        self.discard_if_empty();
        Outcome {
            session_id: self.agent.session_id().to_string(),
            saved: self.saved,
        }
    }

    async fn handle(&mut self, command: UiCommand, run: &mut Option<Run>) {
        match command {
            UiCommand::Submit(text) => {
                if run.is_some() {
                    return; // the UI does not send this mid-run
                }
                self.append(vec![Message::user(text)]);
                *run = Some(self.start_run().await);
            }
            UiCommand::ActivateSkill { name, input } => {
                if run.is_some() {
                    return; // the UI does not send this mid-run
                }
                match self.skill_message(&name).await {
                    Ok(skill) => {
                        let start = !input.trim().is_empty();
                        let mut new = vec![skill];
                        if start {
                            new.push(Message::user(input));
                        }
                        self.append(new);
                        if start {
                            *run = Some(self.start_run().await);
                        }
                    }
                    Err(e) => {
                        self.error(e);
                        // The UI waits for a run only when it sent a message.
                        let _ = self.events.send(AgentEvent::RunFinished);
                    }
                }
            }
            UiCommand::Compact { focus } => {
                if run.is_some() {
                    return; // the UI does not send this mid-run
                }
                *run = Some(self.start_compaction(focus));
            }
            UiCommand::Cancel => self.cancel.cancel(),
            UiCommand::SetModel(model) => self.switch_model(model).await,
            UiCommand::SetThinking(level) => {
                self.agent.update_settings(|s| s.thinking = level);
                self.remember(None, Some(level)).await;
            }
            UiCommand::Clear { reply } => {
                if let Some(handle) = run.take() {
                    self.cancel.cancel();
                    self.finish_run(handle.await);
                }
                self.discard_if_empty();
                let id = SessionId::new();
                match self.store.create(&id, &self.config.cwd) {
                    Ok(writer) => {
                        self.agent = self.new_agent(id);
                        self.writer = writer;
                        self.history = self.context.iter().cloned().collect();
                        self.saved = 0;
                    }
                    Err(e) => self.error(format!("cannot start a new session: {e}")),
                }
                let _ = reply.send(self.agent.session_id().to_string());
            }
            UiCommand::ListModels { reply } => {
                let providers = self.providers.clone();
                tokio::spawn(async move {
                    let _ = reply.send(crate::providers::list_models(&providers).await);
                });
            }
            UiCommand::ListTools { reply } => {
                let _ = reply.send(self.registry.read().await.specs());
            }
            UiCommand::ListMcp { reply } => {
                let mcp = self.mcp.clone();
                tokio::spawn(async move {
                    let entries = match mcp {
                        Some(mcp) => mcp.list().await.into_iter().map(mcp_entry).collect(),
                        None => Vec::new(),
                    };
                    let _ = reply.send(entries);
                });
            }
            UiCommand::McpAction {
                name,
                action,
                reply,
            } => {
                let mcp = self.mcp.clone();
                tokio::spawn(async move {
                    let Some(mcp) = mcp else {
                        let _ = reply.send(Err("MCP is not available in this session".into()));
                        return;
                    };
                    let done = match action {
                        McpAction::Enable => mcp.enable(&name).await,
                        McpAction::Disable => mcp.disable(&name).await,
                        McpAction::Reconnect => mcp.reconnect(&name).await,
                        McpAction::Authorize => mcp.authorize(&name).await,
                        McpAction::SubmitRedirect(pasted) => {
                            mcp.submit_redirect(&name, pasted.expose()).await
                        }
                        McpAction::Authenticate(secret) => {
                            mcp.authenticate(&name, secret.expose()).await
                        }
                    };
                    let result = match done {
                        Ok(()) => Ok(mcp.list().await.into_iter().map(mcp_entry).collect()),
                        Err(e) => Err(e),
                    };
                    let _ = reply.send(result);
                });
            }
            UiCommand::AuthStatus { reply } => {
                let auth = self.auth.clone();
                tokio::spawn(async move {
                    let entries = match auth {
                        Some(auth) => auth.entries().await,
                        None => Vec::new(),
                    };
                    let _ = reply.send(entries);
                });
            }
            UiCommand::SaveApiKey {
                provider,
                new_kind,
                base_url,
                key,
                reply,
            } => self.spawn_auth(reply, move |auth| async move {
                auth.save_api_key(
                    &provider,
                    new_kind.as_deref(),
                    base_url.as_deref(),
                    key.expose(),
                )
                .await
            }),
            UiCommand::AddKeyless {
                provider,
                kind,
                base_url,
                reply,
            } => self.spawn_auth(reply, move |auth| async move {
                auth.add_keyless(&provider, &kind, &base_url).await
            }),
            UiCommand::BeginOAuth {
                provider,
                new_kind,
                reply,
            } => self.spawn_auth(reply, move |auth| async move {
                auth.begin_oauth(&provider, new_kind.as_deref()).await
            }),
            UiCommand::AwaitOAuth {
                provider,
                new_kind,
                start,
                reply,
            } => self.spawn_auth(reply, move |auth| async move {
                auth.await_oauth(&provider, new_kind.as_deref(), &start)
                    .await
            }),
            UiCommand::CancelOAuth => {
                if let Some(auth) = &self.auth {
                    auth.cancel_oauth();
                }
            }
            UiCommand::CompleteOAuth {
                provider,
                new_kind,
                start,
                pasted,
                reply,
            } => self.spawn_auth(reply, move |auth| async move {
                auth.complete_oauth(&provider, new_kind.as_deref(), &start, pasted.expose())
                    .await
            }),
            UiCommand::Logout { provider, reply } => self.spawn_auth(
                reply,
                move |auth| async move { auth.logout(&provider).await },
            ),
        }
    }

    /// Run an auth operation off the command loop (keyring and network IO)
    /// and send its result back.
    fn spawn_auth<T, F, Fut>(&self, reply: oneshot::Sender<Result<T, String>>, op: F)
    where
        T: Send + 'static,
        F: FnOnce(Arc<AuthService>) -> Fut + Send + 'static,
        Fut: Future<Output = Result<T, String>> + Send + 'static,
    {
        let auth = self.auth.clone();
        tokio::spawn(async move {
            let result = match auth {
                Some(auth) => op(auth).await,
                None => Err("signing in is not available in this session".to_string()),
            };
            let _ = reply.send(result);
        });
    }

    /// Run the agent over the current history on its own task.
    async fn start_run(&mut self) -> Run {
        let agent = self.agent.clone();
        self.cancel = CancellationToken::new();
        let cancel = self.cancel.clone();
        let mut history = std::mem::take(&mut self.history);
        let (log, unsaved) = mpsc::unbounded_channel();
        self.unsaved = unsaved;
        let settings = self.agent.settings();
        self.remember(Some(&settings.model), Some(settings.thinking))
            .await;
        tokio::spawn(async move {
            // Failures are reported through the event stream.
            let _ = agent.run_logged(&mut history, &log, &cancel).await;
            history
        })
    }

    /// Summarize the older part of the history on its own task.
    fn start_compaction(&mut self, focus: String) -> Run {
        let agent = self.agent.clone();
        self.cancel = CancellationToken::new();
        let cancel = self.cancel.clone();
        let mut history = std::mem::take(&mut self.history);
        let (log, unsaved) = mpsc::unbounded_channel();
        self.unsaved = unsaved;
        tokio::spawn(async move {
            // Failures are reported through the event stream.
            let _ = agent
                .compact(&mut history, Some(&focus), &log, &cancel)
                .await;
            history
        })
    }

    /// Switch to `<provider>/<model>`, but only if that provider can be used now.
    /// A bad name or a missing login keeps the current model and says why.
    async fn switch_model(&mut self, model: ModelRef) {
        match crate::providers::validate_switch(&*self.providers, &model).await {
            Ok(()) => {
                self.agent.update_settings(|s| s.model = model.clone());
                self.active.send_replace(model.clone());
                self.remember(Some(&model), None).await;
            }
            Err(e) => self.error(format!("cannot switch to {model}: {e}")),
        }
    }

    async fn remember(&mut self, model: Option<&ModelRef>, thinking: Option<ThinkingLevel>) {
        if let Some(model) = model
            && let Err(e) = self.writer.remember_model(model)
        {
            self.error(format!("cannot save the session model: {e}"));
        }
        if let Err(e) = self.runtime_state.remember(model, thinking).await {
            self.error(format!("cannot save runtime state: {e}"));
        }
    }

    /// A new agent for session `id`, carrying over the current runtime settings.
    fn new_agent(&self, id: SessionId) -> Arc<AgentLoop> {
        Arc::new(AgentLoop::new(
            id,
            self.providers.clone(),
            self.registry.clone(),
            self.events.clone(),
            self.config.clone(),
            (*self.agent.settings()).clone(),
        ))
    }

    fn finish_run(&mut self, done: Result<Vec<Message>, JoinError>) {
        while let Ok(entry) = self.unsaved.try_recv() {
            self.save_completed(entry);
        }
        match done {
            Ok(history) => self.history = history,
            Err(e) => {
                // The agent task panicked and took the history with it.
                self.error(format!("internal error: {e}"));
                let _ = self.events.send(AgentEvent::RunFinished);
            }
        }
    }

    /// Write what the run has completed. After a failure the rest of the
    /// run is not saved, so the file never has a gap in the middle of a run.
    fn save_completed(&mut self, entry: LogEntry) {
        match entry {
            LogEntry::Message(message) => {
                if !self.save(&[message]) {
                    self.unsaved = mpsc::unbounded_channel().1;
                }
            }
            LogEntry::Compaction(compaction) => {
                if let Err(e) = self.writer.append_compaction(&compaction) {
                    self.error(format!("cannot save the compaction: {e}"));
                }
            }
        }
    }

    /// Returns false if a message could not be written.
    fn save(&mut self, messages: &[Message]) -> bool {
        let settings = self.agent.settings();
        if settings.model.provider == "none" && settings.model.model == "none" {
            // Keep pending messages in memory until a model is selected.
            return true;
        }
        if let Err(e) = self.writer.remember_model(&settings.model) {
            self.error(format!("cannot save the session model: {e}"));
            return false;
        }
        for message in messages {
            match self.writer.append(message) {
                Ok(()) => self.saved += 1,
                Err(e) => {
                    self.error(format!("cannot save the session: {e}"));
                    return false;
                }
            }
        }
        true
    }

    /// Add messages to the conversation and the session file.
    fn append(&mut self, messages: Vec<Message>) {
        if self.saved == 0 {
            // Only the seed is in `history`: write it ahead of the first message.
            let seed = self.history.clone();
            self.save(&seed);
        }
        self.save(&messages);
        self.history.extend(messages);
    }

    /// The hidden message that hands a skill's instructions to the model.
    async fn skill_message(&self, name: &str) -> Result<Message, String> {
        let skill = self
            .skills
            .iter()
            .find(|s| s.name == name)
            .ok_or_else(|| format!("unknown skill {name}"))?;
        let text = tokio::fs::read_to_string(&skill.path)
            .await
            .map_err(|e| format!("cannot read {}: {e}", skill.path.display()))?;
        let dir = skill.path.parent().unwrap_or(&skill.path);
        let body = format!(
            "The user activated the skill \"{name}\". Follow its instructions. \
             Relative paths in it resolve against {}.\n\n{}",
            dir.display(),
            mot_skills::body(&text).trim_end()
        );
        Ok(Message::activated_skill(name, &body))
    }

    fn error(&self, message: String) {
        let _ = self.events.send(AgentEvent::Error(message));
    }

    /// A session without messages is not worth keeping on disk.
    fn discard_if_empty(&mut self) {
        if self.saved == 0 {
            let _ = self.store.delete(self.agent.session_id());
        }
    }
}

#[cfg(test)]
mod tests;
