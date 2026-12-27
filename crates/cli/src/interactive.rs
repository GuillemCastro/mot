//! Interactive mode: owns the agent loop and session, and serves the TUI.
//!
//! `mot-tui` only sees `AgentEvent`s going out and `UiCommand`s coming in;
//! everything else (provider, tools, persistence, model choice) lives here.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use mot_core::{
    AgentConfig, AgentEvent, AgentLoop, CancellationToken, Compaction, CompactionConfig, LogEntry,
    Message, ModelRef, ProviderResolver, RuntimeSettings, SessionId, SessionStore, SessionWriter,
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

type Run = JoinHandle<Finished>;

/// What a run or a compaction leaves behind.
struct Finished {
    history: Vec<Message>,
    /// Still to be written to the file.
    compaction: Option<Compaction>,
}

/// Resolves when the run finishes; never while there is none.
async fn finished(run: &mut Option<Run>) -> Result<Finished, JoinError> {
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
            Finished {
                history,
                compaction: None,
            }
        })
    }

    /// Summarize the older part of the history on its own task.
    fn start_compaction(&mut self, focus: String) -> Run {
        let agent = self.agent.clone();
        self.cancel = CancellationToken::new();
        let cancel = self.cancel.clone();
        let mut history = std::mem::take(&mut self.history);
        tokio::spawn(async move {
            // Failures are reported through the event stream.
            let compaction = agent
                .compact(&mut history, Some(&focus), &cancel)
                .await
                .ok();
            Finished {
                history,
                compaction,
            }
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

    fn finish_run(&mut self, done: Result<Finished, JoinError>) {
        while let Ok(entry) = self.unsaved.try_recv() {
            self.save_completed(entry);
        }
        match done {
            Ok(done) => {
                self.history = done.history;
                if let Some(compaction) = done.compaction {
                    self.save_compaction(&compaction);
                }
            }
            Err(e) => {
                // The agent task panicked and took the history with it.
                self.error(format!("internal error: {e}"));
                let _ = self.events.send(AgentEvent::RunFinished);
            }
        }
    }

    fn save_compaction(&mut self, compaction: &Compaction) {
        if let Err(e) = self.writer.append_compaction(compaction) {
            self.error(format!("cannot save the compaction: {e}"));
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
            LogEntry::Compaction(compaction) => self.save_compaction(&compaction),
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
mod tests {
    use super::*;
    use crate::providers::testing::Fixed;
    use async_trait::async_trait;
    use mot_core::{
        ChatRequest, ChunkStream, ModelInfo, Provider, ProviderError, StopReason, StreamChunk,
    };
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use tokio::sync::oneshot;

    /// Scripted provider that also records every request it receives.
    struct Fake {
        replies: Mutex<VecDeque<Vec<StreamChunk>>>,
        /// `(model, message count)` per request.
        seen: Mutex<Vec<(String, Vec<Message>)>>,
        hang: bool,
    }

    impl Fake {
        fn new(replies: &[&str]) -> Arc<Self> {
            Arc::new(Self {
                replies: Mutex::new(
                    replies
                        .iter()
                        .map(|t| {
                            vec![
                                StreamChunk::TextDelta((*t).into()),
                                StreamChunk::StopReason(StopReason::EndTurn),
                            ]
                        })
                        .collect(),
                ),
                seen: Mutex::default(),
                hang: false,
            })
        }

        fn hanging() -> Arc<Self> {
            Arc::new(Self {
                replies: Mutex::default(),
                seen: Mutex::default(),
                hang: true,
            })
        }
    }

    #[async_trait]
    impl Provider for Fake {
        fn name(&self) -> &str {
            "fake"
        }

        async fn stream(&self, req: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
            self.seen
                .lock()
                .unwrap()
                .push((req.model.to_string(), req.messages.to_vec()));
            if self.hang {
                return Ok(Box::pin(futures_util::stream::pending()));
            }
            let chunks = self
                .replies
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| ProviderError::Request("no more replies".into()))?;
            Ok(Box::pin(futures_util::stream::iter(
                chunks.into_iter().map(Ok),
            )))
        }

        async fn list_models(&self) -> Result<Vec<ModelInfo>, ProviderError> {
            Ok(vec![ModelInfo {
                id: "fake-1".into(),
                display_name: "Fake One".into(),
                provider: "fake".into(),
                context_window: None,
                max_output_tokens: None,
            }])
        }
    }

    struct Harness {
        commands: UnboundedSender<UiCommand>,
        events: UnboundedReceiver<AgentEvent>,
        backend: JoinHandle<Outcome>,
        store: SessionStore,
        session_id: String,
        _dir: tempfile::TempDir,
    }

    fn harness(provider: Arc<dyn Provider>, resume_messages: Option<&[Message]>) -> Harness {
        harness_with_auth(provider, resume_messages, None, None)
    }

    fn harness_with_auth(
        provider: Arc<dyn Provider>,
        resume_messages: Option<&[Message]>,
        auth: Option<Arc<AuthService>>,
        context: Option<Message>,
    ) -> Harness {
        harness_full(provider, resume_messages, auth, context, Vec::new())
    }

    fn harness_full(
        provider: Arc<dyn Provider>,
        resume_messages: Option<&[Message]>,
        auth: Option<Arc<AuthService>>,
        context: Option<Message>,
        skills: Vec<Skill>,
    ) -> Harness {
        harness_over(
            Fixed::only("fake", provider),
            resume_messages,
            auth,
            context,
            skills,
        )
        .0
    }

    /// Like `harness_full` over any providers; also returns what the web tools
    /// would see as the active model.
    fn harness_over(
        providers: Arc<dyn ProviderResolver>,
        resume_messages: Option<&[Message]>,
        auth: Option<Arc<AuthService>>,
        context: Option<Message>,
        skills: Vec<Skill>,
    ) -> (Harness, watch::Receiver<ModelRef>) {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path().join("sessions"));
        let session_id = SessionId::new();
        let mut writer = store.create(&session_id, dir.path()).unwrap();
        let model = ModelRef::new("fake", "model-a");
        if resume_messages.is_some() {
            writer.remember_model(&model).unwrap();
        }
        let mut history: Vec<Message> = if resume_messages.is_none() {
            context.iter().cloned().collect() // fresh session: seeded, not yet saved
        } else {
            Vec::new()
        };
        let mut saved = 0;
        for m in resume_messages.unwrap_or_default() {
            writer.append(m).unwrap();
            history.push(m.clone());
            saved += 1;
        }
        let (event_tx, events) = mpsc::unbounded_channel();
        let (commands, command_rx) = mpsc::unbounded_channel();
        let registry = Arc::new(RwLock::new(ToolRegistry::new()));
        let mut config = AgentConfig::new();
        config.cwd = dir.path().to_path_buf();
        config.compaction = Some(CompactionConfig {
            prompt: "summarize".into(),
            model: None,
            auto: true,
        });
        let (active, active_rx) = watch::channel(model.clone());
        let agent = Arc::new(AgentLoop::new(
            session_id.clone(),
            providers.clone(),
            registry.clone(),
            event_tx.clone(),
            config.clone(),
            RuntimeSettings::new(model.clone()),
        ));
        let session_id = session_id.to_string();
        let backend = Backend {
            providers,
            active,
            auth,
            mcp: None,
            registry,
            skills,
            store: SessionStore::new(dir.path().join("sessions")),
            saved,
            writer,
            history,
            agent,
            config,
            context,
            events: event_tx,
            cancel: CancellationToken::new(),
            unsaved: mpsc::unbounded_channel().1,
            runtime_state: RuntimeState::load(Some(dir.path().into())),
        };
        let harness = Harness {
            commands,
            events,
            backend: tokio::spawn(backend.serve(command_rx)),
            store,
            session_id,
            _dir: dir,
        };
        (harness, active_rx)
    }

    impl Harness {
        fn send(&self, c: UiCommand) {
            self.commands.send(c).unwrap();
        }

        /// Collect events up to and including the next `RunFinished`.
        async fn until_finished(&mut self) -> Vec<AgentEvent> {
            let mut out = Vec::new();
            while let Some(ev) = self.events.recv().await {
                let done = matches!(ev, AgentEvent::RunFinished);
                out.push(ev);
                if done {
                    break;
                }
            }
            out
        }

        /// Close the UI side and wait for the backend. The temp dir is returned so
        /// the session files outlive this call.
        async fn finish(self) -> (Outcome, SessionStore, tempfile::TempDir) {
            drop(self.commands);
            (self.backend.await.unwrap(), self.store, self._dir)
        }
    }

    fn text_of(events: &[AgentEvent]) -> String {
        events
            .iter()
            .filter_map(|e| match e {
                AgentEvent::TokenDelta(t) => Some(t.as_str()),
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn a_turn_streams_events_and_persists_the_conversation() {
        let provider = Fake::new(&["hello there"]);
        let mut h = harness(provider.clone(), None);
        h.send(UiCommand::Submit("hi".into()));
        let events = h.until_finished().await;
        assert_eq!(text_of(&events), "hello there");
        assert!(matches!(events.last(), Some(AgentEvent::RunFinished)));

        let id = h.session_id.clone();
        let (outcome, store, _dir) = h.finish().await;
        assert_eq!(
            (outcome.session_id.as_str(), outcome.saved),
            (id.as_str(), 2)
        );
        let session = store.load(&SessionId::parse(&id).unwrap()).unwrap();
        assert_eq!(session.messages.len(), 2);
        assert_eq!(session.messages[0].text_content(), "hi");
        assert_eq!(session.messages[1].text_content(), "hello there");
    }

    #[tokio::test]
    async fn set_model_applies_to_the_next_turn_and_history_carries_over() {
        let provider = Fake::new(&["one", "two"]);
        let mut h = harness(provider.clone(), None);
        h.send(UiCommand::Submit("first".into()));
        h.until_finished().await;
        h.send(UiCommand::SetModel(ModelRef::new("fake", "model-b")));
        h.send(UiCommand::Submit("second".into()));
        h.until_finished().await;
        let id = SessionId::parse(&h.session_id).unwrap();
        let (_, store, _dir) = h.finish().await;
        assert_eq!(
            store.load(&id).unwrap().model,
            ModelRef::new("fake", "model-b")
        );

        let seen = provider.seen.lock().unwrap();
        assert_eq!(seen[0].0, "model-a");
        assert_eq!(seen[1].0, "model-b");
        // Second request carries user, assistant, user.
        let texts: Vec<String> = seen[1].1.iter().map(|m| m.text_content()).collect();
        assert_eq!(texts, ["first", "one", "second"]);
    }

    fn skill_on_disk(dir: &std::path::Path) -> Skill {
        let path = dir.join("pdf/SKILL.md");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(
            &path,
            "---\nname: pdf\ndescription: d\n---\n# PDF steps\nuse pdftk\n",
        )
        .unwrap();
        Skill {
            name: "pdf".into(),
            description: "d".into(),
            path,
        }
    }

    #[tokio::test]
    async fn activating_a_skill_with_a_message_sends_both_and_persists_them() {
        let skills_dir = tempfile::tempdir().unwrap();
        let provider = Fake::new(&["done"]);
        let mut h = harness_full(
            provider.clone(),
            None,
            None,
            None,
            vec![skill_on_disk(skills_dir.path())],
        );
        h.send(UiCommand::ActivateSkill {
            name: "pdf".into(),
            input: "merge them".into(),
        });
        h.until_finished().await;
        let id = h.session_id.clone();
        let (_, store, _dir) = h.finish().await;

        let seen = provider.seen.lock().unwrap();
        assert_eq!(seen[0].1.len(), 2);
        assert_eq!(seen[0].1[0].activated_skill_name(), Some("pdf"));
        let text = seen[0].1[0].text_content();
        assert!(
            text.contains("use pdftk") && !text.contains("description: d"),
            "{text}"
        );
        assert_eq!(seen[0].1[1].text_content(), "merge them");
        let saved = store
            .load(&SessionId::parse(&id).unwrap())
            .unwrap()
            .messages;
        assert_eq!(saved.len(), 3);
        assert_eq!(saved[0].activated_skill_name(), Some("pdf"));
    }

    #[tokio::test]
    async fn activating_a_skill_alone_runs_nothing_until_the_next_message() {
        let skills_dir = tempfile::tempdir().unwrap();
        let provider = Fake::new(&["ok"]);
        let mut h = harness_full(
            provider.clone(),
            None,
            None,
            None,
            vec![skill_on_disk(skills_dir.path())],
        );
        h.send(UiCommand::ActivateSkill {
            name: "pdf".into(),
            input: String::new(),
        });
        h.send(UiCommand::Submit("go".into()));
        h.until_finished().await;
        h.finish().await;
        let seen = provider.seen.lock().unwrap();
        assert_eq!(seen.len(), 1, "no turn for the bare activation");
        assert_eq!(seen[0].1.len(), 2);
        assert_eq!(seen[0].1[0].activated_skill_name(), Some("pdf"));
    }

    #[tokio::test]
    async fn an_unknown_skill_reports_an_error_and_finishes() {
        let mut h = harness(Fake::new(&[]), None);
        h.send(UiCommand::ActivateSkill {
            name: "nope".into(),
            input: "x".into(),
        });
        let events = h.until_finished().await;
        assert!(
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::Error(m) if m.contains("unknown skill")))
        );
        h.finish().await;
    }

    #[tokio::test]
    async fn clear_starts_a_fresh_session_and_keeps_the_old_one() {
        let provider = Fake::new(&["a1", "b1"]);
        let mut h = harness(provider.clone(), None);
        h.send(UiCommand::Submit("old".into()));
        h.until_finished().await;

        let (tx, rx) = oneshot::channel();
        h.send(UiCommand::Clear { reply: tx });
        let new_id = rx.await.unwrap();
        assert_ne!(new_id, h.session_id);

        h.send(UiCommand::Submit("new".into()));
        h.until_finished().await;
        let old_id = h.session_id.clone();
        let (outcome, store, _dir) = h.finish().await;

        // The new turn did not see the old conversation.
        let seen = provider.seen.lock().unwrap();
        assert_eq!(seen[1].1.len(), 1);
        assert_eq!(outcome.session_id, new_id);
        assert_eq!(
            store
                .load(&SessionId::parse(&old_id).unwrap())
                .unwrap()
                .messages
                .len(),
            2
        );
        assert_eq!(
            store
                .load(&SessionId::parse(&new_id).unwrap())
                .unwrap()
                .messages
                .len(),
            2
        );
    }

    fn context() -> Message {
        Message::project_context("be brief")
    }

    #[tokio::test]
    async fn a_new_session_sends_the_context_first_and_saves_it_with_the_first_message() {
        let provider = Fake::new(&["ok"]);
        let mut h = harness_with_auth(provider.clone(), None, None, Some(context()));
        h.send(UiCommand::Submit("hi".into()));
        h.until_finished().await;
        let id = h.session_id.clone();
        let (outcome, store, _dir) = h.finish().await;

        let seen = provider.seen.lock().unwrap();
        assert!(seen[0].1[0].is_project_context());
        assert_eq!(seen[0].1[1].text_content(), "hi");
        assert_eq!(outcome.saved, 3);
        let saved = store
            .load(&SessionId::parse(&id).unwrap())
            .unwrap()
            .messages;
        assert_eq!(saved.len(), 3);
        assert!(saved[0].is_project_context());
        assert_eq!(saved[1].text_content(), "hi");
    }

    #[tokio::test]
    async fn an_unused_seeded_session_is_not_kept() {
        let h = harness_with_auth(Fake::new(&[]), None, None, Some(context()));
        let (outcome, store, _dir) = h.finish().await;
        assert_eq!(outcome.saved, 0);
        assert!(store.list().unwrap().is_empty());
    }

    #[tokio::test]
    async fn clear_seeds_the_fresh_session_with_the_context_again() {
        let provider = Fake::new(&["a1", "b1"]);
        let mut h = harness_with_auth(provider.clone(), None, None, Some(context()));
        h.send(UiCommand::Submit("old".into()));
        h.until_finished().await;
        let (tx, rx) = oneshot::channel();
        h.send(UiCommand::Clear { reply: tx });
        let new_id = rx.await.unwrap();
        h.send(UiCommand::Submit("new".into()));
        h.until_finished().await;
        let (_outcome, store, _dir) = h.finish().await;

        let seen = provider.seen.lock().unwrap();
        assert_eq!(seen[1].1.len(), 2);
        assert!(seen[1].1[0].is_project_context());
        assert_eq!(seen[1].1[1].text_content(), "new");
        let saved = store
            .load(&SessionId::parse(&new_id).unwrap())
            .unwrap()
            .messages;
        assert!(saved[0].is_project_context());
        assert_eq!(saved.len(), 3);
    }

    #[tokio::test]
    async fn sessions_without_messages_are_removed() {
        let h = harness(Fake::new(&[]), None);
        let first = h.session_id.clone();
        let (tx, rx) = oneshot::channel();
        h.send(UiCommand::Clear { reply: tx });
        let second = rx.await.unwrap();
        // The untouched first session was dropped when it was replaced.
        assert!(!h.store.list().unwrap().contains(&first));
        assert!(h.store.list().unwrap().contains(&second));

        let (outcome, store, _dir) = h.finish().await;
        assert_eq!(outcome.saved, 0);
        assert!(
            store.list().unwrap().is_empty(),
            "closing an unused session deletes it"
        );
    }

    #[tokio::test]
    async fn a_resumed_session_continues_with_its_history() {
        let prior = [
            Message::user("earlier"),
            Message::assistant(vec![mot_core::ContentBlock::Text {
                text: "answer".into(),
            }]),
        ];
        let provider = Fake::new(&["next"]);
        let mut h = harness(provider.clone(), Some(&prior));
        h.send(UiCommand::Submit("more".into()));
        h.until_finished().await;
        let id = h.session_id.clone();
        let (outcome, store, _dir) = h.finish().await;

        let seen = provider.seen.lock().unwrap();
        let texts: Vec<String> = seen[0].1.iter().map(|m| m.text_content()).collect();
        assert_eq!(texts, ["earlier", "answer", "more"]);
        assert_eq!(outcome.saved, 4);
        assert_eq!(
            store
                .load(&SessionId::parse(&id).unwrap())
                .unwrap()
                .messages
                .len(),
            4
        );
    }

    #[tokio::test]
    async fn cancel_ends_a_hung_turn_and_the_user_message_is_still_saved() {
        let mut h = harness(Fake::hanging(), None);
        h.send(UiCommand::Submit("stuck".into()));
        // Wait until the turn is really in flight.
        loop {
            if matches!(h.events.recv().await, Some(AgentEvent::TurnStarted { .. })) {
                break;
            }
        }
        h.send(UiCommand::Cancel);
        let events = h.until_finished().await;
        assert!(
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::Error(m) if m == "cancelled"))
        );

        let id = h.session_id.clone();
        let (outcome, store, _dir) = h.finish().await;
        assert_eq!(outcome.saved, 1);
        assert_eq!(
            store
                .load(&SessionId::parse(&id).unwrap())
                .unwrap()
                .messages[0]
                .text_content(),
            "stuck"
        );
    }

    #[tokio::test]
    async fn compacting_shortens_what_the_model_sees_but_not_the_saved_transcript() {
        let old = [
            Message::user("x".repeat(20_000)),
            Message::text(mot_core::Role::Assistant, "ok"),
        ];
        let fake = Fake::new(&["the gist", "answer"]);
        let mut h = harness(fake.clone(), Some(&old));
        h.send(UiCommand::Compact {
            focus: "tests".into(),
        });
        h.until_finished().await;
        h.send(UiCommand::Submit("next".into()));
        h.until_finished().await;

        let expected = [
            Message::summary("the gist"),
            old[1].clone(),
            Message::user("next"),
        ];
        assert_eq!(fake.seen.lock().unwrap()[1].1, expected);

        let id = SessionId::parse(&h.session_id).unwrap();
        let (_, store, _dir) = h.finish().await;
        let session = store.load(&id).unwrap();
        assert_eq!(session.messages.len(), 4);
        assert_eq!(session.messages[0], old[0]);
        assert_eq!(session.compacted.unwrap()[..3], expected);
    }

    /// Says the context is full until it is asked for a summary.
    struct FullUntilCompacted(std::sync::atomic::AtomicBool);

    #[async_trait]
    impl Provider for FullUntilCompacted {
        fn name(&self) -> &str {
            "fake"
        }

        async fn stream(&self, req: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
            use std::sync::atomic::Ordering::SeqCst;
            let summary = req.system == Some("summarize");
            if summary {
                self.0.store(true, SeqCst);
            } else if !self.0.load(SeqCst) {
                return Err(ProviderError::ContextOverflow("full".into()));
            }
            let text = if summary { "the gist" } else { "answer" };
            let chunk = StreamChunk::TextDelta(text.into());
            Ok(Box::pin(futures_util::stream::iter([Ok(chunk)])))
        }
    }

    #[tokio::test]
    async fn a_compaction_during_a_run_is_saved_in_order() {
        let old = [
            Message::user("x".repeat(20_000)),
            Message::text(mot_core::Role::Assistant, "ok"),
        ];
        let mut h = harness(Arc::new(FullUntilCompacted(false.into())), Some(&old));
        h.send(UiCommand::Submit("next".into()));
        h.until_finished().await;
        let id = SessionId::parse(&h.session_id).unwrap();
        let (_, store, _dir) = h.finish().await;
        let session = store.load(&id).unwrap();
        let answer = Message::text(mot_core::Role::Assistant, "answer");
        assert_eq!(session.messages.len(), 4);
        assert_eq!(
            session.compacted.unwrap(),
            [
                Message::summary("the gist"),
                old[1].clone(),
                Message::user("next"),
                answer
            ]
        );
    }

    #[tokio::test]
    async fn cancelling_a_compaction_keeps_the_conversation() {
        let old = [
            Message::user("x".repeat(20_000)),
            Message::text(mot_core::Role::Assistant, "ok"),
        ];
        let mut h = harness(Fake::hanging(), Some(&old));
        h.send(UiCommand::Compact {
            focus: String::new(),
        });
        h.send(UiCommand::Cancel);
        h.until_finished().await;
        let id = SessionId::parse(&h.session_id).unwrap();
        let (_, store, _dir) = h.finish().await;
        let session = store.load(&id).unwrap();
        assert_eq!(session.messages, old);
        assert_eq!(session.compacted, None);
    }

    /// Calls a tool, then never answers the request that carries its result.
    struct CallsThenHangs(std::sync::atomic::AtomicBool);

    #[async_trait]
    impl Provider for CallsThenHangs {
        fn name(&self) -> &str {
            "fake"
        }

        async fn stream(&self, _: ChatRequest<'_>) -> Result<ChunkStream, ProviderError> {
            if self.0.swap(true, std::sync::atomic::Ordering::SeqCst) {
                return Ok(Box::pin(futures_util::stream::pending()));
            }
            let call = [
                StreamChunk::ToolUseStart {
                    index: 0,
                    id: "t1".into(),
                    name: "missing".into(),
                },
                StreamChunk::ToolUseEnd { index: 0 },
            ];
            Ok(Box::pin(futures_util::stream::iter(call.map(Ok))))
        }
    }

    #[tokio::test]
    async fn completed_messages_are_on_disk_while_the_run_is_still_going() {
        let h = harness(Arc::new(CallsThenHangs(false.into())), None);
        h.send(UiCommand::Submit("go".into()));
        let id = SessionId::parse(&h.session_id).unwrap();
        // The run never ends by itself, so only saving mid-run gets to three.
        // Counting lines sees the file as written, before any repair on load.
        let path = h.store.dir().join(format!("{id}.jsonl"));
        let on_disk = || {
            let text = std::fs::read_to_string(&path).unwrap();
            text.matches("\"type\":\"message\"").count()
        };
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while on_disk() < 3 {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("user, call and result are saved mid-run");

        // Stopping the run does not write them a second time.
        let (outcome, store, _dir) = h.finish().await;
        assert_eq!(outcome.saved, 3);
        assert_eq!(store.load(&id).unwrap().messages.len(), 3);
    }

    #[tokio::test]
    async fn closing_the_ui_mid_turn_cancels_it_and_still_shuts_down() {
        let mut h = harness(Fake::hanging(), None);
        h.send(UiCommand::Submit("stuck".into()));
        loop {
            if matches!(h.events.recv().await, Some(AgentEvent::TurnStarted { .. })) {
                break;
            }
        }
        // Dropping the command channel is what closing the TUI does.
        let (outcome, ..) = tokio::time::timeout(std::time::Duration::from_secs(5), h.finish())
            .await
            .expect("backend must not hang on a running turn");
        assert_eq!(outcome.saved, 1);
    }

    /// Next event that is not a notification of an unrelated kind.
    async fn next_model_event(h: &mut Harness) -> AgentEvent {
        tokio::time::timeout(std::time::Duration::from_secs(5), h.events.recv())
            .await
            .expect("an event")
            .expect("the backend is alive")
    }

    #[tokio::test]
    async fn switching_models_announces_it_and_updates_the_active_model() {
        let (a, b) = (Fake::new(&["from a"]), Fake::new(&["from b"]));
        let (mut h, active) = harness_over(
            Arc::new(
                Fixed::default()
                    .with("fake", a.clone())
                    .with("other", b.clone()),
            ),
            None,
            None,
            None,
            Vec::new(),
        );
        h.send(UiCommand::SetModel(ModelRef::new("other", "vendor/m2")));
        match next_model_event(&mut h).await {
            AgentEvent::ModelChanged(m) => assert_eq!(m, ModelRef::new("other", "vendor/m2")),
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(*active.borrow(), ModelRef::new("other", "vendor/m2"));

        // The next request goes to the other provider with the bare model id.
        h.send(UiCommand::Submit("hi".into()));
        let events = h.until_finished().await;
        assert_eq!(text_of(&events), "from b");
        assert!(a.seen.lock().unwrap().is_empty());
        assert_eq!(b.seen.lock().unwrap()[0].0, "vendor/m2");
        let (_, _, dir) = h.finish().await;
        assert_eq!(
            RuntimeState::load(Some(dir.path().into())).last_model(),
            Some(&ModelRef::new("other", "vendor/m2"))
        );
    }

    #[tokio::test]
    async fn changing_thinking_persists_without_sending_a_prompt() {
        let h = harness(Fake::new(&[]), None);
        h.send(UiCommand::SetThinking(ThinkingLevel::High));
        let (_, _, dir) = h.finish().await;
        let state = RuntimeState::load(Some(dir.path().into()));
        assert_eq!(state.thinking(), Some(ThinkingLevel::High));
        assert_eq!(state.last_model(), None);
    }

    #[tokio::test]
    async fn a_refused_switch_keeps_the_current_model_and_reports_why() {
        let a = Fake::new(&["still a"]);
        let (mut h, active) = harness_over(
            Arc::new(
                Fixed::default()
                    .with("fake", a.clone())
                    .failing("idle", "not signed in to idle: run `mot login idle`"),
            ),
            None,
            None,
            None,
            Vec::new(),
        );
        for (provider, expect) in [
            ("idle", "mot login idle"),
            ("ghost", "unknown provider \"ghost\""),
        ] {
            h.send(UiCommand::SetModel(ModelRef::new(provider, "m")));
            match next_model_event(&mut h).await {
                AgentEvent::Error(m) => assert!(
                    m.starts_with(&format!("cannot switch to {provider}/m:")) && m.contains(expect),
                    "{m}"
                ),
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(*active.borrow(), ModelRef::new("fake", "model-a"));

        h.send(UiCommand::Submit("hi".into()));
        assert_eq!(text_of(&h.until_finished().await), "still a");
        assert_eq!(a.seen.lock().unwrap()[0].0, "model-a");
        h.finish().await;
    }

    #[tokio::test]
    async fn clearing_keeps_the_switched_model_and_provider() {
        let (a, b) = (Fake::new(&[]), Fake::new(&["fresh"]));
        let (mut h, _) = harness_over(
            Arc::new(Fixed::default().with("fake", a).with("other", b.clone())),
            None,
            None,
            None,
            Vec::new(),
        );
        h.send(UiCommand::SetModel(ModelRef::new("other", "m2")));
        next_model_event(&mut h).await;
        let (tx, rx) = oneshot::channel();
        h.send(UiCommand::Clear { reply: tx });
        rx.await.unwrap();
        h.send(UiCommand::Submit("again".into()));
        assert_eq!(text_of(&h.until_finished().await), "fresh");
        assert_eq!(b.seen.lock().unwrap()[0].0, "m2");
        h.finish().await;
    }

    #[tokio::test]
    async fn model_and_tool_listings_are_answered_through_reply_channels() {
        let h = harness(Fake::new(&[]), None);
        let (tx, rx) = oneshot::channel();
        h.send(UiCommand::ListModels { reply: tx });
        let models = rx.await.unwrap().unwrap();
        assert_eq!(models[0].id, "fake-1");
        assert_eq!(models[0].provider, "fake");

        let (tx, rx) = oneshot::channel();
        h.send(UiCommand::ListTools { reply: tx });
        assert!(
            rx.await.unwrap().is_empty(),
            "registry is empty in this harness"
        );
        h.finish().await;
    }

    // ---- credential management ----------------------------------------------------

    use mot_tui::{AuthEntry, AuthSource, CredentialKind, Secret};

    fn auth_service() -> Arc<AuthService> {
        crate::auth_service::for_test(&["anthropic"], None, &[]).0
    }

    fn anthropic(entries: &[AuthEntry]) -> AuthSource {
        entries
            .iter()
            .find(|e| e.provider == "anthropic")
            .unwrap()
            .source
            .clone()
    }

    #[tokio::test]
    async fn login_commands_are_served_through_reply_channels_and_logout_undoes_them() {
        let h = harness_with_auth(Fake::new(&[]), None, Some(auth_service()), None);

        let (tx, rx) = oneshot::channel();
        h.send(UiCommand::AuthStatus { reply: tx });
        assert_eq!(anthropic(&rx.await.unwrap()), AuthSource::None);

        let (tx, rx) = oneshot::channel();
        h.send(UiCommand::SaveApiKey {
            provider: "anthropic".into(),
            new_kind: None,
            base_url: None,
            key: Secret::new("sk-ant-api03-k"),
            reply: tx,
        });
        let entries = rx.await.unwrap().unwrap();
        assert_eq!(
            anthropic(&entries),
            AuthSource::Keyring(CredentialKind::ApiKey)
        );

        let (tx, rx) = oneshot::channel();
        h.send(UiCommand::Logout {
            provider: "anthropic".into(),
            reply: tx,
        });
        assert_eq!(anthropic(&rx.await.unwrap().unwrap()), AuthSource::None);
        h.finish().await;
    }

    #[tokio::test]
    async fn oauth_commands_start_a_pkce_login_and_reject_a_forged_state() {
        let h = harness_with_auth(Fake::new(&[]), None, Some(auth_service()), None);
        let (tx, rx) = oneshot::channel();
        h.send(UiCommand::BeginOAuth {
            provider: "anthropic".into(),
            new_kind: None,
            reply: tx,
        });
        let start = rx.await.unwrap().unwrap();
        assert!(start.auth_url.contains("code_challenge_method=S256"));

        let (tx, rx) = oneshot::channel();
        h.send(UiCommand::CompleteOAuth {
            provider: "anthropic".into(),
            new_kind: None,
            start,
            pasted: Secret::new("code#not-the-state"),
            reply: tx,
        });
        let err = rx.await.unwrap().unwrap_err();
        assert!(err.contains("does not match"), "{err}");
        h.finish().await;
    }

    #[tokio::test]
    async fn without_an_auth_service_mutations_fail_cleanly_and_status_is_empty() {
        let h = harness(Fake::new(&[]), None);
        let (tx, rx) = oneshot::channel();
        h.send(UiCommand::SaveApiKey {
            provider: "anthropic".into(),
            new_kind: None,
            base_url: None,
            key: Secret::new("k"),
            reply: tx,
        });
        assert!(rx.await.unwrap().is_err());
        let (tx, rx) = oneshot::channel();
        h.send(UiCommand::AuthStatus { reply: tx });
        assert!(rx.await.unwrap().is_empty());
        h.finish().await;
    }
}
