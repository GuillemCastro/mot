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
