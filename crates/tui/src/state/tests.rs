use super::*;
use crate::{AuthSource, CredentialKind};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use mot_core::{ContentBlock, Role};
use serde_json::Value;
use std::path::PathBuf;

fn state() -> AppState {
    AppState::new(&TuiConfig {
        kinds: Vec::new(),
        model: Some(ModelRef::new("anthropic", "claude-sonnet-5-5")),
        session_id: "sess-1".into(),
        cwd: PathBuf::from("/work/mot"),
        history: Vec::new(),
        auth: vec![AuthEntry {
            provider: "anthropic".into(),
            kind: "anthropic".into(),
            source: AuthSource::Keyring(CredentialKind::OAuth),
        }],
        thinking: Default::default(),
        skills: Vec::new(),
    })
}

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

fn ctrl(c: char) -> KeyEvent {
    KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL)
}

fn type_str(s: &mut AppState, text: &str) {
    for c in text.chars() {
        s.handle_key(key(KeyCode::Char(c)));
    }
}

fn started(id: &str, name: &str, input: Value) -> AgentEvent {
    AgentEvent::ToolCallStarted {
        id: id.into(),
        name: name.into(),
        input,
    }
}

fn finished(id: &str, output: &str, is_error: bool) -> AgentEvent {
    AgentEvent::ToolCallFinished {
        id: id.into(),
        output: output.into(),
        is_error,
    }
}

fn tool(s: &AppState, i: usize) -> &ToolEntry {
    match &s.entries[i].kind {
        Kind::Tool(t) => t,
        _ => panic!("entry {i} is not a tool"),
    }
}

fn model(id: &str, name: &str) -> ModelInfo {
    ModelInfo {
        id: id.into(),
        display_name: name.into(),
        provider: "anthropic".into(),
        context_window: Some(1_000_000),
        max_output_tokens: Some(128_000),
    }
}

// ---- reducer ----------------------------------------------------------

#[test]
fn token_deltas_accumulate_into_one_assistant_entry() {
    let mut s = state();
    s.apply(AgentEvent::TurnStarted {
        turn: 1,
        context: Default::default(),
    });
    for t in ["Hel", "lo ", "world"] {
        s.apply(AgentEvent::TokenDelta(t.into()));
    }
    assert_eq!(s.entries.len(), 1);
    assert!(matches!(&s.entries[0].kind, Kind::Assistant(t) if t == "Hello world"));
    assert!(s.busy);
    // Every delta changes the revision so render caches invalidate.
    assert_eq!(s.entries[0].rev, 2);
}

#[test]
fn text_after_a_tool_call_starts_a_new_assistant_entry() {
    let mut s = state();
    s.apply(AgentEvent::TokenDelta("before".into()));
    s.apply(started("t1", "read", serde_json::json!({"path": "a"})));
    s.apply(finished("t1", "ok", false));
    s.apply(AgentEvent::TokenDelta("after".into()));
    assert_eq!(s.entries.len(), 3);
    assert!(matches!(&s.entries[2].kind, Kind::Assistant(t) if t == "after"));
}

#[test]
fn thinking_streams_into_its_own_collapsed_entry() {
    let mut s = state();
    s.apply(AgentEvent::ThinkingDelta("hm".into()));
    s.apply(AgentEvent::ThinkingDelta("mm".into()));
    s.apply(AgentEvent::TokenDelta("answer".into()));
    assert_eq!(s.entries.len(), 2);
    assert!(matches!(&s.entries[0].kind, Kind::Thinking(text) if text == "hmmm"));
    assert!(matches!(&s.entries[1].kind, Kind::Assistant(_)));
    // Later thinking is a new block, not appended to the old one.
    s.apply(AgentEvent::ThinkingDelta("again".into()));
    assert_eq!(s.entries.len(), 3);
}

#[test]
fn tool_call_lifecycle_running_then_ok_or_error() {
    let mut s = state();
    s.apply(started("a", "grep", serde_json::json!({"pattern": "x"})));
    s.apply(started(
        "b",
        "bash",
        serde_json::json!({"command": "false"}),
    ));
    assert_eq!(tool(&s, 0).status, ToolStatus::Running);
    assert!(tool(&s, 0).output.is_none() && tool(&s, 0).took.is_none());
    assert!(s.is_animating());

    // Finishing out of order matches by call id.
    s.apply(finished("b", "[exit code 1]", true));
    s.apply(finished("a", "src/a.rs:1:abcd | x", false));
    assert_eq!(tool(&s, 1).status, ToolStatus::Error);
    assert_eq!(tool(&s, 1).output.as_deref(), Some("[exit code 1]"));
    assert_eq!(tool(&s, 0).status, ToolStatus::Ok);
    assert!(tool(&s, 0).took.is_some());
    s.apply(AgentEvent::RunFinished);
    assert!(!s.is_animating());
}

#[test]
fn run_finished_closes_calls_that_were_skipped_by_cancellation() {
    let mut s = state();
    s.apply(started(
        "a",
        "bash",
        serde_json::json!({"command": "sleep 9"}),
    ));
    s.apply(AgentEvent::Error("cancelled".into()));
    s.apply(AgentEvent::RunFinished);
    assert!(!s.busy);
    assert_eq!(tool(&s, 0).status, ToolStatus::Error);
    assert_eq!(tool(&s, 0).output.as_deref(), Some("(not run)"));
    // Cancellation is informational, real failures are errors.
    assert!(matches!(
        &s.entries[1].kind,
        Kind::Notice { error: false, .. }
    ));
    s.apply(AgentEvent::Error("API error 500".into()));
    assert!(matches!(
        &s.entries[2].kind,
        Kind::Notice { error: true, .. }
    ));
}

#[test]
fn usage_accumulates_across_turns() {
    let mut s = state();
    for (i, o) in [(10, 2), (20, 3)] {
        s.apply(AgentEvent::TurnCompleted {
            usage: Usage {
                input_tokens: i,
                output_tokens: o,
                ..Default::default()
            },
        });
    }
    assert_eq!((s.usage.input_tokens, s.usage.output_tokens), (30, 5));
}

#[test]
fn history_rebuilds_the_transcript_with_tool_results() {
    let history = vec![
        Message::user("find foo"),
        Message::assistant(vec![
            ContentBlock::Thinking {
                thinking: "plan".into(),
                signature: Some("s".into()),
            },
            ContentBlock::Text {
                text: "Searching.".into(),
            },
            ContentBlock::ToolUse {
                id: "t1".into(),
                name: "grep".into(),
                input: serde_json::json!({"pattern": "foo"}),
            },
        ]),
        Message::new(
            Role::Tool,
            vec![ContentBlock::ToolResult {
                tool_use_id: "t1".into(),
                output: "a.rs:1:abcd | foo".into(),
                is_error: false,
                images: Vec::new(),
            }],
        ),
        Message::assistant(vec![ContentBlock::Text {
            text: "Found.".into(),
        }]),
    ];
    let s = AppState::new(&TuiConfig {
        kinds: Vec::new(),
        model: Some(ModelRef::new("anthropic", "m")),
        session_id: "s".into(),
        cwd: PathBuf::from("/x"),
        history,
        auth: vec![AuthEntry {
            provider: "anthropic".into(),
            kind: "anthropic".into(),
            source: AuthSource::Keyring(CredentialKind::OAuth),
        }],
        thinking: Default::default(),
        skills: Vec::new(),
    });
    let kinds: Vec<&str> = s
        .entries
        .iter()
        .map(|e| match &e.kind {
            Kind::User(_) => "user",
            Kind::Assistant(_) => "assistant",
            Kind::Thinking(_) => "thinking",
            Kind::Tool(_) => "tool",
            Kind::Notice { .. } => "notice",
        })
        .collect();
    assert_eq!(
        kinds,
        ["user", "thinking", "assistant", "tool", "assistant"]
    );
    assert_eq!(tool(&s, 3).status, ToolStatus::Ok);
    assert_eq!(tool(&s, 3).output.as_deref(), Some("a.rs:1:abcd | foo"));
}

#[test]
fn project_context_in_history_shows_as_one_notice_line() {
    let s = AppState::new(&TuiConfig {
        kinds: Vec::new(),
        model: Some(ModelRef::new("anthropic", "m")),
        session_id: "s".into(),
        cwd: PathBuf::from("/x"),
        history: vec![
            Message::project_context("secret rules text"),
            Message::user("hello"),
        ],
        auth: vec![AuthEntry {
            provider: "anthropic".into(),
            kind: "anthropic".into(),
            source: AuthSource::Keyring(CredentialKind::OAuth),
        }],
        thinking: Default::default(),
        skills: Vec::new(),
    });
    assert_eq!(s.entries.len(), 2);
    match &s.entries[0].kind {
        Kind::Notice { text, error } => {
            assert!(!error);
            assert!(!text.contains("secret"));
        }
        _ => panic!("expected a notice"),
    }
    assert!(matches!(&s.entries[1].kind, Kind::User(t) if t == "hello"));
}

// ---- composer / commands ---------------------------------------------

#[test]
fn enter_submits_and_shift_or_alt_enter_inserts_a_newline() {
    let mut s = state();
    type_str(&mut s, "line one");
    s.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT));
    type_str(&mut s, "line two");
    s.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT));
    type_str(&mut s, "three");
    assert_eq!(s.composer.text(), "line one\nline two\nthree");

    let effects = s.handle_key(key(KeyCode::Enter));
    assert_eq!(
        effects,
        [Effect::Submit("line one\nline two\nthree".into())]
    );
    assert!(s.composer.is_empty() && s.busy);
    assert!(matches!(&s.entries[0].kind, Kind::User(t) if t.starts_with("line one")));
}

#[test]
fn without_a_provider_messages_are_kept_and_the_hint_says_to_log_in() {
    let mut s = state_with_auth(Vec::new());
    s.model = None;
    assert_eq!(s.model_label(), NO_PROVIDER);
    assert_eq!(s.auth_badge(), "no-auth");
    type_str(&mut s, "hello");
    assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
    assert_eq!(s.composer.text(), "hello");
    assert!(!s.busy);
    assert!(s.hint.as_ref().unwrap().0.contains("/login"));
}

#[test]
fn with_a_provider_but_no_model_the_hint_says_to_choose_a_model() {
    let mut s = state_with_auth(vec![auth_entry("anthropic", AuthSource::Env)]);
    s.model = None;
    assert!(s.model_label().contains("/model"));
    type_str(&mut s, "hello");
    assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
    assert_eq!(s.composer.text(), "hello");
    assert!(!s.busy);
    assert!(s.hint.as_ref().unwrap().0.contains("/model"));
}

#[test]
fn compact_is_busy_until_it_finishes_and_refused_during_a_turn() {
    let mut s = state();
    type_str(&mut s, "/compact the tests");
    let effects = s.handle_key(key(KeyCode::Enter));
    assert!(matches!(&effects[..], [Effect::Compact { focus }] if focus == "the tests"));
    assert!(s.busy && s.compacting);
    s.apply(AgentEvent::CompactionFinished {
        before: 100_000,
        after: 10_000,
        usage: Usage::default(),
    });
    s.apply(AgentEvent::RunFinished);
    assert!(!s.busy && !s.compacting);
    assert_eq!(s.stats.latest_in, Some(10_000));

    s.busy = true;
    type_str(&mut s, "/compact now");
    assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
    assert!(!s.compacting);
}

#[test]
fn submitting_while_busy_keeps_the_text_and_explains() {
    let mut s = state();
    s.busy = true;
    type_str(&mut s, "next");
    assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
    assert_eq!(s.composer.text(), "next");
    assert!(s.hint.is_some());
}

#[test]
fn up_and_down_recall_history_only_at_the_first_and_last_line() {
    let mut s = state();
    type_str(&mut s, "first");
    s.handle_key(key(KeyCode::Enter));
    s.apply(AgentEvent::RunFinished);
    type_str(&mut s, "a");
    s.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT));
    type_str(&mut s, "b");

    // On the second (last) line Up moves within the text.
    s.handle_key(key(KeyCode::Up));
    assert_eq!(s.composer.text(), "a\nb");
    // Now on the first line: Up recalls history.
    s.handle_key(key(KeyCode::Up));
    assert_eq!(s.composer.text(), "first");
    s.handle_key(key(KeyCode::Down));
    assert_eq!(s.composer.text(), "a\nb", "draft restored");
}

#[test]
fn the_stats_overlay_lets_you_keep_typing() {
    let mut s = state();
    s.overlay = Overlay::Stats { scroll: 0 };
    type_str(&mut s, "hi");
    assert!(matches!(s.overlay, Overlay::Stats { .. }));
    assert_eq!(s.composer.text(), "hi");
    // Sending a prompt leaves it open, so the numbers stay in view.
    s.handle_key(key(KeyCode::Enter));
    assert!(matches!(s.overlay, Overlay::Stats { .. }));
    s.handle_key(key(KeyCode::Esc));
    assert!(matches!(s.overlay, Overlay::None));
}

#[test]
fn typing_a_slash_opens_a_fuzzy_popup_that_closes_after_the_name() {
    let mut s = state();
    assert!(s.popup().is_none());
    type_str(&mut s, "/");
    assert_eq!(s.popup().unwrap().len(), 12);
    type_str(&mut s, "mo");
    let names: Vec<_> = s
        .popup()
        .unwrap()
        .into_iter()
        .map(|(c, _)| c.name)
        .collect();
    assert_eq!(names, ["model"]);
    type_str(&mut s, "zz");
    assert!(s.popup().is_none(), "no match, no popup");
    for _ in 0..2 {
        s.handle_key(key(KeyCode::Backspace));
    }
    type_str(&mut s, " arg");
    assert!(s.popup().is_none(), "arguments end the popup");

    let mut s = state();
    type_str(&mut s, "//literal");
    assert!(s.popup().is_none());
}

#[test]
fn popup_navigation_tab_completion_and_enter_to_run() {
    let mut s = state();
    type_str(&mut s, "/");
    for _ in 0..4 {
        s.handle_key(key(KeyCode::Down));
    }
    assert_eq!(s.popup_selected, 4);
    s.handle_key(key(KeyCode::Tab));
    assert_eq!(s.composer.text(), "/tools ");

    let mut s = state();
    type_str(&mut s, "/cl");
    let effects = s.handle_key(key(KeyCode::Enter));
    assert_eq!(effects, [Effect::Clear]);
    assert!(s.composer.is_empty());

    // Esc dismisses the popup by clearing the slash text.
    let mut s = state();
    type_str(&mut s, "/mo");
    s.handle_key(key(KeyCode::Esc));
    assert!(s.composer.is_empty());
}

#[test]
fn clear_resets_transcript_and_usage_and_ignores_the_old_runs_events() {
    let mut s = state();
    s.apply(AgentEvent::TokenDelta("old".into()));
    s.apply(AgentEvent::TurnCompleted {
        usage: Usage {
            input_tokens: 5,
            output_tokens: 5,
            ..Default::default()
        },
    });
    s.busy = true;
    type_str(&mut s, "/clear");
    let effects = s.handle_key(key(KeyCode::Enter));
    assert_eq!(effects, [Effect::Clear]);
    assert!(s.entries.is_empty() && s.usage == Usage::default() && !s.busy);
    assert!(s.needs_screen_clear, "the terminal screen is wiped too");

    // The cancelled run's trailing events must not repopulate the screen.
    s.apply(AgentEvent::TokenDelta("late".into()));
    s.apply(AgentEvent::Error("cancelled".into()));
    s.apply(AgentEvent::RunFinished);
    assert!(s.entries.is_empty());
    // ...but the next run is shown normally.
    s.apply(AgentEvent::TokenDelta("new".into()));
    assert_eq!(s.entries.len(), 1);

    s.session_cleared("sess-2".into());
    assert_eq!(s.session_id, "sess-2");
}

#[test]
fn unknown_commands_show_an_error_and_are_not_sent() {
    let mut s = state();
    type_str(&mut s, "/bogus");
    // Space closes the popup so Enter submits the line rather than picking.
    type_str(&mut s, " x");
    assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
    assert!(
        matches!(&s.entries[0].kind, Kind::Notice { text, error: true } if text.contains("/bogus"))
    );
    assert!(!s.busy);
}

#[test]
fn mcp_command_lists_servers_and_routes_replies_to_the_modal() {
    let mut s = state();
    type_str(&mut s, "/mcp");
    let effects = s.handle_key(key(KeyCode::Enter));
    let [Effect::McpList { req }] = effects[..] else {
        panic!("{effects:?}")
    };
    assert!(matches!(s.overlay, Overlay::Mcp(_)));
    s.mcp_reply(
        req,
        McpReply::List(vec![crate::McpEntry {
            name: "gh".into(),
            status: crate::McpStatus::Disabled,
            tools: 0,
            command: "gh-mcp".into(),
            auth_env: None,
            oauth: false,
        }]),
    );
    let effects = s.handle_key(key(KeyCode::Enter));
    assert!(matches!(
        &effects[..],
        [Effect::McpAction { name, action: McpAction::Enable, .. }] if name == "gh"
    ));
    s.handle_key(key(KeyCode::Esc)); // busy: Esc still closes
    assert!(matches!(s.overlay, Overlay::None));
}

#[test]
fn tools_help_and_quit_commands() {
    let mut s = state();
    type_str(&mut s, "/tools ");
    assert_eq!(s.handle_key(key(KeyCode::Enter)), [Effect::RequestTools]);
    assert!(matches!(&s.overlay, Overlay::Tools { specs: None, .. }));
    s.tools_loaded(vec![ToolSpec {
        name: "read".into(),
        description: "d".into(),
        input_schema: serde_json::json!({}),
    }]);
    assert!(matches!(&s.overlay, Overlay::Tools { specs: Some(v), .. } if v.len() == 1));
    s.handle_key(key(KeyCode::Esc));
    assert!(matches!(s.overlay, Overlay::None));

    type_str(&mut s, "/help ");
    s.handle_key(key(KeyCode::Enter));
    assert!(matches!(s.overlay, Overlay::Help { .. }));
    s.handle_key(key(KeyCode::Esc));

    s.busy = true;
    type_str(&mut s, "/quit ");
    assert_eq!(
        s.handle_key(key(KeyCode::Enter)),
        [Effect::Cancel, Effect::Quit],
        "quitting mid-run cancels it first"
    );
    assert!(s.should_quit);
}

// ---- /login and /logout -------------------------------------------------

fn auth_entry(provider: &str, source: AuthSource) -> AuthEntry {
    AuthEntry {
        provider: provider.into(),
        kind: "anthropic".into(),
        source,
    }
}

fn anthropic_kind() -> ProviderKind {
    ProviderKind {
        id: "anthropic".into(),
        label: "Anthropic".into(),
        oauth: true,
        oauth_label: "Claude Pro/Max account".into(),
        base_url: false,
    }
}

fn state_with_auth(auth: Vec<AuthEntry>) -> AppState {
    AppState::new(&TuiConfig {
        kinds: vec![anthropic_kind()],
        model: Some(ModelRef::new("anthropic", "claude-sonnet-5-5")),
        session_id: "sess-1".into(),
        cwd: PathBuf::from("/work/mot"),
        history: Vec::new(),
        auth,
        thinking: Default::default(),
        skills: Vec::new(),
    })
}

fn last_notice(s: &AppState) -> (&str, bool) {
    match &s.entries.last().expect("an entry").kind {
        Kind::Notice { text, error } => (text.as_str(), *error),
        _ => panic!("last entry is not a notice"),
    }
}

#[test]
fn startup_notice_only_when_the_active_provider_has_no_credential() {
    let s = state_with_auth(Vec::new());
    assert_eq!(s.auth_badge(), "no-auth");
    assert_eq!(
        last_notice(&s),
        ("Not signed in. Type /login to authenticate.", false)
    );

    let s = state_with_auth(vec![auth_entry("anthropic", AuthSource::None)]);
    assert_eq!(s.auth_badge(), "no-auth");
    assert_eq!(s.entries.len(), 1);

    // Another provider being signed in does not count.
    let s = state_with_auth(vec![auth_entry("my-gateway", AuthSource::Env)]);
    assert_eq!(s.auth_badge(), "no-auth");
    assert_eq!(s.entries.len(), 1);

    let s = state();
    assert_eq!(s.auth_badge(), "oauth");
    assert!(s.entries.is_empty());
}

#[test]
fn the_badge_follows_the_provider_of_the_active_model() {
    let mut s = state_with_auth(vec![
        auth_entry("anthropic", AuthSource::Env),
        auth_entry("work", AuthSource::Keyring(CredentialKind::ApiKey)),
    ]);
    assert_eq!(s.auth_badge(), "env");
    s.model = Some(ModelRef::new("work", "claude-x"));
    assert_eq!(s.auth_badge(), "api-key");
    s.model = Some(ModelRef::new("anthropic", "claude-x"));
    assert_eq!(s.auth_badge(), "env");
    // A slash inside the model id does not matter: the provider is its own field.
    s.model = Some(ModelRef::new("work", "vendor/model"));
    assert_eq!(s.auth_badge(), "api-key");
    s.model = Some(ModelRef::new("unknown", "claude-x"));
    assert_eq!(s.auth_badge(), "no-auth");
}

/// Open `/login`, choose API key for the provider chosen by the steps in `go`.
fn open_login(s: &mut AppState) {
    type_str(s, "/login ");
    assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
    assert!(matches!(s.overlay, Overlay::Login(_)));
}

#[test]
fn the_first_login_opens_the_model_picker_without_selecting_a_model() {
    let mut s = state_with_auth(Vec::new());
    s.model = None;
    assert_eq!(s.model_label(), NO_PROVIDER);
    open_login(&mut s);

    s.handle_key(key(KeyCode::Enter)); // type: Anthropic
    s.handle_key(key(KeyCode::Enter)); // name: the default, "anthropic"
    s.handle_key(key(KeyCode::Down)); // API Key
    s.handle_key(key(KeyCode::Enter));
    s.handle_paste("sk-live-123\n");
    let effects = s.handle_key(key(KeyCode::Enter));
    assert_eq!(
        effects,
        [Effect::SaveApiKey {
            req: 1,
            provider: "anthropic".into(),
            new_kind: Some("anthropic".into()),
            base_url: None,
            key: Secret::new("sk-live-123"),
        }]
    );
    assert!(matches!(s.overlay, Overlay::Login(_)));

    let entries = vec![auth_entry(
        "anthropic",
        AuthSource::Keyring(CredentialKind::ApiKey),
    )];
    let effects = s.auth_reply(1, AuthReply::Entries(Ok(entries)));
    assert_eq!(effects, [Effect::RequestModels]);
    assert!(matches!(s.overlay, Overlay::Models(_)));
    assert!(s.model.is_none());
    let (text, error) = last_notice(&s);
    assert_eq!(text, "Saved API key for anthropic (api-key).");
    assert!(!error && !text.contains("sk-live"));
}

#[test]
fn signing_in_again_replaces_the_login_and_keeps_the_active_model() {
    let mut s = state_with_auth(vec![auth_entry("anthropic", AuthSource::None)]);
    assert_eq!(s.auth_badge(), "no-auth");
    open_login(&mut s);
    s.handle_key(key(KeyCode::Enter)); // [anthropic]
    s.handle_key(key(KeyCode::Down));
    s.handle_key(key(KeyCode::Enter)); // API Key
    s.handle_paste("sk-2");
    let effects = s.handle_key(key(KeyCode::Enter));
    assert!(matches!(
        effects.as_slice(),
        [Effect::SaveApiKey { new_kind: None, .. }]
    ));
    let entries = vec![auth_entry(
        "anthropic",
        AuthSource::Keyring(CredentialKind::ApiKey),
    )];
    assert!(s.auth_reply(1, AuthReply::Entries(Ok(entries))).is_empty());
    assert_eq!(s.auth_badge(), "api-key");
}

#[test]
fn login_errors_keep_the_modal_open_and_stale_replies_are_ignored() {
    let mut s = state_with_auth(vec![auth_entry("anthropic", AuthSource::None)]);
    open_login(&mut s);
    s.handle_key(key(KeyCode::Enter));
    s.handle_key(key(KeyCode::Down));
    s.handle_key(key(KeyCode::Enter)); // API key step
    type_str(&mut s, "k");
    s.handle_key(key(KeyCode::Enter)); // req 1
    s.auth_reply(1, AuthReply::Entries(Err("keyring locked".into())));
    let Overlay::Login(m) = &s.overlay else {
        panic!("modal stays open on error");
    };
    assert_eq!(m.error.as_deref(), Some("keyring locked"));
    assert_eq!(s.auth_badge(), "no-auth");

    // Abandon mid-request, then open a new flow: the old reply is ignored.
    type_str(&mut s, "k");
    s.handle_key(key(KeyCode::Enter)); // req 2
    s.handle_key(key(KeyCode::Esc));
    assert!(matches!(s.overlay, Overlay::None));
    assert!(
        s.auth_reply(2, AuthReply::Entries(Ok(Vec::new())))
            .is_empty()
    );
    assert!(matches!(s.overlay, Overlay::None));
    assert!(
        s.entries
            .iter()
            .all(|e| !matches!(&e.kind, Kind::Notice { text, .. } if text.starts_with("Saved")))
    );

    open_login(&mut s);
    s.handle_key(key(KeyCode::Enter));
    s.handle_key(key(KeyCode::Enter)); // BeginOAuth, req 3
    s.auth_reply(
        2,
        AuthReply::Oauth(Ok(OAuthStart {
            auth_url: "u".into(),
            listening: false,
            state: "s".into(),
        })),
    );
    let Overlay::Login(m) = &s.overlay else {
        panic!("still open");
    };
    assert!(matches!(m.step, crate::login::LoginStep::Starting));
}

#[test]
fn logout_command_lists_requests_status_and_removes_the_credential() {
    let anthropic = auth_entry("anthropic", AuthSource::Keyring(CredentialKind::OAuth));
    let mut s = state_with_auth(vec![anthropic.clone()]);
    assert_eq!(s.auth_badge(), "oauth");
    type_str(&mut s, "/logout ");
    assert_eq!(
        s.handle_key(key(KeyCode::Enter)),
        [Effect::AuthStatus { req: 1 }]
    );
    assert!(matches!(s.overlay, Overlay::Logout(_)));
    s.auth_reply(1, AuthReply::Status(vec![anthropic]));
    let effects = s.handle_key(key(KeyCode::Enter));
    assert_eq!(
        effects,
        [Effect::Logout {
            req: 2,
            provider: "anthropic".into()
        }]
    );
    s.auth_reply(
        2,
        AuthReply::Entries(Ok(vec![auth_entry("anthropic", AuthSource::None)])),
    );
    assert!(matches!(s.overlay, Overlay::None));
    assert_eq!(s.auth_badge(), "no-auth");
    assert_eq!(last_notice(&s), ("Signed out of anthropic.", false));
}

#[test]
fn logout_with_only_external_credentials_does_nothing() {
    let env = auth_entry("anthropic", AuthSource::Env);
    let mut s = state_with_auth(vec![env.clone()]);
    type_str(&mut s, "/logout ");
    s.handle_key(key(KeyCode::Enter));
    s.auth_reply(1, AuthReply::Status(vec![env]));
    assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
    assert!(matches!(s.overlay, Overlay::Logout(_)));
    assert_eq!(s.auth_badge(), "env");
    s.handle_key(key(KeyCode::Esc));
    assert!(matches!(s.overlay, Overlay::None));
}

// ---- Ctrl+C / Esc -----------------------------------------------------

#[test]
fn esc_and_ctrl_c_cancel_a_running_turn_without_quitting() {
    let mut s = state();
    s.busy = true;
    assert_eq!(s.handle_key(key(KeyCode::Esc)), [Effect::Cancel]);
    assert!(!s.should_quit);

    assert_eq!(s.handle_key(ctrl('c')), [Effect::Cancel]);
    assert_eq!(s.handle_key(ctrl('c')), [Effect::Cancel]);
    assert!(
        !s.should_quit,
        "Ctrl+C never quits, however often it is pressed"
    );
}

#[test]
fn ctrl_c_when_idle_points_at_ctrl_d() {
    let mut s = state();
    assert!(s.handle_key(ctrl('c')).is_empty());
    assert!(!s.should_quit);
    assert!(s.hint.as_ref().unwrap().0.contains("Ctrl+D"));
}

#[test]
fn ctrl_c_clears_the_input_whether_or_not_a_turn_is_running() {
    let mut s = state();
    type_str(&mut s, "draft");
    assert!(s.handle_key(ctrl('c')).is_empty());
    assert!(s.composer.is_empty());
    assert!(s.hint.is_none(), "clearing text needs no hint");

    s.busy = true;
    type_str(&mut s, "draft");
    assert!(s.handle_key(ctrl('c')).is_empty(), "only clears");
    assert!(s.composer.is_empty());
    assert_eq!(s.handle_key(ctrl('c')), [Effect::Cancel]);
}

#[test]
fn ctrl_c_clears_then_closes_the_overlay_then_cancels() {
    let mut s = state();
    s.busy = true;
    s.overlay = Overlay::Stats { scroll: 0 };
    type_str(&mut s, "draft");
    assert!(s.handle_key(ctrl('c')).is_empty());
    assert!(s.composer.is_empty());
    assert!(matches!(s.overlay, Overlay::Stats { .. }));
    assert!(s.handle_key(ctrl('c')).is_empty());
    assert!(matches!(s.overlay, Overlay::None));
    assert_eq!(s.handle_key(ctrl('c')), [Effect::Cancel]);
}

#[test]
fn esc_closes_the_overlay_first_and_then_cancels_the_turn() {
    for overlay in [Overlay::Stats { scroll: 0 }, Overlay::Help { scroll: 0 }] {
        let mut s = state();
        s.busy = true;
        type_str(&mut s, "draft");
        s.overlay = overlay;
        assert!(s.handle_key(key(KeyCode::Esc)).is_empty());
        assert!(matches!(s.overlay, Overlay::None));
        assert_eq!(s.handle_key(key(KeyCode::Esc)), [Effect::Cancel]);
        assert_eq!(s.composer.text(), "draft");
    }
}

#[test]
fn ctrl_d_quits_on_an_empty_input_and_cancels_a_running_turn_first() {
    let mut s = state();
    assert_eq!(s.handle_key(ctrl('d')), [Effect::Quit]);
    assert!(s.should_quit);

    let mut s = state();
    s.busy = true;
    assert_eq!(s.handle_key(ctrl('d')), [Effect::Cancel, Effect::Quit]);
}

#[test]
fn ctrl_d_with_text_deletes_forward_like_readline() {
    let mut s = state();
    type_str(&mut s, "abc");
    s.handle_key(key(KeyCode::Home));
    assert!(s.handle_key(ctrl('d')).is_empty());
    assert!(!s.should_quit);
    assert_eq!(s.composer.text(), "bc");
    // Emptied again: the next Ctrl+D quits.
    s.handle_key(key(KeyCode::Delete));
    s.handle_key(key(KeyCode::Delete));
    assert_eq!(s.handle_key(ctrl('d')), [Effect::Quit]);
}

#[test]
fn ctrl_d_quits_from_inside_an_overlay_and_ctrl_c_closes_it() {
    let mut s = state();
    type_str(&mut s, "/help");
    s.handle_key(key(KeyCode::Enter));
    assert!(matches!(s.overlay, Overlay::Help { .. }));
    s.handle_key(ctrl('c'));
    assert!(matches!(s.overlay, Overlay::None));

    type_str(&mut s, "/help");
    s.handle_key(key(KeyCode::Enter));
    assert_eq!(s.handle_key(ctrl('d')), [Effect::Quit]);
}

#[test]
fn expired_hints_are_cleared_by_tick() {
    let mut s = state();
    s.set_hint("hello");
    assert!(!s.tick(Instant::now()));
    assert!(s.tick(Instant::now() + HINT_TTL + Duration::from_millis(1)));
    assert!(s.hint.is_none());
}

#[test]
fn thinking_command_sets_and_rejects_levels() {
    let last_notice = |s: &AppState| match &s.entries.last().unwrap().kind {
        Kind::Notice { text, error } => (text.clone(), *error),
        _ => panic!("no notice"),
    };

    let mut s = state();
    type_str(&mut s, "/thinking");
    // Enter on the bare name opens the level list instead of running.
    assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
    assert_eq!(s.composer.text(), "/thinking ");
    assert_eq!(s.popup().unwrap().len(), ThinkingLevel::ALL.len());

    type_str(&mut s, "HIGH");
    assert_eq!(
        s.handle_key(key(KeyCode::Enter)),
        [Effect::SetThinking(ThinkingLevel::High)]
    );
    assert_eq!(s.thinking, ThinkingLevel::High);
    assert_eq!(last_notice(&s), ("Thinking set to high".into(), false));

    type_str(&mut s, "/thinking ultra");
    assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
    assert_eq!(s.thinking, ThinkingLevel::High, "unchanged on a bad level");
    let (text, error) = last_notice(&s);
    assert!(
        error && text.contains("xhigh") && text.contains("max"),
        "{text}"
    );

    type_str(&mut s, "/thinking xhigh");
    assert_eq!(
        s.handle_key(key(KeyCode::Enter)),
        [Effect::SetThinking(ThinkingLevel::XHigh)]
    );
    assert_eq!(last_notice(&s), ("Thinking set to xhigh".into(), false));
}

#[test]
fn thinking_levels_complete_from_the_popup_starting_on_the_current_one() {
    let selected = |s: &AppState| s.popup().unwrap()[s.popup_selected].0.clone();

    let mut s = state();
    s.thinking = ThinkingLevel::Medium;
    type_str(&mut s, "/thinking ");
    assert_eq!(selected(&s).name, "medium");
    assert!(selected(&s).description.ends_with("(current)"));
    s.handle_key(key(KeyCode::Down));
    assert_eq!(
        s.handle_key(key(KeyCode::Enter)),
        [Effect::SetThinking(ThinkingLevel::High)]
    );
    assert!(s.composer.is_empty());

    // Every level typed in full selects itself, even inside another name.
    for level in ThinkingLevel::ALL {
        type_str(&mut s, &format!("/thinking {level}"));
        assert_eq!(selected(&s).name, level.as_str());
        s.handle_key(key(KeyCode::Esc));
    }

    // Tab fills the value in without applying it.
    type_str(&mut s, "/thinking me");
    assert!(s.handle_key(key(KeyCode::Tab)).is_empty());
    assert_eq!(s.composer.text(), "/thinking medium");
    assert_eq!(s.thinking, ThinkingLevel::High);
}

#[test]
fn enter_on_an_alias_runs_its_command() {
    for (typed, effect) in [
        ("/new", Effect::Clear),
        ("/switch", Effect::RequestModels),
        ("/exit", Effect::Quit),
    ] {
        let mut s = state();
        type_str(&mut s, typed);
        assert_eq!(s.handle_key(key(KeyCode::Enter)), [effect], "{typed}");
    }
}

// ---- /model picker ----------------------------------------------------

fn picker_state() -> AppState {
    let mut s = state();
    type_str(&mut s, "/model");
    let effects = s.handle_key(key(KeyCode::Enter));
    assert_eq!(effects, [Effect::RequestModels]);
    s.models_loaded(Ok(vec![
        model("claude-haiku-5-5", "Claude Haiku 5.5"),
        model("claude-sonnet-5-5", "Claude Sonnet 5.5"),
        model("claude-opus-5-5", "Claude Opus 5.5"),
    ]));
    s
}

fn picker(s: &AppState) -> &ModelPicker {
    match &s.overlay {
        Overlay::Models(p) => p,
        _ => panic!("model picker is not open"),
    }
}

#[test]
fn picker_opens_loading_then_starts_on_the_current_model() {
    let mut s = state();
    type_str(&mut s, "/model ");
    s.handle_key(key(KeyCode::Enter));
    assert!(picker(&s).models.is_none(), "loading");
    s.models_loaded(Ok(vec![model("a", "A"), model("claude-sonnet-5-5", "S")]));
    assert_eq!(picker(&s).selected, 1);

    // A failed listing is shown instead of hanging on "loading".
    let mut s = state();
    type_str(&mut s, "/model ");
    s.handle_key(key(KeyCode::Enter));
    s.models_loaded(Err("offline".into()));
    assert_eq!(picker(&s).error.as_deref(), Some("offline"));
}

#[test]
fn picker_fuzzy_filters_as_you_type_and_enter_switches_the_model() {
    let mut s = picker_state();
    type_str(&mut s, "opus");
    // Matching is fuzzy over what the picker shows, so loose hits are allowed;
    // the best one comes first.
    assert!(!picker(&s).matches().is_empty());
    assert_eq!(picker(&s).selected_model().unwrap().id, "claude-opus-5-5");

    let before = s.model.clone();
    let effects = s.handle_key(key(KeyCode::Enter));
    assert_eq!(
        effects,
        [Effect::SetModel(ModelRef::new(
            "anthropic",
            "claude-opus-5-5"
        ))]
    );
    assert!(matches!(s.overlay, Overlay::None));
    // The backend decides: until it confirms, nothing changes here.
    assert_eq!(s.model, before);
    let notices = s.entries.len();

    s.apply(AgentEvent::ModelChanged(ModelRef::new(
        "anthropic",
        "claude-opus-5-5",
    )));
    assert_eq!(s.model, Some(ModelRef::new("anthropic", "claude-opus-5-5")));
    assert_eq!(s.entries.len(), notices + 1);
    assert!(matches!(
        &s.entries.last().unwrap().kind,
        Kind::Notice { text, error: false } if text == "Model set to anthropic/claude-opus-5-5"
    ));
}

#[test]
fn a_refused_switch_keeps_the_model_and_shows_the_reason() {
    let mut s = picker_state();
    let before = s.model.clone();
    s.apply(AgentEvent::Error(
        "cannot switch to work/m: not authenticated: not signed in to work".into(),
    ));
    assert_eq!(s.model, before);
    assert!(matches!(
        &s.entries.last().unwrap().kind,
        Kind::Notice { text, error: true } if text.contains("not signed in to work")
    ));
}

#[test]
fn picker_matches_display_names_and_navigation_wraps() {
    let mut s = picker_state();
    type_str(&mut s, "haiku 5");
    assert_eq!(picker(&s).selected_model().unwrap().id, "claude-haiku-5-5");

    for _ in 0..4 {
        s.handle_key(key(KeyCode::Backspace));
    }
    // Query "haik" still matches only haiku; clear it and wrap around.
    s.handle_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
    assert_eq!(picker(&s).matches().len(), 3);
    s.handle_key(key(KeyCode::Up));
    assert_eq!(
        picker(&s).selected,
        2,
        "Up from the top wraps to the bottom"
    );
    s.handle_key(key(KeyCode::Down));
    assert_eq!(picker(&s).selected, 0);
}

#[test]
fn picker_with_no_matches_ignores_enter_and_esc_closes_without_switching() {
    let mut s = picker_state();
    type_str(&mut s, "zzzz");
    assert!(picker(&s).matches().is_empty());
    assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
    assert!(matches!(s.overlay, Overlay::Models(_)));
    s.handle_key(key(KeyCode::Esc));
    assert!(matches!(s.overlay, Overlay::None));
    assert_eq!(
        s.model,
        Some(ModelRef::new("anthropic", "claude-sonnet-5-5"))
    );
}

#[test]
fn model_argument_prefilters_the_picker() {
    let mut s = state();
    type_str(&mut s, "/model son");
    s.handle_key(key(KeyCode::Enter));
    assert_eq!(picker(&s).query, "son");
    s.models_loaded(Ok(vec![
        model("claude-haiku", "H"),
        model("claude-sonnet", "S"),
    ]));
    assert_eq!(picker(&s).selected_model().unwrap().id, "claude-sonnet");
}

#[test]
fn project_context_notice_names_what_was_loaded() {
    let n = |instructions, skills| {
        project_context_notice(ProjectContextInfo {
            instructions,
            skills,
        })
    };
    assert_eq!(n(true, 0), "Loaded project instructions (AGENTS.md)");
    assert_eq!(
        n(true, 3),
        "Loaded project instructions (AGENTS.md) and 3 skills"
    );
    assert_eq!(
        n(true, 1),
        "Loaded project instructions (AGENTS.md) and 1 skill"
    );
    assert_eq!(n(false, 2), "Loaded 2 skills");
}

fn skilled() -> AppState {
    let mut s = state();
    s.skills = vec![SkillSummary {
        name: "pdf".into(),
        description: "Work with PDFs".into(),
        path: "/s/pdf/SKILL.md".into(),
    }];
    s
}

#[test]
fn skill_command_shows_one_notice_and_sends_the_message_to_the_backend() {
    let mut s = skilled();
    type_str(&mut s, "/skill:pdf merge a and b");
    let effects = s.handle_key(key(KeyCode::Enter));
    assert_eq!(
        effects,
        [Effect::ActivateSkill {
            name: "pdf".into(),
            input: "merge a and b".into()
        }]
    );
    assert!(s.busy);
    let kinds: Vec<_> = s.entries.iter().map(|e| &e.kind).collect();
    assert!(
        matches!(kinds[0], Kind::Notice { text, error: false } if text == "Activated skill pdf")
    );
    assert!(matches!(kinds[1], Kind::User(t) if t == "merge a and b"));
}

#[test]
fn a_bare_skill_command_activates_without_starting_a_turn() {
    let mut s = skilled();
    type_str(&mut s, "/skill:pdf");
    let effects = s.handle_key(key(KeyCode::Enter));
    assert_eq!(
        effects,
        [Effect::ActivateSkill {
            name: "pdf".into(),
            input: String::new()
        }]
    );
    assert!(!s.busy);
}

#[test]
fn unknown_skills_are_an_error_and_send_nothing() {
    let mut s = skilled();
    type_str(&mut s, "/skill:nope hi");
    assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
    assert!(matches!(
        &s.entries[0].kind,
        Kind::Notice { error: true, .. }
    ));
}

#[test]
fn skills_command_opens_the_list_and_history_shows_activations_as_notices() {
    let mut s = skilled();
    type_str(&mut s, "/skills");
    assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
    assert!(matches!(s.overlay, Overlay::Skills { .. }));

    let mut s = state();
    s.load_history(&[
        Message::activated_skill("pdf", "secret instructions"),
        Message::user("hello"),
    ]);
    match &s.entries[0].kind {
        Kind::Notice { text, .. } => assert_eq!(text, "Activated skill pdf"),
        _ => panic!("expected a notice"),
    }
    assert_eq!(s.entries.len(), 2);
}

#[test]
fn popup_offers_skill_names_and_completes_instead_of_running_them() {
    let mut s = skilled();
    type_str(&mut s, "/skill:p");
    let names: Vec<_> = s
        .popup()
        .unwrap()
        .into_iter()
        .map(|(i, _)| i.name)
        .collect();
    assert_eq!(names, ["skill:pdf"]);

    // Enter completes (a message usually follows) and sends nothing.
    assert!(s.handle_key(key(KeyCode::Enter)).is_empty());
    assert_eq!(s.composer.text(), "/skill:pdf ");
    assert!(s.popup().is_none());
    assert!(s.entries.is_empty());

    let mut s = skilled();
    type_str(&mut s, "/skill:");
    s.handle_key(key(KeyCode::Tab));
    assert_eq!(s.composer.text(), "/skill:pdf ");
}
