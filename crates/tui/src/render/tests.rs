use super::overlays::stats_lines;
use super::*;
use crate::AuthSource;
use crate::TuiConfig;
use crate::transcript::SPINNER;
use crate::{AuthEntry, CredentialKind};
use mot_core::AgentEvent;
use std::path::PathBuf;

#[test]
fn stats_show_totals_cached_prefix_and_tool_counts() {
    let mut s = state();
    s.stats.window = Some((s.model.clone().unwrap(), 200_000));
    s.apply(AgentEvent::TurnStarted {
        turn: 1,
        context: mot_core::ContextSizes {
            tools: 4000,
            conversation: 4000,
            ..Default::default()
        },
    });
    s.apply(AgentEvent::RequestSent {
        harness: std::time::Duration::from_millis(7),
    });
    s.apply(AgentEvent::TokenDelta("x".into()));
    for (id, name) in [("1", "read"), ("2", "read"), ("3", "bash")] {
        s.apply(AgentEvent::ToolCallStarted {
            id: id.into(),
            name: name.into(),
            input: serde_json::json!({}),
        });
        s.apply(AgentEvent::ToolCallFinished {
            id: id.into(),
            output: String::new(),
            is_error: false,
        });
    }
    s.apply(AgentEvent::TurnCompleted {
        usage: mot_core::Usage {
            input_tokens: 500,
            output_tokens: 100,
            cache_read_tokens: 1000,
            cache_write_tokens: 500,
        },
    });
    let text: Vec<String> = stats_lines(&s)
        .iter()
        .map(|l| l.spans.iter().map(|sp| sp.content.as_ref()).collect())
        .collect();
    let all = text.join("\n");
    assert!(all.contains("2.1k (2.0k in, 100 out)"), "{all}");
    assert!(all.contains("500 uncached · 1.0k cache read · 500 cache write"));
    assert!(all.contains("2.0k / 200.0k (1.0%)"));
    assert!(all.contains("(harness 7.0ms)"));
    assert!(all.contains("3 (0 failed) · read 2, bash 1"));
    let tools = text
        .iter()
        .position(|l| l.contains("tool definitions"))
        .unwrap();
    assert!(text[tools].contains("1.0k / 1.0k"), "{}", text[tools]);
    assert!(text[tools + 3].contains("conversation") && text[tools + 3].contains("0 / 1.0k"));
}

fn state() -> AppState {
    AppState::new(&TuiConfig {
        kinds: Vec::new(),
        model: Some(mot_core::ModelRef::new("anthropic", "claude-sonnet-5-5")),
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

/// Everything the terminal would show for a fresh render: scrollback
/// lines, then the live area.
fn screen(state: &mut AppState, w: u16, h: u16) -> Vec<String> {
    state.flushed = 0;
    state.flushed_lines = 0;
    let mut off = Offscreen::default();
    let mut cache = ViewCache::default();
    let frame = off.render(state, &mut cache, w, h, Instant::now(), false);
    let mut out: Vec<String> = frame.scrollback.iter().map(line_text).collect();
    out.extend(rows(frame.buffer));
    out
}

/// Only the live area of the next frame (flush progress is kept).
fn live(state: &mut AppState, w: u16, h: u16) -> Vec<String> {
    let mut off = Offscreen::default();
    let mut cache = ViewCache::default();
    let frame = off.render(state, &mut cache, w, h, Instant::now(), false);
    rows(frame.buffer)
}

#[test]
fn a_retry_shows_a_countdown_until_the_reply_starts() {
    let mut s = state();
    s.busy = true;
    s.apply(AgentEvent::Retrying {
        reason: mot_core::RetryReason::Overloaded(529),
        delay: std::time::Duration::from_secs(600),
        attempt: 2,
        max_attempts: 5,
    });
    let text = screen(&mut s, 80, 24).join("\n");
    assert!(
        text.contains("overloaded (529), retry 2/5 in 600s"),
        "{text}"
    );
    s.apply(AgentEvent::TokenDelta("hi".into()));
    let text = screen(&mut s, 80, 24).join("\n");
    assert!(!text.contains("overloaded"), "{text}");
    assert!(text.contains("working"), "{text}");
}

fn line_text(line: &Line<'_>) -> String {
    line.spans.iter().map(|s| s.content.as_ref()).collect()
}

fn rows(buf: &Buffer) -> Vec<String> {
    (0..buf.area.height)
        .map(|y| {
            (0..buf.area.width)
                .map(|x| buf[(x, y)].symbol().to_string())
                .collect::<String>()
                .trim_end()
                .to_string()
        })
        .collect()
}

fn tool_started(id: &str, name: &str, input: serde_json::Value) -> AgentEvent {
    AgentEvent::ToolCallStarted {
        id: id.into(),
        name: name.into(),
        input,
    }
}

#[test]
fn running_tools_show_a_spinner_and_failed_ones_a_cross() {
    let mut s = state();
    s.apply(tool_started(
        "a",
        "bash",
        serde_json::json!({"command": "sleep 5"}),
    ));
    let out = screen(&mut s, 60, 10);
    let first = out[0].chars().next().unwrap();
    assert!(SPINNER.iter().any(|f| f.starts_with(first)), "{:?}", out[0]);
    assert!(out[0].contains("[bash] sleep 5"));

    s.apply(AgentEvent::ToolCallFinished {
        id: "a".into(),
        output: "[exit code 1]".into(),
        is_error: true,
    });
    let out = screen(&mut s, 60, 10);
    assert!(out[0].starts_with("✗ [bash] sleep 5"), "{:?}", out[0]);
}

#[test]
fn streaming_markdown_renders_in_the_assistant_block() {
    let mut s = state();
    s.apply(AgentEvent::TokenDelta(
        "# Title\nSome `code` here\n```rust\nfn x() {}".into(),
    ));
    let out = screen(&mut s, 60, 12);
    assert_eq!(out[0], "  Title");
    assert_eq!(out[1], "  Some code here");
    assert_eq!(out[2], "    ┌─ rust");
    assert_eq!(out[3], "    │ fn x() {}");
}

#[test]
fn status_bar_shows_model_location_and_context() {
    let mut s = state();
    s.branch = Some("main".into());
    s.stats.latest_in = Some(12_345);
    s.stats.window = s.model.clone().map(|m| (m, 200_000));
    let out = screen(&mut s, 90, 10);
    let bar = out.last().unwrap();
    assert!(bar.contains("anthropic/claude-sonnet-5-5"), "{bar}");
    assert!(bar.contains("mot (main)"), "{bar}");
    assert!(!bar.contains("session"), "{bar}");
    assert!(bar.trim_end().ends_with("12.3k / 200.0k (6.2%)"), "{bar}");
}

#[test]
fn thinking_level_follows_the_model_name_in_the_welcome_header_and_status_bar() {
    let mut s = state();
    s.entries.clear();
    s.thinking = mot_core::ThinkingLevel::Medium;
    let out = screen(&mut s, 90, 14);
    let with_level: Vec<_> = out
        .iter()
        .filter(|l| l.contains("claude-sonnet-5-5 (medium)"))
        .collect();
    assert_eq!(
        with_level.len(),
        2,
        "welcome header and status bar: {out:?}"
    );
}

#[test]
fn slash_popup_appears_above_the_composer_with_matching_commands() {
    let mut s = state();
    s.composer.insert_str("/cl");
    let out = screen(&mut s, 70, 20);
    let line = out
        .iter()
        .find(|l| l.contains("/clear"))
        .expect("popup row");
    assert!(line.contains("Clear the conversation"), "{line}");
    assert!(!out.iter().any(|l| l.contains("/tools")), "filtered out");
}

#[test]
fn thinking_popup_lists_levels_without_a_slash() {
    let mut s = state();
    s.composer.insert_str("/thinking ");
    let out = screen(&mut s, 70, 20);
    assert!(out.iter().any(|l| l.contains("(current)")), "{out:#?}");
    let row = out.iter().find(|l| l.contains("xhigh")).expect("level row");
    assert!(!row.contains('/'), "{row}");
}

#[test]
fn model_picker_lists_models_and_marks_the_active_one() {
    let mut s = state();
    s.composer.insert_str("/model ");
    s.handle_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Enter,
        crossterm::event::KeyModifiers::NONE,
    ));
    let loading = screen(&mut s, 90, 30);
    assert!(loading.iter().any(|l| l.contains("Loading models")));

    s.models_loaded(Ok(vec![
        mot_core::ModelInfo {
            id: "claude-haiku-5-5".into(),
            display_name: "Claude Haiku 5.5".into(),
            provider: "anthropic".into(),
            context_window: Some(1_000_000),
            max_output_tokens: None,
        },
        mot_core::ModelInfo {
            id: "claude-sonnet-5-5".into(),
            display_name: "Claude Sonnet 5.5".into(),
            provider: "anthropic".into(),
            context_window: Some(200_000),
            max_output_tokens: None,
        },
    ]));
    let out = screen(&mut s, 90, 30);
    assert!(out.iter().any(|l| l.contains("Select model")));
    let active = out
        .iter()
        .find(|l| l.contains("✓ anthropic/claude-sonnet-5-5"))
        .expect("active marked");
    assert!(
        active.contains("Claude Sonnet 5.5") && active.contains("200.0k"),
        "{active}"
    );
    assert!(
        out.iter()
            .any(|l| l.contains("  anthropic/claude-haiku-5-5"))
    );
}

#[test]
fn empty_transcript_shows_the_header_and_a_welcome_hint() {
    let mut s = state();
    let out = screen(&mut s, 80, 20);
    let version = format!("mot v{}", env!("CARGO_PKG_VERSION"));
    assert!(out.iter().any(|l| l.contains(&version)), "{out:?}");
    assert!(
        out.iter()
            .any(|l| l.contains('█') && l.contains("claude-sonnet-5-5")),
        "{out:?}"
    );
    assert!(out.iter().any(|l| l.contains("/ opens commands")));
}

#[test]
fn project_context_keeps_the_header_and_adds_a_line_to_the_welcome() {
    let mut s = AppState::new(&TuiConfig {
        kinds: Vec::new(),
        model: Some(mot_core::ModelRef::new("anthropic", "claude-sonnet-5-5")),
        session_id: "sess-1".into(),
        cwd: PathBuf::from("/work/mot"),
        history: vec![mot_core::Message::project_context("rules")],
        auth: vec![auth_entry(
            "anthropic",
            AuthSource::Keyring(CredentialKind::OAuth),
        )],
        thinking: Default::default(),
        skills: Vec::new(),
    });
    let out = screen(&mut s, 80, 20);
    let version = format!("mot v{}", env!("CARGO_PKG_VERSION"));
    assert!(out.iter().any(|l| l.contains(&version)), "{out:?}");
    assert!(out.iter().any(|l| l.contains("/ opens commands")));
    assert!(
        out.iter()
            .any(|l| l.contains("Loaded project instructions"))
    );
}

fn row_text(row: &str) -> String {
    row.chars().filter(|c| !c.is_whitespace()).collect()
}

fn state_with_auth(auth: Vec<AuthEntry>) -> AppState {
    AppState::new(&TuiConfig {
        kinds: vec![
            crate::ProviderKind {
                id: "anthropic".into(),
                label: "Anthropic".into(),
                oauth: true,
                oauth_label: "Claude Pro/Max account".into(),
                base_url: false,
            },
            crate::ProviderKind {
                id: "keyed".into(),
                label: "Keyed".into(),
                oauth: false,
                oauth_label: "Claude Pro/Max account".into(),
                base_url: false,
            },
        ],
        model: Some(mot_core::ModelRef::new("anthropic", "claude-sonnet-5-5")),
        session_id: "sess-1".into(),
        cwd: PathBuf::from("/work/mot"),
        history: Vec::new(),
        auth,
        thinking: Default::default(),
        skills: Vec::new(),
    })
}

fn auth_entry(provider: &str, source: AuthSource) -> AuthEntry {
    AuthEntry {
        provider: provider.into(),
        kind: "anthropic".into(),
        source,
    }
}

fn press(s: &mut AppState, code: crossterm::event::KeyCode) {
    s.handle_key(crossterm::event::KeyEvent::new(
        code,
        crossterm::event::KeyModifiers::NONE,
    ));
}

#[test]
fn status_bar_shows_the_auth_badge_next_to_the_model() {
    let cases = [
        (AuthSource::Keyring(CredentialKind::OAuth), "oauth"),
        (AuthSource::Keyring(CredentialKind::ApiKey), "api-key"),
        (AuthSource::Env, "env"),
        (AuthSource::None, "no-auth"),
    ];
    for (source, badge) in cases {
        let mut s = state_with_auth(vec![auth_entry("anthropic", source)]);
        let out = screen(&mut s, 100, 10);
        let bar = out.last().unwrap();
        assert!(
            bar.contains(&format!("claude-sonnet-5-5 (off) {badge} │")),
            "{bar}"
        );
    }
    // No entry for the active provider.
    let mut s = state_with_auth(vec![auth_entry("my-gateway", AuthSource::Env)]);
    let out = screen(&mut s, 100, 10);
    assert!(
        out.last()
            .unwrap()
            .contains("claude-sonnet-5-5 (off) no-auth │")
    );
}

#[test]
fn narrow_status_bar_drops_the_badge_before_anything_else() {
    let mut s = state();
    s.branch = Some("main".into());
    s.stats.latest_in = Some(12_345);
    s.stats.window = s.model.clone().map(|m| (m, 200_000));
    let wide = screen(&mut s, 100, 10);
    assert!(
        wide.last()
            .unwrap()
            .contains("anthropic/claude-sonnet-5-5 (off) oauth")
    );

    let narrow = screen(&mut s, 70, 10);
    let bar = narrow.last().unwrap();
    assert!(bar.contains("claude-sonnet-5-5"), "{bar}");
    assert!(!bar.contains("oauth"), "{bar}");
    assert!(bar.contains("mot (main)"), "{bar}");
}

#[test]
fn login_modal_lists_providers_with_kind_and_state_and_never_shows_the_key() {
    let mut s = state_with_auth(vec![
        auth_entry("anthropic", AuthSource::Keyring(CredentialKind::OAuth)),
        auth_entry("work", AuthSource::None),
    ]);
    s.composer.insert_str("/login ");
    press(&mut s, crossterm::event::KeyCode::Enter);
    let list = screen(&mut s, 90, 30);
    assert!(list.iter().any(|l| l.contains("Login")), "{list:?}");
    assert!(
        list.iter().any(|l| l.contains("[anthropic]")
            && l.contains("Anthropic")
            && l.contains("Signed in with OAuth")),
        "{list:?}"
    );
    assert!(
        list.iter()
            .any(|l| l.contains("[work]") && l.contains("Not signed in")),
        "{list:?}"
    );
    assert!(list.iter().any(|l| l.contains("Add another provider...")));

    press(&mut s, crossterm::event::KeyCode::Up); // Add another provider...
    press(&mut s, crossterm::event::KeyCode::Enter);
    press(&mut s, crossterm::event::KeyCode::Down); // Keyed
    press(&mut s, crossterm::event::KeyCode::Enter);
    let name = screen(&mut s, 90, 30);
    assert!(
        name.iter().any(|l| l.contains("> keyed")),
        "the default name is shown: {name:?}"
    );
    for c in "my-gateway".chars() {
        press(&mut s, crossterm::event::KeyCode::Char(c));
    }
    press(&mut s, crossterm::event::KeyCode::Enter); // straight to the key
    for c in "sk-hunter2".chars() {
        press(&mut s, crossterm::event::KeyCode::Char(c));
    }
    let out = screen(&mut s, 90, 30);
    assert!(
        out.iter().any(|l| l.contains("[my-gateway] (Keyed)")),
        "{out:?}"
    );
    assert!(out.iter().any(|l| l.contains("> ••••••••••")), "{out:?}");
    let all = out.join("\n");
    assert!(!all.contains("hunter2") && !all.contains("sk-h"), "{all}");
}

#[test]
fn signing_in_again_says_what_will_be_replaced() {
    let mut s = state_with_auth(vec![auth_entry(
        "work",
        AuthSource::Keyring(CredentialKind::ApiKey),
    )]);
    s.composer.insert_str("/login ");
    press(&mut s, crossterm::event::KeyCode::Enter);
    press(&mut s, crossterm::event::KeyCode::Enter);
    let out = screen(&mut s, 90, 30);
    assert!(
        out.iter()
            .any(|l| l.contains("Signed in with an API key. This replaces it.")),
        "{out:?}"
    );
}

#[test]
fn with_no_provider_login_opens_on_the_kind_step_with_a_welcome() {
    let mut s = state_with_auth(Vec::new());
    s.composer.insert_str("/login ");
    press(&mut s, crossterm::event::KeyCode::Enter);
    let out = screen(&mut s, 90, 30);
    assert!(
        out.iter()
            .any(|l| l.contains("No providers are configured yet")),
        "{out:?}"
    );
    assert!(out.iter().any(|l| l.contains("Provider type")), "{out:?}");
    assert!(out.iter().any(|l| l.contains("Anthropic")), "{out:?}");
}

#[test]
fn mcp_modal_shows_the_whole_sign_in_url_across_wrapped_rows() {
    use crate::mcp::McpReply;
    let mut s = state_with_auth(Vec::new());
    s.composer.insert_str("/mcp");
    let effects = s.handle_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Enter,
        crossterm::event::KeyModifiers::NONE,
    ));
    let [crate::state::Effect::McpList { req }] = effects[..] else {
        panic!("{effects:?}")
    };
    let url = format!("https://as.example/authorize?state=1&{}", "a".repeat(150));
    s.mcp_reply(
        req,
        McpReply::List(vec![crate::McpEntry {
            name: "linear".into(),
            status: crate::McpStatus::Authorizing(url.clone()),
            tools: 0,
            command: "https://mcp.example/mcp".into(),
            auth_env: None,
            oauth: true,
        }]),
    );
    let out = screen(&mut s, 60, 30);
    assert!(
        out.iter().any(|l| l.contains("waiting for sign-in")),
        "{out:?}"
    );
    let joined: String = out
        .iter()
        .filter(|l| l.contains("https://as") || l.contains("aaaa"))
        .map(|l| row_text(l.trim_matches(|c| c == '│' || c == ' ')))
        .collect();
    assert!(joined.contains(&url), "{out:?}");
    assert!(out.iter().all(|l| l.chars().count() <= 60));
}

#[test]
fn oauth_code_step_wraps_the_url_and_truncates_the_pasted_code_to_its_tail() {
    let mut s = state_with_auth(vec![auth_entry("anthropic", AuthSource::None)]);
    s.composer.insert_str("/login ");
    press(&mut s, crossterm::event::KeyCode::Enter);
    press(&mut s, crossterm::event::KeyCode::Enter); // [anthropic]
    press(&mut s, crossterm::event::KeyCode::Enter); // OAuth
    let starting = screen(&mut s, 60, 30);
    assert!(starting.iter().any(|l| l.contains("Starting…")));

    let url = format!("https://claude.example/authorize?{}", "a".repeat(100));
    s.auth_reply(
        1,
        crate::login::AuthReply::Oauth(Ok(crate::OAuthStart {
            auth_url: url.clone(),
            listening: false,
            state: "s".into(),
        })),
    );
    s.handle_paste(&format!("{}TAIL#state", "c".repeat(100)));
    let out = screen(&mut s, 60, 30);
    // The URL is reconstructed from its wrapped rows, none wider than the modal.
    let joined: String = out
        .iter()
        .filter(|l| l.contains("https://") || l.contains("aaaa"))
        .map(|l| row_text(l.trim_matches(|c| c == '│' || c == ' ')))
        .collect();
    assert!(joined.contains(&url.replace(' ', "")), "{out:?}");
    assert!(out.iter().all(|l| l.chars().count() <= 60));
    assert!(
        out.iter().any(|l| l.contains("browser was opened")),
        "{out:?}"
    );
    let code = out
        .iter()
        .find(|l| l.contains("TAIL#state"))
        .expect("code row");
    assert!(
        code.contains("> ") && !code.contains(&"c".repeat(100)),
        "{code}"
    );
}

#[test]
fn login_errors_render_inline() {
    let mut s = state_with_auth(vec![auth_entry("work", AuthSource::None)]);
    s.composer.insert_str("/login ");
    press(&mut s, crossterm::event::KeyCode::Enter);
    press(&mut s, crossterm::event::KeyCode::Up); // Add another provider...
    press(&mut s, crossterm::event::KeyCode::Enter);
    press(&mut s, crossterm::event::KeyCode::Enter); // Anthropic
    for c in "work".chars() {
        press(&mut s, crossterm::event::KeyCode::Char(c));
    }
    press(&mut s, crossterm::event::KeyCode::Enter); // taken
    let out = screen(&mut s, 90, 30);
    assert!(
        out.iter().any(|l| l.contains("is already set up")),
        "{out:?}"
    );
}

#[test]
fn logout_modal_lists_stored_credentials_and_notes_external_ones() {
    let anthropic = auth_entry("anthropic", AuthSource::Keyring(CredentialKind::OAuth));
    let env = auth_entry("my-gateway", AuthSource::Env);
    let mut s = state_with_auth(vec![anthropic.clone()]);
    s.composer.insert_str("/logout ");
    press(&mut s, crossterm::event::KeyCode::Enter);
    let loading = screen(&mut s, 90, 30);
    assert!(loading.iter().any(|l| l.contains("Logout")));
    assert!(loading.iter().any(|l| l.contains("Loading…")));

    s.auth_reply(
        1,
        crate::login::AuthReply::Status(vec![anthropic, env.clone()]),
    );
    let out = screen(&mut s, 90, 30);
    assert!(
        out.iter().any(|l| l.contains("anthropic — oauth")),
        "{out:?}"
    );
    assert!(
        out.iter()
            .any(|l| l.contains("my-gateway — env (unset the variable)")),
        "{out:?}"
    );

    let mut s = state_with_auth(vec![env.clone()]);
    s.composer.insert_str("/logout ");
    press(&mut s, crossterm::event::KeyCode::Enter);
    s.auth_reply(1, crate::login::AuthReply::Status(vec![env]));
    let out = screen(&mut s, 90, 30);
    assert!(
        out.iter().any(|l| l.contains("No stored credentials.")),
        "{out:?}"
    );
}

#[test]
fn help_lists_the_keymap_shortcuts_and_the_idle_hint_mentions_ctrl_d() {
    let mut s = state();
    let idle = screen(&mut s, 90, 12);
    assert!(idle.iter().any(|l| l.contains("Ctrl+D quits")));

    s.overlay = crate::state::Overlay::Help { scroll: 100 };
    let help = screen(&mut s, 100, 40);
    for needle in [
        "Ctrl+C",
        "clear the input or cancel the turn",
        "Ctrl+D",
        "quit",
    ] {
        assert!(
            help.iter().any(|l| l.contains(needle)),
            "{needle}\n{help:#?}"
        );
    }
}

/// Finish a run so the transcript is settled and flushed.
fn settle(s: &mut AppState) {
    s.apply(AgentEvent::RunFinished);
    let _ = live(s, 80, 24);
}

fn top_border(rows: &[String]) -> usize {
    rows.iter().position(|l| l.starts_with('╭')).unwrap()
}

#[test]
fn idle_live_area_is_exactly_the_composer_and_the_status_bar() {
    let mut s = state();
    s.apply(AgentEvent::TokenDelta("hi".into()));
    settle(&mut s);
    let out = live(&mut s, 60, 24);
    assert_eq!(out.len(), 1 + 3 + 1, "{out:#?}");
    assert!(out[0].is_empty(), "blank row above the composer");
    assert!(out[1].starts_with('╭') && out[3].starts_with('╰'));
    assert!(out[4].contains("claude-sonnet-5-5"));
}

#[test]
fn composer_grows_with_multiline_input_up_to_a_cap() {
    let mut s = state();
    s.apply(AgentEvent::TokenDelta("hi".into()));
    settle(&mut s);
    assert_eq!(live(&mut s, 40, 30).len(), 5);

    s.composer.insert_str("a\nb\nc");
    assert_eq!(live(&mut s, 40, 30).len(), 5 + 2);

    s.composer.insert_str(&"\nx".repeat(20));
    assert_eq!(live(&mut s, 40, 30).len(), 1 + MAX_COMPOSER_ROWS + 2 + 1);
}

#[test]
fn popup_reserves_rows_between_the_tail_and_the_composer() {
    let mut s = state();
    s.apply(AgentEvent::TokenDelta("hi".into()));
    settle(&mut s);
    s.composer.insert_str("/");
    let out = live(&mut s, 70, 30);
    let items = crate::commands::suggestions("", &[]).len().min(POPUP_ITEMS);
    assert_eq!(out.len(), 1 + items + 2 + 3 + 1, "{out:#?}");
    assert!(out[0].is_empty() && out[1].starts_with('╭') && out[2].contains('/'));
    assert!(out[items + 3].starts_with('╭'), "composer below the popup");
}

#[test]
fn popup_shrinks_before_the_composer_and_status_in_short_terminals() {
    let mut s = state();
    s.apply(AgentEvent::TokenDelta("hi".into()));
    settle(&mut s);
    s.composer.insert_str("/");
    let out = live(&mut s, 70, 8);
    assert_eq!(out.len(), 8, "{out:#?}");
    let c = top_border(&out[3..]) + 3;
    assert_eq!(out.len() - c, 4, "composer + status kept: {out:#?}");
}

#[test]
fn overlays_fit_the_terminal_and_keep_the_composer_and_status() {
    use crate::state::Overlay;
    let overlays: [fn(&mut AppState); 4] = [
        |s| s.overlay = Overlay::Help { scroll: 0 },
        |s| {
            s.overlay = Overlay::Tools {
                specs: None,
                scroll: 0,
            }
        },
        |s| {
            s.composer.insert_str("/model ");
            press(s, crossterm::event::KeyCode::Enter);
        },
        |s| {
            s.composer.insert_str("/login ");
            press(s, crossterm::event::KeyCode::Enter);
        },
    ];
    for open in overlays {
        for (w, h) in [(24u16, 6u16), (40, 10), (80, 24), (120, 60)] {
            let mut s = state();
            s.apply(AgentEvent::TokenDelta("hi".into()));
            settle(&mut s);
            open(&mut s);
            assert!(!matches!(s.overlay, Overlay::None));
            let out = live(&mut s, w, h);
            assert!(out.len() <= h as usize, "{w}x{h}: {}", out.len());
            assert!(out.iter().any(|l| l.starts_with('╭')), "{w}x{h}: {out:#?}");
            assert!(!out.last().unwrap().is_empty(), "status row at {w}x{h}");
        }
    }
}

#[test]
fn tall_transcripts_never_make_the_live_area_taller_than_the_terminal() {
    let mut s = state();
    s.apply(AgentEvent::TokenDelta(
        (0..100).map(|i| format!("line {i}\n\n")).collect(),
    ));
    let mut off = Offscreen::default();
    let mut cache = ViewCache::default();
    let frame = off.render(&mut s, &mut cache, 50, 12, Instant::now(), false);
    assert_eq!(frame.buffer.area.height, 12);
    assert!(!frame.scrollback.is_empty());
}

#[test]
fn composer_cursor_is_reported_inside_the_composer() {
    let mut s = state();
    s.apply(AgentEvent::TokenDelta("hi".into()));
    settle(&mut s);
    s.composer.insert_str("abc");
    let mut off = Offscreen::default();
    let mut cache = ViewCache::default();
    let frame = off.render(&mut s, &mut cache, 40, 24, Instant::now(), false);
    assert_eq!(frame.cursor, Some(Position::new(1 + 3, 2)));
}

#[test]
fn no_auth_badge_is_red_and_others_are_dim() {
    let fg_of = |s: &mut AppState| {
        let mut off = Offscreen::default();
        let mut cache = ViewCache::default();
        let frame = off.render(s, &mut cache, 100, 10, Instant::now(), false);
        let buf = frame.buffer;
        let row = rows(buf).pop().unwrap();
        let col = row.find("oauth").or_else(|| row.find("no-auth")).unwrap();
        let x = row[..col].chars().count() as u16;
        buf[(x, buf.area.height - 1)].fg
    };
    let mut signed_in = state_with_auth(vec![auth_entry(
        "anthropic",
        AuthSource::Keyring(CredentialKind::OAuth),
    )]);
    assert_eq!(fg_of(&mut signed_in), Color::DarkGray);
    let mut anon = state_with_auth(Vec::new());
    assert_eq!(fg_of(&mut anon), Color::Red);
}

#[test]
fn without_a_provider_the_status_bar_says_in_red_to_log_in() {
    let mut s = state_with_auth(Vec::new());
    s.model = None;
    let mut off = Offscreen::default();
    let mut cache = ViewCache::default();
    let frame = off.render(&mut s, &mut cache, 100, 10, Instant::now(), false);
    let buf = frame.buffer;
    let row = rows(buf).pop().unwrap();
    assert!(
        row.contains("No provider. Run /login to add one │"),
        "{row}"
    );
    assert!(!row.contains("no-auth"), "{row}");
    let x = row[..row.find("No provider").unwrap()].chars().count() as u16;
    assert_eq!(buf[(x, buf.area.height - 1)].fg, Color::Red);
}
