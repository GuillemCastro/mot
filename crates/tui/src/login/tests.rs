use super::*;
use crate::{CredentialKind, ProviderKind};

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

fn press(m: &mut LoginModal, ids: &mut ReqIds, code: KeyCode) -> ModalKey {
    m.key(key(code), ids)
}

fn type_str(m: &mut LoginModal, ids: &mut ReqIds, text: &str) {
    for c in text.chars() {
        m.key(key(KeyCode::Char(c)), ids);
    }
}

fn entry(provider: &str, source: AuthSource) -> AuthEntry {
    AuthEntry {
        provider: provider.into(),
        kind: "anthropic".into(),
        source,
    }
}

fn start() -> OAuthStart {
    OAuthStart {
        auth_url: "https://claude.example/authorize?x=1".into(),
        state: "state-1".into(),
        listening: false,
    }
}

fn anthropic() -> ProviderKind {
    ProviderKind {
        id: "anthropic".into(),
        label: "Anthropic".into(),
        oauth: true,
        oauth_label: "Claude Pro/Max account".into(),
        base_url: false,
    }
}

/// A kind that only takes API keys.
fn keyed() -> ProviderKind {
    ProviderKind {
        id: "keyed".into(),
        label: "Keyed".into(),
        oauth: false,
        oauth_label: "Claude Pro/Max account".into(),
        base_url: false,
    }
}

fn entry_of(provider: &str, kind: &str, source: AuthSource) -> AuthEntry {
    AuthEntry {
        provider: provider.into(),
        kind: kind.into(),
        source,
    }
}

/// `work` (Anthropic, not signed in) and `gw` (Keyed, signed in with a key).
fn configured() -> Vec<AuthEntry> {
    vec![
        entry_of("work", "anthropic", AuthSource::None),
        entry_of("gw", "keyed", AuthSource::Keyring(CredentialKind::ApiKey)),
    ]
}

fn modal() -> (LoginModal, ReqIds) {
    (
        LoginModal::new(&configured(), &[anthropic(), keyed()]),
        ReqIds::default(),
    )
}

/// Open on `work`, pick API key, type `k` and send it.
fn sent_key() -> (LoginModal, ReqIds) {
    let (mut m, mut ids) = modal();
    press(&mut m, &mut ids, KeyCode::Enter); // work -> method
    press(&mut m, &mut ids, KeyCode::Down);
    press(&mut m, &mut ids, KeyCode::Enter); // API key
    type_str(&mut m, &mut ids, "k");
    press(&mut m, &mut ids, KeyCode::Enter);
    (m, ids)
}

/// Add a provider called `name` of the second kind (`keyed`), up to its key step.
fn at_new_key(name: &str) -> (LoginModal, ReqIds) {
    let (mut m, mut ids) = modal();
    press(&mut m, &mut ids, KeyCode::Up); // Add another provider...
    press(&mut m, &mut ids, KeyCode::Enter);
    press(&mut m, &mut ids, KeyCode::Down); // Keyed
    press(&mut m, &mut ids, KeyCode::Enter);
    type_str(&mut m, &mut ids, name);
    press(&mut m, &mut ids, KeyCode::Enter);
    assert!(matches!(m.step, LoginStep::ApiKey { .. }), "name step done");
    (m, ids)
}

fn selected(m: &LoginModal) -> usize {
    match m.step {
        LoginStep::Provider { selected }
        | LoginStep::Kind { selected }
        | LoginStep::Method { selected } => selected,
        _ => panic!("not a list step"),
    }
}

fn compatible() -> ProviderKind {
    ProviderKind {
        id: "openai-compatible".into(),
        label: "OpenAI-compatible".into(),
        oauth: false,
        oauth_label: "Claude Pro/Max account".into(),
        base_url: true,
    }
}

/// Add a server at `url` with the default name, up to the key question.
fn at_key_needed(url: &str) -> (LoginModal, ReqIds) {
    let mut m = LoginModal::new(&configured(), &[anthropic(), compatible()]);
    let mut ids = ReqIds::default();
    press(&mut m, &mut ids, KeyCode::Up); // Add another provider...
    press(&mut m, &mut ids, KeyCode::Enter);
    press(&mut m, &mut ids, KeyCode::Down); // OpenAI-compatible
    press(&mut m, &mut ids, KeyCode::Enter);
    assert!(matches!(m.step, LoginStep::BaseUrl { .. }));
    m.paste(url);
    press(&mut m, &mut ids, KeyCode::Enter);
    assert!(matches!(m.step, LoginStep::Name { .. }), "{:?}", m.error);
    press(&mut m, &mut ids, KeyCode::Enter); // default name
    (m, ids)
}

fn listening() -> OAuthStart {
    OAuthStart {
        listening: true,
        ..start()
    }
}

/// Open on `work`, pick OAuth and get a start that listens.
fn at_code_listening() -> (LoginModal, ReqIds) {
    let (mut m, mut ids) = modal();
    press(&mut m, &mut ids, KeyCode::Enter); // work
    press(&mut m, &mut ids, KeyCode::Enter); // OAuth: BeginOAuth req 1
    assert!(m.reply(1, AuthReply::Oauth(Ok(listening()))).is_none());
    (m, ids)
}

#[test]
fn a_listening_start_waits_for_the_browser_and_its_answer_signs_in() {
    let (mut m, _) = at_code_listening();
    assert_eq!(
        m.take_effect(),
        Some(Effect::AwaitOAuth {
            req: 1,
            provider: "work".into(),
            new_kind: None,
            start: listening(),
        })
    );
    assert!(
        matches!(m.step, LoginStep::Code { .. }),
        "paste stays possible"
    );
    let done = m.reply(1, AuthReply::Entries(Ok(Vec::new()))).unwrap();
    assert_eq!(done.notice, "Signed in to work (oauth).");
}

#[test]
fn a_failed_wait_keeps_the_paste_path_and_pasting_ignores_the_wait() {
    let (mut m, mut ids) = at_code_listening();
    assert!(
        m.reply(1, AuthReply::Entries(Err("refused".into())))
            .is_none()
    );
    assert!(matches!(m.step, LoginStep::Code { .. }));
    assert_eq!(m.error.as_deref(), Some("refused"));

    let (mut m, mut ids2) = at_code_listening();
    type_str(
        &mut m,
        &mut ids2,
        "http://localhost/callback?code=c&state=state-1",
    );
    let sent = press(&mut m, &mut ids2, KeyCode::Enter);
    assert!(matches!(
        sent,
        ModalKey::Send(Effect::CompleteOAuth { req: 2, .. })
    ));
    assert!(
        m.reply(1, AuthReply::Entries(Err("cancelled".into())))
            .is_none()
    );
    assert!(
        m.reply(2, AuthReply::Entries(Err("bad code".into())))
            .is_none()
    );
    assert_eq!(
        m.error.as_deref(),
        Some("bad code"),
        "the wait's end is not shown"
    );
    let _ = &mut ids;
}

#[test]
fn going_back_from_the_code_cancels_the_browser_login() {
    let (mut m, mut ids) = at_code_listening();
    assert_eq!(
        press(&mut m, &mut ids, KeyCode::Esc),
        ModalKey::Send(Effect::CancelOAuth)
    );
    assert!(matches!(m.step, LoginStep::Method { selected: 0 }));
    assert!(
        m.reply(1, AuthReply::Entries(Ok(Vec::new()))).is_none(),
        "stale"
    );
}

#[test]
fn names_are_derived_from_the_host() {
    let n = |u| name_from_url(u);
    assert_eq!(
        n("https://openrouter.ai/api/v1").as_deref(),
        Some("openrouter")
    );
    assert_eq!(n("https://api.openai.com/v1").as_deref(), Some("openai"));
    assert_eq!(n("https://www.example.co").as_deref(), Some("example"));
    assert_eq!(n("http://localhost:11434/v1").as_deref(), Some("localhost"));
    assert_eq!(n("https://user:pw@Api.Groq.com").as_deref(), Some("groq"));
    assert_eq!(n("http://192.168.1.5:8000/v1"), None);
    assert_eq!(n("http://[::1]:8000"), None);
    assert_eq!(n(""), None);
}

#[test]
fn a_keyless_server_is_added_without_a_key() {
    let (mut m, mut ids) = at_key_needed("http://localhost:11434/v1/");
    assert_eq!(m.provider, "localhost", "named from the host");
    assert!(matches!(m.step, LoginStep::KeyNeeded { selected: 0 }));
    press(&mut m, &mut ids, KeyCode::Down); // No key
    let sent = press(&mut m, &mut ids, KeyCode::Enter);
    assert_eq!(
        sent,
        ModalKey::Send(Effect::AddKeyless {
            req: 1,
            provider: "localhost".into(),
            kind: "openai-compatible".into(),
            base_url: "http://localhost:11434/v1".into(),
        })
    );
    let done = m.reply(1, AuthReply::Entries(Ok(Vec::new()))).unwrap();
    assert_eq!(done.notice, "Added localhost. It needs no key.");
    assert_eq!(done.signed_in.as_deref(), Some("localhost"));
}

#[test]
fn a_server_with_a_key_sends_its_base_url_along() {
    let (mut m, mut ids) = at_key_needed("https://openrouter.ai/api/v1");
    press(&mut m, &mut ids, KeyCode::Enter); // Needs a key
    type_str(&mut m, &mut ids, "sk-or");
    match press(&mut m, &mut ids, KeyCode::Enter) {
        ModalKey::Send(Effect::SaveApiKey {
            provider,
            new_kind,
            base_url,
            ..
        }) => {
            assert_eq!(provider, "openrouter");
            assert_eq!(new_kind.as_deref(), Some("openai-compatible"));
            assert_eq!(base_url.as_deref(), Some("https://openrouter.ai/api/v1"));
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn bad_urls_stay_on_the_url_step_and_esc_walks_back() {
    let mut m = LoginModal::new(&[], &[compatible()]);
    let mut ids = ReqIds::default();
    press(&mut m, &mut ids, KeyCode::Enter);
    type_str(&mut m, &mut ids, "localhost:11434");
    press(&mut m, &mut ids, KeyCode::Enter);
    assert!(matches!(m.step, LoginStep::BaseUrl { .. }));
    assert!(m.error.as_deref().unwrap().contains("http://"));

    m.key(
        KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL),
        &mut ids,
    );
    type_str(&mut m, &mut ids, "http://10.0.0.2:8000/v1");
    press(&mut m, &mut ids, KeyCode::Enter);
    assert_eq!(m.default_name(), "openai-compatible", "an IP gives no name");
    press(&mut m, &mut ids, KeyCode::Esc);
    assert!(matches!(&m.step, LoginStep::BaseUrl { input } if input == "http://10.0.0.2:8000/v1"));
    press(&mut m, &mut ids, KeyCode::Esc);
    assert!(matches!(m.step, LoginStep::Kind { selected: 0 }));
}

#[test]
fn esc_from_the_key_returns_to_the_key_question_and_failures_keep_the_choice() {
    let (mut m, mut ids) = at_key_needed("http://localhost:1234/v1");
    press(&mut m, &mut ids, KeyCode::Enter);
    press(&mut m, &mut ids, KeyCode::Esc);
    assert!(matches!(m.step, LoginStep::KeyNeeded { selected: 0 }));
    press(&mut m, &mut ids, KeyCode::Esc);
    assert!(matches!(m.step, LoginStep::Name { .. }));

    let (mut m, mut ids) = at_key_needed("http://localhost:1234/v1");
    press(&mut m, &mut ids, KeyCode::Down);
    press(&mut m, &mut ids, KeyCode::Enter);
    assert!(m.is_busy());
    assert!(
        m.reply(1, AuthReply::Entries(Err("disk full".into())))
            .is_none()
    );
    assert!(matches!(m.step, LoginStep::KeyNeeded { selected: 1 }));
    assert_eq!(m.error.as_deref(), Some("disk full"));
}

#[test]
fn provider_list_ends_with_the_add_row_and_wraps() {
    let (mut m, mut ids) = modal();
    assert_eq!(m.rows(), 3);
    assert_eq!(m.add_row(), 2);
    assert_eq!(selected(&m), 0);
    press(&mut m, &mut ids, KeyCode::Up);
    assert_eq!(selected(&m), 2, "wraps up to the add row");
    press(&mut m, &mut ids, KeyCode::Down);
    assert_eq!(selected(&m), 0);
    assert_eq!(press(&mut m, &mut ids, KeyCode::Esc), ModalKey::Close);

    // Nothing can be added without a kind: no add row.
    let m = LoginModal::new(&configured(), &[]);
    assert_eq!(m.rows(), 2);
}

#[test]
fn picking_a_provider_asks_for_a_method_only_when_its_kind_has_a_browser_login() {
    let (mut m, mut ids) = modal();
    press(&mut m, &mut ids, KeyCode::Enter);
    assert_eq!((m.provider.as_str(), m.is_new), ("work", false));
    assert!(matches!(m.step, LoginStep::Method { selected: 0 }));

    let (mut m, mut ids) = modal();
    press(&mut m, &mut ids, KeyCode::Down);
    press(&mut m, &mut ids, KeyCode::Enter);
    assert_eq!(m.provider, "gw");
    assert!(matches!(m.step, LoginStep::ApiKey { .. }));
}

#[test]
fn leftover_logins_of_unconfigured_providers_are_not_login_targets() {
    let old = entry_of("old", "", AuthSource::Keyring(CredentialKind::ApiKey));
    let m = LoginModal::new(&[old], &[anthropic()]);
    assert!(m.providers.is_empty());
    assert!(matches!(m.step, LoginStep::Kind { .. }));
}

#[test]
fn with_no_provider_it_starts_by_adding_one() {
    let m = LoginModal::new(&[], &[anthropic(), keyed()]);
    assert!(matches!(m.step, LoginStep::Kind { selected: 0 }));
    assert!(m.is_new);

    // Even a single kind is asked, so more can join later.
    let mut m = LoginModal::new(&[], &[anthropic()]);
    assert!(matches!(m.step, LoginStep::Kind { selected: 0 }));
    press(&mut m, &mut ReqIds::default(), KeyCode::Enter);
    assert!(matches!(&m.step, LoginStep::Name { input } if input.is_empty()));
    assert_eq!(m.kind, Some(anthropic()));
}

#[test]
fn esc_goes_back_one_step_at_a_time() {
    let (mut m, mut ids) = modal();
    press(&mut m, &mut ids, KeyCode::Enter); // work -> method
    press(&mut m, &mut ids, KeyCode::Down);
    press(&mut m, &mut ids, KeyCode::Enter); // api key
    assert_eq!(press(&mut m, &mut ids, KeyCode::Esc), ModalKey::Stay);
    assert!(matches!(m.step, LoginStep::Method { selected: 1 }));
    press(&mut m, &mut ids, KeyCode::Esc);
    assert!(matches!(m.step, LoginStep::Provider { selected: 0 }));
    assert_eq!(press(&mut m, &mut ids, KeyCode::Esc), ModalKey::Close);

    // Adding: key -> name (kept) -> kind -> list -> closed.
    let (mut m, mut ids) = at_new_key("mine");
    press(&mut m, &mut ids, KeyCode::Esc);
    assert!(matches!(&m.step, LoginStep::Name { input } if input == "mine"));
    press(&mut m, &mut ids, KeyCode::Esc);
    assert!(matches!(m.step, LoginStep::Kind { selected: 1 }));
    press(&mut m, &mut ids, KeyCode::Esc);
    assert!(matches!(m.step, LoginStep::Provider { selected: 2 }));
    assert_eq!(press(&mut m, &mut ids, KeyCode::Esc), ModalKey::Close);

    // With nothing configured, backing out of the first step closes.
    let mut m = LoginModal::new(&[], &[anthropic()]);
    press(&mut m, &mut ids, KeyCode::Enter);
    press(&mut m, &mut ids, KeyCode::Esc);
    assert_eq!(press(&mut m, &mut ids, KeyCode::Esc), ModalKey::Close);
    let mut m = LoginModal::new(&[], &[anthropic(), keyed()]);
    assert_eq!(press(&mut m, &mut ids, KeyCode::Esc), ModalKey::Close);
}

#[test]
fn names_default_to_the_kind_and_are_checked_before_moving_on() {
    let mut ids = ReqIds::default();
    let mut m = LoginModal::new(&configured(), &[anthropic()]);
    press(&mut m, &mut ids, KeyCode::Up);
    press(&mut m, &mut ids, KeyCode::Enter);
    press(&mut m, &mut ids, KeyCode::Enter); // Anthropic
    assert!(matches!(m.step, LoginStep::Name { .. }));

    // Enter on an empty input takes the default, here the kind id.
    press(&mut m, &mut ids, KeyCode::Enter);
    assert_eq!(m.provider, "anthropic");
    assert!(matches!(m.step, LoginStep::Method { selected: 0 }));
    assert!(m.is_new && m.existing().is_none());

    // Taken: inline error that says what to do, input kept.
    let mut m = LoginModal::new(&configured(), &[anthropic()]);
    press(&mut m, &mut ids, KeyCode::Up);
    press(&mut m, &mut ids, KeyCode::Enter);
    press(&mut m, &mut ids, KeyCode::Enter);
    type_str(&mut m, &mut ids, "work");
    press(&mut m, &mut ids, KeyCode::Enter);
    let error = m.error.clone().unwrap();
    assert!(error.contains("already set up"), "{error}");
    assert!(!error.contains(';'));
    assert!(matches!(&m.step, LoginStep::Name { input } if input == "work"));

    // Invalid is rejected, never fixed. The next key clears the message.
    m.key(
        KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL),
        &mut ids,
    );
    assert!(m.error.is_none());
    type_str(&mut m, &mut ids, "Bad/Name");
    press(&mut m, &mut ids, KeyCode::Enter);
    assert!(m.error.as_deref().unwrap().contains("Invalid name"));
    assert!(matches!(&m.step, LoginStep::Name { input } if input == "Bad/Name"));
    for bad in ["", "-x", "has space", "é"] {
        assert!(name_problem(bad).is_some(), "{bad:?}");
    }
    for good in ["a", "my-claude", "x.y_z", "9lives"] {
        assert!(name_problem(good).is_none(), "{good:?}");
    }
}

#[test]
fn effects_name_the_provider_and_carry_the_kind_only_when_it_is_new() {
    // Existing provider: no kind.
    let (mut m, mut ids) = modal();
    let sent = press(&mut m, &mut ids, KeyCode::Enter);
    assert_eq!(sent, ModalKey::Stay);
    let sent = press(&mut m, &mut ids, KeyCode::Enter); // OAuth
    assert_eq!(
        sent,
        ModalKey::Send(Effect::BeginOAuth {
            req: 1,
            provider: "work".into(),
            new_kind: None,
        })
    );

    // New provider: the kind id, for OAuth and for a key.
    let (mut m, mut ids) = modal();
    press(&mut m, &mut ids, KeyCode::Up);
    press(&mut m, &mut ids, KeyCode::Enter);
    press(&mut m, &mut ids, KeyCode::Enter); // Anthropic
    type_str(&mut m, &mut ids, "team");
    press(&mut m, &mut ids, KeyCode::Enter);
    let sent = press(&mut m, &mut ids, KeyCode::Enter);
    assert_eq!(
        sent,
        ModalKey::Send(Effect::BeginOAuth {
            req: 1,
            provider: "team".into(),
            new_kind: Some("anthropic".into()),
        })
    );
    m.reply(1, AuthReply::Oauth(Ok(start())));
    m.paste("abc#state-1");
    let sent = press(&mut m, &mut ids, KeyCode::Enter);
    assert!(matches!(
        sent,
        ModalKey::Send(Effect::CompleteOAuth { new_kind: Some(ref k), .. }) if k == "anthropic"
    ));

    let (mut m, mut ids) = at_new_key("gw2");
    type_str(&mut m, &mut ids, "sk");
    let sent = press(&mut m, &mut ids, KeyCode::Enter);
    assert!(matches!(
        sent,
        ModalKey::Send(Effect::SaveApiKey { provider: ref p, new_kind: Some(ref k), .. })
            if p == "gw2" && k == "keyed"
    ));
}

#[test]
fn a_known_login_is_reported_so_the_ui_can_say_it_will_be_replaced() {
    let (mut m, mut ids) = modal();
    press(&mut m, &mut ids, KeyCode::Down);
    press(&mut m, &mut ids, KeyCode::Enter);
    assert_eq!(
        m.existing().map(|e| &e.source),
        Some(&AuthSource::Keyring(CredentialKind::ApiKey))
    );
}

#[test]
fn api_key_enter_moves_the_exact_key_into_the_effect() {
    let (mut m, mut ids) = at_new_key("gw2");
    // Empty: nothing happens.
    assert_eq!(press(&mut m, &mut ids, KeyCode::Enter), ModalKey::Stay);
    m.paste("  sk-secret\n");
    let sent = press(&mut m, &mut ids, KeyCode::Enter);
    assert_eq!(
        sent,
        ModalKey::Send(Effect::SaveApiKey {
            req: 1,
            provider: "gw2".into(),
            new_kind: Some("keyed".into()),
            base_url: None,
            key: Secret::new("sk-secret"),
        })
    );
    assert!(m.is_busy());
}

#[test]
fn ctrl_u_clears_the_key_and_masking_never_shows_it() {
    let (mut m, mut ids) = at_new_key("gw2");
    type_str(&mut m, &mut ids, "hunter2");
    let LoginStep::ApiKey { key } = &m.step else {
        panic!("api key step");
    };
    assert_eq!(masked(key), "•••••••");
    m.key(
        KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL),
        &mut ids,
    );
    let LoginStep::ApiKey { key: k } = &m.step else {
        panic!("api key step");
    };
    assert!(k.is_empty());
}

#[test]
fn saving_a_key_finishes_with_a_notice_and_names_the_provider() {
    let (mut m, mut ids) = at_new_key("gw2");
    type_str(&mut m, &mut ids, "k");
    press(&mut m, &mut ids, KeyCode::Enter);
    // Typing while busy is ignored.
    type_str(&mut m, &mut ids, "zzz");
    let entries = vec![entry_of(
        "gw2",
        "keyed",
        AuthSource::Keyring(CredentialKind::ApiKey),
    )];
    let done = m.reply(1, AuthReply::Entries(Ok(entries.clone()))).unwrap();
    assert_eq!(done.entries, entries);
    assert_eq!(done.notice, "Saved API key for gw2 (api-key).");
    assert_eq!(done.signed_in.as_deref(), Some("gw2"));
}

#[test]
fn key_save_errors_show_inline_and_allow_retry() {
    let (mut m, mut ids) = sent_key();
    assert!(
        m.reply(1, AuthReply::Entries(Err("keyring locked".into())))
            .is_none()
    );
    assert_eq!(m.error.as_deref(), Some("keyring locked"));
    assert!(matches!(&m.step, LoginStep::ApiKey { key } if key.is_empty()));

    type_str(&mut m, &mut ids, "good");
    assert!(m.error.is_none(), "typing clears the error");
    let sent = press(&mut m, &mut ids, KeyCode::Enter);
    assert!(matches!(
        sent,
        ModalKey::Send(Effect::SaveApiKey { req: 2, .. })
    ));
    assert!(m.reply(2, AuthReply::Entries(Ok(Vec::new()))).is_some());
}

#[test]
fn oauth_flow_begin_then_code_then_complete() {
    let (mut m, mut ids) = modal();
    press(&mut m, &mut ids, KeyCode::Enter); // work
    let sent = press(&mut m, &mut ids, KeyCode::Enter); // OAuth
    assert!(matches!(
        sent,
        ModalKey::Send(Effect::BeginOAuth { req: 1, .. })
    ));
    assert!(matches!(m.step, LoginStep::Starting));

    assert!(m.reply(1, AuthReply::Oauth(Ok(start()))).is_none());
    assert!(matches!(&m.step, LoginStep::Code { start: s, .. } if *s == start()));

    // Empty code: nothing happens.
    assert_eq!(press(&mut m, &mut ids, KeyCode::Enter), ModalKey::Stay);
    m.paste("abc#state-1\n");
    let sent = press(&mut m, &mut ids, KeyCode::Enter);
    assert_eq!(
        sent,
        ModalKey::Send(Effect::CompleteOAuth {
            req: 2,
            provider: "work".into(),
            new_kind: None,
            start: start(),
            pasted: Secret::new("abc#state-1"),
        })
    );
    assert!(matches!(m.step, LoginStep::SigningIn { .. }));

    let entries = vec![entry("work", AuthSource::Keyring(CredentialKind::OAuth))];
    let done = m.reply(2, AuthReply::Entries(Ok(entries.clone()))).unwrap();
    assert_eq!(done.entries, entries);
    assert_eq!(done.notice, "Signed in to work (oauth).");
    assert_eq!(done.signed_in.as_deref(), Some("work"));
}

#[test]
fn oauth_errors_show_inline_and_allow_retry() {
    let (mut m, mut ids) = modal();
    press(&mut m, &mut ids, KeyCode::Enter);
    press(&mut m, &mut ids, KeyCode::Enter);
    m.reply(1, AuthReply::Oauth(Err("no browser".into())));
    assert_eq!(m.error.as_deref(), Some("no browser"));
    assert!(matches!(m.step, LoginStep::Method { selected: 0 }));

    // Retry begins a new request.
    let sent = press(&mut m, &mut ids, KeyCode::Enter);
    assert!(matches!(
        sent,
        ModalKey::Send(Effect::BeginOAuth { req: 2, .. })
    ));
    m.reply(2, AuthReply::Oauth(Ok(start())));
    m.paste("wrong#code");
    press(&mut m, &mut ids, KeyCode::Enter);
    m.reply(3, AuthReply::Entries(Err("invalid code".into())));
    assert_eq!(m.error.as_deref(), Some("invalid code"));
    // Back on the code step with the same start: paste again and retry.
    assert!(
        matches!(&m.step, LoginStep::Code { start: s, input } if *s == start() && input.is_empty())
    );
    m.paste("right#state-1");
    let sent = press(&mut m, &mut ids, KeyCode::Enter);
    let ModalKey::Send(Effect::CompleteOAuth {
        req,
        start: sent_start,
        ..
    }) = sent
    else {
        panic!("expected CompleteOAuth");
    };
    assert_eq!(req, 4);
    assert_eq!(sent_start, start());
}

#[test]
fn dropped_replies_surface_as_errors() {
    let (mut m, mut ids) = modal();
    press(&mut m, &mut ids, KeyCode::Enter);
    press(&mut m, &mut ids, KeyCode::Enter);
    m.reply(1, AuthReply::Dropped);
    assert_eq!(m.error.as_deref(), Some(BACKEND_STOPPED));
    assert!(matches!(m.step, LoginStep::Method { .. }));
}

#[test]
fn stale_and_mismatched_replies_are_ignored() {
    let (mut old, mut ids) = modal();
    press(&mut old, &mut ids, KeyCode::Enter);
    press(&mut old, &mut ids, KeyCode::Enter); // BeginOAuth req 1
    assert_eq!(press(&mut old, &mut ids, KeyCode::Esc), ModalKey::Close);

    // A new flow starts its own request...
    let (mut new, _) = modal();
    press(&mut new, &mut ids, KeyCode::Enter);
    press(&mut new, &mut ids, KeyCode::Enter); // req 2
    // ...and the abandoned flow's late reply must not touch it.
    assert!(new.reply(1, AuthReply::Oauth(Ok(start()))).is_none());
    assert!(matches!(new.step, LoginStep::Starting));
    // Right request id, wrong kind of reply: also ignored.
    assert!(new.reply(2, AuthReply::Entries(Ok(Vec::new()))).is_none());
    assert!(matches!(new.step, LoginStep::Starting));
    new.reply(2, AuthReply::Oauth(Ok(start())));
    assert!(matches!(new.step, LoginStep::Code { .. }));
    // A duplicate of the answered request no longer applies.
    assert!(new.reply(2, AuthReply::Oauth(Err("late".into()))).is_none());
    assert!(matches!(new.step, LoginStep::Code { .. }));
}

// ---- logout -----------------------------------------------------------

fn status() -> Vec<AuthEntry> {
    vec![
        entry("anthropic", AuthSource::Keyring(CredentialKind::OAuth)),
        entry("corp-proxy", AuthSource::Env),
        entry("my-gateway", AuthSource::Keyring(CredentialKind::ApiKey)),
        entry("nothing", AuthSource::None),
    ]
}

#[test]
fn logout_loads_then_lists_only_keyring_entries() {
    let mut ids = ReqIds::default();
    let (mut m, effect) = LogoutModal::open(&mut ids);
    assert_eq!(effect, Effect::AuthStatus { req: 1 });
    assert!(m.entries.is_none());
    // While loading, Enter does nothing; Esc closes.
    assert_eq!(m.key(key(KeyCode::Enter), &mut ids), ModalKey::Stay);

    assert!(m.reply(1, AuthReply::Status(status()), &[]).is_none());
    let removable: Vec<_> = m.removable().iter().map(|e| e.provider.as_str()).collect();
    assert_eq!(removable, ["anthropic", "my-gateway"]);
    let external: Vec<_> = m.external().iter().map(|e| e.provider.as_str()).collect();
    assert_eq!(external, ["corp-proxy"]);
    assert_eq!(m.key(key(KeyCode::Esc), &mut ids), ModalKey::Close);
}

#[test]
fn logout_enter_emits_the_selected_provider_and_success_finishes() {
    let mut ids = ReqIds::default();
    let (mut m, _) = LogoutModal::open(&mut ids);
    m.reply(1, AuthReply::Status(status()), &[]);
    m.key(key(KeyCode::Down), &mut ids);
    let sent = m.key(key(KeyCode::Enter), &mut ids);
    assert_eq!(
        sent,
        ModalKey::Send(Effect::Logout {
            req: 2,
            provider: "my-gateway".into()
        })
    );
    assert!(m.is_busy());
    // Busy: further Enter is ignored.
    assert_eq!(m.key(key(KeyCode::Enter), &mut ids), ModalKey::Stay);

    let after = vec![entry("my-gateway", AuthSource::None)];
    let done = m
        .reply(2, AuthReply::Entries(Ok(after.clone())), &[])
        .unwrap();
    assert_eq!(done.entries, after);
    assert_eq!(done.notice, "Signed out of my-gateway.");
}

#[test]
fn logout_errors_are_inline_and_selection_wraps() {
    let mut ids = ReqIds::default();
    let (mut m, _) = LogoutModal::open(&mut ids);
    m.reply(1, AuthReply::Status(status()), &[]);
    m.key(key(KeyCode::Up), &mut ids);
    assert_eq!(m.selected, 1, "wraps to the last removable entry");
    m.key(key(KeyCode::Enter), &mut ids);
    assert!(
        m.reply(2, AuthReply::Entries(Err("denied".into())), &[])
            .is_none()
    );
    assert_eq!(m.error.as_deref(), Some("denied"));
    assert!(!m.is_busy());
    let again = m.key(key(KeyCode::Enter), &mut ids);
    assert!(matches!(
        again,
        ModalKey::Send(Effect::Logout { req: 3, .. })
    ));
}

#[test]
fn logout_with_nothing_stored_does_nothing_on_enter() {
    let mut ids = ReqIds::default();
    let (mut m, _) = LogoutModal::open(&mut ids);
    m.reply(
        1,
        AuthReply::Status(vec![entry("anthropic", AuthSource::Env)]),
        &[],
    );
    assert!(m.removable().is_empty());
    assert_eq!(m.external().len(), 1);
    assert_eq!(m.key(key(KeyCode::Enter), &mut ids), ModalKey::Stay);
    assert_eq!(m.key(key(KeyCode::Down), &mut ids), ModalKey::Stay);
    assert!(m.removing.is_none());
}

#[test]
fn logout_ignores_stale_replies_and_falls_back_when_the_backend_is_gone() {
    let mut ids = ReqIds::default();
    let (mut m, _) = LogoutModal::open(&mut ids);
    assert!(m.reply(99, AuthReply::Status(status()), &[]).is_none());
    assert!(m.entries.is_none());
    m.reply(1, AuthReply::Dropped, &status());
    assert_eq!(m.entries.as_deref(), Some(status().as_slice()));
    assert!(m.error.is_some());
}
