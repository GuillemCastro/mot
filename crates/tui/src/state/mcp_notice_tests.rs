use super::*;

fn e(name: &str, status: McpStatus) -> McpEntry {
    McpEntry {
        name: name.into(),
        status,
        tools: 1,
        command: String::new(),
        auth_env: None,
        oauth: false,
    }
}

#[test]
fn welcome_notice_lists_up_to_three_connected_servers() {
    let c = |n: &str| e(n, McpStatus::Connected);
    assert_eq!(mcp_notice(&[]), None);
    assert_eq!(mcp_notice(&[e("a", McpStatus::Disabled)]), None);
    assert_eq!(
        mcp_notice(&[c("everything")]).as_deref(),
        Some("1 MCP connected (everything)")
    );
    assert_eq!(
        mcp_notice(&[c("a"), c("b"), c("c"), c("d")]).as_deref(),
        Some("4 MCPs connected (a, b, c, …)")
    );
}

#[test]
fn welcome_notice_mentions_servers_still_connecting_or_needing_attention() {
    let notice = mcp_notice(&[
        e("a", McpStatus::Connected),
        e("b", McpStatus::Connecting),
        e("c", McpStatus::NeedsAuth),
        e("d", McpStatus::Failed("x".into())),
    ]);
    assert_eq!(
        notice.as_deref(),
        Some("1 MCP connected (a) · 1 connecting… · 2 need attention (/mcp)")
    );
    assert_eq!(
        mcp_notice(&[e("b", McpStatus::Connecting)]).as_deref(),
        Some("1 connecting…")
    );
}

#[test]
fn loading_reports_whether_to_ask_again() {
    let mut s = AppState::new(&crate::TuiConfig {
        kinds: Vec::new(),
        model: Some(ModelRef::new("anthropic", "m")),
        thinking: Default::default(),
        session_id: "s".into(),
        cwd: ".".into(),
        history: Vec::new(),
        auth: Vec::new(),
        skills: Vec::new(),
    });
    assert!(s.mcp_loaded(vec![e("a", McpStatus::Connecting)]));
    assert!(!s.mcp_loaded(vec![e("a", McpStatus::Connected)]));
}
