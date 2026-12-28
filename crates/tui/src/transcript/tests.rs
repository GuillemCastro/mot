use super::*;
use crate::state::AppState;
use crate::{AuthEntry, AuthSource, CredentialKind, TuiConfig};
use mot_core::AgentEvent;
use serde_json::json;
use std::path::PathBuf;

fn state() -> AppState {
    AppState::new(&TuiConfig {
        kinds: Vec::new(),
        model: Some(mot_core::ModelRef::new("anthropic", "m")),
        session_id: "s".into(),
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

fn text(lines: &[Line<'_>]) -> Vec<String> {
    lines
        .iter()
        .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
        .collect()
}

fn step(s: &mut AppState, cache: &mut ViewCache, budget: usize) -> Plan {
    plan(s, cache, 40, budget, Instant::now(), false)
}

/// Every line of the transcript, rendered from scratch.
fn full(s: &AppState) -> Vec<String> {
    let mut cache = ViewCache::default();
    let mut out = Vec::new();
    for i in 0..s.entries.len() {
        out.extend(text(&block(s, &mut cache, i, 40, 0)));
    }
    out
}

fn tool_done(
    s: &mut AppState,
    id: &str,
    name: &str,
    input: serde_json::Value,
    out: &str,
    err: bool,
) {
    s.apply(AgentEvent::ToolCallStarted {
        id: id.into(),
        name: name.into(),
        input,
    });
    s.apply(AgentEvent::ToolCallFinished {
        id: id.into(),
        output: out.into(),
        is_error: err,
    });
    s.apply(AgentEvent::RunFinished);
}

#[test]
fn settled_entries_flush_once_and_in_order() {
    let mut s = state();
    let mut cache = ViewCache::default();
    s.push_notice("one", false);
    s.push_notice("two", true);
    let p = step(&mut s, &mut cache, 10);
    assert_eq!(text(&p.scrollback), ["· one", "✗ two"]);
    assert!(p.tail.is_empty());
    let p = step(&mut s, &mut cache, 10);
    assert!(p.scrollback.is_empty() && p.tail.is_empty());
    s.push_notice("three", false);
    let p = step(&mut s, &mut cache, 10);
    assert_eq!(text(&p.scrollback), ["· three"]);
}

#[test]
fn a_running_tool_stays_live_and_blocks_later_entries() {
    let mut s = state();
    let mut cache = ViewCache::default();
    s.push_notice("before", false);
    s.apply(AgentEvent::ToolCallStarted {
        id: "a".into(),
        name: "bash".into(),
        input: json!({"command": "sleep 9"}),
    });
    s.push_notice("after", false);
    let p = step(&mut s, &mut cache, 10);
    assert_eq!(text(&p.scrollback), ["· before"]);
    let tail = text(&p.tail);
    assert!(
        tail[0].contains("[bash] sleep 9") && tail[1] == "· after",
        "{tail:?}"
    );
    assert_eq!(s.flushed, 1);

    s.apply(AgentEvent::ToolCallFinished {
        id: "a".into(),
        output: "done".into(),
        is_error: false,
    });
    let p = step(&mut s, &mut cache, 10);
    let flushed = text(&p.scrollback);
    assert!(
        flushed[0].contains("[bash] sleep 9 (1 line)"),
        "{flushed:?}"
    );
    assert_eq!(flushed.last().unwrap(), "· after");
    assert!(p.tail.is_empty());
}

#[test]
fn a_running_tool_shows_its_newest_output_and_never_flushes_it() {
    let mut s = state();
    let mut cache = ViewCache::default();
    s.apply(AgentEvent::ToolCallStarted {
        id: "a".into(),
        name: "bash".into(),
        input: json!({"command": "make"}),
    });
    let output: String = (1..=9).map(|i| format!("row{i}\n")).collect();
    s.apply(AgentEvent::ToolProgress {
        id: "a".into(),
        output: output + "10%\r20%",
    });
    let tail = text(&step(&mut s, &mut cache, 20).tail).join("\n");
    assert!(tail.contains("row9") && tail.contains("20%"), "{tail}");
    assert!(!tail.contains("row1") && !tail.contains("10%"), "{tail}");

    // Too small a budget hides rows, it does not write them out.
    let p = step(&mut s, &mut cache, 3);
    assert!(p.scrollback.is_empty());
    assert_eq!(p.tail.len(), 3);

    s.apply(AgentEvent::ToolCallFinished {
        id: "a".into(),
        output: "done".into(),
        is_error: false,
    });
    let p = step(&mut s, &mut cache, 3);
    let flushed = text(&p.scrollback).join("\n");
    assert!(flushed.contains("[bash] make (1 line)"), "{flushed}");
    assert!(flushed.contains("done") && !flushed.contains("row9"));
}

#[test]
fn separators_between_neighbours_survive_the_flush_boundary() {
    let mut s = state();
    let mut cache = ViewCache::default();
    s.push_notice("note", false);
    s.apply(AgentEvent::TokenDelta("answer".into())); // live (busy)
    let p = step(&mut s, &mut cache, 10);
    assert_eq!(text(&p.scrollback), ["· note"]);
    assert_eq!(
        text(&p.tail),
        ["", "  answer"],
        "separator belongs to the block"
    );
    s.apply(AgentEvent::RunFinished);
    let p = step(&mut s, &mut cache, 10);
    assert_eq!(text(&p.scrollback), ["", "  answer"]);
}

#[test]
fn streaming_overflow_flushes_head_lines_without_gaps_or_duplicates() {
    let mut seed = 12345u32;
    let mut rand = move |n: u32| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) % n
    };
    for budget in [1usize, 2, 3, 5, 8, 40] {
        let mut s = state();
        let mut cache = ViewCache::default();
        let mut written: Vec<String> = Vec::new();
        s.push_notice("head", false);
        s.apply(AgentEvent::TokenDelta("start\n\n".into()));
        for i in 0..60 {
            let delta = match rand(4) {
                0 => format!("para {i} words words words words\n\n"),
                1 => format!("word{i} "),
                2 => "\n\n".to_string(),
                _ => format!("- item {i}\n"),
            };
            s.apply(AgentEvent::TokenDelta(delta));
            if rand(3) == 0 {
                let p = step(&mut s, &mut cache, budget);
                assert!(p.tail.len() <= budget);
                written.extend(text(&p.scrollback));
                let mut now = written.clone();
                now.extend(text(&p.tail));
                assert_eq!(now, full(&s), "budget {budget}, delta {i}");
            }
        }
        s.apply(AgentEvent::RunFinished);
        let p = step(&mut s, &mut cache, budget);
        written.extend(text(&p.scrollback));
        written.extend(text(&p.tail));
        assert_eq!(written, full(&s), "budget {budget}");
        assert_eq!(s.flushed, s.entries.len() - usize::from(!p.tail.is_empty()));
    }
}

#[test]
fn an_open_table_is_not_flushed_until_it_closes() {
    let mut s = state();
    let mut cache = ViewCache::default();
    let mut written: Vec<String> = Vec::new();
    let budget = 8;
    s.apply(AgentEvent::TokenDelta(
        "intro\n\n| id | text |\n|--:|:--|\n".into(),
    ));
    for i in 1..=30 {
        // Each row is wider than the last, so every new row changes the
        // layout of all the rows above it.
        s.apply(AgentEvent::TokenDelta(format!(
            "| {i} | {} |\n",
            "x".repeat(i)
        )));
        let p = step(&mut s, &mut cache, budget);
        assert!(p.tail.len() <= budget, "row {i}");
        written.extend(text(&p.scrollback));
        let all = full(&s);
        assert_eq!(written[..], all[..written.len()], "row {i}: not a prefix");
        assert!(
            !written.iter().any(|l| l.contains('│') || l.contains('┌')),
            "row {i}: part of the open table reached the scrollback: {written:?}"
        );
        // The live area is a window over the newest rows of the table (the
        // trailing newline of the last row adds a blank line after it).
        let tail = text(&p.tail);
        let last = tail.iter().rev().find(|l| !l.trim().is_empty());
        assert!(last.is_some_and(|l| l.starts_with("  └")), "{tail:?}");
    }

    // Text after the table closes it: now its rows may flush, in their
    // final layout, continuing the same scrollback.
    s.apply(AgentEvent::TokenDelta("\nafter the table\n".into()));
    let p = step(&mut s, &mut cache, budget);
    written.extend(text(&p.scrollback));
    assert!(p.tail.len() <= budget);
    assert_eq!(written[..], full(&s)[..written.len()]);
    assert!(written.iter().any(|l| l.contains('│')), "{written:?}");

    s.apply(AgentEvent::RunFinished);
    let p = step(&mut s, &mut cache, budget);
    written.extend(text(&p.scrollback));
    written.extend(text(&p.tail));
    assert_eq!(written, full(&s));
}

#[test]
fn a_table_that_ends_the_answer_flushes_whole_when_the_run_finishes() {
    let mut s = state();
    let mut cache = ViewCache::default();
    let mut written: Vec<String> = Vec::new();
    s.apply(AgentEvent::TokenDelta(
        "intro\n\n| a | b |\n|--|--|\n".into(),
    ));
    for i in 0..20 {
        s.apply(AgentEvent::TokenDelta(format!(
            "| {i} | {} |\n",
            "y".repeat(i)
        )));
        let p = step(&mut s, &mut cache, 6);
        written.extend(text(&p.scrollback));
    }
    s.apply(AgentEvent::RunFinished);
    let p = step(&mut s, &mut cache, 6);
    written.extend(text(&p.scrollback));
    written.extend(text(&p.tail));
    assert_eq!(written, full(&s));
}

#[test]
fn settle_all_flushes_everything_that_is_still_live() {
    let mut s = state();
    let mut cache = ViewCache::default();
    s.apply(AgentEvent::TokenDelta("partial".into()));
    let p = plan(&mut s, &mut cache, 40, 10, Instant::now(), true);
    assert_eq!(text(&p.scrollback), ["  partial"]);
    assert!(p.tail.is_empty());
}

#[test]
fn clear_resets_the_flush_bookkeeping() {
    let mut s = state();
    let mut cache = ViewCache::default();
    s.push_notice("old", false);
    step(&mut s, &mut cache, 10);
    assert_eq!(s.flushed, 1);
    for c in "/clear".chars() {
        s.handle_key(crossterm::event::KeyEvent::new(
            crossterm::event::KeyCode::Char(c),
            crossterm::event::KeyModifiers::NONE,
        ));
    }
    s.handle_key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Enter,
        crossterm::event::KeyModifiers::NONE,
    ));
    assert_eq!((s.flushed, s.flushed_lines), (0, 0));
    assert!(s.needs_screen_clear);
    s.push_notice("new", false);
    let p = step(&mut s, &mut cache, 10);
    assert_eq!(
        text(&p.scrollback),
        ["· new"],
        "no stale separator or cache"
    );
}

#[test]
fn empty_transcript_shows_the_header_and_hint_in_the_live_tail() {
    let mut s = state();
    s.entries.clear();
    let mut cache = ViewCache::default();
    let p = step(&mut s, &mut cache, 20);
    let rows = text(&p.tail);
    assert!(
        rows.iter()
            .any(|r| r.contains(&format!("mot v{}", env!("CARGO_PKG_VERSION"))))
    );
    assert!(
        rows.iter()
            .any(|r| r.contains('█') && r.trim_end().ends_with("  anthropic/m (off)"))
    );
    assert!(rows.last().unwrap().contains("/ opens commands"));
    assert!(p.scrollback.is_empty());
    assert_eq!(step(&mut s, &mut cache, 1).tail.len(), 1);
}

#[test]
fn short_terminals_keep_the_hint_and_shrink_the_header_to_one_line() {
    let mut s = state();
    s.entries.clear();
    let mut cache = ViewCache::default();
    let rows = text(&step(&mut s, &mut cache, 4).tail);
    assert_eq!(rows.len(), 3);
    assert!(rows[0].starts_with("mot v"));
    assert!(rows[2].contains("/ opens commands"));
}

#[test]
fn thinking_shows_its_text_under_a_header() {
    let mut s = state();
    s.apply(AgentEvent::ThinkingDelta(
        "one two\n\nthree four five".into(),
    ));
    let lines = entry_lines(&s.entries[0], 40, 0, false);
    assert_eq!(
        text(&lines),
        ["✻ thinking", "  one two", "  ", "  three four five"]
    );

    // A block the API sent without text (omitted display) is just the header.
    let mut s = state();
    s.apply(AgentEvent::ThinkingDelta(String::new()));
    let lines = entry_lines(&s.entries[0], 40, 0, false);
    assert_eq!(text(&lines), ["✻ thinking"]);
}

#[test]
fn thinking_is_spaced_from_tool_calls() {
    let mut s = state();
    tool_done(&mut s, "a", "read", json!({"path": "x"}), "", false);
    s.apply(AgentEvent::ThinkingDelta("hmm".into()));
    tool_done(&mut s, "b", "read", json!({"path": "y"}), "", false);
    let t = full(&s);
    assert_eq!(t[1], "", "{t:?}");
    assert!(t[2].ends_with("thinking"), "{t:?}");
    assert_eq!(t[t.len() - 2], "", "{t:?}");
}

#[test]
fn titled_boxes_get_a_blank_row_on_both_sides() {
    let mut s = state();
    tool_done(&mut s, "a", "bash", json!({"command": "ls"}), "x", false);
    let input = json!({"command": "ls", "description": "List files"});
    tool_done(&mut s, "b", "bash", input, "x", false);
    s.apply(AgentEvent::ThinkingDelta("hmm".into()));
    let t = full(&s);
    // Header, blank, titled box, blank, thinking. Untitled boxes stay compact.
    assert!(t[1].starts_with("  ╭──"), "{t:?}");
    let second = t.iter().rposition(|l| l.contains("[bash]")).unwrap();
    assert_eq!(t[second - 1], "", "{t:?}");
    assert_eq!(t[second + 1], "", "{t:?}");
    assert!(t[second + 2].starts_with("  ╭─ List files"), "{t:?}");
    let think = t.iter().position(|l| l.ends_with("thinking")).unwrap();
    assert_eq!(t[think - 1], "", "{t:?}");
    assert!(t[think - 2].starts_with("  ╰"), "{t:?}");
}

/// Rows of a boxed preview, without the indent and border characters.
fn box_body(t: &[String]) -> Vec<String> {
    t.iter()
        .filter(|l| l.starts_with("  │ "))
        .map(|l| {
            l.trim_start_matches("  │ ")
                .trim_end_matches(" │")
                .trim_end()
                .to_string()
        })
        .collect()
}

fn assert_boxed(t: &[String], width: usize) {
    let top = t
        .iter()
        .position(|l| l.starts_with("  ╭"))
        .expect("top border");
    let bottom = t
        .iter()
        .position(|l| l.starts_with("  ╰"))
        .expect("bottom border");
    // Right under the header, or one blank line below it when titled.
    let gap = t[top].starts_with("  ╭─ ");
    assert_eq!(top, 1 + gap as usize, "box placement: {t:?}");
    if gap {
        assert!(t[1].is_empty(), "{t:?}");
    }
    assert_eq!(bottom, t.len() - 1);
    for row in &t[top..=bottom] {
        assert_eq!(row.chars().count(), width, "uniform width: {row:?}");
    }
}

#[test]
fn failed_tools_show_up_to_six_red_lines_in_a_box() {
    let mut s = state();
    let out: String = (1..=9).map(|i| format!("err {i}\n")).collect();
    tool_done(&mut s, "a", "read", json!({"path": "x"}), &out, true);
    let lines = entry_lines(&s.entries[0], 40, 0, false);
    let t = text(&lines);
    assert!(t[0].starts_with("✗ [read] x"));
    assert_boxed(&t, 40);
    let body = box_body(&t);
    assert_eq!(body.len(), 6 + 1, "{t:?}");
    assert_eq!(body[0], "err 1");
    assert_eq!(body[6], "… +3 more lines");
    assert_eq!(lines[2].spans[2].style.fg, Some(Color::Red));
}

#[test]
fn headers_carry_no_expand_arrow() {
    let mut s = state();
    tool_done(&mut s, "a", "read", json!({"path": "f"}), "x\ny", false);
    let t = text(&entry_lines(&s.entries[0], 40, 0, false));
    assert_eq!(t, ["● [read] f (2 lines)"]);
    assert!(!t.concat().contains('▸') && !t.concat().contains('▾'));
}

#[test]
fn edit_boxes_show_only_the_colored_hunk() {
    let mut s = state();
    let out = "Replaced lines 2-2 of f.txt with 1 line(s)\n--- a/f.txt\n+++ b/f.txt\n\
                   @@ -1,3 +1,3 @@\n a\n-b\n+B\n c\nNew anchors:\n2:abcd | B";
    tool_done(&mut s, "a", "edit", json!({"path": "f.txt"}), out, false);
    let l = entry_lines(&s.entries[0], 60, 0, false);
    let t = text(&l);
    assert_eq!(t[0], "● [edit] f.txt (+1 -1)");
    assert_boxed(&t, 60);
    assert_eq!(box_body(&t), ["@@ -1,3 +1,3 @@", " a", "-b", "+B", " c"]);
    let color = |needle: &str| {
        let i = t.iter().position(|x| x.contains(needle)).unwrap();
        l[i].spans[2].style.fg
    };
    assert_eq!(color("-b"), Some(Color::Red));
    assert_eq!(color("+B"), Some(Color::Green));
    assert_eq!(color("@@ -1,3"), Some(Color::Cyan));
    let all = t.concat();
    for noise in ["Replaced", "---", "New anchors", "abcd"] {
        assert!(!all.contains(noise), "{noise}");
    }
}

#[test]
fn long_edit_hunks_stop_at_twelve_rows() {
    let mut s = state();
    let out = format!("@@ -1,1 +1,1 @@\n{}", " x\n".repeat(30));
    tool_done(&mut s, "a", "edit", json!({"path": "f"}), &out, false);
    let body = box_body(&text(&entry_lines(&s.entries[0], 60, 0, false)));
    assert_eq!(body.len(), 12 + 1);
    assert!(body.last().unwrap().starts_with("… +"));
}

#[test]
fn write_boxes_show_the_new_content_as_added_lines() {
    let mut s = state();
    let content: String = (1..=20).map(|i| format!("line {i}\n")).collect();
    tool_done(
        &mut s,
        "a",
        "write",
        json!({"path": "n.txt", "content": content}),
        "Wrote 140 bytes to n.txt",
        false,
    );
    let l = entry_lines(&s.entries[0], 50, 0, false);
    let t = text(&l);
    assert_eq!(
        t[0], "● [write] n.txt (20 lines)",
        "size comes from the call, not the result"
    );
    assert_boxed(&t, 50);
    let body = box_body(&t);
    assert_eq!(body.len(), 12 + 1);
    assert_eq!(body[0], "+line 1");
    assert_eq!(body[12], "… +8 more lines");
    assert_eq!(l[2].spans[2].style.fg, Some(Color::Green));
}

#[test]
fn grep_boxes_its_first_five_lines_and_read_glob_show_none() {
    for (name, boxed) in [("grep", true), ("read", false), ("glob", false)] {
        let mut s = state();
        let out: String = (1..=8).map(|i| format!("row {i}\n")).collect();
        tool_done(&mut s, "a", name, json!({"pattern": "p"}), &out, false);
        let t = text(&entry_lines(&s.entries[0], 40, 0, false));
        if boxed {
            assert_boxed(&t, 40);
            let body = box_body(&t);
            assert_eq!(body.len(), 5 + 1, "{name}: {t:?}");
            assert_eq!(body[4], "row 5");
            assert_eq!(body[5], "… +3 more lines");
        } else {
            assert_eq!(t.len(), 1, "{name}: {t:?}");
        }
    }
}

#[test]
fn finished_bash_keeps_the_end_of_its_output() {
    let out: String = (1..=8).map(|i| format!("row {i}\n")).collect();
    let input = json!({"command": "make"});

    let mut s = state();
    tool_done(&mut s, "a", "bash", input.clone(), &out, false);
    let t = text(&entry_lines(&s.entries[0], 40, 0, false));
    assert_boxed(&t, 40);
    assert_eq!(
        box_body(&t),
        [
            "… +3 earlier lines",
            "row 4",
            "row 5",
            "row 6",
            "row 7",
            "row 8"
        ]
    );

    // Failures keep the end too, where the exit code is.
    let mut s = state();
    let failed = out + "[exit code 1]";
    tool_done(&mut s, "a", "bash", input, &failed, true);
    let lines = entry_lines(&s.entries[0], 40, 0, false);
    let body = box_body(&text(&lines));
    assert_eq!(body.len(), 6 + 1, "{body:?}");
    assert_eq!(body[0], "… +3 earlier lines");
    assert_eq!(body[6], "[exit code 1]");
    assert_eq!(lines[3].spans[2].style.fg, Some(Color::Red));
}

#[test]
fn empty_output_gets_no_box() {
    let mut s = state();
    tool_done(&mut s, "a", "bash", json!({"command": "true"}), "", false);
    assert_eq!(entry_lines(&s.entries[0], 40, 0, false).len(), 1);
}

#[test]
fn executed_scripts_title_the_output_box() {
    let mut s = state();
    tool_done(
        &mut s,
        "a",
        "bash",
        json!({"command": "python3 tools/gen.py --fast"}),
        "ok",
        false,
    );
    let t = text(&entry_lines(&s.entries[0], 40, 0, false));
    assert_boxed(&t, 40);
    assert!(t[2].starts_with("  ╭─ tools/gen.py ─"), "{t:?}");

    let mut s = state();
    tool_done(
        &mut s,
        "a",
        "bash",
        json!({"command": "ls -la"}),
        "ok",
        false,
    );
    let t = text(&entry_lines(&s.entries[0], 40, 0, false));
    assert!(t[1].starts_with("  ╭──"), "{t:?}");

    // The stated description wins over the script name.
    let mut s = state();
    let input = json!({"command": "./ci.sh", "description": "Run the CI checks"});
    tool_done(&mut s, "a", "bash", input, "ok", false);
    let t = text(&entry_lines(&s.entries[0], 40, 0, false));
    assert_boxed(&t, 40);
    assert!(t[0].contains("[bash] ./ci.sh"), "{t:?}");
    assert!(t[2].starts_with("  ╭─ Run the CI checks ─"), "{t:?}");
}

#[test]
fn executed_file_finds_the_script_a_command_runs() {
    for (cmd, want) in [
        ("./build.sh --release", Some("./build.sh")),
        ("FOO=1 node app.js", Some("app.js")),
        ("/usr/bin/python3 -u x.py", Some("x.py")),
        ("bash scripts/ci.sh", Some("scripts/ci.sh")),
        ("python -m pytest", None),
        ("bash -c 'echo hi'", None),
        ("cargo test", None),
        ("ls src", None),
    ] {
        assert_eq!(executed_file(cmd), want, "{cmd}");
    }
}

#[test]
fn running_tools_show_only_the_header() {
    let mut s = state();
    s.apply(AgentEvent::ToolCallStarted {
        id: "a".into(),
        name: "bash".into(),
        input: json!({"command": "ls"}),
    });
    assert_eq!(entry_lines(&s.entries[0], 40, 0, false).len(), 1);
}

#[test]
fn long_preview_lines_wrap_within_the_row_budget() {
    let mut s = state();
    let out = "x".repeat(200);
    tool_done(&mut s, "a", "bash", json!({"command": "c"}), &out, false);
    let t = text(&entry_lines(&s.entries[0], 30, 0, false));
    assert_boxed(&t, 30);
    assert!(box_body(&t).len() <= 5 + 1, "{t:?}");
}

#[test]
fn summarize_call_picks_the_most_telling_argument() {
    assert_eq!(
        summarize_call(&json!({"path": "a.rs", "offset": 3})),
        "a.rs"
    );
    assert_eq!(
        summarize_call(&json!({"pattern": "foo", "path": "src", "glob": "*.rs"})),
        "foo in src (*.rs)"
    );
    assert_eq!(summarize_call(&json!({"command": "ls\nmore"})), "ls");
    assert_eq!(summarize_call(&json!({"x": 1})), r#"{"x":1}"#);
    assert!(
        summarize_call(&json!({"command": "x".repeat(300)}))
            .chars()
            .count()
            <= 80
    );
}

#[test]
fn mcp_calls_show_server_and_tool_with_readable_arguments() {
    assert_eq!(display_name("mcp__everything__echo"), "everything:echo");
    assert_eq!(display_name("mcp__my_srv__get__x"), "my_srv:get__x");
    assert_eq!(display_name("read"), "read");
    assert_eq!(
        summarize_mcp_call(&json!({"message": "Hello", "n": 2}), 80),
        r#"message: "Hello", n: 2"#
    );
    assert_eq!(summarize_mcp_call(&json!({}), 80), "");
}
