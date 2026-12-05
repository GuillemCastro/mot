use serde_json::json;

use super::{cfg, err_text, run};
use crate::CodingConfig;
use crate::lines::anchor;
use crate::read::ReadTool;
use crate::testutil::{ctx, tree};

fn numbered(n: usize) -> String {
    (1..=n).map(|i| format!("l{i}\n")).collect()
}

#[tokio::test]
async fn prefixes_every_line_with_line_and_four_hex_hash() {
    let dir = tree(&[("main.rs", "fn main() {\n    println!(\"hi\");\n}\n")]);
    let (ctx, _rx) = ctx(dir.path());
    let out = run(&ReadTool::new(cfg()), &ctx, json!({"path": "main.rs"}))
        .await
        .unwrap();

    let expected = [
        format!("{} | fn main() {{", anchor(1, b"fn main() {")),
        format!(
            "{} |     println!(\"hi\");",
            anchor(2, b"    println!(\"hi\");")
        ),
        format!("{} | }}", anchor(3, b"}")),
    ]
    .join("\n");
    assert_eq!(out, expected);

    // Shape: `<n>:<4 lowercase hex> | `.
    for (i, line) in out.lines().enumerate() {
        let (prefix, _) = line.split_once(" | ").unwrap();
        let (n, hash) = prefix.split_once(':').unwrap();
        assert_eq!(n, (i + 1).to_string());
        assert_eq!(hash.len(), 4);
        assert!(
            hash.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        );
    }
}

#[tokio::test]
async fn offset_and_limit_slice_with_absolute_line_numbers() {
    let dir = tree(&[("f.txt", &numbered(10))]);
    let (ctx, _rx) = ctx(dir.path());
    let tool = ReadTool::new(cfg());

    let out = run(
        &tool,
        &ctx,
        json!({"path": "f.txt", "offset": 4, "limit": 3}),
    )
    .await
    .unwrap();
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 4, "{out}");
    assert!(lines[0].starts_with("4:") && lines[0].ends_with("| l4"));
    assert!(lines[2].starts_with("6:") && lines[2].ends_with("| l6"));
    assert_eq!(
        lines[3],
        "[showing lines 4-6; more lines follow, use offset=7]"
    );

    // Window reaching the end has no continuation hint.
    let out = run(
        &tool,
        &ctx,
        json!({"path": "f.txt", "offset": 9, "limit": 50}),
    )
    .await
    .unwrap();
    assert_eq!(out.lines().count(), 2);
    assert!(!out.contains("more lines"));
}

#[tokio::test]
async fn default_limit_is_500_lines() {
    let dir = tree(&[("big.txt", &numbered(600))]);
    let (ctx, _rx) = ctx(dir.path());
    let out = run(&ReadTool::new(cfg()), &ctx, json!({"path": "big.txt"}))
        .await
        .unwrap();
    assert_eq!(out.lines().count(), 501);
    assert!(out.lines().nth(499).unwrap().starts_with("500:"));
    assert!(out.ends_with("more lines follow, use offset=501]"));
}

#[tokio::test]
async fn offset_past_end_reports_the_line_count() {
    let dir = tree(&[("f.txt", &numbered(3))]);
    let (ctx, _rx) = ctx(dir.path());
    let msg = err_text(
        run(
            &ReadTool::new(cfg()),
            &ctx,
            json!({"path": "f.txt", "offset": 9}),
        )
        .await,
    );
    assert!(
        msg.contains("past the end") && msg.contains("3 lines"),
        "{msg}"
    );
}

#[tokio::test]
async fn binary_files_are_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.bin"), b"\x7fELF\0\0\0\x01binary").unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let msg = err_text(run(&ReadTool::new(cfg()), &ctx, json!({"path": "a.bin"})).await);
    assert!(msg.contains("binary"), "{msg}");
}

#[tokio::test]
async fn missing_file_and_directory_have_clear_errors() {
    let dir = tree(&[("src/a.rs", "x\n")]);
    let (ctx, _rx) = ctx(dir.path());
    let tool = ReadTool::new(cfg());

    let msg = err_text(run(&tool, &ctx, json!({"path": "nope.rs"})).await);
    assert!(msg.contains("no such file"), "{msg}");
    let msg = err_text(run(&tool, &ctx, json!({"path": "src"})).await);
    assert!(msg.contains("is a directory"), "{msg}");
}

#[tokio::test]
async fn empty_file_crlf_and_unterminated_last_line() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("empty"), "").unwrap();
    std::fs::write(dir.path().join("crlf"), "one\r\ntwo\r\n").unwrap();
    std::fs::write(dir.path().join("lf"), "one\ntwo").unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let tool = ReadTool::new(cfg());

    let out = run(&tool, &ctx, json!({"path": "empty"})).await.unwrap();
    assert!(out.contains("is empty"));

    // Terminators are not part of the content or of the hash.
    let crlf = run(&tool, &ctx, json!({"path": "crlf"})).await.unwrap();
    let lf = run(&tool, &ctx, json!({"path": "lf"})).await.unwrap();
    assert_eq!(crlf, lf);
    assert_eq!(
        crlf,
        format!("{} | one\n{} | two", anchor(1, b"one"), anchor(2, b"two"))
    );
}

#[tokio::test]
async fn long_lines_are_cut_for_display_but_hash_the_full_line() {
    let long = "x".repeat(5000);
    let dir = tree(&[("long.txt", &format!("{long}\n"))]);
    let (ctx, _rx) = ctx(dir.path());
    let out = run(&ReadTool::new(cfg()), &ctx, json!({"path": "long.txt"}))
        .await
        .unwrap();
    assert!(out.starts_with(&anchor(1, long.as_bytes())));
    assert!(out.contains("[+3000 bytes]"), "{}", out.len());
    assert!(out.len() < 2100);
}

#[tokio::test]
async fn paths_outside_the_workspace_are_rejected_unless_allowed() {
    let outside = tree(&[("secret.txt", "s\n")]);
    let inside = tempfile::tempdir().unwrap();
    let target = outside.path().join("secret.txt");
    let (ctx, _rx) = ctx(inside.path());

    let msg = err_text(
        run(
            &ReadTool::new(cfg()),
            &ctx,
            json!({"path": target.to_str().unwrap()}),
        )
        .await,
    );
    assert!(msg.contains("outside the working directory"), "{msg}");
    let msg = err_text(run(&ReadTool::new(cfg()), &ctx, json!({"path": "../x"})).await);
    assert!(msg.contains("outside the working directory"), "{msg}");

    let open = std::sync::Arc::new(CodingConfig {
        allow_outside_cwd: true,
        ..CodingConfig::default()
    });
    let out = run(
        &ReadTool::new(open),
        &ctx,
        json!({"path": target.to_str().unwrap()}),
    )
    .await
    .unwrap();
    assert!(out.ends_with("| s"));
}

#[tokio::test]
async fn bad_input_is_an_invalid_input_error() {
    let dir = tempfile::tempdir().unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let msg = err_text(run(&ReadTool::new(cfg()), &ctx, json!({"offset": 1})).await);
    assert!(
        msg.contains("invalid input") && msg.contains("path"),
        "{msg}"
    );
}

#[tokio::test]
async fn read_roots_allow_reading_outside_the_workspace_but_edit_stays_confined() {
    let work = tree(&[("a.txt", "a\n")]);
    let skills = tree(&[("pdf/SKILL.md", "---\ndescription: d\n---\n")]);
    let (ctx, _rx) = ctx(work.path());
    let target = skills.path().join("pdf/SKILL.md");
    let target = target.to_str().unwrap();

    let closed = ReadTool::new(cfg());
    assert!(run(&closed, &ctx, json!({"path": target})).await.is_err());

    let open = ReadTool::new(std::sync::Arc::new(CodingConfig {
        read_roots: vec![skills.path().to_path_buf()],
        ..CodingConfig::default()
    }));
    let out = run(&open, &ctx, json!({"path": target})).await.unwrap();
    assert!(out.contains("description: d"), "{out}");
    let elsewhere = skills.path().join("../nope");
    assert!(
        run(&open, &ctx, json!({"path": elsewhere.to_str().unwrap()}))
            .await
            .is_err()
    );
}

#[tokio::test]
async fn output_is_cut_at_the_byte_cap_and_the_note_says_where_to_resume() {
    let content: String = (0..100)
        .map(|_| format!("{}\n", "x".repeat(1000)))
        .collect();
    let dir = tree(&[("wide.txt", &content)]);
    let (ctx, _rx) = ctx(dir.path());
    let tool = ReadTool::new(cfg());

    let out = run(&tool, &ctx, json!({"path": "wide.txt"})).await.unwrap();
    assert!(out.len() < 34 * 1024, "{} bytes", out.len());
    let note = out.lines().last().unwrap();
    let shown: usize = note
        .strip_prefix("[showing lines 1-")
        .and_then(|s| s.split(';').next())
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| panic!("unexpected note {note:?}"));
    assert!((20..100).contains(&shown), "{shown}");
    assert!(
        note.ends_with(&format!("use offset={}]", shown + 1)),
        "{note}"
    );

    // Resuming at the advertised offset continues without a gap.
    let next = run(
        &tool,
        &ctx,
        json!({"path": "wide.txt", "offset": shown + 1, "limit": 1}),
    )
    .await
    .unwrap();
    assert!(next.starts_with(&format!("{}:", shown + 1)), "{next}");
}
