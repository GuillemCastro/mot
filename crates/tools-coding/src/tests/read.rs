use mot_core::Tool;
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
    assert_eq!(lines[3], "[more follows, continue with offset=7 column=1]");

    // Window reaching the end has no continuation hint.
    let out = run(
        &tool,
        &ctx,
        json!({"path": "f.txt", "offset": 9, "limit": 50}),
    )
    .await
    .unwrap();
    assert_eq!(out.lines().count(), 2);
    assert!(!out.contains("more follows"));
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
    assert!(out.ends_with("continue with offset=501 column=1]"));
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

/// Follow the notes from the first page to the last. Returns the pages as
/// `(line, column, text)` rows, checking size, anchors and progress.
async fn read_all(content: &[u8]) -> Vec<Vec<(usize, usize, String)>> {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("f"), content).unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let tool = ReadTool::new(cfg());
    let spans = crate::lines::spans(content);
    let (mut offset, mut column) = (1, 1);
    let mut pages = Vec::new();
    loop {
        let input = json!({"path": "f", "offset": offset, "column": column});
        let out = run(&tool, &ctx, input).await.unwrap();
        assert!(out.len() <= tool.max_output_bytes(), "{}", out.len());
        let (body, next) = match out.rsplit_once("\n[more follows, continue with offset=") {
            Some((body, note)) => {
                let (o, c) = note.trim_end_matches(']').split_once(" column=").unwrap();
                (body, Some((o.parse().unwrap(), c.parse().unwrap())))
            }
            None => (out.as_str(), None),
        };
        let mut rows = Vec::new();
        for (i, row) in body.split('\n').enumerate() {
            let (prefix, text) = row.split_once(" | ").unwrap();
            let line = offset + i;
            assert_eq!(prefix, anchor(line, spans[line - 1].content(content)));
            rows.push((line, if i == 0 { column } else { 1 }, text.to_string()));
        }
        pages.push(rows);
        let Some(next) = next else { return pages };
        assert!(next > (offset, column), "no progress at {next:?}");
        (offset, column) = next;
    }
}

fn join(pages: &[Vec<(usize, usize, String)>]) -> String {
    let mut out = String::new();
    for (line, column, text) in pages.iter().flatten() {
        if *line > 1 && *column == 1 {
            out.push('\n');
        }
        out.push_str(text);
    }
    out
}

#[tokio::test]
async fn pages_join_back_into_the_original() {
    let wide: Vec<String> = (0..300)
        .map(|i| format!("{i} {}", "é".repeat(300)))
        .collect();
    // The odd first byte puts characters across chunk and page boundaries.
    let giant = format!("x{}", "é€".repeat(40_000));
    for content in [wide.join("\n"), giant.clone(), format!("a\n\n{giant}\nb")] {
        let pages = read_all(content.as_bytes()).await;
        assert!(pages.len() > 1);
        assert!(join(&pages) == content, "pages differ from the file");
    }
}

#[tokio::test]
async fn a_line_longer_than_a_page_starts_its_own_page() {
    let pages = read_all(format!("a\nb\n{}\nend", "x".repeat(40_000)).as_bytes()).await;
    assert_eq!(pages.len(), 3);
    assert_eq!(pages[0].len(), 2);
    assert_eq!((pages[1][0].0, pages[1].len()), (3, 1));
    // The rest of the long line is followed by the next line.
    assert_eq!(pages[2][1].2, "end");
}

#[tokio::test]
async fn invalid_utf8_stays_within_the_page_and_loses_nothing() {
    let pages = read_all(&[0xff; 50_000]).await;
    assert_eq!(join(&pages).chars().count(), 50_000);
}

#[tokio::test]
async fn a_crlf_split_across_chunks_is_still_a_terminator() {
    let dir = tempfile::tempdir().unwrap();
    // The `\r` is the last byte of the first 64 KiB chunk.
    let first = "x".repeat(64 * 1024 - 1);
    std::fs::write(dir.path().join("f"), format!("{first}\r\ntwo\r")).unwrap();
    let (ctx, _rx) = ctx(dir.path());
    let input = json!({"path": "f", "column": 65_535});
    let out = run(&ReadTool::new(cfg()), &ctx, input).await.unwrap();
    assert_eq!(
        out,
        format!(
            "{} | x\n{} | two\r",
            anchor(1, first.as_bytes()),
            anchor(2, b"two\r")
        )
    );
}

#[tokio::test]
async fn column_sets_the_start_in_the_first_line_only() {
    let dir = tree(&[("f.txt", "zero\nabcdef\nsecond\nthird\n")]);
    let (ctx, _rx) = ctx(dir.path());
    let tool = ReadTool::new(cfg());
    let input = json!({"path": "f.txt", "offset": 2, "column": 4, "limit": 2});
    let out = run(&tool, &ctx, input).await.unwrap();
    let lines: Vec<&str> = out.lines().collect();
    // The anchor still covers the whole line.
    assert_eq!(lines[0], format!("{} | def", anchor(2, b"abcdef")));
    assert_eq!(lines[1], format!("{} | second", anchor(3, b"second")));
    assert!(
        lines[2].ends_with("continue with offset=4 column=1]"),
        "{out}"
    );

    let input = json!({"path": "f.txt", "offset": 2, "column": 7});
    let msg = err_text(run(&tool, &ctx, input).await);
    assert!(
        msg.contains("column 7 is past the end of line 2 (6 bytes)"),
        "{msg}"
    );
}

#[tokio::test]
async fn a_column_inside_a_character_starts_at_that_character() {
    let dir = tree(&[("f.txt", "aéb\n")]);
    let (ctx, _rx) = ctx(dir.path());
    let input = json!({"path": "f.txt", "column": 3});
    let out = run(&ReadTool::new(cfg()), &ctx, input).await.unwrap();
    assert!(out.ends_with("| éb"), "{out}");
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
